"""E20: Final Strictly Locked Blind Evaluation on Untouched NAS Subject-Disjoint Cohort.

Freezes ALL thresholds, dual-channel offsets, EMG/BSR/curve parameters, and Rule-SQI
operating points from ``bis_reconstruction/configs/locked_pipeline.json``.
Samples N=300 completely untouched unique subjects from NAS VitalDB (zero overlap with
Train 658, Val 141, Legacy Test, or Excluded cases), verifies SHA256 locally, and
executes ONCE with zero tuning or post-hoc threshold adjustment.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import (
    QualityRuleConfig,
    compute_deterministic_sqi,
    compute_instant_channel_quality,
    select_dual_channel_with_hysteresis,
)
from bis_reconstruction.core.eval_helpers import (
    bootstrap_paired_comparisons,
    eval_models_across_strata,
    save_json_clean,
    setup_mpl,
)
from bis_reconstruction.core.ingest_timebase import load_sha256_map
from bis_reconstruction.core.io_loader import load_subject_map, load_vista_reconstruct_split, unpack_flag
from bis_reconstruction.core.metrics import compute_basic_metrics, compute_coverage_and_max_gap
from bis_reconstruction.core.mixer_e14 import E14CalibConstants, e14_mixer
from bis_reconstruction.core.mixer_experimental import mixer_counterfactual
from bis_reconstruction.core.openbsr import run_openbsr_state_machine
from bis_reconstruction.core.output_timing import causal_ema, causal_shift_epochs
from bis_reconstruction.core.spectral_features import FEATURE_COLS, FLAG_BITS, SCHEMA_VERSION
from bis_reconstruction.experiments.unified_extract import (
    LEGACY_MANIFEST_DEFAULT,
    NAS_ROOT_DEFAULT,
    OUT_ROOT_DEFAULT,
    process_one_case,
)

LOCKED_CFG_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline.json"
E11_CFG_PATH = ROOT / "bis_reconstruction" / "configs" / "e11_config.json"
BLIND_CACHE_DEFAULT = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1_e20_blind"

E20_COLS = [
    "bis", "dev_sqi", "dev_sr", "dev_emg",
    "c1_ob_ch1", "c2_ob_ch1", "c3_ob_ch1", "openbsr_ch1", "valid_psd_cnt_ob_ch1", "pow_47_63_db_ch1",
    "c1_ob_ch2", "c2_ob_ch2", "c3_ob_ch2", "openbsr_ch2", "valid_psd_cnt_ob_ch2", "pow_47_63_db_ch2",
    "std_2s_ch1", "ptp_2s_ch1", "raw_dc_abs_ch1", "absdiff_p99_ch1", "repeat_frac_ch1",
    "kurtosis_ch1", "hf_47_63_frac_ch1", "line50_60_frac_ch1", "lf_05_3_frac_ch1", "spec_ent_05_47_ch1",
    "std_2s_ch2", "ptp_2s_ch2", "raw_dc_abs_ch2", "absdiff_p99_ch2", "repeat_frac_ch2",
    "kurtosis_ch2", "hf_47_63_frac_ch2", "line50_60_frac_ch2", "lf_05_3_frac_ch2", "spec_ent_05_47_ch2",
    "ch1_ch2_corr_2s",
]


def _gather_forbidden_subjects(subject_map: Dict[int, str]) -> Tuple[Set[int], Set[str]]:
    seen_cids: Set[int] = set()
    if LEGACY_MANIFEST_DEFAULT.exists():
        m_old = json.loads(LEGACY_MANIFEST_DEFAULT.read_text(encoding="utf-8"))
        for lst in m_old.get("splits", {}).values():
            seen_cids.update(int(x) for x in lst)
        seen_cids.update(int(x) for x in m_old.get("excluded_cases", []))
    v1_man = OUT_ROOT_DEFAULT / "manifest.json"
    if v1_man.exists():
        m_v1 = json.loads(v1_man.read_text(encoding="utf-8"))
        for lst in m_v1.get("splits", {}).values():
            seen_cids.update(int(x) for x in lst)
    forbidden_subs = {subject_map[c] for c in seen_cids if c in subject_map}
    return seen_cids, forbidden_subs


def _extract_blind_cohort(
    target_cases: int,
    seed: int,
    workers: int,
    nas_root: Path,
    blind_cache: Path,
    subject_map: Dict[int, str],
) -> Dict[str, Any]:
    sha_map = load_sha256_map(nas_root)
    seen_cids, forbidden_subs = _gather_forbidden_subjects(subject_map)

    # One candidate case per untouched subject
    untouched_by_sub: Dict[str, List[int]] = {}
    for rel in sha_map:
        if not (rel.startswith("vital_files/") and rel.endswith(".vital")):
            continue
        cid = int(Path(rel).stem)
        if cid in seen_cids or cid not in subject_map:
            continue
        sid = subject_map[cid]
        if sid in forbidden_subs:
            continue
        untouched_by_sub.setdefault(sid, []).append(cid)

    sub_list = sorted(untouched_by_sub.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sub_list))
    candidates: List[int] = []
    for idx in perm:
        cids_s = sorted(untouched_by_sub[sub_list[idx]])
        pick = int(cids_s[rng.integers(0, len(cids_s))])
        candidates.append(pick)

    feat_dir = blind_cache / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    audit_path = blind_cache / "e20_extract_audit.jsonl"

    ready_path = blind_cache / "READY.json"
    man_path = blind_cache / "manifest.json"
    if ready_path.exists() and man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        if len(man.get("splits", {}).get("e20_blind", [])) == target_cases:
            print(f"[E20] Blind cache already complete ({target_cases} cases).", flush=True)
            return man

    t0 = time.perf_counter()
    ok_results: List[Dict[str, Any]] = []
    all_audit: List[Dict[str, Any]] = []
    cand_iter = iter(enumerate(candidates))
    max_in_flight = max(workers + 2, 10)

    with ProcessPoolExecutor(max_workers=workers) as pool, audit_path.open("w", encoding="utf-8") as logf:
        in_flight: Dict[Any, Tuple[int, int]] = {}
        exhausted = False

        def _submit_next() -> bool:
            nonlocal exhausted
            try:
                order_idx, cid = next(cand_iter)
            except StopIteration:
                exhausted = True
                return False
            rel = f"vital_files/{cid:04d}.vital"
            vpath = nas_root / "vital_files" / f"{cid:04d}.vital"
            opath = feat_dir / f"{cid:04d}.npz"
            fut = pool.submit(process_one_case, (cid, "e20_blind", str(vpath), sha_map[rel], str(opath), False))
            in_flight[fut] = (order_idx, cid)
            return True

        while len(in_flight) < max_in_flight and _submit_next():
            pass

        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                order_idx, cid = in_flight.pop(fut)
                r = fut.result()
                r["order_idx"] = order_idx
                r["subjectid"] = subject_map[cid]
                all_audit.append(r)
                logf.write(json.dumps(r) + "\n")
                if r.get("status") in ("ok", "cached"):
                    ok_results.append(r)
                    if len(ok_results) % 25 == 0 or len(ok_results) == target_cases:
                        el = time.perf_counter() - t0
                        print(f"[E20 Extract {len(ok_results)}/{target_cases}] scanned={len(all_audit)} elapsed={el:.1f}s last={cid:04d}", flush=True)
            while len(ok_results) < target_cases and len(in_flight) < max_in_flight and not exhausted:
                if not _submit_next():
                    break

    ok_results.sort(key=lambda x: x["order_idx"])
    assert len(ok_results) >= target_cases, f"Only found {len(ok_results)} valid untouched cases (< {target_cases})!"
    selected = ok_results[:target_cases]
    # Remove any small trailing over-fetched npz beyond target_cases
    for extra in ok_results[target_cases:]:
        ep = feat_dir / f"{int(extra['caseid']):04d}.npz"
        if ep.exists():
            ep.unlink()

    sel_cids = [int(r["caseid"]) for r in selected]
    sel_subs = {subject_map[c] for c in sel_cids}
    assert len(sel_subs) == target_cases, "Unique subject count mismatch!"
    assert len(sel_subs & forbidden_subs) == 0, "SUBJECT OVERLAP WITH TRAIN/VAL/LEGACY DETECTED!"

    man = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nas_read_only": True,
        "sha256_verified_all": True,
        "seed": seed,
        "splits": {"e20_blind": sel_cids},
        "subject_counts": {"e20_blind": len(sel_subs)},
        "disjoint_from_all_seen_subjects": True,
        "n_seen_forbidden_subjects": len(forbidden_subs),
        "n_scanned_candidates": len(all_audit),
        "feature_cols": FEATURE_COLS,
        "flag_bits": FLAG_BITS,
        "total_epochs": int(sum(int(r["n_epochs"]) for r in selected)),
    }
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    ready_path.write_text(json.dumps({"ready": True, "n_cases": len(sel_cids)}, indent=2), encoding="utf-8")
    save_json_clean(blind_cache / "e20_cohort_audit.json", {
        "selected_count": len(selected),
        "scanned_count": len(all_audit),
        "skipped_status_counts": {st: sum(1 for r in all_audit if r.get("status") == st) for st in set(r.get("status") for r in all_audit)},
    })
    return man


def _plot_e20_figures(fig_dir: Path, sqi90_res: Dict, emg_strata: List[Dict], self_sqi_rows: List[Dict]) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Blind test summary across strata + EMG
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    strata_k = ["BIS_0_20", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_80_100"]
    st_lbl = ["0-20", "20-40\n(BSR=0)", "20-40\n(BSR>0)", "40-60", "60-80", "80-100"]
    x = np.arange(len(strata_k))
    w = 0.25
    for idx, (mkey, mlbl, col) in enumerate([
        ("E14_0_Orig", "E14-0 原版 OpenBSR", "#6c757d"),
        ("Legacy_CF_BA", "历史最佳 CF_BA (E6+E9)", "#ff7f0e"),
        ("E14_5_Locked", "E14-5 最终锁定方案", "#2ca02c"),
    ]):
        vals = [sqi90_res[mkey]["strata"][sk]["mae"] for sk in strata_k]
        axes[0].bar(x + (idx - 1) * w, vals, width=w, color=col, label=mlbl, alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(st_lbl, fontsize=8.5)
    axes[0].set_ylabel("分层 MAE (BIS 点)")
    axes[0].set_title("E20 全新盲测队列 (300 例独立受试者, SQI>90) 分层误差")
    axes[0].legend(fontsize=8)

    ebins = [r["emg_bin"] for r in emg_strata]
    axes[1].plot(ebins, [r["orig_mae"] for r in emg_strata], "o-", lw=2, color="#6c757d", label="原版 OpenBSR MAE")
    axes[1].plot(ebins, [r["e14_mae"] for r in emg_strata], "s-", lw=2.2, color="#2ca02c", label="锁定 E14-5 MAE")
    axes[1].plot(ebins, [abs(r["orig_bias"]) for r in emg_strata], "o--", lw=1.6, color="#d62728", alpha=0.85, label="原版 |Bias|")
    axes[1].plot(ebins, [abs(r["e14_bias"]) for r in emg_strata], "s--", lw=1.6, color="#1f77b4", alpha=0.85, label="E14-5 |Bias|")
    axes[1].set_xlabel("商业 BIS/EMG 分层 (BIS 40-80, BSR=0)")
    axes[1].set_ylabel("MAE / |Bias| (BIS 点)")
    axes[1].set_title("E20 盲测强 EMG 污染抑制效果对比")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(fig_dir / "e20_blind_strata_and_emg.png")
    plt.close(fig)

    # Fig 2: End-to-end self-contained (zero commercial BIS/SQI/SR inputs)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    lbls = [r["name"] for r in self_sqi_rows]
    xc = np.arange(len(lbls))
    w = 0.26
    ax.bar(xc - w, [r["orig_mae"] for r in self_sqi_rows], width=w, label="原版 OpenBSR", color="#6c757d")
    ax.bar(xc, [r["cf_mae"] for r in self_sqi_rows], width=w, label="Legacy CF_BA", color="#ff7f0e")
    ax.bar(xc + w, [r["e14_mae"] for r in self_sqi_rows], width=w, label="锁定 E14-5 最终方案", color="#2ca02c")
    for idx, r in enumerate(self_sqi_rows):
        ax.text(idx + w, r["e14_mae"] + 0.12, f"{r['e14_mae']:.2f}\n({100*r['coverage']:.1f}%)", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(lbls, fontsize=8.5)
    ax.set_ylabel("盲测 MAE (BIS 点)")
    ax.set_ylim(0, max(r["orig_mae"] for r in self_sqi_rows) * 1.18)
    ax.set_title("E20 盲测全独立部署能力验证（无需商业 SQI / SR / BIS）")
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "e20_blind_self_contained.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="E20 Locked Final Blind Test")
    parser.add_argument("--target-cases", type=int, default=300)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--nas-root", type=Path, default=NAS_ROOT_DEFAULT)
    parser.add_argument("--blind-cache", type=Path, default=BLIND_CACHE_DEFAULT)
    args = parser.parse_args()

    locked = json.loads(LOCKED_CFG_PATH.read_text(encoding="utf-8"))
    e11_cfg = json.loads(E11_CFG_PATH.read_text(encoding="utf-8"))
    smap = load_subject_map(Path(e11_cfg["data"]["nas_clinical_csv"]))

    man = _extract_blind_cohort(
        target_cases=args.target_cases,
        seed=int(locked["calibration_provenance"]["blind_cohort_seed"]),
        workers=args.workers,
        nas_root=args.nas_root,
        blind_cache=args.blind_cache,
        subject_map=smap,
    )

    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e20"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)

    d = load_vista_reconstruct_split(args.blind_cache, "e20_blind", smap, cols=E20_COLS, allow_blind_split=True)
    # Cross-check disjointness against Train/Val manifest strictly
    v1_man = json.loads((OUT_ROOT_DEFAULT / "manifest.json").read_text(encoding="utf-8"))
    tv_subs = {smap[int(c)] for sp in ("train", "validation") for c in v1_man["splits"][sp]}
    assert len(set(d["subject_labels"]) & tv_subs) == 0, "E20 subject overlap!"

    e14_cfg = E14CalibConstants(**locked["e14_constants"])
    qbase = QualityRuleConfig(**locked["quality_rule_base"])
    hyst_cfg = locked["dual_channel_hysteresis"]

    ob1 = unpack_flag(d["flags"], d["flag_bits"]["openbsr_map_ch1"])
    ob2 = unpack_flag(d["flags"], d["flag_bits"]["openbsr_map_ch2"])

    iq1 = compute_instant_channel_quality(d, "ch1", qbase)
    iq2 = compute_instant_channel_quality(d, "ch2", qbase)
    q1_s = causal_ema(iq1["q_inst"], d["caseid"], d["seg"], tau_sec=10.0)
    q2_s = causal_ema(iq2["q_inst"], d["caseid"], d["seg"], tau_sec=10.0)

    f1 = run_openbsr_state_machine(
        d["caseid"], d["seg"], ob1, d["openbsr_ch1"], d["valid_psd_cnt_ob_ch1"],
        d["c1_ob_ch1"], d["c2_ob_ch1"], d["c3_ob_ch1"], invalid_bsr_mask=iq1["hard_bad"],
    )
    f2 = run_openbsr_state_machine(
        d["caseid"], d["seg"], ob2, d["openbsr_ch2"], d["valid_psd_cnt_ob_ch2"],
        d["c1_ob_ch2"], d["c2_ob_ch2"], d["c3_ob_ch2"], invalid_bsr_mask=iq2["hard_bad"],
    )

    c1_1, c2_1, c3_1, bsr_1 = f1["C1_held"], f1["C2_held"], f1["C3_held"], f1["bsr_clean"]
    c1_2 = f2["C1_held"] - e14_cfg.ch2_dc1
    c2_2 = f2["C2_held"] - e14_cfg.ch2_dc2
    c3_2 = f2["C3_held"] - e14_cfg.ch2_dc3
    bsr_2 = f2["bsr_clean"]

    orig_ch1 = e14_mixer(c1_1, c2_1, c3_1, bsr_1, d["pow_47_63_db_ch1"], e14_cfg,
                         use_emg_deconv=False, use_bsr_comp_nl=False, use_calibrated_curves=False, use_soft_gate=False)["final"]
    legacy_cf = mixer_counterfactual(c1_1, c2_1, c3_1, bsr_1, bsr_1, "calib_e6_3", "orig", "openbsr_e9_k1")["final"]

    e14_ch1_raw = e14_mixer(c1_1, c2_1, c3_1, bsr_1, d["pow_47_63_db_ch1"], e14_cfg)["final"]
    e14_ch2_raw = e14_mixer(c1_2, c2_2, c3_2, bsr_2, d["pow_47_63_db_ch2"], e14_cfg)["final"]

    boost = float(hyst_cfg["ch1_consensus_weight_boost"])
    w1 = np.where(iq1["hard_bad"] | (~np.isfinite(e14_ch1_raw)), 0.0, (boost * np.maximum(q1_s, 1.0)) ** 2)
    w2 = np.where(iq2["hard_bad"] | (~np.isfinite(e14_ch2_raw)), 0.0, np.maximum(q2_s, 1.0) ** 2)
    w_sum = w1 + w2
    e14_dual = np.where(w_sum > 0, (w1 * np.nan_to_num(e14_ch1_raw) + w2 * np.nan_to_num(e14_ch2_raw)) / np.maximum(w_sum, 1e-12), e14_ch1_raw)

    e14_5_ch1 = causal_ema(e14_ch1_raw, d["caseid"], d["seg"], tau_sec=e14_cfg.ema_tau_sec)
    e14_5_locked = causal_ema(e14_dual, d["caseid"], d["seg"], tau_sec=e14_cfg.ema_tau_sec)

    preds = {
        "E14_0_Orig": orig_ch1,
        "Legacy_CF_BA": legacy_cf,
        "E14_5_Ch1Only": e14_5_ch1,
        "E14_5_Locked": e14_5_locked,
    }

    m_warm = (d["seg_elapsed_s"] >= float(locked["ingest"]["warmup_s"])) & np.isfinite(d["bis"])
    m_sqi90 = m_warm & (d["dev_sqi"] > 90.0)
    bsr_ref = np.where(np.isfinite(d["dev_sr"]), d["dev_sr"], bsr_1)

    # OpenBSR agreement
    m_sr = m_sqi90 & np.isfinite(bsr_1) & np.isfinite(d["dev_sr"])
    sr_eval = compute_basic_metrics(bsr_1[m_sr], d["dev_sr"][m_sr])
    sr_eval["within2"] = float(np.mean(np.abs(bsr_1[m_sr] - d["dev_sr"][m_sr]) <= 2.0))

    sqi90_res = eval_models_across_strata(preds, d["bis"], bsr_ref, d["subjectid"], m_sqi90)
    all_res = eval_models_across_strata(preds, d["bis"], bsr_ref, d["subjectid"], m_warm)

    # Dynamic phases
    d30 = causal_shift_epochs(d["bis"], d["caseid"], d["seg"], -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(d["bis"], d["caseid"], d["seg"], 30)
    slope_ok = np.isfinite(d30)
    dyn_phases = {}
    for pname, pm in [
        ("STEADY", m_sqi90 & slope_ok & (np.abs(d30) <= 3.0)),
        ("INDUCTION", m_sqi90 & slope_ok & (d30 <= -8.0)),
        ("EMERGENCE", m_sqi90 & slope_ok & (d30 >= 8.0)),
    ]:
        dyn_phases[pname] = {k: compute_basic_metrics(preds[k][pm & np.isfinite(preds[k])], d["bis"][pm & np.isfinite(preds[k])]) for k in preds}

    # EMG stratification
    m_emg_base = m_sqi90 & (d["bis"] >= 40.0) & (d["bis"] <= 80.0) & (bsr_ref <= 0.0) & np.isfinite(d["dev_emg"])
    emg_strata: List[Dict] = []
    for lbl, lo_e, hi_e in [("<30 dB", -99, 30), ("30-40 dB", 30, 40), ("40-50 dB", 40, 50), (">=50 dB", 50, 999)]:
        mk = m_emg_base & (d["dev_emg"] >= lo_e) & (d["dev_emg"] < hi_e) & np.isfinite(orig_ch1) & np.isfinite(e14_5_locked)
        emg_strata.append({
            "emg_bin": lbl, "n": int(np.sum(mk)),
            "orig_mae": compute_basic_metrics(orig_ch1[mk], d["bis"][mk])["mae"],
            "orig_bias": compute_basic_metrics(orig_ch1[mk], d["bis"][mk])["bias"],
            "e14_mae": compute_basic_metrics(e14_5_locked[mk], d["bis"][mk])["mae"],
            "e14_bias": compute_basic_metrics(e14_5_locked[mk], d["bis"][mk])["bias"],
        })

    # Rule-SQI operating points
    self_sqi_rows: List[Dict] = []
    op_masks = {"All_Unfiltered": m_warm}
    for op_name, op_p in locked["quality_operating_points"].items():
        qop = QualityRuleConfig(**{**locked["quality_rule_base"], **op_p})
        r1 = compute_deterministic_sqi(d, "ch1", qop)
        if op_p["use_dual_corr"]:
            r2 = compute_deterministic_sqi(d, "ch2", qop)
            ch = select_dual_channel_with_hysteresis(
                r1["sqi"], r2["sqi"], r1["hard_bad"], r2["hard_bad"], d["caseid"], d["seg"],
                margin=float(hyst_cfg["margin"]), dwell_epochs=int(hyst_cfg["dwell_epochs"]),
                primary_preferring=bool(hyst_cfg["primary_preferring"]),
                ch1_ok_floor=float(hyst_cfg["ch1_ok_floor"]), return_margin=float(hyst_cfg["return_margin"]),
            )
            op_masks[op_name] = m_warm & np.where(ch == 2, r2["gate"], r1["gate"])
        else:
            op_masks[op_name] = m_warm & r1["gate"]

    iso_u = m_warm & np.isfinite(d["dev_sr"]) & (d["dev_sr"] > 30.0) & (d["dev_sqi"] > 90.0)
    bad_u = m_warm & np.isfinite(d["dev_sqi"]) & (d["dev_sqi"] < 50.0)
    r2bal_res = None
    for cname, mk in op_masks.items():
        cov = compute_coverage_and_max_gap(mk, m_warm, d["caseid"], d["seg"])
        ev = eval_models_across_strata(preds, d["bis"], bsr_ref, d["subjectid"], mk)
        if cname == "Rule2ch_Bal(70/60)":
            r2bal_res = ev
        iso_ret = float(np.mean(mk[iso_u])) if np.any(iso_u) else float("nan")
        bad_rej = float(1.0 - np.mean(mk[bad_u])) if np.any(bad_u) else float("nan")
        self_sqi_rows.append({
            "name": cname,
            "coverage": cov["coverage"],
            "max_gap_s": cov["max_invalid_gap_s"],
            "iso_retention": iso_ret,
            "devsqi_lt50_rej": bad_rej,
            "orig_mae": ev["E14_0_Orig"]["pooled_all"]["mae"],
            "orig_r": ev["E14_0_Orig"]["pooled_all"]["pearson"],
            "cf_mae": ev["Legacy_CF_BA"]["pooled_all"]["mae"],
            "cf_r": ev["Legacy_CF_BA"]["pooled_all"]["pearson"],
            "e14_mae": ev["E14_5_Locked"]["pooled_all"]["mae"],
            "e14_r": ev["E14_5_Locked"]["pooled_all"]["pearson"],
            "e14_ccc": ev["E14_5_Locked"]["pooled_all"]["ccc"],
        })

    # Subject-level 2000-resample Bootstrap on E20 blind cohort
    boot_sqi90 = bootstrap_paired_comparisons(
        [("E14_0_Orig", "E14_5_Locked"), ("Legacy_CF_BA", "E14_5_Locked"), ("E14_5_Ch1Only", "E14_5_Locked")],
        preds, d["bis"], bsr_ref, d["subjectid"], m_sqi90,
        strata_names=("ALL", "BIS_0_20", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_80_100"),
    )
    boot_r2bal = bootstrap_paired_comparisons(
        [("E14_0_Orig", "E14_5_Locked"), ("Legacy_CF_BA", "E14_5_Locked")],
        preds, d["bis"], bsr_ref, d["subjectid"], op_masks["Rule2ch_Bal(70/60)"],
        strata_names=("ALL",),
    )

    _plot_e20_figures(fig_dir, sqi90_res, emg_strata, self_sqi_rows)
    save_json_clean(rep_dir / "e20_results.json", {
        "cohort": {"n_cases": d["n_cases"], "n_subjects": d["n_subjects"], "n_epochs": len(d["bis"]), "disjoint_from_train_val_legacy": True},
        "sr_agreement_sqi90": sr_eval,
        "sqi90_strata": sqi90_res,
        "all_unfiltered": all_res,
        "dynamic_phases_sqi90": dyn_phases,
        "emg_strata_sqi90": emg_strata,
        "self_sqi_rows": self_sqi_rows,
        "bootstrap_sqi90": boot_sqi90,
        "bootstrap_rule2ch_bal": boot_r2bal,
    })

    lines = [
        "# E20 最终锁定盲测评估报告（300 例全新未见独立受试者队列）",
        "",
        f"> **严格盲测声明**：本实验采用冻结配置 [locked_pipeline.json](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/configs/locked_pipeline.json)，从 NAS VitalDB 数据库中按固定种子随机抽取并本地 SHA256 校验了 **`{d['n_cases']}` 例（`{d['n_subjects']}` 位独立患者，共 `{len(d['bis']):,}` 个 0.5s epoch）**。经程序断言核查，与训练集(658)、验证集(141)、历史测试及排除患者交集严格为 **`0`**；全程未触碰任何神经网络/GBDT 及任何后验调参。",
        "",
        "## 一、OpenBSR 爆发抑制检测一致性（盲测 SQI > 90）",
        f"- **Pearson r** = `{sr_eval['pearson']:.4f}`, **Lin CCC** = `{sr_eval['ccc']:.4f}`, **MAE** = `{sr_eval['mae']:.3f}%`, **Bias** = `{sr_eval['bias']:+.3f}%`, **Within 2%** = `{100*sr_eval['within2']:.2f}%`",
        "",
        "## 二、核心麻醉深度一致性主表（盲测 SQI > 90，同一评估掩码）",
        "",
        "| 锁定对比方案 | 全局 MAE | 全局 r | Lin CCC | 0-20 | 20-40 (BSR=0) | 20-40 (BSR>0) | 40-60 | 60-80 | 80-100 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, lbl in [
        ("E14_0_Orig", "E14-0 原版 OpenBSR (Level A)"),
        ("Legacy_CF_BA", "历史最佳 CF_BA (E6+E9)"),
        ("E14_5_Ch1Only", "E14-5 锁定单通道 Ch1 版本"),
        ("E14_5_Locked", "**E14-5 最终锁定双通道方案**"),
    ]:
        pa = sqi90_res[k]["pooled_all"]
        st = sqi90_res[k]["strata"]
        lines.append(
            f"| {lbl} | {pa['mae']:.3f} | {pa['pearson']:.4f} | {pa['ccc']:.4f} | "
            f"{st['BIS_0_20']['mae']:.2f} | "
            f"{st['BIS_20_40_BSR0']['mae']:.2f} ({st['BIS_20_40_BSR0']['bias']:+.1f}) | "
            f"{st['BIS_20_40_BSRgt0']['mae']:.2f} ({st['BIS_20_40_BSRgt0']['bias']:+.1f}) | "
            f"{st['BIS_40_60']['mae']:.2f} ({st['BIS_40_60']['bias']:+.1f}) | "
            f"{st['BIS_60_80']['mae']:.2f} ({st['BIS_60_80']['bias']:+.1f}) | "
            f"{st['BIS_80_100']['mae']:.2f} ({st['BIS_80_100']['bias']:+.1f}) |"
        )

    lines.extend([
        "",
        "## 三、全独立自运行性能（无需商业 BIS/SQI/SR 输入，纯确定性物理规则门控）",
        "",
        "| 评估掩码 | 覆盖率 | 最长盲区 (s) | 原版 MAE (r) | Legacy CF_BA MAE (r) | E14-5 锁定 MAE (r, CCC) | 真抑制保真 | DevSQI<50剔除 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in self_sqi_rows:
        lines.append(
            f"| {r['name']} | {100*r['coverage']:.2f}% | {r['max_gap_s']:.1f} | "
            f"{r['orig_mae']:.3f} ({r['orig_r']:.4f}) | {r['cf_mae']:.3f} ({r['cf_r']:.4f}) | "
            f"**{r['e14_mae']:.3f} ({r['e14_r']:.4f}, {r['e14_ccc']:.4f})** | "
            f"{100*r['iso_retention']:.2f}% | {100*r['devsqi_lt50_rej']:.2f}% |"
        )

    lines.extend(["", "## 四、强 EMG 污染区间分层（盲测 BIS 40-80, BSR=0, SQI>90）", "", "| BIS/EMG | n | 原版 MAE (Bias) | E14-5 锁定 MAE (Bias) |", "|---|---:|---:|---:|"])
    for r in emg_strata:
        lines.append(f"| {r['emg_bin']} | {r['n']:,} | {r['orig_mae']:.3f} ({r['orig_bias']:+.2f}) | **{r['e14_mae']:.3f} ({r['e14_bias']:+.2f})** |")

    lines.extend(["", "## 五、患者级配对 Bootstrap 95% 置信区间（2000 次重抽样）", ""])
    for pair_k, dmap in boot_sqi90.items():
        b = dmap["ALL"]
        ci = b["pooled_delta_mae_ci95"]
        lines.append(
            f"- `[DevSQI>90]` **{pair_k}**: ΔMAE = `{b['pooled_delta_mae']:+.3f}` `[{ci[0]:+.3f}, {ci[1]:+.3f}]`, "
            f"Δr = `{b['pooled_delta_r']:+.4f}`, 患者改善率 `{b['pct_subjects_mae_improved']:.1f}%`"
        )
    for pair_k, dmap in boot_r2bal.items():
        b = dmap["ALL"]
        ci = b["pooled_delta_mae_ci95"]
        lines.append(
            f"- `[Rule2ch_Bal(70/60)]` **{pair_k}**: ΔMAE = `{b['pooled_delta_mae']:+.3f}` `[{ci[0]:+.3f}, {ci[1]:+.3f}]`, "
            f"Δr = `{b['pooled_delta_r']:+.4f}`, 患者改善率 `{b['pct_subjects_mae_improved']:.1f}%`"
        )

    (rep_dir / "E20_最终锁定盲测评估报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"E20 DONE -> {rep_dir / 'E20_最终锁定盲测评估报告.md'}", flush=True)


if __name__ == "__main__":
    main()
