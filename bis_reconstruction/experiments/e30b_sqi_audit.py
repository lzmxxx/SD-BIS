"""E30-B Independent SQI Physical Validity, Fault-Injection & Ablation Audit (Train 658 ONLY).

Evaluates B0..B5 SQI configurations under strict single-channel isolation (zero cross-channel
features, zero commercial tracks at inference, zero changes to frozen BIS/OpenBSR/Mixer math):
  1. 560-segment blinded raw 128 Hz physical benchmark (Q1..Q9 + Uncertain).
  2. Full Train 658 population (658 subjects, ~15.83M epochs) with 2000x subject-clustered
     Bootstrap 95% CIs across WARM_ALL, D90_ALL, DS15_40_60, DS15_60_80, DS15_80_100,
     BSR_GENUINE, LOW_DEV_SQI_LT15, ONLY2VALID_DS15, ONLY1VALID_DS15.
  3. Real 128 Hz VitalDB waveform fault-injection & 5-timestamp recovery audit across
     32 clean Train cases + 6 genuine BSR Train cases (F1..F8 injected symmetrically onto
     EEG1 alone vs EEG2 alone + exact swapped-input bitwise isomorphism verification).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if VITALDB_WHEEL.exists() and str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import vitaldb  # noqa: E402

from bis_reconstruction.core.artifact_quality import compute_instant_channel_quality
from bis_reconstruction.core.e29b_decision import (
    CH_STATE_FAILED,
    CH_STATE_NORMAL,
    CH_STATE_TRANSIENT,
)
from bis_reconstruction.core.e30_pipeline import (
    E30Config,
    SINGLE_CHANNEL_FEATURE_STEMS,
    _compute_single_channel_bsr,
    extract_single_channel_features,
)
from bis_reconstruction.core.e30b_sqi import (
    E30BSQIConfig,
    VARIANT_NAMES,
    evaluate_sqi_variant,
    export_b5_config_dict,
)
from bis_reconstruction.core.eval_helpers import save_json_clean, setup_mpl
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict
from bis_reconstruction.core.ingest_timebase import stitch_dual_eeg_segments
from bis_reconstruction.core.io_loader import load_subject_map
from bis_reconstruction.core.openbsr import compute_segment_boundaries, run_openbsr_state_machine
from bis_reconstruction.core.spectral_features import COL_IDX, FLAG_BITS


CACHE_DIR_DEFAULT = Path("LOCAL_CACHE/vista_reconstruct_v1")
BLINDED_KEY_DEFAULT = Path("bis_reconstruction/reports/e30/e30b_blinded_pack/unblinded_source_key.csv")
INJ_CACHE_DEFAULT = Path("LOCAL_CACHE/e30b_injection_clean_38.npz")
NAS_CLINICAL_DEFAULT = Path(
    r"\\192.168.1.103\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0\clinical_data.csv"
)
NAS_VITAL_DEFAULT = Path(
    r"\\192.168.1.103\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0\vital_files"
)
OUT_DIR_DEFAULT = Path("bis_reconstruction/reports/e30")

FS_HZ = 128.0
WARMUP_SEC = 15.0
STRATA_NAMES = (
    "WARM_ALL",
    "D90_ALL",
    "DS15_40_60",
    "DS15_60_80",
    "DS15_80_100",
    "BSR_GENUINE",
    "LOW_DEV_SQI_LT15",
    "ONLY2VALID_DS15",
    "ONLY1VALID_DS15",
)
CLASS_ORDER = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9", "Uncertain")
FAULT_TYPES = (
    "F1_Flatline_Disconnect",
    "F2_OpenLead_White_08uV",
    "F3_DigitalFreeze",
    "F4_ADC_Saturation",
    "F5_Electrocautery_HF",
    "F6_Powerline_60Hz",
    "F7_Periodic_Pulse",
    "F8_Drift_Motion_Step",
)


class _SimpleTrack:
    def __init__(self, arr: np.ndarray, dt0: float = 0.0) -> None:
        self.recs = [{"dt": float(dt0), "val": np.asarray(arr, dtype=np.float64)}]


def _load_single_case_npz(npz_path: Path, cid: int) -> Dict[str, Any]:
    z = np.load(npz_path)
    x = z["x"]
    flags = z["flags"]
    t_pc = z["time"][:, 0]
    seg_el = z["time"][:, 1]
    seg_id = z["seg_id"]
    n = len(seg_id)

    feats: Dict[str, Any] = {
        "caseid": np.full(n, int(cid), dtype=np.int32),
        "seg": np.asarray(seg_id, dtype=np.int32),
        "t_pc": np.asarray(t_pc, dtype=np.float64),
        "seg_elapsed_s": np.asarray(seg_el, dtype=np.float64),
        "flags": np.asarray(flags, dtype=np.uint32),
        "flag_bits": dict(FLAG_BITS),
    }
    for ch in ("ch1", "ch2"):
        for stem in SINGLE_CHANNEL_FEATURE_STEMS:
            k = f"{stem}_{ch}"
            feats[k] = x[:, COL_IDX[k]].astype(np.float64)
    # Offline-only evaluation tracks (NEVER accessed inside SQI calculation!)
    eval_tracks = {
        "bis": x[:, COL_IDX["bis"]].astype(np.float64),
        "dev_sqi": x[:, COL_IDX["dev_sqi"]].astype(np.float64),
        "dev_sr": x[:, COL_IDX["dev_sr"]].astype(np.float64),
    }
    return feats, eval_tracks


def _count_transitions_and_episodes(mask: np.ndarray, valid: np.ndarray, ch_st: np.ndarray, seg: np.ndarray) -> Tuple[int, int]:
    """Inside mask (e.g. D90_ALL), count valid->invalid drop episodes and state switch events."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return 0, 0
    # Drop episode: mask[i] & ~valid[i] while previous epoch in same segment was valid or outside outage
    prev_ok = np.r_[True, (seg[1:] == seg[:-1]) & valid[:-1]]
    fa_ep = int(np.sum(mask & (~valid) & prev_ok))
    same_prev = np.r_[False, seg[1:] == seg[:-1]]
    sw_mask = mask & same_prev & np.r_[False, ch_st[1:] != ch_st[:-1]]
    return fa_ep, int(np.sum(sw_mask))


def _worker_process_train_chunk(args: Tuple[List[int], Path, Dict[int, List[Dict[str, Any]]]]) -> Dict[str, Any]:
    """Worker: run B0..B5 once per channel across assigned Train cases, collecting stats & benchmark matches."""
    case_ids, feat_dir, bench_by_case = args
    cfg = E30Config.from_baseline_configs(bsr_fast_onset_mode="single_ch")
    b0_qcfg = cfg.quality_cfg

    case_stats: Dict[int, Dict[str, Any]] = {}
    bench_preds: List[Dict[str, Any]] = []

    for cid in case_ids:
        npz_path = feat_dir / f"{cid:04d}.npz"
        if not npz_path.exists():
            continue
        feats, ev = _load_single_case_npz(npz_path, cid)
        caseid = feats["caseid"]
        seg = feats["seg"]
        seg_t = feats["seg_elapsed_s"]
        t_pc = feats["t_pc"]
        starts, ends = compute_segment_boundaries(caseid, seg)

        bis_v = ev["bis"]
        dsqi_v = ev["dev_sqi"]
        dsr_v = ev["dev_sr"]
        warm = seg_t >= WARMUP_SEC

        ch_pre: Dict[str, Tuple[Dict[str, Any], np.ndarray]] = {}
        for ch in ("ch1", "ch2"):
            cf = extract_single_channel_features(feats, ch)
            iq = compute_instant_channel_quality(cf, "ch", cfg.base_rule_cfg)
            hb = np.asarray(iq["hard_bad"], dtype=bool)
            bsr_fsm = run_openbsr_state_machine(
                caseid, seg, cf["openbsr_map_ch"], cf["openbsr_ch"], cf["valid_psd_cnt_ob_ch"],
                cf["c1_ob_ch"], cf["c2_ob_ch"], cf["c3_ob_ch"],
                invalid_bsr_mask=hb, hold_isoelectric=cfg.hold_isoelectric, max_hold_epochs=cfg.max_hold_epochs,
            )
            ch_pre[ch] = (cf, np.asarray(bsr_fsm["bsr_clean"], dtype=np.float64))

        per_var_case: Dict[str, Any] = {}
        var_results_ch: Dict[str, Dict[str, Dict[str, Any]]] = {}

        base_masks = {
            "WARM_ALL": warm,
            "D90_ALL": warm & np.isfinite(dsqi_v) & (dsqi_v > 90.0),
            "DS15_40_60": warm & np.isfinite(dsqi_v) & (dsqi_v >= 15.0) & np.isfinite(bis_v) & (bis_v >= 40.0) & (bis_v < 60.0),
            "DS15_60_80": warm & np.isfinite(dsqi_v) & (dsqi_v >= 15.0) & np.isfinite(bis_v) & (bis_v >= 60.0) & (bis_v < 80.0),
            "DS15_80_100": warm & np.isfinite(dsqi_v) & (dsqi_v >= 15.0) & np.isfinite(bis_v) & (bis_v >= 80.0) & (bis_v <= 100.0),
            "BSR_GENUINE": warm & np.isfinite(dsqi_v) & (dsqi_v >= 15.0) & np.isfinite(dsr_v) & (dsr_v > 5.0),
            "LOW_DEV_SQI_LT15": warm & np.isfinite(dsqi_v) & (dsqi_v < 15.0),
        }

        for vname in VARIANT_NAMES:
            r1 = evaluate_sqi_variant(ch_pre["ch1"][0], "ch", ch_pre["ch1"][1], vname, b0_cfg=b0_qcfg)
            r2 = evaluate_sqi_variant(ch_pre["ch2"][0], "ch", ch_pre["ch2"][1], vname, b0_cfg=b0_qcfg)
            var_results_ch[vname] = {"ch1": r1, "ch2": r2}

            v1 = r1["valid"]
            v2 = r2["valid"]
            strata_masks = dict(base_masks)
            strata_masks["ONLY2VALID_DS15"] = warm & np.isfinite(dsqi_v) & (dsqi_v >= 15.0) & (~v1) & v2
            strata_masks["ONLY1VALID_DS15"] = warm & np.isfinite(dsqi_v) & (dsqi_v >= 15.0) & v1 & (~v2)

            v_stats: Dict[str, Any] = {}
            for sname, smask in strata_masks.items():
                n_ep = int(np.sum(smask))
                s_entry: Dict[str, Any] = {"n": n_ep}
                for ch, rch in (("ch1", r1), ("ch2", r2)):
                    if n_ep == 0:
                        s_entry[ch] = {
                            "valid": 0, "normal": 0, "transient": 0, "failed": 0,
                            "held": 0, "phys_sup": 0, "pulse": 0, "drift": 0, "disc": 0,
                            "sqi_sum": 0.0, "fa_ep": 0, "sw_cnt": 0,
                        }
                    else:
                        st = rch["channel_state"]
                        fa_ep, sw_cnt = (
                            _count_transitions_and_episodes(smask, rch["valid"], st, seg)
                            if sname in ("D90_ALL", "DS15_60_80", "WARM_ALL")
                            else (0, 0)
                        )
                        s_entry[ch] = {
                            "valid": int(np.sum(smask & rch["valid"])),
                            "normal": int(np.sum(smask & (st == CH_STATE_NORMAL))),
                            "transient": int(np.sum(smask & (st == CH_STATE_TRANSIENT))),
                            "failed": int(np.sum(smask & (st == CH_STATE_FAILED))),
                            "held": int(np.sum(smask & rch["is_held"])),
                            "phys_sup": int(np.sum(smask & rch["phys_sup"])),
                            "pulse": int(np.sum(smask & rch["pulse_train"])),
                            "drift": int(np.sum(smask & rch["drift_bad"])),
                            "disc": int(np.sum(smask & rch["is_disconnected"])),
                            "sqi_sum": float(np.sum(np.where(smask, rch["sqi"], 0.0))),
                            "fa_ep": fa_ep,
                            "sw_cnt": sw_cnt,
                        }
                v_stats[sname] = s_entry
            per_var_case[vname] = v_stats

        case_stats[int(cid)] = per_var_case

        # Match any 560-benchmark records belonging to this case
        for bitem in bench_by_case.get(int(cid), []):
            seg_m = seg == int(bitem["seg"])
            cand_idx = np.flatnonzero(seg_m)
            if len(cand_idx) == 0:
                continue
            rel_idx = int(np.argmin(np.abs(t_pc[cand_idx] - float(bitem["t_pc_s"]))))
            e_idx = int(cand_idx[rel_idx])
            if abs(float(t_pc[e_idx]) - float(bitem["t_pc_s"])) > 1.25:
                continue
            ev_ch = str(bitem["eval_ch"])

            # Find trailing post-window epochs inside same segment up to +15s (30 epochs) for Q9 trajectory
            post_mask = (seg == int(bitem["seg"])) & (np.arange(len(seg)) >= e_idx) & (np.arange(len(seg)) <= e_idx + 30)
            post_rel_t = t_pc[post_mask] - t_pc[e_idx]

            item_out: Dict[str, Any] = dict(bitem)
            item_out["matched_epoch"] = e_idx
            item_out["variants"] = {}
            for vname in VARIANT_NAMES:
                rch = var_results_ch[vname][ev_ch]
                st_post = rch["channel_state"][post_mask]
                val_post = rch["valid"][post_mask]
                sqi_post = rch["sqi"][post_mask]
                rec_normal = np.flatnonzero((st_post == CH_STATE_NORMAL) & val_post)
                rec_sqi70 = np.flatnonzero(sqi_post >= 70.0)
                item_out["variants"][vname] = {
                    "sqi": float(rch["sqi"][e_idx]),
                    "q_inst": float(rch["q_inst"][e_idx]),
                    "valid": bool(rch["valid"][e_idx]),
                    "state": int(rch["channel_state"][e_idx]),
                    "phys_sup": bool(rch["phys_sup"][e_idx]),
                    "pulse": bool(rch["pulse_train"][e_idx]),
                    "drift": bool(rch["drift_bad"][e_idx]),
                    "disc": bool(rch["is_disconnected"][e_idx]),
                    "hard_bad": bool(rch["hard_bad"][e_idx]),
                    "post_rec_normal_s": float(post_rel_t[rec_normal[0]]) if len(rec_normal) else None,
                    "post_rec_sqi70_s": float(post_rel_t[rec_sqi70[0]]) if len(rec_sqi70) else None,
                }
            bench_preds.append(item_out)

    return {"case_stats": case_stats, "bench_preds": bench_preds}


def _bootstrap_ratio_ci(
    subj_num: np.ndarray,
    subj_den: np.ndarray,
    boot_idx: np.ndarray,
    scale: float = 100.0,
) -> Tuple[float, float, float]:
    """Exact subject-clustered bootstrap CI for cluster ratio sum(num)/sum(den)."""
    tot_d = float(np.sum(subj_den))
    if tot_d <= 0.0:
        return float("nan"), float("nan"), float("nan")
    est = float(np.sum(subj_num)) / tot_d * scale
    b_n = np.sum(subj_num[boot_idx], axis=1)
    b_d = np.sum(subj_den[boot_idx], axis=1)
    valid_b = b_d > 0
    if not np.any(valid_b):
        return est, est, est
    vals = (b_n[valid_b] / b_d[valid_b]) * scale
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)


def _aggregate_train658_with_bootstrap(
    all_case_stats: Dict[int, Dict[str, Any]],
    subj_map: Dict[int, str],
    n_boot: int = 2000,
    seed: int = 20261115,
) -> Dict[str, Any]:
    """Group cases by unique subject_id and run 2000x subject-clustered bootstrap 95% CIs."""
    subj_to_cases: Dict[str, List[int]] = {}
    for cid in sorted(all_case_stats.keys()):
        sid = subj_map.get(int(cid), f"CASE_{cid}")
        subj_to_cases.setdefault(sid, []).append(int(cid))
    subjs = sorted(subj_to_cases.keys())
    n_s = len(subjs)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_s, size=(n_boot, n_s))

    summary: Dict[str, Any] = {"n_cases": len(all_case_stats), "n_subjects": n_s, "n_boot": n_boot, "variants": {}}

    for vname in VARIANT_NAMES:
        v_out: Dict[str, Any] = {}
        for sname in STRATA_NAMES:
            s_out: Dict[str, Any] = {}
            n_tot = int(sum(all_case_stats[c][vname][sname]["n"] for c in all_case_stats))
            s_out["n_epochs"] = n_tot
            for ch in ("ch1", "ch2"):
                den = np.zeros(n_s, dtype=np.float64)
                nums: Dict[str, np.ndarray] = {
                    k: np.zeros(n_s, dtype=np.float64)
                    for k in ("valid", "normal", "transient", "failed", "held", "phys_sup", "pulse", "drift", "disc", "sqi_sum", "fa_ep", "sw_cnt")
                }
                for si, sid in enumerate(subjs):
                    for cid in subj_to_cases[sid]:
                        st_c = all_case_stats[cid][vname][sname]
                        den[si] += float(st_c["n"])
                        cch = st_c[ch]
                        for k in nums:
                            nums[k][si] += float(cch[k])

                ch_res: Dict[str, Any] = {}
                for rate_key in ("valid", "normal", "transient", "failed", "phys_sup", "pulse", "drift", "disc"):
                    est, lo, hi = _bootstrap_ratio_ci(nums[rate_key], den, boot_idx, scale=100.0)
                    ch_res[f"{rate_key}_pct"] = {"est": est, "ci95": [lo, hi]}
                est_q, lo_q, hi_q = _bootstrap_ratio_ci(nums["sqi_sum"], den, boot_idx, scale=1.0)
                ch_res["mean_sqi"] = {"est": est_q, "ci95": [lo_q, hi_q]}
                if sname in ("D90_ALL", "DS15_60_80", "WARM_ALL"):
                    hrs = den / 7200.0  # 1 hour = 7200 0.5s epochs
                    est_fa, lo_fa, hi_fa = _bootstrap_ratio_ci(nums["fa_ep"], hrs, boot_idx, scale=1.0)
                    est_sw, lo_sw, hi_sw = _bootstrap_ratio_ci(nums["sw_cnt"], hrs, boot_idx, scale=1.0)
                    ch_res["fa_episodes_per_hr"] = {"est": est_fa, "ci95": [lo_fa, hi_fa]}
                    ch_res["state_switches_per_hr"] = {"est": est_sw, "ci95": [lo_sw, hi_sw]}
                s_out[ch] = ch_res

            # Ch1 - Ch2 symmetry difference with subject-clustered CI
            diff_metrics: Dict[str, Any] = {}
            den_arr = np.zeros(n_s, dtype=np.float64)
            v1_arr = np.zeros(n_s, dtype=np.float64)
            v2_arr = np.zeros(n_s, dtype=np.float64)
            n1_arr = np.zeros(n_s, dtype=np.float64)
            n2_arr = np.zeros(n_s, dtype=np.float64)
            for si, sid in enumerate(subjs):
                for cid in subj_to_cases[sid]:
                    st_c = all_case_stats[cid][vname][sname]
                    den_arr[si] += float(st_c["n"])
                    v1_arr[si] += float(st_c["ch1"]["valid"])
                    v2_arr[si] += float(st_c["ch2"]["valid"])
                    n1_arr[si] += float(st_c["ch1"]["normal"])
                    n2_arr[si] += float(st_c["ch2"]["normal"])
            for dkey, a1, a2 in (("valid_diff_ch1_minus_ch2_pct", v1_arr, v2_arr), ("normal_diff_ch1_minus_ch2_pct", n1_arr, n2_arr)):
                est, lo, hi = _bootstrap_ratio_ci(a1 - a2, den_arr, boot_idx, scale=100.0)
                diff_metrics[dkey] = {"est": est, "ci95": [lo, hi]}
            s_out["symmetry_diff"] = diff_metrics
            v_out[sname] = s_out
        summary["variants"][vname] = v_out
    return summary


def _summarize_blinded_benchmark(bench_preds: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize B0..B5 on the 560 blinded raw 128 Hz physical segments by Q1..Q9."""
    out: Dict[str, Any] = {"n_matched": len(bench_preds), "variants": {}}
    # Also tabulate ch_counts and morph_ref_counts
    cls_counts: Dict[str, int] = {}
    for b in bench_preds:
        c = str(b["morph_ref_label"])
        cls_counts[c] = cls_counts.get(c, 0) + 1
    out["class_counts"] = {c: cls_counts.get(c, 0) for c in CLASS_ORDER}

    for vname in VARIANT_NAMES:
        v_out: Dict[str, Any] = {"by_class": {}, "subgroups": {}}
        for cls_c in CLASS_ORDER:
            sub = [b for b in bench_preds if str(b["morph_ref_label"]) == cls_c]
            n = len(sub)
            if n == 0:
                v_out["by_class"][cls_c] = {"n": 0}
                continue
            vals = [b["variants"][vname] for b in sub]
            sts = np.array([x["state"] for x in vals], dtype=np.int32)
            vlds = np.array([x["valid"] for x in vals], dtype=bool)
            sqis = np.array([x["sqi"] for x in vals], dtype=np.float64)
            psups = np.array([x["phys_sup"] for x in vals], dtype=bool)
            rec_n = [x["post_rec_normal_s"] for x in vals if x["post_rec_normal_s"] is not None]
            entry: Dict[str, Any] = {
                "n": n,
                "normal_pct": float(np.mean(sts == CH_STATE_NORMAL) * 100.0),
                "transient_pct": float(np.mean(sts == CH_STATE_TRANSIENT) * 100.0),
                "failed_pct": float(np.mean(sts == CH_STATE_FAILED) * 100.0),
                "non_normal_pct": float(np.mean(sts != CH_STATE_NORMAL) * 100.0),
                "valid_pct": float(np.mean(vlds) * 100.0),
                "phys_sup_pct": float(np.mean(psups) * 100.0),
                "mean_sqi": float(np.mean(sqis)),
                "median_sqi": float(np.median(sqis)),
            }
            if cls_c == "Q9":
                entry["post_recover_within_15s_pct"] = float(len(rec_n) / n * 100.0)
                entry["median_post_recover_s"] = float(np.median(rec_n)) if rec_n else None
            v_out["by_class"][cls_c] = entry

        # Targeted subgroups for Q1 Shallow vs Calm, Q1 Ch1 vs Ch2, and Q2 std <= 4.5 uV
        q1_sub = [b for b in bench_preds if str(b["morph_ref_label"]) == "Q1"]
        for sname, sfilter in (
            ("Q1_Calm", [b for b in q1_sub if b["sampling_bucket"] == "B_Q1_Calm"]),
            ("Q1_ShallowEdge", [b for b in q1_sub if b["sampling_bucket"] in ("B_Q1_ShallowEdge", "E29A2_COORD_ONLY")]),
            ("Q1_ch1", [b for b in q1_sub if b["eval_ch"] == "ch1"]),
            ("Q1_ch2", [b for b in q1_sub if b["eval_ch"] == "ch2"]),
            ("Q2_LowAmp_le45", [b for b in bench_preds if str(b["morph_ref_label"]) == "Q2" and float(b["t0_std_uv"]) <= 4.5]),
            ("HardFault_Q3_Q4_Q6", [b for b in bench_preds if str(b["morph_ref_label"]) in ("Q3", "Q4", "Q6")]),
        ):
            if not sfilter:
                v_out["subgroups"][sname] = {"n": 0}
                continue
            vals = [b["variants"][vname] for b in sfilter]
            sts = np.array([x["state"] for x in vals], dtype=np.int32)
            vlds = np.array([x["valid"] for x in vals], dtype=bool)
            sqis = np.array([x["sqi"] for x in vals], dtype=np.float64)
            v_out["subgroups"][sname] = {
                "n": len(sfilter),
                "normal_pct": float(np.mean(sts == CH_STATE_NORMAL) * 100.0),
                "transient_pct": float(np.mean(sts == CH_STATE_TRANSIENT) * 100.0),
                "failed_pct": float(np.mean(sts == CH_STATE_FAILED) * 100.0),
                "valid_pct": float(np.mean(vlds) * 100.0),
                "mean_sqi": float(np.mean(sqis)),
            }
        out["variants"][vname] = v_out
    return out


def _select_injection_cases(cache_dir: Path, vital_dir: Path, inj_cache_path: Path, train_ids: List[int]) -> List[Dict[str, Any]]:
    """Select 32 clean + 6 genuine BSR Train 658 cases and cache 180s 128Hz windows locally."""
    if inj_cache_path.exists():
        z = np.load(inj_cache_path, allow_pickle=False)
        items = []
        for i in range(len(z["caseid"])):
            items.append(
                {
                    "caseid": int(z["caseid"][i]),
                    "group": str(z["group"][i]),
                    "eeg1": z["eeg1"][i].astype(np.float64),
                    "eeg2": z["eeg2"][i].astype(np.float64),
                }
            )
        print(f"[Inject] Loaded {len(items)} cached 180s real 128Hz cases from {inj_cache_path}")
        return items

    feat_dir = cache_dir / "features"
    rng = np.random.default_rng(20261116)
    shuffled = list(train_ids)
    rng.shuffle(shuffled)

    need_samples = int(190.0 * FS_HZ)  # 190s (first 90s warmup/pre, 30s fault [90..120], 60s recovery [120..180], +10s buffer)
    clean_cands: List[Tuple[int, int, float]] = []
    bsr_cands: List[Tuple[int, int, float]] = []

    for cid in shuffled:
        if len(clean_cands) >= 48 and len(bsr_cands) >= 12:
            break
        npz_path = feat_dir / f"{cid:04d}.npz"
        if not npz_path.exists():
            continue
        z = np.load(npz_path)
        x = z["x"]
        t_pc = z["time"][:, 0]
        seg_id = z["seg_id"]
        dsqi = x[:, COL_IDX["dev_sqi"]]
        dsr = x[:, COL_IDX["dev_sr"]]
        ob1 = x[:, COL_IDX["openbsr_ch1"]]
        ob2 = x[:, COL_IDX["openbsr_ch2"]]
        s1 = x[:, COL_IDX["std_2s_ch1"]]
        s2 = x[:, COL_IDX["std_2s_ch2"]]
        hf1 = x[:, COL_IDX["hf_47_63_frac_ch1"]]
        hf2 = x[:, COL_IDX["hf_47_63_frac_ch2"]]

        for sid in np.unique(seg_id):
            m = seg_id == sid
            idx = np.flatnonzero(m)
            if len(idx) < 420:  # >= 210s contiguous
                continue
            # Scan 190s (380 epochs) stride windows with DevSQI >= 90 & quiet baselines
            sq_w = dsqi[idx]
            sr_w = dsr[idx]
            if len(clean_cands) < 48:
                for p0 in range(30, len(idx) - 390, 120):
                    sl = idx[p0 : p0 + 380]
                    if (
                        np.all(np.isfinite(sq_w[p0 : p0 + 380]))
                        and float(np.mean(sq_w[p0 : p0 + 380] >= 90.0)) >= 0.98
                        and float(np.median(s1[sl])) >= 8.0 and float(np.median(s1[sl])) <= 32.0
                        and float(np.median(s2[sl])) >= 8.0 and float(np.median(s2[sl])) <= 32.0
                        and float(np.max(hf1[sl])) < 0.08 and float(np.max(hf2[sl])) < 0.08
                    ):
                        clean_cands.append((int(cid), int(sid), float(t_pc[idx[p0]])))
                        break
            if len(bsr_cands) < 12:
                for p0 in range(30, len(idx) - 390, 90):
                    sl = idx[p0 : p0 + 380]
                    pre_sl = idx[p0 + 120 : p0 + 185]  # around T1=90s!
                    if (
                        np.all(np.isfinite(sq_w[p0 : p0 + 380]))
                        and float(np.mean(sq_w[p0 : p0 + 380] >= 80.0)) >= 0.90
                        and np.any(np.isfinite(dsr[pre_sl]))
                        and float(np.nanmedian(dsr[pre_sl])) >= 12.0
                        and float(np.nanmedian(ob1[pre_sl])) >= 8.0
                        and float(np.nanmedian(ob2[pre_sl])) >= 8.0
                        and float(np.max(hf1[sl])) < 0.10 and float(np.max(hf2[sl])) < 0.10
                    ):
                        bsr_cands.append((int(cid), int(sid), float(t_pc[idx[p0]])))
                        break

    selected_items: List[Dict[str, Any]] = []
    for grp_name, cand_list, target_n in (("clean_eeg", clean_cands, 32), ("bsr_eeg", bsr_cands, 6)):
        cnt = 0
        for cid, sid, t0 in cand_list:
            if cnt >= target_n:
                break
            vp = vital_dir / f"{cid:04d}.vital"
            if not vp.exists():
                continue
            try:
                vf = vitaldb.VitalFile(str(vp), track_names=["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
                segs, _ = stitch_dual_eeg_segments(vf.trks.get("BIS/EEG1_WAV"), vf.trks.get("BIS/EEG2_WAV"), float(vf.dtstart), fs=FS_HZ)
            except Exception:
                continue
            s_obj = next((s for s in segs if int(s.seg_id) == sid), None)
            if s_obj is None or s_obj.n_epochs == 0:
                continue
            e0 = int(np.argmin(np.abs(s_obj.t_pc - t0)))
            i0 = max(0, 607 + e0 * 64 - 607)
            i1 = i0 + need_samples
            if i1 > len(s_obj.eeg1):
                continue
            w1 = s_obj.eeg1[i0:i1]
            w2 = s_obj.eeg2[i0:i1]
            if np.all(np.isfinite(w1)) and np.all(np.isfinite(w2)):
                selected_items.append({"caseid": cid, "group": grp_name, "eeg1": w1.astype(np.float64), "eeg2": w2.astype(np.float64)})
                cnt += 1
        print(f"[Inject] Extracted {cnt}/{target_n} real 128Hz 190s windows for {grp_name}")

    inj_cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        inj_cache_path,
        caseid=np.array([x["caseid"] for x in selected_items], dtype=np.int32),
        group=np.array([x["group"] for x in selected_items]),
        eeg1=np.stack([x["eeg1"] for x in selected_items], axis=0).astype(np.float32),
        eeg2=np.stack([x["eeg2"] for x in selected_items], axis=0).astype(np.float32),
    )
    return selected_items


def _inject_fault_waveform(sig: np.ndarray, fault_type: str, t1_s: float = 90.0, t2_s: float = 120.0, seed: int = 0) -> np.ndarray:
    """Inject realistic 128 Hz physical fault strictly inside [t1_s, t2_s] while preserving clean signal elsewhere."""
    out = np.asarray(sig, dtype=np.float64).copy()
    i1 = int(round(t1_s * FS_HZ))
    i2 = int(round(t2_s * FS_HZ))
    m = i2 - i1
    rng = np.random.default_rng(seed)
    t_loc = np.arange(m, dtype=np.float64) / FS_HZ

    if fault_type == "F1_Flatline_Disconnect":
        out[i1:i2] = 0.0
    elif fault_type == "F2_OpenLead_White_08uV":
        # Open-lead 0.8 uV RMS broadband thermal noise (no cortical 1/f structure)
        wn = rng.normal(0.0, 0.8, size=m)
        out[i1:i2] = wn
    elif fault_type == "F3_DigitalFreeze":
        # Hardware cable sample-hold stuck at sample i1
        out[i1:i2] = out[i1]
    elif fault_type == "F4_ADC_Saturation":
        # Alternating rail clipping +/- 2600 uV
        square = np.where((np.arange(m) // 16) % 2 == 0, 2600.0, -2600.0)
        out[i1:i2] = square
    elif fault_type == "F5_Electrocautery_HF":
        # High-frequency broadband electrocautery interference overlapping underlying signal
        cautery = 75.0 * np.sin(2.0 * np.pi * 53.0 * t_loc) + 55.0 * np.sin(2.0 * np.pi * 59.0 * t_loc) + rng.normal(0.0, 40.0, size=m)
        out[i1:i2] = out[i1:i2] + cautery
    elif fault_type == "F6_Powerline_60Hz":
        # Strong sinusoidal 60 Hz mains contamination
        out[i1:i2] = out[i1:i2] + 110.0 * np.sin(2.0 * np.pi * 60.0 * t_loc)
    elif fault_type == "F7_Periodic_Pulse":
        # Reversible 1.2 Hz sharp bipolar artifact pulses (~80 ms width, +/-240 uV) ending cleanly at t2
        step = int(round(0.85 * FS_HZ))
        for p in range(i1 + 8, i2 - 12, step):
            out[p : p + 3] += 240.0
            out[p + 3 : p + 6] -= 220.0
    elif fault_type == "F8_Drift_Motion_Step":
        # Reversible baseline DC step +180 uV & 0.3 Hz slow motion sway ending cleanly at t2
        out[i1:i2] = out[i1:i2] + 180.0 + 130.0 * np.sin(2.0 * np.pi * 0.30 * t_loc)
    else:
        raise ValueError(f"Unknown fault_type={fault_type!r}")
    return out


def run_injection_and_symmetry_benchmark(
    items: List[Dict[str, Any]],
    out_dir: Path,
) -> Dict[str, Any]:
    """Run real 128Hz F1..F8 injection on Ch1 & Ch2 symmetrically + 5-timestamp audit + bitwise swap test."""
    T1, T2 = 90.0, 120.0
    cfg = E30Config.from_baseline_configs(bsr_fast_onset_mode="single_ch")
    b0_qcfg = cfg.quality_cfg

    # 1. Strict B4 Bitwise Channel-Swap Isomorphism Check on F1..F8 (using real case 0)
    ex_case = items[0]
    swap_max_diffs: Dict[str, Dict[str, float]] = {}
    for f_i, ftype in enumerate(FAULT_TYPES):
        inj_a = _inject_fault_waveform(ex_case["eeg1"], ftype, T1, T2, seed=5000 + f_i)
        feats_ab = extract_eeg_only_feature_dict(_SimpleTrack(inj_a), _SimpleTrack(ex_case["eeg2"]), 0.0, case_id=ex_case["caseid"])
        feats_ba = extract_eeg_only_feature_dict(_SimpleTrack(ex_case["eeg2"]), _SimpleTrack(inj_a), 0.0, case_id=ex_case["caseid"])

        cf_1 = extract_single_channel_features(feats_ab, "ch1")
        cf_2 = extract_single_channel_features(feats_ba, "ch2")
        starts1, ends1 = compute_segment_boundaries(cf_1["caseid"], cf_1["seg"])
        starts2, ends2 = compute_segment_boundaries(cf_2["caseid"], cf_2["seg"])

        iq1 = compute_instant_channel_quality(cf_1, "ch", cfg.base_rule_cfg)
        iq2 = compute_instant_channel_quality(cf_2, "ch", cfg.base_rule_cfg)
        hb1 = np.asarray(iq1["hard_bad"], dtype=bool)
        hb2 = np.asarray(iq2["hard_bad"], dtype=bool)
        b1 = run_openbsr_state_machine(cf_1["caseid"], cf_1["seg"], cf_1["openbsr_map_ch"], cf_1["openbsr_ch"], cf_1["valid_psd_cnt_ob_ch"], cf_1["c1_ob_ch"], cf_1["c2_ob_ch"], cf_1["c3_ob_ch"], invalid_bsr_mask=hb1, hold_isoelectric=cfg.hold_isoelectric, max_hold_epochs=cfg.max_hold_epochs)
        b2 = run_openbsr_state_machine(cf_2["caseid"], cf_2["seg"], cf_2["openbsr_map_ch"], cf_2["openbsr_ch"], cf_2["valid_psd_cnt_ob_ch"], cf_2["c1_ob_ch"], cf_2["c2_ob_ch"], cf_2["c3_ob_ch"], invalid_bsr_mask=hb2, hold_isoelectric=cfg.hold_isoelectric, max_hold_epochs=cfg.max_hold_epochs)

        swap_max_diffs[ftype] = {}
        for vname in VARIANT_NAMES:
            r1 = evaluate_sqi_variant(cf_1, "ch", np.asarray(b1["bsr_clean"], dtype=np.float64), vname, b0_cfg=b0_qcfg)
            r2 = evaluate_sqi_variant(cf_2, "ch", np.asarray(b2["bsr_clean"], dtype=np.float64), vname, b0_cfg=b0_qcfg)
            d_sqi = float(np.max(np.abs(r1["sqi"] - r2["sqi"])))
            d_st = int(np.max(np.abs(r1["channel_state"] - r2["channel_state"])))
            swap_max_diffs[ftype][vname] = {"max_abs_sqi_diff": d_sqi, "max_state_diff": float(d_st)}
            assert d_sqi == 0.0 and d_st == 0, f"B4 Symmetry failure on {ftype}/{vname}: sqi_diff={d_sqi}, st_diff={d_st}"
    print("[Symmetry] Bitwise channel-swap isomorphism passed cleanly (0.0 diff across ALL B0..B5 & F1..F8)!")

    # 2. Full 38 real-case symmetric evaluation across Ch1-injected and Ch2-injected
    records: List[Dict[str, Any]] = []
    example_traces: Dict[str, Any] = {}
    t_start = time.time()

    for idx_case, it in enumerate(items):
        cid = it["caseid"]
        grp = it["group"]
        e1_clean, e2_clean = it["eeg1"], it["eeg2"]

        for f_i, ftype in enumerate(FAULT_TYPES):
            for inj_ch in ("ch1", "ch2"):
                if inj_ch == "ch1":
                    w1 = _inject_fault_waveform(e1_clean, ftype, T1, T2, seed=10000 + cid * 10 + f_i)
                    w2 = e2_clean
                else:
                    w1 = e1_clean
                    w2 = _inject_fault_waveform(e2_clean, ftype, T1, T2, seed=10000 + cid * 10 + f_i)

                feats = extract_eeg_only_feature_dict(_SimpleTrack(w1), _SimpleTrack(w2), 0.0, case_id=cid)
                cf = extract_single_channel_features(feats, inj_ch)
                t_ep = cf["seg_elapsed_s"]

                iq = compute_instant_channel_quality(cf, "ch", cfg.base_rule_cfg)
                hb = np.asarray(iq["hard_bad"], dtype=bool)
                bsr_fsm = run_openbsr_state_machine(
                    cf["caseid"], cf["seg"], cf["openbsr_map_ch"], cf["openbsr_ch"], cf["valid_psd_cnt_ob_ch"],
                    cf["c1_ob_ch"], cf["c2_ob_ch"], cf["c3_ob_ch"],
                    invalid_bsr_mask=hb, hold_isoelectric=cfg.hold_isoelectric, max_hold_epochs=cfg.max_hold_epochs,
                )
                bsr_clean = np.asarray(bsr_fsm["bsr_clean"], dtype=np.float64)

                # Define T4_raw_clear_s strictly from raw physical feature bounds returning clean after T2
                # Note: 2s sliding feature window ends at t_ep, so T2+2s is physical feature clearing time!
                raw_std = cf["std_2s_ch"]
                raw_ptp = cf["ptp_2s_ch"]
                raw_ad = cf["absdiff_p99_ch"]
                raw_rep = cf["repeat_frac_ch"]
                raw_hf = cf["hf_47_63_frac_ch"]
                raw_line = cf["line50_60_frac_ch"]
                raw_dc = cf["raw_dc_abs_ch"]
                dc_prev = np.r_[raw_dc[0], raw_dc[:-1]]
                raw_dc_step = np.abs(raw_dc - dc_prev)
                raw_clean = (
                    (raw_std >= 1.5 if grp == "bsr_eeg" else raw_std >= 2.2)
                    & (raw_ptp < 220.0)
                    & (raw_ad < 32.0)
                    & (raw_rep < 0.15)
                    & (raw_hf < 0.12)
                    & (raw_line < 0.10)
                    & (raw_dc_step < 75.0)
                )
                def _first_sustained(cond: np.ndarray, t_lo: float, t_hi: float, req_ep: int) -> Optional[float]:
                    w = np.flatnonzero((t_ep >= t_lo) & (t_ep <= t_hi))
                    if len(w) < req_ep:
                        return None
                    c_sub = cond[w].tolist()
                    streak = 0
                    for j, flag in enumerate(c_sub):
                        if flag:
                            streak += 1
                            if streak >= req_ep:
                                return float(t_ep[w[j - req_ep + 1]])
                        else:
                            streak = 0
                    return None

                t4_raw_s = _first_sustained(raw_clean, T2, T2 + 45.0, req_ep=6)
                if t4_raw_s is None:
                    t4_raw_s = float(T2 + 2.0)

                m_pre = (t_ep >= 40.0) & (t_ep < T1)
                m_fault_core = (t_ep >= T1 + 2.5) & (t_ep <= T2)
                m_fault_full = (t_ep >= T1) & (t_ep <= T2 + 3.0)

                for vname in VARIANT_NAMES:
                    r = evaluate_sqi_variant(cf, "ch", bsr_clean, vname, b0_cfg=b0_qcfg)
                    st = r["channel_state"]
                    vld = r["valid"]
                    sqi = r["sqi"]

                    det_any = np.flatnonzero(m_fault_full & (st != CH_STATE_NORMAL))
                    det_fail = np.flatnonzero(m_fault_full & (st == CH_STATE_FAILED))
                    t_det_any = float(t_ep[det_any[0]]) if len(det_any) else None
                    t_det_fail = float(t_ep[det_fail[0]]) if len(det_fail) else None

                    # 5 timestamps after T2 using sustained 5.0s (10-epoch) clean verification:
                    # T5b: first epoch >= T2 where channel enters sustained NORMAL & valid (>= 5.0s)
                    # T5a: first epoch >= T2 where SQI stays >= 70.0 continuously (>= 5.0s)
                    # T3:  detector alarm end immediately preceding T5b
                    is_ok = (st == CH_STATE_NORMAL) & vld
                    t5b_reenable_s = _first_sustained(is_ok, T2, T2 + 45.0, req_ep=10)
                    t5a_sqi70_s = _first_sustained(sqi >= 70.0, T2, T2 + 45.0, req_ep=10)
                    t3_alarm_end_s = max(float(T2), (t5b_reenable_s - 0.5) if t5b_reenable_s is not None else float(T2 + 45.0))

                    records.append(
                        {
                            "caseid": cid,
                            "group": grp,
                            "fault": ftype,
                            "inj_ch": inj_ch,
                            "variant": vname,
                            "pre_normal_pct": float(np.mean(st[m_pre] == CH_STATE_NORMAL) * 100.0),
                            "pre_valid_pct": float(np.mean(vld[m_pre]) * 100.0),
                            "core_non_normal_pct": float(np.mean(st[m_fault_core] != CH_STATE_NORMAL) * 100.0),
                            "core_failed_pct": float(np.mean(st[m_fault_core] == CH_STATE_FAILED) * 100.0),
                            "core_invalid_pct": float(np.mean(~vld[m_fault_core]) * 100.0),
                            "core_mean_sqi": float(np.mean(sqi[m_fault_core])),
                            "t1_s": T1,
                            "t2_s": T2,
                            "t_det_any_s": t_det_any,
                            "t_det_fail_s": t_det_fail,
                            "det_delay_s": (t_det_any - T1) if t_det_any is not None else None,
                            "t3_alarm_end_s": t3_alarm_end_s,
                            "t4_raw_clear_s": t4_raw_s,
                            "t5a_sqi70_s": t5a_sqi70_s,
                            "t5b_reenable_s": t5b_reenable_s,
                            "rec_lag_t5b_minus_t2_s": (t5b_reenable_s - T2) if t5b_reenable_s is not None else None,
                            "tail_lag_t5b_minus_t4_s": (t5b_reenable_s - t4_raw_s) if t5b_reenable_s is not None else None,
                        }
                    )

                    # Save representative trace examples (clean case 0 F1/F7 + first BSR case F2_OpenLead_White_08uV)
                    ekey = f"{ftype}_{grp}"
                    if inj_ch == "ch1" and (
                        (idx_case == 0 and ftype in ("F1_Flatline_Disconnect", "F7_Periodic_Pulse"))
                        or (grp == "bsr_eeg" and ftype == "F2_OpenLead_White_08uV")
                    ):
                        if ekey not in example_traces:
                            example_traces[ekey] = {"caseid": cid, "t_ep": t_ep.tolist(), "bsr_clean": bsr_clean.tolist(), "variants": {}}
                        if example_traces[ekey]["caseid"] == cid:
                            example_traces[ekey]["variants"][vname] = {
                                "sqi": sqi.tolist(),
                                "state": st.tolist(),
                                "valid": vld.tolist(),
                            }

        if (idx_case + 1) % 10 == 0 or (idx_case + 1) == len(items):
            print(f"[Inject] Processed {idx_case + 1}/{len(items)} cases ({time.time() - t_start:.1f}s)")

    # Aggregate records cleanly by fault x group x variant (and check Ch1 vs Ch2 parity!)
    agg: Dict[str, Any] = {"bitwise_swap_diffs": swap_max_diffs, "by_fault": {}, "symmetry_ch1_vs_ch2": {}, "example_traces": example_traces}
    for grp_filter in ("all", "clean_eeg", "bsr_eeg"):
        for ftype in FAULT_TYPES:
            if grp_filter == "bsr_eeg" and ftype != "F2_OpenLead_White_08uV":
                continue
            key = f"{ftype}__{grp_filter}" if grp_filter != "all" else ftype
            agg["by_fault"][key] = {}
            for vname in VARIANT_NAMES:
                sub = [
                    r for r in records
                    if r["fault"] == ftype and r["variant"] == vname and (grp_filter == "all" or r["group"] == grp_filter)
                ]
                if not sub:
                    continue
                det_dels = [r["det_delay_s"] for r in sub if r["det_delay_s"] is not None]
                rec_lags = [r["rec_lag_t5b_minus_t2_s"] for r in sub if r["rec_lag_t5b_minus_t2_s"] is not None]
                tail_lags = [r["tail_lag_t5b_minus_t4_s"] for r in sub if r["tail_lag_t5b_minus_t4_s"] is not None]
                t3s = [r["t3_alarm_end_s"] for r in sub]
                t4s = [r["t4_raw_clear_s"] for r in sub]
                t5as = [r["t5a_sqi70_s"] for r in sub if r["t5a_sqi70_s"] is not None]
                t5bs = [r["t5b_reenable_s"] for r in sub if r["t5b_reenable_s"] is not None]
                agg["by_fault"][key][vname] = {
                    "n_trials": len(sub),
                    "pre_normal_pct": float(np.mean([r["pre_normal_pct"] for r in sub])),
                    "core_non_normal_pct": float(np.mean([r["core_non_normal_pct"] for r in sub])),
                    "core_failed_pct": float(np.mean([r["core_failed_pct"] for r in sub])),
                    "core_invalid_pct": float(np.mean([r["core_invalid_pct"] for r in sub])),
                    "core_mean_sqi": float(np.mean([r["core_mean_sqi"] for r in sub])),
                    "detect_rate_pct": float(len(det_dels) / len(sub) * 100.0),
                    "det_delay_med_s": float(np.median(det_dels)) if det_dels else None,
                    "t3_alarm_end_med_s": float(np.median(t3s)),
                    "t4_raw_clear_med_s": float(np.median(t4s)),
                    "t5a_sqi70_med_s": float(np.median(t5as)) if t5as else None,
                    "t5b_reenable_med_s": float(np.median(t5bs)) if t5bs else None,
                    "rec_lag_t5b_t2_med_s": float(np.median(rec_lags)) if rec_lags else None,
                    "tail_lag_t5b_t4_med_s": float(np.median(tail_lags)) if tail_lags else None,
                    "recovery_within_45s_pct": float(len(t5bs) / len(sub) * 100.0),
                }

    # Summarize Ch1-injected vs Ch2-injected paired symmetry across all 8 faults
    for vname in VARIANT_NAMES:
        agg["symmetry_ch1_vs_ch2"][vname] = {}
        for ftype in FAULT_TYPES:
            s1 = [r for r in records if r["fault"] == ftype and r["variant"] == vname and r["inj_ch"] == "ch1"]
            s2 = [r for r in records if r["fault"] == ftype and r["variant"] == vname and r["inj_ch"] == "ch2"]
            l1 = [r["rec_lag_t5b_minus_t2_s"] for r in s1 if r["rec_lag_t5b_minus_t2_s"] is not None]
            l2 = [r["rec_lag_t5b_minus_t2_s"] for r in s2 if r["rec_lag_t5b_minus_t2_s"] is not None]
            agg["symmetry_ch1_vs_ch2"][vname][ftype] = {
                "ch1_core_non_normal_pct": float(np.mean([r["core_non_normal_pct"] for r in s1])),
                "ch2_core_non_normal_pct": float(np.mean([r["core_non_normal_pct"] for r in s2])),
                "ch1_core_failed_pct": float(np.mean([r["core_failed_pct"] for r in s1])),
                "ch2_core_failed_pct": float(np.mean([r["core_failed_pct"] for r in s2])),
                "ch1_rec_lag_med_s": float(np.median(l1)) if l1 else None,
                "ch2_rec_lag_med_s": float(np.median(l2)) if l2 else None,
            }
    return agg


def _plot_e30b_figures(
    fig_dir: Path,
    train_summary: Dict[str, Any],
    blind_summary: Dict[str, Any],
    inj_summary: Dict[str, Any],
) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)
    short_names = ["B0 基线", "B1 去HF软惩", "B2 去漂移硬切", "B3 去脉冲软惩", "B4 浅麻保护", "B5 E30-B推荐"]

    # Figure 1: 560-segment Blinded Physical Benchmark (Q1..Q9 Retention / Detection / SQI)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    cls_labels = [
        ("Q1", "Q1 正常连续EEG (N)", "normal_pct"),
        ("Q2", "Q2 生理BSR (N)", "valid_pct"),
        ("Q3", "Q3 断线/脱落 (F)", "failed_pct"),
        ("Q4", "Q4 饱和/冻结 (F)", "failed_pct"),
        ("Q5", "Q5 周期脉冲 (!N)", "non_normal_pct"),
        ("Q6", "Q6 电刀/强工频 (!N)", "non_normal_pct"),
        ("Q7", "Q7 漂移/运动 (!N)", "non_normal_pct"),
        ("Q8", "Q8 额肌肌电 (SQI)", "mean_sqi"),
        ("Q9", "Q9 恢复阶段 (N)", "normal_pct"),
    ]
    mat = np.zeros((len(cls_labels), len(VARIANT_NAMES)), dtype=np.float64)
    for ri, (c, _, mk) in enumerate(cls_labels):
        for ci, vn in enumerate(VARIANT_NAMES):
            mat[ri, ci] = float(blind_summary["variants"][vn]["by_class"][c].get(mk, 0.0))

    im = axes[0].imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")
    axes[0].set_xticks(range(len(VARIANT_NAMES)))
    axes[0].set_xticklabels(short_names, rotation=20, ha="right", fontsize=9)
    axes[0].set_yticks(range(len(cls_labels)))
    axes[0].set_yticklabels([x[1] for x in cls_labels], fontsize=9)
    for ri in range(len(cls_labels)):
        for ci in range(len(VARIANT_NAMES)):
            v = mat[ri, ci]
            axes[0].text(ci, ri, f"{v:.1f}", ha="center", va="center", color="white" if v > 58 else "black", fontsize=8.5, fontweight="bold")
    axes[0].set_title("560 盲审真实 128 Hz 片段：九类物理信号准确率/均分矩阵\n(N=正常态%, F=失效态%, !N=识别出非正常%, SQI=均分)", fontsize=10.5, fontweight="bold")
    fig.colorbar(im, ax=axes[0], shrink=0.85, label="Percentage / Mean SQI")

    # Right subplot: Mean SQI across Q1..Q9 comparing B0 vs B2 vs B4 vs B5
    x_pos = np.arange(9)
    for vn, lbl, col, mk in (
        ("B0_Baseline_E29B", "B0 基线", "#6c757d", "o"),
        ("B2_NoDriftHardDrop", "B2 去漂移硬切", "#d97706", "s"),
        ("B4_ShallowProtect", "B4 浅麻保护", "#2563eb", "^"),
        ("B5_Proposed_E30B", "B5 E30-B推荐", "#dc2626", "D"),
    ):
        ys = [blind_summary["variants"][vn]["by_class"][c[0]]["mean_sqi"] for c in cls_labels]
        axes[1].plot(x_pos, ys, marker=mk, lw=2.0, label=lbl, color=col)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([c[0] for c in cls_labels], fontsize=9.5)
    axes[1].set_ylim(-5, 105)
    axes[1].set_ylabel("Mean SQI (0 - 100)", fontsize=10)
    axes[1].set_title("九类物理波形上的平均 SQI 区分度对比", fontsize=10.5, fontweight="bold")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "e30b_fig1_blinded_benchmark_heatmap.png", dpi=150)
    plt.close(fig)

    # Figure 2: Full Train 658 (658 subjects, ~15.8M epochs) Ablations & Ch1/Ch2 Symmetry
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    strata_show = [
        ("D90_ALL", "高质量脑电\n(DevSQI>90)"),
        ("DS15_60_80", "浅麻醉\n(BIS 60-80)"),
        ("DS15_80_100", "极浅麻醉/清醒\n(BIS 80-100)"),
        ("BSR_GENUINE", "生理性BSR\n(DevSR>5%)"),
    ]
    x = np.arange(len(strata_show))
    w = 0.13
    colors = ["#6c757d", "#64748b", "#d97706", "#059669", "#2563eb", "#dc2626"]
    for vi, vn in enumerate(VARIANT_NAMES):
        ests = [train_summary["variants"][vn][sk]["ch1"]["normal_pct"]["est"] for sk, _ in strata_show]
        err_lo = [ests[i] - train_summary["variants"][vn][strata_show[i][0]]["ch1"]["normal_pct"]["ci95"][0] for i in range(len(strata_show))]
        err_hi = [train_summary["variants"][vn][strata_show[i][0]]["ch1"]["normal_pct"]["ci95"][1] - ests[i] for i in range(len(strata_show))]
        axes[0].bar(x + (vi - 2.5) * w, ests, width=w, yerr=[err_lo, err_hi], capsize=2, label=short_names[vi], color=colors[vi], alpha=0.92)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s[1] for s in strata_show], fontsize=9.5)
    axes[0].set_ylim(45, 103)
    axes[0].set_ylabel("Ch1 NORMAL (%) [95% Clustered CI]", fontsize=10)
    axes[0].set_title("Train 658 全量测试：B0~B5 单因子消融对各关键区间 Ch1 正常率的影响", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2, loc="lower left")

    # Right: Ch1 - Ch2 Normal Difference (%) + LOW_DEV_SQI_LT15 Rejection Rate
    x2 = np.arange(len(VARIANT_NAMES))
    d60 = [abs(train_summary["variants"][vn]["DS15_60_80"]["symmetry_diff"]["normal_diff_ch1_minus_ch2_pct"]["est"]) for vn in VARIANT_NAMES]
    d80 = [abs(train_summary["variants"][vn]["DS15_80_100"]["symmetry_diff"]["normal_diff_ch1_minus_ch2_pct"]["est"]) for vn in VARIANT_NAMES]
    rej = [100.0 - train_summary["variants"][vn]["LOW_DEV_SQI_LT15"]["ch1"]["valid_pct"]["est"] for vn in VARIANT_NAMES]
    ax2r = axes[1].twinx()
    axes[1].bar(x2 - 0.18, d60, width=0.34, color="#3b82f6", label="|Ch1 - Ch2| 正常率差 (BIS 60-80)")
    axes[1].bar(x2 + 0.18, d80, width=0.34, color="#f59e0b", label="|Ch1 - Ch2| 正常率差 (BIS 80-100)")
    ax2r.plot(x2, rej, color="#dc2626", marker="D", lw=2.2, label="DevSQI<15 拦截率 (%, 右轴)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(short_names, rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylabel("|Ch1 - Ch2| NORMAL 率差异 (百分点)", fontsize=9.5)
    ax2r.set_ylabel("低质量 (DevSQI<15) 无效拦截率 (%)", fontsize=9.5, color="#dc2626")
    ax2r.set_ylim(75, 100)
    axes[1].set_title("双通道同构对称性改善 vs 坏信号安全拦截守恒", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "e30b_fig2_train658_ablation_and_ch_symmetry.png", dpi=150)
    plt.close(fig)

    # Figure 3: Injection Recovery 5-Timestamps & BSR+OpenLead Bug Fix Visualization
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    # Left: Bar of Recovery Delay (T5b - T2) and Tail Beyond Raw Feature Clearing (T5b - T4) for B0 vs B5
    f_show = [
        ("F1_Flatline_Disconnect", "断线平线"),
        ("F2_OpenLead_White_08uV", "开路白噪"),
        ("F3_DigitalFreeze", "数字冻结"),
        ("F4_ADC_Saturation", "ADC饱和"),
        ("F5_Electrocautery_HF", "高频电刀"),
        ("F6_Powerline_60Hz", "60Hz工频"),
        ("F7_Periodic_Pulse", "周期脉冲"),
        ("F8_Drift_Motion_Step", "漂移运动"),
    ]
    xf = np.arange(len(f_show))
    w3 = 0.25
    b0_rec = [inj_summary["by_fault"][f[0]]["B0_Baseline_E29B"]["rec_lag_t5b_t2_med_s"] or 45.0 for f in f_show]
    b5_rec = [inj_summary["by_fault"][f[0]]["B5_Proposed_E30B"]["rec_lag_t5b_t2_med_s"] or 45.0 for f in f_show]
    b0_tail = [max(0.0, inj_summary["by_fault"][f[0]]["B0_Baseline_E29B"]["tail_lag_t5b_t4_med_s"] or 0.0) for f in f_show]
    b5_tail = [max(0.0, inj_summary["by_fault"][f[0]]["B5_Proposed_E30B"]["tail_lag_t5b_t4_med_s"] or 0.0) for f in f_show]

    axes[0].bar(xf - w3 * 0.55, b0_rec, width=w3, color="#6c757d", alpha=0.85, label="B0 总恢复延时 (T5b - T2)")
    axes[0].bar(xf + w3 * 0.55, b5_rec, width=w3, color="#dc2626", alpha=0.90, label="B5 总恢复延时 (T5b - T2)")
    axes[0].plot(xf - w3 * 0.55, b0_tail, "o--", color="#1e293b", lw=1.4, label="B0 算法滞后拖尾 (T5b - T4)")
    axes[0].plot(xf + w3 * 0.55, b5_tail, "D-", color="#059669", lw=1.8, label="B5 算法滞后拖尾 (T5b - T4)")
    axes[0].axhline(2.0, color="#94a3b8", ls=":", lw=1.0, label="2s 滑窗物理下限")
    axes[0].set_xticks(xf)
    axes[0].set_xticklabels([f[1] for f in f_show], rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Median Delay (seconds)", fontsize=10)
    axes[0].set_title("8 类真实 128 Hz 故障注入：T2 恢复后 5-时间戳延时拆解", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")

    # Right: Time-course case of BSR + OpenLead_White_08uV [60s, 155s] showing B0 hole vs B5 immediate catch & clean recovery
    tr_key = "F2_OpenLead_White_08uV_bsr_eeg"
    if tr_key in inj_summary["example_traces"]:
        tr = inj_summary["example_traces"][tr_key]
        t_ep = np.asarray(tr["t_ep"])
        m_win = (t_ep >= 60.0) & (t_ep <= 155.0)
        axes[1].axvspan(90.0, 120.0, color="#fee2e2", alpha=0.65, label="注入 0.8uV 开路白噪 [90-120s]")
        axes[1].plot(t_ep[m_win], np.asarray(tr["variants"]["B0_Baseline_E29B"]["sqi"])[m_win], lw=1.8, color="#6c757d", ls="--", label="B0 基线 SQI (受残余 BSR 掩蔽漏洞漏检!)")
        axes[1].plot(t_ep[m_win], np.asarray(tr["variants"]["B5_Proposed_E30B"]["sqi"])[m_win], lw=2.2, color="#dc2626", label="B5 E30-B SQI (秒级归零判 FAILED + 快速恢复)")
        axes[1].plot(t_ep[m_win], np.asarray(tr["bsr_clean"])[m_win], lw=1.2, color="#2563eb", alpha=0.7, label="前置物理 BSR (%)")
        axes[1].axhline(70.0, color="#16a34a", ls=":", lw=1.0, label="SQI 恢复阈值 (70)")
        axes[1].set_title(f"关键漏洞修复验证（真实 BSR 病例 {tr['caseid']}）：BSR 后突发性开路白噪", fontsize=10.5, fontweight="bold")
        axes[1].set_xlabel("Time in Segment (s)", fontsize=10)
        axes[1].set_ylabel("SQI / BSR (%)", fontsize=10)
        axes[1].set_ylim(-5, 108)
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(fig_dir / "e30b_fig3_injection_recovery_5timestamps.png", dpi=150)
    plt.close(fig)
    print(f"[Plot] Saved 3 E30-B audit figures to {fig_dir}")


def run_e30b_audit(
    cache_dir: Path,
    blinded_key: Path,
    inj_cache: Path,
    nas_clinical: Path,
    nas_vital: Path,
    out_dir: Path,
    workers: int = 6,
    n_boot: int = 2000,
) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_dir / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    train_ids = [int(x) for x in manifest["splits"]["train"]]
    val_ids = set(int(x) for x in manifest["splits"].get("validation", []))
    blind_ids = set(int(x) for x in manifest["splits"].get("blind", []))
    assert not (set(train_ids) & val_ids) and not (set(train_ids) & blind_ids), "Strict Train-658-only invariant violated!"

    # Load blinded 560 benchmark metadata
    bench_by_case: Dict[int, List[Dict[str, Any]]] = {}
    with open(blinded_key, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            cid = int(row["caseid"])
            assert cid in set(train_ids), f"Benchmark case {cid} outside Train 658!"
            bench_by_case.setdefault(cid, []).append(
                {
                    "blind_id": row["blind_id"],
                    "caseid": cid,
                    "seg": int(row["seg"]),
                    "t_pc_s": float(row["t_pc_s"]),
                    "eval_ch": row["eval_ch"],
                    "sampling_bucket": row["sampling_bucket"],
                    "morph_ref_label": row["morph_ref_label"],
                    "t0_std_uv": float(row["t0_std_uv"]),
                }
            )

    # 1. Parallel scan over all 658 Train cases (for B0..B5 + 560 benchmark matching)
    feat_dir = cache_dir / "features"
    chunks = [train_ids[i::workers] for i in range(workers)]
    all_case_stats: Dict[int, Dict[str, Any]] = {}
    all_bench_preds: List[Dict[str, Any]] = []
    print(f"[Train658] Launching {workers} workers over {len(train_ids)} Train cases x {len(VARIANT_NAMES)} SQI variants...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker_process_train_chunk, (ch_ids, feat_dir, bench_by_case)) for ch_ids in chunks if ch_ids]
        for fut in as_completed(futs):
            res = fut.result()
            all_case_stats.update(res["case_stats"])
            all_bench_preds.extend(res["bench_preds"])
    print(f"[Train658] Completed {len(all_case_stats)}/658 cases & matched {len(all_bench_preds)}/560 benchmark epochs in {time.time() - t0:.1f}s")

    subj_map = load_subject_map(nas_clinical) if nas_clinical.exists() else {}
    print(f"[Bootstrap] Running {n_boot}x subject-clustered bootstrap 95% CIs across {len(all_case_stats)} cases...")
    train_summary = _aggregate_train658_with_bootstrap(all_case_stats, subj_map, n_boot=n_boot)
    blind_summary = _summarize_blinded_benchmark(all_bench_preds)

    # 2. Real 128Hz injection + 5-timestamp recovery + B4 Ch1/Ch2 symmetry test
    inj_items = _select_injection_cases(cache_dir, nas_vital, inj_cache, train_ids)
    inj_summary = run_injection_and_symmetry_benchmark(inj_items, out_dir)

    # 3. Plot figures & persist clean JSON
    _plot_e30b_figures(out_dir / "figures", train_summary, blind_summary, inj_summary)
    # Strip verbose time-series curves from JSON payload while keeping all tabular stats complete
    inj_clean = {k: v for k, v in inj_summary.items() if k != "example_traces"}
    payload = {
        "experiment": "E30-B_Independent_SQI_Physical_Validity_Audit",
        "scope": "Train_658_ONLY",
        "b5_config": export_b5_config_dict(E30BSQIConfig()),
        "train658_bootstrap": train_summary,
        "blinded_560_benchmark": blind_summary,
        "real_128hz_injection_and_symmetry": inj_clean,
    }
    json_path = out_dir / "e30b_sqi_audit_results.json"
    save_json_clean(json_path, payload)
    print(f"[Done] Wrote full E30-B audit JSON to {json_path} in {time.time() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="E30-B Independent SQI physical validity & ablation audit (Train 658 only).")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR_DEFAULT)
    parser.add_argument("--blinded-key", type=Path, default=BLINDED_KEY_DEFAULT)
    parser.add_argument("--inj-cache", type=Path, default=INJ_CACHE_DEFAULT)
    parser.add_argument("--nas-clinical", type=Path, default=NAS_CLINICAL_DEFAULT)
    parser.add_argument("--nas-vital", type=Path, default=NAS_VITAL_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    run_e30b_audit(
        cache_dir=args.cache_dir,
        blinded_key=args.blinded_key,
        inj_cache=args.inj_cache,
        nas_clinical=args.nas_clinical,
        nas_vital=args.nas_vital,
        out_dir=args.out_dir,
        workers=args.workers,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
