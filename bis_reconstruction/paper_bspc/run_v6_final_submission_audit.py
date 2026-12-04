"""V6 Final Submission Audit Script for SD-BIS (BSPC Round-5 Review).

Strictly read-only on locked caches and configs. Zero edits to any frozen module or JSON.
Writes `major_revision_audit_v6.json` containing:
1. Subject-clustered 2,000-replicate bootstrap 95% CIs and patient-level improvement
   distributions for all core engineering gains (SD-BIS vs. M3_Gated and M4_ArbBase,
   matching the exact E32 BOTH_HEALTHY mask for spurious CH2 occupancy).
2. Root-cause breakdown of the 1,760 baseline (w/o Awake Clear) BIS >= 60 epochs during
   commercial deep reference (BIS_ref < 40, SR_ref >= 5%).
3. Complete 12-minute multi-track diagnostic time-series windows from Case 6037 and
   Case 2043 for Supplementary Figure S1.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if VITALDB_WHEEL.exists() and str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

from bis_reconstruction.core.e29b_decision import CH_STATE_FAILED, CH_STATE_NORMAL  # noqa: E402
from bis_reconstruction.core.e30_pipeline import _select_active_channel  # noqa: E402
from bis_reconstruction.core.e32_pipeline import E32Config, infer_e32_from_eeg_dict  # noqa: E402
from bis_reconstruction.experiments.e30c_gating_audit import _count_ch2_episodes_and_switches  # noqa: E402
from bis_reconstruction.experiments.e30e_independent_validation import load_locked_e30d_config  # noqa: E402
from bis_reconstruction.paper_bspc.run_major_revision_audits import (  # noqa: E402
    E32_CFG_PATH,
    HO_FEAT_DIR,
    HO_MAN_PATH,
    _load_full_case,
)

PAPER_DIR = ROOT / "bis_reconstruction" / "paper_bspc"
OUT_V6_PATH = PAPER_DIR / "major_revision_audit_v6.json"


def _ci95(arr: np.ndarray) -> Tuple[float, float]:
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _v6_worker(cids: List[int]) -> Dict[str, Any]:
    cfg_d = load_locked_e30d_config(verify_sha256=False)
    cfg_32 = E32Config.from_json(E32_CFG_PATH)
    cfg_naw = replace(cfg_32, bsr_mixer_cfg=replace(cfg_32.bsr_mixer_cfg, bsr_awake_clear_enabled=False))
    cfg_both_off = replace(
        cfg_32,
        bsr_mixer_cfg=replace(
            cfg_32.bsr_mixer_cfg,
            bsr_awake_clear_enabled=False,
            bsr_low_amp_guard_enabled=False,
        ),
    )

    rows: List[Dict[str, Any]] = []
    bsr_diag: Dict[str, Any] = {
        "n_base_ge60": 0,
        "openbsr_raw_lt5": 0,
        "openbsr_raw_eq0": 0,
        "openbsr_raw_ge5_but_lowamp_zeroed": 0,
        "both_off_ge60": 0,
        "both_off_lt50": 0,
        "sr_ref_future_30s_lt5": 0,
        "sr_ref_future_60s_lt5": 0,
        "sr_ref_vals": [],
        "openbsr_raw_vals": [],
        "bsr_noaw_vals": [],
        "bsr_bothoff_vals": [],
        "bis_noaw_vals": [],
        "bis_bothoff_vals": [],
        "bis_ref_vals": [],
        "c1_vals": [],
        "c2_vals": [],
        "sigma_vals": [],
        "case_top": [],
    }
    traces: Dict[str, Any] = {}

    for cid in cids:
        feats, ev = _load_full_case(HO_FEAT_DIR, cid)
        bis, dsqi, dsr = ev["bis"], ev["dev_sqi"], ev["dev_sr"]
        seg, seg_t = feats["seg"], feats["seg_elapsed_s"]
        fin_bis = np.isfinite(bis)
        warm = (seg_t >= 15.0) & fin_bis
        d90 = fin_bis & np.isfinite(dsqi) & (dsqi > 90.0)

        o6 = infer_e32_from_eeg_dict(feats, cfg_32)
        ch1, ch2 = o6["ch1"], o6["ch2"]
        y6 = np.asarray(o6["bis_out"], dtype=np.float64)
        act6 = np.asarray(o6["active_channel"], dtype=np.int8)

        y1 = np.asarray(ch1["bis_raw"], dtype=np.float64)
        y2 = np.asarray(ch2["bis_raw"], dtype=np.float64)
        y3g = np.where(
            np.asarray(ch1["valid"], dtype=bool) & (np.asarray(ch1["channel_state"], dtype=np.int8) != CH_STATE_FAILED),
            y1,
            np.nan,
        )

        act_arb = _select_active_channel(ch1, ch2, feats["caseid"], seg, cfg_d.selection)
        y_arb = np.where(act_arb == 1, y1, np.where(act_arb == 2, y2, np.nan))
        act_arb = np.where(np.isfinite(y_arb), act_arb, np.int8(0)).astype(np.int8)

        d6 = _count_ch2_episodes_and_switches(act6, seg, warm, collect_ep_lens=False)
        da = _count_ch2_episodes_and_switches(act_arb, seg, warm, collect_ep_lens=False)

        # Exact E32 both_healthy mask: warm & both channels in CH_STATE_NORMAL
        bh = (
            warm
            & (np.asarray(ch1["channel_state"], dtype=np.int8) == CH_STATE_NORMAL)
            & (np.asarray(ch2["channel_state"], dtype=np.int8) == CH_STATE_NORMAL)
        )

        rows.append(
            {
                "cid": int(cid),
                "n_w": int(np.sum(warm)),
                "v6": int(np.sum(warm & np.isfinite(y6))),
                "v3g": int(np.sum(warm & np.isfinite(y3g))),
                "n_d90": int(np.sum(d90)),
                "b6_d90": int(np.sum(d90 & (~np.isfinite(y6)))),
                "b3g_d90": int(np.sum(d90 & (~np.isfinite(y3g)))),
                "fb6": int(d6["n_to_ch2"]),
                "fba": int(da["n_to_ch2"]),
                "sw6": int(d6["n_sw"]),
                "swa": int(da["n_sw"]),
                "drop6": int(d6["n_drop_inv"]),
                "dropa": int(da["n_drop_inv"]),
                "bh_n": int(np.sum(bh)),
                "bh6": int(np.sum(bh & (act6 == 2))),
                "bha": int(np.sum(bh & (act_arb == 2))),
            }
        )

        sr5 = warm & np.isfinite(y6) & np.isfinite(dsr) & (dsr >= 5.0)
        if np.any(sr5):
            o_naw = infer_e32_from_eeg_dict(feats, cfg_naw)
            y_naw = np.asarray(o_naw["bis_out"], dtype=np.float64)
            b_m6 = np.where(act6 == 1, o6["ch1"]["bsr_iso"], np.where(act6 == 2, o6["ch2"]["bsr_iso"], np.nan))
            b_naw = np.where(act6 == 1, o_naw["ch1"]["bsr_iso"], np.where(act6 == 2, o_naw["ch2"]["bsr_iso"], np.nan))
            trig = sr5 & np.isfinite(y_naw) & np.isfinite(b_m6) & np.isfinite(b_naw) & ((b_naw - b_m6) > 0.5) & (bis < 40.0)
            base60 = trig & (y_naw >= 60.0)
            n_b60 = int(np.sum(base60))
            if n_b60 > 0:
                o_bo = infer_e32_from_eeg_dict(feats, cfg_both_off)
                y_bo = np.asarray(o_bo["bis_out"], dtype=np.float64)
                b_bo = np.where(act6 == 1, o_bo["ch1"]["bsr_iso"], np.where(act6 == 2, o_bo["ch2"]["bsr_iso"], np.nan))
                ob_raw = np.where(act6 == 1, feats["openbsr_ch1"], feats["openbsr_ch2"])
                c1_act = np.where(act6 == 1, feats["c1_ob_ch1"], feats["c1_ob_ch2"])
                c2_act = np.where(act6 == 1, feats["c2_ob_ch1"], feats["c2_ob_ch2"])
                sig_act = np.where(act6 == 1, feats["std_2s_ch1"], feats["std_2s_ch2"])

                idx_b60 = np.flatnonzero(base60)
                fut30, fut60 = 0, 0
                for ii in idx_b60:
                    hi30 = min(len(dsr), ii + 61)
                    sub30 = dsr[ii:hi30][seg[ii:hi30] == seg[ii]]
                    if np.any(np.isfinite(sub30) & (sub30 < 5.0)):
                        fut30 += 1
                    hi60 = min(len(dsr), ii + 121)
                    sub60 = dsr[ii:hi60][seg[ii:hi60] == seg[ii]]
                    if np.any(np.isfinite(sub60) & (sub60 < 5.0)):
                        fut60 += 1

                bsr_diag["n_base_ge60"] += n_b60
                bsr_diag["openbsr_raw_lt5"] += int(np.sum(ob_raw[base60] < 5.0))
                bsr_diag["openbsr_raw_eq0"] += int(np.sum(ob_raw[base60] < 0.5))
                bsr_diag["openbsr_raw_ge5_but_lowamp_zeroed"] += int(
                    np.sum((ob_raw[base60] >= 5.0) & (b_naw[base60] < 5.0) & (b_bo[base60] >= 5.0))
                )
                bsr_diag["both_off_ge60"] += int(np.sum(y_bo[base60] >= 60.0))
                bsr_diag["both_off_lt50"] += int(np.sum(y_bo[base60] < 50.0))
                bsr_diag["sr_ref_future_30s_lt5"] += fut30
                bsr_diag["sr_ref_future_60s_lt5"] += fut60
                bsr_diag["sr_ref_vals"].extend(dsr[base60].tolist())
                bsr_diag["openbsr_raw_vals"].extend(ob_raw[base60].tolist())
                bsr_diag["bsr_noaw_vals"].extend(b_naw[base60].tolist())
                bsr_diag["bsr_bothoff_vals"].extend(b_bo[base60].tolist())
                bsr_diag["bis_noaw_vals"].extend(y_naw[base60].tolist())
                bsr_diag["bis_bothoff_vals"].extend(y_bo[base60].tolist())
                bsr_diag["bis_ref_vals"].extend(bis[base60].tolist())
                bsr_diag["c1_vals"].extend(c1_act[base60].tolist())
                bsr_diag["c2_vals"].extend(c2_act[base60].tolist())
                bsr_diag["sigma_vals"].extend(sig_act[base60].tolist())
                bsr_diag["case_top"].append(
                    {
                        "cid": int(cid),
                        "n_base60": n_b60,
                        "med_sr_ref": round(float(np.median(dsr[base60])), 2),
                        "med_openbsr_raw": round(float(np.median(ob_raw[base60])), 2),
                        "med_bsr_noaw": round(float(np.median(b_naw[base60])), 2),
                        "med_bis_ref": round(float(np.median(bis[base60])), 2),
                        "med_bis_noaw": round(float(np.median(y_naw[base60])), 2),
                        "med_bis_bothoff": round(float(np.median(y_bo[base60])), 2),
                        "pct_fut30s_sr_lt5": round(100.0 * fut30 / n_b60, 1),
                    }
                )

                # Extract full 12-min continuous window around densest base60 cluster for Cases 6037 and 2043
                if cid in (6037, 2043):
                    win = 1440  # 12 min at 2 Hz
                    conv = np.convolve(base60.astype(np.int32), np.ones(600, dtype=np.int32), mode="same")
                    center = int(np.argmax(conv))
                    lo = max(0, center - win // 2)
                    hi = min(len(bis), lo + win)
                    seg_c = seg[center]
                    same_s = seg[lo:hi] == seg_c
                    idxs = np.flatnonzero(same_s)
                    i0, i1 = lo + int(idxs[0]), lo + int(idxs[-1]) + 1
                    t_min = (feats["t_pc"][i0:i1] - feats["t_pc"][i0]) / 60.0
                    traces[str(cid)] = {
                        "cid": int(cid),
                        "t_min": np.round(t_min, 3).tolist(),
                        "bis_ref": np.where(np.isfinite(bis[i0:i1]), np.round(bis[i0:i1], 2), None).tolist(),
                        "bis_m6": np.where(np.isfinite(y6[i0:i1]), np.round(y6[i0:i1], 2), None).tolist(),
                        "bis_noaw": np.where(np.isfinite(y_naw[i0:i1]), np.round(y_naw[i0:i1], 2), None).tolist(),
                        "bis_bothoff": np.where(np.isfinite(y_bo[i0:i1]), np.round(y_bo[i0:i1], 2), None).tolist(),
                        "dev_sr": np.where(np.isfinite(dsr[i0:i1]), np.round(dsr[i0:i1], 2), None).tolist(),
                        "openbsr_raw": np.round(ob_raw[i0:i1], 2).tolist(),
                        "bsr_m6": np.where(np.isfinite(b_m6[i0:i1]), np.round(b_m6[i0:i1], 2), None).tolist(),
                        "bsr_noaw": np.where(np.isfinite(b_naw[i0:i1]), np.round(b_naw[i0:i1], 2), None).tolist(),
                        "c1": np.round(c1_act[i0:i1], 2).tolist(),
                        "c2": np.round(c2_act[i0:i1], 2).tolist(),
                        "sigma": np.round(sig_act[i0:i1], 2).tolist(),
                        "trig_aw": trig[i0:i1].astype(int).tolist(),
                        "base60": base60[i0:i1].astype(int).tolist(),
                    }

    return {"rows": rows, "bsr_diag": bsr_diag, "traces": traces}


def main() -> None:
    t0 = time.time()
    ho_cids = [int(c) for c in json.loads(HO_MAN_PATH.read_text(encoding="utf-8"))["splits"]["e32_holdout"]]
    shards = [ho_cids[i::8] for i in range(8) if ho_cids[i::8]]

    print("[V6 Audit] Running 8-worker Holdout 300 engineering CIs, BSR root-cause, & trace extraction...")
    parts = []
    with ProcessPoolExecutor(max_workers=len(shards)) as ex:
        for res in ex.map(_v6_worker, shards):
            parts.append(res)

    rows: List[Dict[str, Any]] = []
    bd: Dict[str, Any] | None = None
    traces: Dict[str, Any] = {}
    for p in parts:
        rows.extend(p["rows"])
        traces.update(p["traces"])
        if bd is None:
            bd = p["bsr_diag"]
        else:
            for k, v in p["bsr_diag"].items():
                if isinstance(v, list):
                    bd[k].extend(v)
                else:
                    bd[k] += v

    assert bd is not None and len(rows) == 300

    arr_nw = np.array([r["n_w"] for r in rows], dtype=np.float64)
    arr_v6 = np.array([r["v6"] for r in rows], dtype=np.float64)
    arr_v3g = np.array([r["v3g"] for r in rows], dtype=np.float64)
    arr_nd90 = np.array([r["n_d90"] for r in rows], dtype=np.float64)
    arr_b6 = np.array([r["b6_d90"] for r in rows], dtype=np.float64)
    arr_b3g = np.array([r["b3g_d90"] for r in rows], dtype=np.float64)
    arr_fb6 = np.array([r["fb6"] for r in rows], dtype=np.float64)
    arr_fba = np.array([r["fba"] for r in rows], dtype=np.float64)
    arr_sw6 = np.array([r["sw6"] for r in rows], dtype=np.float64)
    arr_swa = np.array([r["swa"] for r in rows], dtype=np.float64)
    arr_dr6 = np.array([r["drop6"] for r in rows], dtype=np.float64)
    arr_dra = np.array([r["dropa"] for r in rows], dtype=np.float64)
    arr_bhn = np.array([r["bh_n"] for r in rows], dtype=np.float64)
    arr_bh6 = np.array([r["bh6"] for r in rows], dtype=np.float64)
    arr_bha = np.array([r["bha"] for r in rows], dtype=np.float64)

    rng = np.random.default_rng(20261203)
    B, K = 2000, len(rows)
    idx = rng.integers(0, K, size=(B, K))
    hrs_pt = float(arr_nw.sum() / 7200.0)
    hrs_b = arr_nw[idx].sum(1) / 7200.0

    av6_pt = float(100.0 * arr_v6.sum() / arr_nw.sum())
    av3_pt = float(100.0 * arr_v3g.sum() / arr_nw.sum())
    av_b = 100.0 * (arr_v6[idx].sum(1) - arr_v3g[idx].sum(1)) / arr_nw[idx].sum(1)
    extra_min = (arr_v6 - arr_v3g) * 0.5 / 60.0

    b6_pt = float(100.0 * arr_b6.sum() / arr_nd90.sum())
    b3_pt = float(100.0 * arr_b3g.sum() / arr_nd90.sum())
    b6_rb = 100.0 * arr_b6[idx].sum(1) / arr_nd90[idx].sum(1)
    b3_rb = 100.0 * arr_b3g[idx].sum(1) / arr_nd90[idx].sum(1)

    def _rate_block(a6: np.ndarray, aa: np.ndarray) -> Dict[str, Any]:
        r6, ra = float(a6.sum() / hrs_pt), float(aa.sum() / hrs_pt)
        r6b, rab = a6[idx].sum(1) / hrs_b, aa[idx].sum(1) / hrs_b
        lo_a, hi_a = _ci95(r6b - rab)
        lo_r, hi_r = _ci95(100.0 * (r6b - rab) / rab)
        return {
            "baseline": ra,
            "sd_bis": r6,
            "abs_diff": float(r6 - ra),
            "abs_ci95": [lo_a, hi_a],
            "rel_pct": float(100.0 * (r6 - ra) / ra),
            "rel_ci95": [lo_r, hi_r],
            "pct_patients_improved": float(100.0 * np.mean(a6 < aa)),
            "pct_patients_tied": float(100.0 * np.mean(a6 == aa)),
        }

    bh6_pt = float(100.0 * arr_bh6.sum() / arr_bhn.sum())
    bha_pt = float(100.0 * arr_bha.sum() / arr_bhn.sum())
    bh6_b = 100.0 * arr_bh6[idx].sum(1) / arr_bhn[idx].sum(1)
    bha_b = 100.0 * arr_bha[idx].sum(1) / arr_bhn[idx].sum(1)
    bh_a_lo, bh_a_hi = _ci95(bh6_b - bha_b)
    bh_r_lo, bh_r_hi = _ci95(100.0 * (bh6_b - bha_b) / bha_b)
    bh_rate6 = arr_bh6 / np.maximum(arr_bhn, 1.0)
    bh_ratea = arr_bha / np.maximum(arr_bhn, 1.0)

    av_lo, av_hi = _ci95(av_b)
    b_a_lo, b_a_hi = _ci95(b6_rb - b3_rb)
    b_r_lo, b_r_hi = _ci95(100.0 * (b6_rb - b3_rb) / b3_rb)

    eng_ci = {
        "n_cases": K,
        "availability_vs_m3_gated": {
            "m3_gated_pct": av3_pt,
            "sd_bis_pct": av6_pt,
            "abs_pp_diff": float(av6_pt - av3_pt),
            "abs_pp_ci95": [av_lo, av_hi],
            "per_case_extra_valid_min": {
                "mean": float(np.mean(extra_min)),
                "median": float(np.median(extra_min)),
                "iqr": [float(np.percentile(extra_min, 25)), float(np.percentile(extra_min, 75))],
                "p95": float(np.percentile(extra_min, 95)),
                "max": float(np.max(extra_min)),
            },
            "pct_patients_gt0": float(100.0 * np.mean(extra_min > 0)),
            "pct_patients_ge0": float(100.0 * np.mean(extra_min >= 0)),
        },
        "high_sqi_false_blanking_vs_m3_gated": {
            "m3_gated_pct": b3_pt,
            "sd_bis_pct": b6_pt,
            "abs_pp_diff": float(b6_pt - b3_pt),
            "abs_pp_ci95": [b_a_lo, b_a_hi],
            "rel_pct": float(100.0 * (b6_pt - b3_pt) / b3_pt),
            "rel_ci95": [b_r_lo, b_r_hi],
            "pct_patients_improved": float(100.0 * np.mean(arr_b6 < arr_b3g)),
            "pct_patients_tied": float(100.0 * np.mean(arr_b6 == arr_b3g)),
        },
        "fallback_per_hr_vs_m4_arbbase": _rate_block(arr_fb6, arr_fba),
        "total_switches_per_hr_vs_m4_arbbase": _rate_block(arr_sw6, arr_swa),
        "drops_to_invalid_per_hr_vs_m4_arbbase": _rate_block(arr_dr6, arr_dra),
        "spurious_ch2_both_healthy_vs_m4_arbbase": {
            "m4_arbbase_pct": bha_pt,
            "sd_bis_pct": bh6_pt,
            "abs_pp_diff": float(bh6_pt - bha_pt),
            "abs_pp_ci95": [bh_a_lo, bh_a_hi],
            "rel_pct": float(100.0 * (bh6_pt - bha_pt) / bha_pt),
            "rel_ci95": [bh_r_lo, bh_r_hi],
            "pct_patients_improved": float(100.0 * np.mean(bh_rate6 < bh_ratea)),
            "pct_patients_tied": float(100.0 * np.mean(np.isclose(bh_rate6, bh_ratea))),
        },
    }

    n_b = int(bd["n_base_ge60"])
    quantiles = {}
    for k in ("sr_ref_vals", "openbsr_raw_vals", "bsr_noaw_vals", "bsr_bothoff_vals", "bis_ref_vals", "bis_noaw_vals", "bis_bothoff_vals", "c1_vals", "c2_vals", "sigma_vals"):
        v = np.asarray(bd[k], dtype=np.float64)
        quantiles[k.replace("_vals", "")] = {
            "median": float(np.median(v)),
            "iqr": [float(np.percentile(v, 25)), float(np.percentile(v, 75))],
        }
    root_cause = {
        "n_epochs": n_b,
        "n_cases": len(bd["case_top"]),
        "both_guards_off_bis_ge60": int(bd["both_off_ge60"]),
        "both_guards_off_bis_ge60_pct": float(100.0 * bd["both_off_ge60"] / max(n_b, 1)),
        "both_guards_off_bis_lt50": int(bd["both_off_lt50"]),
        "openbsr_raw_lt5": int(bd["openbsr_raw_lt5"]),
        "openbsr_raw_lt5_pct": float(100.0 * bd["openbsr_raw_lt5"] / max(n_b, 1)),
        "openbsr_raw_lt05": int(bd["openbsr_raw_eq0"]),
        "openbsr_raw_ge5_zeroed_by_lowamp": int(bd["openbsr_raw_ge5_but_lowamp_zeroed"]),
        "openbsr_raw_ge5_zeroed_by_lowamp_pct": float(100.0 * bd["openbsr_raw_ge5_but_lowamp_zeroed"] / max(n_b, 1)),
        "commercial_sr_lt5_within_30s": int(bd["sr_ref_future_30s_lt5"]),
        "commercial_sr_lt5_within_30s_pct": float(100.0 * bd["sr_ref_future_30s_lt5"] / max(n_b, 1)),
        "commercial_sr_lt5_within_60s": int(bd["sr_ref_future_60s_lt5"]),
        "commercial_sr_lt5_within_60s_pct": float(100.0 * bd["sr_ref_future_60s_lt5"] / max(n_b, 1)),
        "quantiles": quantiles,
        "top6_cases": sorted(bd["case_top"], key=lambda x: x["n_base60"], reverse=True)[:6],
    }

    out = {
        "engineering_gains_cluster_ci95": eng_ci,
        "baseline_no_awake_clear_bis_ge60_root_cause": root_cause,
        "supplementary_figS1_traces": traces,
        "elapsed_sec": float(time.time() - t0),
    }
    OUT_V6_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[V6 Audit] ALL DONE in {out['elapsed_sec']:.1f}s -> {OUT_V6_PATH}")
    print("  Spurious CH2:", json.dumps(eng_ci["spurious_ch2_both_healthy_vs_m4_arbbase"]))


if __name__ == "__main__":
    main()
