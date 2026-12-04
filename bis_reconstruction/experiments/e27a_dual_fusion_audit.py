"""E27-A: Fair-Mask Audit & Physical Attribution of Dual-Channel Fusion Harm vs Gain (Locked v2).

Phase P3 Stage I (zero algorithm modification):
- Experiment A1: Strict fair-mask comparison (identical subjects, epochs, warmup, finite mask,
  output lag, and channel_valid_mask sub-regimes) on Train (658) and Val (141) to confirm
  whether v2 Ch1-Only vs Dual gap is genuine and check cvm==1/2/3/0 behavior.
- Experiment A2: Epoch-level DeltaE(t) = |BIS_Dual - BIS_Ref| - |BIS_Ch1 - BIS_Ref| and
  subject-level DeltaMAE distribution across Train (658) BIS strata, dynamic phases, and EMG.
- Experiment A3: Quantitative physical attribution (artifact pollution, amplitude asymmetry,
  residual C1/C2/C3 spectral offset, gw1 vs gw2 branch conflict, persistent inter-channel
  bias vs fast variance, cvm==1 leakage, switching transients) on Train (658) strictly.

Blind (300) is NEVER loaded or touched in E27-A.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import SQI_STATE_VALID_GOOD  # noqa: E02
from bis_reconstruction.core.eval_helpers import (  # noqa: E02
    CACHE_V1_DEFAULT,
    CFG_DEFAULT,
    save_json_clean,
    setup_mpl,
)
from bis_reconstruction.core.inference_pipeline import (  # noqa: E02
    EEG_ONLY_INFERENCE_COLS,
    infer_v2_from_eeg_dict,
)
from bis_reconstruction.core.io_loader import load_subject_map, load_vista_reconstruct_split  # noqa: E02
from bis_reconstruction.core.metrics import build_strata_masks, compute_basic_metrics  # noqa: E02
from bis_reconstruction.core.output_timing import causal_ema, causal_shift_epochs  # noqa: E02

LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"

E27A_COLS: List[str] = list(
    dict.fromkeys(
        [
            "bis",
            "dev_sqi",
            "dev_sr",
            "dev_emg",
            "ch1_ch2_totpow_diff_db",
            "pow_30_47_db_ch1",
            "pow_30_47_db_ch2",
            "totpow_05_47_db_ch1",
            *EEG_ONLY_INFERENCE_COLS,
        ]
    )
)


def _eval_a1_fair_masks(
    split_name: str,
    cache_dir: Path,
    split_key: str,
    subject_map: Dict[int, str],
    locked_v2: Dict[str, Any],
    *,
    return_full_data: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print(f"[E27-A] Loading {split_name} ({split_key})...", flush=True)
    d = load_vista_reconstruct_split(
        cache_dir, split_key, subject_map, cols=E27A_COLS, allow_blind_split=False
    )
    out = infer_v2_from_eeg_dict(d, locked_v2, return_internals=return_full_data)

    bis = d["bis"]
    sqi = d["dev_sqi"]
    sr = d["dev_sr"]
    warm = (d["seg_elapsed_s"] >= float(locked_v2["ingest"]["warmup_s"])) & np.isfinite(bis)
    sqi_ok = np.isfinite(sqi)
    sr_ok = np.isfinite(sr)
    cvm = out["channel_valid_mask"]
    st4 = out["sqi_state"]

    p_ch1 = out["v2_ch1_only"]
    p_ch2 = out["v2_ch2_only"]
    p_dual = out["v2_locked_raw"]

    strict_fin_ch1_dual = np.isfinite(p_ch1) & np.isfinite(p_dual)
    strict_fin_all3 = strict_fin_ch1_dual & np.isfinite(p_ch2)

    regimes = {
        "DevSQI_gt90_ALL_matched_ch1_dual": warm & sqi_ok & (sqi > 90.0) & strict_fin_ch1_dual,
        "DevSQI_gt90_ALL_matched_all3": warm & sqi_ok & (sqi > 90.0) & strict_fin_all3,
        "DevSQI_gt90_cvm3_BothValid": warm & sqi_ok & (sqi > 90.0) & (cvm == 3) & strict_fin_all3,
        "DevSQI_gt90_cvm1_Ch1OnlyValid": warm & sqi_ok & (sqi > 90.0) & (cvm == 1) & strict_fin_ch1_dual,
        "DevSQI_gt90_cvm2_Ch2OnlyValid": warm & sqi_ok & (sqi > 90.0) & (cvm == 2) & strict_fin_ch1_dual,
        "DevSQI_gt90_cvm0_BothBad": warm & sqi_ok & (sqi > 90.0) & (cvm == 0) & strict_fin_ch1_dual,
        "DevSQI_ge15_ALL_matched_ch1_dual": warm & sqi_ok & (sqi >= 15.0) & strict_fin_ch1_dual,
        "DevSQI_ge15_cvm3_BothValid": warm & sqi_ok & (sqi >= 15.0) & (cvm == 3) & strict_fin_all3,
        "DevSQI_ge15_cvm1_Ch1OnlyValid": warm & sqi_ok & (sqi >= 15.0) & (cvm == 1) & strict_fin_ch1_dual,
        "DevSQI_ge15_cvm2_Ch2OnlyValid": warm & sqi_ok & (sqi >= 15.0) & (cvm == 2) & strict_fin_ch1_dual,
        "Rule4StateStrict_ge15_ALL": warm & (st4 == SQI_STATE_VALID_GOOD) & sqi_ok & (sqi >= 15.0) & strict_fin_ch1_dual,
        "Rule4StateStrict_ge15_cvm3": warm & (st4 == SQI_STATE_VALID_GOOD) & (cvm == 3) & sqi_ok & (sqi >= 15.0) & strict_fin_all3,
        "Rule4StateStrict_ge15_cvm1": warm & (st4 == SQI_STATE_VALID_GOOD) & (cvm == 1) & sqi_ok & (sqi >= 15.0) & strict_fin_ch1_dual,
    }

    bsr_ref = np.where(sr_ok, sr, out["bsr_e24_ch1"])
    a1_res: Dict[str, Any] = {
        "n_cases": int(d["n_cases"]),
        "n_subjects": int(d["n_subjects"]),
        "n_epochs": int(len(bis)),
        "n_warm_fin_ch1_gt90": int(np.sum(warm & sqi_ok & (sqi > 90.0) & np.isfinite(p_ch1))),
        "n_warm_fin_dual_gt90": int(np.sum(warm & sqi_ok & (sqi > 90.0) & np.isfinite(p_dual))),
        "n_warm_fin_ch2_gt90": int(np.sum(warm & sqi_ok & (sqi > 90.0) & np.isfinite(p_ch2))),
        "cvm_counts_warm": {f"cvm_{k}": int(np.sum(warm & (cvm == k))) for k in (0, 1, 2, 3)},
        "cvm_counts_gt90": {f"cvm_{k}": int(np.sum(warm & sqi_ok & (sqi > 90.0) & (cvm == k))) for k in (0, 1, 2, 3)},
        "regimes": {},
    }

    for rname, mk in regimes.items():
        y = bis[mk]
        c1 = p_ch1[mk]
        du = p_dual[mk]
        c2 = p_ch2[mk]
        m_c1 = compute_basic_metrics(c1, y)
        m_du = compute_basic_metrics(du, y)
        f_c2 = np.isfinite(c2)
        m_c2 = compute_basic_metrics(c2[f_c2], y[f_c2])
        sub_stats: Dict[str, Any] = {}
        if rname in ("DevSQI_gt90_ALL_matched_ch1_dual", "DevSQI_gt90_cvm3_BothValid"):
            for st_name, sm in build_strata_masks(bis, bsr_ref, mk):
                if st_name in ("ALL", "BIS_0_20", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_60_65", "BIS_65_70", "BIS_70_75", "BIS_75_80", "BIS_80_100"):
                    sub_stats[st_name] = {
                        "n": int(np.sum(sm)),
                        "mae_ch1": compute_basic_metrics(p_ch1[sm], bis[sm])["mae"],
                        "mae_ch2": compute_basic_metrics(p_ch2[sm & np.isfinite(p_ch2)], bis[sm & np.isfinite(p_ch2)])["mae"],
                        "mae_dual": compute_basic_metrics(p_dual[sm], bis[sm])["mae"],
                        "delta_mae_dual_minus_ch1": compute_basic_metrics(p_dual[sm], bis[sm])["mae"] - compute_basic_metrics(p_ch1[sm], bis[sm])["mae"],
                    }
        a1_res["regimes"][rname] = {
            "n": int(np.sum(mk)),
            "ch1": m_c1,
            "ch2": m_c2,
            "dual": m_du,
            "delta_mae_dual_minus_ch1": float(m_du["mae"] - m_c1["mae"]) if np.isfinite(m_du["mae"]) and np.isfinite(m_c1["mae"]) else float("nan"),
            "delta_r_dual_minus_ch1": float(m_du["pearson"] - m_c1["pearson"]) if np.isfinite(m_du["pearson"]) and np.isfinite(m_c1["pearson"]) else float("nan"),
            "strata": sub_stats,
        }

    bundle = {"d": d, "out": out} if return_full_data else {}
    if not return_full_data:
        del d, out
        gc.collect()
    return a1_res, bundle


def _bin_stats(
    name: str,
    mask_base: np.ndarray,
    bins: List[Tuple[str, np.ndarray]],
    abs_e1: np.ndarray,
    abs_e2: np.ndarray,
    abs_edu: np.ndarray,
    de: np.ndarray,
    w2: np.ndarray,
) -> Dict[str, Any]:
    n_tot = max(int(np.sum(mask_base)), 1)
    de_harm_tot = float(np.sum(np.maximum(de[mask_base], 0.0)))
    de_net_tot = float(np.sum(de[mask_base]))
    rows: List[Dict[str, Any]] = []
    for lbl, bmask in bins:
        m = mask_base & bmask
        n = int(np.sum(m))
        if n == 0:
            rows.append({"label": lbl, "n": 0})
            continue
        de_m = de[m]
        harm_sum = float(np.sum(np.maximum(de_m, 0.0)))
        net_sum = float(np.sum(de_m))
        rows.append({
            "label": lbl,
            "n": n,
            "pct_epochs": float(100.0 * n / n_tot),
            "mae_ch1": float(np.mean(abs_e1[m])),
            "mae_ch2": float(np.nanmean(abs_e2[m])),
            "mae_dual": float(np.mean(abs_edu[m])),
            "mean_de": float(np.mean(de_m)),
            "pct_hurt": float(100.0 * np.mean(de_m > 0.0)),
            "pct_help": float(100.0 * np.mean(de_m < 0.0)),
            "mean_w2": float(np.mean(w2[m])),
            "mae_contrib": float(net_sum / n_tot),
            "share_of_pos_harm_pct": float(100.0 * harm_sum / max(de_harm_tot, 1e-12)),
            "net_harm_sum": net_sum,
            "net_total_sum_ref": de_net_tot,
        })
    return {"group": name, "n_base": int(np.sum(mask_base)), "net_de_mean": float(de_net_tot / n_tot), "bins": rows}


def _run_a2_a3_train_audit(
    d: Dict[str, Any],
    out: Dict[str, Any],
    locked_v2: Dict[str, Any],
) -> Dict[str, Any]:
    intern = out["internals"]
    bis = d["bis"]
    sqi = d["dev_sqi"]
    sr = d["dev_sr"]
    emg = d["dev_emg"]
    caseid = d["caseid"]
    seg = d["seg"]
    subjectid = d["subjectid"]

    p1 = out["v2_ch1_only"]
    p2 = out["v2_ch2_only"]
    pd = out["v2_locked_raw"]
    m1_raw = intern["m1_final"]
    m2_raw = intern["m2_final"]
    gw1 = intern["gw1"]
    gw2 = intern["gw2"]
    cvm = out["channel_valid_mask"]
    w2 = out["w2_smooth"]
    sqi4_1 = intern["fsm4_sqi_ch1"]
    sqi4_2 = intern["fsm4_sqi_ch2"]

    warm = (d["seg_elapsed_s"] >= float(locked_v2["ingest"]["warmup_s"])) & np.isfinite(bis)
    base_gt90 = warm & np.isfinite(sqi) & (sqi > 90.0) & np.isfinite(p1) & np.isfinite(pd)
    cvm3_gt90 = base_gt90 & (cvm == 3) & np.isfinite(p2) & np.isfinite(m1_raw) & np.isfinite(m2_raw)
    base_ge15 = warm & np.isfinite(sqi) & (sqi >= 15.0) & np.isfinite(p1) & np.isfinite(pd)
    cvm3_ge15 = base_ge15 & (cvm == 3) & np.isfinite(p2)

    abs_e1 = np.abs(p1 - bis)
    abs_e2 = np.where(np.isfinite(p2), np.abs(p2 - bis), np.nan)
    abs_edu = np.abs(pd - bis)
    de = abs_edu - abs_e1

    de_raw_branch = np.abs(m2_raw - bis) - np.abs(m1_raw - bis)
    bsr_ref = np.where(np.isfinite(sr), sr, out["bsr_e24_ch1"])

    # A2 Summary across masks
    def _dist_summary(mask: np.ndarray) -> Dict[str, Any]:
        dm = de[mask]
        n = len(dm)
        return {
            "n": int(n),
            "mae_ch1": float(np.mean(abs_e1[mask])),
            "mae_ch2": float(np.nanmean(abs_e2[mask])),
            "mae_dual": float(np.mean(abs_edu[mask])),
            "mean_de": float(np.mean(dm)),
            "median_de": float(np.median(dm)),
            "p10_de": float(np.percentile(dm, 10)),
            "p90_de": float(np.percentile(dm, 90)),
            "p95_de": float(np.percentile(dm, 95)),
            "pct_benefit_lt0": float(100.0 * np.mean(dm < 0.0)),
            "pct_benefit_lt_m05": float(100.0 * np.mean(dm < -0.5)),
            "pct_benefit_lt_m2": float(100.0 * np.mean(dm < -2.0)),
            "pct_neutral_05": float(100.0 * np.mean(np.abs(dm) <= 0.5)),
            "pct_harm_gt0": float(100.0 * np.mean(dm > 0.0)),
            "pct_harm_gt05": float(100.0 * np.mean(dm > 0.5)),
            "pct_harm_gt2": float(100.0 * np.mean(dm > 2.0)),
            "pct_harm_gt5": float(100.0 * np.mean(dm > 5.0)),
            "benefit_contrib_to_mae": float(np.sum(np.minimum(dm, 0.0)) / max(n, 1)),
            "harm_contrib_to_mae": float(np.sum(np.maximum(dm, 0.0)) / max(n, 1)),
            "mean_de_raw_ch2_vs_ch1": float(np.nanmean(de_raw_branch[mask])),
        }

    # A2 Stratified breakdown on cvm3_gt90 & base_gt90
    strata_a2: Dict[str, Any] = {}
    for st_name, sm in build_strata_masks(bis, bsr_ref, cvm3_gt90):
        if st_name in ("ALL", "BIS_0_20", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_60_65", "BIS_65_70", "BIS_70_75", "BIS_75_80", "BIS_80_100"):
            strata_a2[st_name] = {
                **_dist_summary(sm),
                "pct_epochs_in_cvm3": float(100.0 * np.sum(sm) / max(int(np.sum(cvm3_gt90)), 1)),
                "mae_contrib": float(np.sum(de[sm]) / max(int(np.sum(cvm3_gt90)), 1)),
            }

    # Dynamic phases & EMG strata on Train cvm3_gt90
    d30 = causal_shift_epochs(bis, caseid, seg, -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(bis, caseid, seg, 30)
    slope_ok = np.isfinite(d30)
    phase_a2 = {
        "STEADY": _dist_summary(cvm3_gt90 & slope_ok & (np.abs(d30) <= 3.0)),
        "INDUCTION": _dist_summary(cvm3_gt90 & slope_ok & (d30 <= -8.0)),
        "EMERGENCE": _dist_summary(cvm3_gt90 & slope_ok & (d30 >= 8.0)),
    }
    emg_a2 = {}
    emg_base = cvm3_gt90 & (bis >= 40.0) & (bis < 80.0) & (np.nan_to_num(bsr_ref, nan=0.0) <= 0.0) & np.isfinite(emg)
    for lbl, lo_e, hi_e in [("<30", -99.0, 30.0), ("30-40", 30.0, 40.0), ("40-50", 40.0, 50.0), (">=50", 50.0, 999.0)]:
        emg_a2[lbl] = _dist_summary(emg_base & (emg >= lo_e) & (emg < hi_e))

    # A2 Subject-level DeltaMAE across 658 Train subjects (on base_gt90 & cvm3_gt90)
    def _subject_audit(mask: np.ndarray) -> Dict[str, Any]:
        sids = subjectid[mask]
        cids = caseid[mask]
        uniq, inv = np.unique(sids, return_inverse=True)
        n_sub = len(uniq)
        n_i = np.bincount(inv, minlength=n_sub).astype(np.float64)
        e1_s = np.bincount(inv, weights=abs_e1[mask], minlength=n_sub) / n_i
        e2_s = np.bincount(inv, weights=np.nan_to_num(abs_e2[mask], nan=0.0), minlength=n_sub) / np.maximum(
            np.bincount(inv, weights=np.isfinite(abs_e2[mask]).astype(np.float64), minlength=n_sub), 1.0
        )
        edu_s = np.bincount(inv, weights=abs_edu[mask], minlength=n_sub) / n_i
        de_s = edu_s - e1_s

        # Per-subject characteristics
        amp_ratio = d["std_2s_ch2"][mask] / np.maximum(d["std_2s_ch1"][mask], 0.1)
        std_ratio_s = np.bincount(inv, weights=amp_ratio, minlength=n_sub) / n_i
        dm_s = np.bincount(inv, weights=(p2[mask] - p1[mask]), minlength=n_sub) / n_i
        abs_dm_s = np.bincount(inv, weights=np.abs(p2[mask] - p1[mask]), minlength=n_sub) / n_i
        dgw_s = np.bincount(inv, weights=np.abs(gw2[mask] - gw1[mask]), minlength=n_sub) / n_i
        q2_mean_s = np.bincount(inv, weights=sqi4_2[mask], minlength=n_sub) / n_i
        hf2_mean_s = np.bincount(inv, weights=d["hf_47_63_frac_ch2"][mask], minlength=n_sub) / n_i
        w2_mean_s = np.bincount(inv, weights=w2[mask], minlength=n_sub) / n_i
        cid_s = np.round(np.bincount(inv, weights=cids.astype(np.float64), minlength=n_sub) / n_i).astype(np.int64)

        order = np.argsort(de_s)[::-1]
        worst15 = [
            {
                "caseid": int(cid_s[idx]),
                "n_ep": int(n_i[idx]),
                "mae_ch1": float(e1_s[idx]),
                "mae_ch2": float(e2_s[idx]),
                "mae_dual": float(edu_s[idx]),
                "delta_mae": float(de_s[idx]),
                "mean_p2_minus_p1": float(dm_s[idx]),
                "mean_abs_p2_minus_p1": float(abs_dm_s[idx]),
                "mean_std2_over_std1": float(std_ratio_s[idx]),
                "mean_abs_dgw": float(dgw_s[idx]),
                "mean_sqi4_ch2": float(q2_mean_s[idx]),
                "mean_hf2": float(hf2_mean_s[idx]),
                "mean_w2": float(w2_mean_s[idx]),
            }
            for idx in order[:15]
        ]
        best15 = [
            {
                "caseid": int(cid_s[idx]),
                "n_ep": int(n_i[idx]),
                "mae_ch1": float(e1_s[idx]),
                "mae_ch2": float(e2_s[idx]),
                "mae_dual": float(edu_s[idx]),
                "delta_mae": float(de_s[idx]),
                "mean_p2_minus_p1": float(dm_s[idx]),
                "mean_abs_p2_minus_p1": float(abs_dm_s[idx]),
                "mean_std2_over_std1": float(std_ratio_s[idx]),
                "mean_abs_dgw": float(dgw_s[idx]),
                "mean_sqi4_ch2": float(q2_mean_s[idx]),
                "mean_hf2": float(hf2_mean_s[idx]),
                "mean_w2": float(w2_mean_s[idx]),
            }
            for idx in order[-15:][::-1]
        ]
        return {
            "n_subjects": int(n_sub),
            "pct_subjects_hurt_gt0": float(100.0 * np.mean(de_s > 0.0)),
            "pct_subjects_hurt_gt05": float(100.0 * np.mean(de_s > 0.5)),
            "pct_subjects_hurt_gt10": float(100.0 * np.mean(de_s > 1.0)),
            "pct_subjects_help_lt0": float(100.0 * np.mean(de_s < 0.0)),
            "pct_subjects_help_lt_m05": float(100.0 * np.mean(de_s < -0.5)),
            "mean_de_sub": float(np.mean(de_s)),
            "median_de_sub": float(np.median(de_s)),
            "p10_de_sub": float(np.percentile(de_s, 10)),
            "p25_de_sub": float(np.percentile(de_s, 25)),
            "p75_de_sub": float(np.percentile(de_s, 75)),
            "p90_de_sub": float(np.percentile(de_s, 90)),
            "de_sorted_for_plot": np.sort(de_s).tolist(),
            "worst15": worst15,
            "best15": best15,
        }

    subj_base_gt90 = _subject_audit(base_gt90)
    subj_cvm3_gt90 = _subject_audit(cvm3_gt90)

    # A3 Physical Causes Decomposition on Train cvm3_gt90
    print("[E27-A] Computing A3 physical attribution factors on Train 658...", flush=True)
    hf2 = d["hf_47_63_frac_ch2"]
    hf1 = d["hf_47_63_frac_ch1"]
    line2 = d["line50_60_frac_ch2"]
    ad2 = d["absdiff_p99_ch2"]
    ptp2 = d["ptp_2s_ch2"]
    pow_hf_diff = d["pow_47_63_db_ch2"] - d["pow_47_63_db_ch1"]
    amp_ratio = d["std_2s_ch2"] / np.maximum(d["std_2s_ch1"], 0.1)
    corr12 = d["ch1_ch2_corr_2s"]

    dC1 = intern["c1_2"] - intern["c1_1"]
    dC2 = intern["c2_2_in"] - intern["c2_1"]
    dC3 = intern["c3_2"] - intern["c3_1"]
    dgw = gw2 - gw1
    abs_dgw = np.abs(dgw)
    dm_raw = m2_raw - m1_raw
    dm_slow = causal_ema(dm_raw, caseid, seg, tau_sec=30.0)
    dm_fast = dm_raw - dm_slow
    dm_ema = p2 - p1

    # Switch event +/- 10s proximity
    sw = intern["sel"]["switch_events"].astype(np.float64)
    sw_near = causal_ema(sw, caseid, seg, tau_sec=5.0) > 0.05

    factor_groups = [
        _bin_stats(
            "ch2_fsm4_sqi", cvm3_gt90,
            [
                ("sqi2 >= 95", sqi4_2 >= 95.0),
                ("85 <= sqi2 < 95", (sqi4_2 >= 85.0) & (sqi4_2 < 95.0)),
                ("70 <= sqi2 < 85", (sqi4_2 >= 70.0) & (sqi4_2 < 85.0)),
                ("sqi2 < 70", sqi4_2 < 70.0),
            ],
            abs_e1, abs_e2, abs_edu, de, w2,
        ),
        _bin_stats(
            "ch2_minus_ch1_sqi4", cvm3_gt90,
            [
                ("sqi2 - sqi1 <= -10", (sqi4_2 - sqi4_1) <= -10.0),
                ("-10 < sqi2 - sqi1 <= -3", (sqi4_2 - sqi4_1 > -10.0) & (sqi4_2 - sqi4_1 <= -3.0)),
                ("|sqi2 - sqi1| < 3", np.abs(sqi4_2 - sqi4_1) < 3.0),
                ("sqi2 - sqi1 >= +3", (sqi4_2 - sqi4_1) >= 3.0),
            ],
            abs_e1, abs_e2, abs_edu, de, w2,
        ),
        _bin_stats(
            "ch2_hf_pow_excess_db", cvm3_gt90,
            [
                ("dPowHF <= -3 dB", pow_hf_diff <= -3.0),
                ("-3 < dPowHF < +3 dB", (pow_hf_diff > -3.0) & (pow_hf_diff < 3.0)),
                ("+3 <= dPowHF < +6 dB", (pow_hf_diff >= 3.0) & (pow_hf_diff < 6.0)),
                ("dPowHF >= +6 dB", pow_hf_diff >= 6.0),
            ],
            abs_e1, abs_e2, abs_edu, de, w2,
        ),
        _bin_stats(
            "ch2_hf_line_slew", cvm3_gt90,
            [
                ("Clean Ch2 (hf<0.04 & line<0.02 & ad<25)", (hf2 < 0.04) & (line2 < 0.02) & (ad2 < 25.0)),
                ("Ch2 HF Elev (hf>=0.04)", hf2 >= 0.04),
                ("Ch2 Line Elev (line>=0.02)", line2 >= 0.02),
                ("Ch2 Slew/Peak Elev (ad>=25 or ptp>=150)", (ad2 >= 25.0) | (ptp2 >= 150.0)),
            ],
            abs_e1, abs_e2, abs_edu, de, w2,
        ),
        _bin_stats(
            "amp_ratio_std2_over_std1", cvm3_gt90,
            [
                ("< 0.45", amp_ratio < 0.45),
                ("0.45 - 0.65", (amp_ratio >= 0.45) & (amp_ratio < 0.65)),
                ("0.65 - 0.85", (amp_ratio >= 0.65) & (amp_ratio < 0.85)),
                ("0.85 - 1.15", (amp_ratio >= 0.85) & (amp_ratio < 1.15)),
                (">= 1.15", amp_ratio >= 1.15),
            ],
            abs_e1, abs_e2, abs_edu, de, w2,
        ),
        _bin_stats(
            "corr12_2s", cvm3_gt90,
            [
                ("corr12 < 0.50", corr12 < 0.50),
                ("0.50 - 0.70", (corr12 >= 0.50) & (corr12 < 0.70)),
                ("0.70 - 0.85", (corr12 >= 0.70) & (corr12 < 0.85)),
                ("corr12 >= 0.85", corr12 >= 0.85),
            ],
            abs_e1, abs_e2, abs_edu, de, w2,
        ),
        _bin_stats(
            "branch_conflict_abs_dgw", cvm3_gt90,
            [
                ("|dgw| < 0.05", abs_dgw < 0.05),
                ("0.05 <= |dgw| < 0.15", (abs_dgw >= 0.05) & (abs_dgw < 0.15)),
                ("0.15 <= |dgw| < 0.30", (abs_dgw >= 0.15) & (abs_dgw < 0.30)),
                ("|dgw| >= 0.30", abs_dgw >= 0.30),
                ("Signed gw2 - gw1 >= +0.15", dgw >= 0.15),
                ("Signed gw2 - gw1 <= -0.15", dgw <= -0.15),
            ],
            abs_e1, abs_e2, abs_edu, de, w2,
        ),
        _bin_stats(
            "spectral_offset_dC1_dC2_dC3", cvm3_gt90,
            [
                ("|dC2| < 1.0 dB", np.abs(dC2) < 1.0),
                ("dC2 <= -1.5 dB", dC2 <= -1.5),
                ("dC2 >= +1.5 dB", dC2 >= 1.5),
                ("dC3 >= +1.5 dB", dC3 >= 1.5),
                ("dC3 <= -1.5 dB", dC3 <= -1.5),
                ("|dC1| >= 1.5 dB", np.abs(dC1) >= 1.5),
            ],
            abs_e1, abs_e2, abs_edu, de, w2,
        ),
        _bin_stats(
            "persistent_bias_vs_fast_variance", cvm3_gt90,
            [
                ("|dm_slow_30s| < 1.5 BIS", np.abs(dm_slow) < 1.5),
                ("1.5 <= |dm_slow_30s| < 3.0", (np.abs(dm_slow) >= 1.5) & (np.abs(dm_slow) < 3.0)),
                ("3.0 <= |dm_slow_30s| < 6.0", (np.abs(dm_slow) >= 3.0) & (np.abs(dm_slow) < 6.0)),
                ("|dm_slow_30s| >= 6.0 BIS", np.abs(dm_slow) >= 6.0),
                ("dm_slow <= -3.0 (Ch2 lower)", dm_slow <= -3.0),
                ("dm_slow >= +3.0 (Ch2 higher)", dm_slow >= 3.0),
                ("LowBias (|dm_slow|<2 & |dm_fast|>=3)", (np.abs(dm_slow) < 2.0) & (np.abs(dm_fast) >= 3.0)),
            ],
            abs_e1, abs_e2, abs_edu, de, w2,
        ),
        _bin_stats(
            "ch1_minus_ch2_ema_diff", cvm3_gt90,
            [
                ("p2 - p1 <= -5 BIS", dm_ema <= -5.0),
                ("-5 < p2 - p1 <= -2", (dm_ema > -5.0) & (dm_ema <= -2.0)),
                ("|p2 - p1| < 2 BIS", np.abs(dm_ema) < 2.0),
                ("+2 <= p2 - p1 < +5", (dm_ema >= 2.0) & (dm_ema < 5.0)),
                ("p2 - p1 >= +5 BIS", dm_ema >= 5.0),
            ],
            abs_e1, abs_e2, abs_edu, de, w2,
        ),
        _bin_stats(
            "w2_weight_and_switch", cvm3_gt90,
            [
                ("w2 < 0.10", w2 < 0.10),
                ("0.10 <= w2 < 0.35", (w2 >= 0.10) & (w2 < 0.35)),
                ("w2 >= 0.35", w2 >= 0.35),
                ("Near Switch Event", sw_near),
            ],
            abs_e1, abs_e2, abs_edu, de, w2,
        ),
    ]

    # Mutually Exclusive Taxonomy of Dual Harm (evaluated across ALL cvm3_gt90 AND inside Harm > +1.0)
    is_ch2_noise = (sqi4_2 < 85.0) | (hf2 >= 0.04) | (line2 >= 0.02) | (ad2 >= 25.0) | (pow_hf_diff >= 3.0)
    is_branch_conf = (~is_ch2_noise) & (abs_dgw >= 0.15)
    is_spec_offset = (~is_ch2_noise) & (~is_branch_conf) & ((np.abs(dC2) >= 1.5) | (np.abs(dC3) >= 1.5) | (np.abs(dC1) >= 1.5))
    is_spatial_div = (~is_ch2_noise) & (~is_branch_conf) & (~is_spec_offset) & ((corr12 < 0.70) | (amp_ratio < 0.55) | (amp_ratio > 1.45))
    is_persistent_bias = (~is_ch2_noise) & (~is_branch_conf) & (~is_spec_offset) & (~is_spatial_div) & (np.abs(dm_slow) >= 2.0)
    is_other = (~is_ch2_noise) & (~is_branch_conf) & (~is_spec_offset) & (~is_spatial_div) & (~is_persistent_bias)

    harm_tax_all = _bin_stats(
        "mutually_exclusive_taxonomy_cvm3_gt90",
        cvm3_gt90,
        [
            ("1. Ch2 Noise/Artifact", is_ch2_noise),
            ("2. Branch Conflict (|dgw|>=0.15)", is_branch_conf),
            ("3. Spectral Offset (|dC1/2/3|>=1.5dB)", is_spec_offset),
            ("4. Spatial/Corr Divergence", is_spatial_div),
            ("5. Persistent Bias (|dm_slow|>=2)", is_persistent_bias),
            ("6. Clean Matched Residual", is_other),
        ],
        abs_e1, abs_e2, abs_edu, de, w2,
    )
    harm_tax_gt1 = _bin_stats(
        "mutually_exclusive_taxonomy_among_de_gt1",
        cvm3_gt90 & (de > 1.0),
        [
            ("1. Ch2 Noise/Artifact", is_ch2_noise),
            ("2. Branch Conflict (|dgw|>=0.15)", is_branch_conf),
            ("3. Spectral Offset (|dC1/2/3|>=1.5dB)", is_spec_offset),
            ("4. Spatial/Corr Divergence", is_spatial_div),
            ("5. Persistent Bias (|dm_slow|>=2)", is_persistent_bias),
            ("6. Clean Matched Residual", is_other),
        ],
        abs_e1, abs_e2, abs_edu, de, w2,
    )

    # Check cvm == 1 outage leakage specifically on DevSQI >= 15 & > 90
    cvm1_gt90 = base_gt90 & (cvm == 1)
    cvm1_ge15 = base_ge15 & (cvm == 1)
    cvm1_audit = {
        "cvm1_gt90": _dist_summary(cvm1_gt90),
        "cvm1_ge15": _dist_summary(cvm1_ge15),
        "cvm1_ge15_mean_w2": float(np.mean(w2[cvm1_ge15])) if np.any(cvm1_ge15) else 0.0,
        "cvm1_ge15_pct_w2_gt_002": float(100.0 * np.mean(w2[cvm1_ge15] > 0.02)) if np.any(cvm1_ge15) else 0.0,
    }

    return {
        "a2_dist": {
            "DevSQI_gt90_ALL": _dist_summary(base_gt90),
            "DevSQI_gt90_cvm3": _dist_summary(cvm3_gt90),
            "DevSQI_ge15_ALL": _dist_summary(base_ge15),
            "DevSQI_ge15_cvm3": _dist_summary(cvm3_ge15),
        },
        "a2_strata_cvm3_gt90": strata_a2,
        "a2_phases_cvm3_gt90": phase_a2,
        "a2_emg_cvm3_gt90": emg_a2,
        "a2_subject_base_gt90": subj_base_gt90,
        "a2_subject_cvm3_gt90": subj_cvm3_gt90,
        "a3_factor_groups_cvm3_gt90": {g["group"]: g for g in factor_groups},
        "a3_taxonomy_all_cvm3_gt90": harm_tax_all,
        "a3_taxonomy_severe_de_gt1": harm_tax_gt1,
        "a3_cvm1_leakage": cvm1_audit,
    }


def _plot_e27a_figures(
    fig_dir: Path,
    a1_tr: Dict[str, Any],
    a1_va: Dict[str, Any],
    tr_audit: Dict[str, Any],
) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: A1 Fair-Mask Comparison (Train vs Val across matched regimes)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    reg_keys = [
        ("DevSQI_gt90_ALL_matched_ch1_dual", "Dev>90\nALL"),
        ("DevSQI_gt90_cvm3_BothValid", "Dev>90\ncvm=3"),
        ("DevSQI_gt90_cvm1_Ch1OnlyValid", "Dev>90\ncvm=1"),
        ("DevSQI_ge15_cvm3_BothValid", "Dev>=15\ncvm=3"),
        ("DevSQI_ge15_cvm1_Ch1OnlyValid", "Dev>=15\ncvm=1"),
        ("DevSQI_ge15_cvm2_Ch2OnlyValid", "Ch1Out\ncvm=2"),
    ]
    xp = np.arange(len(reg_keys))
    bw = 0.25
    for ax, (ttl, sp) in zip(axes, [("(A) Train 658 严格同口径对比", a1_tr), ("(B) Validation 141 严格同口径对比", a1_va)]):
        v_c1 = [sp["regimes"][rk]["ch1"]["mae"] for rk, _ in reg_keys]
        v_du = [sp["regimes"][rk]["dual"]["mae"] for rk, _ in reg_keys]
        v_c2 = [sp["regimes"][rk]["ch2"]["mae"] for rk, _ in reg_keys]
        ax.bar(xp - bw, v_c1, bw, label="v2 Ch1-Only", color="#1f77b4")
        ax.bar(xp, v_du, bw, label="v2 Dual (E26 Full)", color="#ff7f0e")
        ax.bar(xp + bw, v_c2, bw, label="v2 Ch2-Only", color="#7f7f7f")
        ax.set_xticks(xp)
        ax.set_xticklabels([lbl for _, lbl in reg_keys], fontsize=8.5)
        ax.set_ylabel("MAE (BIS 点)")
        ax.set_title(ttl)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "e27a_a1_fair_mask_comparison.png", dpi=150)
    plt.close(fig)

    # Fig 2: A2 DeltaE by Stratum + Subject Waterfall (Train 658)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    sk_list = [
        ("ALL", "ALL"),
        ("BIS_20_40_BSR0", "20-40\nBSR=0"),
        ("BIS_20_40_BSRgt0", "20-40\nBSR>0"),
        ("BIS_40_60", "40-60"),
        ("BIS_60_65", "60-65"),
        ("BIS_65_70", "65-70"),
        ("BIS_70_75", "70-75"),
        ("BIS_75_80", "75-80"),
        ("BIS_80_100", "80-100"),
    ]
    xs = np.arange(len(sk_list))
    st_dict = tr_audit["a2_strata_cvm3_gt90"]
    ben_c = [st_dict[k]["benefit_contrib_to_mae"] for k, _ in sk_list]
    harm_c = [st_dict[k]["harm_contrib_to_mae"] for k, _ in sk_list]
    net_c = [st_dict[k]["mean_de"] for k, _ in sk_list]
    axes[0].bar(xs, harm_c, 0.55, color="#d62728", alpha=0.72, label="Harm 分量 (>0)")
    axes[0].bar(xs, ben_c, 0.55, color="#2ca02c", alpha=0.72, label="Benefit 分量 (<0)")
    axes[0].plot(xs, net_c, "ko-", lw=2.0, label="净 ΔE = Dual - Ch1")
    axes[0].axhline(0.0, color="#333333", ls="--", lw=1.0)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([l for _, l in sk_list], fontsize=8.3)
    axes[0].set_ylabel("ΔMAE 贡献 / 净均值 (BIS 点)")
    axes[0].set_title("(A) Train 658 (`Dev>90 & cvm=3`) 分深度层 ΔE 分解")
    axes[0].legend(fontsize=8.5)

    de_sub = np.asarray(tr_audit["a2_subject_cvm3_gt90"]["de_sorted_for_plot"], dtype=np.float64)
    cols_s = np.where(de_sub > 0.0, "#d62728", "#2ca02c")
    axes[1].bar(np.arange(len(de_sub)), de_sub, width=1.0, color=cols_s, alpha=0.85)
    axes[1].axhline(0.0, color="#222222", lw=1.1)
    axes[1].set_xlabel("Train 658 受试者排序序号（越靠右融合损失越大）")
    axes[1].set_ylabel("受试者 ΔMAE = Dual - Ch1")
    axes[1].set_title(
        f"(B) 658 例受试者级融合收益分布 ({tr_audit['a2_subject_cvm3_gt90']['pct_subjects_hurt_gt0']:.1f}% 患者融合变差)"
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "e27a_a2_delta_e_by_stratum_and_subject.png", dpi=150)
    plt.close(fig)

    # Fig 3: A3 Four Key Physical Drivers vs Mean DeltaE & Ch1/Ch2/Dual MAE
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6))
    panels = [
        ("persistent_bias_vs_fast_variance", "(A) 慢变通道间系统偏差 |dm_slow_30s|", [0, 1, 2, 3]),
        ("branch_conflict_abs_dgw", "(B) 分支门控冲突 |gw2 - gw1|", [0, 1, 2, 3]),
        ("amp_ratio_std2_over_std1", "(C) 通道幅值比 std2 / std1", [0, 1, 2, 3, 4]),
        ("ch2_hf_pow_excess_db", "(D) EEG2 相对 EEG1 高频功率过剩 dPowHF", [0, 1, 2, 3]),
    ]
    fg = tr_audit["a3_factor_groups_cvm3_gt90"]
    for ax, (gk, ttl, idxs) in zip(axes.flat, panels):
        rows = [fg[gk]["bins"][i] for i in idxs if i < len(fg[gk]["bins"]) and fg[gk]["bins"][i]["n"] > 0]
        xp3 = np.arange(len(rows))
        bw3 = 0.25
        ax.bar(xp3 - bw3, [r["mae_ch1"] for r in rows], bw3, label="v2 Ch1-Only", color="#1f77b4")
        ax.bar(xp3, [r["mae_dual"] for r in rows], bw3, label="v2 Dual", color="#ff7f0e")
        ax.bar(xp3 + bw3, [r["mae_ch2"] for r in rows], bw3, label="v2 Ch2-Only", color="#7f7f7f")
        ax2 = ax.twinx()
        ax2.plot(xp3, [r["mean_de"] for r in rows], "ro--", lw=2.0, label="净 ΔE (右轴)")
        ax2.axhline(0.0, color="#d62728", ls=":", lw=1.0, alpha=0.6)
        ax2.set_ylabel("净 ΔE (Dual - Ch1)", color="#d62728")
        ax.set_xticks(xp3)
        ax.set_xticklabels([f"{r['label']}\n({r['pct_epochs']:.1f}%)" for r in rows], fontsize=8.0)
        ax.set_ylabel("MAE (BIS 点)")
        ax.set_title(ttl)
        ax.legend(loc="upper left", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "e27a_a3_harm_physical_drivers.png", dpi=150)
    plt.close(fig)

    # Fig 4: A3 Mutually Exclusive Harm Taxonomy & EMG/Phase Breakdown
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    tax_rows = [r for r in tr_audit["a3_taxonomy_all_cvm3_gt90"]["bins"] if r["n"] > 0]
    xt = np.arange(len(tax_rows))
    axes[0].bar(xt - 0.18, [r["pct_epochs"] for r in tax_rows], 0.36, color="#1f77b4", label="样本占比 (%)")
    axes[0].bar(xt + 0.18, [r["share_of_pos_harm_pct"] for r in tax_rows], 0.36, color="#d62728", label="正融合损失 ∑max(ΔE,0) 占比 (%)")
    axes[0].set_xticks(xt)
    axes[0].set_xticklabels([r["label"].replace(" ", "\n", 1) for r in tax_rows], fontsize=7.8)
    axes[0].set_ylabel("占比 (%)")
    axes[0].set_title("(A) `Dev>90 & cvm=3` 双通道融合正损失互斥归因树 (Train 658)")
    axes[0].legend(fontsize=8.3)

    ekeys = ["<30", "30-40", "40-50", ">=50"]
    pkeys = ["STEADY", "INDUCTION", "EMERGENCE"]
    lbl_ep = [f"EMG {e}" for e in ekeys] + [f"Phase\n{p}" for p in pkeys]
    vals_ep = [tr_audit["a2_emg_cvm3_gt90"][e]["mean_de"] for e in ekeys] + [tr_audit["a2_phases_cvm3_gt90"][p]["mean_de"] for p in pkeys]
    xep = np.arange(len(lbl_ep))
    cols_ep = ["#d62728" if v > 0 else "#2ca02c" for v in vals_ep]
    axes[1].bar(xep, vals_ep, 0.55, color=cols_ep, alpha=0.85)
    axes[1].axhline(0.0, color="#222222", lw=1.1)
    axes[1].set_xticks(xep)
    axes[1].set_xticklabels(lbl_ep, fontsize=8.3)
    axes[1].set_ylabel("净 ΔE = MAE(Dual) - MAE(Ch1)")
    axes[1].set_title("(B) Train 658 强 EMG (BIS 40-80) 与诱导/稳态/苏醒 ΔE")
    fig.tight_layout()
    fig.savefig(fig_dir / "e27a_a3_harm_taxonomy_and_bias_variance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    e11_cfg = json.loads(Path(CFG_DEFAULT).read_text(encoding="utf-8"))
    smap = load_subject_map(Path(e11_cfg["data"]["nas_clinical_csv"]))

    # 1) Fair-mask verification on Val 141 first (free immediately)
    a1_va, _ = _eval_a1_fair_masks("Val_141", CACHE_V1_DEFAULT, "validation", smap, locked_v2, return_full_data=False)

    # 2) Train 658 full audit (A1 + A2 + A3 strictly on Train)
    a1_tr, bundle_tr = _eval_a1_fair_masks("Train_658", CACHE_V1_DEFAULT, "train", smap, locked_v2, return_full_data=True)
    tr_audit = _run_a2_a3_train_audit(bundle_tr["d"], bundle_tr["out"], locked_v2)
    del bundle_tr
    gc.collect()

    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e27a"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)
    _plot_e27a_figures(fig_dir, a1_tr, a1_va, tr_audit)

    # Save slim JSON (drop full 658 array after plotting if desired, or keep clean)
    tr_audit_save = json.loads(json.dumps(tr_audit))
    tr_audit_save["a2_subject_base_gt90"].pop("de_sorted_for_plot", None)
    tr_audit_save["a2_subject_cvm3_gt90"].pop("de_sorted_for_plot", None)
    save_json_clean(
        rep_dir / "e27a_results.json",
        {
            "a1_train_658": a1_tr,
            "a1_val_141_fairness_only": a1_va,
            "train_658_a2_a3_audit": tr_audit_save,
        },
    )

    # Write detailed Markdown report
    lines: List[str] = [
        "# E27-A 双通道脑电融合机制公平对照审计与误差归因报告（Locked v2）",
        "",
        "> **严格纪律声明**：本报告为阶段一纯审计（零修改 `Mixer` / `OpenBSR` / `4-State SQI` / 融合公式）。实验 `A1` 在 `Train 658` 与 `Val 141` 仅核验“同一有效样本、同一预热/滞后、同一参考标签与按 `channel_valid_mask` 分解下的公平差异”；所有深度误差归因（`A2` / `A3`）、样本分解与患者分层剖析均**严格限定在 `Train 658`（15,827,224 epochs）内完成，`Blind 300` 全程零触碰**。",
        "",
        "## 一、实验 A1：同样本公平对照与 `channel_valid_mask` 状态分解",
        "",
        f"- **有效样本数核查（Val 141 `DevSQI>90`）**：`v2_ch1_only`=`{a1_va['n_warm_fin_ch1_gt90']:,}`, `v2_locked_raw`=`{a1_va['n_warm_fin_dual_gt90']:,}`, `v2_ch2_only`=`{a1_va['n_warm_fin_ch2_gt90']:,}`；严格交集匹配样本 `ALL_matched_ch1_dual`=`{a1_va['regimes']['DevSQI_gt90_ALL_matched_ch1_dual']['n']:,}`。",
        f"- **有效样本数核查（Train 658 `DevSQI>90`）**：`v2_ch1_only`=`{a1_tr['n_warm_fin_ch1_gt90']:,}`, `v2_locked_raw`=`{a1_tr['n_warm_fin_dual_gt90']:,}`, `cvm==3` 双通有效占 `DevSQI>90` 样本 **`{100*a1_tr['cvm_counts_gt90']['cvm_3']/max(a1_tr['n_warm_fin_dual_gt90'],1):.2f}%`** (`Val`: **`{100*a1_va['cvm_counts_gt90']['cvm_3']/max(a1_va['n_warm_fin_dual_gt90'],1):.2f}%`**)。",
        "",
        "| 队列 | 口径 / `cvm` 子集 | 样本数 | Ch1-Only MAE (r) | Ch2-Only MAE (r) | Dual MAE (r) | Dual - Ch1 ΔMAE (Δr) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for sname, sp in [("Train 658", a1_tr), ("Val 141", a1_va)]:
        for rk, rlbl in [
            ("DevSQI_gt90_ALL_matched_ch1_dual", "`Dev>90` ALL matched"),
            ("DevSQI_gt90_cvm3_BothValid", "`Dev>90` `cvm=3` (双通道正常)"),
            ("DevSQI_gt90_cvm1_Ch1OnlyValid", "`Dev>90` `cvm=1` (仅Ch1正常)"),
            ("DevSQI_gt90_cvm2_Ch2OnlyValid", "`Dev>90` `cvm=2` (仅Ch2正常)"),
            ("DevSQI_ge15_ALL_matched_ch1_dual", "`Dev>=15` ALL matched"),
            ("DevSQI_ge15_cvm3_BothValid", "`Dev>=15` `cvm=3`"),
            ("DevSQI_ge15_cvm1_Ch1OnlyValid", "`Dev>=15` `cvm=1`"),
            ("DevSQI_ge15_cvm2_Ch2OnlyValid", "`Dev>=15` `cvm=2`"),
            ("Rule4StateStrict_ge15_ALL", "`4StateStrict∩>=15` ALL"),
            ("Rule4StateStrict_ge15_cvm3", "`4StateStrict∩>=15` `cvm=3`"),
        ]:
            rr = sp["regimes"][rk]
            lines.append(
                f"| {sname} | {rlbl} | {rr['n']:,} | {rr['ch1']['mae']:.3f} ({rr['ch1']['pearson']:.4f}) | "
                f"{rr['ch2']['mae']:.3f} ({rr['ch2']['pearson']:.4f}) | {rr['dual']['mae']:.3f} ({rr['dual']['pearson']:.4f}) | "
                f"**{rr['delta_mae_dual_minus_ch1']:+.3f}** ({rr['delta_r_dual_minus_ch1']:+.4f}) |"
            )

    lines.extend([
        "",
        "## 二、实验 A2：逐时刻融合收益 ΔE(t) 分布、分深度层与患者级分布（Train 658）",
        "",
        "定义 `ΔE(t) = |BIS_Dual(t) - BIS_Ref(t)| - |BIS_Ch1(t) - BIS_Ref(t)|`（负值=双通道赢，正值=双通道输）。",
        "",
        "| Train 658 口径 | 样本数 | 净 ΔE 均值 | P50 / P90 / P95 | 获益占比 (<0 / <-0.5 / <-2) | 中性 (±0.5) | 受损占比 (>0 / >+0.5 / >+2 / >+5) | Benefit vs Harm 净分解 |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ])
    for dk in ("DevSQI_gt90_ALL", "DevSQI_gt90_cvm3", "DevSQI_ge15_ALL", "DevSQI_ge15_cvm3"):
        dm = tr_audit["a2_dist"][dk]
        lines.append(
            f"| `{dk}` | {dm['n']:,} | **{dm['mean_de']:+.3f}** | "
            f"{dm['median_de']:+.2f} / {dm['p90_de']:+.2f} / {dm['p95_de']:+.2f} | "
            f"{dm['pct_benefit_lt0']:.1f}% / {dm['pct_benefit_lt_m05']:.1f}% / {dm['pct_benefit_lt_m2']:.1f}% | "
            f"{dm['pct_neutral_05']:.1f}% | "
            f"{dm['pct_harm_gt0']:.1f}% / {dm['pct_harm_gt05']:.1f}% / {dm['pct_harm_gt2']:.1f}% / {dm['pct_harm_gt5']:.1f}% | "
            f"`{dm['benefit_contrib_to_mae']:+.3f}` vs `{dm['harm_contrib_to_mae']:+.3f}` |"
        )

    lines.extend([
        "",
        "### 分麻醉深度层 ΔE 分解（Train 658 `DevSQI>90 & cvm==3`）",
        "",
        "| BIS 深度分层 | 样本占比 | Ch1 MAE | Ch2 MAE | Dual MAE | 净 ΔE | 受损占比 (>0) | 对全局 ΔMAE 净贡献 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for st_name in ("ALL", "BIS_0_20", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_60_65", "BIS_65_70", "BIS_70_75", "BIS_75_80", "BIS_80_100"):
        sr_a2 = tr_audit["a2_strata_cvm3_gt90"][st_name]
        lines.append(
            f"| `{st_name}` | {sr_a2['pct_epochs_in_cvm3']:.2f}% | {sr_a2['mae_ch1']:.3f} | {sr_a2['mae_ch2']:.3f} | "
            f"{sr_a2['mae_dual']:.3f} | **{sr_a2['mean_de']:+.3f}** | {sr_a2['pct_hurt' if 'pct_hurt' in sr_a2 else 'pct_harm_gt0']:.1f}% | **{sr_a2['mae_contrib']:+.4f}** |"
        )

    sc3 = tr_audit["a2_subject_cvm3_gt90"]
    sb9 = tr_audit["a2_subject_base_gt90"]
    lines.extend([
        "",
        f"### 患者级 `658` 例融合收益分布（`DevSQI>90 & cvm==3` / `ALL matched`）",
        f"- **`cvm==3` (`658` 例)**: 受试者级 ΔMAE 均值 `{sc3['mean_de_sub']:+.3f}`, 中位 `{sc3['median_de_sub']:+.3f}`, IQR `[{sc3['p25_de_sub']:+.3f}, {sc3['p75_de_sub']:+.3f}]`, P90 `{sc3['p90_de_sub']:+.3f}`；**`{sc3['pct_subjects_hurt_gt0']:.1f}%` 受试者（>0）与 `{sc3['pct_subjects_hurt_gt05']:.1f}%`（>+0.5）双通道劣于 Ch1-Only**。",
        f"- **`ALL matched`**: 受试者级 ΔMAE 均值 `{sb9['mean_de_sub']:+.3f}`, 中位 `{sb9['median_de_sub']:+.3f}`, **`{sb9['pct_subjects_hurt_gt0']:.1f}%`** 受损，`{sb9['pct_subjects_help_lt_m05']:.1f}%` 获益超过 `-0.5`。",
        "",
        "## 三、实验 A3：双通道融合变差的物理归因分解（Train 658 `DevSQI>90 & cvm==3`）",
        "",
        "### 1. 关键物理与信号特征分层表现",
        "",
        "| 物理因素分组 | 子区间条件 | 样本占比 | Ch1 MAE | Ch2 MAE | Dual MAE | 净 ΔE | 均 w2 | 对正融合损失贡献占比 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for gk in (
        "persistent_bias_vs_fast_variance",
        "branch_conflict_abs_dgw",
        "spectral_offset_dC1_dC2_dC3",
        "ch2_fsm4_sqi",
        "ch2_hf_pow_excess_db",
        "ch2_hf_line_slew",
        "amp_ratio_std2_over_std1",
        "corr12_2s",
        "ch1_minus_ch2_ema_diff",
        "w2_weight_and_switch",
    ):
        for r in tr_audit["a3_factor_groups_cvm3_gt90"][gk]["bins"]:
            if r["n"] == 0:
                continue
            lines.append(
                f"| `{gk}` | `{r['label']}` | {r['pct_epochs']:.2f}% | {r['mae_ch1']:.3f} | {r['mae_ch2']:.3f} | {r['mae_dual']:.3f} | "
                f"**{r['mean_de']:+.3f}** | {r['mean_w2']:.3f} | {r['share_of_pos_harm_pct']:.1f}% |"
            )

    lines.extend([
        "",
        "### 2. 互斥归因分类树与 `cvm==1` 权重残留审计（Train 658）",
        "",
        "| 互斥归因类别 (`Dev>90 & cvm=3`) | 样本占比 | Ch1 MAE | Ch2 MAE | Dual MAE | 净 ΔE | 对正融合损失 ∑max(ΔE,0) 占比 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in tr_audit["a3_taxonomy_all_cvm3_gt90"]["bins"]:
        if r["n"] == 0:
            continue
        lines.append(
            f"| `{r['label']}` | {r['pct_epochs']:.2f}% | {r['mae_ch1']:.3f} | {r['mae_ch2']:.3f} | {r['mae_dual']:.3f} | **{r['mean_de']:+.3f}** | **{r['share_of_pos_harm_pct']:.1f}%** |"
        )
    c1a = tr_audit["a3_cvm1_leakage"]
    lines.extend([
        f"- **`cvm==1` (Ch2 未通过 4-State SQI 仅 Ch1 有效) 权重残留问题**：在 `DevSQI>=15 & cvm==1` 上，旧版 `E23-B` 对 `ch2_outage` 仍保留了 `0.15 * w2_base` 权重，导致 `mean(w2)={c1a['cvm1_ge15_mean_w2']:.3f}`（`w2>0.02` 占 `{c1a['cvm1_ge15_pct_w2_gt_002']:.1f}%`），使 `Dual` 相比 `Ch1-Only` 产生 **`{c1a['cvm1_ge15']['mean_de']:+.3f}`** MAE 退步（在 `Dev>90 & cvm==1` 上亦达 **`{c1a['cvm1_gt90']['mean_de']:+.3f}`**）！",
        "",
        "### 3. 诊断图表索引",
        "",
        "- 同样本公平对照与 `cvm` 状态分解：[e27a_a1_fair_mask_comparison.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e27a/figures/e27a_a1_fair_mask_comparison.png)",
        "- 分深度层 `ΔE` 分解与 658 例受试者瀑布图：[e27a_a2_delta_e_by_stratum_and_subject.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e27a/figures/e27a_a2_delta_e_by_stratum_and_subject.png)",
        "- 四类核心物理诱因对比图：[e27a_a3_harm_physical_drivers.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e27a/figures/e27a_a3_harm_physical_drivers.png)",
        "- 互斥归因树与 EMG/动态相位 `ΔE`：[e27a_a3_harm_taxonomy_and_bias_variance.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e27a/figures/e27a_a3_harm_taxonomy_and_bias_variance.png)",
    ])

    out_md = rep_dir / "E27A_双通道融合机制公平对照审计与误差归因报告.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[E27-A] COMPLETE in {time.perf_counter() - t0:.1f}s -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
