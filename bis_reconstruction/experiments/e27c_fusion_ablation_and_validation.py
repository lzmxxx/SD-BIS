"""E27-C: Controlled 6-Model Dual-Channel Fusion Ablation & Locked Validation (Train 658 + Val 141).

Loads frozen ``locked_pipeline_v2.json`` and ``e27_fusion_config.json`` (fitted strictly on
Train 658 5-fold CV in E27-B) with ZERO parameter fitting. Evaluates M0..M5 on strict fair-matched
masks across Train (658) and untouched Validation (141), computes 2000-rep subject-clustered
paired Bootstrap CIs on Val 141, generates 4 figures, JSON, and final Chinese report.

Blind (300) is NEVER loaded or touched in E27.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import (  # noqa: E402
    QualityRuleConfig,
    SQI_STATE_UNKNOWN_HOLD,
    SQI_STATE_VALID_GOOD,
    apply_bounded_hold,
)
from bis_reconstruction.core.dual_channel_fusion import (  # noqa: E402
    DualChannelFusionConfig,
    REGIME_BOTH_BAD,
    REGIME_BOTH_GOOD,
    REGIME_CH1_BETTER,
    REGIME_CH1_OUTAGE,
    REGIME_CH2_BETTER,
    REGIME_CH2_OUTAGE,
    infer_e27_from_v2_outputs,
)
from bis_reconstruction.core.eval_helpers import (  # noqa: E402
    CACHE_V1_DEFAULT,
    CFG_DEFAULT,
    bootstrap_paired_comparisons,
    eval_models_across_strata,
    save_json_clean,
    setup_mpl,
)
from bis_reconstruction.core.inference_pipeline import (  # noqa: E402
    EEG_ONLY_INFERENCE_COLS,
    infer_v2_from_eeg_dict,
)
from bis_reconstruction.core.io_loader import (  # noqa: E402
    load_subject_map,
    load_vista_reconstruct_split,
)
from bis_reconstruction.core.metrics import (  # noqa: E402
    compute_basic_metrics,
    compute_coverage_and_max_gap,
)
from bis_reconstruction.core.output_timing import causal_shift_epochs  # noqa: E402

LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"
E27_FUSION_CFG_PATH = ROOT / "bis_reconstruction" / "configs" / "e27_fusion_config.json"

E27C_COLS: List[str] = list(
    dict.fromkeys(["bis", "dev_sqi", "dev_sr", "dev_emg", *EEG_ONLY_INFERENCE_COLS])
)

MODEL_ORDER_6: Tuple[str, ...] = (
    "M0_Orig_v2_Full",
    "M1_v2_EEG1_Only",
    "M2_v2_EEG2_Only",
    "M3_C1_Fallback",
    "M4_C2_QualityWeighted",
    "M5_C3_QualityCompat",
)

MODEL_ORDER_5_FAIR: Tuple[str, ...] = (
    "M0_Orig_v2_Full",
    "M1_v2_EEG1_Only",
    "M3_C1_Fallback",
    "M4_C2_QualityWeighted",
    "M5_C3_QualityCompat",
)


def _eval_split_e27c(
    split_label: str,
    split_key: str,
    subject_map: Dict[int, str],
    locked_v2: Dict[str, Any],
    e27_cfg: Dict[str, Any],
    *,
    is_val_split: bool = False,
) -> Tuple[Dict[str, Any], Set[str], Dict[str, Any]]:
    print(f"[E27-C] Loading {split_label} ({split_key})...", flush=True)
    d = load_vista_reconstruct_split(
        CACHE_V1_DEFAULT, split_key, subject_map, cols=E27C_COLS, allow_blind_split=False
    )
    n_cases = int(d["n_cases"])
    n_subjects = int(d["n_subjects"])
    n_epochs = int(len(d["bis"]))
    subjects = {str(s) for s in d["subject_labels"]}

    print(f"[E27-C] Running Locked v2 + M3/M4/M5 inference on {split_label} (cases={n_cases}, epochs={n_epochs:,})...", flush=True)
    v2_out = infer_v2_from_eeg_dict(d, locked_v2, return_internals=True)
    qbase = QualityRuleConfig(**locked_v2["quality_rule_base"])

    cfg_m3 = DualChannelFusionConfig.from_dict(e27_cfg["M3_c1_fallback"])
    cfg_m4 = DualChannelFusionConfig.from_dict(e27_cfg["M4_c2_quality_weighted"])
    cfg_m5 = DualChannelFusionConfig.from_dict(e27_cfg["M5_c3_quality_compat"])

    f_m3 = infer_e27_from_v2_outputs(d, v2_out, qbase, cfg_m3, mode="c1_fallback")
    f_m4 = infer_e27_from_v2_outputs(d, v2_out, qbase, cfg_m4, mode="c2_quality_weighted")
    f_m5 = infer_e27_from_v2_outputs(d, v2_out, qbase, cfg_m5, mode="c3_quality_compat")

    bis = d["bis"]
    sqi = d["dev_sqi"]
    sr = d["dev_sr"]
    emg = d["dev_emg"]
    caseid = d["caseid"]
    seg = d["seg"]
    subjectid = d["subjectid"]

    warm = (d["seg_elapsed_s"] >= float(locked_v2["ingest"]["warmup_s"])) & np.isfinite(bis)
    sqi_ok = np.isfinite(sqi)
    sr_ok = np.isfinite(sr)
    bsr_ref = np.where(sr_ok, sr, v2_out["bsr_e24_ch1"])

    sqi_state = v2_out["sqi_state"]
    cvm = v2_out["channel_valid_mask"]

    preds_raw: Dict[str, np.ndarray] = {
        "M0_Orig_v2_Full": v2_out["v2_locked_raw"],
        "M1_v2_EEG1_Only": v2_out["v2_ch1_only"],
        "M2_v2_EEG2_Only": v2_out["v2_ch2_only"],
        "M3_C1_Fallback": f_m3["bis_final"],
        "M4_C2_QualityWeighted": f_m4["bis_final"],
        "M5_C3_QualityCompat": f_m5["bis_final"],
    }

    # Bounded hold versions under 4-State RT
    h_m1 = apply_bounded_hold(v2_out["v2_ch1_only"], sqi_state, caseid, seg)
    h_m2 = apply_bounded_hold(v2_out["v2_ch2_only"], sqi_state, caseid, seg)
    preds_rt: Dict[str, np.ndarray] = {
        "M0_Orig_v2_Full": v2_out["v2_locked_realtime"],
        "M1_v2_EEG1_Only": h_m1["bis_realtime"],
        "M2_v2_EEG2_Only": h_m2["bis_realtime"],
        "M3_C1_Fallback": f_m3["bis_realtime"],
        "M4_C2_QualityWeighted": f_m4["bis_realtime"],
        "M5_C3_QualityCompat": f_m5["bis_realtime"],
    }

    # Strict common finiteness across the 5 active clinical models (M0, M1, M3, M4, M5)
    fin5 = np.ones(n_epochs, dtype=bool)
    for k in MODEL_ORDER_5_FAIR:
        fin5 &= np.isfinite(preds_raw[k])

    eval_masks: Dict[str, np.ndarray] = {
        "DevSQI_gt90": warm & sqi_ok & (sqi > 90.0),
        "DevSQI_ge15": warm & sqi_ok & (sqi >= 15.0),
        "Rule4State_Strict_and_DevSQI_ge15": warm & (sqi_state == SQI_STATE_VALID_GOOD) & sqi_ok & (sqi >= 15.0),
        "Rule4State_RT_and_DevSQI_ge15": warm & np.isin(sqi_state, [SQI_STATE_VALID_GOOD, SQI_STATE_UNKNOWN_HOLD]) & sqi_ok & (sqi >= 15.0),
        "Ch1Outage_cvm2_and_DevSQI_ge15": warm & (cvm == 2) & sqi_ok & (sqi >= 15.0),
        "Ch2Outage_cvm1_and_DevSQI_ge15": warm & (cvm == 1) & sqi_ok & (sqi >= 15.0),
        "DevSQI_gt90_cvm3": warm & sqi_ok & (sqi > 90.0) & (cvm == 3),
    }

    strata_keep = (
        "ALL",
        "BIS_0_20",
        "BIS_20_40_ALL",
        "BIS_20_40_BSR0",
        "BIS_20_40_BSRgt0",
        "BIS_40_60",
        "BIS_60_80",
        "BIS_80_100",
    )

    masks_res: Dict[str, Any] = {}
    for mname, mk in eval_masks.items():
        # Fair-matched mask for M0, M1, M3, M4, M5 (plus M2 on its finite subset within mk)
        mk5 = mk & fin5
        sub_5 = eval_models_across_strata(
            {k: preds_raw[k] for k in MODEL_ORDER_5_FAIR},
            bis,
            bsr_ref,
            subjectid,
            mk5,
            selected_strata=strata_keep,
        )
        sub_m2 = eval_models_across_strata(
            {"M2_v2_EEG2_Only": preds_raw["M2_v2_EEG2_Only"]},
            bis,
            bsr_ref,
            subjectid,
            mk & np.isfinite(preds_raw["M2_v2_EEG2_Only"]),
            selected_strata=strata_keep,
        )
        merged: Dict[str, Any] = {
            st_k: {
                **{m: sub_5[m]["strata"][st_k] for m in MODEL_ORDER_5_FAIR},
                "M2_v2_EEG2_Only": sub_m2["M2_v2_EEG2_Only"]["strata"][st_k],
            }
            for st_k in strata_keep
        }
        masks_res[mname] = merged

    # Real-time WithHold evaluation on Rule4State_RT
    mk_rt = eval_masks["Rule4State_RT_and_DevSQI_ge15"]
    fin5_rt = np.ones(n_epochs, dtype=bool)
    for k in MODEL_ORDER_5_FAIR:
        fin5_rt &= np.isfinite(preds_rt[k])
    rt_raw = eval_models_across_strata(
        {k: preds_rt[k] for k in MODEL_ORDER_5_FAIR},
        bis,
        bsr_ref,
        subjectid,
        mk_rt & fin5_rt,
        selected_strata=strata_keep,
    )
    rt_held_res = {
        st_k: {m: rt_raw[m]["strata"][st_k] for m in MODEL_ORDER_5_FAIR}
        for st_k in strata_keep
    }

    # Dynamic phases & EMG strata on DevSQI_gt90
    d30 = causal_shift_epochs(bis, caseid, seg, -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(bis, caseid, seg, 30)
    slope_ok = np.isfinite(d30)
    mk90_5 = eval_masks["DevSQI_gt90"] & fin5
    phase_masks = {
        "STEADY": mk90_5 & slope_ok & (np.abs(d30) <= 3.0),
        "INDUCTION": mk90_5 & slope_ok & (d30 <= -8.0),
        "EMERGENCE": mk90_5 & slope_ok & (d30 >= 8.0),
    }
    phase_res: Dict[str, Any] = {}
    for pn, pm in phase_masks.items():
        phase_res[pn] = {k: compute_basic_metrics(preds_raw[k][pm], bis[pm]) for k in MODEL_ORDER_5_FAIR}

    emg_base = mk90_5 & (bis >= 40.0) & (bis < 80.0) & (np.nan_to_num(bsr_ref, nan=0.0) <= 0.0) & np.isfinite(emg)
    emg_res: Dict[str, Any] = {}
    for elbl, lo_e, hi_e in [("<30", -99.0, 30.0), ("30-40", 30.0, 40.0), ("40-50", 40.0, 50.0), (">=50", 50.0, 999.0)]:
        em = emg_base & (emg >= lo_e) & (emg < hi_e)
        emg_res[elbl] = {k: compute_basic_metrics(preds_raw[k][em], bis[em]) for k in MODEL_ORDER_5_FAIR}

    # Switching, weights, coverage, and suppression retention diagnostics
    sw_m0 = np.zeros(n_epochs, dtype=bool)
    diff_cvm = np.abs(np.diff(cvm.astype(np.int32), prepend=cvm[0])) > 0
    same_seg = (caseid == np.roll(caseid, 1)) & (seg == np.roll(seg, 1))
    sw_m0 = diff_cvm & same_seg
    sw_m0[0] = False

    fusion_objs = {"M3_C1_Fallback": f_m3, "M4_C2_QualityWeighted": f_m4, "M5_C3_QualityCompat": f_m5}
    sup_sr40_ge50 = warm & sqi_ok & (sqi >= 50.0) & (bis < 20.0) & sr_ok & (sr >= 40.0)
    sup_sr20_gt90 = warm & sqi_ok & (sqi > 90.0) & sr_ok & (sr >= 20.0)

    total_warm_hours = float(np.sum(warm)) * 0.5 / 3600.0
    switching_stats: Dict[str, Any] = {}
    for mkey in ("M0_Orig_v2_Full", "M3_C1_Fallback", "M4_C2_QualityWeighted", "M5_C3_QualityCompat"):
        p = preds_raw[mkey]
        if mkey == "M0_Orig_v2_Full":
            sw = sw_m0
            w2_arr = v2_out["w2_smooth"]
            st_arr = sqi_state
        else:
            fo = fusion_objs[mkey]
            sw = fo["switch_events"]
            w2_arr = fo["w2"]
            st_arr = fo["valid_state"]
        sw_w = sw & warm
        jumps = np.abs(np.diff(p, prepend=p[0]))[sw_w]
        j_fin = jumps[np.isfinite(jumps)]
        cov_s = compute_coverage_and_max_gap(warm & (st_arr == SQI_STATE_VALID_GOOD), warm, caseid, seg, step_sec=0.5)
        cov_rt = compute_coverage_and_max_gap(
            warm & np.isin(st_arr, [SQI_STATE_VALID_GOOD, SQI_STATE_UNKNOWN_HOLD]), warm, caseid, seg, step_sec=0.5
        )
        switching_stats[mkey] = {
            "n_switches_warm": int(np.sum(sw_w)),
            "switches_per_hour": float(np.sum(sw_w) / max(total_warm_hours, 1e-6)),
            "p95_switch_jump": float(np.percentile(j_fin, 95)) if len(j_fin) else 0.0,
            "mean_switch_jump": float(np.mean(j_fin)) if len(j_fin) else 0.0,
            "mean_w2_gt90": float(np.mean(w2_arr[mk90_5])),
            "mean_w2_gt90_cvm3": float(np.mean(w2_arr[eval_masks["DevSQI_gt90_cvm3"] & fin5])),
            "mean_w2_cvm1": float(np.mean(w2_arr[eval_masks["Ch2Outage_cvm1_and_DevSQI_ge15"] & fin5])),
            "mean_w2_cvm2": float(np.mean(w2_arr[eval_masks["Ch1Outage_cvm2_and_DevSQI_ge15"] & fin5])),
            "cov_4state_strict": cov_s,
            "cov_4state_rt": cov_rt,
        }

    # True suppression retention under Q_max >= 65 and under 4-State SQI
    q1 = f_m5["Q1"]
    q2 = f_m5["Q2"]
    scomp = f_m5["compat_score"]
    reg = f_m5["channel_regime"]
    bsr_retention = {
        "n_sup_sr40_ge50": int(np.sum(sup_sr40_ge50)),
        "qmax_ge65_sr40_pct": float(100.0 * np.mean(np.maximum(q1[sup_sr40_ge50], q2[sup_sr40_ge50]) >= 65.0)),
        "strict_4state_sr40_pct": float(100.0 * np.mean((sqi_state == SQI_STATE_VALID_GOOD)[sup_sr40_ge50])),
        "rt_4state_sr40_pct": float(100.0 * np.mean(np.isin(sqi_state, [SQI_STATE_VALID_GOOD, SQI_STATE_UNKNOWN_HOLD])[sup_sr40_ge50])),
        "n_sup_sr20_gt90": int(np.sum(sup_sr20_gt90)),
        "qmax_ge65_sr20_gt90_pct": float(100.0 * np.mean(np.maximum(q1[sup_sr20_gt90], q2[sup_sr20_gt90]) >= 65.0)),
    }

    # Regime summary on Dev>=15
    m15 = eval_masks["DevSQI_ge15"]
    n15 = max(int(np.sum(m15)), 1)
    regime_summary = []
    for rid, rlbl in [
        (REGIME_BOTH_GOOD, "1.BothGood"),
        (REGIME_CH1_BETTER, "2.Ch1Better"),
        (REGIME_CH2_BETTER, "3.Ch2Better"),
        (REGIME_CH1_OUTAGE, "4.Ch1Outage"),
        (REGIME_CH2_OUTAGE, "5.Ch2Outage"),
        (REGIME_BOTH_BAD, "6.BothBad"),
    ]:
        rm = m15 & (reg == rid)
        rm5 = rm & fin5
        regime_summary.append({
            "regime_id": rid,
            "label": rlbl,
            "n": int(np.sum(rm)),
            "pct": float(100.0 * np.sum(rm) / n15),
            "mae_m0": compute_basic_metrics(preds_raw["M0_Orig_v2_Full"][rm5], bis[rm5])["mae"],
            "mae_m1": compute_basic_metrics(preds_raw["M1_v2_EEG1_Only"][rm5], bis[rm5])["mae"],
            "mae_m3": compute_basic_metrics(preds_raw["M3_C1_Fallback"][rm5], bis[rm5])["mae"],
            "mae_m4": compute_basic_metrics(preds_raw["M4_C2_QualityWeighted"][rm5], bis[rm5])["mae"],
            "mae_m5": compute_basic_metrics(preds_raw["M5_C3_QualityCompat"][rm5], bis[rm5])["mae"],
            "q1_mean": float(np.mean(q1[rm])) if np.any(rm) else 0.0,
            "q2_mean": float(np.mean(q2[rm])) if np.any(rm) else 0.0,
        })

    # Epoch-level & subject-level harm/gain vs M0 and vs M1
    ae0 = np.abs(preds_raw["M0_Orig_v2_Full"] - bis)
    ae1 = np.abs(preds_raw["M1_v2_EEG1_Only"] - bis)
    ae5 = np.abs(preds_raw["M5_C3_QualityCompat"] - bis)
    epoch_subject_dist: Dict[str, Any] = {}
    for label, mk_d in [
        ("DevSQI_gt90", mk90_5),
        ("Rule4State_Strict_and_DevSQI_ge15", eval_masks["Rule4State_Strict_and_DevSQI_ge15"] & fin5),
        ("DevSQI_ge15", m15 & fin5),
    ]:
        de_5_vs_0 = (ae5 - ae0)[mk_d]
        de_5_vs_1 = (ae5 - ae1)[mk_d]
        u_sids, inv = np.unique(subjectid[mk_d], return_inverse=True)
        cnt = np.bincount(inv).astype(np.float64)
        subj_d50 = np.bincount(inv, weights=de_5_vs_0) / np.maximum(cnt, 1.0)
        subj_d51 = np.bincount(inv, weights=de_5_vs_1) / np.maximum(cnt, 1.0)
        epoch_subject_dist[label] = {
            "n_epochs": int(np.sum(mk_d)),
            "n_subjects": int(len(u_sids)),
            "m5_vs_m0_mean_de": float(np.mean(de_5_vs_0)),
            "m5_vs_m0_epoch_improved_pct": float(100.0 * np.mean(de_5_vs_0 < -0.05)),
            "m5_vs_m0_epoch_degraded_pct": float(100.0 * np.mean(de_5_vs_0 > 0.05)),
            "m5_vs_m0_subj_improved": int(np.sum(subj_d50 < 0.0)),
            "m5_vs_m0_subj_degraded": int(np.sum(subj_d50 > 0.0)),
            "m5_vs_m1_mean_de": float(np.mean(de_5_vs_1)),
            "m5_vs_m1_subj_improved": int(np.sum(subj_d51 < 0.0)),
            "m5_vs_m1_subj_degraded": int(np.sum(subj_d51 > 0.0)),
        }

    # Validation plot diagnostics + 2000-rep subject-clustered Bootstrap CIs
    boot: Dict[str, Any] = {}
    val_plot_diag: Dict[str, Any] = {}
    if is_val_split:
        print(f"[E27-C] Running 2000-rep subject-clustered Bootstrap CIs on {split_label}...", flush=True)
        pairs = [
            ("M0_Orig_v2_Full", "M3_C1_Fallback"),
            ("M0_Orig_v2_Full", "M4_C2_QualityWeighted"),
            ("M0_Orig_v2_Full", "M5_C3_QualityCompat"),
            ("M1_v2_EEG1_Only", "M3_C1_Fallback"),
            ("M1_v2_EEG1_Only", "M4_C2_QualityWeighted"),
            ("M1_v2_EEG1_Only", "M5_C3_QualityCompat"),
            ("M3_C1_Fallback", "M5_C3_QualityCompat"),
            ("M4_C2_QualityWeighted", "M5_C3_QualityCompat"),
        ]
        boot["DevSQI_gt90"] = bootstrap_paired_comparisons(
            pairs, preds_raw, bis, bsr_ref, subjectid, mk90_5,
            strata_names=("ALL", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_80_100"),
            n_boot=2000,
        )
        boot["DevSQI_ge15"] = bootstrap_paired_comparisons(
            pairs, preds_raw, bis, bsr_ref, subjectid, m15 & fin5,
            strata_names=("ALL",),
            n_boot=2000,
        )
        boot["Rule4State_Strict_and_DevSQI_ge15"] = bootstrap_paired_comparisons(
            pairs, preds_raw, bis, bsr_ref, subjectid, eval_masks["Rule4State_Strict_and_DevSQI_ge15"] & fin5,
            strata_names=("ALL", "BIS_40_60", "BIS_60_80"),
            n_boot=2000,
        )
        boot["Ch1Outage_cvm2_and_DevSQI_ge15"] = bootstrap_paired_comparisons(
            [("M1_v2_EEG1_Only", "M5_C3_QualityCompat"), ("M0_Orig_v2_Full", "M5_C3_QualityCompat"), ("M1_v2_EEG1_Only", "M3_C1_Fallback")],
            preds_raw, bis, bsr_ref, subjectid, eval_masks["Ch1Outage_cvm2_and_DevSQI_ge15"] & fin5,
            strata_names=("ALL",),
            n_boot=2000,
        )

        # Save lightweight Val diagnostics for plots
        mk_c3_90 = eval_masks["DevSQI_gt90_cvm3"] & fin5
        s_bins = []
        for s_lbl, lo_s, hi_s in [("<0.35", -0.1, 0.35), ("0.35-0.55", 0.35, 0.55), ("0.55-0.75", 0.55, 0.75), ("0.75-0.90", 0.75, 0.90), (">=0.90", 0.90, 1.1)]:
            sm = mk_c3_90 & (scomp >= lo_s) & (scomp < hi_s)
            s_bins.append({
                "label": s_lbl,
                "pct": float(100.0 * np.sum(sm) / max(int(np.sum(mk_c3_90)), 1)),
                "w2_m0": float(np.mean(v2_out["w2_smooth"][sm])) if np.any(sm) else 0.0,
                "w2_m5": float(np.mean(f_m5["w2"][sm])) if np.any(sm) else 0.0,
                "de_m5_m0": float(np.mean((ae5 - ae0)[sm])) if np.any(sm) else 0.0,
                "de_m0_m1": float(np.mean((ae0 - ae1)[sm])) if np.any(sm) else 0.0,
            })

        # Per-subject DeltaMAE on Val Dev>90
        _, inv90 = np.unique(subjectid[mk90_5], return_inverse=True)
        cnt90 = np.bincount(inv90).astype(np.float64)
        subj_d50_90 = np.bincount(inv90, weights=(ae5 - ae0)[mk90_5]) / np.maximum(cnt90, 1.0)
        subj_d51_90 = np.bincount(inv90, weights=(ae5 - ae1)[mk90_5]) / np.maximum(cnt90, 1.0)
        val_plot_diag = {
            "s_bins": s_bins,
            "subj_d50_90_sorted": np.sort(subj_d50_90).tolist(),
            "subj_d51_90_sorted": np.sort(subj_d51_90).tolist(),
        }

    res = {
        "cohort": {"n_cases": n_cases, "n_subjects": n_subjects, "n_epochs": n_epochs, "n_warm": int(np.sum(warm))},
        "masks_eval": masks_res,
        "rt_held_4state": rt_held_res,
        "dynamic_phases_gt90": phase_res,
        "emg_strata_gt90": emg_res,
        "switching_and_weights": switching_stats,
        "bsr_retention": bsr_retention,
        "regime_summary_ge15": regime_summary,
        "epoch_subject_dist": epoch_subject_dist,
        "bootstrap": boot,
    }
    del d, v2_out, f_m3, f_m4, f_m5, preds_raw, preds_rt
    gc.collect()
    return res, subjects, val_plot_diag


def _plot_e27c_figures(fig_dir: Path, va: Dict[str, Any], diag: Dict[str, Any]) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: S_compat Adaptive Down-weighting & Subject-Level DeltaMAE (Val 141)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))
    sb = diag["s_bins"]
    xs = np.arange(len(sb))
    axes[0].bar(xs - 0.18, [r["w2_m0"] for r in sb], 0.36, label="M0 (Locked v2) 平均 w2", color="#ff7f0e")
    axes[0].bar(xs + 0.18, [r["w2_m5"] for r in sb], 0.36, label="M5 (C3 自适应) 平均 w2", color="#2ca02c")
    ax0_r = axes[0].twinx()
    ax0_r.plot(xs, [r["de_m5_m0"] for r in sb], "bo-", lw=2.0, label="M5 - M0 ΔE (右轴, <0 为改善)")
    ax0_r.axhline(0.0, color="#555555", ls=":", lw=1.0)
    ax0_r.set_ylabel("M5 - M0 ΔE (BIS 点)", color="#1f77b4")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([f"{r['label']}\n({r['pct']:.1f}%)" for r in sb], fontsize=8.5)
    axes[0].set_ylabel("EEG2 融合权重 w2")
    axes[0].set_title("(A) Val 141 (`Dev>90 & cvm=3`) S_compat 分层降权与逐帧改善")
    axes[0].legend(loc="upper left", fontsize=8.3)
    ax0_r.legend(loc="upper right", fontsize=8.0)

    d50 = np.asarray(diag["subj_d50_90_sorted"], dtype=np.float64)
    d51 = np.asarray(diag["subj_d51_90_sorted"], dtype=np.float64)
    idx_s = np.arange(1, len(d50) + 1)
    axes[1].plot(idx_s, d50, color="#2ca02c", lw=2.2, label=f"M5 - M0 (改善 {int(np.sum(d50 < 0))}/{len(d50)} 受试者)")
    axes[1].plot(idx_s, d51, color="#1f77b4", lw=1.8, ls="--", label=f"M5 - M1(Ch1Only) (均值 {float(np.mean(d51)):+.3f})")
    axes[1].axhline(0.0, color="#d62728", ls=":", lw=1.2)
    axes[1].set_xlabel("Val 141 受试者排序序号")
    axes[1].set_ylabel("受试者级 ΔMAE (BIS 点)")
    axes[1].set_title("(B) Val 141 (`Dev>90`) 受试者级 ΔMAE 分布曲线")
    axes[1].legend(fontsize=8.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "e27c_epoch_delta_e_and_scompat.png", dpi=150)
    plt.close(fig)

    # Fig 2: M0..M5 Stratified MAE on Val 141 (DevSQI>90 vs Rule4State_Strict >= 15)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.4))
    strata_k = ["ALL", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_80_100"]
    st_lbls = ["ALL", "20-40\nBSR=0", "20-40\nBSR>0", "40-60", "60-80", "80-100"]
    m_plot = [
        ("M0_Orig_v2_Full", "M0 (Locked v2)", "#7f7f7f"),
        ("M1_v2_EEG1_Only", "M1 (Ch1-Only)", "#1f77b4"),
        ("M3_C1_Fallback", "M3 (C1 回退)", "#ff7f0e"),
        ("M4_C2_QualityWeighted", "M4 (C2 Q加权)", "#9467bd"),
        ("M5_C3_QualityCompat", "M5 (C3 完整融合)", "#2ca02c"),
    ]
    xm = np.arange(len(strata_k))
    bw = 0.16
    for pi, (mkey, mlbl, mcol) in enumerate(m_plot):
        vals90 = [va["masks_eval"]["DevSQI_gt90"][sk][mkey]["mae"] for sk in strata_k]
        vals4 = [va["masks_eval"]["Rule4State_Strict_and_DevSQI_ge15"][sk][mkey]["mae"] for sk in strata_k]
        off = (pi - 2.0) * bw
        axes[0].bar(xm + off, vals90, bw, label=mlbl, color=mcol)
        axes[1].bar(xm + off, vals4, bw, label=mlbl, color=mcol)
    for ax, title in [(axes[0], "(A) Val 141 `DevSQI > 90` 公平同掩码分层 MAE"), (axes[1], "(B) Val 141 `4-State Strict ∩ DevSQI>=15` 分层 MAE")]:
        ax.set_xticks(xm)
        ax.set_xticklabels(st_lbls, fontsize=8.5)
        ax.set_ylabel("MAE (BIS 点)")
        ax.set_title(title)
        ax.legend(fontsize=7.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "e27c_m0_m5_strata_mae_val.png", dpi=150)
    plt.close(fig)

    # Fig 3: Outage Rescue vs Global Dev>=15 & 6 Quality Regimes (Val 141)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.3))
    outage_masks = [
        ("DevSQI_ge15", "全局\nDev>=15"),
        ("Ch1Outage_cvm2_and_DevSQI_ge15", "Ch1断连\n(cvm=2)"),
        ("Ch2Outage_cvm1_and_DevSQI_ge15", "Ch2断连\n(cvm=1)"),
    ]
    xo = np.arange(len(outage_masks))
    for pi, (mkey, mlbl, mcol) in enumerate(m_plot):
        ov = [va["masks_eval"][mk]["ALL"][mkey]["mae"] for mk, _ in outage_masks]
        axes[0].bar(xo + (pi - 2.0) * bw, ov, bw, label=mlbl, color=mcol)
    axes[0].set_xticks(xo)
    axes[0].set_xticklabels([lbl for _, lbl in outage_masks], fontsize=8.8)
    axes[0].set_ylabel("MAE (BIS 点)")
    axes[0].set_title("(A) Val 141 全局可测与单通道断连回退 MAE 对照")
    axes[0].legend(fontsize=7.8)

    r_valid = [r for r in va["regime_summary_ge15"] if r["n"] > 0]
    xr = np.arange(len(r_valid))
    bw_r = 0.24
    axes[1].bar(xr - bw_r, [r["mae_m0"] for r in r_valid], bw_r, label="M0 (Locked v2)", color="#7f7f7f")
    axes[1].bar(xr, [r["mae_m1"] for r in r_valid], bw_r, label="M1 (Ch1-Only)", color="#1f77b4")
    axes[1].bar(xr + bw_r, [r["mae_m5"] for r in r_valid], bw_r, label="M5 (C3 完整融合)", color="#2ca02c")
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels([f"{r['label']}\n({r['pct']:.1f}%)" for r in r_valid], fontsize=8.0)
    axes[1].set_ylabel("MAE (BIS 点)")
    axes[1].set_title("(B) Val 141 (`Dev>=15`) 6类独立通道质量工况对比")
    axes[1].legend(fontsize=8.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "e27c_outage_coverage_and_regimes.png", dpi=150)
    plt.close(fig)

    # Fig 4: Val 141 Paired 2000-rep Subject-Clustered Bootstrap CI95 Forest Plot
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    rows_ci = [
        ("Dev>90: M5 - M0", va["bootstrap"]["DevSQI_gt90"]["M5_C3_QualityCompat - M0_Orig_v2_Full"]["ALL"]),
        ("Dev>90: M4 - M0", va["bootstrap"]["DevSQI_gt90"]["M4_C2_QualityWeighted - M0_Orig_v2_Full"]["ALL"]),
        ("Dev>90: M3 - M0", va["bootstrap"]["DevSQI_gt90"]["M3_C1_Fallback - M0_Orig_v2_Full"]["ALL"]),
        ("Dev>90: M5 - M1(Ch1Only)", va["bootstrap"]["DevSQI_gt90"]["M5_C3_QualityCompat - M1_v2_EEG1_Only"]["ALL"]),
        ("4StateStrict: M5 - M0", va["bootstrap"]["Rule4State_Strict_and_DevSQI_ge15"]["M5_C3_QualityCompat - M0_Orig_v2_Full"]["ALL"]),
        ("4StateStrict: M5 - M1", va["bootstrap"]["Rule4State_Strict_and_DevSQI_ge15"]["M5_C3_QualityCompat - M1_v2_EEG1_Only"]["ALL"]),
        ("Dev>=15: M5 - M0", va["bootstrap"]["DevSQI_ge15"]["M5_C3_QualityCompat - M0_Orig_v2_Full"]["ALL"]),
        ("Dev>=15: M5 - M1(Ch1Only)", va["bootstrap"]["DevSQI_ge15"]["M5_C3_QualityCompat - M1_v2_EEG1_Only"]["ALL"]),
        ("Ch1Outage: M5 - M1(Ch1Only)", va["bootstrap"]["Ch1Outage_cvm2_and_DevSQI_ge15"]["M5_C3_QualityCompat - M1_v2_EEG1_Only"]["ALL"]),
    ]
    y_pos = np.arange(len(rows_ci))[::-1]
    for yi, (lbl, cdict) in zip(y_pos, rows_ci):
        pt = float(cdict["pooled_delta_mae"])
        lo, hi = float(cdict["pooled_delta_mae_ci95"][0]), float(cdict["pooled_delta_mae_ci95"][1])
        col = "#2ca02c" if hi < 0 else ("#d62728" if lo > 0 else "#1f77b4")
        ax.errorbar(pt, yi, xerr=[[pt - lo], [hi - pt]], fmt="o", color=col, ecolor=col, capsize=4, ms=7, lw=2.0)
        ax.text(hi + 0.04, yi, f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]", va="center", fontsize=8.4)
    ax.axvline(0.0, color="#333333", ls="--", lw=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows_ci], fontsize=9.0)
    ax.set_xlabel("受试者聚簇 Bootstrap 2000次 ΔMAE (95% CI), < 0 表示前者更优")
    ax.set_title("Val 141 锁定验证配对 Bootstrap 95% 置信区间")
    lo_x = min(float(r[1]["pooled_delta_mae_ci95"][0]) for r in rows_ci) - 0.3
    hi_x = max(float(r[1]["pooled_delta_mae_ci95"][1]) for r in rows_ci) + 1.35
    ax.set_xlim(lo_x, hi_x)
    fig.tight_layout()
    fig.savefig(fig_dir / "e27c_val_bootstrap_ci_forest.png", dpi=150)
    plt.close(fig)


def _write_e27c_report(
    out_md: Path,
    tr: Dict[str, Any],
    va: Dict[str, Any],
    e27_cfg: Dict[str, Any],
) -> None:
    def _tbl_main(sd: Dict[str, Any], mask_key: str) -> List[str]:
        lines = [
            "| 模型 | N | MAE | RMSE | Bias | Pearson r | CCC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        mblock = sd["masks_eval"][mask_key]["ALL"]
        for mkey in MODEL_ORDER_6:
            r = mblock[mkey]
            lines.append(
                f"| `{mkey}` | {r['n']:,} | **{r['mae']:.3f}** | {r['rmse']:.3f} | {r['bias']:+.3f} | {r['pearson']:.4f} | {r['ccc']:.4f} |"
            )
        return lines

    def _tbl_strata(sd: Dict[str, Any], mask_key: str) -> List[str]:
        strata = ["ALL", "BIS_0_20", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_80_100"]
        hdr = "| 模型 | " + " | ".join(strata) + " |"
        sep = "| :--- | " + " | ".join([":---:"] * len(strata)) + " |"
        lines = [hdr, sep]
        for mkey in MODEL_ORDER_5_FAIR:
            vals = [f"{sd['masks_eval'][mask_key][s][mkey]['mae']:.3f}" for s in strata]
            lines.append(f"| `{mkey}` | " + " | ".join(vals) + " |")
        return lines

    b90 = va["bootstrap"]["DevSQI_gt90"]
    b15 = va["bootstrap"]["DevSQI_ge15"]
    b4 = va["bootstrap"]["Rule4State_Strict_and_DevSQI_ge15"]
    bc2 = va["bootstrap"]["Ch1Outage_cvm2_and_DevSQI_ge15"]
    va_esd = va["epoch_subject_dist"]["DevSQI_gt90"]
    va_br = va["bsr_retention"]
    sel = e27_cfg["selected_names"]

    md: List[str] = [
        "# E27-C 自适应双通道融合消融实验与锁定验证报告（Train 658 + Val 141）",
        "",
        "## 1. 实验设计、冻结配置与严格盲测纪律",
        "",
        "- **冻结前级算法**: `locked_pipeline_v2.json`（保留冻结 OpenBSR E24 B4、4-State Rule-SQI、E25 `General(C1, C2, C3)` Mixer 及滞回门控）。",
        f"- **冻结 E27 融合配置** (`e27_fusion_config.json`, 仅由 E27-B Train 658 5折CV选定): `M3={sel['M3']}`, `M4={sel['M4']}`, `M5={sel['M5']}`。",
        f"- **样本规模**: Train `n_cases={tr['cohort']['n_cases']}`, `n_subjects={tr['cohort']['n_subjects']}`；Val `n_cases={va['cohort']['n_cases']}`, `n_subjects={va['cohort']['n_subjects']}`；**Blind 300 全程未触碰**（受试者重叠数 = `0`）。",
        "",
        "## 2. 受控六模型消融对照总表（M0–M5）",
        "",
        "### 2.1 Validation (141) — `DevSQI > 90` 公平同掩码对照（M0/M1/M3/M4/M5 N完全一致）",
        "",
        *_tbl_main(va, "DevSQI_gt90"),
        "",
        "### 2.2 Validation (141) — `Rule4State_Strict ∩ DevSQI >= 15` 自主质控口径",
        "",
        *_tbl_main(va, "Rule4State_Strict_and_DevSQI_ge15"),
        "",
        "### 2.3 Validation (141) — `DevSQI >= 15` 全局可测与 `Ch1Outage (cvm=2)` 断连救援口径",
        "",
        *_tbl_main(va, "DevSQI_ge15"),
        "",
        "| `Ch1Outage (cvm=2 & DevSQI>=15)` | N | MAE | RMSE | Bias | Pearson r | CCC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mkey in MODEL_ORDER_6:
        r = va["masks_eval"]["Ch1Outage_cvm2_and_DevSQI_ge15"]["ALL"][mkey]
        md.append(f"| `{mkey}` | {r['n']:,} | **{r['mae']:.3f}** | {r['rmse']:.3f} | {r['bias']:+.3f} | {r['pearson']:.4f} | {r['ccc']:.4f} |")

    md.extend([
        "",
        "| `Ch2Outage (cvm=1 & DevSQI>=15)` | N | MAE | RMSE | Bias | Pearson r | CCC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for mkey in MODEL_ORDER_5_FAIR:
        r = va["masks_eval"]["Ch2Outage_cvm1_and_DevSQI_ge15"]["ALL"][mkey]
        md.append(f"| `{mkey}` | {r['n']:,} | {r['mae']:.3f} | {r['rmse']:.3f} | {r['bias']:+.3f} | {r['pearson']:.4f} | {r['ccc']:.4f} |")

    md.extend([
        "",
        "### 2.4 Train (658) 核心对照速览",
        "",
        *_tbl_main(tr, "DevSQI_gt90"),
        "",
        "## 3. Val 141 BIS 麻醉深度分层、动态阶段与 EMG 分层结果",
        "",
        "### 3.1 `DevSQI > 90` 麻醉深度分层 MAE（Val 141）",
        "",
        *_tbl_strata(va, "DevSQI_gt90"),
        "",
        "### 3.2 `Rule4State_Strict ∩ DevSQI >= 15` 麻醉深度分层 MAE（Val 141）",
        "",
        *_tbl_strata(va, "Rule4State_Strict_and_DevSQI_ge15"),
        "",
        "### 3.3 `Rule4State_RT(WithHold) ∩ DevSQI >= 15` 实时输出 MAE（Val 141）",
        "",
        "| 模型 | N | MAE (RT Held) | r | CCC |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for mkey in MODEL_ORDER_5_FAIR:
        r = va["rt_held_4state"]["ALL"][mkey]
        md.append(f"| `{mkey}` | {r['n']:,} | {r['mae']:.3f} | {r['pearson']:.4f} | {r['ccc']:.4f} |")

    md.extend([
        "",
        "### 3.4 动态阶段（Steady / Induction / Emergence）与 EMG 分层 MAE（Val 141 `Dev>90`）",
        "",
        "| 分层 | N | M0 MAE | M1 MAE | M3 MAE | M4 MAE | M5 MAE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pn in ("STEADY", "INDUCTION", "EMERGENCE"):
        pr = va["dynamic_phases_gt90"][pn]
        md.append(
            f"| Phase `{pn}` | {pr['M0_Orig_v2_Full']['n']:,} | {pr['M0_Orig_v2_Full']['mae']:.3f} | {pr['M1_v2_EEG1_Only']['mae']:.3f} | "
            f"{pr['M3_C1_Fallback']['mae']:.3f} | {pr['M4_C2_QualityWeighted']['mae']:.3f} | {pr['M5_C3_QualityCompat']['mae']:.3f} |"
        )
    for elbl in ("<30", "30-40", "40-50", ">=50"):
        er = va["emg_strata_gt90"][elbl]
        md.append(
            f"| EMG `{elbl}` | {er['M0_Orig_v2_Full']['n']:,} | {er['M0_Orig_v2_Full']['mae']:.3f} | {er['M1_v2_EEG1_Only']['mae']:.3f} | "
            f"{er['M3_C1_Fallback']['mae']:.3f} | {er['M4_C2_QualityWeighted']['mae']:.3f} | {er['M5_C3_QualityCompat']['mae']:.3f} |"
        )

    md.extend([
        "",
        "## 4. 覆盖率、切换平滑度、真实深抑制保留率与独立质量工况",
        "",
        "| 模型 (Val 141) | Warm Strict Cov | Strict Gap P95 (s) | Warm RT Cov | Mean w2 (`Dev>90`) | Mean w2 (`cvm=1`) | Switches/hr | P95 Jump (BIS) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for mkey in ("M0_Orig_v2_Full", "M3_C1_Fallback", "M4_C2_QualityWeighted", "M5_C3_QualityCompat"):
        sw = va["switching_and_weights"][mkey]
        md.append(
            f"| `{mkey}` | {100.0*sw['cov_4state_strict']['coverage']:.2f}% | {sw['cov_4state_strict']['p95_case_max_gap_s']:.1f} | "
            f"{100.0*sw['cov_4state_rt']['coverage']:.2f}% | {sw['mean_w2_gt90']:.4f} | {sw['mean_w2_cvm1']:.4f} | "
            f"{sw['switches_per_hour']:.2f} | {sw['p95_switch_jump']:.3f} |"
        )

    md.extend([
        "",
        f"- **Val 141 真实抑制保留率** (`SR>=40 & SQI>=50 & BIS<20`, n={va_br['n_sup_sr40_ge50']:,}): `max(Q1, Q2) >= 65` 保留率 = **{va_br['qmax_ge65_sr40_pct']:.2f}%**；`4-State Strict` = {va_br['strict_4state_sr40_pct']:.2f}%；`4-State RT` = {va_br['rt_4state_sr40_pct']:.2f}%。",
        f"- **Val 141 逐帧与受试者分布 (`Dev>90`)**: M5 vs M0 逐帧改善占比 = {va_esd['m5_vs_m0_epoch_improved_pct']:.1f}%（恶化 {va_esd['m5_vs_m0_epoch_degraded_pct']:.1f}%），受试者改善/恶化 = **{va_esd['m5_vs_m0_subj_improved']} / {va_esd['m5_vs_m0_subj_degraded']}**（共 {va_esd['n_subjects']} 例）；M5 vs M1 受试者改善/恶化 = {va_esd['m5_vs_m1_subj_improved']} / {va_esd['m5_vs_m1_subj_degraded']}。",
        "",
        "### Val 141 6类独立通道质量工况 (`Dev>=15`)",
        "",
        "| 工况 | N | 占比 | M0 MAE | M1 MAE | M3 MAE | M4 MAE | M5 MAE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in va["regime_summary_ge15"]:
        md.append(
            f"| {r['label']} | {r['n']:,} | {r['pct']:.2f}% | {r['mae_m0']:.3f} | {r['mae_m1']:.3f} | {r['mae_m3']:.3f} | {r['mae_m4']:.3f} | {r['mae_m5']:.3f} |"
        )

    md.extend([
        "",
        "## 5. Validation (141) 2000次受试者聚簇配对 Bootstrap 95% CI 检验",
        "",
        "| 配对比较（前者优于后者时 ΔMAE < 0） | 评价口径 | Pooled ΔMAE | 95% CI | 是否显著 |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])
    boot_rows = [
        ("M5 vs M0 (`Dev>90`)", "DevSQI>90 ALL", b90["M5_C3_QualityCompat - M0_Orig_v2_Full"]["ALL"]),
        ("M4 vs M0 (`Dev>90`)", "DevSQI>90 ALL", b90["M4_C2_QualityWeighted - M0_Orig_v2_Full"]["ALL"]),
        ("M3 vs M0 (`Dev>90`)", "DevSQI>90 ALL", b90["M3_C1_Fallback - M0_Orig_v2_Full"]["ALL"]),
        ("M5 vs M1(Ch1Only) (`Dev>90`)", "DevSQI>90 ALL", b90["M5_C3_QualityCompat - M1_v2_EEG1_Only"]["ALL"]),
        ("M5 vs M3 (`Dev>90`)", "DevSQI>90 ALL", b90["M5_C3_QualityCompat - M3_C1_Fallback"]["ALL"]),
        ("M5 vs M4 (`Dev>90`)", "DevSQI>90 ALL", b90["M5_C3_QualityCompat - M4_C2_QualityWeighted"]["ALL"]),
        ("M5 vs M0 (`Dev>90 40-60`)", "BIS 40-60", b90["M5_C3_QualityCompat - M0_Orig_v2_Full"]["BIS_40_60"]),
        ("M5 vs M0 (`4StateStrict >=15`)", "4StateStrict", b4["M5_C3_QualityCompat - M0_Orig_v2_Full"]["ALL"]),
        ("M5 vs M1 (`4StateStrict >=15`)", "4StateStrict", b4["M5_C3_QualityCompat - M1_v2_EEG1_Only"]["ALL"]),
        ("M5 vs M0 (`Dev>=15`)", "DevSQI>=15 ALL", b15["M5_C3_QualityCompat - M0_Orig_v2_Full"]["ALL"]),
        ("M5 vs M1 (`Dev>=15`)", "DevSQI>=15 ALL", b15["M5_C3_QualityCompat - M1_v2_EEG1_Only"]["ALL"]),
        ("M5 vs M1 (`Ch1Outage cvm=2`)", "cvm=2 & >=15", bc2["M5_C3_QualityCompat - M1_v2_EEG1_Only"]["ALL"]),
    ]
    for lbl, mdesc, cd in boot_rows:
        lo, hi = float(cd["pooled_delta_mae_ci95"][0]), float(cd["pooled_delta_mae_ci95"][1])
        sig = "是 (p<0.05)" if (hi < 0 or lo > 0) else "否 (跨0)"
        md.append(f"| {lbl} | {mdesc} | **{cd['pooled_delta_mae']:+.3f}** | [{lo:+.3f}, {hi:+.3f}] | {sig} |")

    md.extend([
        "",
        "## 6. 关键图表清单",
        "",
        "- `figures/e27c_epoch_delta_e_and_scompat.png`",
        "- `figures/e27c_m0_m5_strata_mae_val.png`",
        "- `figures/e27c_outage_coverage_and_regimes.png`",
        "- `figures/e27c_val_bootstrap_ci_forest.png`",
        "",
    ])
    out_md.write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    assert E27_FUSION_CFG_PATH.exists(), f"Missing frozen E27 config: {E27_FUSION_CFG_PATH}"
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    e27_cfg = json.loads(E27_FUSION_CFG_PATH.read_text(encoding="utf-8"))
    e11_cfg = json.loads(Path(CFG_DEFAULT).read_text(encoding="utf-8"))
    smap = load_subject_map(Path(e11_cfg["data"]["nas_clinical_csv"]))

    tr_res, tr_subj, _ = _eval_split_e27c("Train 658", "train", smap, locked_v2, e27_cfg, is_val_split=False)
    va_res, va_subj, va_diag = _eval_split_e27c("Validation 141", "validation", smap, locked_v2, e27_cfg, is_val_split=True)

    overlap_tv = len(tr_subj & va_subj)
    assert overlap_tv == 0, f"Subject overlap between Train and Val detected: {overlap_tv}"

    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e27c"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "experiment": "E27-C Dual-Channel Adaptive Fusion Ablation & Locked Validation",
        "frozen_e27_config": e27_cfg,
        "subject_overlap_train_val": overlap_tv,
        "train_658": tr_res,
        "val_141": va_res,
    }
    save_json_clean(rep_dir / "e27c_results.json", results)
    _plot_e27c_figures(fig_dir, va_res, va_diag)
    _write_e27c_report(rep_dir / "E27C_自适应双通道融合消融与锁定验证报告.md", tr_res, va_res, e27_cfg)

    print(f"[E27-C] Completed in {time.perf_counter() - t0:.1f}s -> {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
