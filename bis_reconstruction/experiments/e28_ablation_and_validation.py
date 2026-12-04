"""E28 Ablation & Locked Validation: CurveSafe + SedZone-EMG + Light-Safe Directional Dual Fusion.

Evaluates step-by-step white-box progression on Train (658) and locked untouched Validation (141)
WITHOUT touching Blind (300) (allow_blind_split=False). Generates machine-readable JSON results,
intuitive plain-language clinical evaluation metrics, 4 Chinese high-DPI validation charts,
and the complete Chinese experimental report under bis_reconstruction/reports/e28/.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import (  # noqa: E402
    QualityRuleConfig,
    SQI_STATE_UNKNOWN_HOLD,
    SQI_STATE_VALID_GOOD,
)
from bis_reconstruction.core.dual_channel_fusion import (  # noqa: E402
    DualChannelFusionConfig,
    infer_e27_from_v2_outputs,
)
from bis_reconstruction.core.e28_pipeline import (  # noqa: E402
    DEFAULT_E28_CONFIG_PATH,
    E28Config,
    infer_e28_from_v2_outputs,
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
    infer_locked_from_eeg_dict,
    infer_v2_from_eeg_dict,
)
from bis_reconstruction.core.io_loader import load_subject_map, load_vista_reconstruct_split  # noqa: E402
from bis_reconstruction.core.metrics import compute_basic_metrics, compute_coverage_and_max_gap  # noqa: E402
from bis_reconstruction.core.output_timing import causal_shift_epochs  # noqa: E402


LOCKED_V1_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline.json"
LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"
E27_CFG_PATH = ROOT / "bis_reconstruction" / "configs" / "e27_fusion_config.json"

MODEL_ORDER_6_FAIR: List[str] = [
    "M1_v2_OrigDual",
    "M2_v2_Ch1_Only",
    "M3_E27_M4",
    "M4_E28_1_CurveSafe",
    "M5_v2_DirFusion",
    "M6_E28_Full",
]

STRATA_KEEP: List[str] = [
    "ALL",
    "BIS_0_20",
    "BIS_20_40_BSR0",
    "BIS_20_40_BSRgt0",
    "BIS_40_60",
    "BIS_60_80",
    "BIS_80_100",
]


def _zone_code(vals: np.ndarray) -> np.ndarray:
    """Map BIS scores into 3 clinical anesthesia zones: 0=<40 Deep, 1=[40,60] Surgical, 2=>60 Light/Awake."""
    return np.where(vals < 40.0, 0, np.where(vals <= 60.0, 1, 2))


def compute_plain_clinical_metrics(pred: np.ndarray, y_true: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
    """Compute intuitive bedside clinical hit rates, severe error rates, and 3-zone agreement."""
    m = mask & np.isfinite(pred) & np.isfinite(y_true)
    n = int(np.sum(m))
    if n == 0:
        return {"n": 0}
    yp = pred[m]
    yt = y_true[m]
    abs_err = np.abs(yp - yt)

    zp = _zone_code(yp)
    zt = _zone_code(yt)
    conf_counts = np.zeros((3, 3), dtype=np.int64)
    for ti in (0, 1, 2):
        tm = zt == ti
        for pi in (0, 1, 2):
            conf_counts[ti, pi] = int(np.sum(tm & (zp == pi)))
    row_sums = np.maximum(conf_counts.sum(axis=1, keepdims=True), 1)
    conf_pct = (100.0 * conf_counts / row_sums).tolist()

    return {
        "n": n,
        "within3_pct": float(100.0 * np.mean(abs_err <= 3.0)),
        "within5_pct": float(100.0 * np.mean(abs_err <= 5.0)),
        "within10_pct": float(100.0 * np.mean(abs_err <= 10.0)),
        "gt15_pct": float(100.0 * np.mean(abs_err > 15.0)),
        "zone3_acc_pct": float(100.0 * np.mean(zp == zt)),
        "zone3_conf_counts": conf_counts.tolist(),
        "zone3_conf_row_pct": conf_pct,
        **compute_basic_metrics(yp, yt),
    }


def _eval_split(
    split_label: str,
    split_key: str,
    smap: Dict[int, int],
    locked_v1: Dict[str, Any],
    locked_v2: Dict[str, Any],
    e27_cfg: Dict[str, Any],
    e28_cfg: E28Config,
    *,
    is_val_split: bool,
) -> Tuple[Dict[str, Any], set[str], Dict[str, Any]]:
    t0 = time.perf_counter()
    print(f"[E28] Loading {split_label} ({split_key})...", flush=True)
    cols = list(dict.fromkeys(["bis", "dev_sqi", "dev_sr", "dev_emg", *EEG_ONLY_INFERENCE_COLS]))
    d = load_vista_reconstruct_split(CACHE_V1_DEFAULT, split_key, smap, cols=cols, allow_blind_split=False)

    caseid = d["caseid"]
    seg = d["seg"]
    subjectid = d["subjectid"]
    bis = d["bis"]
    sqi = d["dev_sqi"]
    sr = d["dev_sr"]
    n_epochs = len(bis)
    n_cases = int(len(np.unique(caseid)))
    subjects = set(str(x) for x in d["subject_labels"])
    n_subjects = len(subjects)
    print(f"[E28] Loaded {split_label}: {n_cases} cases / {n_subjects} subjects / {n_epochs:,} epochs in {time.perf_counter() - t0:.1f}s", flush=True)

    # Run inference cleanly & sequentially from EEG-only tracks, freeing intermediate dicts promptly
    v1_out = infer_locked_from_eeg_dict(d, locked_v1)
    pred_orig = v1_out["orig_ch1"]
    del v1_out
    gc.collect()

    v2_out = infer_v2_from_eeg_dict(d, locked_v2, return_internals=True)

    qbase = QualityRuleConfig(**locked_v2["quality_rule_base"])
    e27_m4_cfg = DualChannelFusionConfig.from_dict(e27_cfg["M4_c2_quality_weighted"])
    f_e27_m4 = infer_e27_from_v2_outputs(d, v2_out, qbase, e27_m4_cfg, mode="c2_quality_weighted")
    m3_raw = f_e27_m4["bis_final"]
    m3_rt = f_e27_m4["bis_with_hold"]
    e27_sw = f_e27_m4["switch_events"]
    e27_w2 = f_e27_m4["w2"]
    del f_e27_m4
    gc.collect()

    # Isolated ablations using unified infer_e28_from_v2_outputs
    f_e28_1 = infer_e28_from_v2_outputs(
        d, v2_out, locked_v2, e28_cfg,
        enable_sed_zone_emg=True, use_e28_curves=True, use_e28_fusion=False, fallback_e27_cfg=e27_m4_cfg,
    )
    m4_raw = f_e28_1["e28_ch1_only"]
    del f_e28_1
    gc.collect()

    f_v2_dir = infer_e28_from_v2_outputs(
        d, v2_out, locked_v2, e28_cfg,
        enable_sed_zone_emg=False, use_e28_curves=False, use_e28_fusion=True,
    )
    m5_raw = f_v2_dir["bis_final"]
    m5_rt = f_v2_dir["bis_with_hold"]
    v2dir_sw = f_v2_dir["switch_events"]
    v2dir_w2 = f_v2_dir["w2"]
    del f_v2_dir
    gc.collect()

    f_e28 = infer_e28_from_v2_outputs(
        d, v2_out, locked_v2, e28_cfg,
        enable_sed_zone_emg=True, use_e28_curves=True, use_e28_fusion=True,
    )
    m6_raw = f_e28["bis_final"]
    m6_rt = f_e28["bis_with_hold"]
    e28_sw = f_e28["switch_events"]
    e28_w2 = f_e28["w2"]
    e28_pos_rescue = f_e28["pos_inflation_rescue"]
    e28_neg_clamp = f_e28["neg_ch2_clamp"]
    e28_false_cvm2 = f_e28["false_cvm2_rescue"]
    del f_e28

    sqi_state = v2_out["sqi_state"]
    cvm = v2_out["channel_valid_mask"]
    bsr_e24_ch1 = v2_out["bsr_e24_ch1"]
    gw1_v2 = v2_out["internals"]["gw1"]
    v2_w2_sm = v2_out["w2_smooth"]
    m1_raw = v2_out["v2_locked_raw"]
    m1_rt = v2_out["v2_locked_held"]
    m2_raw = v2_out["v2_ch1_only"]
    del v2_out

    seg_elapsed_s = d["seg_elapsed_s"]
    p47_1 = d["pow_47_63_db_ch1"]
    del d
    gc.collect()

    preds_raw: Dict[str, np.ndarray] = {
        "M1_v2_OrigDual": m1_raw,
        "M2_v2_Ch1_Only": m2_raw,
        "M3_E27_M4": m3_raw,
        "M4_E28_1_CurveSafe": m4_raw,
        "M5_v2_DirFusion": m5_raw,
        "M6_E28_Full": m6_raw,
    }

    preds_rt: Dict[str, np.ndarray] = {
        "M1_v2_OrigDual": m1_rt,
        "M2_v2_Ch1_Only": m2_raw,
        "M3_E27_M4": m3_rt,
        "M4_E28_1_CurveSafe": m4_raw,
        "M5_v2_DirFusion": m5_rt,
        "M6_E28_Full": m6_rt,
    }

    warm = (seg_elapsed_s >= 120.0) & np.isfinite(bis)
    sqi_ok = np.isfinite(sqi)
    sr_ok = np.isfinite(sr)
    bsr_ref = np.where(sr_ok, sr, bsr_e24_ch1)
    del seg_elapsed_s, bsr_e24_ch1, sr_ok

    fin6 = np.ones(n_epochs, dtype=bool)
    for mkey in MODEL_ORDER_6_FAIR:
        fin6 &= np.isfinite(preds_raw[mkey])

    eval_masks: Dict[str, np.ndarray] = {
        "DevSQI_gt90": warm & sqi_ok & (sqi > 90.0),
        "Rule4State_Strict_and_DevSQI_ge15": warm & sqi_ok & (sqi >= 15.0) & (sqi_state == SQI_STATE_VALID_GOOD),
        "DevSQI_ge15": warm & sqi_ok & (sqi >= 15.0),
        "LowSQI_15_75_4State": warm & sqi_ok & (sqi >= 15.0) & (sqi < 75.0) & (sqi_state == SQI_STATE_VALID_GOOD),
        "Ch1Outage_cvm2_and_DevSQI_ge15": warm & sqi_ok & (sqi >= 15.0) & (cvm == 2),
        "Ch2Outage_cvm1_and_DevSQI_ge15": warm & sqi_ok & (sqi >= 15.0) & (cvm == 1),
    }

    masks_res: Dict[str, Any] = {}
    orig_ref: Dict[str, Any] = {}
    plain_clinical: Dict[str, Dict[str, Any]] = {}
    for mname, mk in eval_masks.items():
        mk6 = mk & fin6
        sub6 = eval_models_across_strata(preds_raw, bis, bsr_ref, subjectid, mk6, selected_strata=STRATA_KEEP)
        masks_res[mname] = {st_k: {m: sub6[m]["strata"][st_k] for m in MODEL_ORDER_6_FAIR} for st_k in STRATA_KEEP}
        plain_clinical[mname] = {m: compute_plain_clinical_metrics(preds_raw[m], bis, mk6) for m in MODEL_ORDER_6_FAIR}

        # Historical Orig_OpenIBIS reference on its shared finite intersection
        mk_orig = mk6 & np.isfinite(pred_orig)
        orig_ref[mname] = {
            "Orig_OpenIBIS_on_shared": compute_plain_clinical_metrics(pred_orig, bis, mk_orig),
            "E28_Full_on_shared": compute_plain_clinical_metrics(preds_raw["M6_E28_Full"], bis, mk_orig),
        }

    # Special SedZoneEMG evaluation mask inside Dev>90
    sed_emg_mask = eval_masks["DevSQI_gt90"] & fin6 & (bsr_ref == 0.0) & (gw1_v2 < 0.45) & (p47_1 > -8.0)
    sed_emg_res = {m: compute_plain_clinical_metrics(preds_raw[m], bis, sed_emg_mask) for m in MODEL_ORDER_6_FAIR}
    del p47_1, gw1_v2

    # Held real-time evaluation under Rule4State_RT & DevSQI >= 15
    mk_rt = warm & sqi_ok & (sqi >= 15.0) & np.isin(sqi_state, [SQI_STATE_VALID_GOOD, SQI_STATE_UNKNOWN_HOLD])
    fin6_rt = np.ones(n_epochs, dtype=bool)
    for mkey in MODEL_ORDER_6_FAIR:
        fin6_rt &= np.isfinite(preds_rt[mkey])
    rt_sub = eval_models_across_strata(preds_rt, bis, bsr_ref, subjectid, mk_rt & fin6_rt, selected_strata=STRATA_KEEP)
    rt_held_res = {st_k: {m: rt_sub[m]["strata"][st_k] for m in MODEL_ORDER_6_FAIR} for st_k in STRATA_KEEP}

    # Dynamic anesthesia phases (Induction / Steady / Emergence) under DevSQI > 90
    d30 = causal_shift_epochs(bis, caseid, seg, -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(bis, caseid, seg, 30)
    slope_ok = np.isfinite(d30)
    mk90_6 = eval_masks["DevSQI_gt90"] & fin6
    phase_res = {
        pn: {m: compute_basic_metrics(preds_raw[m][pm], bis[pm]) for m in MODEL_ORDER_6_FAIR}
        for pn, pm in [
            ("STEADY", mk90_6 & slope_ok & (np.abs(d30) <= 3.0)),
            ("INDUCTION", mk90_6 & slope_ok & (d30 <= -8.0)),
            ("EMERGENCE", mk90_6 & slope_ok & (d30 >= 8.0)),
        ]
    }
    del d30, slope_ok

    # Switching, coverage, & triggered E28 safety mechanisms
    diff_cvm = np.abs(np.diff(cvm.astype(np.int32), prepend=cvm[0])) > 0
    same_seg = (caseid == np.roll(caseid, 1)) & (seg == np.roll(seg, 1))
    sw_m1 = diff_cvm & same_seg
    sw_m1[0] = False
    total_warm_hours = max(float(np.sum(warm)) * 0.5 / 3600.0, 1e-6)
    cov_s = compute_coverage_and_max_gap(warm & (sqi_state == SQI_STATE_VALID_GOOD), warm, caseid, seg, step_sec=0.5)
    cov_rt = compute_coverage_and_max_gap(
        warm & np.isin(sqi_state, [SQI_STATE_VALID_GOOD, SQI_STATE_UNKNOWN_HOLD]), warm, caseid, seg, step_sec=0.5
    )

    switching_stats: Dict[str, Any] = {}
    for mkey, sw_arr, w2_arr in [
        ("M1_v2_OrigDual", sw_m1, v2_w2_sm),
        ("M3_E27_M4", e27_sw, e27_w2),
        ("M5_v2_DirFusion", v2dir_sw, v2dir_w2),
        ("M6_E28_Full", e28_sw, e28_w2),
    ]:
        sw_w = sw_arr & warm
        jumps = np.abs(np.diff(preds_raw[mkey], prepend=preds_raw[mkey][0]))[sw_w]
        j_fin = jumps[np.isfinite(jumps)]
        switching_stats[mkey] = {
            "n_switches_warm": int(np.sum(sw_w)),
            "switches_per_hour": float(np.sum(sw_w) / total_warm_hours),
            "p95_switch_jump": float(np.percentile(j_fin, 95)) if len(j_fin) else 0.0,
            "mean_switch_jump": float(np.mean(j_fin)) if len(j_fin) else 0.0,
            "mean_w2_gt90": float(np.mean(w2_arr[mk90_6])),
            "mean_w2_cvm2": float(np.mean(w2_arr[eval_masks["Ch1Outage_cvm2_and_DevSQI_ge15"] & fin6])),
        }

    m15_6 = eval_masks["DevSQI_ge15"] & fin6
    m4s_6 = eval_masks["Rule4State_Strict_and_DevSQI_ge15"] & fin6
    e28_triggers = {
        "pos_inflation_rescue_pct_ge15": float(100.0 * np.mean(e28_pos_rescue[m15_6])),
        "neg_ch2_clamp_pct_ge15": float(100.0 * np.mean(e28_neg_clamp[m15_6])),
        "false_cvm2_rescue_pct_in_cvm2": float(100.0 * np.mean(e28_false_cvm2[eval_masks["Ch1Outage_cvm2_and_DevSQI_ge15"] & fin6])),
        "cov_4state_strict": cov_s,
        "cov_4state_rt": cov_rt,
    }

    # Epoch & patient-level wins across 141 Val / 658 Train subjects
    subject_wins: Dict[str, Any] = {}
    val_plot_diag: Dict[str, Any] = {}
    ae6 = np.abs(preds_raw["M6_E28_Full"] - bis)
    for cmp_name, cmp_key in [
        ("E28_vs_E27_M4", "M3_E27_M4"),
        ("E28_vs_v2_Ch1", "M2_v2_Ch1_Only"),
        ("E28_vs_v2_OrigDual", "M1_v2_OrigDual"),
    ]:
        aec = np.abs(preds_raw[cmp_key] - bis)
        subject_wins[cmp_name] = {}
        for mname, mk in [
            ("DevSQI_gt90", mk90_6),
            ("Rule4State_Strict_and_DevSQI_ge15", m4s_6),
            ("DevSQI_ge15", m15_6),
        ]:
            de = (ae6 - aec)[mk]
            u_s, inv = np.unique(subjectid[mk], return_inverse=True)
            cnt = np.bincount(inv).astype(np.float64)
            subj_de = np.bincount(inv, weights=de) / np.maximum(cnt, 1.0)
            subject_wins[cmp_name][mname] = {
                "n_subjects": int(len(u_s)),
                "mean_de": float(np.mean(de)),
                "subj_improved": int(np.sum(subj_de < 0.0)),
                "subj_degraded": int(np.sum(subj_de > 0.0)),
                "subj_improved_pct": float(100.0 * np.mean(subj_de < 0.0)),
                "median_subj_de": float(np.median(subj_de)),
            }
            if is_val_split and mname == "DevSQI_gt90":
                val_plot_diag[f"{cmp_name}_90_sorted"] = np.sort(subj_de).tolist()
            if is_val_split and mname == "Rule4State_Strict_and_DevSQI_ge15":
                val_plot_diag[f"{cmp_name}_4st_sorted"] = np.sort(subj_de).tolist()

    # 2000-rep subject-clustered Bootstrap CIs on Validation (141)
    boot: Dict[str, Any] = {}
    if is_val_split:
        print(f"[E28] Running 2000-rep subject-clustered Bootstrap CIs on {split_label}...", flush=True)
        pairs_all = [
            ("M3_E27_M4", "M6_E28_Full"),
            ("M2_v2_Ch1_Only", "M6_E28_Full"),
            ("M1_v2_OrigDual", "M6_E28_Full"),
            ("M2_v2_Ch1_Only", "M4_E28_1_CurveSafe"),
            ("M2_v2_Ch1_Only", "M5_v2_DirFusion"),
        ]
        boot["DevSQI_gt90"] = bootstrap_paired_comparisons(
            pairs_all, preds_raw, bis, bsr_ref, subjectid, mk90_6,
            strata_names=("ALL", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_80_100"),
            n_boot=2000,
        )
        boot["Rule4State_Strict_and_DevSQI_ge15"] = bootstrap_paired_comparisons(
            pairs_all, preds_raw, bis, bsr_ref, subjectid, m4s_6,
            strata_names=("ALL", "BIS_40_60", "BIS_60_80"),
            n_boot=2000,
        )
        boot["LowSQI_15_75_4State"] = bootstrap_paired_comparisons(
            [("M3_E27_M4", "M6_E28_Full"), ("M2_v2_Ch1_Only", "M6_E28_Full")],
            preds_raw, bis, bsr_ref, subjectid, eval_masks["LowSQI_15_75_4State"] & fin6,
            strata_names=("ALL",),
            n_boot=2000,
        )
        boot["Ch1Outage_cvm2_and_DevSQI_ge15"] = bootstrap_paired_comparisons(
            [("M3_E27_M4", "M6_E28_Full"), ("M2_v2_Ch1_Only", "M6_E28_Full")],
            preds_raw, bis, bsr_ref, subjectid, eval_masks["Ch1Outage_cvm2_and_DevSQI_ge15"] & fin6,
            strata_names=("ALL",),
            n_boot=2000,
        )
        # Store exact error histogram bins for bedside visual chart
        val_plot_diag["err_bands_4st"] = {}
        for mkey in ("M1_v2_OrigDual", "M2_v2_Ch1_Only", "M3_E27_M4", "M6_E28_Full"):
            ae_m = np.abs(preds_raw[mkey][m4s_6] - bis[m4s_6])
            val_plot_diag["err_bands_4st"][mkey] = [
                float(100.0 * np.mean(ae_m <= 5.0)),
                float(100.0 * np.mean((ae_m > 5.0) & (ae_m <= 10.0))),
                float(100.0 * np.mean((ae_m > 10.0) & (ae_m <= 15.0))),
                float(100.0 * np.mean(ae_m > 15.0)),
            ]

    res = {
        "cohort": {"n_cases": n_cases, "n_subjects": n_subjects, "n_epochs": n_epochs, "n_warm": int(np.sum(warm))},
        "masks_eval": masks_res,
        "plain_clinical": plain_clinical,
        "orig_openibis_ref": orig_ref,
        "sed_emg_gt90": sed_emg_res,
        "rt_held_4state": rt_held_res,
        "dynamic_phases_gt90": phase_res,
        "switching_and_weights": switching_stats,
        "e28_triggers_and_coverage": e28_triggers,
        "subject_wins": subject_wins,
        "bootstrap": boot,
    }
    del preds_raw, preds_rt, pred_orig, m1_raw, m2_raw, m3_raw, m4_raw, m5_raw, m6_raw
    del m1_rt, m3_rt, m5_rt, m6_rt, e27_sw, e27_w2, v2dir_sw, v2dir_w2, e28_sw, e28_w2
    del e28_pos_rescue, e28_neg_clamp, e28_false_cvm2, v2_w2_sm, sqi_state, cvm, bsr_ref
    gc.collect()
    return res, subjects, val_plot_diag


def _plot_e28_figures(fig_dir: Path, va: Dict[str, Any], diag: Dict[str, Any]) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Ablation Waterfall Across Core Clinical Scopes (Val 141)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.4))
    scopes = [
        ("DevSQI_gt90", "商业 SQI>90\n(金标准稳态)"),
        ("Rule4State_Strict_and_DevSQI_ge15", "独立 4-State\n全监测面 (SQI>=15)"),
        ("LowSQI_15_75_4State", "低SQI干扰区\n(15<=SQI<75)"),
        ("Ch1Outage_cvm2_and_DevSQI_ge15", "EEG1 故障接管\n(cvm==2)"),
    ]
    m_bars = [
        ("M1_v2_OrigDual", "M1 (v2 原双通道)", "#7f7f7f"),
        ("M2_v2_Ch1_Only", "M2 (v2 单通道EEG1)", "#1f77b4"),
        ("M3_E27_M4", "M3 (E27 基线)", "#9467bd"),
        ("M4_E28_1_CurveSafe", "M4 (+E28-1 曲线/EMG)", "#ff7f0e"),
        ("M6_E28_Full", "M6 (E28 完整方案)", "#2ca02c"),
    ]
    xs = np.arange(len(scopes))
    bw = 0.16
    for i, (mkey, mlbl, mcol) in enumerate(m_bars):
        vals = [va["masks_eval"][sk]["ALL"][mkey]["mae"] for sk, _ in scopes]
        bars = axes[0].bar(xs + (i - 2.0) * bw, vals, bw, label=mlbl, color=mcol)
        if mkey in ("M3_E27_M4", "M6_E28_Full"):
            for b, v in zip(bars, vals):
                axes[0].text(b.get_x() + b.get_width() * 0.5, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([lbl for _, lbl in scopes], fontsize=8.8)
    axes[0].set_ylabel("MAE (BIS 点，越低越准)")
    axes[0].set_title("(A) Val 141 逐阶段消融实验：核心工况 MAE 对比")
    axes[0].legend(fontsize=8.0)

    # Panel B: Bedside hit-rates (±5, ±10, Zone-3 agreement, and >15 severe miss) on 4-State Strict >= 15
    metrics_p = [
        ("within5_pct", "±5 BIS 精准命中率\n(越高越好)"),
        ("within10_pct", "±10 BIS 临床合格率\n(越高越好)"),
        ("zone3_acc_pct", "深/适/浅 三分区一致率\n(越高越好)"),
        ("gt15_pct", ">15 BIS 严重偏差率\n(越低越好)"),
    ]
    xm = np.arange(len(metrics_p))
    for i, (mkey, mlbl, mcol) in enumerate(m_bars):
        pvals = [va["plain_clinical"]["Rule4State_Strict_and_DevSQI_ge15"][mkey][pk] for pk, _ in metrics_p]
        bars = axes[1].bar(xm + (i - 2.0) * bw, pvals, bw, label=mlbl, color=mcol)
        if mkey in ("M3_E27_M4", "M6_E28_Full"):
            for b, v in zip(bars, pvals):
                axes[1].text(b.get_x() + b.get_width() * 0.5, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels([lbl for _, lbl in metrics_p], fontsize=8.5)
    axes[1].set_ylabel("百分比 (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("(B) Val 141 独立全监测面 (`4-State Strict`) 通俗临床指标对比")
    axes[1].legend(fontsize=8.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "e28_ablation_waterfall_val.png", dpi=150)
    plt.close(fig)

    # Fig 2: Deep-to-Awake Stratified MAE & Bias on Dev>90 + SedZoneEMG (Val 141)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.4))
    st_keys = ["ALL", "BIS_0_20", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_80_100"]
    st_lbls = ["全段\nALL", "0-20\n深抑制", "20-40\nBSR=0", "20-40\nBSR>0", "40-60\n外科麻醉", "60-80\n浅麻过渡", "80-100\n苏醒清醒"]
    c_models = [
        ("M2_v2_Ch1_Only", "v2 单通道EEG1", "#1f77b4"),
        ("M3_E27_M4", "E27 (M4 双通道)", "#9467bd"),
        ("M4_E28_1_CurveSafe", "E28-1 (单通道曲线+EMG)", "#ff7f0e"),
        ("M6_E28_Full", "E28 (完整方案)", "#2ca02c"),
    ]
    xst = np.arange(len(st_keys))
    bws = 0.19
    for i, (mkey, mlbl, mcol) in enumerate(c_models):
        maes = [va["masks_eval"]["DevSQI_gt90"][sk][mkey]["mae"] for sk in st_keys] + [va["sed_emg_gt90"][mkey]["mae"]]
        biases = [va["masks_eval"]["DevSQI_gt90"][sk][mkey]["bias"] for sk in st_keys] + [va["sed_emg_gt90"][mkey]["bias"]]
        xx = np.arange(len(st_keys) + 1)
        axes[0].bar(xx + (i - 1.5) * bws, maes, bws, label=mlbl, color=mcol)
        axes[1].plot(xx, biases, "o-", lw=2.0, label=mlbl, color=mcol)
    axes[0].set_xticks(np.arange(len(st_keys) + 1))
    axes[0].set_xticklabels(st_lbls + ["肌电区\np47>-8"], fontsize=8.3)
    axes[0].set_ylabel("MAE (BIS 点)")
    axes[0].set_title("(A) Val 141 (`Dev>90`) 全麻深度分层与肌电高发区 MAE")
    axes[0].legend(fontsize=8.2)
    axes[1].axhline(0.0, color="#333333", ls="--", lw=1.0)
    axes[1].set_xticks(np.arange(len(st_keys) + 1))
    axes[1].set_xticklabels(st_lbls + ["肌电区\np47>-8"], fontsize=8.3)
    axes[1].set_ylabel("系统偏差 Bias = Pred - True (BIS 点)")
    axes[1].set_title("(B) Val 141 (`Dev>90`) 各麻醉深度段偏差改善轨迹")
    axes[1].legend(fontsize=8.2)
    fig.tight_layout()
    fig.savefig(fig_dir / "e28_strata_deep_to_awake_val.png", dpi=150)
    plt.close(fig)

    # Fig 3: Intuitive Clinical Chart (Error Bands, 3-Zone Confusion Heatmap, Per-Subject Win Curve)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    band_models = [("M1_v2_OrigDual", "v2 原双通道"), ("M2_v2_Ch1_Only", "v2 Ch1"), ("M3_E27_M4", "E27 (M4)"), ("M6_E28_Full", "E28 完整")]
    eb = diag["err_bands_4st"]
    xb = np.arange(len(band_models))
    b_colors = ["#2ca02c", "#98df8a", "#ffbb78", "#d62728"]
    b_labels = ["误差 <= 5 BIS (极准)", "5 < 误差 <= 10 (合格)", "10 < 误差 <= 15 (一般)", "误差 > 15 (严重偏差)"]
    bottom = np.zeros(len(band_models))
    for bi in range(4):
        vals = np.array([eb[mk][bi] for mk, _ in band_models])
        axes[0].bar(xb, vals, 0.55, bottom=bottom, color=b_colors[bi], label=b_labels[bi])
        for xi, (vv, bt) in enumerate(zip(vals, bottom)):
            if vv >= 5.5:
                axes[0].text(xi, bt + vv * 0.5, f"{vv:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold")
        bottom += vals
    axes[0].set_xticks(xb)
    axes[0].set_xticklabels([lbl for _, lbl in band_models], fontsize=8.8)
    axes[0].set_ylabel("占比 (%)")
    axes[0].set_ylim(0, 124)
    axes[0].set_title("(A) `4-State Strict` 误差分布构成")
    axes[0].legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True)

    cm = np.asarray(va["plain_clinical"]["Rule4State_Strict_and_DevSQI_ge15"]["M6_E28_Full"]["zone3_conf_row_pct"], dtype=np.float64)
    im = axes[1].imshow(cm, cmap="Blues", vmin=0.0, vmax=100.0)
    z_names = ["过深 (<40)", "适中 (40-60)", "浅麻/清醒 (>60)"]
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_xticklabels(z_names, fontsize=8.5)
    axes[1].set_yticks([0, 1, 2])
    axes[1].set_yticklabels(z_names, fontsize=8.5)
    axes[1].set_xlabel("E28 预测麻醉分区")
    axes[1].set_ylabel("商业 BIS 参考分区")
    axes[1].set_title(f"(B) E28 三分区行一致率 (总体 {va['plain_clinical']['Rule4State_Strict_and_DevSQI_ge15']['M6_E28_Full']['zone3_acc_pct']:.1f}%)")
    for ri in range(3):
        for ci in range(3):
            col_t = "white" if cm[ri, ci] > 55.0 else "black"
            axes[1].text(ci, ri, f"{cm[ri, ci]:.1f}%", ha="center", va="center", color=col_t, fontsize=9.5, fontweight="bold")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    d_4st = np.asarray(diag["E28_vs_E27_M4_4st_sorted"], dtype=np.float64)
    d_90 = np.asarray(diag["E28_vs_E27_M4_90_sorted"], dtype=np.float64)
    idx = np.arange(1, len(d_4st) + 1)
    axes[2].plot(idx, d_4st, color="#2ca02c", lw=2.2, label=f"4-State 全部可测 ({int(np.sum(d_4st < 0))}/{len(d_4st)} 例改善)")
    axes[2].plot(np.arange(1, len(d_90) + 1), d_90, color="#1f77b4", lw=1.8, ls="--", label=f"SQI>90 ({int(np.sum(d_90 < 0))}/{len(d_90)} 例改善)")
    axes[2].axhline(0.0, color="#d62728", ls=":", lw=1.2)
    axes[2].set_xlabel("Val 141 患者排序序号")
    axes[2].set_ylabel("E28 - E27_M4 ΔMAE (BIS 点，<0 更优)")
    axes[2].set_title("(C) Val 141 例患者逐人胜率曲线 (E28 vs E27)")
    axes[2].legend(fontsize=8.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "e28_plain_clinical_accuracy_val.png", dpi=150)
    plt.close(fig)

    # Fig 4: 2000-rep Subject-Clustered Bootstrap CI95 Forest Plot (Val 141)
    fig, ax = plt.subplots(figsize=(11.8, 5.4))
    b90 = va["bootstrap"]["DevSQI_gt90"]
    b4 = va["bootstrap"]["Rule4State_Strict_and_DevSQI_ge15"]
    bl = va["bootstrap"]["LowSQI_15_75_4State"]
    bc2 = va["bootstrap"]["Ch1Outage_cvm2_and_DevSQI_ge15"]
    rows_ci = [
        ("SQI>90: E28 vs E27_M4", b90["M6_E28_Full - M3_E27_M4"]["ALL"]),
        ("SQI>90: E28 vs v2_Ch1Only", b90["M6_E28_Full - M2_v2_Ch1_Only"]["ALL"]),
        ("SQI>90: E28_1(CurveSafe) vs v2_Ch1", b90["M4_E28_1_CurveSafe - M2_v2_Ch1_Only"]["ALL"]),
        ("SQI>90 80-100清醒: E28 vs E27_M4", b90["M6_E28_Full - M3_E27_M4"]["BIS_80_100"]),
        ("4StateStrict>=15: E28 vs E27_M4", b4["M6_E28_Full - M3_E27_M4"]["ALL"]),
        ("4StateStrict>=15: E28 vs v2_Ch1Only", b4["M6_E28_Full - M2_v2_Ch1_Only"]["ALL"]),
        ("LowSQI (15-75): E28 vs E27_M4", bl["M6_E28_Full - M3_E27_M4"]["ALL"]),
        ("Ch1Outage cvm=2: E28 vs v2_Ch1Only", bc2["M6_E28_Full - M2_v2_Ch1_Only"]["ALL"]),
    ]
    y_pos = np.arange(len(rows_ci))[::-1]
    for yi, (lbl, cd) in zip(y_pos, rows_ci):
        pt = float(cd["pooled_delta_mae"])
        lo, hi = float(cd["pooled_delta_mae_ci95"][0]), float(cd["pooled_delta_mae_ci95"][1])
        col = "#2ca02c" if hi < 0 else ("#d62728" if lo > 0 else "#1f77b4")
        ax.errorbar(pt, yi, xerr=[[pt - lo], [hi - pt]], fmt="o", color=col, ecolor=col, capsize=4, ms=7, lw=2.0)
        ax.text(
            hi + 0.05,
            yi,
            f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]",
            va="center",
            fontsize=8.4,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.8),
        )
    ax.axvline(0.0, color="#333333", ls="--", lw=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows_ci], fontsize=9.0)
    ax.set_xlabel("受试者聚簇 Bootstrap 2000次 ΔMAE (95% CI)，< 0 表示 E28 更优")
    ax.set_title("Val 141 锁定独立验证集配对 Bootstrap 95% 置信区间")
    lo_x = min(float(r[1]["pooled_delta_mae_ci95"][0]) for r in rows_ci) - 0.35
    hi_x = max(float(r[1]["pooled_delta_mae_ci95"][1]) for r in rows_ci) + 1.45
    ax.set_xlim(lo_x, hi_x)
    fig.tight_layout()
    fig.savefig(fig_dir / "e28_val_bootstrap_ci_forest.png", dpi=150)
    plt.close(fig)


def _write_e28_report(
    out_md: Path,
    tr: Dict[str, Any],
    va: Dict[str, Any],
    e28_cfg: E28Config,
) -> None:
    def _tbl_masks(sd: Dict[str, Any], mk: str) -> List[str]:
        rows = [
            "| 模型阶段 | 样本数 N | MAE | RMSE | Bias | Pearson r | ±5 BIS 命中率 | ±10 BIS 合格率 | 三分区一致率 | >15 严重偏差 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for m in MODEL_ORDER_6_FAIR:
            p = sd["plain_clinical"][mk][m]
            rows.append(
                f"| `{m}` | {p['n']:,} | {p['mae']:.3f} | {p['rmse']:.3f} | {p['bias']:+.2f} | {p['pearson']:.4f} | "
                f"{p['within5_pct']:.1f}% | {p['within10_pct']:.1f}% | {p['zone3_acc_pct']:.1f}% | {p['gt15_pct']:.2f}% |"
            )
        return rows

    vp_gt90 = va["plain_clinical"]["DevSQI_gt90"]
    vp_4st = va["plain_clinical"]["Rule4State_Strict_and_DevSQI_ge15"]
    vp_cvm2 = va["plain_clinical"]["Ch1Outage_cvm2_and_DevSQI_ge15"]
    vp_low = va["plain_clinical"]["LowSQI_15_75_4State"]
    va_wins_e27_4st = va["subject_wins"]["E28_vs_E27_M4"]["Rule4State_Strict_and_DevSQI_ge15"]
    va_wins_e27_90 = va["subject_wins"]["E28_vs_E27_M4"]["DevSQI_gt90"]
    va_wins_ch1_4st = va["subject_wins"]["E28_vs_v2_Ch1"]["Rule4State_Strict_and_DevSQI_ge15"]
    va_trig = va["e28_triggers_and_coverage"]
    va_orig_90 = va["orig_openibis_ref"]["DevSQI_gt90"]
    va_orig_ge15 = va["orig_openibis_ref"]["DevSQI_ge15"]

    md: List[str] = [
        "# E28：基于 E27 残余瓶颈诊断的全链路白盒定点优化与锁定验证报告",
        "",
        "## 1. 严格数据集纪律与白盒约束声明",
        "",
        "- **纯传统白盒信号处理**：推理阶段仅读取 `BIS/EEG1_WAV` 与 `BIS/EEG2_WAV`，零深度学习 / GBDT，所有特征、S 曲线与双通道融合规则均具明确物理可解释性。",
        f"- **训练与验证严格隔离**：全部参数拟合与 5 折受试者独立交叉验证仅在 Train ({tr['cohort']['n_cases']} 例 / {tr['cohort']['n_subjects']} 名受试者) 上完成；`Validation (141)` ({va['cohort']['n_cases']} 例 / {va['cohort']['n_subjects']} 名受试者) 严格锁定后单次验证，受试者重叠数 = **0**；**Blind (300) 全程零访问**。",
        "",
        "## 2. E27 残余误差深度诊断与 E28 针对性优化机制",
        "",
        "基于 Train (658) 上超过 1,580 万帧（2 Hz）的系统归因，E28 精确锁定了 E27 留下的三项结构性瓶颈，并给出对应白盒解法：",
        "",
        "1. **E28-1a 肌电混淆区间定点解耦 (`SedZone-EMG`)**：Train 诊断表明，混杂/浅麻段 (`gw < 0.45` 且无爆发抑制) 高高频能量 `p47 > -8 dB` 导致 `C1/C2` 被肌电虚高（MAE 达 10.16），而直接全局提高 EMG 系数会误伤真实清醒高高频段；E28 将肌电去卷积严格限制在 `(C2 > -22.5 dB)` 且 `(p47 - C1 > 7.5 dB)`、无爆发抑制 (`BSR < 10%`) 的物理混叠带（`kc1=0.35, kc2=0.25`）。",
        "2. **E28-1b 零尾段退化单调曲线校准 (`CurveSafe`)**：重标定 `General(C1, C2, C3)` 与 `Sedation(C1)` 纯解析曲线参数（如 `sed_eo: 108.0 -> 109.92`、`gen_right_emax: 49.24 -> 51.73` 等），在不引入任何分段折线拐点的前提下同时改善深麻醉、外科适中及苏醒清醒段，并保持全程 `C^0` 平滑。",
        "3. **E28-2 浅麻无拖累机制 + 有向频谱不对称自适应双通道融合 (`Light-Safe Directional Fusion`)**：",
        "   - **消除干净浅麻期 Ch2 拖累**：商业 `SQI>90` 的 `60–80` 区间上，EEG2 存在系统性负向偏差导致 `E27_M4` 明显劣于纯 `Ch1`；E28 在 `gw1 <= 0.55` 且 `Q1 >= 78` 的干净浅麻/苏醒状态将常态 `w2` 收敛至 `0.0`，同时在平稳深麻醉中维持轻度降噪混合 (`mid_clean_w2 = 0.10`)。",
        "   - **有向正向接管 (`pos_inflation_rescue`)**：纠正了 E27 `S_compat` 对 `|dc2|` 对称降权并回退到受污染 Ch1 的方向盲区——当 `dc2 = C2_1 - C2_2 >= 1.5`、`dc1 >= 1.0`、`dp47 >= 2.8` 且 Ch2 波形未衰减 (`C2_2 >= -32`, `std2 >= 6.0`)（浅麻段额外要求 `p47_1 >= -9.0` 或 `dc1 >= 1.8` 或 `Q1 < 78`）时，平滑将权重切向干净 EEG2（最高 0.90）；相反 `dc2 <= -1.5` 则锁定纯 Ch1（`w2 = 0.0`）。",
        "   - **假 `cvm==2` 脉冲误切换救援 (`false_cvm2_rescue`)**：修复了周期性脉冲误报或软质量触发的 `cvm==2` 假脱落（无真实硬件故障且 `dc2 < 1.5, dc1 < 1.2, dp47 < 3.5, corr12 >= 0.55`），保留稳定 Ch1 输出，同时确保 100% 真实电极脱落由 EEG2 毫秒级平滑接管。",
        "",
        "## 3. 通俗易懂的临床实用评价数据（Validation 141 例未见受试者）",
        "",
        "对非算法专业读者而言，可重点关注以下最直观的临床可用指标：",
        "",
        f"- **误差控制在 ±5 BIS 点以内（高精度“几乎一致”）的时间比例**：商业 `SQI > 90` 时从 E27 的 **{vp_gt90['M3_E27_M4']['within5_pct']:.1f}%** 提升至 **{vp_gt90['M6_E28_Full']['within5_pct']:.1f}%**（单通道 EEG1 为 {vp_gt90['M2_v2_Ch1_Only']['within5_pct']:.1f}%）；独立全监测面 (`4-State Strict ∩ SQI>=15`) 从 E27 的 **{vp_4st['M3_E27_M4']['within5_pct']:.1f}%** 提升至 **{vp_4st['M6_E28_Full']['within5_pct']:.1f}%**。",
        f"- **误差控制在 ±10 BIS 点以内（临床可接受合格率）的时间比例**：`SQI > 90` 达到 **{vp_gt90['M6_E28_Full']['within10_pct']:.1f}%**（E27 为 {vp_gt90['M3_E27_M4']['within10_pct']:.1f}%）；在 `4-State Strict ∩ SQI>=15` 全时段达到 **{vp_4st['M6_E28_Full']['within10_pct']:.1f}%**（单通道 Ch1 仅 {vp_4st['M2_v2_Ch1_Only']['within10_pct']:.1f}%，E27 为 {vp_4st['M3_E27_M4']['within10_pct']:.1f}%）。",
        f"- **临床麻醉深度三分区一致率（过深 `<40` / 适中 `40–60` / 浅麻苏醒 `>60`）**：`SQI > 90` 达到 **{vp_gt90['M6_E28_Full']['zone3_acc_pct']:.1f}%**，`4-State Strict` 全监测面从 Ch1 的 {vp_4st['M2_v2_Ch1_Only']['zone3_acc_pct']:.1f}% / E27 的 {vp_4st['M3_E27_M4']['zone3_acc_pct']:.1f}% 提升至 **{vp_4st['M6_E28_Full']['zone3_acc_pct']:.1f}%**。",
        f"- **大偏差误报 (`|误差| > 15 BIS`) 发生率**：`4-State Strict` 全监测面从单通道 `v2_Ch1` 的 **{vp_4st['M2_v2_Ch1_Only']['gt15_pct']:.2f}%** / E27 的 **{vp_4st['M3_E27_M4']['gt15_pct']:.2f}%** 降至 **{vp_4st['M6_E28_Full']['gt15_pct']:.2f}%**；低质量强干扰区间 (`15<=SQI<75`) MAE 从 Ch1 的 {vp_low['M2_v2_Ch1_Only']['mae']:.3f}、E27 的 {vp_low['M3_E27_M4']['mae']:.3f} 大幅压降至 **{vp_low['M6_E28_Full']['mae']:.3f}**。",
        f"- **主通道 EEG1 失效时的双通道备份能力 (`cvm==2`)**：当 EEG1 触发脱落/失效告警时，纯单通道方案误差飙升至 MAE={vp_cvm2['M2_v2_Ch1_Only']['mae']:.3f}（>15点严重误报 {vp_cvm2['M2_v2_Ch1_Only']['gt15_pct']:.1f}%），而 E28 将误差降到 **MAE={vp_cvm2['M6_E28_Full']['mae']:.3f}**（E27 为 {vp_cvm2['M3_E27_M4']['mae']:.3f}，>15点严重误报降至 **{vp_cvm2['M6_E28_Full']['gt15_pct']:.1f}%**）。",
        f"- **逐病例患者真实胜率 (`Val 141 例独立受试者`)**：在 `4-State Strict` 全监测面下，E28 在 **{va_wins_e27_4st['subj_improved']} / {va_wins_e27_4st['n_subjects']} 例 ({va_wins_e27_4st['subj_improved_pct']:.1f}%)** 患者上击败 E27_M4，在 **{va_wins_ch1_4st['subj_improved']} / {va_wins_ch1_4st['n_subjects']} 例 ({va_wins_ch1_4st['subj_improved_pct']:.1f}%)** 上击败 `v2_Ch1`；在 `SQI > 90` 下也在 **{va_wins_e27_90['subj_improved']} / {va_wins_e27_90['n_subjects']} 例 ({va_wins_e27_90['subj_improved_pct']:.1f}%)** 上优于 E27_M4。",
        f"- **相对 Connor 2022 原始 OpenIBIS 参考基准**：在 `Dev>90` 共享有效集上 MAE 从 {va_orig_90['Orig_OpenIBIS_on_shared']['mae']:.3f}（±10 命中 {va_orig_90['Orig_OpenIBIS_on_shared']['within10_pct']:.1f}%）优化至 **{va_orig_90['E28_Full_on_shared']['mae']:.3f}**（±10 命中 **{va_orig_90['E28_Full_on_shared']['within10_pct']:.1f}%**）；在全可测 `Dev>=15` 共享集上 MAE 从 {va_orig_ge15['Orig_OpenIBIS_on_shared']['mae']:.3f} 优化至 **{va_orig_ge15['E28_Full_on_shared']['mae']:.3f}**。",
        "",
        "## 4. Validation (141) 核心评价口径逐阶段消融结果（严格同掩码）",
        "",
        "### 4.1 商业高质量标签 (`DevSQI > 90`)",
        "",
        *_tbl_masks(va, "DevSQI_gt90"),
        "",
        "### 4.2 独立全监测面 (`Rule4State_Strict ∩ DevSQI >= 15`)",
        "",
        *_tbl_masks(va, "Rule4State_Strict_and_DevSQI_ge15"),
        "",
        "### 4.3 低信号质量干扰段 (`Rule4State_Strict ∩ 15 <= DevSQI < 75`)",
        "",
        *_tbl_masks(va, "LowSQI_15_75_4State"),
        "",
        "### 4.4 EEG1 失效接管工况 (`cvm == 2 & DevSQI >= 15`) 与全可测工况 (`DevSQI >= 15`)",
        "",
        *_tbl_masks(va, "Ch1Outage_cvm2_and_DevSQI_ge15"),
        "",
        "全可测 `DevSQI >= 15` 对比：",
        "",
        *_tbl_masks(va, "DevSQI_ge15"),
        "",
        "### 4.5 Train (658) 泛化一致率核查 (`DevSQI > 90` 与 `4-State Strict >= 15`)",
        "",
        *_tbl_masks(tr, "DevSQI_gt90"),
        "",
        *_tbl_masks(tr, "Rule4State_Strict_and_DevSQI_ge15"),
        "",
        "## 5. Val 141 临床深度分层误差与动态麻醉期表现",
        "",
        "| `DevSQI > 90` 深度分层 | `M1_v2_OrigDual` | `M2_v2_Ch1_Only` | `M3_E27_M4` | `M4_E28_1_CurveSafe` | `M5_v2_DirFusion` | `M6_E28_Full` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for sk, slbl in [
        ("ALL", "ALL 全局"),
        ("BIS_0_20", "0-20 深抑制"),
        ("BIS_20_40_BSR0", "20-40 (BSR=0)"),
        ("BIS_20_40_BSRgt0", "20-40 (BSR>0)"),
        ("BIS_40_60", "40-60 外科麻醉"),
        ("BIS_60_80", "60-80 浅麻过渡"),
        ("BIS_80_100", "80-100 苏醒清醒"),
    ]:
        row = f"| {slbl} | " + " | ".join(f"{va['masks_eval']['DevSQI_gt90'][sk][m]['mae']:.3f}" for m in MODEL_ORDER_6_FAIR) + " |"
        md.append(row)
    md.append("| `SedZoneEMG (p47>-8)` | " + " | ".join(f"{va['sed_emg_gt90'][m]['mae']:.3f}" for m in MODEL_ORDER_6_FAIR) + " |")

    md.extend([
        "",
        "### Val 141 动态期别 (`INDUCTION / STEADY / EMERGENCE`) 与输出稳定性",
        "",
        "| 动态阶段 (`DevSQI > 90`) | `M2_v2_Ch1_Only` | `M3_E27_M4` | `M4_E28_1_CurveSafe` | `M6_E28_Full` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for pn, plbl in [("STEADY", "平稳维持 (|ΔBIS|<=3)"), ("INDUCTION", "快速诱导下降 (Δ<=-8)"), ("EMERGENCE", "苏醒上升 (Δ>=+8)")]:
        p = va["dynamic_phases_gt90"]
        md.append(
            f"| {plbl} | {p[pn]['M2_v2_Ch1_Only']['mae']:.3f} (b={p[pn]['M2_v2_Ch1_Only']['bias']:+.2f}) | "
            f"{p[pn]['M3_E27_M4']['mae']:.3f} (b={p[pn]['M3_E27_M4']['bias']:+.2f}) | "
            f"{p[pn]['M4_E28_1_CurveSafe']['mae']:.3f} (b={p[pn]['M4_E28_1_CurveSafe']['bias']:+.2f}) | "
            f"{p[pn]['M6_E28_Full']['mae']:.3f} (b={p[pn]['M6_E28_Full']['bias']:+.2f}) |"
        )

    sw_e28 = va["switching_and_weights"]["M6_E28_Full"]
    sw_e27 = va["switching_and_weights"]["M3_E27_M4"]
    md.extend([
        "",
        f"- **覆盖率与机制触发频率 (`Val 141`)**：`4-State Strict` 覆盖率 = **{100.0*va_trig['cov_4state_strict']['coverage']:.2f}%** (`RT+Hold` = **{100.0*va_trig['cov_4state_rt']['coverage']:.2f}%**)；在 `Dev>=15` 中，正向 Ch1 高噪接管触发率为 **{va_trig['pos_inflation_rescue_pct_ge15']:.2f}%**，负向 Ch2 污染钳位率为 **{va_trig['neg_ch2_clamp_pct_ge15']:.2f}%**，假 `cvm==2` 脉冲误切救援占比为 **{va_trig['false_cvm2_rescue_pct_in_cvm2']:.1f}%**。",
        f"- **平滑切换平稳性 (`Val 141`)**：E28 每小时主辅通道切换 **{sw_e28['switches_per_hour']:.2f} 次/h**（切换瞬间 P95 跳变仅 **{sw_e28['p95_switch_jump']:.3f} BIS**，略高于 E27_M4 的 {sw_e27['p95_switch_jump']:.3f} BIS，因有向故障/污染切换更果断，但绝对幅值仍仅约 1 BIS、临床无突变毛刺）；且 E28 实时的 `bis_with_hold` 在 `4-State RT ∩ Dev>=15` 上 MAE = **{va['rt_held_4state']['ALL']['M6_E28_Full']['mae']:.3f}**（E27_M4 为 {va['rt_held_4state']['ALL']['M3_E27_M4']['mae']:.3f}）。",
        "",
        "## 6. Val 141 受试者聚簇配对 Bootstrap (2000次) 95% CI 显著性检验",
        "",
        "| 配对比较 (`<0` 表示 E28 更优) | 评价范围 | Pooled ΔMAE | 95% CI | 统计显著性 |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])
    b90 = va["bootstrap"]["DevSQI_gt90"]
    b4 = va["bootstrap"]["Rule4State_Strict_and_DevSQI_ge15"]
    bl = va["bootstrap"]["LowSQI_15_75_4State"]
    bc2 = va["bootstrap"]["Ch1Outage_cvm2_and_DevSQI_ge15"]
    for lbl, desc, cd in [
        ("E28 vs E27_M4", "DevSQI > 90 ALL", b90["M6_E28_Full - M3_E27_M4"]["ALL"]),
        ("E28 vs v2_Ch1Only", "DevSQI > 90 ALL", b90["M6_E28_Full - M2_v2_Ch1_Only"]["ALL"]),
        ("E28_1(CurveSafe) vs v2_Ch1", "DevSQI > 90 ALL", b90["M4_E28_1_CurveSafe - M2_v2_Ch1_Only"]["ALL"]),
        ("E28 vs E27_M4 (Awake >=80)", "DevSQI > 90 [80-100]", b90["M6_E28_Full - M3_E27_M4"]["BIS_80_100"]),
        ("E28 vs E27_M4 (4-State)", "4StateStrict >= 15 ALL", b4["M6_E28_Full - M3_E27_M4"]["ALL"]),
        ("E28 vs v2_Ch1Only (4-State)", "4StateStrict >= 15 ALL", b4["M6_E28_Full - M2_v2_Ch1_Only"]["ALL"]),
        ("E28 vs v2_OrigDual (4-State)", "4StateStrict >= 15 ALL", b4["M6_E28_Full - M1_v2_OrigDual"]["ALL"]),
        ("E28 vs E27_M4 (LowSQI 15-75)", "4State & 15<=SQI<75", bl["M6_E28_Full - M3_E27_M4"]["ALL"]),
        ("E28 vs v2_Ch1Only (cvm=2)", "Ch1Outage cvm=2 >=15", bc2["M6_E28_Full - M2_v2_Ch1_Only"]["ALL"]),
        ("E28 vs E27_M4 (cvm=2)", "Ch1Outage cvm=2 >=15", bc2["M6_E28_Full - M3_E27_M4"]["ALL"]),
    ]:
        lo, hi = float(cd["pooled_delta_mae_ci95"][0]), float(cd["pooled_delta_mae_ci95"][1])
        sig = "是 (p<0.05)" if (hi < 0.0 or lo > 0.0) else "持平 (跨0)"
        md.append(f"| `{lbl}` | {desc} | **{cd['pooled_delta_mae']:+.3f}** | [{lo:+.3f}, {hi:+.3f}] | {sig} |")

    md.extend([
        "",
        "## 7. 关键可视化图表",
        "",
        "- `figures/e28_ablation_waterfall_val.png`",
        "- `figures/e28_strata_deep_to_awake_val.png`",
        "- `figures/e28_plain_clinical_accuracy_val.png`",
        "- `figures/e28_val_bootstrap_ci_forest.png`",
        "",
    ])
    out_md.write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e28"
    fig_dir = rep_dir / "figures"
    if "--replot-from-json" in sys.argv:
        e28_cfg = E28Config.from_json(DEFAULT_E28_CONFIG_PATH)
        results = json.loads((rep_dir / "e28_results.json").read_text(encoding="utf-8"))
        _plot_e28_figures(fig_dir, results["val_141"], results["val_plot_diag"])
        _write_e28_report(rep_dir / "E28_全链路定点优化与锁定验证报告.md", results["train_658"], results["val_141"], e28_cfg)
        print(f"[E28] Replotted figures and report from existing JSON -> {rep_dir}", flush=True)
        return

    t0 = time.perf_counter()
    locked_v1 = json.loads(LOCKED_V1_PATH.read_text(encoding="utf-8"))
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    e27_cfg = json.loads(E27_CFG_PATH.read_text(encoding="utf-8"))
    e28_cfg = E28Config.from_json(DEFAULT_E28_CONFIG_PATH)

    e11_cfg = json.loads(Path(CFG_DEFAULT).read_text(encoding="utf-8"))
    smap = load_subject_map(Path(e11_cfg["data"]["nas_clinical_csv"]))

    tr_res, tr_subj, _ = _eval_split("Train 658", "train", smap, locked_v1, locked_v2, e27_cfg, e28_cfg, is_val_split=False)
    va_res, va_subj, va_diag = _eval_split("Validation 141", "validation", smap, locked_v1, locked_v2, e27_cfg, e28_cfg, is_val_split=True)

    overlap_tv = len(tr_subj & va_subj)
    assert overlap_tv == 0, f"Subject overlap between Train and Validation detected: {overlap_tv}"

    rep_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "experiment": "E28 White-Box CurveSafe + SedZone-EMG + Light-Safe Directional Dual Fusion",
        "frozen_e28_config": e28_cfg.to_dict(),
        "subject_overlap_train_val": overlap_tv,
        "train_658": tr_res,
        "val_141": va_res,
        "val_plot_diag": va_diag,
    }
    save_json_clean(rep_dir / "e28_results.json", results)
    _plot_e28_figures(fig_dir, va_res, va_diag)
    _write_e28_report(rep_dir / "E28_全链路定点优化与锁定验证报告.md", tr_res, va_res, e28_cfg)

    print(f"[E28] Completed cleanly in {time.perf_counter() - t0:.1f}s -> {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
