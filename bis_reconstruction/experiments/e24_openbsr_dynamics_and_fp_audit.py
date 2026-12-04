"""E24: OpenBSR Low-BSR Onset Dynamics, False-Trigger Suppression & Recovery Audit.

Strictly uses Train (658) + Validation (141) from LOCAL_CACHE/vista_reconstruct_v1.
E20 blind cohort (300 subjects) remains strictly untouched. All B0..B4 variants run
purely on EEG features (zero BIS/SR/SQI inputs) with frozen E14-5 Mixer + E23-B fusion.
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

from bis_reconstruction.core.artifact_quality import (  # noqa: E402
    FourStateSQIConfig,
    QualityRuleConfig,
    SQI_STATE_VALID_GOOD,
    compute_adaptive_regime_dual_weights,
    compute_four_state_sqi,
    compute_instant_channel_quality,
)
from bis_reconstruction.core.eval_helpers import (  # noqa: E402
    CACHE_V1_DEFAULT,
    CFG_DEFAULT,
    bootstrap_paired_comparisons,
    eval_models_across_strata,
    save_json_clean,
    setup_mpl,
)
from bis_reconstruction.core.inference_pipeline import EEG_ONLY_INFERENCE_COLS  # noqa: E402
from bis_reconstruction.core.io_loader import (  # noqa: E402
    load_subject_map,
    load_vista_reconstruct_split,
    unpack_flag,
)
from bis_reconstruction.core.metrics import compute_basic_metrics  # noqa: E402
from bis_reconstruction.core.mixer_e14 import E14CalibConstants, e14_mixer  # noqa: E402
from bis_reconstruction.core.openbsr import (  # noqa: E402
    OpenBSRE24Config,
    compute_segment_boundaries,
    refine_openbsr_e24,
    run_openbsr_state_machine,
)
from bis_reconstruction.core.output_timing import causal_ema, causal_shift_epochs  # noqa: E402

LOCKED_CFG_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline.json"

E24_COLS: List[str] = list(
    dict.fromkeys(
        [
            "bis",
            "dev_sqi",
            "dev_sr",
            "ch1_ch2_corr_2s",
            *EEG_ONLY_INFERENCE_COLS,
        ]
    )
)

BSR_VARIANTS: Tuple[str, ...] = (
    "B0_Raw_OpenBSR",
    "B1_Clean126_Locked",
    "B2_MinRun2_1s",
    "B3_FP_Gated",
    "B4_Hybrid_Onset_FPGated",
)


def _nan_safe_blend(raw1: np.ndarray, raw2: np.ndarray, w2: np.ndarray) -> np.ndarray:
    f1 = np.isfinite(raw1)
    f2 = np.isfinite(raw2)
    r1 = np.where(f1, raw1, 0.0)
    r2 = np.where(f2, raw2, 0.0)
    return np.where(f1 & f2, (1.0 - w2) * r1 + w2 * r2, np.where(f1, r1, np.where(f2, r2, np.nan)))


def _bsr_agreement_metrics(
    bsr_pred: np.ndarray,
    dev_sr: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, Any]:
    """Direct BSR accuracy, false-positive, false-negative, and onset metrics."""
    m = mask & np.isfinite(bsr_pred) & np.isfinite(dev_sr)
    if not np.any(m):
        return {"n": 0}
    bp = bsr_pred[m]
    sr = dev_sr[m]
    bm = compute_basic_metrics(bp, sr)

    pos = sr > 0.0
    pos_low = (sr > 0.0) & (sr < 20.0)
    zero = sr == 0.0
    union_pos = (sr > 0.0) | (bp > 0.0)

    return {
        "n": int(np.sum(m)),
        "mae": bm["mae"],
        "rmse": bm["rmse"],
        "bias": bm["bias"],
        "pearson": bm["pearson"],
        "pos_sr_gt0_n": int(np.sum(pos)),
        "pos_sr_gt0_mae": float(np.mean(np.abs(bp[pos] - sr[pos]))) if np.any(pos) else float("nan"),
        "pos_sr_gt0_bias": float(np.mean(bp[pos] - sr[pos])) if np.any(pos) else float("nan"),
        "low_sr_0_20_n": int(np.sum(pos_low)),
        "low_sr_0_20_mae": float(np.mean(np.abs(bp[pos_low] - sr[pos_low]))) if np.any(pos_low) else float("nan"),
        "union_pos_mae": float(np.mean(np.abs(bp[union_pos] - sr[union_pos]))) if np.any(union_pos) else float("nan"),
        "fp_gt1_given_sr0_pct": float(100.0 * np.mean(bp[zero] > 1.0)) if np.any(zero) else float("nan"),
        "fp_gt5_given_sr0_pct": float(100.0 * np.mean(bp[zero] > 5.0)) if np.any(zero) else float("nan"),
        "fn_eq0_given_sr_gt0_pct": float(100.0 * np.mean(bp[pos] <= 0.0)) if np.any(pos) else float("nan"),
        "fn_lt1_given_sr_ge2_pct": float(100.0 * np.mean(bp[sr >= 2.0] < 1.0)) if np.any(sr >= 2.0) else float("nan"),
    }


def _onset_lag_sweep(
    bsr_variants: Dict[str, np.ndarray],
    dev_sr: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    active_mask: np.ndarray,
) -> Dict[str, Any]:
    """Measure BSR lag (-15s..+15s) relative to DevSR around active BSR transitions."""
    lags = list(range(-30, 31, 2))  # step = 1.0s (-15s .. +15s)
    # Focus on cases/segments that have genuine BSR activity (>0) to save runtime
    starts, ends = compute_segment_boundaries(caseid, seg)
    keep = np.zeros(len(dev_sr), dtype=bool)
    for s, e in zip(starts, ends):
        if np.any(active_mask[s:e] & np.isfinite(dev_sr[s:e]) & (dev_sr[s:e] > 0.0)):
            keep[s:e] = True
    if not np.any(keep):
        return {"lags_s": [], "variants": {}}

    cid_k, seg_k, sr_k, act_k = caseid[keep], seg[keep], dev_sr[keep], active_mask[keep]
    # Focus lag error on active onset/offset window (sr > 0 or neighbor within active_mask)
    pos_act = act_k & np.isfinite(sr_k) & (sr_k > 0.0)
    out: Dict[str, Any] = {"lags_s": [0.5 * k for k in lags], "variants": {}}
    for vname, arr in bsr_variants.items():
        arr_k = arr[keep]
        mae_curve = []
        r_curve = []
        for k in lags:
            shifted = causal_shift_epochs(arr_k, cid_k, seg_k, shift_epochs=k, allow_noncausal_diagnostic=True)
            fin = pos_act & np.isfinite(shifted) & np.isfinite(sr_k)
            if np.any(fin):
                bm = compute_basic_metrics(shifted[fin], sr_k[fin])
                mae_curve.append(bm["mae"])
                r_curve.append(bm["pearson"])
            else:
                mae_curve.append(float("nan"))
                r_curve.append(float("nan"))
        best_i = int(np.nanargmin(mae_curve))
        out["variants"][vname] = {
            "mae_curve": mae_curve,
            "r_curve": r_curve,
            "best_lag_s": float(0.5 * lags[best_i]),
            "best_mae_at_lag": float(mae_curve[best_i]),
            "lag0_mae": float(mae_curve[lags.index(0)]),
        }
    return out


def _evaluate_split_e24(
    split_name: str,
    d: Dict[str, Any],
    locked_cfg: Dict[str, Any],
    fsm_cfg: FourStateSQIConfig,
    bsr_cfg: OpenBSRE24Config,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run all B0..B4 evaluations on one split and optionally return compact demo trace."""
    print(f"[E24] Evaluating {split_name} (n_cases={d['n_cases']}, n_epochs={len(d['bis']):,})...", flush=True)
    caseid, seg = d["caseid"], d["seg"]
    e14_cfg = E14CalibConstants(**locked_cfg["e14_constants"])
    qbase = QualityRuleConfig(**locked_cfg["quality_rule_base"])
    boost = float(locked_cfg["dual_channel_hysteresis"]["ch1_consensus_weight_boost"])

    ob1 = unpack_flag(d["flags"], d["flag_bits"]["openbsr_map_ch1"])
    ob2 = unpack_flag(d["flags"], d["flag_bits"]["openbsr_map_ch2"])

    iq1 = compute_instant_channel_quality(d, "ch1", qbase)
    iq2 = compute_instant_channel_quality(d, "ch2", qbase)
    q1_s = causal_ema(iq1["q_inst"], caseid, seg, tau_sec=10.0)
    q2_s = causal_ema(iq2["q_inst"], caseid, seg, tau_sec=10.0)

    f1 = run_openbsr_state_machine(
        caseid, seg, ob1, d["openbsr_ch1"], d["valid_psd_cnt_ob_ch1"],
        d["c1_ob_ch1"], d["c2_ob_ch1"], d["c3_ob_ch1"], invalid_bsr_mask=iq1["hard_bad"],
    )
    f2 = run_openbsr_state_machine(
        caseid, seg, ob2, d["openbsr_ch2"], d["valid_psd_cnt_ob_ch2"],
        d["c1_ob_ch2"], d["c2_ob_ch2"], d["c3_ob_ch2"], invalid_bsr_mask=iq2["hard_bad"],
    )
    fsm4 = compute_four_state_sqi(d, bsr_ch1=f1["bsr_clean"], bsr_ch2=f2["bsr_clean"], cfg=fsm_cfg)
    v1 = (fsm4["channel_valid_mask"] & 1) != 0
    v2 = (fsm4["channel_valid_mask"] & 2) != 0

    ref = refine_openbsr_e24(
        caseid, seg, ob1, ob2,
        f1["bsr_clean"], f2["bsr_clean"],
        f1["C2_held"], f1["C3_held"],
        f2["C2_held"] - e14_cfg.ch2_dc2, f2["C3_held"] - e14_cfg.ch2_dc3,
        d["std_2s_ch1"], d["std_2s_ch2"],
        v1, v2, iq1["hard_bad"], iq2["hard_bad"], cfg=bsr_cfg,
    )

    bsr_pairs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "B0_Raw_OpenBSR": (f1["bsr_raw"], f2["bsr_raw"]),
        "B1_Clean126_Locked": (ref["b1_clean126"], ref["b2_clean126"]),
        "B2_MinRun2_1s": (ref["b1_min2"], ref["b2_min2"]),
        "B3_FP_Gated": (ref["b1_fp_gated"], ref["b2_fp_gated"]),
        "B4_Hybrid_Onset_FPGated": (ref["b1_e24"], ref["b2_e24"]),
    }

    c1_1, c2_1, c3_1 = f1["C1_held"], f1["C2_held"], f1["C3_held"]
    c1_2 = f2["C1_held"] - e14_cfg.ch2_dc1
    c2_2 = f2["C2_held"] - e14_cfg.ch2_dc2
    c3_2 = f2["C3_held"] - e14_cfg.ch2_dc3

    bis = d["bis"]
    sqi = d["dev_sqi"]
    sr = np.nan_to_num(d["dev_sr"], nan=0.0)
    warm = (d["seg_elapsed_s"] >= 120.0) & np.isfinite(bis)
    sqi_ok = np.isfinite(sqi)
    dev_gt90 = warm & sqi_ok & (sqi > 90.0)
    dev_ge15 = warm & sqi_ok & (sqi >= 15.0)
    rt_ge15 = warm & (fsm4["sqi_state"] == SQI_STATE_VALID_GOOD) & sqi_ok & (sqi >= 15.0)

    bsr_eval_ch1: Dict[str, Dict[str, Any]] = {}
    for mname, mk in [("DevSQIgt90", dev_gt90), ("DevSQIge15", dev_ge15), ("Rule4State_RT_DevSQIge15", rt_ge15)]:
        bsr_eval_ch1[mname] = {
            vname: _bsr_agreement_metrics(b1, d["dev_sr"], mk)
            for vname, (b1, _) in bsr_pairs.items()
        }

    lag_audit = _onset_lag_sweep(
        {k: bsr_pairs[k][0] for k in BSR_VARIANTS},
        d["dev_sr"], caseid, seg, dev_gt90,
    )

    # Propagate B0..B4 through frozen E14-5 Mixer + E23-B adaptive dual fusion
    downstream_preds: Dict[str, np.ndarray] = {}
    for vname in BSR_VARIANTS:
        b1, b2 = bsr_pairs[vname]
        mix1 = e14_mixer(c1_1, c2_1, c3_1, b1, d["pow_47_63_db_ch1"], e14_cfg)
        mix2 = e14_mixer(c1_2, c2_2, c3_2, b2, d["pow_47_63_db_ch2"], e14_cfg)
        sel = compute_adaptive_regime_dual_weights(
            mix1["final"], mix2["final"],
            mix1["general_weight"], mix2["general_weight"],
            c3_1, q1_s, q2_s, iq1["hard_bad"], iq2["hard_bad"],
            fsm4["channel_valid_mask"], caseid, seg,
            boost=boost, k_conflict=6.0, crossfade_tau_sec=float(fsm_cfg.crossfade_tau_sec),
        )
        blend = _nan_safe_blend(mix1["final"], mix2["final"], sel["w2_smooth"])
        downstream_preds[vname] = causal_ema(blend, caseid, seg, tau_sec=e14_cfg.ema_tau_sec)

    bsr_ref = np.where(np.isfinite(d["dev_sr"]), d["dev_sr"], ref["b1_clean126"])
    strata_keep = ("ALL", "BIS_0_20", "BIS_20_40_ALL", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_80_100")
    ds_eval = {
        "DevSQIgt90": eval_models_across_strata(downstream_preds, bis, bsr_ref, d["subjectid"], dev_gt90, selected_strata=strata_keep),
        "DevSQIge15": eval_models_across_strata(downstream_preds, bis, bsr_ref, d["subjectid"], dev_ge15, selected_strata=strata_keep),
        "Rule4State_RT_DevSQIge15": eval_models_across_strata(downstream_preds, bis, bsr_ref, d["subjectid"], rt_ge15, selected_strata=strata_keep),
    }

    boot = bootstrap_paired_comparisons(
        [
            ("B1_Clean126_Locked", "B2_MinRun2_1s"),
            ("B1_Clean126_Locked", "B3_FP_Gated"),
            ("B1_Clean126_Locked", "B4_Hybrid_Onset_FPGated"),
        ],
        downstream_preds, bis, bsr_ref, d["subjectid"], dev_gt90,
        strata_names=("ALL", "BIS_20_40_BSRgt0", "BIS_20_40_BSR0", "BIS_40_60"),
        n_boot=2000,
    )

    demo_trace: Dict[str, Any] = {}
    if split_name == "Val_141":
        # Pick one Validation case with rich low-to-moderate BSR transition for diagnostic timeline
        best_cid, best_score = None, -1
        for cid_u in np.unique(caseid):
            mc = (caseid == cid_u) & dev_gt90
            sc = int(np.sum(mc & (sr >= 1.0) & (sr <= 35.0)))
            if sc > best_score:
                best_score = sc
                best_cid = int(cid_u)
        if best_cid is not None:
            mc = caseid == best_cid
            demo_trace = {
                "caseid": best_cid,
                "t_min": (d["seg_elapsed_s"][mc] / 60.0),
                "dev_sr": d["dev_sr"][mc],
                "b1_clean126": ref["b1_clean126"][mc],
                "b1_min2": ref["b1_min2"][mc],
                "b1_e24": ref["b1_e24"][mc],
                "bis_true": bis[mc],
                "pred_b1": downstream_preds["B1_Clean126_Locked"][mc],
                "pred_b4": downstream_preds["B4_Hybrid_Onset_FPGated"][mc],
            }

    res = {
        "n_cases": int(d["n_cases"]),
        "n_subjects": int(d["n_subjects"]),
        "fp_gate_counts": {
            "n_hf_awake_sed_fp_epochs_ch1": int(np.sum(ref["hf_fp1"] & warm)),
            "n_unilateral_fp_epochs_ch1": int(np.sum(ref["uni_fp1"] & warm)),
        },
        "bsr_agreement_ch1": bsr_eval_ch1,
        "onset_lag_sweep_gt90": lag_audit,
        "downstream_bis_eval": ds_eval,
        "bootstrap_gt90": boot,
    }
    return res, demo_trace


def _plot_e24_figures(fig_dir: Path, tr: Dict[str, Any], va: Dict[str, Any], demo: Dict[str, Any]) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)

    lbls = ["B0 Raw", "B1 Clean126", "B2 MinRun>=2", "B3 FP-Gate", "B4 E24混合"]
    cols = ["#7f7f7f", "#1f77b4", "#d62728", "#ff7f0e", "#2ca02c"]
    x = np.arange(len(BSR_VARIANTS))

    # Fig 1: Direct BSR accuracy, FP(>1|SR=0) & FN(0|SR>0) on Val 141 & Train 658
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    va_b = va["bsr_agreement_ch1"]["DevSQIgt90"]
    tr_b = tr["bsr_agreement_ch1"]["DevSQIgt90"]

    ax = axes[0]
    w = 0.36
    ax.bar(x - w / 2, [va_b[k]["pos_sr_gt0_mae"] for k in BSR_VARIANTS], w, label="Val 141", color="#1f77b4")
    ax.bar(x + w / 2, [tr_b[k]["pos_sr_gt0_mae"] for k in BSR_VARIANTS], w, label="Train 658", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=15, ha="right")
    ax.set_ylabel("DevSR > 0 区间 BSR MAE (%)")
    ax.set_title("(A) 活动爆发抑制期 (DevSR > 0) MAE")
    ax.legend()

    ax = axes[1]
    ax.bar(x - w / 2, [va_b[k]["fp_gt1_given_sr0_pct"] for k in BSR_VARIANTS], w, label="Val 141", color="#d62728")
    ax.bar(x + w / 2, [tr_b[k]["fp_gt1_given_sr0_pct"] for k in BSR_VARIANTS], w, label="Train 658", color="#9467bd")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=15, ha="right")
    ax.set_ylabel("误报率 OpenBSR > 1% | DevSR=0 (%)")
    ax.set_title("(B) 零抑制期误触发率 (越低越好)")
    ax.legend()

    ax = axes[2]
    ax.bar(x - w / 2, [va_b[k]["fn_eq0_given_sr_gt0_pct"] for k in BSR_VARIANTS], w, label="Val 141", color="#2ca02c")
    ax.bar(x + w / 2, [tr_b[k]["fn_eq0_given_sr_gt0_pct"] for k in BSR_VARIANTS], w, label="Train 658", color="#17becf")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=15, ha="right")
    ax.set_ylabel("漏检率 OpenBSR == 0 | DevSR>0 (%)")
    ax.set_title("(C) 早期/轻度抑制漏检率 (B2 MinRun2 恶化)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(fig_dir / "e24_bsr_accuracy_fp_fn.png", dpi=150)
    plt.close(fig)

    # Fig 2: Onset-lag cross-correlation curve
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, (title_s, lag_d) in zip(
        axes,
        [("Val 141 (DevSQI>90, DevSR>0)", va["onset_lag_sweep_gt90"]), ("Train 658 (DevSQI>90, DevSR>0)", tr["onset_lag_sweep_gt90"])],
    ):
        lags_s = lag_d["lags_s"]
        for vname, lbl, col in zip(BSR_VARIANTS, lbls, cols):
            ax.plot(lags_s, lag_d["variants"][vname]["mae_curve"], lw=2, color=col, label=f"{lbl} (最优={lag_d['variants'][vname]['best_lag_s']:+.1f}s)")
        ax.axvline(0.0, color="#333", ls="--", lw=1)
        ax.set_xlabel("因果滞后偏移 shift (s) [正值=OpenBSR滞后于DevSR]")
        ax.set_ylabel("BSR MAE (%)")
        ax.set_title(title_s)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "e24_bsr_onset_lag_ccf.png", dpi=150)
    plt.close(fig)

    # Fig 3: Downstream BIS MAE in 20-40(BSR>0), 20-40(BSR=0), 0-20 & ALL (Val 141)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ds_strats = ["ALL", "BIS_0_20", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60"]
    ds_lbls = ["ALL", "0-20", "20-40\nBSR=0", "20-40\nBSR>0", "40-60"]
    for ax, (ttl, mdict) in zip(
        axes,
        [
            ("(A) Val 141 DevSQI > 90 下游 BIS MAE", va["downstream_bis_eval"]["DevSQIgt90"]),
            ("(B) Val 141 Rule4State_RT ∩ DevSQI >= 15 下游 BIS MAE", va["downstream_bis_eval"]["Rule4State_RT_DevSQIge15"]),
        ],
    ):
        xp = np.arange(len(ds_strats))
        bw = 0.16
        for i, (vn, ln, col) in enumerate(zip(BSR_VARIANTS, lbls, cols)):
            ax.bar(xp + (i - 2) * bw, [mdict[vn]["strata"][st]["mae"] for st in ds_strats], bw, label=ln, color=col)
        ax.set_xticks(xp)
        ax.set_xticklabels(ds_lbls)
        ax.set_ylabel("MAE (BIS)")
        ax.set_title(ttl)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "e24_downstream_bis_strata_mae.png", dpi=150)
    plt.close(fig)

    # Fig 4: Case timeline demo on Validation BSR onset case
    fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
    if demo:
        tm = demo["t_min"]
        axes[0].plot(tm, demo["dev_sr"], "k-", lw=1.8, label="商业 DevSR (%)")
        axes[0].plot(tm, demo["b1_clean126"], "--", color="#1f77b4", lw=1.5, label="B1 Clean126 (Locked)")
        axes[0].plot(tm, demo["b1_min2"], ":", color="#d62728", lw=1.5, label="B2 MinRun>=2 (漏检增多)")
        axes[0].plot(tm, demo["b1_e24"], "-", color="#2ca02c", lw=1.6, label="B4 E24混合 (降滞后+去误报)")
        axes[0].set_ylabel("BSR (%)")
        axes[0].set_title(f"Val Case {demo['caseid']}: 低 BSR 起始动态与下游 BIS 跟踪对比")
        axes[0].legend(fontsize=8.5, ncol=2)

        axes[1].plot(tm, demo["bis_true"], "k-", lw=1.8, label="商业 BIS")
        axes[1].plot(tm, demo["pred_b1"], "--", color="#1f77b4", lw=1.5, label="下游 BIS (B1 Clean126)")
        axes[1].plot(tm, demo["pred_b4"], "-", color="#2ca02c", lw=1.6, label="下游 BIS (B4 E24混合)")
        axes[1].set_xlabel("片段时间 (min)")
        axes[1].set_ylabel("BIS")
        axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "e24_case_onset_and_fp_demo.png", dpi=150)
    plt.close(fig)


def _write_e24_report(rep_dir: Path, tr: Dict[str, Any], va: Dict[str, Any]) -> Path:
    va_b90 = va["bsr_agreement_ch1"]["DevSQIgt90"]
    tr_b90 = tr["bsr_agreement_ch1"]["DevSQIgt90"]
    va_ds90 = va["downstream_bis_eval"]["DevSQIgt90"]
    va_rt15 = va["downstream_bis_eval"]["Rule4State_RT_DevSQIge15"]
    tr_ds90 = tr["downstream_bis_eval"]["DevSQIgt90"]

    lines: List[str] = [
        "# E24 OpenBSR 低 BSR 起始动态、误触发审计与加速响应报告",
        "",
        "> **严格约束声明**：所有规则仅基于纯 EEG 特征与冻结 `E14-5 + E23-B` 下游通道估计（**零 BIS/SR/SQI 输入，E20 300 例盲测完全未触碰**）。本报告在 `Train (658)` 与 `Validation (141)` 上直接审计原始 `OpenBSR`、`B2 MinRun>=2`、清醒高频/单通道误报门控 `B3` 与双通道确认快速起始混合 `B4`。",
        "",
        "## 一、核心审计结论（先诊后治）",
        "",
        f"1. **为什么不能简单采用 `min_run >= 2` (`1.0s` 连续抑制门限)？**：在 Val 141 (`DevSQI>90`) 上，`B2_MinRun2_1s` 虽将误报率 `FP(>1%|SR=0)` 从 **`{va_b90['B1_Clean126_Locked']['fp_gt1_given_sr0_pct']:.3f}%`** 降至 **`{va_b90['B2_MinRun2_1s']['fp_gt1_given_sr0_pct']:.3f}%`**，却同时令 `FN(OpenBSR==0 | DevSR>0)` 漏检率从 **`{va_b90['B1_Clean126_Locked']['fn_eq0_given_sr_gt0_pct']:.2f}%`** 暴增至 **`{va_b90['B2_MinRun2_1s']['fn_eq0_given_sr_gt0_pct']:.2f}%`**（`Train`: `{tr_b90['B1_Clean126_Locked']['fn_eq0_given_sr_gt0_pct']:.2f}% → {tr_b90['B2_MinRun2_1s']['fn_eq0_given_sr_gt0_pct']:.2f}%`），并导致下游 `BIS 20–40 (BSR>0)` MAE 从 **`{va_ds90['B1_Clean126_Locked']['strata']['BIS_20_40_BSRgt0']['mae']:.3f}` 恶化至 `{va_ds90['B2_MinRun2_1s']['strata']['BIS_20_40_BSRgt0']['mae']:.3f}`** ——因为真实轻度爆发抑制起始期包含大量孤立 `0.5s` 短抑制帧。",
        f"2. **`B4_Hybrid_Onset_FPGated` 物理双门控成果**：通过清醒高频误触拦截（`C2 > -21.5 dB & C3 < 2.0 dB`）+ 单通道微弱假抑制衰减 + 双通道确认低 BSR 区快速 `20s` 因果 EMA 混合，`B4` 在 **Val 141** 将活动抑制区 `DevSR > 0` MAE 从 `{va_b90['B1_Clean126_Locked']['pos_sr_gt0_mae']:.3f}%` 降至 **`{va_b90['B4_Hybrid_Onset_FPGated']['pos_sr_gt0_mae']:.3f}%`**，总滞后峰值MAE从 `{va['onset_lag_sweep_gt90']['variants']['B1_Clean126_Locked']['lag0_mae']:.3f}%` 降至 **`{va['onset_lag_sweep_gt90']['variants']['B4_Hybrid_Onset_FPGated']['lag0_mae']:.3f}%`**，同时 `FP(>1%|SR=0)` 降至 **`{va_b90['B4_Hybrid_Onset_FPGated']['fp_gt1_given_sr0_pct']:.3f}%`**。",
        "",
        "## 二、BSR 直接一致性对比（`DevSQI > 90`，Val 141 & Train 658）",
        "",
        "| BSR 方案 | Val 总MAE (%) | Val Pos(`SR>0`) MAE | Val `FP(>1|SR=0)` | Val `FN(0|SR>0)` | Val 最优滞后 (s) | Train 总MAE | Train `FP(>1|SR=0)` | Train `FN(0|SR>0)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vn in BSR_VARIANTS:
        vb, tb = va_b90[vn], tr_b90[vn]
        vlag = va["onset_lag_sweep_gt90"]["variants"][vn]["best_lag_s"]
        lines.append(
            f"| `{vn}` | {vb['mae']:.4f} | **{vb['pos_sr_gt0_mae']:.3f}** | {vb['fp_gt1_given_sr0_pct']:.3f}% | {vb['fn_eq0_given_sr_gt0_pct']:.2f}% | {vlag:+.1f} | {tb['mae']:.4f} | {tb['fp_gt1_given_sr0_pct']:.3f}% | {tb['fn_eq0_given_sr_gt0_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 三、对下游冻结白盒 BIS (`E14-5 + E23-B`) 的分层影响",
        "",
        "| BSR 方案 | Val `Dev>90` ALL | Val `20-40 (BSR>0)` | Val `20-40 (BSR=0)` | Val `0-20` | Val `4State_RT>=15` ALL | Train `Dev>90` ALL | Train `20-40 (BSR>0)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for vn in BSR_VARIANTS:
        v90 = va_ds90[vn]["strata"]
        vr = va_rt15[vn]["strata"]
        t90 = tr_ds90[vn]["strata"]
        lines.append(
            f"| `{vn}` | {v90['ALL']['mae']:.3f} | **{v90['BIS_20_40_BSRgt0']['mae']:.3f}** | {v90['BIS_20_40_BSR0']['mae']:.3f} | {v90['BIS_0_20']['mae']:.3f} | {vr['ALL']['mae']:.3f} | {t90['ALL']['mae']:.3f} | **{t90['BIS_20_40_BSRgt0']['mae']:.3f}** |"
        )

    lines.extend([
        "",
        "### 患者级 2000 次配对 Bootstrap（`DevSQI > 90`, vs `B1_Clean126_Locked`）",
        "",
        "| 队列 | 对比对 | 分层 | ΔMAE (`CI95`) | 患者改善占比 |",
        "|---|---|---|---|---:|",
    ])
    for cname, bsrc in [("Val 141", va["bootstrap_gt90"]), ("Train 658", tr["bootstrap_gt90"])]:
        for pk, plbl in [
            ("B2_MinRun2_1s - B1_Clean126_Locked", "`B2 MinRun>=2` vs `B1`"),
            ("B4_Hybrid_Onset_FPGated - B1_Clean126_Locked", "`B4 E24混合` vs `B1`"),
        ]:
            for st in ("ALL", "BIS_20_40_BSRgt0"):
                r = bsrc[pk][st]
                ci = r["pooled_delta_mae_ci95"]
                lines.append(f"| {cname} | {plbl} | `{st}` | **{r['pooled_delta_mae']:+.4f}** `[{ci[0]:+.4f}, {ci[1]:+.4f}]` | {r['pct_subjects_mae_improved']:.1f}% |")

    lines.extend([
        "",
        "## 四、诊断图表索引",
        "",
        "- BSR 直接误差、误报率与漏检率对比：[e24_bsr_accuracy_fp_fn.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e24/figures/e24_bsr_accuracy_fp_fn.png)",
        "- OpenBSR 相对商业 DevSR 起始因果滞后扫描：[e24_bsr_onset_lag_ccf.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e24/figures/e24_bsr_onset_lag_ccf.png)",
        "- 对下游白盒 BIS 各深度的传导影响：[e24_downstream_bis_strata_mae.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e24/figures/e24_downstream_bis_strata_mae.png)",
        "- 典型验证集病例低 BSR 起始动态追踪演示：[e24_case_onset_and_fp_demo.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e24/figures/e24_case_onset_and_fp_demo.png)",
    ])

    out_md = rep_dir / "E24_OpenBSR动态与误触发审计报告.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main() -> None:
    t0 = time.perf_counter()
    locked_cfg = json.loads(LOCKED_CFG_PATH.read_text(encoding="utf-8"))
    e11_cfg = json.loads(Path(CFG_DEFAULT).read_text(encoding="utf-8"))
    smap = load_subject_map(Path(e11_cfg["data"]["nas_clinical_csv"]))
    fsm_cfg = FourStateSQIConfig()
    bsr_cfg = OpenBSRE24Config()

    print("[E24] Loading Train (658) from local cache...", flush=True)
    d_tr = load_vista_reconstruct_split(CACHE_V1_DEFAULT, "train", smap, cols=E24_COLS)
    tr_res, _ = _evaluate_split_e24("Train_658", d_tr, locked_cfg, fsm_cfg, bsr_cfg)
    del d_tr
    gc.collect()

    print("[E24] Loading Validation (141) from local cache...", flush=True)
    d_va = load_vista_reconstruct_split(CACHE_V1_DEFAULT, "validation", smap, cols=E24_COLS)
    va_res, demo_trace = _evaluate_split_e24("Val_141", d_va, locked_cfg, fsm_cfg, bsr_cfg)
    del d_va
    gc.collect()

    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e24"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)
    _plot_e24_figures(fig_dir, tr_res, va_res, demo_trace)

    results = {
        "cohort": {"train_cases": tr_res["n_cases"], "val_cases": va_res["n_cases"], "e20_blind_untouched": True},
        "bsr_config": bsr_cfg.__dict__,
        "train_658": tr_res,
        "val_141": va_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    save_json_clean(rep_dir / "e24_results.json", results)
    out_md = _write_e24_report(rep_dir, tr_res, va_res)
    print(f"[E24] COMPLETE in {time.perf_counter() - t0:.1f}s -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
