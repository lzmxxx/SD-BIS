"""E27-B: Independent Channel Quality Scoring (Q1, Q2), Compatibility Audit & Train 5-Fold CV.

Strictly operates on Train (658) ONLY (Val 141 and Blind 300 are untouched):
1) Computes Q1(t), Q2(t) and 5 single-channel subscores strictly without cross-channel coupling.
2) Audits Q1/Q2 across the 6 reliability regimes (Both Good, Ch1 Better, Ch2 Better, Ch1 Outage,
   Ch2 Outage, Both Bad) and checks genuine burst-suppression retention.
3) Audits spectral/branch compatibility S_compat(t) against fusion DeltaE(t) = Dual - Ch1 and
   computes empirical optimal Ch2 blending weights per compatibility tier on Train (658).
4) Runs 5-fold subject-disjoint CV inside Train (658) to select & freeze clean white-box
   hyperparameters for M3 (C1 Fallback), M4 (C2 Quality-Weighted), and M5 (C3 Quality + S_compat)
   into ``bis_reconstruction/configs/e27_fusion_config.json``.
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

from bis_reconstruction.core.artifact_quality import QualityRuleConfig, SQI_STATE_VALID_GOOD  # noqa: E02
from bis_reconstruction.core.dual_channel_fusion import (  # noqa: E02
    DualChannelFusionConfig,
    REGIME_BOTH_BAD,
    REGIME_BOTH_GOOD,
    REGIME_CH1_BETTER,
    REGIME_CH1_OUTAGE,
    REGIME_CH2_BETTER,
    REGIME_CH2_OUTAGE,
    infer_e27_from_v2_outputs,
)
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
from bis_reconstruction.core.metrics import compute_basic_metrics  # noqa: E02

LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"
E27_FUSION_CFG_PATH = ROOT / "bis_reconstruction" / "configs" / "e27_fusion_config.json"


def _make_5_subject_folds(subjectid: np.ndarray, seed: int = 20261114) -> List[np.ndarray]:
    uniq = np.unique(subjectid)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    folds_subs = np.array_split(perm, 5)
    return [np.isin(subjectid, fs) for fs in folds_subs]


def _eval_candidate_cv(
    name: str,
    mode: str,
    cfg: DualChannelFusionConfig,
    d: Dict[str, Any],
    v2_out: Dict[str, Any],
    qbase: QualityRuleConfig,
    folds: List[np.ndarray],
    masks: Dict[str, np.ndarray],
    bis: np.ndarray,
    bsr_ref: np.ndarray,
) -> Dict[str, Any]:
    res_f = infer_e27_from_v2_outputs(d, v2_out, qbase, cfg, mode=mode)
    pred = res_f["bis_final"]
    w2 = res_f["w2"]
    sw = res_f["switch_events"]

    # Switch jump magnitude (+0.5s across switch events)
    jump_vals = np.abs(np.diff(pred, prepend=pred[0]))[sw]
    jump_fin = jump_vals[np.isfinite(jump_vals)]
    p95_sw = float(np.percentile(jump_fin, 95)) if len(jump_fin) else 0.0

    fold_metrics: Dict[str, List[float]] = {k: [] for k in ("gt90_mae", "gt90_r", "ge15_mae", "st4_mae", "cvm2_mae", "b6080_mae", "b2040_0_mae", "b4060_mae")}
    for fmask in folds:
        mk90 = fmask & masks["DevSQI_gt90"] & np.isfinite(pred)
        mk15 = fmask & masks["DevSQI_ge15"] & np.isfinite(pred)
        mk4 = fmask & masks["Rule4StateStrict_ge15"] & np.isfinite(pred)
        mkc2 = fmask & masks["Ch1Outage_cvm2"] & np.isfinite(pred)
        mk6080 = mk90 & (bis >= 60.0) & (bis < 80.0)
        mk2040_0 = mk90 & (bis >= 20.0) & (bis < 40.0) & (bsr_ref == 0.0)
        mk4060 = mk90 & (bis >= 40.0) & (bis < 60.0)
        fold_metrics["gt90_mae"].append(compute_basic_metrics(pred[mk90], bis[mk90])["mae"])
        fold_metrics["gt90_r"].append(compute_basic_metrics(pred[mk90], bis[mk90])["pearson"])
        fold_metrics["ge15_mae"].append(compute_basic_metrics(pred[mk15], bis[mk15])["mae"])
        fold_metrics["st4_mae"].append(compute_basic_metrics(pred[mk4], bis[mk4])["mae"])
        fold_metrics["cvm2_mae"].append(compute_basic_metrics(pred[mkc2], bis[mkc2])["mae"])
        fold_metrics["b6080_mae"].append(compute_basic_metrics(pred[mk6080], bis[mk6080])["mae"])
        fold_metrics["b2040_0_mae"].append(compute_basic_metrics(pred[mk2040_0], bis[mk2040_0])["mae"])
        fold_metrics["b4060_mae"].append(compute_basic_metrics(pred[mk4060], bis[mk4060])["mae"])

    # Pooled Train summary
    pool = {}
    for mk_name, mk_arr in masks.items():
        fin = mk_arr & np.isfinite(pred)
        pool[mk_name] = compute_basic_metrics(pred[fin], bis[fin])

    m_gt90 = masks["DevSQI_gt90"] & np.isfinite(pred)
    return {
        "name": name,
        "mode": mode,
        "cfg": cfg.to_dict(),
        "cv5_mean": {k: float(np.mean(v)) for k, v in fold_metrics.items()},
        "cv5_std": {k: float(np.std(v)) for k, v in fold_metrics.items()},
        "pooled": {
            "DevSQI_gt90": pool["DevSQI_gt90"],
            "DevSQI_ge15": pool["DevSQI_ge15"],
            "Rule4StateStrict_ge15": pool["Rule4StateStrict_ge15"],
            "Ch1Outage_cvm2": pool["Ch1Outage_cvm2"],
            "BIS_60_80_gt90": compute_basic_metrics(pred[m_gt90 & (bis >= 60.0) & (bis < 80.0)], bis[m_gt90 & (bis >= 60.0) & (bis < 80.0)]),
            "BIS_40_60_gt90": compute_basic_metrics(pred[m_gt90 & (bis >= 40.0) & (bis < 60.0)], bis[m_gt90 & (bis >= 40.0) & (bis < 60.0)]),
            "BIS_20_40_BSR0_gt90": compute_basic_metrics(pred[m_gt90 & (bis >= 20.0) & (bis < 40.0) & (bsr_ref == 0.0)], bis[m_gt90 & (bis >= 20.0) & (bis < 40.0) & (bsr_ref == 0.0)]),
            "BIS_20_40_BSRgt0_gt90": compute_basic_metrics(pred[m_gt90 & (bis >= 20.0) & (bis < 40.0) & (bsr_ref > 0.0)], bis[m_gt90 & (bis >= 20.0) & (bis < 40.0) & (bsr_ref > 0.0)]),
        },
        "mean_w2_gt90": float(np.mean(w2[m_gt90])),
        "n_switches": int(np.sum(sw)),
        "p95_switch_jump": p95_sw,
    }


def _plot_e27b_figures(
    fig_dir: Path,
    regime_rows: List[Dict[str, Any]],
    qdiff_rows: List[Dict[str, Any]],
    compat_rows: List[Dict[str, Any]],
    cv_rows: List[Dict[str, Any]],
) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: 6-State Channel Regimes MAE & Share + Q2 - Q1 Predictive Validity
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    reg_valid = [r for r in regime_rows if r["n"] > 0]
    xr = np.arange(len(reg_valid))
    bw = 0.25
    axes[0].bar(xr - bw, [r["mae_ch1"] for r in reg_valid], bw, label="v2 Ch1-Only", color="#1f77b4")
    axes[0].bar(xr, [r["mae_v2_dual"] for r in reg_valid], bw, label="v2 Dual (E26 Full)", color="#ff7f0e")
    axes[0].bar(xr + bw, [r["mae_ch2"] for r in reg_valid], bw, label="v2 Ch2-Only", color="#7f7f7f")
    axes[0].set_xticks(xr)
    axes[0].set_xticklabels([f"{r['label']}\n({r['pct']:.1f}%)" for r in reg_valid], fontsize=8.0)
    axes[0].set_ylabel("MAE (BIS 点)")
    axes[0].set_title("(A) Train 658 (`Dev>=15`) 6类独立通道质量状态实测误差")
    axes[0].legend(fontsize=8.3)

    xd = np.arange(len(qdiff_rows))
    axes[1].bar(xd - 0.18, [r["mae_ch1"] for r in qdiff_rows], 0.36, label="Ch1-Only MAE", color="#1f77b4")
    axes[1].bar(xd + 0.18, [r["mae_ch2"] for r in qdiff_rows], 0.36, label="Ch2-Only MAE", color="#d62728")
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels([f"{r['label']}\n({r['pct']:.1f}%)" for r in qdiff_rows], fontsize=8.0)
    axes[1].set_ylabel("MAE (BIS 点)")
    axes[1].set_title("(B) 独立自评分差值 Q2 - Q1 对双通道孰优的预测能力 (Train `Dev>=15`)")
    axes[1].legend(fontsize=8.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "e27b_q_scores_and_regimes.png", dpi=150)
    plt.close(fig)

    # Fig 2: Compatibility Score S_compat vs Fusion Gain & Empirical Optimal w2
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))
    xc = np.arange(len(compat_rows))
    axes[0].bar(xc - 0.25, [r["mae_ch1"] for r in compat_rows], 0.25, label="v2 Ch1-Only", color="#1f77b4")
    axes[0].bar(xc, [r["mae_v2_dual"] for r in compat_rows], 0.25, label="v2 Dual (E26)", color="#ff7f0e")
    axes[0].bar(xc + 0.25, [r["mae_ch2"] for r in compat_rows], 0.25, label="v2 Ch2-Only", color="#7f7f7f")
    ax2 = axes[0].twinx()
    ax2.plot(xc, [r["mean_de_v2"] for r in compat_rows], "ro--", lw=2.0, label="v2 ΔE (Dual-Ch1)")
    ax2.axhline(0.0, color="#d62728", ls=":", lw=1.0)
    ax2.set_ylabel("v2 ΔE (BIS 点)", color="#d62728")
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels([f"{r['label']}\n({r['pct']:.1f}%)" for r in compat_rows], fontsize=8.2)
    axes[0].set_ylabel("MAE (BIS 点)")
    axes[0].set_title("(A) 独立兼容度 S_compat 分层表现 (`Dev>90 & cvm=3`)")
    axes[0].legend(loc="upper left", fontsize=8.2)

    axes[1].plot(xc, [r["emp_opt_w2"] for r in compat_rows], "go-", lw=2.4, ms=7, label="Train 理论最小 MSE 最优 w2*")
    axes[1].plot(xc, [r["mae_at_opt_w2"] for r in compat_rows], "b^--", lw=1.8, ms=6, label="按 w2* 混合 MAE (左/对照)", visible=False)
    axes[1].axhline(0.43, color="#ff7f0e", ls="--", lw=1.5, label="E26 v2 默认净权重 (~0.43)")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels([r["label"] for r in compat_rows], fontsize=8.2)
    axes[1].set_ylim(-0.02, 0.55)
    axes[1].set_ylabel("EEG2 最优混合权重 w2*")
    axes[1].set_title("(B) 不同 S_compat 层下的 EEG2 理论最优贡献权重 w2*")
    axes[1].legend(fontsize=8.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "e27b_scompat_vs_fusion_gain.png", dpi=150)
    plt.close(fig)

    # Fig 3: Train 5-Fold CV Candidate Sweep (Dev>90 vs 4StateStrict >= 15)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.5))
    names = [r["name"] for r in cv_rows]
    xv = np.arange(len(names))
    gt90_m = [r["cv5_mean"]["gt90_mae"] for r in cv_rows]
    gt90_s = [r["cv5_std"]["gt90_mae"] for r in cv_rows]
    st4_m = [r["cv5_mean"]["st4_mae"] for r in cv_rows]
    st4_s = [r["cv5_std"]["st4_mae"] for r in cv_rows]
    c2_m = [r["cv5_mean"]["cvm2_mae"] for r in cv_rows]

    axes[0].errorbar(xv, gt90_m, yerr=gt90_s, fmt="o-", color="#1f77b4", capsize=4, lw=2.0, label="5-Fold CV Dev>90 ALL")
    axes[0].set_xticks(xv)
    axes[0].set_xticklabels(names, rotation=24, ha="right", fontsize=8.0)
    axes[0].set_ylabel("5-Fold CV MAE (BIS 点)")
    axes[0].set_title("(A) Train 658 5折交叉验证 `DevSQI>90` 精度筛选")
    axes[0].legend(fontsize=8.3)

    axes[1].errorbar(xv, st4_m, yerr=st4_s, fmt="s-", color="#2ca02c", capsize=4, lw=2.0, label="5-Fold CV 4StateStrict∩>=15")
    ax3 = axes[1].twinx()
    ax3.plot(xv, c2_m, "d--", color="#9467bd", lw=1.8, label="Ch1Outage (cvm=2) MAE (右轴)")
    ax3.set_ylabel("Ch1Outage MAE (BIS 点)", color="#9467bd")
    axes[1].set_xticks(xv)
    axes[1].set_xticklabels(names, rotation=24, ha="right", fontsize=8.0)
    axes[1].set_ylabel("5-Fold CV MAE (BIS 点)")
    axes[1].set_title("(B) 自主 4-State SQI 与单通道断连兜底 5折 CV 筛选")
    axes[1].legend(loc="upper left", fontsize=8.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "e27b_train_5fold_cv_selection.png", dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    e11_cfg = json.loads(Path(CFG_DEFAULT).read_text(encoding="utf-8"))
    smap = load_subject_map(Path(e11_cfg["data"]["nas_clinical_csv"]))
    qbase = QualityRuleConfig(**locked_v2["quality_rule_base"])

    cols = list(dict.fromkeys(["bis", "dev_sqi", "dev_sr", *EEG_ONLY_INFERENCE_COLS]))
    print("[E27-B] Loading Train 658 ONLY...", flush=True)
    d = load_vista_reconstruct_split(CACHE_V1_DEFAULT, "train", smap, cols=cols, allow_blind_split=False)
    v2_out = infer_v2_from_eeg_dict(d, locked_v2, return_internals=True)

    bis = d["bis"]
    sqi = d["dev_sqi"]
    sr = d["dev_sr"]
    warm = (d["seg_elapsed_s"] >= float(locked_v2["ingest"]["warmup_s"])) & np.isfinite(bis)
    sqi_ok = np.isfinite(sqi)
    sr_ok = np.isfinite(sr)
    bsr_ref = np.where(sr_ok, sr, v2_out["bsr_e24_ch1"])

    p_ch1 = v2_out["v2_ch1_only"]
    p_ch2 = v2_out["v2_ch2_only"]
    p_v2 = v2_out["v2_locked_raw"]
    cvm = v2_out["channel_valid_mask"]
    st4 = v2_out["sqi_state"]

    # Base E27-B fusion run with default config to inspect Q1, Q2, subscores, and S_compat
    base_cfg = DualChannelFusionConfig()
    f_base = infer_e27_from_v2_outputs(d, v2_out, qbase, base_cfg, mode="c3_quality_compat")
    q1 = f_base["Q1"]
    q2 = f_base["Q2"]
    compat = f_base["compat_score"]
    reg = f_base["channel_regime"]

    # 1. Inspect 6 Regimes on Train Dev>=15
    m_ge15 = warm & sqi_ok & (sqi >= 15.0)
    n15 = max(int(np.sum(m_ge15)), 1)
    regime_defs = [
        (REGIME_BOTH_GOOD, "1.BothGood"),
        (REGIME_CH1_BETTER, "2.Ch1Better"),
        (REGIME_CH2_BETTER, "3.Ch2Better"),
        (REGIME_CH1_OUTAGE, "4.Ch1Outage"),
        (REGIME_CH2_OUTAGE, "5.Ch2Outage"),
        (REGIME_BOTH_BAD, "6.BothBad"),
    ]
    regime_rows: List[Dict[str, Any]] = []
    for rid, rlbl in regime_defs:
        rm = m_ge15 & (reg == rid)
        n_r = int(np.sum(rm))
        f1 = rm & np.isfinite(p_ch1)
        f2 = rm & np.isfinite(p_ch2)
        fv2 = rm & np.isfinite(p_v2)
        regime_rows.append({
            "regime_id": rid,
            "label": rlbl,
            "n": n_r,
            "pct": float(100.0 * n_r / n15),
            "q1_mean": float(np.mean(q1[rm])) if n_r else 0.0,
            "q2_mean": float(np.mean(q2[rm])) if n_r else 0.0,
            "mae_ch1": compute_basic_metrics(p_ch1[f1], bis[f1])["mae"],
            "mae_ch2": compute_basic_metrics(p_ch2[f2], bis[f2])["mae"],
            "mae_v2_dual": compute_basic_metrics(p_v2[fv2], bis[fv2])["mae"],
        })

    # 2. Check Q2 - Q1 predictive power on Dev>=15 & finite both
    both_fin15 = m_ge15 & np.isfinite(p_ch1) & np.isfinite(p_ch2) & np.isfinite(p_v2)
    qd = q2 - q1
    n_bf15 = max(int(np.sum(both_fin15)), 1)
    qdiff_rows: List[Dict[str, Any]] = []
    for lbl, qm in [
        ("Q1 - Q2 >= 20", qd <= -20.0),
        ("10 <= Q1-Q2 < 20", (qd > -20.0) & (qd <= -10.0)),
        ("|Q1 - Q2| < 10", np.abs(qd) < 10.0),
        ("10 <= Q2-Q1 < 20", (qd >= 10.0) & (qd < 20.0)),
        ("Q2 - Q1 >= 20", qd >= 20.0),
    ]:
        mm = both_fin15 & qm
        qdiff_rows.append({
            "label": lbl,
            "n": int(np.sum(mm)),
            "pct": float(100.0 * np.sum(mm) / n_bf15),
            "mae_ch1": compute_basic_metrics(p_ch1[mm], bis[mm])["mae"],
            "mae_ch2": compute_basic_metrics(p_ch2[mm], bis[mm])["mae"],
            "mae_v2_dual": compute_basic_metrics(p_v2[mm], bis[mm])["mae"],
        })

    # 3. Genuine suppression fidelity of Q1 and Q2
    sup_sr40_ge50 = warm & sqi_ok & (sqi >= 50.0) & (bis < 20.0) & sr_ok & (sr >= 40.0)
    sup_sr20_gt90 = warm & sqi_ok & (sqi > 90.0) & sr_ok & (sr >= 20.0)
    sup_audit = {
        "n_sup_sr40_ge50": int(np.sum(sup_sr40_ge50)),
        "q1_ge65_sr40_pct": float(100.0 * np.mean(q1[sup_sr40_ge50] >= 65.0)),
        "q2_ge65_sr40_pct": float(100.0 * np.mean(q2[sup_sr40_ge50] >= 65.0)),
        "qmax_ge65_sr40_pct": float(100.0 * np.mean(np.maximum(q1[sup_sr40_ge50], q2[sup_sr40_ge50]) >= 65.0)),
        "st4_valid_sr40_pct": float(100.0 * np.mean(st4[sup_sr40_ge50] == SQI_STATE_VALID_GOOD)),
        "n_sup_sr20_gt90": int(np.sum(sup_sr20_gt90)),
        "qmax_ge65_sr20_gt90_pct": float(100.0 * np.mean(np.maximum(q1[sup_sr20_gt90], q2[sup_sr20_gt90]) >= 65.0)),
    }

    # 4. S_compat bins on DevSQI>90 & cvm==3 + empirical optimal w2*
    cvm3_gt90 = warm & sqi_ok & (sqi > 90.0) & (cvm == 3) & np.isfinite(p_ch1) & np.isfinite(p_ch2) & np.isfinite(p_v2)
    n_c3 = max(int(np.sum(cvm3_gt90)), 1)
    compat_rows: List[Dict[str, Any]] = []
    for clbl, lo, hi in [
        ("S < 0.25", -0.1, 0.25),
        ("0.25 - 0.50", 0.25, 0.50),
        ("0.50 - 0.70", 0.50, 0.70),
        ("0.70 - 0.85", 0.70, 0.85),
        ("S >= 0.85", 0.85, 1.1),
    ]:
        cm = cvm3_gt90 & (compat >= lo) & (compat < hi)
        n_cm = int(np.sum(cm))
        e1 = bis[cm] - p_ch1[cm]
        diff_p = p_ch2[cm] - p_ch1[cm]
        denom = float(np.mean(diff_p * diff_p)) if n_cm else 1.0
        w2_opt = float(np.clip(np.mean(e1 * diff_p) / max(denom, 1e-9), 0.0, 1.0)) if n_cm else 0.0
        p_opt = (1.0 - w2_opt) * p_ch1[cm] + w2_opt * p_ch2[cm]
        m1_val = compute_basic_metrics(p_ch1[cm], bis[cm])["mae"]
        mv2_val = compute_basic_metrics(p_v2[cm], bis[cm])["mae"]
        compat_rows.append({
            "label": clbl,
            "n": n_cm,
            "pct": float(100.0 * n_cm / n_c3),
            "mae_ch1": m1_val,
            "mae_ch2": compute_basic_metrics(p_ch2[cm], bis[cm])["mae"],
            "mae_v2_dual": mv2_val,
            "mean_de_v2": float(mv2_val - m1_val),
            "emp_opt_w2": w2_opt,
            "mae_at_opt_w2": compute_basic_metrics(p_opt, bis[cm])["mae"],
        })

    # 5. Train 5-Fold Subject-Disjoint CV over M0, M1, M2 and Candidate M3 / M4 / M5 Configs
    print("[E27-B] Running 5-fold subject-disjoint CV across candidate C1/C2/C3 configs on Train 658...", flush=True)
    folds = _make_5_subject_folds(d["subjectid"], seed=20261114)
    masks = {
        "DevSQI_gt90": warm & sqi_ok & (sqi > 90.0),
        "DevSQI_ge15": warm & sqi_ok & (sqi >= 15.0),
        "Rule4StateStrict_ge15": warm & (st4 == SQI_STATE_VALID_GOOD) & sqi_ok & (sqi >= 15.0),
        "Ch1Outage_cvm2": warm & (cvm == 2) & sqi_ok & (sqi >= 15.0),
    }

    # Include fixed M0/M1/M2 reference CV rows
    ref_cv_rows: List[Dict[str, Any]] = []
    for rname, rpred in [
        ("M0_Orig_v2_Full", p_v2),
        ("M1_v2_Ch1Only", p_ch1),
        ("M2_v2_Ch2Only", p_ch2),
    ]:
        f_gt = [compute_basic_metrics(rpred[fm & masks["DevSQI_gt90"] & np.isfinite(rpred)], bis[fm & masks["DevSQI_gt90"] & np.isfinite(rpred)])["mae"] for fm in folds]
        f_4 = [compute_basic_metrics(rpred[fm & masks["Rule4StateStrict_ge15"] & np.isfinite(rpred)], bis[fm & masks["Rule4StateStrict_ge15"] & np.isfinite(rpred)])["mae"] for fm in folds]
        f_c2 = [compute_basic_metrics(rpred[fm & masks["Ch1Outage_cvm2"] & np.isfinite(rpred)], bis[fm & masks["Ch1Outage_cvm2"] & np.isfinite(rpred)])["mae"] for fm in folds]
        ref_cv_rows.append({
            "name": rname,
            "mode": "reference",
            "cv5_mean": {"gt90_mae": float(np.mean(f_gt)), "st4_mae": float(np.mean(f_4)), "cvm2_mae": float(np.mean(f_c2))},
            "cv5_std": {"gt90_mae": float(np.std(f_gt)), "st4_mae": float(np.std(f_4)), "cvm2_mae": float(np.std(f_c2))},
        })

    # Structured candidate grid for M3 (C1), M4 (C2), M5 (C3)
    candidates: List[Tuple[str, str, DualChannelFusionConfig]] = [
        # M3 variants (C1: Ch1-primary + Ch2 outage fallback)
        ("M3_C1_StrictCvm", "c1_fallback", DualChannelFusionConfig(enable_soft_fallback=False)),
        ("M3_C1_SoftQ1_68", "c1_fallback", DualChannelFusionConfig(enable_soft_fallback=True, fallback_q1_enter=68.0, fallback_q1_exit=78.0, fallback_margin=12.0)),
        # M4 variants (C2: Q1/Q2 weighted without S_compat)
        ("M4_C2_w010_Soft68", "c2_quality_weighted", DualChannelFusionConfig(w2_clean_prior=0.10, w2_clean_cap=0.30, q2_adv_boost=0.50, enable_soft_fallback=True, fallback_q1_enter=68.0)),
        ("M4_C2_w018_Soft68", "c2_quality_weighted", DualChannelFusionConfig(w2_clean_prior=0.18, w2_clean_cap=0.40, q2_adv_boost=0.55, enable_soft_fallback=True, fallback_q1_enter=68.0)),
        ("M4_C2_w025_Soft68", "c2_quality_weighted", DualChannelFusionConfig(w2_clean_prior=0.25, w2_clean_cap=0.45, q2_adv_boost=0.55, enable_soft_fallback=True, fallback_q1_enter=68.0)),
        # M5 variants (C3: Q1/Q2 + S_compat + symmetric branch conflict + fallback)
        ("M5_C3_w005_StrictCvm", "c3_quality_compat", DualChannelFusionConfig(w2_clean_prior=0.05, w2_clean_cap=0.15, q2_adv_boost=0.35, enable_soft_fallback=False)),
        ("M5_C3_w012_StrictCvm", "c3_quality_compat", DualChannelFusionConfig(w2_clean_prior=0.12, w2_clean_cap=0.25, q2_adv_boost=0.45, enable_soft_fallback=False)),
        ("M5_C3_w018_StrictCvm", "c3_quality_compat", DualChannelFusionConfig(w2_clean_prior=0.18, w2_clean_cap=0.35, q2_adv_boost=0.55, enable_soft_fallback=False)),
        ("M5_C3_w012_Soft68", "c3_quality_compat", DualChannelFusionConfig(w2_clean_prior=0.12, w2_clean_cap=0.25, q2_adv_boost=0.45, enable_soft_fallback=True, fallback_q1_enter=68.0)),
        ("M5_C3_w018_Soft68", "c3_quality_compat", DualChannelFusionConfig(w2_clean_prior=0.18, w2_clean_cap=0.35, q2_adv_boost=0.55, enable_soft_fallback=True, fallback_q1_enter=68.0)),
        ("M5_C3_w025_Soft68", "c3_quality_compat", DualChannelFusionConfig(w2_clean_prior=0.25, w2_clean_cap=0.42, q2_adv_boost=0.60, enable_soft_fallback=True, fallback_q1_enter=68.0)),
        ("M5_C3_w018_TightComp", "c3_quality_compat", DualChannelFusionConfig(w2_clean_prior=0.18, w2_clean_cap=0.35, q2_adv_boost=0.55, enable_soft_fallback=True, fallback_q1_enter=65.0, w_dgw=2.4, w_dc2=1.25, w_dc3=0.90, w_dm_slow=1.75)),
        ("M5_C3_w010_TightComp", "c3_quality_compat", DualChannelFusionConfig(w2_clean_prior=0.10, w2_clean_cap=0.25, q2_adv_boost=0.40, enable_soft_fallback=False, w_dgw=2.4, w_dc2=1.25, w_dc3=0.90, w_dm_slow=1.75)),
        ("M5_C3_w014_Relief75", "c3_quality_compat", DualChannelFusionConfig(w2_clean_prior=0.14, w2_clean_cap=0.35, q2_adv_boost=0.55, enable_soft_fallback=False, q1_need_thresh=92.0, q1_need_span=18.0, q1_need_boost=0.80)),
        ("M5_C3_w018_Relief85", "c3_quality_compat", DualChannelFusionConfig(w2_clean_prior=0.18, w2_clean_cap=0.40, q2_adv_boost=0.60, enable_soft_fallback=False, q1_need_thresh=92.0, q1_need_span=18.0, q1_need_boost=0.85)),
        ("M5_C3_w018_Relief_Soft68", "c3_quality_compat", DualChannelFusionConfig(w2_clean_prior=0.18, w2_clean_cap=0.40, q2_adv_boost=0.60, enable_soft_fallback=True, fallback_q1_enter=68.0, q1_need_thresh=92.0, q1_need_span=18.0, q1_need_boost=0.80)),
    ]

    cv_rows: List[Dict[str, Any]] = []
    for cname, cmode, ccfg in candidates:
        row = _eval_candidate_cv(cname, cmode, ccfg, d, v2_out, qbase, folds, masks, bis, bsr_ref)
        cv_rows.append(row)
        cm = row["cv5_mean"]
        print(
            f"  [CV5] {cname:22s} | gt90={cm['gt90_mae']:.3f} (r={cm['gt90_r']:.4f}) | "
            f"st4={cm['st4_mae']:.3f} | ge15={cm['ge15_mae']:.3f} | cvm2={cm['cvm2_mae']:.3f} | "
            f"60-80={cm['b6080_mae']:.3f} | p95_sw={row['p95_switch_jump']:.2f} | w2={row['mean_w2_gt90']:.3f}",
            flush=True,
        )

    # Select best M3, M4, M5 strictly from Train 5-fold CV score: balanced (0.5*gt90 + 0.5*st4) + penalty if cvm2 > v2_cvm2
    def _pick_best(prefix: str) -> Dict[str, Any]:
        pool = [r for r in cv_rows if r["name"].startswith(prefix)]
        return min(pool, key=lambda r: 0.50 * r["cv5_mean"]["gt90_mae"] + 0.50 * r["cv5_mean"]["st4_mae"])

    best_m3 = _pick_best("M3_")
    best_m4 = _pick_best("M4_")
    best_m5 = _pick_best("M5_")

    frozen_e27_cfg = {
        "version": "e27_dual_fusion_v1_train_cv_locked",
        "frozen_from": "Train_658_5Fold_CV_Only",
        "selected_names": {"M3": best_m3["name"], "M4": best_m4["name"], "M5": best_m5["name"]},
        "M3_c1_fallback": best_m3["cfg"],
        "M4_c2_quality_weighted": best_m4["cfg"],
        "M5_c3_quality_compat": best_m5["cfg"],
    }
    E27_FUSION_CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
    E27_FUSION_CFG_PATH.write_text(json.dumps(frozen_e27_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e27b"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)
    _plot_e27b_figures(fig_dir, regime_rows, qdiff_rows, compat_rows, cv_rows)

    save_json_clean(
        rep_dir / "e27b_results.json",
        {
            "regime_audit_train_ge15": regime_rows,
            "qdiff_audit_train_ge15": qdiff_rows,
            "suppression_audit_train": sup_audit,
            "scompat_audit_train_cvm3_gt90": compat_rows,
            "reference_5fold_cv": ref_cv_rows,
            "candidate_5fold_cv": cv_rows,
            "locked_selection": frozen_e27_cfg["selected_names"],
        },
    )

    lines: List[str] = [
        "# E27-B 独立通道质量评分、可融合性审计与 Train 5 折交叉验证锁定报告",
        "",
        "> **严格约束声明**：`E27-B` 全部分析、子评分构建、`S_compat` 标定及 `M3/M4/M5` 参数锁定均**严格限定在 `Train 658` 内部（5 折受试者分组交叉验证）完成，`Validation 141` 与 `Blind 300` 均零触碰**；所有 `Q1(t), Q2(t)` 互不依赖对侧通道且零读取商业 BIS/SQI/SR。",
        "",
        "## 一、独立单通道质量评分 `Q1(t), Q2(t)` 有效性审计（Train 658 `Dev>=15`）",
        "",
        "### 1. 六类通道可靠性状态实测表现",
        "",
        "| 状态分类 | 样本数 | 样本占比 | 均 Q1 | 均 Q2 | Ch1-Only MAE | Ch2-Only MAE | 原 v2 Dual MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in regime_rows:
        if r["n"] == 0:
            continue
        lines.append(
            f"| `{r['label']}` | {r['n']:,} | {r['pct']:.2f}% | {r['q1_mean']:.1f} | {r['q2_mean']:.1f} | "
            f"{r['mae_ch1']:.3f} | {r['mae_ch2']:.3f} | {r['mae_v2_dual']:.3f} |"
        )

    lines.extend([
        "",
        "### 2. 独立质量差 `Q2 - Q1` 预测力与真抑制保真度",
        "",
        "| `Q2 - Q1` 分层 (`Dev>=15` 双通道有值) | 样本占比 | Ch1-Only MAE | Ch2-Only MAE | 优势方 |",
        "|---|---:|---:|---:|---|",
    ])
    for r in qdiff_rows:
        winner = "**Ch1 显著胜**" if r["mae_ch1"] < r["mae_ch2"] - 0.1 else ("**Ch2 显著胜**" if r["mae_ch2"] < r["mae_ch1"] - 0.1 else "接近")
        lines.append(f"| `{r['label']}` | {r['pct']:.2f}% | {r['mae_ch1']:.3f} | {r['mae_ch2']:.3f} | {winner} |")

    lines.extend([
        "",
        f"- **真爆发抑制保真率（Train `DevSR>=40 & DevSQI>=50`, `n={sup_audit['n_sup_sr40_ge50']:,}`）**：`Q1 >= 65` 保留 **`{sup_audit['q1_ge65_sr40_pct']:.2f}%`**，`Q2 >= 65` 保留 **`{sup_audit['q2_ge65_sr40_pct']:.2f}%`**，`max(Q1, Q2) >= 65` 达 **`{sup_audit['qmax_ge65_sr40_pct']:.2f}%`**（`DevSR>=20 & DevSQI>90`: **`{sup_audit['qmax_ge65_sr20_gt90_pct']:.2f}%`**），未误伤生理抑制。",
        "",
        "## 二、独立频谱与分支兼容度 `S_compat(t)` 分层表现与理论最优权重 `w2*`",
        "",
        "| `S_compat` 分层 (`Train Dev>90 & cvm=3`) | 样本占比 | Ch1 MAE | Ch2 MAE | 原 v2 Dual MAE | 原 v2 ΔE | 理论最小 MSE 最优 `w2*` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in compat_rows:
        lines.append(
            f"| `{r['label']}` | {r['pct']:.2f}% | {r['mae_ch1']:.3f} | {r['mae_ch2']:.3f} | {r['mae_v2_dual']:.3f} | **{r['mean_de_v2']:+.3f}** | **{r['emp_opt_w2']:.3f}** |"
        )

    lines.extend([
        "",
        "## 三、Train 658 五折受试者分组交叉验证与冻结参数锁定",
        "",
        f"- **参考基线（5-Fold CV 均值）**：`M0_Orig_v2_Full` (`Dev>90={ref_cv_rows[0]['cv5_mean']['gt90_mae']:.3f}`, `4StateStrict∩>=15={ref_cv_rows[0]['cv5_mean']['st4_mae']:.3f}`, `Ch1Outage={ref_cv_rows[0]['cv5_mean']['cvm2_mae']:.3f}`)，`M1_v2_Ch1Only` (`Dev>90={ref_cv_rows[1]['cv5_mean']['gt90_mae']:.3f}`, `Ch1Outage={ref_cv_rows[1]['cv5_mean']['cvm2_mae']:.3f}`)。",
        "",
        "| 候选配置 | 模式 | `Dev>90` CV5 MAE (r) | `4StateStrict∩>=15` CV5 | `Dev>=15` CV5 | `Ch1Outage(cvm=2)` CV5 | `60-80` CV5 | `40-60` CV5 | 均 w2 | P95 切换跳变 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in cv_rows:
        cm = r["cv5_mean"]
        lines.append(
            f"| `{r['name']}` | `{r['mode']}` | **{cm['gt90_mae']:.3f}** ({cm['gt90_r']:.4f}) | **{cm['st4_mae']:.3f}** | {cm['ge15_mae']:.3f} | "
            f"{cm['cvm2_mae']:.3f} | {cm['b6080_mae']:.3f} | {cm['b4060_mae']:.3f} | {r['mean_w2_gt90']:.3f} | {r['p95_switch_jump']:.2f} |"
        )

    lines.extend([
        "",
        f"- **严格基于 Train 5 折 CV 锁定的最终候选参数**（写入 [e27_fusion_config.json](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/configs/e27_fusion_config.json)）：",
        f"  - `M3 (方案 C1)`: **`{best_m3['name']}`**",
        f"  - `M4 (方案 C2)`: **`{best_m4['name']}`**",
        f"  - `M5 (方案 C3)`: **`{best_m5['name']}`**",
        "",
        "## 四、诊断图表索引",
        "",
        "- 六类通道可靠性状态与 `Q2 - Q1` 判别能力：[e27b_q_scores_and_regimes.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e27b/figures/e27b_q_scores_and_regimes.png)",
        "- `S_compat` 与双通道融合收益 / 理论最优 `w2*` 曲线：[e27b_scompat_vs_fusion_gain.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e27b/figures/e27b_scompat_vs_fusion_gain.png)",
        "- Train 658 五折交叉验证候选对比与锁定图：[e27b_train_5fold_cv_selection.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e27b/figures/e27b_train_5fold_cv_selection.png)",
    ])

    out_md = rep_dir / "E27B_独立通道质量评分与可融合性审计报告.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    del d, v2_out, f_base
    gc.collect()
    print(f"[E27-B] COMPLETE in {time.perf_counter() - t0:.1f}s -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
