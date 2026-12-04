"""E14: Interpretable White-Box OpenIBIS Structural Upgrade & Bounded Train Calibration.

Strictly traditional, deterministic physiology & DSP (ZERO neural nets / GBDT):
  Progressive validation ablation (Train 658 fit -> Validation 141 untouched eval):
    E14-0: Orig + OpenBSR + FSM + OpenBSRMap (Level A baseline, Ch1)
    E14-1: + Burst-Aware C2 Compensation & Non-Deadzone Nonlinear BSR (Level C)
    E14-2: + Observable 47-63 Hz EMG Spillover Deconvolution (Level B/C)
    E14-3: + Bounded Smooth Sed/Gen Curve Calibration & Soft Gate (Level C, Ch1)
    E14-4: + Dual-Channel Quality Consensus with Ch2 Spectral Offset Equalization (E17)
    E14-5: + Pure Causal Output EMA (tau=3.0s, delay=0s, E15) [Final E14 Pipeline]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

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
    load_train_and_val,
    save_json_clean,
    setup_mpl,
)
from bis_reconstruction.core.io_loader import unpack_flag
from bis_reconstruction.core.metrics import compute_basic_metrics
from bis_reconstruction.core.mixer_e14 import E14CalibConstants, e14_mixer
from bis_reconstruction.core.mixer_experimental import mixer_counterfactual
from bis_reconstruction.core.mixer_original import mixer_connor_original
from bis_reconstruction.core.openbsr import run_openbsr_state_machine
from bis_reconstruction.core.output_timing import causal_ema, causal_shift_epochs

E14_COLS = [
    "bis", "dev_sqi", "dev_sr", "dev_emg",
    "c1_ob_ch1", "c2_ob_ch1", "c3_ob_ch1", "openbsr_ch1", "valid_psd_cnt_ob_ch1", "pow_47_63_db_ch1",
    "c1_ob_ch2", "c2_ob_ch2", "c3_ob_ch2", "openbsr_ch2", "valid_psd_cnt_ob_ch2", "pow_47_63_db_ch2",
    "std_2s_ch1", "ptp_2s_ch1", "raw_dc_abs_ch1", "absdiff_p99_ch1", "repeat_frac_ch1",
    "kurtosis_ch1", "hf_47_63_frac_ch1", "line50_60_frac_ch1", "lf_05_3_frac_ch1", "spec_ent_05_47_ch1",
    "std_2s_ch2", "ptp_2s_ch2", "raw_dc_abs_ch2", "absdiff_p99_ch2", "repeat_frac_ch2",
    "kurtosis_ch2", "hf_47_63_frac_ch2", "line50_60_frac_ch2", "lf_05_3_frac_ch2", "spec_ent_05_47_ch2",
    "ch1_ch2_corr_2s",
]


def _fit_e14_constants_on_train(tr: Dict[str, np.ndarray], quality_cfg: QualityRuleConfig) -> E14CalibConstants:
    """Fit bounded 16 white-box curve/artifact parameters + Ch2 offsets strictly on Train (658)."""
    ob1 = unpack_flag(tr["flags"], tr["flag_bits"]["openbsr_map_ch1"])
    iq1 = compute_instant_channel_quality(tr, "ch1", quality_cfg)
    f1 = run_openbsr_state_machine(
        tr["caseid"], tr["seg"], ob1, tr["openbsr_ch1"], tr["valid_psd_cnt_ob_ch1"],
        tr["c1_ob_ch1"], tr["c2_ob_ch1"], tr["c3_ob_ch1"], invalid_bsr_mask=iq1["hard_bad"],
    )

    m_sq = (
        (tr["seg_elapsed_s"] >= 120.0)
        & np.isfinite(tr["bis"])
        & (tr["dev_sqi"] > 90.0)
        & np.isfinite(f1["C1_held"])
        & np.isfinite(f1["C2_held"])
        & np.isfinite(f1["C3_held"])
        & np.isfinite(f1["bsr_clean"])
        & np.isfinite(tr["pow_47_63_db_ch1"])
    )
    # Also compute Ch2 -> Ch1 spectral offset strictly on Train SQI>90
    m_ch2 = (
        m_sq
        & np.isfinite(tr["c1_ob_ch1"]) & np.isfinite(tr["c2_ob_ch1"]) & np.isfinite(tr["c3_ob_ch1"])
        & np.isfinite(tr["c1_ob_ch2"]) & np.isfinite(tr["c2_ob_ch2"]) & np.isfinite(tr["c3_ob_ch2"])
    )
    dc1 = float(np.median(tr["c1_ob_ch2"][m_ch2] - tr["c1_ob_ch1"][m_ch2]))
    dc2 = float(np.median(tr["c2_ob_ch2"][m_ch2] - tr["c2_ob_ch1"][m_ch2]))
    dc3 = float(np.median(tr["c3_ob_ch2"][m_ch2] - tr["c3_ob_ch1"][m_ch2]))
    assert np.isfinite(dc1) and np.isfinite(dc2) and np.isfinite(dc3)

    idx = np.flatnonzero(m_sq)[::4]
    yi = tr["bis"][idx].astype(np.float64)
    c1i = f1["C1_held"][idx].astype(np.float64)
    c2i = f1["C2_held"][idx].astype(np.float64)
    c3i = f1["C3_held"][idx].astype(np.float64)
    bsri = f1["bsr_clean"][idx].astype(np.float64)
    p47i = tr["pow_47_63_db_ch1"][idx].astype(np.float64)

    # Stratum-balanced physical weights preventing high-prevalence 40-60 from distorting 60-80/80+ or 20-40(>0)
    wt = np.ones_like(yi)
    wt[yi < 20.0] = 3.0
    wt[(yi >= 20.0) & (yi < 40.0) & (bsri > 0.0)] = 2.5
    wt[(yi >= 60.0) & (yi < 80.0)] = 4.0
    wt[yi >= 80.0] = 4.0

    base_cfg = E14CalibConstants(ch2_dc1=dc1, ch2_dc2=dc2, ch2_dc3=dc3, ema_tau_sec=3.0)
    p0 = np.array([
        94.0, 38.0, -13.5, 4.8,
        -20.0, 42.2, 58.0, -23.5, 3.2,
        0.30, 0.10, -8.0,
        5.5, 1.5, 1.4, 0.56,
    ], dtype=np.float64)
    lo = np.array([
        86.0, 32.0, -19.0, 2.5,
        -40.0, 36.0, 42.0, -28.0, 2.0,
        0.0, 0.0, -10.0,
        0.0, 0.5, 0.8, 0.45,
    ], dtype=np.float64)
    hi = np.array([
        102.0, 52.0, -10.0, 8.0,
        0.0, 47.0, 85.0, -17.0, 8.0,
        0.8, 0.8, -2.0,
        8.0, 25.0, 6.0, 0.62,
    ], dtype=np.float64)

    def _resid(vec: np.ndarray) -> np.ndarray:
        c = E14CalibConstants.from_vector(vec, base=base_cfg)
        pred = e14_mixer(c1i, c2i, c3i, bsri, p47i, c)["final"]
        return wt * (pred - yi)

    fit_res = least_squares(_resid, p0, bounds=(lo, hi), loss="soft_l1", f_scale=4.0, max_nfev=160)
    fitted = E14CalibConstants.from_vector(fit_res.x, base=base_cfg)
    print(f"[E14 Train Fit] nfev={fit_res.nfev} success={fit_res.success} cost={fit_res.cost:.2f}", flush=True)
    return fitted


def _build_ablation_predictions(
    d: Dict[str, np.ndarray],
    cfg_e14: E14CalibConstants,
    qcfg: QualityRuleConfig,
) -> Dict[str, np.ndarray]:
    """Generate the clean E14-0 .. E14-5 progressive pipeline predictions + rule gates."""
    ob1 = unpack_flag(d["flags"], d["flag_bits"]["openbsr_map_ch1"])
    ob2 = unpack_flag(d["flags"], d["flag_bits"]["openbsr_map_ch2"])

    iq1 = compute_instant_channel_quality(d, "ch1", qcfg)
    iq2 = compute_instant_channel_quality(d, "ch2", qcfg)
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
    p47_1 = d["pow_47_63_db_ch1"]

    # Aligned Ch2 features
    c1_2 = f2["C1_held"] - cfg_e14.ch2_dc1
    c2_2 = f2["C2_held"] - cfg_e14.ch2_dc2
    c3_2 = f2["C3_held"] - cfg_e14.ch2_dc3
    bsr_2 = f2["bsr_clean"]
    p47_2 = d["pow_47_63_db_ch2"]

    # Progressive Ch1 ladder
    e14_0 = e14_mixer(c1_1, c2_1, c3_1, bsr_1, p47_1, cfg_e14,
                      use_emg_deconv=False, use_bsr_comp_nl=False, use_calibrated_curves=False, use_soft_gate=False)["final"]
    e14_1 = e14_mixer(c1_1, c2_1, c3_1, bsr_1, p47_1, cfg_e14,
                      use_emg_deconv=False, use_bsr_comp_nl=True, use_calibrated_curves=False, use_soft_gate=False)["final"]
    e14_2 = e14_mixer(c1_1, c2_1, c3_1, bsr_1, p47_1, cfg_e14,
                      use_emg_deconv=True, use_bsr_comp_nl=True, use_calibrated_curves=False, use_soft_gate=False)["final"]
    e14_3_ch1 = e14_mixer(c1_1, c2_1, c3_1, bsr_1, p47_1, cfg_e14,
                          use_emg_deconv=True, use_bsr_comp_nl=True, use_calibrated_curves=True, use_soft_gate=True)["final"]
    e14_3_ch2 = e14_mixer(c1_2, c2_2, c3_2, bsr_2, p47_2, cfg_e14,
                          use_emg_deconv=True, use_bsr_comp_nl=True, use_calibrated_curves=True, use_soft_gate=True)["final"]

    # Historical E6+E9 baseline for direct comparison
    legacy_cf = mixer_counterfactual(c1_1, c2_1, c3_1, bsr_1, bsr_1, "calib_e6_3", "orig", "openbsr_e9_k1")["final"]

    # E14-4: Dual-channel quality-weighted output consensus (aligned Ch2)
    w1 = np.where(iq1["hard_bad"] | (~np.isfinite(e14_3_ch1)), 0.0, (1.15 * np.maximum(q1_s, 1.0)) ** 2)
    w2 = np.where(iq2["hard_bad"] | (~np.isfinite(e14_3_ch2)), 0.0, np.maximum(q2_s, 1.0) ** 2)
    w_sum = w1 + w2
    e14_4 = np.where(w_sum > 0, (w1 * np.nan_to_num(e14_3_ch1) + w2 * np.nan_to_num(e14_3_ch2)) / np.maximum(w_sum, 1e-12), e14_3_ch1)

    # E14-5: Pure causal EMA output smoothing (from E15, tau=3.0s)
    e14_5 = causal_ema(e14_4, d["caseid"], d["seg"], tau_sec=cfg_e14.ema_tau_sec)
    e14_5_ch1 = causal_ema(e14_3_ch1, d["caseid"], d["seg"], tau_sec=cfg_e14.ema_tau_sec)

    # Self-contained pure physical Rule-SQI masks
    s1_bal = compute_deterministic_sqi(d, "ch1", QualityRuleConfig(gate_enter=70.0, gate_exit=60.0, use_dual_corr=True))
    s2_bal = compute_deterministic_sqi(d, "ch2", QualityRuleConfig(gate_enter=70.0, gate_exit=60.0, use_dual_corr=True))
    ch_bal = select_dual_channel_with_hysteresis(s1_bal["sqi"], s2_bal["sqi"], s1_bal["hard_bad"], s2_bal["hard_bad"], d["caseid"], d["seg"])
    gate_2ch_bal = np.where(ch_bal == 2, s2_bal["gate"], s1_bal["gate"])

    s1_hi = compute_deterministic_sqi(d, "ch1", QualityRuleConfig(gate_enter=90.0, gate_exit=82.0, use_dual_corr=True))
    s2_hi = compute_deterministic_sqi(d, "ch2", QualityRuleConfig(gate_enter=90.0, gate_exit=82.0, use_dual_corr=True))
    ch_hi = select_dual_channel_with_hysteresis(s1_hi["sqi"], s2_hi["sqi"], s1_hi["hard_bad"], s2_hi["hard_bad"], d["caseid"], d["seg"])
    gate_2ch_hi = np.where(ch_hi == 2, s2_hi["gate"], s1_hi["gate"])

    return {
        "E14_0_Orig": e14_0,
        "E14_1_BSR_NL": e14_1,
        "E14_2_EMG_Deconv": e14_2,
        "E14_3_CalibCurves": e14_3_ch1,
        "E14_4_DualAligned": e14_4,
        "E14_5_Final": e14_5,
        "E14_5_Ch1Only": e14_5_ch1,
        "Legacy_CF_BA": legacy_cf,
        "gate_1ch_bal": s1_bal["gate"],
        "gate_2ch_bal": gate_2ch_bal,
        "gate_2ch_hi": gate_2ch_hi,
        "bsr1": bsr_1,
    }


def _plot_e14_figures(
    fig_dir: Path,
    va_sqi90: Dict,
    emg_strata: List[Dict],
    cfg_e14: E14CalibConstants,
) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Progressive ablation across depth bands
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    stages = ["E14_0_Orig", "E14_1_BSR_NL", "E14_2_EMG_Deconv", "E14_3_CalibCurves", "E14_4_DualAligned", "E14_5_Final"]
    slbl = ["0:原版OpenBSR", "1:+BSR补偿非线性", "2:+47-63Hz肌电", "3:+Sed/Gen校准", "4:+双通道对齐共识", "5:+因果EMA3s"]
    all_mae = [va_sqi90[k]["pooled_all"]["mae"] for k in stages]
    all_r = [va_sqi90[k]["pooled_all"]["pearson"] for k in stages]
    colors = ["#6c757d", "#17becf", "#9467bd", "#ff7f0e", "#1f77b4", "#2ca02c"]
    bars = axes[0].bar(range(len(stages)), all_mae, color=colors, width=0.6)
    for b, m_val, r_val in zip(bars, all_mae, all_r):
        axes[0].text(b.get_x() + b.get_width() / 2, m_val + 0.08, f"{m_val:.3f}\nr={r_val:.3f}", ha="center", va="bottom", fontsize=7.8)
    axes[0].set_xticks(range(len(stages)))
    axes[0].set_xticklabels(slbl, rotation=20, ha="right", fontsize=8.2)
    axes[0].set_ylabel("Validation MAE (SQI > 90)")
    axes[0].set_ylim(0, max(all_mae) * 1.18)
    axes[0].set_title("E14 纯传统白盒结构逐级消融进展 (141 例 Val)")

    strata_k = ["BIS_0_20", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_80_100"]
    st_lbl = ["0-20", "20-40\n(BSR=0)", "20-40\n(BSR>0)", "40-60", "60-80", "80-100"]
    x = np.arange(len(strata_k))
    w = 0.25
    for idx, (mkey, mlbl, col) in enumerate([
        ("E14_0_Orig", "E14-0 原版OpenBSR", "#6c757d"),
        ("Legacy_CF_BA", "历史最佳 CF_BA (E6+E9)", "#ff7f0e"),
        ("E14_5_Final", "E14-5 最终白盒方案", "#2ca02c"),
    ]):
        vals = [va_sqi90[mkey]["strata"][sk]["mae"] for sk in strata_k]
        axes[1].bar(x + (idx - 1) * w, vals, width=w, color=col, label=mlbl, alpha=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(st_lbl, fontsize=8.5)
    axes[1].set_ylabel("分层 MAE (BIS 点)")
    axes[1].set_title("各麻醉深度与爆发抑制分段误差对比 (Val SQI > 90)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(fig_dir / "e14_ablation_and_strata.png")
    plt.close(fig)

    # Fig 2: EMG Audit & Interpretable Sed/Gen Curve Shift
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    ebins = [r["emg_bin"] for r in emg_strata]
    axes[0].plot(ebins, [r["orig_mae"] for r in emg_strata], "o-", lw=2, color="#6c757d", label="E14-0 原版 MAE")
    axes[0].plot(ebins, [r["e14_mae"] for r in emg_strata], "s-", lw=2.2, color="#2ca02c", label="E14-5 最终 MAE")
    axes[0].plot(ebins, [abs(r["orig_bias"]) for r in emg_strata], "o--", lw=1.6, color="#d62728", alpha=0.8, label="原版 |Bias|")
    axes[0].plot(ebins, [abs(r["e14_bias"]) for r in emg_strata], "s--", lw=1.6, color="#1f77b4", alpha=0.8, label="E14-5 |Bias|")
    axes[0].set_xlabel("商业 BIS/EMG 分层区间 (Val BIS 40-80, BSR=0)")
    axes[0].set_ylabel("MAE / |Bias| (BIS 点)")
    axes[0].set_title("47-63 Hz 可观测肌电消卷积对强 EMG 污染的抑制")
    axes[0].legend(fontsize=8)

    c2_grid = np.linspace(-42.0, -16.0, 200)
    g_orig = mixer_connor_original(np.full_like(c2_grid, -20.0), c2_grid, np.full_like(c2_grid, 8.0), np.zeros_like(c2_grid))["general"]
    g_e14 = e14_mixer(np.full_like(c2_grid, -20.0), c2_grid, np.full_like(c2_grid, 8.0), np.zeros_like(c2_grid), None, cfg_e14)["general"]
    axes[1].plot(c2_grid, g_orig, "--", lw=2, color="#6c757d", label="Connor 2022 原版 General(C2)")
    axes[1].plot(c2_grid, g_e14, "-", lw=2.4, color="#2ca02c", label="E14 C^0 连续校准 General(C2)")
    axes[1].axvline(-30.0, color="#d62728", ls=":", lw=1.2, label="分段界限 C2=-30 dB")
    axes[1].set_xlabel("高频浓度特征 C2 (dB)")
    axes[1].set_ylabel("GeneralScore 输出")
    axes[1].set_title("C2 -> General(C2) 白盒单调连续映射对比")
    axes[1].legend(fontsize=8.2)
    plt.tight_layout()
    fig.savefig(fig_dir / "e14_emg_and_curves.png")
    plt.close(fig)


def main() -> None:
    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e14"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = ROOT / "bis_reconstruction" / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    tr, va, _ = load_train_and_val(cols=E14_COLS)
    qcfg = QualityRuleConfig()
    cfg_e14 = _fit_e14_constants_on_train(tr, qcfg)

    va_out = _build_ablation_predictions(va, cfg_e14, qcfg)
    model_keys = [
        "E14_0_Orig", "E14_1_BSR_NL", "E14_2_EMG_Deconv",
        "E14_3_CalibCurves", "E14_4_DualAligned", "E14_5_Final", "E14_5_Ch1Only", "Legacy_CF_BA",
    ]
    preds_va = {k: va_out[k] for k in model_keys}

    m_va_warm = (va["seg_elapsed_s"] >= 120.0) & np.isfinite(va["bis"])
    m_va_sqi90 = m_va_warm & (va["dev_sqi"] > 90.0)
    m_va_r1ch = m_va_warm & va_out["gate_1ch_bal"]
    m_va_r2bal = m_va_warm & va_out["gate_2ch_bal"]
    m_va_r2hi = m_va_warm & va_out["gate_2ch_hi"]

    bsr_ref = np.where(np.isfinite(va["dev_sr"]), va["dev_sr"], va_out["bsr1"])
    va_sqi90 = eval_models_across_strata(preds_va, va["bis"], bsr_ref, va["subjectid"], m_va_sqi90)
    va_all = eval_models_across_strata(preds_va, va["bis"], bsr_ref, va["subjectid"], m_va_warm)
    va_r1ch = eval_models_across_strata(preds_va, va["bis"], bsr_ref, va["subjectid"], m_va_r1ch)
    va_r2bal = eval_models_across_strata(preds_va, va["bis"], bsr_ref, va["subjectid"], m_va_r2bal)
    va_r2hi = eval_models_across_strata(preds_va, va["bis"], bsr_ref, va["subjectid"], m_va_r2hi)

    # Dynamic phases on Val SQI>90
    d30 = causal_shift_epochs(va["bis"], va["caseid"], va["seg"], -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(va["bis"], va["caseid"], va["seg"], 30)
    slope_ok = np.isfinite(d30)
    dyn_phases = {
        "STEADY": m_va_sqi90 & slope_ok & (np.abs(d30) <= 3.0),
        "INDUCTION": m_va_sqi90 & slope_ok & (d30 <= -8.0),
        "EMERGENCE": m_va_sqi90 & slope_ok & (d30 >= 8.0),
    }
    va_dyn: Dict[str, Dict[str, Dict]] = {}
    for pname, pmask in dyn_phases.items():
        va_dyn[pname] = {}
        for mkey in ("E14_0_Orig", "Legacy_CF_BA", "E14_5_Final"):
            ok = pmask & np.isfinite(preds_va[mkey])
            va_dyn[pname][mkey] = compute_basic_metrics(preds_va[mkey][ok], va["bis"][ok])

    # EMG stratification on Val BIS 40-80, BSR=0, SQI>90
    m_emg_base = m_va_sqi90 & (va["bis"] >= 40.0) & (va["bis"] <= 80.0) & (bsr_ref <= 0.0) & np.isfinite(va["dev_emg"])
    emg_strata: List[Dict] = []
    for lbl, lo_e, hi_e in [("<30 dB", -99, 30), ("30-40 dB", 30, 40), ("40-50 dB", 40, 50), (">=50 dB", 50, 999)]:
        mk = m_emg_base & (va["dev_emg"] >= lo_e) & (va["dev_emg"] < hi_e) & np.isfinite(va_out["E14_0_Orig"]) & np.isfinite(va_out["E14_5_Final"])
        emg_strata.append({
            "emg_bin": lbl,
            "n": int(np.sum(mk)),
            "orig_mae": compute_basic_metrics(va_out["E14_0_Orig"][mk], va["bis"][mk])["mae"],
            "orig_bias": compute_basic_metrics(va_out["E14_0_Orig"][mk], va["bis"][mk])["bias"],
            "e14_mae": compute_basic_metrics(va_out["E14_5_Final"][mk], va["bis"][mk])["mae"],
            "e14_bias": compute_basic_metrics(va_out["E14_5_Final"][mk], va["bis"][mk])["bias"],
        })

    boot_sqi90 = bootstrap_paired_comparisons(
        [
            ("E14_0_Orig", "E14_1_BSR_NL"),
            ("E14_1_BSR_NL", "E14_2_EMG_Deconv"),
            ("E14_2_EMG_Deconv", "E14_3_CalibCurves"),
            ("E14_3_CalibCurves", "E14_4_DualAligned"),
            ("E14_4_DualAligned", "E14_5_Final"),
            ("E14_0_Orig", "E14_5_Final"),
            ("Legacy_CF_BA", "E14_5_Final"),
        ],
        preds_va, va["bis"], bsr_ref, va["subjectid"], m_va_sqi90,
        strata_names=("ALL", "BIS_0_20", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_80_100"),
    )

    boot_r2bal = bootstrap_paired_comparisons(
        [("E14_0_Orig", "E14_5_Final"), ("Legacy_CF_BA", "E14_5_Final")],
        preds_va, va["bis"], bsr_ref, va["subjectid"], m_va_r2bal,
        strata_names=("ALL", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80"),
    )

    _plot_e14_figures(fig_dir, va_sqi90, emg_strata, cfg_e14)
    (cfg_dir / "e14_fitted_params.json").write_text(json.dumps(cfg_e14.to_dict(), indent=2), encoding="utf-8")

    save_json_clean(rep_dir / "e14_results.json", {
        "fitted_e14_constants": cfg_e14.to_dict(),
        "val_sqi90": va_sqi90,
        "val_all_unfiltered": va_all,
        "val_rule1ch_bal": va_r1ch,
        "val_rule2ch_bal": va_r2bal,
        "val_rule2ch_hi": va_r2hi,
        "val_dynamic_phases": va_dyn,
        "val_emg_strata": emg_strata,
        "bootstrap_sqi90": boot_sqi90,
        "bootstrap_r2bal": boot_r2bal,
        "coverages": {
            "rule1ch_bal": float(np.mean(m_va_r1ch[m_va_warm])),
            "rule2ch_bal": float(np.mean(m_va_r2bal[m_va_warm])),
            "rule2ch_hi": float(np.mean(m_va_r2hi[m_va_warm])),
            "dev_sqi90": float(np.mean(m_va_sqi90[m_va_warm])),
        },
    })

    # Render detailed report
    lines = [
        "# E14 研究报告：基于可解释白盒结构升级的 OpenIBIS 算法重构与训练集受限校准",
        "",
        "> **方法约束与证据等级**：严守零深度学习/零 GBDT/零黑盒原则，完整保留 `C1/C2/C3` 可解释频谱特征与 `OpenBSR` 状态机（**A 类**）；`47-63 Hz` 可观测肌电溢出抑制与因果 `EMA 3s` 滤波属 **B/C 类可解释物理规则**；`Sed(C1)/Gen(C2)/BSR` 参数、软切换斜率及双通道偏移仅在 **658 例训练集**上受边界约束标定（**C 类**），在 **141 例未见过验证集**严格评估。",
        "",
        "## 一、141 例独立验证集逐级消融（DevSQI > 90，同一评估掩码）",
        "",
        "| 递进方案 | 全局 MAE | 全局 r | Lin CCC | 0-20 | 20-40 (BSR=0) | 20-40 (BSR>0) | 40-60 | 60-80 | 80-100 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, lbl in [
        ("E14_0_Orig", "E14-0 原版 OpenBSR (Ch1)"),
        ("E14_1_BSR_NL", "E14-1 +BSR 残余补偿与非线性"),
        ("E14_2_EMG_Deconv", "E14-2 +47-63Hz 可观测肌电抑制"),
        ("E14_3_CalibCurves", "E14-3 +连续 Sed/Gen 校准(Ch1)"),
        ("E14_4_DualAligned", "E14-4 +双通道 Ch2 对齐共识"),
        ("E14_5_Final", "**E14-5 最终方案 (+因果EMA3s)**"),
        ("E14_5_Ch1Only", "E14-5 纯单通道 Ch1 版本"),
        ("Legacy_CF_BA", "历史参考 CF_BA (E6+E9)"),
    ]:
        pa = va_sqi90[k]["pooled_all"]
        st = va_sqi90[k]["strata"]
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
        "## 二、完全独立（无需任何商业 BIS/SQI/SR 输入）的 Rule-SQI 掩码与全量评估（141 例 Val）",
        "",
        "| 评估条件 | 覆盖率 | E14-0 原版 MAE (r) | Legacy CF_BA MAE (r) | E14-5 最终 MAE (r) |",
        "|---|---:|---:|---:|---:|",
    ])
    for cname, cov_val, dmap in [
        ("All_Unfiltered (全量无筛选)", 1.0, va_all),
        ("Rule1ch_Bal(70/60) 纯单通道规则", float(np.mean(m_va_r1ch[m_va_warm])), va_r1ch),
        ("Rule2ch_Bal(70/60) 双通道均衡规则", float(np.mean(m_va_r2bal[m_va_warm])), va_r2bal),
        ("Rule2ch_High(90/82) 双通道高纯规则", float(np.mean(m_va_r2hi[m_va_warm])), va_r2hi),
    ]:
        p0 = dmap["E14_0_Orig"]["pooled_all"]
        pl = dmap["Legacy_CF_BA"]["pooled_all"]
        p5 = dmap["E14_5_Final"]["pooled_all"]
        lines.append(
            f"| {cname} | {100*cov_val:.2f}% | {p0['mae']:.3f} ({p0['pearson']:.4f}) | "
            f"{pl['mae']:.3f} ({pl['pearson']:.4f}) | **{p5['mae']:.3f} ({p5['pearson']:.4f})** |"
        )

    lines.extend(["", "## 三、强 EMG 污染区间分层表现（Val BIS 40-80, BSR=0, SQI>90）", "", "| BIS/EMG | n | 原版 MAE (Bias) | E14-5 MAE (Bias) |", "|---|---:|---:|---:|"])
    for r in emg_strata:
        lines.append(f"| {r['emg_bin']} | {r['n']:,} | {r['orig_mae']:.3f} ({r['orig_bias']:+.2f}) | **{r['e14_mae']:.3f} ({r['e14_bias']:+.2f})** |")

    lines.extend(["", "## 四、患者级配对 Bootstrap 统计检验（2000 次，Validation SQI>90）", ""])
    for pair_k, dmap in boot_sqi90.items():
        all_b = dmap["ALL"]
        ci = all_b["pooled_delta_mae_ci95"]
        lines.append(
            f"- **{pair_k}**: ΔMAE = `{all_b['pooled_delta_mae']:+.3f}` `[{ci[0]:+.3f}, {ci[1]:+.3f}]`, "
            f"Δr = `{all_b['pooled_delta_r']:+.4f}`, 患者改善率 `{all_b['pct_subjects_mae_improved']:.1f}%`"
        )

    (rep_dir / "E14_可解释结构优化与白盒校准报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"E14 DONE -> {rep_dir / 'E14_可解释结构优化与白盒校准报告.md'}", flush=True)


if __name__ == "__main__":
    main()
