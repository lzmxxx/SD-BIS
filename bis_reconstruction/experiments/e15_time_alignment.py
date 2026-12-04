"""E15: Timestamp Alignment, Display Smoothing (EMA/SMA), and Causal Lag Identification.

Fits smoothing time constant tau and causal delay STRICTLY on Train (658),
with explicit dynamic stratification across Steady Maintenance, Induction,
Emergence, and BSR Onset, then verifies locked timing on Validation (141).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.eval_helpers import (
    bootstrap_paired_comparisons,
    eval_models_across_strata,
    load_train_and_val,
    save_json_clean,
    setup_mpl,
)
from bis_reconstruction.core.io_loader import unpack_flag
from bis_reconstruction.core.metrics import compute_basic_metrics
from bis_reconstruction.core.mixer_experimental import mixer_counterfactual
from bis_reconstruction.core.mixer_original import mixer_connor_original
from bis_reconstruction.core.openbsr import run_openbsr_state_machine
from bis_reconstruction.core.output_timing import causal_ema, causal_shift_epochs, causal_sma

E15_COLS = [
    "bis", "bis_nearest", "dt_bis_asof", "dev_sqi", "dev_sr", "dev_sr_nearest",
    "c1_ob_ch1", "c2_ob_ch1", "c3_ob_ch1", "openbsr_ch1", "valid_psd_cnt_ob_ch1",
]


def _classify_dynamic_phases(bis: np.ndarray, caseid: np.ndarray, seg: np.ndarray) -> Dict[str, np.ndarray]:
    """Identify Induction (BIS dropping >8 pts over +/-15s), Emergence (rising >8 pts), Maintenance."""
    d30 = causal_shift_epochs(bis, caseid, seg, -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(bis, caseid, seg, 30)
    slope_ok = np.isfinite(d30)
    induction = slope_ok & (d30 <= -8.0)
    emergence = slope_ok & (d30 >= 8.0)
    steady = slope_ok & (np.abs(d30) <= 3.0)
    return {"INDUCTION": induction, "EMERGENCE": emergence, "STEADY": steady}


def _plot_e15_figures(fig_dir: Path, tr_lag_curve: List[Dict], va_res: Dict, grid_tr: List[Dict]) -> List[Path]:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Diagnostic lag sweep (-30s .. +30s) & causal (tau, delay) heatmap on Train
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    lags = [r["lag_s"] for r in tr_lag_curve]
    axes[0].plot(lags, [r["mae_all"] for r in tr_lag_curve], "o-", lw=2, label="ALL 全部期")
    axes[0].plot(lags, [r["mae_transition"] for r in tr_lag_curve], "s-", lw=2.2, color="#d62728", label="动态转折期 (诱导+苏醒)")
    axes[0].axvline(0.0, color="#666", ls=":", lw=1.2)
    axes[0].set_xlabel("时间平移 s (正值 = 模型输出因果延迟匹配商业滞后)")
    axes[0].set_ylabel("MAE (BIS 点)")
    axes[0].set_title("训练集滞后扫描 (Orig+OpenBSR)：揭示商业 BIS 平滑/延迟机制")
    axes[0].legend()

    taus = sorted(set(r["tau_s"] for r in grid_tr))
    delays = sorted(set(r["delay_s"] for r in grid_tr))
    mat = np.full((len(taus), len(delays)), np.nan)
    for r in grid_tr:
        mat[taus.index(r["tau_s"]), delays.index(r["delay_s"])] = r["train_mae"]
    im = axes[1].imshow(mat, aspect="auto", origin="lower", cmap="viridis_r")
    axes[1].set_xticks(range(len(delays)))
    axes[1].set_xticklabels([f"+{d}s" for d in delays])
    axes[1].set_yticks(range(len(taus)))
    axes[1].set_yticklabels([f"{t}s" for t in taus])
    axes[1].set_xlabel("纯因果延迟 Delay (s)")
    axes[1].set_ylabel("纯因果 EMA 时间常数 tau (s)")
    axes[1].set_title("训练集 (tau, causal_delay) 联合网格 MAE 热图 (SQI>90)")
    for i in range(len(taus)):
        for j in range(len(delays)):
            if np.isfinite(mat[i, j]):
                axes[1].text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] > np.nanmedian(mat) else "black", fontsize=7.5)
    fig.colorbar(im, ax=axes[1], shrink=0.85)
    plt.tight_layout()
    p1 = fig_dir / "e15_lag_and_ema_grid.png"
    fig.savefig(p1)
    plt.close(fig)

    # Fig 2: Validation phase-specific bar chart
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    phases = ["ALL", "STEADY", "INDUCTION", "EMERGENCE", "BIS_60_80"]
    plbl = ["全部", "稳态维持期", "诱导下降期", "苏醒上升期", "浅麻 60-80"]
    x = np.arange(len(phases))
    w = 0.25
    cands = [
        ("Orig_Unfiltered", "Orig 无平滑", "#6c757d"),
        ("Orig_CausalBest", "Orig + 训练集最优因果(EMA+Delay)", "#1f77b4"),
        ("CF_BA_CausalBest", "CF_BA + 训练集最优因果(EMA+Delay)", "#2ca02c"),
    ]
    for idx, (k, lbl, col) in enumerate(cands):
        vals = [va_res["phase_eval"][k][ph]["mae"] for ph in phases]
        ax.bar(x + (idx - 1) * w, vals, width=w, label=lbl, color=col, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(plbl)
    ax.set_ylabel("MAE (BIS 点)")
    ax.set_title("验证集动态相位验证：纯因果时间对齐与平滑对稳态与转折期的作用 (SQI>90)")
    ax.legend()
    plt.tight_layout()
    p2 = fig_dir / "e15_validation_dynamic_phases.png"
    fig.savefig(p2)
    plt.close(fig)
    return [p1, p2]


def main() -> None:
    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e15"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)

    tr, va, _ = load_train_and_val(cols=E15_COLS)

    def _base_signals(d: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        ob_map = unpack_flag(d["flags"], d["flag_bits"]["openbsr_map_ch1"])
        fsm = run_openbsr_state_machine(
            d["caseid"], d["seg"], ob_map, d["openbsr_ch1"], d["valid_psd_cnt_ob_ch1"],
            d["c1_ob_ch1"], d["c2_ob_ch1"], d["c3_ob_ch1"], hold_isoelectric=True, max_hold_epochs=240,
        )
        orig = mixer_connor_original(fsm["C1_held"], fsm["C2_held"], fsm["C3_held"], fsm["bsr_clean"])["final"]
        cf_ba = mixer_counterfactual(
            fsm["C1_held"], fsm["C2_held"], fsm["C3_held"], fsm["bsr_clean"], fsm["bsr_clean"],
            "calib_e6_3", "orig", "openbsr_e9_k1",
        )["final"]
        return {"orig": orig, "cf_ba": cf_ba, "bsr": fsm["bsr_clean"]}

    sig_tr = _base_signals(tr)
    sig_va = _base_signals(va)

    m_tr_sqi90 = (tr["seg_elapsed_s"] >= 120.0) & np.isfinite(tr["bis"]) & (tr["dev_sqi"] > 90.0)
    m_va_sqi90 = (va["seg_elapsed_s"] >= 120.0) & np.isfinite(va["bis"]) & (va["dev_sqi"] > 90.0)

    # 1. Timestamp audit: asof vs nearest, micro-gap continuity check on Validation
    mg_tr = unpack_flag(tr["flags"], tr["flag_bits"]["micro_gap_in_30s"])
    mg_va = unpack_flag(va["flags"], va["flag_bits"]["micro_gap_in_30s"])
    timestamp_audit = {
        "train_asof_mae_orig": compute_basic_metrics(sig_tr["orig"][m_tr_sqi90 & np.isfinite(sig_tr["orig"])], tr["bis"][m_tr_sqi90 & np.isfinite(sig_tr["orig"])]),
        "train_nearest_mae_orig": compute_basic_metrics(sig_tr["orig"][m_tr_sqi90 & np.isfinite(sig_tr["orig"]) & np.isfinite(tr["bis_nearest"])], tr["bis_nearest"][m_tr_sqi90 & np.isfinite(sig_tr["orig"]) & np.isfinite(tr["bis_nearest"])]),
        "val_asof_mae_orig": compute_basic_metrics(sig_va["orig"][m_va_sqi90 & np.isfinite(sig_va["orig"])], va["bis"][m_va_sqi90 & np.isfinite(sig_va["orig"])]),
        "val_nearest_mae_orig": compute_basic_metrics(sig_va["orig"][m_va_sqi90 & np.isfinite(sig_va["orig"]) & np.isfinite(va["bis_nearest"])], va["bis_nearest"][m_va_sqi90 & np.isfinite(sig_va["orig"]) & np.isfinite(va["bis_nearest"])]),
        "val_micro_gap_30s_frac": float(np.mean(mg_va[m_va_sqi90])),
    }

    # 2. Diagnostic lag curve strictly on Train (for scientific discovery of BIS display lag sign!)
    ph_tr = _classify_dynamic_phases(tr["bis"], tr["caseid"], tr["seg"])
    m_tr_trans = m_tr_sqi90 & (ph_tr["INDUCTION"] | ph_tr["EMERGENCE"])
    lag_curve_tr: List[Dict[str, float]] = []
    for lag_s in range(-25, 26, 2):
        sh = causal_shift_epochs(sig_tr["orig"], tr["caseid"], tr["seg"], int(lag_s * 2), allow_noncausal_diagnostic=True)
        fin = np.isfinite(sh)
        m1 = compute_basic_metrics(sh[m_tr_sqi90 & fin], tr["bis"][m_tr_sqi90 & fin])
        m2 = compute_basic_metrics(sh[m_tr_trans & fin], tr["bis"][m_tr_trans & fin])
        lag_curve_tr.append({"lag_s": float(lag_s), "mae_all": m1["mae"], "r_all": m1["pearson"], "mae_transition": m2["mae"], "r_transition": m2["pearson"]})

    # 3. Causal (EMA tau, causal delay >= 0) grid fit strictly on Train
    taus = [0.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0]
    delays_s = [0, 2, 4, 6, 8, 10, 14]
    grid_tr: List[Dict[str, float]] = []
    for tau in taus:
        ema_orig = causal_ema(sig_tr["orig"], tr["caseid"], tr["seg"], tau_sec=tau) if tau > 0 else sig_tr["orig"]
        ema_cf = causal_ema(sig_tr["cf_ba"], tr["caseid"], tr["seg"], tau_sec=tau) if tau > 0 else sig_tr["cf_ba"]
        for dly in delays_s:
            sh_o = causal_shift_epochs(ema_orig, tr["caseid"], tr["seg"], int(dly * 2)) if dly > 0 else ema_orig
            sh_c = causal_shift_epochs(ema_cf, tr["caseid"], tr["seg"], int(dly * 2)) if dly > 0 else ema_cf
            mo = m_tr_sqi90 & np.isfinite(sh_o)
            mc = m_tr_sqi90 & np.isfinite(sh_c)
            mt_o = m_tr_trans & np.isfinite(sh_o)
            grid_tr.append({
                "tau_s": float(tau),
                "delay_s": float(dly),
                "train_mae": compute_basic_metrics(sh_o[mo], tr["bis"][mo])["mae"],
                "train_r": compute_basic_metrics(sh_o[mo], tr["bis"][mo])["pearson"],
                "train_trans_mae": compute_basic_metrics(sh_o[mt_o], tr["bis"][mt_o])["mae"],
                "train_cf_mae": compute_basic_metrics(sh_c[mc], tr["bis"][mc])["mae"],
            })

    best_orig_row = min(grid_tr, key=lambda r: r["train_mae"])
    best_cf_row = min(grid_tr, key=lambda r: r["train_cf_mae"])
    best_tau_o, best_dly_o = best_orig_row["tau_s"], int(best_orig_row["delay_s"])
    best_tau_c, best_dly_c = best_cf_row["tau_s"], int(best_cf_row["delay_s"])

    # Also check DevSR vs OpenBSR causal lag on Train (BSR>0)
    m_bsr_tr = m_tr_sqi90 & np.isfinite(tr["dev_sr"]) & ((tr["dev_sr"] > 1.0) | (sig_tr["bsr"] > 1.0))
    bsr_lag_tr = []
    for lag_s in range(-15, 16, 1):
        sh_b = causal_shift_epochs(sig_tr["bsr"], tr["caseid"], tr["seg"], int(lag_s * 2), allow_noncausal_diagnostic=True)
        fin = m_bsr_tr & np.isfinite(sh_b)
        bsr_lag_tr.append({"lag_s": float(lag_s), "mae": compute_basic_metrics(sh_b[fin], tr["dev_sr"][fin])["mae"], "r": compute_basic_metrics(sh_b[fin], tr["dev_sr"][fin])["pearson"]})
    best_bsr_lag = min(bsr_lag_tr, key=lambda r: r["mae"])

    # 4. Locked Evaluation on untouched Validation (141)
    def _apply_causal(sig, d, tau, dly_s):
        s = causal_ema(sig, d["caseid"], d["seg"], tau_sec=tau) if tau > 0 else sig
        return causal_shift_epochs(s, d["caseid"], d["seg"], int(dly_s * 2)) if dly_s > 0 else s

    preds_val = {
        "Orig_Unfiltered": sig_va["orig"],
        "Orig_EMA10_Only": _apply_causal(sig_va["orig"], va, 10.0, 0),
        "Orig_CausalBest": _apply_causal(sig_va["orig"], va, best_tau_o, best_dly_o),
        "Orig_SMA15_Causal": causal_sma(sig_va["orig"], va["caseid"], va["seg"], 30),
        "CF_BA_Unfiltered": sig_va["cf_ba"],
        "CF_BA_CausalBest": _apply_causal(sig_va["cf_ba"], va, best_tau_c, best_dly_c),
    }

    ph_va = _classify_dynamic_phases(va["bis"], va["caseid"], va["seg"])
    phase_masks = {
        "ALL": m_va_sqi90,
        "STEADY": m_va_sqi90 & ph_va["STEADY"],
        "INDUCTION": m_va_sqi90 & ph_va["INDUCTION"],
        "EMERGENCE": m_va_sqi90 & ph_va["EMERGENCE"],
        "BIS_60_80": m_va_sqi90 & (va["bis"] >= 60.0) & (va["bis"] < 80.0),
    }
    phase_eval = {}
    for mkey, yp in preds_val.items():
        phase_eval[mkey] = {
            pk: compute_basic_metrics(yp[pm & np.isfinite(yp)], va["bis"][pm & np.isfinite(yp)])
            for pk, pm in phase_masks.items()
        }

    bsr_ref = np.where(np.isfinite(va["dev_sr"]), va["dev_sr"], sig_va["bsr"])
    va_strata = eval_models_across_strata(preds_val, va["bis"], bsr_ref, va["subjectid"], m_va_sqi90)
    va_boot = bootstrap_paired_comparisons(
        [
            ("Orig_Unfiltered", "Orig_CausalBest"),
            ("Orig_Unfiltered", "Orig_EMA10_Only"),
            ("CF_BA_Unfiltered", "CF_BA_CausalBest"),
        ],
        preds_val, va["bis"], bsr_ref, va["subjectid"], m_va_sqi90,
        strata_names=("ALL", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80"),
    )
    va_res = {"phase_eval": phase_eval, "strata": va_strata, "bootstrap": va_boot}

    _plot_e15_figures(fig_dir, lag_curve_tr, va_res, grid_tr)
    save_json_clean(rep_dir / "e15_results.json", {
        "timestamp_audit": timestamp_audit,
        "train_lag_curve": lag_curve_tr,
        "train_grid": grid_tr,
        "train_selected": {"orig": best_orig_row, "cf_ba": best_cf_row, "bsr_best_lag": best_bsr_lag},
        "validation": va_res,
    })

    lines = [
        "# E15 研究报告：时间对齐、共享输出平滑与商业显示滞后验证",
        "",
        "> **证据标注**：商业 BIS Vista 的显示平滑窗口与延迟属 **B 类设备黑盒外部观测行为**；本报告在 **658 例训练集**上严格以纯因果 EMA (`tau`) + 纯因果延迟 (`delay >= 0`) 识别参数，并在 **141 例独立验证集**上作动态相位评估。",
        "",
        "## 一、时间基准审计（as-of vs nearest 与 65536 晶振重同步微跳）",
        f"- Val (`asof <= 1.5s`) Orig MAE = `{timestamp_audit['val_asof_mae_orig']['mae']:.4f}` vs (`nearest <= 0.6s`) = `{timestamp_audit['val_nearest_mae_orig']['mae']:.4f}`。",
        f"- 过去 30s 内含 RS232 微跳的周期比例（已无损连续拼接）：`{100*timestamp_audit['val_micro_gap_30s_frac']:.3f}%`。",
        "",
        "## 二、训练集平滑与滞后参数识别（658 例）",
        f"- `Orig+OpenBSR` 训练集最优纯因果组合：**EMA tau = `{best_tau_o:.1f}s`**, **causal delay = `+{best_dly_o}s`** (Train MAE = `{best_orig_row['train_mae']:.3f}`, r = `{best_orig_row['train_r']:.4f}`)。",
        f"- `CF_BA+OpenBSR` 训练集最优纯因果组合：**EMA tau = `{best_tau_c:.1f}s`**, **causal delay = `+{best_dly_c}s`** (Train MAE = `{best_cf_row['train_cf_mae']:.3f}`)。",
        f"- `OpenBSR` 相对商业 `BIS/SR` 最优滞后偏移 (`BSR>1%` 区间)：`{best_bsr_lag['lag_s']:+.1f}s` (MAE=`{best_bsr_lag['mae']:.3f}`, r=`{best_bsr_lag['r']:.4f}`)。",
        "",
        "## 三、141 例验证集动态相位评估 (SQI > 90)",
        "",
        "| 模型与因果滤波 | ALL MAE | ALL r | 稳态 STEADY MAE | 诱导 INDUCTION MAE | 苏醒 EMERGENCE MAE | 浅麻 60-80 MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, lbl in [
        ("Orig_Unfiltered", "原版无滤波"),
        ("Orig_EMA10_Only", "原版 + EMA(10s)"),
        ("Orig_CausalBest", f"原版 + EMA({best_tau_o:.0f}s) + Delay(+{best_dly_o}s)"),
        ("Orig_SMA15_Causal", "原版 + 15s因果SMA"),
        ("CF_BA_Unfiltered", "CF_BA 无滤波"),
        ("CF_BA_CausalBest", f"CF_BA + EMA({best_tau_c:.0f}s) + Delay(+{best_dly_c}s)"),
    ]:
        pe = phase_eval[k]
        lines.append(
            f"| {lbl} | {pe['ALL']['mae']:.3f} | {pe['ALL']['pearson']:.4f} | "
            f"{pe['STEADY']['mae']:.3f} | {pe['INDUCTION']['mae']:.3f} | {pe['EMERGENCE']['mae']:.3f} | {pe['BIS_60_80']['mae']:.3f} |"
        )
    lines.extend(["", "### 验证集患者级 Bootstrap (2000次)", ""])
    for pk, dm in va_boot.items():
        b = dm.get("ALL", {})
        lines.append(
            f"- **{pk}**: ALL ΔMAE = `{b.get('pooled_delta_mae', float('nan')):+.3f}` "
            f"`[{b.get('pooled_delta_mae_ci95', [float('nan'), float('nan')])[0]:+.3f}, {b.get('pooled_delta_mae_ci95', [float('nan'), float('nan')])[1]:+.3f}]`, "
            f"Δr = `{b.get('pooled_delta_r', float('nan')):+.4f}`, 患者改善率 `{b.get('pct_subjects_mae_improved', float('nan')):.1f}%`。"
        )
    (rep_dir / "E15_时间对齐与商业输出平滑滞后报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"E15 DONE -> {rep_dir / 'E15_时间对齐与商业输出平滑滞后报告.md'}", flush=True)


if __name__ == "__main__":
    main()
