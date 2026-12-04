"""E29-A: Light-Sedation (BIS 60-80) & Dynamic Transition Error Attribution on Train (658).

Strictly read-only diagnostic audit on Train (658) ONLY — zero parameter fitting,
zero Validation (141) access, zero Blind (300) access (allow_blind_split=False).

Quantifies why E28_Full degrades by ~+0.53 BIS points vs E28_1_CurveSafe (Ch1-only)
inside BIS 60-80 across:
  1) Exact mutually-exclusive E28 fusion rule paths (R1..R7 + EMA hangover)
  2) Audit of why E28 existing clean-light, pos-rescue, and cvm==2 guards leak
  3) User-requested 4-class error attribution table (Ch2 persistent low bias,
     false Ch2 takeover, frequent switching, dynamic response asynchrony)
  4) Causal counterfactual component shutdowns (no new parameters)
  5) Dynamic Induction / Emergence response lag & Ch1-vs-Ch2 phase synchronization
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import SQI_STATE_VALID_GOOD  # noqa: E402
from bis_reconstruction.core.e28_pipeline import (  # noqa: E402
    DEFAULT_E28_CONFIG_PATH,
    E28Config,
    _build_hard_phys1_mask,
    infer_e28_from_v2_outputs,
)
from bis_reconstruction.core.eval_helpers import (  # noqa: E402
    CACHE_V1_DEFAULT,
    CFG_DEFAULT,
    save_json_clean,
    setup_mpl,
)
from bis_reconstruction.core.inference_pipeline import (  # noqa: E402
    EEG_ONLY_INFERENCE_COLS,
    infer_v2_from_eeg_dict,
)
from bis_reconstruction.core.io_loader import load_subject_map, load_vista_reconstruct_split  # noqa: E402
from bis_reconstruction.core.metrics import compute_basic_metrics  # noqa: E402
from bis_reconstruction.core.output_timing import (  # noqa: E402
    causal_ema,
    causal_shift_epochs,
    compute_segment_boundaries,
)


LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"


def _eval_mask_summary(
    y1: np.ndarray,
    y2: np.ndarray,
    y_mix: np.ndarray,
    bis: np.ndarray,
    w2_tgt: np.ndarray,
    w2_sm: np.ndarray,
    mask: np.ndarray,
    total_n: int,
) -> Dict[str, Any]:
    """Compute fair paired Ch1 / Ch2 / E28_Mix error & weighted ΔMAE contribution."""
    n = int(np.sum(mask))
    if n == 0:
        return {"n": 0, "share_pct": 0.0, "weighted_dmae": 0.0}
    yp1 = y1[mask]
    yp2 = y2[mask]
    ypm = y_mix[mask]
    yt = bis[mask]
    ae1 = np.abs(yp1 - yt)
    ae2 = np.abs(yp2 - yt)
    aem = np.abs(ypm - yt)
    mae1 = float(np.mean(ae1))
    mae2 = float(np.mean(ae2))
    maem = float(np.mean(aem))
    dmae = maem - mae1
    return {
        "n": n,
        "share_pct": float(100.0 * n / max(total_n, 1)),
        "mean_w2_target": float(np.mean(w2_tgt[mask])),
        "mean_w2_smooth": float(np.mean(w2_sm[mask])),
        "pct_w2_sm_gt05": float(100.0 * np.mean(w2_sm[mask] > 0.05)),
        "mean_y1": float(np.mean(yp1)),
        "mean_y2": float(np.mean(yp2)),
        "mean_y_mix": float(np.mean(ypm)),
        "mean_bis": float(np.mean(yt)),
        "mean_y2_minus_y1": float(np.mean(yp2 - yp1)),
        "mae_ch1": mae1,
        "mae_ch2": mae2,
        "mae_mix": maem,
        "bias_ch1": float(np.mean(yp1 - yt)),
        "bias_ch2": float(np.mean(yp2 - yt)),
        "bias_mix": float(np.mean(ypm - yt)),
        "delta_mae_mix_vs_ch1": float(dmae),
        "weighted_dmae": float((n / max(total_n, 1)) * dmae),
        "pct_degraded": float(100.0 * np.mean(aem > ae1)),
        "pct_improved": float(100.0 * np.mean(aem < ae1)),
        "pct_degraded_gt1": float(100.0 * np.mean((aem - ae1) > 1.0)),
    }


def _rolling_any_window(flag: np.ndarray, caseid: np.ndarray, seg: np.ndarray, half_win_epochs: int) -> np.ndarray:
    """Return True where any True occurs within +-half_win_epochs inside same segment."""
    n = len(flag)
    out = np.zeros(n, dtype=bool)
    f_int = flag.astype(np.int32)
    starts, ends = compute_segment_boundaries(caseid, seg)
    for s, e in zip(starts, ends):
        if e <= s:
            continue
        cs = np.concatenate(([0], np.cumsum(f_int[s:e])))
        idx = np.arange(e - s)
        lo = np.maximum(0, idx - half_win_epochs)
        hi = np.minimum(e - s, idx + half_win_epochs + 1)
        out[s:e] = (cs[hi] - cs[lo]) > 0
    return out


def _eval_blend_from_w2(
    w2_new: np.ndarray,
    m1_raw: np.ndarray,
    m2_raw: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    *,
    crossfade_tau_sec: float,
    output_ema_tau_sec: float,
    apply_crossfade: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Recompute bis_final faithfully from a counterfactual target w2 array."""
    f1 = np.isfinite(m1_raw)
    f2 = np.isfinite(m2_raw)
    r1 = np.nan_to_num(m1_raw, nan=0.0)
    r2 = np.nan_to_num(m2_raw, nan=0.0)
    w2_eff = np.clip(causal_ema(w2_new, caseid, seg, tau_sec=crossfade_tau_sec), 0.0, 1.0) if apply_crossfade else w2_new
    raw_blend = np.where(f1 & f2, (1.0 - w2_eff) * r1 + w2_eff * r2, np.where(f1, m1_raw, np.where(f2, m2_raw, np.nan)))
    return causal_ema(raw_blend, caseid, seg, tau_sec=output_ema_tau_sec), w2_eff


def _compute_transition_lag_metrics(
    bis: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    y_mix: np.ndarray,
    m1_raw: np.ndarray,
    m2_raw: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    sqi: np.ndarray,
    warm: np.ndarray,
) -> Dict[str, Any]:
    """Audit causal tracking delay and Ch1-vs-Ch2 response asynchrony across transitions."""
    starts, ends = compute_segment_boundaries(caseid, seg)
    max_lag = 60  # +-30s at 2 Hz

    def _collect_windows(direction: str) -> Dict[str, Any]:
        win_len = 241  # [-30s, +90s] around threshold crossing of Ref BIS = 60
        bis_wins, y1_wins, y2_wins, mix_wins = [], [], [], []
        event_delays_y1, event_delays_y2, event_delays_mix = [], [], []
        case_corrs_lag1, case_corrs_lag2, case_corrs_lagm = [], [], []

        for s, e in zip(starts, ends):
            if e - s < 300:
                continue
            b_s = bis[s:e]
            w_s = warm[s:e] & np.isfinite(sqi[s:e]) & (sqi[s:e] > 80.0)
            y1_s, y2_s, ym_s = y1[s:e], y2[s:e], y_mix[s:e]

            # Clean sustained crossings of BIS = 60 inside segment
            i = 65
            while i < (e - s) - 185:
                if not (w_s[i] and w_s[i - 40] and w_s[i + 40]):
                    i += 1
                    continue
                if direction == "INDUCTION":
                    pre_ok = np.nanmean(b_s[i - 60 : i - 20]) >= 72.0
                    post_ok = np.nanmean(b_s[i + 40 : i + 120]) <= 50.0
                    cross = (b_s[i - 1] > 60.0) and (b_s[i] <= 60.0)
                else:
                    pre_ok = np.nanmean(b_s[i - 60 : i - 20]) <= 50.0
                    post_ok = np.nanmean(b_s[i + 40 : i + 120]) >= 72.0
                    cross = (b_s[i - 1] < 60.0) and (b_s[i] >= 60.0)
                if cross and pre_ok and post_ok:
                    lo_w, hi_w = i - 60, i + 181
                    sl_b = b_s[lo_w:hi_w]
                    sl_1 = y1_s[lo_w:hi_w]
                    sl_2 = y2_s[lo_w:hi_w]
                    sl_m = ym_s[lo_w:hi_w]
                    if (
                        np.sum(np.isfinite(sl_b)) >= 220
                        and np.sum(np.isfinite(sl_1)) >= 220
                        and np.sum(np.isfinite(sl_2)) >= 220
                        and np.sum(np.isfinite(sl_m)) >= 220
                    ):
                        bis_wins.append(sl_b)
                        y1_wins.append(sl_1)
                        y2_wins.append(sl_2)
                        mix_wins.append(sl_m)
                        # Compute time relative to t0 (index 60) to cross 60 BIS
                        for arr, store in [(sl_1, event_delays_y1), (sl_2, event_delays_y2), (sl_m, event_delays_mix)]:
                            if direction == "INDUCTION":
                                hits = np.flatnonzero(arr[40:180] <= 60.0)
                            else:
                                hits = np.flatnonzero(arr[40:180] >= 60.0)
                            if len(hits) > 0:
                                store.append((int(hits[0]) + 40 - 60) * 0.5)
                        # Lag via MSE minimization between y(t+lag) and bis(t) over [-30s, +90s]
                        for arr, lag_list in [(sl_1, case_corrs_lag1), (sl_2, case_corrs_lag2), (sl_m, case_corrs_lagm)]:
                            best_lag, best_mse = 0.0, 1e18
                            for lag in range(-max_lag, max_lag + 1):
                                if lag >= 0:
                                    va, vb = arr[lag:], sl_b[: len(sl_b) - lag]
                                else:
                                    va, vb = arr[: len(arr) + lag], sl_b[-lag:]
                                fin = np.isfinite(va) & np.isfinite(vb)
                                if np.sum(fin) >= 120:
                                    # Demeaned MSE isolates pure temporal phase lag vs static level offset
                                    da = va[fin] - np.mean(va[fin])
                                    db0 = vb[fin] - np.mean(vb[fin])
                                    mse = float(np.mean((da - db0) ** 2))
                                    if mse < best_mse:
                                        best_mse = mse
                                        best_lag = lag * 0.5
                            if best_mse < 1e17:
                                lag_list.append(best_lag)
                        i += 180
                        continue
                i += 1

        if len(bis_wins) == 0:
            return {"n_events": 0}
        b_m = np.nanmean(np.vstack(bis_wins), axis=0)
        y1_m = np.nanmean(np.vstack(y1_wins), axis=0)
        y2_m = np.nanmean(np.vstack(y2_wins), axis=0)
        ym_m = np.nanmean(np.vstack(mix_wins), axis=0)
        return {
            "n_events": int(len(bis_wins)),
            "t_grid_sec": (np.arange(win_len) * 0.5 - 30.0).tolist(),
            "mean_bis": b_m.tolist(),
            "mean_y1": y1_m.tolist(),
            "mean_y2": y2_m.tolist(),
            "mean_ymix": ym_m.tolist(),
            "median_cross60_delay_s": {
                "Ch1": float(np.median(event_delays_y1)) if event_delays_y1 else float("nan"),
                "Ch2": float(np.median(event_delays_y2)) if event_delays_y2 else float("nan"),
                "E28_Mix": float(np.median(event_delays_mix)) if event_delays_mix else float("nan"),
            },
            "mean_cross60_delay_s": {
                "Ch1": float(np.mean(event_delays_y1)) if event_delays_y1 else float("nan"),
                "Ch2": float(np.mean(event_delays_y2)) if event_delays_y2 else float("nan"),
                "E28_Mix": float(np.mean(event_delays_mix)) if event_delays_mix else float("nan"),
            },
            "demeaned_phase_lag_s": {
                "Ch1_mean": float(np.mean(case_corrs_lag1)) if case_corrs_lag1 else float("nan"),
                "Ch2_mean": float(np.mean(case_corrs_lag2)) if case_corrs_lag2 else float("nan"),
                "E28_Mix_mean": float(np.mean(case_corrs_lagm)) if case_corrs_lagm else float("nan"),
                "Ch1_median": float(np.median(case_corrs_lag1)) if case_corrs_lag1 else float("nan"),
                "Ch2_median": float(np.median(case_corrs_lag2)) if case_corrs_lag2 else float("nan"),
                "E28_Mix_median": float(np.median(case_corrs_lagm)) if case_corrs_lagm else float("nan"),
            },
        }

    return {
        "INDUCTION": _collect_windows("INDUCTION"),
        "EMERGENCE": _collect_windows("EMERGENCE"),
    }


def _plot_e29a_figures(fig_dir: Path, res: Dict[str, Any]) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Mutually-exclusive Rule-Path ΔMAE Contribution + Guard Leak Audit (Train 658 BIS 60-80, DevSQI>90)
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.5))
    rp = res["bis_60_80_rule_paths"]["DevSQI_gt90"]
    reg_order = [
        ("R6_Clean_Light_Zeroed", "R6 干净浅麻护栏命中\n(w2_tgt=0)"),
        ("R7_Clean_Light_Leaked", "R7 浅麻护栏失效泄露\n(w2_tgt>0)"),
        ("R5_Pos_Inflation_Rescue", "R5 正向Ch1高噪切换\n(pos_rescue)"),
        ("R4_Neg_Ch2_Clamp", "R4 负向Ch2钳位\n(neg_clamp=0)"),
        ("R3_False_cvm2_Rescued", "R3 假cvm2误切救援\n(false_cvm2)"),
        ("R2_True_cvm2_Outage", "R2 判定Ch1真故障\n(only2->Ch2)"),
        ("R1_Ch2_Outage_cvm1", "R1 Ch2不可用\n(cvm=1->Ch1)"),
    ]
    labels = [lbl for _, lbl in reg_order]
    shares = [rp[k]["share_pct"] for k, _ in reg_order]
    w_dmae = [rp[k]["weighted_dmae"] for k, _ in reg_order]
    y_pos = np.arange(len(reg_order))[::-1]
    cols = ["#d62728" if v > 0.02 else ("#2ca02c" if v < -0.02 else "#7f7f7f") for v in w_dmae]
    bars = axes[0].barh(y_pos, w_dmae, height=0.58, color=cols)
    axes[0].axvline(0.0, color="#333333", ls="--", lw=1.0)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.6)
    axes[0].set_xlabel("对 BIS 60–80 区间总体 ΔMAE (Mix - Ch1) 的加权贡献 (BIS 点)")
    d90_tot = res["bis_60_80_overview"]["DevSQI_gt90"]["delta_mae_mix_vs_ch1"]
    axes[0].set_title(f"(A) Train 658 `BIS 60–80 (DevSQI>90)` 各融合路径的精确误差贡献\n(加权贡献总和 = {d90_tot:+.3f} BIS)")
    lo_x = min(w_dmae) - 0.10
    hi_x = max(w_dmae) + 0.19
    axes[0].set_xlim(lo_x, hi_x)
    for b, v, sh, (k, _) in zip(bars, w_dmae, shares, reg_order):
        x_txt = v + 0.008 if v >= 0 else v - 0.008
        ha = "left" if v >= 0 else "right"
        axes[0].text(
            x_txt,
            b.get_y() + b.get_height() * 0.5,
            f"{v:+.3f} (占比 {sh:.1f}%)",
            va="center",
            ha=ha,
            fontsize=8.2,
            fontweight="bold",
        )

    # Panel B: Counterfactual single-rule shutdown ΔMAE on Dev>90 [60-80] vs [ALL] & 4State [ALL]
    cf = res["counterfactuals"]
    cf_items = [
        ("CF0_Baseline_E28", "CF0: E28基线"),
        ("CF3_No_CleanMid_Blend", "CF3: 关常态混合\n(mid_w2=0)"),
        ("CF1_No_PosRescue", "CF1: 关高噪接管\n(pos_rescue=F)"),
        ("CF2_Ignore_Q1_LightGuard", "CF2: 豁免Q1<78\n(仅看gw<=0.55)"),
        ("CF4_No_Soft_cvm2", "CF4: 仅硬故障\n切Ch2(关软cvm2)"),
        ("CF5_No_Crossfade_EMA", "CF5: 无3s平滑\n(用w2_target)"),
    ]
    xcf = np.arange(len(cf_items))
    v60 = [cf[k]["DevSQI_gt90_60_80"]["mae"] for k, _ in cf_items]
    vall4s = [cf[k]["Rule4State_ALL"]["mae"] for k, _ in cf_items]
    ch1_60_90 = res["bis_60_80_overview"]["DevSQI_gt90"]["mae_ch1"]
    axes[1].bar(xcf - 0.20, v60, 0.36, label="DevSQI>90 [60-80] MAE", color="#ff7f0e")
    axes[1].bar(xcf + 0.20, vall4s, 0.36, label="4StateStrict>=15 [ALL] MAE", color="#1f77b4")
    axes[1].axhline(ch1_60_90, color="#2ca02c", ls="--", lw=1.6, label=f"E28_1 纯Ch1 [60-80] = {ch1_60_90:.3f}")
    for x, a, b in zip(xcf, v60, vall4s):
        axes[1].text(x - 0.20, a + 0.03, f"{a:.2f}", ha="center", va="bottom", fontsize=7.8)
        axes[1].text(x + 0.20, b + 0.03, f"{b:.2f}", ha="center", va="bottom", fontsize=7.8)
    axes[1].set_xticks(xcf)
    axes[1].set_xticklabels([l for _, l in cf_items], fontsize=7.8)
    axes[1].set_ylabel("MAE (BIS 点)")
    axes[1].set_ylim(min(ch1_60_90, min(v60)) - 0.12, max(max(v60), max(vall4s)) + 0.70)
    axes[1].set_title("(B) Train 658 反事实规则逐项剥离实验 (零新参数)")
    axes[1].legend(loc="upper right", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "e29a_rule_path_attribution.png", dpi=150)
    plt.close(fig)

    # Fig 2: 4-Class Error Attribution + Case-level y2-y1 Offset Distribution + Q1 Subscores in BIS 60-80
    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.2))
    fc = res["four_class_degradation"]["DevSQI_gt90"]
    cl_keys = [
        ("C1_Ch2_Low_Bias", "1. EEG2 长期/系统偏低"),
        ("C2_False_Takeover", "2. EEG2 错误接管/护栏漏放"),
        ("C3_Frequent_Switch", "3. 通道切换频繁/权重波动"),
        ("C4_Dynamic_Asynchrony", "4. 响应不同步/快速变化滞后"),
    ]
    prevs = [fc["marginal_pct"][k] for k, _ in cl_keys]
    excl = [fc["exclusive_pct"][k] for k, _ in cl_keys]
    xc = np.arange(len(cl_keys))
    axes[0].bar(xc - 0.18, prevs, 0.34, label="触发覆盖占比 (可重叠%)", color="#1f77b4")
    axes[0].bar(xc + 0.18, excl, 0.34, label="主因独占归因 (%)", color="#ff7f0e")
    for i, (pv, ex) in enumerate(zip(prevs, excl)):
        axes[0].text(i - 0.18, pv + 1.0, f"{pv:.1f}%", ha="center", va="bottom", fontsize=7.8)
        axes[0].text(i + 0.18, ex + 1.0, f"{ex:.1f}%", ha="center", va="bottom", fontsize=7.8)
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels([l for _, l in cl_keys], fontsize=7.8, rotation=12, ha="right")
    axes[0].set_ylabel("占全部融合退化帧比例 (%)")
    axes[0].set_ylim(0, max(max(prevs), max(excl)) + 16)
    axes[0].set_title(f"(A) 融合退化帧四类归因分布\n(Dev>90 [60-80] 退化帧 N={fc['n_degraded']:,})")
    axes[0].legend(fontsize=8.0)

    # Panel B: Case-level median (y2 - y1) distribution in clean Train cases
    offs = np.asarray(res["case_ch2_minus_ch1_60_80"]["case_medians_sorted"], dtype=np.float64)
    axes[1].hist(offs, bins=36, color="#9467bd", alpha=0.82, edgecolor="white")
    axes[1].axvline(0.0, color="#333333", ls="--", lw=1.2, label="两路零偏差 (0 BIS)")
    axes[1].axvline(float(np.median(offs)), color="#d62728", ls="-", lw=1.8, label=f"患者中位偏置 = {np.median(offs):+.2f} BIS")
    axes[1].set_xlabel("单病例 `BIS 60-80` 干净帧中位 (EEG2 - EEG1) 差值 (BIS)")
    axes[1].set_ylabel("病例数 (Train 658)")
    axes[1].set_title(f"(B) 患者级双通道固有差值分布\n(EEG2 长期偏低<= -2点病例占 {res['case_ch2_minus_ch1_60_80']['pct_cases_lt_m2']:.1f}%)")
    axes[1].legend(fontsize=8.0)

    # Panel C: Q1 5-subscore means in BIS 60-80 (all Dev>90 vs leaked ~is_clean_light vs cvm==2)
    ql = res["light_guard_audit"]
    sub_names = ["q_amp_flat", "q_drift", "q_spike_pulse", "q_hf_line", "q_continuity", "Q1_total"]
    sub_lbls = ["幅值/平线", "漂移/低频分", "尖波/脉冲", "高频/谱熵", "连续/预热", "Q1 总分"]
    xs = np.arange(len(sub_names))
    v_all = [ql["mean_subscores_all_60_80"][k] for k in sub_names]
    v_q1low = [ql["mean_subscores_q1_lt78"][k] for k in sub_names]
    v_cvm2 = [ql["mean_subscores_cvm2_60_80"][k] for k in sub_names]
    axes[2].bar(xs - 0.26, v_all, 0.25, label="全部 60-80 (Dev>90)", color="#2ca02c")
    axes[2].bar(xs, v_q1low, 0.25, label="Q1<78 漏过浅麻护栏", color="#ff7f0e")
    axes[2].bar(xs + 0.26, v_cvm2, 0.25, label="cvm==2 触发Ch1故障", color="#d62728")
    axes[2].axhline(78.0, color="#333333", ls=":", lw=1.2, label="E28 Q1门槛 = 78")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(sub_lbls, fontsize=8.0)
    axes[2].set_ylabel("平均物理子分数 (0–100)")
    axes[2].set_ylim(0, 128)
    axes[2].set_title("(C) 浅麻阶段 `Q1` 误降分项拆解\n(脉冲误报连带清零幅值/尖波子分致 Q1 失真)")
    axes[2].legend(loc="upper right", ncol=2, fontsize=7.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "e29a_four_class_and_ch2_offset.png", dpi=150)
    plt.close(fig)

    # Fig 3: Dynamic Induction & Emergence Event-Aligned Responses (Train 658)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.2))
    dl = res["transition_lag"]
    for idx, (pkey, ptitle) in enumerate([("INDUCTION", "(A) Train 658 快速麻醉诱导期平均响应曲线 (t=0 商业BIS下穿60)"), ("EMERGENCE", "(B) Train 658 术后苏醒回升期平均响应曲线 (t=0 商业BIS上穿60)")]):
        d_p = dl[pkey]
        if d_p.get("n_events", 0) == 0:
            axes[idx].set_title(f"{ptitle}\n(无足够连续事件)")
            continue
        tg = np.asarray(d_p["t_grid_sec"], dtype=np.float64)
        axes[idx].plot(tg, d_p["mean_bis"], "k-", lw=2.4, label=f"商业参考 BIS (n={d_p['n_events']}次事件)")
        axes[idx].plot(tg, d_p["mean_y1"], color="#1f77b4", lw=2.0, label=f"EEG1 单通道 (过60延迟={d_p['median_cross60_delay_s']['Ch1']:+.1f}s)")
        axes[idx].plot(tg, d_p["mean_y2"], color="#ff7f0e", lw=2.0, ls="--", label=f"EEG2 单通道 (过60延迟={d_p['median_cross60_delay_s']['Ch2']:+.1f}s)")
        axes[idx].plot(tg, d_p["mean_ymix"], color="#2ca02c", lw=2.2, label=f"E28 双通道融合 (过60延迟={d_p['median_cross60_delay_s']['E28_Mix']:+.1f}s)")
        axes[idx].axvline(0.0, color="#7f7f7f", ls=":", lw=1.1)
        axes[idx].axhline(60.0, color="#7f7f7f", ls=":", lw=1.1)
        axes[idx].set_xlabel("相对商业 BIS 穿过 60 的时间 t (秒)")
        axes[idx].set_ylabel("BIS 数值")
        axes[idx].set_title(ptitle)
        axes[idx].legend(fontsize=8.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "e29a_dynamic_transition_lag.png", dpi=150)
    plt.close(fig)


def _write_e29a_report(out_md: Path, res: Dict[str, Any]) -> None:
    ov = res["bis_60_80_overview"]
    rp_90 = res["bis_60_80_rule_paths"]["DevSQI_gt90"]
    rp_4s = res["bis_60_80_rule_paths"]["Rule4State_Strict_and_DevSQI_ge15"]
    lg = res["light_guard_audit"]
    fc90 = res["four_class_degradation"]["DevSQI_gt90"]
    fc4s = res["four_class_degradation"]["Rule4State_Strict_and_DevSQI_ge15"]
    cf = res["counterfactuals"]
    dl = res["transition_lag"]
    dyn_60 = res["dynamic_strata_60_80_gt90"]
    off_s = res["case_ch2_minus_ch1_60_80"]

    md: List[str] = [
        "# E29-A：浅麻醉（BIS 60–80）双通道融合误差定位与动态响应归因报告",
        "",
        "## 1. 审计范围与数据集纪律声明",
        "",
        f"- **严格仅使用 Train  cohort**：本审计全部在 `Train ({res['cohort']['n_cases']} 例 / {res['cohort']['n_subjects']} 名受试者 / {res['cohort']['n_epochs']:,} 帧)` 上完成，**零参数修改与拟合**，严格遵守 **E29-A 先审计不调参** 原则，全程未访问 `Validation (141)` 与 `Blind (300)`。",
        "- **单通道基线基准 (`E28_1_CurveSafe`) vs 双通道完整方案 (`E28_Full`)**：首先核实 `BIS 60–80` 退步究竟由单通道计算还是双通道融合引入：",
        "",
        "| 评价掩码 (`Train 658, BIS 60–80`) | 样本数 N | 纯 Ch1 (`E28_1`) MAE (Bias) | 纯 Ch2 MAE (Bias) | E28 双通道融合 MAE (Bias) | 融合增损 ΔMAE | 平均实测 `w2_smooth` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mk, mlbl in [
        ("DevSQI_gt90", "商业高精度 `DevSQI > 90`"),
        ("Rule4State_Strict_and_DevSQI_ge15", "独立全监测面 `4-State Strict >= 15`"),
        ("DevSQI_ge15", "全部可测 `DevSQI >= 15`"),
    ]:
        s = ov[mk]
        md.append(
            f"| {mlbl} | {s['n']:,} | **{s['mae_ch1']:.3f}** ({s['bias_ch1']:+.2f}) | {s['mae_ch2']:.3f} ({s['bias_ch2']:+.2f}) | "
            f"{s['mae_mix']:.3f} ({s['bias_mix']:+.2f}) | **{s['delta_mae_mix_vs_ch1']:+.3f}** | {s['mean_w2_smooth']:.4f} |"
        )

    md.extend([
        "",
        f"> **关键实锤**：在 `Train 658` 的 `BIS 60–80` 区间内，`DevSQI > 90` 从纯 `Ch1` 的 **{ov['DevSQI_gt90']['mae_ch1']:.3f}** 退步至 E28 双通道的 **{ov['DevSQI_gt90']['mae_mix']:.3f}**（ΔMAE = **`{ov['DevSQI_gt90']['delta_mae_mix_vs_ch1']:+.3f}`**）；在 `4-State Strict >= 15` 上从 **{ov['Rule4State_Strict_and_DevSQI_ge15']['mae_ch1']:.3f}** 退步至 **{ov['Rule4State_Strict_and_DevSQI_ge15']['mae_mix']:.3f}**（ΔMAE = **`{ov['Rule4State_Strict_and_DevSQI_ge15']['delta_mae_mix_vs_ch1']:+.3f}`**）。作为对比，在全麻醉深度汇总 (`ALL, 0–100`) 上，E28 双通道在自主质控全监测面 `4-State Strict >= 15` 上净收益为 **`-0.442`**（`5.868 -> 5.426`，低 SQI 救回 `-2.642`、Ch1 故障接管 `-1.747`），在商业高精度 `DevSQI > 90 ALL` 上基本持平（`4.469 -> 4.485`, `+0.016`）。说明：**双通道在全麻整体与故障/高噪段价值巨大，但干净浅麻期混入 Ch2 与 `cvm==2` 伪故障误切是 `BIS 60–80` 局部退步的核心来源**。",
        "",
        "## 2. E28 浅麻保护规则失效定位：七大互斥融合路径精确加权分解",
        "",
        "按照 `e28_pipeline.py` 的执行优先级，把 `Train 658` 中 `BIS 60–80` 每一帧唯一划分入 7 个互斥规则路径（精确还原整体 ΔMAE 总额）：",
        "",
        f"### 2.1 `DevSQI > 90` 干净浅麻核心口径（总 ΔMAE = `{ov['DevSQI_gt90']['delta_mae_mix_vs_ch1']:+.3f} BIS`）",
        "",
        "| E28 互斥融合规则路径 | 样本数 N | 占比 (%) | 平均 `w2_tgt` / `w2_sm` | `Ch1 MAE` | `Ch2 MAE` | `Mix MAE` | 本区 ΔMAE | **加权总体误差贡献** | 退化帧比例 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for rk, rlbl in [
        ("R6_Clean_Light_Zeroed", "`R6` 干净浅麻护栏命中 (`w2_tgt=0`)"),
        ("R7_Clean_Light_Leaked", "`R7` 浅麻护栏失效泄露 (`mid_clean_w2` 混入)"),
        ("R5_Pos_Inflation_Rescue", "`R5` 正向 Ch1 高噪切换 (`pos_rescue`)"),
        ("R4_Neg_Ch2_Clamp", "`R4` 负向 Ch2 钳位 (`neg_clamp=0`)"),
        ("R3_False_cvm2_Rescued", "`R3` 假 `cvm==2` 误切救援"),
        ("R2_True_cvm2_Outage", "`R2` 判定 Ch1 真故障 (`only2 -> Ch2`)"),
        ("R1_Ch2_Outage_cvm1", "`R1` Ch2 不可用 (`cvm==1 -> Ch1`)"),
    ]:
        r = rp_90[rk]
        md.append(
            f"| {rlbl} | {r['n']:,} | {r['share_pct']:.1f}% | {r['mean_w2_target']:.3f} / {r['mean_w2_smooth']:.3f} | "
            f"{r['mae_ch1']:.3f} | {r['mae_ch2']:.3f} | {r['mae_mix']:.3f} | {r['delta_mae_mix_vs_ch1']:+.3f} | "
            f"**{r['weighted_dmae']:+.3f}** | {r['pct_degraded']:.1f}% |"
        )

    md.extend([
        "",
        "### 2.2 `4-State Strict ∩ DevSQI >= 15` 自主质控口径各规则路径贡献",
        "",
        "| E28 互斥融合规则路径 | 样本数 N | 占比 (%) | `Ch1 MAE` | `Ch2 MAE` | `Mix MAE` | 本区 ΔMAE | **加权总体误差贡献** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for rk, rlbl in [
        ("R6_Clean_Light_Zeroed", "`R6` 干净浅麻护栏命中 (`w2_tgt=0`)"),
        ("R7_Clean_Light_Leaked", "`R7` 浅麻护栏失效泄露 (`mid_clean_w2`)"),
        ("R5_Pos_Inflation_Rescue", "`R5` 正向 Ch1 高噪切换 (`pos_rescue`)"),
        ("R4_Neg_Ch2_Clamp", "`R4` 负向 Ch2 钳位 (`neg_clamp=0`)"),
        ("R3_False_cvm2_Rescued", "`R3` 假 `cvm==2` 误切救援"),
        ("R2_True_cvm2_Outage", "`R2` 判定 Ch1 真故障 (`only2 -> Ch2`)"),
        ("R1_Ch2_Outage_cvm1", "`R1` Ch2 不可用 (`cvm==1 -> Ch1`)"),
    ]:
        r = rp_4s[rk]
        md.append(
            f"| {rlbl} | {r['n']:,} | {r['share_pct']:.1f}% | {r['mae_ch1']:.3f} | {r['mae_ch2']:.3f} | "
            f"{r['mae_mix']:.3f} | {r['delta_mae_mix_vs_ch1']:+.3f} | **{r['weighted_dmae']:+.3f}** |"
        )

    md.extend([
        "",
        "## 3. 为什么 E28 现有的浅麻保护规则没有完全生效？",
        "",
        f"核查 `Train 658` 的 `BIS 60–80 (DevSQI > 90)` 中为什么 `is_clean_light = (gw1 <= 0.55) & (Q1 >= 78)` 漏过如此大比例样本，以及为什么 `pos_rescue` 和 `cvm == 2` 会误切：",
        "",
        f"1. **浅麻判定门 `is_clean_light` 失灵解剖 (`R7` 占总帧 {rp_90['R7_Clean_Light_Leaked']['share_pct']:.1f}%，贡献 {rp_90['R7_Clean_Light_Leaked']['weighted_dmae']:+.3f} BIS)**：",
        f"   - 在全部 `R7` 泄露帧中，仅 **`gw1 > 0.55`（而 `Q1 >= 78`）** 占 **{lg['r7_cause_only_gw_gt055_pct']:.1f}%**；",
        f"   - 仅 **`Q1 < 78.0`（而 `gw1 <= 0.55`）** 占 **{lg['r7_cause_only_q1_lt78_pct']:.1f}%**；",
        f"   - **两者同时不满足** (`gw1 > 0.55 & Q1 < 78`) 占 **{lg['r7_cause_both_pct']:.1f}%**。",
        f"   - **深层物理原因**：① 在 `BIS 60–80` 中 `gw1` 均值达 **{lg['mean_gw1_in_60_80']:.3f}**（中位数 {lg['median_gw1_in_60_80']:.3f}，总计 {lg['pct_gw1_gt055_in_60_80']:.1f}% 帧 `> 0.55`），说明浅麻阶段 `General` 分支仍有较高权重，使单靠 `gw1 <= 0.55` 无法守住浅麻门限；② 在 `Q1 < 78` 样本（占 `{lg['pct_q1_lt78_in_60_80']:.1f}%`）中，`Q1` 均值跌至 **{lg['mean_subscores_q1_lt78']['Q1_total']:.1f}**，主要源于 **`q_spike_pulse` 跌至 {lg['mean_subscores_q1_lt78']['q_spike_pulse']:.1f}** 与 **`q_amp_flat` 跌至 {lg['mean_subscores_q1_lt78']['q_amp_flat']:.1f}**（而 `q_drift={lg['mean_subscores_q1_lt78']['q_drift']:.1f}`, `q_hf_line={lg['mean_subscores_q1_lt78']['q_hf_line']:.1f}`）——根源在于 `artifact_quality.py` 将 `pulse_train` 直接并入 `lead_off_severe`，同时把 `q_amp_flat` 和 `q_spike_pulse` 归零，误把正常浅麻快波/瞬态波形当作电极脱落！",
        f"2. **`pos_inflation_rescue` 正向错误接管解剖 (`R5` 占 {rp_90['R5_Pos_Inflation_Rescue']['share_pct']:.1f}%，贡献 {rp_90['R5_Pos_Inflation_Rescue']['weighted_dmae']:+.3f} BIS)**：",
        f"   - 在 `Dev>90` 的 `R5` 触发帧中，竟有 **{rp_90['R5_Pos_Inflation_Rescue']['pct_degraded']:.1f}%** 帧反而比纯 `Ch1` 更差（`Ch1 MAE = {rp_90['R5_Pos_Inflation_Rescue']['mae_ch1']:.3f}` vs `Ch2 MAE = {rp_90['R5_Pos_Inflation_Rescue']['mae_ch2']:.3f}` vs `Mix MAE = {rp_90['R5_Pos_Inflation_Rescue']['mae_mix']:.3f}`）；",
        f"   - 绕过浅麻保护栏 `pos_light_guard` 的子条件占比：`dc1 = c1_1 - c1_2 >= 1.8`（**{lg['r5_guard_dc1_pct']:.1f}%**）、`gw1 > 0.45`（**{lg['r5_guard_gw_pct']:.1f}%**）、`p47_1 >= -9.0`（**{lg['r5_guard_p47_pct']:.1f}%**）、`Q1 < 78`（**{lg['r5_guard_q1_pct']:.1f}%**）——正常清醒/浅麻阶段高频肌电 `p47_1 >= -9.0`、较高的 `gw1` 与双通道快波特征差异 `dc1 >= 1.8` 大量满足放行条件，实质上架空了浅麻护栏，把温和不对称或肌电活跃帧错误切给严重偏低的 EEG2（本区 `Ch2` 平均比 `Ch1` 低 `10.37 BIS`）！",
        f"3. **`cvm == 2`（伪 Ch1 故障判断：`Dev>90` `R2` 占 {rp_90['R2_True_cvm2_Outage']['share_pct']:.1f}% 贡献 {rp_90['R2_True_cvm2_Outage']['weighted_dmae']:+.3f}；`4-State` `R2` 占 {rp_4s['R2_True_cvm2_Outage']['share_pct']:.1f}% 贡献 {rp_4s['R2_True_cvm2_Outage']['weighted_dmae']:+.3f} BIS)**：",
        f"   - 在 `Dev>90` 高质量段 `BIS 60–80` 触发 `only2 (~cvm==2)` 切给 Ch2 后，**Ch1 实际上远比 Ch2 准**（`Ch1 MAE = {rp_90['R2_True_cvm2_Outage']['mae_ch1']:.3f}` vs `Ch2 MAE = {rp_90['R2_True_cvm2_Outage']['mae_ch2']:.3f}`，`Mix MAE = {rp_90['R2_True_cvm2_Outage']['mae_mix']:.3f}`，退化帧率 **{rp_90['R2_True_cvm2_Outage']['pct_degraded']:.1f}%**）；而在自主质控 `4-State >= 15` 下，`R2` 更是整个区间退步的**第一大单一来源**（占比 {rp_4s['R2_True_cvm2_Outage']['share_pct']:.1f}%，贡献 `+{rp_4s['R2_True_cvm2_Outage']['weighted_dmae']:.3f}` / `{ov['Rule4State_Strict_and_DevSQI_ge15']['delta_mae_mix_vs_ch1']:+.3f}` = **54%**）！",
        f"   - 检查 Ch1 为何在 `Dev>90` 下被 `channel_valid_mask` 踢出：硬物理标志占 `{lg['r2_cvm2_hardbad_pct']:.1f}%`，几乎全部源于 `pulse_train`（**{lg['r2_cvm2_pulse_pct']:.1f}%**）与由其直接触发的 `lead_off_severe`（**{lg['r2_cvm2_leadoff_pct']:.1f}%**，真正平线/脱极仅占极小比例；另 `acute_art={lg['r2_cvm2_acute_pct']:.1f}%`, `drift_bad={lg['r2_cvm2_drift_pct']:.1f}%`）；同时**没有任何硬坏块标记、仅因软规则积分滞回 (`sqi_ch1 < 65`) 触发的比例高达 {lg['r2_cvm2_soft_only_pct']:.1f}%**！这些帧下 `Q1` 子项 **`q_spike_pulse={lg['mean_subscores_cvm2_60_80']['q_spike_pulse']:.1f}`、`q_amp_flat={lg['mean_subscores_cvm2_60_80']['q_amp_flat']:.1f}`** 双重跌穿（`q_drift={lg['mean_subscores_cvm2_60_80']['q_drift']:.1f}`, `q_hf_line={lg['mean_subscores_cvm2_60_80']['q_hf_line']:.1f}`，`Q1` 均分仅 **`{lg['mean_subscores_cvm2_60_80']['Q1_total']:.1f}`**），再次坐实了 `pulse_train -> lead_off_severe` 耦合惩罚及软滞回对正常浅麻 EEG 的误踢！",
        f"4. **权重平滑残余滞后 (`R6/R4/R3` 即使 `w2_tgt=0` 仍有平均 `w2_smooth` 泄露)**：",
        f"   - 即使当前帧已被 `is_clean_light` 或 `neg_clamp` 设为 `w2_tgt = 0.0`，在 `R6` 上仍有 **{rp_90['R6_Clean_Light_Zeroed']['pct_w2_sm_gt05']:.1f}%** 帧因 3.0s 因果 EMA 未退干净导致 `w2_smooth > 0.05`，单独在 `R6` 上产生 **{rp_90['R6_Clean_Light_Zeroed']['weighted_dmae']:+.3f}** 的净退化。",
        "",
        "## 4. 四类退化误差归因总表 (`Train 658, BIS 60–80` 融合退化帧 `|Mix-BIS| > |Ch1-BIS|`)",
        "",
        "| 误差归因类别 | `Dev>90` 触发率 (可重叠) | `Dev>90` 主因独占占比 | 该类平均 ΔMAE (`Mix-Ch1`) | `4-State>=15` 触发率 | `4-State>=15` 主因独占占比 | 核心物理解释 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for ck, clbl, desc in [
        ("C1_Ch2_Low_Bias", "1. EEG2 长期/系统偏低", "Ch2 单路长期比 Ch1 低且低于真实 BIS，只要 w2>0 即拉低输出"),
        ("C2_False_Takeover", "2. EEG2 错误接管/护栏漏放", "Ch1 无硬故障且更准确，却因 pos_rescue / 软cvm2 / 浅麻漏放被分走权重"),
        ("C3_Frequent_Switch", "3. 通道切换频繁/权重波动", "前后 ±10s 内发生通道主辅切换或 w2 快速摆动导致瞬态畸变"),
        ("C4_Dynamic_Asynchrony", "4. 算法响应不同步/滞后", "快速诱导/苏醒阶段 (`|ΔBIS|>=8`) 两路反应不同步或随时间差拖慢跟随"),
    ]:
        md.append(
            f"| **{clbl}** | {fc90['marginal_pct'][ck]:.1f}% | **{fc90['exclusive_pct'][ck]:.1f}%** | "
            f"`{fc90['mean_dmae_when_present'][ck]:+.3f}` | {fc4s['marginal_pct'][ck]:.1f}% | "
            f"**{fc4s['exclusive_pct'][ck]:.1f}%** | {desc} |"
        )

    md.extend([
        "",
        f"- **患者级通道固有偏置事实 (`Train 658, Dev>90 [60-80]`)**：在 {off_s['n_cases']} 例具备足够干净浅麻样本的患者中，单病例 `median(EEG2 - EEG1)` 的总体中位数为 **{off_s['median_case_diff']:+.2f} BIS**、总体均值为 **{off_s['mean_case_diff']:+.2f} BIS**——中位近零但离散度与严重负偏尾极显著：**偏低超 2 点占 {off_s['pct_cases_lt_m2']:.1f}%**（**偏低超 5 点达 {off_s['pct_cases_lt_m5']:.1f}%**，极端病例低至 `-46.6 BIS`），而高于 EEG1 超 2 点占 **{off_s['pct_cases_gt_p2']:.1f}%**。这种重度负偏长尾使 `Dev>90 [60-80]` 全局 `Ch2` 偏置跌至 `-3.24`（`Ch1` 为 `-1.78`），导致盲目保留 `w2 > 0` 在退化帧上出现高度集中的系统性负向拉低（`C1` 在退化帧触发率达 `45.3%`）。",
        "",
        "## 5. 反事实因果剥离实验（不新增任何参数，仅关闭 E28 现有单条规则）",
        "",
        "通过分别屏蔽现有 E28 的单一分支并严格复用剩余流程，量化每条现有机制对 `BIS 60–80` 退化与全局/故障工况的真实因果责任：",
        "",
        "| 反事实关闭对照实验 | `DevSQI>90 [60-80]` MAE (相对E28) | `DevSQI>90 ALL` MAE | `4-State>=15 ALL` MAE | `Ch1Outage cvm=2` MAE | 结论说明 |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ])
    for cfk, cflbl, cfdesc in [
        ("CF0_Baseline_E28", "CF0: 完整 E28 基线", "当前已锁定状态（`Dev>90 [60-80]=4.580`, `Dev>90 ALL=4.485`, `4-State ALL=5.426`, `cvm=2=7.014`）"),
        ("CF3_No_CleanMid_Blend", "CF3: 关闭干净期常态混合 (`mid_clean_w2=0`)", "浅麻改善 `-0.083`（`4.497`），`Dev>90 ALL` 持平（`4.486`），`4-State ALL` 微升 `+0.018`（`5.444`），可直接消除干净期盲目常态混合"),
        ("CF1_No_PosRescue", "CF1: 关闭 `pos_inflation_rescue`", "浅麻改善 `-0.104`（`4.476`），但 **`4-State ALL` 明显恶化 `+0.138`**（`5.564`），证实真实高频干扰区不可弃用，只能收紧浅麻防误触门限"),
        ("CF2_Ignore_Q1_LightGuard", "CF2: 干净浅麻判定不要求 `Q1 >= 78`", "单独放宽几乎无效（`-0.001` 至 `4.579`），因为 `R7` 中高达 `64.5%` 帧同时受阻于 `gw1 > 0.55`，两门必须协同重构"),
        ("CF4_No_Soft_cvm2", "CF4: 关闭软 SQI 滞回切 Ch2（仅硬故障切换）", "浅麻改善 `-0.048`（`4.532`）且 **`Dev>90 ALL` 同步降至 `4.464`（`-0.022`）**；`4-State` `5.457` / `cvm=2` `7.224` 提示需同步解耦 `pulse_train` 误杀"),
        ("CF5_No_Crossfade_EMA", "CF5: 取消 3.0s 权重交叉平滑 EMA", "浅麻与全局均恶化（`+0.019` / `+0.010`），证明平滑本身必要，问题在错给的 `w2_tgt` 与对称拖尾而非平滑本身"),
    ]:
        c = cf[cfk]
        d60 = c["DevSQI_gt90_60_80"]["mae"] - cf["CF0_Baseline_E28"]["DevSQI_gt90_60_80"]["mae"]
        md.append(
            f"| `{cflbl}` | **{c['DevSQI_gt90_60_80']['mae']:.3f}** ({d60:+.3f}) | "
            f"{c['DevSQI_gt90_ALL']['mae']:.3f} | {c['Rule4State_ALL']['mae']:.3f} | "
            f"{c['Ch1Outage_cvm2']['mae']:.3f} | {cfdesc} |"
        )

    md.extend([
        "",
        "## 6. 动态变化阶段（诱导 / 维持 / 苏醒）与双通道响应延迟实测 (`Train 658`)",
        "",
        "### 6.1 `BIS 60–80` 内部按动态斜率拆分 (`DevSQI > 90`)",
        "",
        "| `BIS 60–80` 动态亚型 (`30s窗 ΔBIS`) | 样本占比 | `Ch1 MAE (Bias)` | `Ch2 MAE (Bias)` | `E28 Mix MAE (Bias)` | 融合增损 ΔMAE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pn, plbl in [("STEADY", "平稳过渡 (`|ΔBIS|<=3`)"), ("INDUCTION", "快速诱导下降 (`Δ<=-8`)"), ("EMERGENCE", "快速苏醒上升 (`Δ>=+8`)"), ("MODERATE_CHANGE", "缓变区 (`3<|Δ|<8`)")]:
        ds = dyn_60[pn]
        md.append(
            f"| {plbl} | {ds['share_pct']:.1f}% | {ds['mae_ch1']:.3f} ({ds['bias_ch1']:+.2f}) | "
            f"{ds['mae_ch2']:.3f} ({ds['bias_ch2']:+.2f}) | {ds['mae_mix']:.3f} ({ds['bias_mix']:+.2f}) | **{ds['delta_mae_mix_vs_ch1']:+.3f}** |"
        )

    ind_d = dl["INDUCTION"]
    eme_d = dl["EMERGENCE"]
    md.extend([
        "",
        "### 6.2 跨 60 BIS 清晰诱导与苏醒事件的动态滞后量化（纯时间延迟 vs 幅度偏置解耦）",
        "",
        f"- **快速麻醉诱导下穿 60 事件 (`n = {ind_d.get('n_events', 0)} 次`)**：",
        f"  - 穿过 `BIS = 60` 阈值的时间延迟（相对商业 BIS，`>0` 表示滞后）：EEG1 中位延迟 **{ind_d['median_cross60_delay_s']['Ch1']:+.1f}s**（均值 {ind_d['mean_cross60_delay_s']['Ch1']:+.1f}s），EEG2 为 **{ind_d['median_cross60_delay_s']['Ch2']:+.1f}s**（均值 {ind_d['mean_cross60_delay_s']['Ch2']:+.1f}s），E28 融合为 **{ind_d['median_cross60_delay_s']['E28_Mix']:+.1f}s**；",
        f"  - 去除两路稳态高度偏置后的纯波形相位延迟 (`demeaned lag`)：EEG1 均值 **{ind_d['demeaned_phase_lag_s']['Ch1_mean']:+.2f}s** vs EEG2 均值 **{ind_d['demeaned_phase_lag_s']['Ch2_mean']:+.2f}s** vs E28 融合均值 **{ind_d['demeaned_phase_lag_s']['E28_Mix_mean']:+.2f}s**。",
        f"- **术后苏醒恢复上穿 60 事件 (`n = {eme_d.get('n_events', 0)} 次`)**：",
        f"  - 穿过 `BIS = 60` 阈值的表观延迟：EEG1 中位 **{eme_d['median_cross60_delay_s']['Ch1']:+.1f}s**（均值 {eme_d['mean_cross60_delay_s']['Ch1']:+.1f}s），EEG2 中位 **{eme_d['median_cross60_delay_s']['Ch2']:+.1f}s**（均值 {eme_d['mean_cross60_delay_s']['Ch2']:+.1f}s），E28 融合 **{eme_d['median_cross60_delay_s']['E28_Mix']:+.1f}s**；",
        f"  - 去偏置后的纯波形相位滞后 (`demeaned lag`)：EEG1 均值 **{eme_d['demeaned_phase_lag_s']['Ch1_mean']:+.2f}s** vs EEG2 均值 **{eme_d['demeaned_phase_lag_s']['Ch2_mean']:+.2f}s** vs E28 融合 **{eme_d['demeaned_phase_lag_s']['E28_Mix_mean']:+.2f}s**。",
        "",
        "## 7. E29-A 总结论：指导 E29-B / E29-C 的三项精确证据",
        "",
        f"1. **`BIS 60–80` 退步（`Dev>90` `{ov['DevSQI_gt90']['delta_mae_mix_vs_ch1']:+.3f}`, `4-State Strict >= 15` `{ov['Rule4State_Strict_and_DevSQI_ge15']['delta_mae_mix_vs_ch1']:+.3f}`）的精确责任已锁定，无需改动 OpenIBIS / E28-1 核心算法**：",
        f"   - **`Dev>90` 口径 (`+0.309 BIS`) 呈三源均分格局**：(a) **`R7` 浅麻护栏失效泄露**（占 `{rp_90['R7_Clean_Light_Leaked']['share_pct']:.1f}%`，贡献 **`{rp_90['R7_Clean_Light_Leaked']['weighted_dmae']:+.3f}`**），主因 `64.5%` 仅卡在 `gw1 > 0.55`、`30.1%` 仅卡在 `Q1 < 78`（单独改 `Q1` 在 CF2 中仅动 `-0.001`，必须两门协同）；(b) **`R2` 伪 `cvm==2` 误切**（占 `{rp_90['R2_True_cvm2_Outage']['share_pct']:.1f}%`，贡献 **`{rp_90['R2_True_cvm2_Outage']['weighted_dmae']:+.3f}`**）；(c) **`R5` 正向接管误触发**（占 `{rp_90['R5_Pos_Inflation_Rescue']['share_pct']:.1f}%`，贡献 **`{rp_90['R5_Pos_Inflation_Rescue']['weighted_dmae']:+.3f}`**，退化率 `71.2%`）。",
        f"   - **`4-State Strict >= 15` 全监测面 (`+0.532 BIS`) 中 `R2` 伪 `cvm==2` 占主导（`+0.287`, 占总退步 54%！）**：根源一在于 **`pulse_train` (`46.1%`) 被直接并入 `lead_off_severe` (`47.4%`)**，双重归零 `q_spike_pulse`（`45.9`）与 `q_amp_flat`（`49.5`）并把 `Q1` 压垮至 `17.6`；根源二在于 `35.1%` 帧没有任何硬坏块却仅因软滞回 (`sqi_ch1 < 65`) 被踢给更差的 Ch2。反事实 `CF4` 证明关闭软 `cvm==2` 可使 `Dev>90 [60-80]` 降 `-0.048` 且 **`Dev>90 ALL` 同步降至 `4.464`**！",
        "2. **两路差异与动态滞后定量实锤（幅度负偏主导苏醒/浅麻退化，纯相位差仅诱导显著不同）**：",
        f"   - `Dev>90 [60-80]` 动态亚型中，`EMERGENCE` 占 `7.5%`（`Ch1 7.334 -> Mix 7.935`, `ΔMAE = +0.601`, 负偏 `-4.54 -> -5.42`）、`INDUCTION` 占 `6.0%`（`ΔMAE = +0.703`）；跨 60 事件中，苏醒期两路去偏置纯相位滞后几乎一致（Ch1 `{eme_d['demeaned_phase_lag_s']['Ch1_mean']:+.2f}s` vs Ch2 `{eme_d['demeaned_phase_lag_s']['Ch2_mean']:+.2f}s`），但 `E28 Mix` 滞后翻倍至 **`{eme_d['demeaned_phase_lag_s']['E28_Mix_mean']:+.2f}s`**；诱导期因 Ch2 基准平均低 ~`2.5 BIS`，其下穿 60 表观超前（`{ind_d['median_cross60_delay_s']['Ch2']:+.1f}s` vs Ch1 `{ind_d['median_cross60_delay_s']['Ch1']:+.1f}s`），去偏置相位滞后 Ch2 `{ind_d['demeaned_phase_lag_s']['Ch2_mean']:+.2f}s` vs Ch1 `{ind_d['demeaned_phase_lag_s']['Ch1_mean']:+.2f}s`、`Mix {ind_d['demeaned_phase_lag_s']['E28_Mix_mean']:+.2f}s`。双通道来回切换（退化帧 `C3` 占 `14.3% / 21.2%`）叠加负偏尾 Ch2 拖低苏醒上升段。",
        "3. **进入 E29-B（双通道可靠性判断与动态融合重构）的三条清晰无调参路线**（待确认后设计）：",
        "   - **取消干净区强制混入 (`mid_clean_w2 -> 0`, 反事实 CF3 `-0.083`)**，并重设计浅麻状态门（解决 `gw1 > 0.55` 与 `Q1 < 78` 双盲区），使真双路平稳好信号时无条件锁定低偏置 `Ch1`；",
        "   - **解耦 `artifact_quality.py` 中 `pulse_train` 对 `lead_off_severe` 的强绑定，并收敛软 `cvm==2` 滞回切路条件**，消除正常浅麻快波与瞬态波形触发的 `R2` 伪接管；",
        "   - **收紧正向 `pos_inflation_rescue` 的客观噪信实证门槛（特别是 `dc1 = c1_1 - c1_2 >= 1.8` / `gw1 > 0.45` / `p47_1 >= -9.0` 在正常浅麻区的穿透）**，仅在 Ch1 存在真实高频污染或故障时快速接管，同时保留 4-State 高噪救回与真 `cvm==2` 兜底能力。",
        "",
        "## 8. 诊断可视化图表",
        "",
        "- `figures/e29a_rule_path_attribution.png`",
        "- `figures/e29a_four_class_and_ch2_offset.png`",
        "- `figures/e29a_dynamic_transition_lag.png`",
        "",
    ])
    out_md.write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e29a"
    fig_dir = rep_dir / "figures"
    if "--replot-from-json" in sys.argv:
        res = json.loads((rep_dir / "e29a_audit_results.json").read_text(encoding="utf-8"))
        _plot_e29a_figures(fig_dir, res)
        _write_e29a_report(rep_dir / "E29A_浅麻醉误差定位与动态响应归因报告.md", res)
        print(f"[E29-A] Replotted figures and report from existing JSON -> {rep_dir}", flush=True)
        return

    t0 = time.perf_counter()
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    e28_cfg = E28Config.from_json(DEFAULT_E28_CONFIG_PATH)
    e11_cfg = json.loads(Path(CFG_DEFAULT).read_text(encoding="utf-8"))
    smap = load_subject_map(Path(e11_cfg["data"]["nas_clinical_csv"]))

    print("[E29-A] Loading Train 658 (strictly zero access to Val 141 / Blind 300)...", flush=True)
    cols = list(dict.fromkeys(["bis", "dev_sqi", "dev_sr", *EEG_ONLY_INFERENCE_COLS]))
    d = load_vista_reconstruct_split(CACHE_V1_DEFAULT, "train", smap, cols=cols, allow_blind_split=False)

    n_cases = int(d["n_cases"])
    n_subjects = int(d["n_subjects"])
    n_epochs = int(len(d["bis"]))
    print(f"[E29-A] Loaded Train: {n_cases} cases / {n_subjects} subjects / {n_epochs:,} epochs", flush=True)

    v2_out = infer_v2_from_eeg_dict(d, locked_v2, return_internals=True)
    f_e28 = infer_e28_from_v2_outputs(
        d,
        v2_out,
        locked_v2,
        e28_cfg,
        enable_sed_zone_emg=True,
        use_e28_curves=True,
        use_e28_fusion=True,
    )

    # Extract lightweight diagnostic vectors and free large dicts immediately to fit comfortably in RAM
    caseid = d["caseid"]
    seg = d["seg"]
    bis = d["bis"]
    sqi = d["dev_sqi"]
    sr = d["dev_sr"]
    seg_elapsed_s = d["seg_elapsed_s"]
    p47_1 = np.nan_to_num(d["pow_47_63_db_ch1"], nan=-15.0).astype(np.float32)
    p47_2 = np.nan_to_num(d["pow_47_63_db_ch2"], nan=-15.0).astype(np.float32)
    corr12 = np.nan_to_num(d["ch1_ch2_corr_2s"], nan=0.5).astype(np.float32)
    std1 = np.nan_to_num(d["std_2s_ch1"], nan=0.0).astype(np.float32)
    std2 = np.nan_to_num(d["std_2s_ch2"], nan=0.0).astype(np.float32)

    intern = v2_out["internals"]
    c1_1 = intern["c1_1"].astype(np.float32)
    c1_2 = intern["c1_2"].astype(np.float32)
    c2_1 = intern["c2_1"].astype(np.float32)
    c2_2 = intern["c2_2_in"].astype(np.float32)
    sig1 = intern["ch1_signals"]
    hard_phys1 = _build_hard_phys1_mask(d, sig1, e28_cfg.fusion)
    sig1_lead_off = np.asarray(sig1["lead_off_severe"], dtype=bool)
    sig1_pulse = np.asarray(sig1["pulse_train"], dtype=bool)
    sig1_drift = np.asarray(sig1["drift_bad"], dtype=bool)
    sig1_acute = np.asarray(sig1["acute_art"], dtype=bool)
    sig1_hard_bad = np.asarray(sig1["hard_bad"], dtype=bool)
    del d, v2_out, intern, sig1

    y1 = f_e28["e28_ch1_only"]
    y2 = f_e28["e28_ch2_only"]
    y_mix = f_e28["bis_final"]
    m1_raw = f_e28["m1_raw"]
    m2_raw = f_e28["m2_raw"]
    gw1 = np.nan_to_num(f_e28["gw1"], nan=1.0).astype(np.float32)
    w2_tgt = f_e28["w2_target"]
    w2_sm = f_e28["w2"]
    q1 = f_e28["Q1"].astype(np.float32)
    q2 = f_e28["Q2"].astype(np.float32)
    q1_sub = {k: np.asarray(v, dtype=np.float32) for k, v in f_e28["Q1_subscores"].items()}
    sqi_state = f_e28["valid_state"]
    cvm = f_e28["channel_valid_mask"]
    sw = f_e28["switch_events"]
    pos_rescue = f_e28["pos_inflation_rescue"]
    neg_clamp = f_e28["neg_ch2_clamp"]
    false_cvm2 = f_e28["false_cvm2_rescue"]
    del f_e28
    gc.collect()

    print("[E29-A] Extracted diagnostic vectors cleanly; computing attributions...", flush=True)
    warm = (seg_elapsed_s >= 120.0) & np.isfinite(bis) & np.isfinite(y1) & np.isfinite(y2) & np.isfinite(y_mix)
    sqi_ok = np.isfinite(sqi)
    in_60_80 = (bis >= 60.0) & (bis < 80.0)

    eval_scopes: Dict[str, np.ndarray] = {
        "DevSQI_gt90": warm & sqi_ok & (sqi > 90.0),
        "Rule4State_Strict_and_DevSQI_ge15": warm & sqi_ok & (sqi >= 15.0) & (sqi_state == SQI_STATE_VALID_GOOD),
        "DevSQI_ge15": warm & sqi_ok & (sqi >= 15.0),
    }

    # 1. Overview table inside BIS 60-80
    overview = {
        sname: _eval_mask_summary(y1, y2, y_mix, bis, w2_tgt, w2_sm, smask & in_60_80, int(np.sum(smask & in_60_80)))
        for sname, smask in eval_scopes.items()
    }

    # 2. Mutually-exclusive rule paths matching exact E28 priority order
    f1 = np.isfinite(m1_raw)
    f2 = np.isfinite(m2_raw)
    v1_cvm = (cvm & 1) != 0
    v2_cvm = (cvm & 2) != 0
    only2 = (~v1_cvm) & v2_cvm & f2

    r_ch2_outage = v1_cvm & (~v2_cvm) & f1 & (~only2)
    r_true_cvm2 = only2 & (~false_cvm2)
    r_false_cvm2 = only2 & false_cvm2
    normal_base = ~(r_ch2_outage | only2 | (~f1) | (~f2))
    r_neg_clamp = normal_base & neg_clamp
    r_pos_rescue = normal_base & (~neg_clamp) & pos_rescue
    fcfg = e28_cfg.fusion
    is_clean_light = (gw1 <= fcfg.gw_light_thresh) & (q1 >= fcfg.q1_clean_light_min)
    r_clean_zero = normal_base & (~neg_clamp) & (~pos_rescue) & is_clean_light
    r_clean_leak = normal_base & (~neg_clamp) & (~pos_rescue) & (~is_clean_light)

    regime_masks = {
        "R6_Clean_Light_Zeroed": r_clean_zero,
        "R7_Clean_Light_Leaked": r_clean_leak,
        "R5_Pos_Inflation_Rescue": r_pos_rescue,
        "R4_Neg_Ch2_Clamp": r_neg_clamp,
        "R3_False_cvm2_Rescued": r_false_cvm2,
        "R2_True_cvm2_Outage": r_true_cvm2,
        "R1_Ch2_Outage_cvm1": r_ch2_outage,
    }
    rule_paths: Dict[str, Any] = {}
    for sname in ("DevSQI_gt90", "Rule4State_Strict_and_DevSQI_ge15"):
        base_m = eval_scopes[sname] & in_60_80
        tot = int(np.sum(base_m))
        rule_paths[sname] = {
            rk: _eval_mask_summary(y1, y2, y_mix, bis, w2_tgt, w2_sm, base_m & rm, tot)
            for rk, rm in regime_masks.items()
        }

    # 3. Audit why E28 existing guards failed/leaked inside Dev>90 [60-80]
    m90_60 = eval_scopes["DevSQI_gt90"] & in_60_80
    r7_m = m90_60 & r_clean_leak
    r5_m = m90_60 & r_pos_rescue
    r2_m = m90_60 & r_true_cvm2
    q1_low_m = m90_60 & (q1 < fcfg.q1_clean_light_min)
    gw_hi = gw1 > fcfg.gw_light_thresh
    q1_lo = q1 < fcfg.q1_clean_light_min

    def _mean_subscores(mask: np.ndarray) -> Dict[str, float]:
        if np.sum(mask) == 0:
            return {k: 0.0 for k in ["q_amp_flat", "q_drift", "q_spike_pulse", "q_hf_line", "q_continuity", "Q1_total"]}
        out = {k: float(np.mean(q1_sub[k][mask])) for k in ["q_amp_flat", "q_drift", "q_spike_pulse", "q_hf_line", "q_continuity"]}
        out["Q1_total"] = float(np.mean(q1[mask]))
        return out

    dc1 = np.nan_to_num(c1_1, nan=-22.0) - np.nan_to_num(c1_2, nan=-22.0)
    light_guard_audit = {
        "mean_gw1_in_60_80": float(np.mean(gw1[m90_60])),
        "median_gw1_in_60_80": float(np.median(gw1[m90_60])),
        "pct_gw1_gt055_in_60_80": float(100.0 * np.mean(gw_hi[m90_60])),
        "pct_q1_lt78_in_60_80": float(100.0 * np.mean(q1_lo[m90_60])),
        "r7_cause_only_gw_gt055_pct": float(100.0 * np.mean((gw_hi & (~q1_lo))[r7_m])) if np.sum(r7_m) else 0.0,
        "r7_cause_only_q1_lt78_pct": float(100.0 * np.mean(((~gw_hi) & q1_lo)[r7_m])) if np.sum(r7_m) else 0.0,
        "r7_cause_both_pct": float(100.0 * np.mean((gw_hi & q1_lo)[r7_m])) if np.sum(r7_m) else 0.0,
        "r5_guard_gw_pct": float(100.0 * np.mean(gw1[r5_m] > fcfg.pos_light_gw_thresh)) if np.sum(r5_m) else 0.0,
        "r5_guard_p47_pct": float(100.0 * np.mean(p47_1[r5_m] >= fcfg.pos_light_p47_min)) if np.sum(r5_m) else 0.0,
        "r5_guard_dc1_pct": float(100.0 * np.mean(dc1[r5_m] >= fcfg.pos_light_dc1_min)) if np.sum(r5_m) else 0.0,
        "r5_guard_q1_pct": float(100.0 * np.mean(q1[r5_m] < fcfg.pos_light_q1_max)) if np.sum(r5_m) else 0.0,
        "r2_cvm2_leadoff_pct": float(100.0 * np.mean(sig1_lead_off[r2_m])) if np.sum(r2_m) else 0.0,
        "r2_cvm2_pulse_pct": float(100.0 * np.mean(sig1_pulse[r2_m])) if np.sum(r2_m) else 0.0,
        "r2_cvm2_drift_pct": float(100.0 * np.mean(sig1_drift[r2_m])) if np.sum(r2_m) else 0.0,
        "r2_cvm2_acute_pct": float(100.0 * np.mean(sig1_acute[r2_m])) if np.sum(r2_m) else 0.0,
        "r2_cvm2_hardbad_pct": float(100.0 * np.mean(sig1_hard_bad[r2_m])) if np.sum(r2_m) else 0.0,
        "r2_cvm2_soft_only_pct": float(100.0 * np.mean(~sig1_hard_bad[r2_m])) if np.sum(r2_m) else 0.0,
        "mean_subscores_all_60_80": _mean_subscores(m90_60),
        "mean_subscores_q1_lt78": _mean_subscores(q1_low_m),
        "mean_subscores_cvm2_60_80": _mean_subscores(r2_m),
    }

    # 4. User-requested 4-Class Error Attribution on Fusion-Degraded Frames (|y_mix - bis| > |y1 - bis|)
    d30 = causal_shift_epochs(bis, caseid, seg, -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(bis, caseid, seg, 30)
    slope_ok = np.isfinite(d30)
    rapid_change = slope_ok & (np.abs(d30) >= 8.0)
    sw_near = _rolling_any_window(sw, caseid, seg, half_win_epochs=20)  # +-10s
    w2_slew = np.abs(w2_sm - causal_shift_epochs(w2_sm, caseid, seg, 10)) > 0.15

    ae1_all = np.abs(y1 - bis)
    aem_all = np.abs(y_mix - bis)
    d_ae = aem_all - ae1_all

    # Physical definitions of the 4 degradation causes:
    c1_ch2_low = (y2 < y1 - 1.0) & (y2 < bis - 1.0) & (w2_sm > 0.02)
    c2_false_takeover = (~hard_phys1) & (ae1_all < np.abs(y2 - bis)) & (w2_sm > 0.02) & (pos_rescue | only2 | r_clean_leak | (w2_tgt == 0.0))
    c3_freq_switch = sw_near | w2_slew
    y1_step15 = np.abs(y1 - causal_shift_epochs(y1, caseid, seg, 30))
    y2_step15 = np.abs(y2 - causal_shift_epochs(y2, caseid, seg, 30))
    c4_dyn_async = rapid_change | ((np.abs(y1 - y2) >= 3.0) & np.isfinite(y1_step15) & np.isfinite(y2_step15) & (y1_step15 > y2_step15 + 2.0))

    four_class_res: Dict[str, Any] = {}
    for sname in ("DevSQI_gt90", "Rule4State_Strict_and_DevSQI_ge15"):
        deg_m = eval_scopes[sname] & in_60_80 & (d_ae > 0.0)
        nd = int(np.sum(deg_m))
        p_c1 = c1_ch2_low[deg_m]
        p_c2 = c2_false_takeover[deg_m]
        p_c3 = c3_freq_switch[deg_m]
        p_c4 = c4_dyn_async[deg_m]
        # Exclusive hierarchy prioritizing dynamic/switching events and concrete wrong takeover/low bias cleanly:
        e_c4 = p_c4
        e_c3 = (~e_c4) & p_c3
        e_c2 = (~e_c4) & (~e_c3) & p_c2
        e_c1 = (~e_c4) & (~e_c3) & (~e_c2) & p_c1
        four_class_res[sname] = {
            "n_degraded": nd,
            "marginal_pct": {
                "C1_Ch2_Low_Bias": float(100.0 * np.mean(p_c1)),
                "C2_False_Takeover": float(100.0 * np.mean(p_c2)),
                "C3_Frequent_Switch": float(100.0 * np.mean(p_c3)),
                "C4_Dynamic_Asynchrony": float(100.0 * np.mean(p_c4)),
            },
            "exclusive_pct": {
                "C1_Ch2_Low_Bias": float(100.0 * np.mean(e_c1)),
                "C2_False_Takeover": float(100.0 * np.mean(e_c2)),
                "C3_Frequent_Switch": float(100.0 * np.mean(e_c3)),
                "C4_Dynamic_Asynchrony": float(100.0 * np.mean(e_c4)),
                "Unclassified_Small_Mix": float(100.0 * np.mean(~(e_c1 | e_c2 | e_c3 | e_c4))),
            },
            "mean_dmae_when_present": {
                "C1_Ch2_Low_Bias": float(np.mean(d_ae[deg_m][p_c1])) if np.any(p_c1) else 0.0,
                "C2_False_Takeover": float(np.mean(d_ae[deg_m][p_c2])) if np.any(p_c2) else 0.0,
                "C3_Frequent_Switch": float(np.mean(d_ae[deg_m][p_c3])) if np.any(p_c3) else 0.0,
                "C4_Dynamic_Asynchrony": float(np.mean(d_ae[deg_m][p_c4])) if np.any(p_c4) else 0.0,
            },
        }
    del ae1_all, aem_all, d_ae, y1_step15, y2_step15, sw_near, w2_slew

    # 5. Case-level y2 - y1 baseline offset inside BIS 60-80 (DevSQI > 90, cases with >= 100 frames)
    u_cases = np.unique(caseid[m90_60])
    case_meds = []
    for cid in u_cases:
        cm = m90_60 & (caseid == cid)
        if np.sum(cm) >= 100:
            case_meds.append(float(np.median(y2[cm] - y1[cm])))
    case_meds_arr = np.sort(np.asarray(case_meds, dtype=np.float64))
    case_ch2_minus_ch1_60_80 = {
        "n_cases": int(len(case_meds_arr)),
        "median_case_diff": float(np.median(case_meds_arr)),
        "mean_case_diff": float(np.mean(case_meds_arr)),
        "pct_cases_lt_m2": float(100.0 * np.mean(case_meds_arr <= -2.0)),
        "pct_cases_lt_m5": float(100.0 * np.mean(case_meds_arr <= -5.0)),
        "pct_cases_gt_p2": float(100.0 * np.mean(case_meds_arr >= 2.0)),
        "case_medians_sorted": case_meds_arr.tolist(),
    }

    # 6. Counterfactual existing-rule shutdowns (ZERO new parameters!)
    m_90_all = eval_scopes["DevSQI_gt90"]
    m_90_60 = m_90_all & in_60_80
    m_4s_all = eval_scopes["Rule4State_Strict_and_DevSQI_ge15"]
    m_cvm2 = warm & sqi_ok & (sqi >= 15.0) & (cvm == 2)

    q_ratio = np.clip((np.maximum(q2, 1.0) / np.maximum(q1, 1.0)) ** fcfg.q_weight_power, 0.20, 3.0)
    dp47 = p47_1 - p47_2
    dc2 = np.nan_to_num(c2_1, nan=-28.0) - np.nan_to_num(c2_2, nan=-28.0)
    sev_dc2 = np.clip((dc2 - (fcfg.pos_dc2_thresh - fcfg.pos_ramp_dc2_offset)) / max(fcfg.pos_ramp_dc2_span, 1e-6), 0.0, 1.0)
    sev_dp47 = np.clip((dp47 - (fcfg.pos_dp47_thresh - fcfg.pos_ramp_dp47_offset)) / max(fcfg.pos_ramp_dp47_span, 1e-6), 0.0, 1.0)
    pos_w = fcfg.pos_max_weight * sev_dc2 * sev_dp47
    rescue_w = np.where(gw1 <= fcfg.rescue_gw_light, fcfg.rescue_w2_light, fcfg.rescue_w2_deep)

    def _build_cf_w2(*, mid_w2: float, use_pos: bool, ignore_q1_in_light: bool, allow_soft_cvm2: bool) -> np.ndarray:
        cl_light = (gw1 <= fcfg.gw_light_thresh) if ignore_q1_in_light else ((gw1 <= fcfg.gw_light_thresh) & (q1 >= fcfg.q1_clean_light_min))
        w = np.where(cl_light, fcfg.light_clean_w2, np.clip(mid_w2 * q_ratio, 0.0, fcfg.clean_w2_cap))
        if use_pos:
            w = np.where(pos_rescue, np.maximum(w, pos_w), w)
        w = np.where(neg_clamp, 0.0, w)
        if allow_soft_cvm2:
            w = np.where(only2 & (~false_cvm2), 1.0, np.where(false_cvm2, rescue_w, w))
        else:
            # Soft-only cvm==2 stays at base weight w rather than forcing 1.0
            w = np.where(only2 & hard_phys1, 1.0, np.where(only2 & (~hard_phys1) & false_cvm2, rescue_w, w))
        w = np.where(v1_cvm & (~v2_cvm) & f1, 0.0, w)
        w = np.where(~f2, 0.0, np.where(~f1, 1.0, w))
        return w

    cf_specs = [
        ("CF0_Baseline_E28", w2_tgt, True),
        ("CF3_No_CleanMid_Blend", _build_cf_w2(mid_w2=0.0, use_pos=True, ignore_q1_in_light=False, allow_soft_cvm2=True), True),
        ("CF1_No_PosRescue", _build_cf_w2(mid_w2=fcfg.mid_clean_w2, use_pos=False, ignore_q1_in_light=False, allow_soft_cvm2=True), True),
        ("CF2_Ignore_Q1_LightGuard", _build_cf_w2(mid_w2=fcfg.mid_clean_w2, use_pos=True, ignore_q1_in_light=True, allow_soft_cvm2=True), True),
        ("CF4_No_Soft_cvm2", _build_cf_w2(mid_w2=fcfg.mid_clean_w2, use_pos=True, ignore_q1_in_light=False, allow_soft_cvm2=False), True),
        ("CF5_No_Crossfade_EMA", w2_tgt, False),
    ]
    cf_res: Dict[str, Any] = {}
    for cfk, w_tgt_c, use_cf_ema in cf_specs:
        yp_c, _ = _eval_blend_from_w2(
            w_tgt_c,
            m1_raw,
            m2_raw,
            caseid,
            seg,
            crossfade_tau_sec=float(fcfg.crossfade_tau_sec),
            output_ema_tau_sec=float(fcfg.output_ema_tau_sec),
            apply_crossfade=use_cf_ema,
        )
        if cfk == "CF0_Baseline_E28":
            max_diff_repro = float(np.nanmax(np.abs(yp_c[warm] - y_mix[warm])))
            print(f"[E29-A] CF0 exact E28 replay max abs diff = {max_diff_repro:.3e}", flush=True)
        cf_res[cfk] = {
            "DevSQI_gt90_60_80": compute_basic_metrics(yp_c[m_90_60], bis[m_90_60]),
            "DevSQI_gt90_ALL": compute_basic_metrics(yp_c[m_90_all], bis[m_90_all]),
            "Rule4State_ALL": compute_basic_metrics(yp_c[m_4s_all], bis[m_4s_all]),
            "Ch1Outage_cvm2": compute_basic_metrics(yp_c[m_cvm2], bis[m_cvm2]),
        }
    del q_ratio, dp47, dc2, sev_dc2, sev_dp47, pos_w, rescue_w

    # 7. Dynamic phases inside BIS 60-80 + Induction/Emergence lag measurement
    tot_90_60 = max(int(np.sum(m90_60 & slope_ok)), 1)
    dyn_strata_60 = {
        pn: _eval_mask_summary(y1, y2, y_mix, bis, w2_tgt, w2_sm, m90_60 & slope_ok & pmask, tot_90_60)
        for pn, pmask in [
            ("STEADY", np.abs(d30) <= 3.0),
            ("MODERATE_CHANGE", (np.abs(d30) > 3.0) & (np.abs(d30) < 8.0)),
            ("INDUCTION", d30 <= -8.0),
            ("EMERGENCE", d30 >= 8.0),
        ]
    }
    print("[E29-A] Computing event-aligned Induction & Emergence lag trajectories...", flush=True)
    transition_lag = _compute_transition_lag_metrics(bis, y1, y2, y_mix, m1_raw, m2_raw, caseid, seg, sqi, warm)

    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e29a"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "experiment": "E29-A Light-Sedation (BIS 60-80) & Transition Lag Root-Cause Audit (Train 658 ONLY)",
        "cohort": {"n_cases": n_cases, "n_subjects": n_subjects, "n_epochs": n_epochs, "n_warm": int(np.sum(warm))},
        "bis_60_80_overview": overview,
        "bis_60_80_rule_paths": rule_paths,
        "light_guard_audit": light_guard_audit,
        "four_class_degradation": four_class_res,
        "case_ch2_minus_ch1_60_80": case_ch2_minus_ch1_60_80,
        "counterfactuals": cf_res,
        "dynamic_strata_60_80_gt90": dyn_strata_60,
        "transition_lag": transition_lag,
    }
    save_json_clean(rep_dir / "e29a_audit_results.json", res)
    _plot_e29a_figures(fig_dir, res)
    _write_e29a_report(rep_dir / "E29A_浅麻醉误差定位与动态响应归因报告.md", res)
    print(f"[E29-A] Audit completed cleanly in {time.perf_counter() - t0:.1f}s -> {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
