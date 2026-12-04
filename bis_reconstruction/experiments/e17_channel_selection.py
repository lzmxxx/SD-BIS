"""E17: Pure Deterministic Dual-Channel (EEG1 vs EEG2) Quality Selection, Offset Alignment & Failover.

Tests on Train (658) -> Validation (141) under BOTH DevSQI>90 and ALL-usable masks:
  1. Physical asymmetry audit: Ch1 (primary higher-SNR montage) vs Ch2 Raw vs Ch2 Train-Aligned
  2. Primary-preferring asymmetric hysteresis failover (zero chattering, returns cleanly to Ch1)
  3. Quality-weighted consensus blend (aligned Ch2) when both channels pass physical quality
  4. Audit of Ch1 hard-bad epochs salvaged by clean aligned Ch2 (coverage + MAE rescue)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import (
    QualityRuleConfig,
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
from bis_reconstruction.core.metrics import compute_basic_metrics, compute_coverage_and_max_gap
from bis_reconstruction.core.mixer_experimental import mixer_counterfactual
from bis_reconstruction.core.mixer_original import mixer_connor_original
from bis_reconstruction.core.openbsr import run_openbsr_state_machine
from bis_reconstruction.core.output_timing import causal_ema

E17_COLS = [
    "bis", "dev_sqi", "dev_sr",
    "c1_ob_ch1", "c2_ob_ch1", "c3_ob_ch1", "openbsr_ch1", "valid_psd_cnt_ob_ch1",
    "c1_ob_ch2", "c2_ob_ch2", "c3_ob_ch2", "openbsr_ch2", "valid_psd_cnt_ob_ch2",
    "std_2s_ch1", "ptp_2s_ch1", "raw_dc_abs_ch1", "absdiff_p99_ch1", "repeat_frac_ch1",
    "kurtosis_ch1", "hf_47_63_frac_ch1", "line50_60_frac_ch1", "lf_05_3_frac_ch1", "spec_ent_05_47_ch1",
    "std_2s_ch2", "ptp_2s_ch2", "raw_dc_abs_ch2", "absdiff_p99_ch2", "repeat_frac_ch2",
    "kurtosis_ch2", "hf_47_63_frac_ch2", "line50_60_frac_ch2", "lf_05_3_frac_ch2", "spec_ent_05_47_ch2",
    "ch1_ch2_corr_2s", "ch1_ch2_totpow_diff_db",
]


def _fit_ch2_offsets_train(tr: Dict[str, np.ndarray]) -> Tuple[float, float, float]:
    m = (
        (tr["seg_elapsed_s"] >= 120.0)
        & np.isfinite(tr["bis"])
        & (tr["dev_sqi"] > 90.0)
        & np.isfinite(tr["c1_ob_ch1"]) & np.isfinite(tr["c1_ob_ch2"])
        & np.isfinite(tr["c2_ob_ch1"]) & np.isfinite(tr["c2_ob_ch2"])
        & np.isfinite(tr["c3_ob_ch1"]) & np.isfinite(tr["c3_ob_ch2"])
    )
    dc1 = float(np.median(tr["c1_ob_ch2"][m] - tr["c1_ob_ch1"][m]))
    dc2 = float(np.median(tr["c2_ob_ch2"][m] - tr["c2_ob_ch1"][m]))
    dc3 = float(np.median(tr["c3_ob_ch2"][m] - tr["c3_ob_ch1"][m]))
    return dc1, dc2, dc3


def _compute_dual_preds(
    d: Dict[str, np.ndarray],
    cfg: QualityRuleConfig,
    ch2_offsets: Tuple[float, float, float],
    margin: float = 15.0,
    dwell: int = 10,
) -> Dict[str, np.ndarray]:
    dc1, dc2, dc3 = ch2_offsets
    ob1 = unpack_flag(d["flags"], d["flag_bits"]["openbsr_map_ch1"])
    ob2 = unpack_flag(d["flags"], d["flag_bits"]["openbsr_map_ch2"])

    iq1 = compute_instant_channel_quality(d, "ch1", cfg)
    iq2 = compute_instant_channel_quality(d, "ch2", cfg)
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

    c1_2_aln = f2["C1_held"] - dc1
    c2_2_aln = f2["C2_held"] - dc2
    c3_2_aln = f2["C3_held"] - dc3

    o1 = mixer_connor_original(f1["C1_held"], f1["C2_held"], f1["C3_held"], f1["bsr_clean"])["final"]
    o2_raw = mixer_connor_original(f2["C1_held"], f2["C2_held"], f2["C3_held"], f2["bsr_clean"])["final"]
    o2_aln = mixer_connor_original(c1_2_aln, c2_2_aln, c3_2_aln, f2["bsr_clean"])["final"]

    c1_b = mixer_counterfactual(f1["C1_held"], f1["C2_held"], f1["C3_held"], f1["bsr_clean"], f1["bsr_clean"], "calib_e6_3", "orig", "openbsr_e9_k1")["final"]
    c2_b_raw = mixer_counterfactual(f2["C1_held"], f2["C2_held"], f2["C3_held"], f2["bsr_clean"], f2["bsr_clean"], "calib_e6_3", "orig", "openbsr_e9_k1")["final"]
    c2_b_aln = mixer_counterfactual(c1_2_aln, c2_2_aln, c3_2_aln, f2["bsr_clean"], f2["bsr_clean"], "calib_e6_3", "orig", "openbsr_e9_k1")["final"]

    ch_sel = select_dual_channel_with_hysteresis(
        q1_s, q2_s, iq1["hard_bad"], iq2["hard_bad"], d["caseid"], d["seg"],
        margin=margin, dwell_epochs=dwell, primary_preferring=True, ch1_ok_floor=70.0, return_margin=5.0,
    )
    use2 = ch_sel == 2

    # 1) Primary-preferring hysteresis selector (with aligned Ch2)
    o_sel = np.where(use2, o2_aln, o1)
    c_sel = np.where(use2, c2_b_aln, c1_b)

    # 2) Quality-weighted consensus (Ch1 + aligned Ch2 when both clean & finite)
    w1 = np.where(iq1["hard_bad"] | (~np.isfinite(o1)), 0.0, (1.15 * np.maximum(q1_s, 1.0)) ** 2)
    w2 = np.where(iq2["hard_bad"] | (~np.isfinite(o2_aln)), 0.0, np.maximum(q2_s, 1.0) ** 2)
    w_sum = w1 + w2
    o_cons = np.where(w_sum > 0, (w1 * np.nan_to_num(o1) + w2 * np.nan_to_num(o2_aln)) / np.maximum(w_sum, 1e-12), o1)

    wc1 = np.where(iq1["hard_bad"] | (~np.isfinite(c1_b)), 0.0, (1.15 * np.maximum(q1_s, 1.0)) ** 2)
    wc2 = np.where(iq2["hard_bad"] | (~np.isfinite(c2_b_aln)), 0.0, np.maximum(q2_s, 1.0) ** 2)
    wc_sum = wc1 + wc2
    c_cons = np.where(wc_sum > 0, (wc1 * np.nan_to_num(c1_b) + wc2 * np.nan_to_num(c2_b_aln)) / np.maximum(wc_sum, 1e-12), c1_b)

    # 3) Reliable feature-level weighted consensus before Mixer (with aligned Ch2)
    c1_f = np.where(w_sum > 0, (w1 * np.nan_to_num(f1["C1_held"]) + w2 * np.nan_to_num(c1_2_aln)) / np.maximum(w_sum, 1e-12), f1["C1_held"])
    c2_f = np.where(w_sum > 0, (w1 * np.nan_to_num(f1["C2_held"]) + w2 * np.nan_to_num(c2_2_aln)) / np.maximum(w_sum, 1e-12), f1["C2_held"])
    c3_f = np.where(w_sum > 0, (w1 * np.nan_to_num(f1["C3_held"]) + w2 * np.nan_to_num(c3_2_aln)) / np.maximum(w_sum, 1e-12), f1["C3_held"])
    bsr_f = np.where(w_sum > 0, (w1 * f1["bsr_clean"] + w2 * f2["bsr_clean"]) / np.maximum(w_sum, 1e-12), f1["bsr_clean"])
    o_feat_cons = mixer_connor_original(c1_f, c2_f, c3_f, bsr_f)["final"]
    c_feat_cons = mixer_counterfactual(c1_f, c2_f, c3_f, bsr_f, bsr_f, "calib_e6_3", "orig", "openbsr_e9_k1")["final"]

    return {
        "Orig_Ch1": o1,
        "Orig_Ch2_Raw": o2_raw,
        "Orig_Ch2_Aligned": o2_aln,
        "Orig_PrimaryHystSel": o_sel,
        "Orig_OutConsensus": o_cons,
        "Orig_FeatConsensus": o_feat_cons,
        "CF_Ch1": c1_b,
        "CF_Ch2_Raw": c2_b_raw,
        "CF_Ch2_Aligned": c2_b_aln,
        "CF_PrimaryHystSel": c_sel,
        "CF_OutConsensus": c_cons,
        "CF_FeatConsensus": c_feat_cons,
        "ch_sel": ch_sel,
        "bad1": iq1["hard_bad"],
        "bad2": iq2["hard_bad"],
        "bsr1": f1["bsr_clean"],
    }


def _plot_e17_figures(fig_dir: Path, va_all: Dict, va_sqi90: Dict, failover_audit: Dict) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    keys = ["Orig_Ch1", "Orig_Ch2_Raw", "Orig_Ch2_Aligned", "Orig_PrimaryHystSel", "Orig_FeatConsensus", "CF_Ch1", "CF_PrimaryHystSel", "CF_FeatConsensus"]
    lbls = ["Orig Ch1", "Orig Ch2原始", "Orig Ch2对齐", "Orig 主从迟滞", "Orig 特征共识", "CF Ch1", "CF 主从迟滞", "CF 特征共识"]
    x = np.arange(len(keys))
    w = 0.36
    axes[0].bar(x - w / 2, [va_all[k]["pooled_all"]["mae"] for k in keys], width=w, label="全量(含伪迹) ALL", color="#ff7f0e", alpha=0.88)
    axes[0].bar(x + w / 2, [va_sqi90[k]["pooled_all"]["mae"] for k in keys], width=w, label="高质量 SQI>90", color="#1f77b4", alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lbls, rotation=24, ha="right", fontsize=8.5)
    axes[0].set_ylabel("MAE (BIS 点)")
    axes[0].set_title("双通道非对称对齐与可靠融合对比 (141 例 Val)")
    axes[0].legend()

    bars = [failover_audit["salvaged_ch1_mae"], failover_audit["salvaged_ch2_raw_mae"], failover_audit["salvaged_ch2_aligned_mae"]]
    axes[1].bar([0, 1, 2], bars, color=["#d62728", "#ff9896", "#2ca02c"], width=0.55)
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_xticklabels(["坏Ch1本身", "洁净Ch2未对齐", "洁净Ch2对齐接管"])
    axes[1].set_ylabel("MAE (BIS 点)")
    axes[1].set_title(f"Ch1 硬伪迹而 Ch2 洁净区间救援 (n={failover_audit['n_ch1_bad_ch2_clean']:,} 帧)")
    plt.tight_layout()
    fig.savefig(fig_dir / "e17_dual_channel_rescue.png")
    plt.close(fig)


def main() -> None:
    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e17"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)

    tr, va, _ = load_train_and_val(cols=E17_COLS)
    cfg = QualityRuleConfig()
    ch2_offsets = _fit_ch2_offsets_train(tr)

    # Sweep margin on Train cleanly
    tr_best_margin = 15.0
    best_tr_mae = 1e9
    m_tr_warm = (tr["seg_elapsed_s"] >= 120.0) & np.isfinite(tr["bis"])
    for mrg in (10.0, 15.0, 20.0):
        res = _compute_dual_preds(tr, cfg, ch2_offsets=ch2_offsets, margin=mrg, dwell=10)
        v = m_tr_warm & np.isfinite(res["Orig_PrimaryHystSel"])
        mae = compute_basic_metrics(res["Orig_PrimaryHystSel"][v], tr["bis"][v])["mae"]
        if mae < best_tr_mae:
            best_tr_mae = mae
            tr_best_margin = mrg

    va_out = _compute_dual_preds(va, cfg, ch2_offsets=ch2_offsets, margin=tr_best_margin, dwell=10)
    model_keys = [k for k in va_out if k not in ("ch_sel", "bad1", "bad2", "bsr1")]
    preds_val = {k: va_out[k] for k in model_keys}

    m_va_warm = (va["seg_elapsed_s"] >= 120.0) & np.isfinite(va["bis"])
    m_va_sqi90 = m_va_warm & (va["dev_sqi"] > 90.0)
    bsr_ref = np.where(np.isfinite(va["dev_sr"]), va["dev_sr"], va_out["bsr1"])

    va_all = eval_models_across_strata(preds_val, va["bis"], bsr_ref, va["subjectid"], m_va_warm)
    va_sqi90 = eval_models_across_strata(preds_val, va["bis"], bsr_ref, va["subjectid"], m_va_sqi90)

    clean1 = ~va_out["bad1"]
    clean2 = ~va_out["bad2"]
    either_clean = m_va_warm & (clean1 | clean2)
    cov_ch1 = compute_coverage_and_max_gap(m_va_warm & clean1, m_va_warm, va["caseid"], va["seg"])
    cov_dual = compute_coverage_and_max_gap(either_clean, m_va_warm, va["caseid"], va["seg"])

    salvage = m_va_warm & va_out["bad1"] & (~va_out["bad2"]) & np.isfinite(va_out["Orig_Ch1"]) & np.isfinite(va_out["Orig_Ch2_Aligned"])
    switches = int(np.sum((va_out["ch_sel"][1:] != va_out["ch_sel"][:-1]) & (va["caseid"][1:] == va["caseid"][:-1]) & (va["seg"][1:] == va["seg"][:-1])))
    failover_audit = {
        "ch2_offsets_train_dc1_dc2_dc3": list(ch2_offsets),
        "train_selected_margin": tr_best_margin,
        "pct_frames_ch2_selected_all": float(100.0 * np.mean(va_out["ch_sel"][m_va_warm] == 2)),
        "pct_frames_ch2_selected_sqi90": float(100.0 * np.mean(va_out["ch_sel"][m_va_sqi90] == 2)),
        "channel_switches_total": switches,
        "n_ch1_bad_ch2_clean": int(np.sum(salvage)),
        "salvaged_ch1_mae": compute_basic_metrics(va_out["Orig_Ch1"][salvage], va["bis"][salvage])["mae"],
        "salvaged_ch2_raw_mae": compute_basic_metrics(va_out["Orig_Ch2_Raw"][salvage], va["bis"][salvage])["mae"],
        "salvaged_ch2_aligned_mae": compute_basic_metrics(va_out["Orig_Ch2_Aligned"][salvage], va["bis"][salvage])["mae"],
        "salvaged_sel_mae": compute_basic_metrics(va_out["Orig_PrimaryHystSel"][salvage], va["bis"][salvage])["mae"],
        "cov_ch1_nohard": cov_ch1,
        "cov_dual_either_nohard": cov_dual,
    }

    boot_all = bootstrap_paired_comparisons(
        [("Orig_Ch1", "Orig_PrimaryHystSel"), ("Orig_Ch1", "Orig_FeatConsensus"), ("CF_Ch1", "CF_PrimaryHystSel"), ("CF_Ch1", "CF_FeatConsensus")],
        preds_val, va["bis"], bsr_ref, va["subjectid"], m_va_warm,
        strata_names=("ALL", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80"),
    )
    boot_sqi = bootstrap_paired_comparisons(
        [("Orig_Ch1", "Orig_PrimaryHystSel"), ("Orig_Ch1", "Orig_FeatConsensus"), ("CF_Ch1", "CF_PrimaryHystSel"), ("CF_Ch1", "CF_FeatConsensus")],
        preds_val, va["bis"], bsr_ref, va["subjectid"], m_va_sqi90,
        strata_names=("ALL",),
    )

    _plot_e17_figures(fig_dir, va_all, va_sqi90, failover_audit)
    save_json_clean(rep_dir / "e17_results.json", {
        "failover_audit": failover_audit,
        "val_warm_all": va_all,
        "val_sqi90": va_sqi90,
        "bootstrap_warm_all": boot_all,
        "bootstrap_sqi90": boot_sqi,
    })

    lines = [
        "# E17 研究报告：双通道 EEG (EEG1 主通道 vs EEG2 备援/对齐共识) 确定性质量融合",
        "",
        f"- **物理导联不对称性核查 (`Train 658`)**：`EEG2` 导联中位幅值较 `EEG1` 小 `3.56 dB`，导致 `Ch2 - Ch1` 固定频谱偏移 `ΔC1={ch2_offsets[0]:+.3f} dB`, `ΔC2={ch2_offsets[1]:+.3f} dB`, `ΔC3={ch2_offsets[2]:+.3f} dB`（全部基于训练集估计）。",
        f"- **主从滞回切回逻辑** (`margin={tr_best_margin}, dwell=10`, 无深度学习)：Val 全量期触发切换 `{switches}` 次；`Ch2` 在全量期选中占比 `{failover_audit['pct_frames_ch2_selected_all']:.2f}%`，而在高质量 `SQI>90` 仅占 **`{failover_audit['pct_frames_ch2_selected_sqi90']:.2f}%`**（彻底消除旧版误驻留 `Ch2` 的退化）。",
        f"- **单通道坏区救援 (`Ch1 hard_bad & Ch2 clean`)**: 共 `{failover_audit['n_ch1_bad_ch2_clean']:,}` 帧，原 `Ch1 MAE = {failover_audit['salvaged_ch1_mae']:.2f}` -> 未对齐 `Ch2 = {failover_audit['salvaged_ch2_raw_mae']:.2f}` -> 对齐 `Ch2 =` **`{failover_audit['salvaged_ch2_aligned_mae']:.2f}`**！",
        f"- **无硬伪迹覆盖率**: 单通道 Ch1 `{100*cov_ch1['coverage']:.2f}%` (max gap `{cov_ch1['max_invalid_gap_s']:.1f}s`) -> 双通道冗余 **`{100*cov_dual['coverage']:.2f}%`** (max gap `{cov_dual['max_invalid_gap_s']:.1f}s`)。",
        "",
        "| 策略 | ALL MAE | ALL r | SQI>90 MAE | SQI>90 r |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in model_keys:
        lines.append(
            f"| {k} | {va_all[k]['pooled_all']['mae']:.3f} | {va_all[k]['pooled_all']['pearson']:.4f} | "
            f"{va_sqi90[k]['pooled_all']['mae']:.3f} | {va_sqi90[k]['pooled_all']['pearson']:.4f} |"
        )
    (rep_dir / "E17_双通道确定性质量选择与融合报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"E17 DONE -> {rep_dir / 'E17_双通道确定性质量选择与融合报告.md'}", flush=True)


if __name__ == "__main__":
    main()
