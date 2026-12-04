"""E18: Pure Deterministic Rule-Based SQI State Machine (Zero ML / Deep Learning).

Replaces the deprecated ResMLP Self-SQI with transparent, deterministic physical
quality rules + Schmitt-trigger hysteresis gate calibrated strictly on Train (658),
comparing BOTH pure 1-channel physical Rule-SQI and dual-channel (+spatial corr)
Rule-SQI across MAE vs Coverage vs Max Gap vs True-Isoelectric Retention on Val (141).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import (
    QualityRuleConfig,
    compute_deterministic_sqi,
    select_dual_channel_with_hysteresis,
)
from bis_reconstruction.core.eval_helpers import load_train_and_val, save_json_clean, setup_mpl
from bis_reconstruction.core.io_loader import unpack_flag
from bis_reconstruction.core.metrics import compute_basic_metrics, compute_coverage_and_max_gap
from bis_reconstruction.core.mixer_experimental import mixer_counterfactual
from bis_reconstruction.core.mixer_original import mixer_connor_original
from bis_reconstruction.core.openbsr import run_openbsr_state_machine

E18_COLS = [
    "bis", "dev_sqi", "dev_sr",
    "c1_ob_ch1", "c2_ob_ch1", "c3_ob_ch1", "openbsr_ch1", "valid_psd_cnt_ob_ch1",
    "c1_ob_ch2", "c2_ob_ch2", "c3_ob_ch2", "openbsr_ch2", "valid_psd_cnt_ob_ch2",
    "std_2s_ch1", "ptp_2s_ch1", "raw_dc_abs_ch1", "absdiff_p99_ch1", "repeat_frac_ch1",
    "kurtosis_ch1", "hf_47_63_frac_ch1", "line50_60_frac_ch1", "lf_05_3_frac_ch1", "spec_ent_05_47_ch1",
    "std_2s_ch2", "ptp_2s_ch2", "raw_dc_abs_ch2", "absdiff_p99_ch2", "repeat_frac_ch2",
    "kurtosis_ch2", "hf_47_63_frac_ch2", "line50_60_frac_ch2", "lf_05_3_frac_ch2", "spec_ent_05_47_ch2",
    "ch1_ch2_corr_2s",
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
    return (
        float(np.median(tr["c1_ob_ch2"][m] - tr["c1_ob_ch1"][m])),
        float(np.median(tr["c2_ob_ch2"][m] - tr["c2_ob_ch1"][m])),
        float(np.median(tr["c3_ob_ch2"][m] - tr["c3_ob_ch1"][m])),
    )


def _eval_operating_point(
    name: str,
    mask: np.ndarray,
    universe: np.ndarray,
    d: Dict[str, np.ndarray],
    orig_pred: np.ndarray,
    cf_pred: np.ndarray,
) -> Dict[str, object]:
    m_o = mask & np.isfinite(orig_pred) & np.isfinite(d["bis"])
    m_c = mask & np.isfinite(cf_pred) & np.isfinite(d["bis"])
    cov = compute_coverage_and_max_gap(mask, universe, d["caseid"], d["seg"])
    iso_u = universe & np.isfinite(d["dev_sr"]) & (d["dev_sr"] > 30.0) & (d["dev_sqi"] > 90.0)
    iso_ret = float(np.mean(mask[iso_u])) if np.any(iso_u) else float("nan")
    bad_u = universe & np.isfinite(d["dev_sqi"]) & (d["dev_sqi"] < 50.0)
    bad_rej = float(1.0 - np.mean(mask[bad_u])) if np.any(bad_u) else float("nan")
    return {
        "name": name,
        "coverage": cov,
        "orig": compute_basic_metrics(orig_pred[m_o], d["bis"][m_o]),
        "cf_ba": compute_basic_metrics(cf_pred[m_c], d["bis"][m_c]),
        "isoelectric_retention": iso_ret,
        "devsqi_lt50_rejection": bad_rej,
    }


def _plot_e18_figures(fig_dir: Path, pts: List[Dict]) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    pts_1ch = [p for p in pts if p["name"].startswith("Rule1ch_")]
    pts_2ch = [p for p in pts if p["name"].startswith("Rule2ch_")]
    dev_pts = [p for p in pts if p["name"].startswith("DevSQI_")]

    axes[0].plot(
        [100 * p["coverage"]["coverage"] for p in pts_1ch],
        [p["orig"]["mae"] for p in pts_1ch],
        "o-", lw=2.2, color="#1f77b4", label="单通道纯规则 Rule-SQI (Orig+OpenBSR)"
    )
    axes[0].plot(
        [100 * p["coverage"]["coverage"] for p in pts_2ch],
        [p["cf_ba"]["mae"] for p in pts_2ch],
        "s-", lw=2.2, color="#2ca02c", label="双通道共识+物理Rule-SQI (CF_BA)"
    )
    for p in dev_pts:
        axes[0].scatter([100 * p["coverage"]["coverage"]], [p["cf_ba"]["mae"]], marker="*", s=150, color="#d62728", zorder=5)
        axes[0].annotate(p["name"], (100 * p["coverage"]["coverage"], p["cf_ba"]["mae"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    for p in pts_2ch:
        axes[0].annotate(p["name"].replace("Rule2ch_", ""), (100 * p["coverage"]["coverage"], p["cf_ba"]["mae"]), fontsize=7.5, xytext=(-14, -11), textcoords="offset points")
    axes[0].set_xlabel("时间覆盖率 Coverage (%)")
    axes[0].set_ylabel("Validation MAE (BIS 点)")
    axes[0].set_title("确定性传统 SQI 状态机的 MAE-覆盖率 Pareto 曲线 (141 例 Val)")
    axes[0].legend(fontsize=8.5)

    show_pts = pts_1ch + pts_2ch[-3:]
    axes[1].bar(
        range(len(show_pts)),
        [100 * p["isoelectric_retention"] for p in show_pts],
        width=0.38, label="真抑制/等电点保留率 (DevSR>30 & SQI>90)", color="#17becf"
    )
    axes[1].bar(
        np.arange(len(show_pts)) + 0.38,
        [100 * p["devsqi_lt50_rejection"] for p in show_pts],
        width=0.38, label="商业低质区间剔除率 (DevSQI<50)", color="#ff7f0e"
    )
    axes[1].set_xticks(np.arange(len(show_pts)) + 0.19)
    axes[1].set_xticklabels([p["name"] for p in show_pts], rotation=22, ha="right", fontsize=7.8)
    axes[1].set_ylabel("百分比 (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("物理规则对等电点脑电保真与商业伪迹拦截性能")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(fig_dir / "e18_pareto_and_safety.png")
    plt.close(fig)


def main() -> None:
    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e18"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)

    tr, va, _ = load_train_and_val(cols=E18_COLS)
    dc1, dc2, dc3 = _fit_ch2_offsets_train(tr)

    def _prepare(d: Dict[str, np.ndarray]):
        ob1 = unpack_flag(d["flags"], d["flag_bits"]["openbsr_map_ch1"])
        ob2 = unpack_flag(d["flags"], d["flag_bits"]["openbsr_map_ch2"])
        base_cfg = QualityRuleConfig()
        s1 = compute_deterministic_sqi(d, "ch1", base_cfg)
        s2 = compute_deterministic_sqi(d, "ch2", base_cfg)
        f1 = run_openbsr_state_machine(
            d["caseid"], d["seg"], ob1, d["openbsr_ch1"], d["valid_psd_cnt_ob_ch1"],
            d["c1_ob_ch1"], d["c2_ob_ch1"], d["c3_ob_ch1"], invalid_bsr_mask=s1["hard_bad"],
        )
        f2 = run_openbsr_state_machine(
            d["caseid"], d["seg"], ob2, d["openbsr_ch2"], d["valid_psd_cnt_ob_ch2"],
            d["c1_ob_ch2"], d["c2_ob_ch2"], d["c3_ob_ch2"], invalid_bsr_mask=s2["hard_bad"],
        )
        c1_2_aln = f2["C1_held"] - dc1
        c2_2_aln = f2["C2_held"] - dc2
        c3_2_aln = f2["C3_held"] - dc3

        w1 = np.where(s1["hard_bad"] | (~np.isfinite(f1["C2_held"])), 0.0, (1.15 * np.maximum(s1["sqi"], 1.0)) ** 2)
        w2 = np.where(s2["hard_bad"] | (~np.isfinite(c2_2_aln)), 0.0, np.maximum(s2["sqi"], 1.0) ** 2)
        w_sum = w1 + w2
        c1_f = np.where(w_sum > 0, (w1 * np.nan_to_num(f1["C1_held"]) + w2 * np.nan_to_num(c1_2_aln)) / np.maximum(w_sum, 1e-12), f1["C1_held"])
        c2_f = np.where(w_sum > 0, (w1 * np.nan_to_num(f1["C2_held"]) + w2 * np.nan_to_num(c2_2_aln)) / np.maximum(w_sum, 1e-12), f1["C2_held"])
        c3_f = np.where(w_sum > 0, (w1 * np.nan_to_num(f1["C3_held"]) + w2 * np.nan_to_num(c3_2_aln)) / np.maximum(w_sum, 1e-12), f1["C3_held"])
        bsr_f = np.where(w_sum > 0, (w1 * f1["bsr_clean"] + w2 * f2["bsr_clean"]) / np.maximum(w_sum, 1e-12), f1["bsr_clean"])

        orig_ch1 = mixer_connor_original(f1["C1_held"], f1["C2_held"], f1["C3_held"], f1["bsr_clean"])["final"]
        cf_ch1 = mixer_counterfactual(f1["C1_held"], f1["C2_held"], f1["C3_held"], f1["bsr_clean"], f1["bsr_clean"], "calib_e6_3", "orig", "openbsr_e9_k1")["final"]
        orig_dual = mixer_connor_original(c1_f, c2_f, c3_f, bsr_f)["final"]
        cf_dual = mixer_counterfactual(c1_f, c2_f, c3_f, bsr_f, bsr_f, "calib_e6_3", "orig", "openbsr_e9_k1")["final"]
        return orig_ch1, cf_ch1, orig_dual, cf_dual

    _, _, orig_tr, cf_tr = _prepare(tr)
    orig_ch1_va, cf_ch1_va, orig_va, cf_va = _prepare(va)

    u_tr = (tr["seg_elapsed_s"] >= 120.0) & np.isfinite(tr["bis"])
    u_va = (va["seg_elapsed_s"] >= 120.0) & np.isfinite(va["bis"])

    thresholds = [
        ("Loose(55/45)", 55.0, 45.0),
        ("Bal(70/60)", 70.0, 60.0),
        ("Std(78/68)", 78.0, 68.0),
        ("Strict(85/75)", 85.0, 75.0),
        ("High(90/82)", 90.0, 82.0),
    ]

    pts_tr: List[Dict] = []
    pts_va: List[Dict] = []
    for short_lbl, g_hi, g_lo in thresholds:
        cfg_1ch = QualityRuleConfig(gate_enter=g_hi, gate_exit=g_lo, use_dual_corr=False)
        cfg_2ch = QualityRuleConfig(gate_enter=g_hi, gate_exit=g_lo, use_dual_corr=True)
        for split_d, univ, o_d, c_d, dst in ((tr, u_tr, orig_tr, cf_tr, pts_tr), (va, u_va, orig_va, cf_va, pts_va)):
            r1 = compute_deterministic_sqi(split_d, "ch1", cfg_1ch)
            dst.append(_eval_operating_point(f"Rule1ch_{short_lbl}", univ & r1["gate"], univ, split_d,
                                             orig_ch1_va if split_d is va else o_d, cf_ch1_va if split_d is va else c_d))
            r1_2 = compute_deterministic_sqi(split_d, "ch1", cfg_2ch)
            r2_2 = compute_deterministic_sqi(split_d, "ch2", cfg_2ch)
            ch = select_dual_channel_with_hysteresis(
                r1_2["sqi"], r2_2["sqi"], r1_2["hard_bad"], r2_2["hard_bad"], split_d["caseid"], split_d["seg"]
            )
            gate_dual = np.where(ch == 2, r2_2["gate"], r1_2["gate"])
            dst.append(_eval_operating_point(f"Rule2ch_{short_lbl}", univ & gate_dual, univ, split_d, o_d, c_d))

    pts_va.append(_eval_operating_point("All_Unfiltered_Dual", u_va, u_va, va, orig_va, cf_va))
    pts_va.append(_eval_operating_point("DevSQI_ge75_Ch1", u_va & (va["dev_sqi"] >= 75.0), u_va, va, orig_ch1_va, cf_ch1_va))
    pts_va.append(_eval_operating_point("DevSQI_gt90_Ch1", u_va & (va["dev_sqi"] > 90.0), u_va, va, orig_ch1_va, cf_ch1_va))
    pts_va.append(_eval_operating_point("DevSQI_gt90_Dual", u_va & (va["dev_sqi"] > 90.0), u_va, va, orig_va, cf_va))

    _plot_e18_figures(fig_dir, pts_va)
    save_json_clean(rep_dir / "e18_results.json", {"train_pareto": pts_tr, "validation_pareto": pts_va})

    lines = [
        "# E18 研究报告：纯确定性传统质量评估 (Rule-SQI) 与覆盖率 Pareto 权衡",
        "",
        "> **严格约束遵守**：本报告彻底抛弃历史 PyTorch `ResMLP` Self-SQI，完全采用可解释微伏/频谱熵/低频 `1/f` 比例与施密特迟滞门控状态机（0 个黑盒神经网络参数），并在 `Train` 到 `Validation` 独立检验覆盖率、最长盲区、真等电点保留率与商业低质剔除率。",
        "",
        "## Validation (141 例) 覆盖率 vs 误差 vs 最长连续盲区",
        "",
        "| 质量控制方案 | 覆盖率 | 最长盲区 (s) | Orig+OpenBSR MAE (r) | CF_BA MAE (r) | 真抑制保留率 | DevSQI<50 剔除率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in pts_va:
        cov = p["coverage"]
        lines.append(
            f"| {p['name']} | {100*cov['coverage']:.2f}% | {cov['max_invalid_gap_s']:.1f} | "
            f"{p['orig']['mae']:.3f} ({p['orig']['pearson']:.4f}) | "
            f"{p['cf_ba']['mae']:.3f} ({p['cf_ba']['pearson']:.4f}) | "
            f"{100*p['isoelectric_retention']:.2f}% | {100*p['devsqi_lt50_rejection']:.2f}% |"
        )
    (rep_dir / "E18_纯确定性SQI与覆盖率报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"E18 DONE -> {rep_dir / 'E18_纯确定性SQI与覆盖率报告.md'}", flush=True)


if __name__ == "__main__":
    main()
