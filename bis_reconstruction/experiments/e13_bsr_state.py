"""E13: OpenBSR Agreement, Hypothesis H1 (Paper vs OpenBSR Spectral Masking), and FSM Study.

Answers rigorously on Train (658) & Validation (141):
  1. OpenBSR vs DevSR exact agreement, lag, and physical causes of false positives.
  2. Hypothesis H1: Does excluding OpenBSR-flagged suppressed epochs (vs simple <=5 uV)
     inside logPowerRatios() stop C2 elevation in 20-40 BSR>0?
  3. Sustained isoelectric state (valid_psd_cnt == 0 / G=NaN) hold vs NaN blackout.
  4. Within-patient BSR onset trajectories [-60s .. +120s] relative to DevSR > 0.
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

from bis_reconstruction.core.artifact_quality import QualityRuleConfig, compute_instant_channel_quality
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
from bis_reconstruction.core.mixer_original import bsr_score_orig, bsr_weight_orig, mixer_connor_original
from bis_reconstruction.core.openbsr import run_openbsr_state_machine


E13_COLS = [
    "bis", "dev_sqi", "dev_sr", "dev_emg",
    "c1_p_ch1", "c2_p_ch1", "c3_p_ch1",
    "c1_ob_ch1", "c2_ob_ch1", "c3_ob_ch1",
    "simple_bsr_ch1", "openbsr_ch1", "ob_trend_ch1", "valid_psd_cnt_ob_ch1",
    "std_2s_ch1", "ptp_2s_ch1", "raw_dc_abs_ch1", "absdiff_p99_ch1",
    "repeat_frac_ch1", "kurtosis_ch1", "hf_47_63_frac_ch1", "line50_60_frac_ch1", "lf_05_3_frac_ch1",
]


def _sr_metrics(pred_sr: np.ndarray, true_sr: np.ndarray, mask: np.ndarray) -> Dict[str, object]:
    m = mask & np.isfinite(pred_sr) & np.isfinite(true_sr) & (true_sr >= 0.0) & (true_sr <= 100.0)
    base = compute_basic_metrics(pred_sr[m], true_sr[m])
    ps, ts = pred_sr[m], true_sr[m]
    base["within1"] = float(np.mean(np.abs(ps - ts) <= 1.0))
    base["within2"] = float(np.mean(np.abs(ps - ts) <= 2.0))
    ts0 = ts == 0.0
    tspos = ts > 0.0
    base["fp_rate_when_devsr0"] = float(np.mean(ps[ts0] > 1.0)) if np.any(ts0) else float("nan")
    base["fn_rate_when_devsrgt0"] = float(np.mean(ps[tspos] == 0.0)) if np.any(tspos) else float("nan")
    if np.any(tspos):
        base["pos_only"] = compute_basic_metrics(ps[tspos], ts[tspos])
    else:
        base["pos_only"] = {}
    return base


def _mixer_with_fsm(c1, c2, c3, bsr, sed_mode="orig", gen_mode="orig", bsr_mode="openbsr_orig"):
    """Compute mixer forcing bsrWeight==1 output directly even when held C1/C2/C3 is NaN at start."""
    if sed_mode == "orig" and gen_mode == "orig" and bsr_mode == "openbsr_orig":
        res = mixer_connor_original(c1, c2, c3, bsr)
    else:
        res = mixer_counterfactual(c1, c2, c3, bsr, bsr, sed_mode, gen_mode, bsr_mode)
    final = res["final"].copy()
    bw = res["bsr_weight"]
    bs = res["bsr_score"]
    # Pure physical rule: when BSR >= 50 (bw == 1), output depends purely on bsr_score (no NaN * 0 poison)
    full_bsr = np.isfinite(bs) & np.isfinite(bw) & (bw >= 1.0 - 1e-12)
    final = np.where(full_bsr & (~np.isfinite(final)), bs, final)
    res["final"] = final
    return res


def _compute_onset_trajectories(d: Dict[str, np.ndarray], mask_quality: np.ndarray) -> Dict[str, np.ndarray]:
    """Track median +/- IQR across DevSR 0 -> >0 transitions inside contiguous segments."""
    pre_ep, post_ep = 120, 240  # -60s to +120s @ 0.5s
    caseid, seg = d["caseid"], d["seg"]
    bis, dev_sr = d["bis"], d["dev_sr"]
    ob_sr, simp_sr = d["openbsr_ch1"], d["simple_bsr_ch1"]
    c2_p, c2_ob = d["c2_p_ch1"], d["c2_ob_ch1"]
    c1_p, c1_ob = d["c1_p_ch1"], d["c1_ob_ch1"]

    chg = np.flatnonzero((caseid[1:] != caseid[:-1]) | (seg[1:] != seg[:-1])) + 1
    starts = np.r_[0, chg]
    ends = np.r_[chg, len(caseid)]

    events = {k: [] for k in ("bis", "dev_sr", "openbsr", "simple_bsr", "c2_p", "c2_ob", "c1_p", "c1_ob")}
    seen_cases = set()
    for s, e in zip(starts, ends):
        if e - s < pre_ep + post_ep + 10:
            continue
        sub_sr = dev_sr[s:e]
        for j in range(pre_ep, (e - s) - post_ep):
            i = s + j
            if not (np.isfinite(sub_sr[j]) and sub_sr[j] > 0.0):
                continue
            # Require at least 45s prior DevSR == 0 & sustained DevSR > 0 afterward (true onset!)
            prior = dev_sr[i - 90 : i]
            after = dev_sr[i : i + 30]
            if np.all(np.isfinite(prior)) and np.max(prior) == 0.0 and np.nanmean(after > 0) > 0.8 and mask_quality[i]:
                cid = int(caseid[i])
                if cid in seen_cases:
                    continue
                seen_cases.add(cid)
                sl = slice(i - pre_ep, i + post_ep + 1)
                events["bis"].append(bis[sl])
                events["dev_sr"].append(dev_sr[sl])
                events["openbsr"].append(ob_sr[sl])
                events["simple_bsr"].append(simp_sr[sl])
                events["c2_p"].append(c2_p[sl])
                events["c2_ob"].append(c2_ob[sl])
                events["c1_p"].append(c1_p[sl])
                events["c1_ob"].append(c1_ob[sl])
                break

    t_axis = np.arange(-pre_ep, post_ep + 1) * 0.5
    out = {"t_rel_s": t_axis, "n_events": len(events["bis"])}
    for k, mats in events.items():
        if not mats:
            out[f"{k}_med"] = np.full_like(t_axis, np.nan)
            out[f"{k}_q25"] = np.full_like(t_axis, np.nan)
            out[f"{k}_q75"] = np.full_like(t_axis, np.nan)
        else:
            m = np.vstack(mats)
            out[f"{k}_med"] = np.nanmedian(m, axis=0)
            out[f"{k}_q25"] = np.nanpercentile(m, 25, axis=0)
            out[f"{k}_q75"] = np.nanpercentile(m, 75, axis=0)
    return out


def _plot_e13_figures(fig_dir: Path, va_res: Dict, onset: Dict, d_val: Dict, m_sqi90: np.ndarray) -> List[Path]:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []

    # Figure 1: Paper-BSRmap vs OpenBSR-BSRmap H1 test on Validation
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    strata_keys = ["ALL", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80"]
    labels = ["全部", "20-40\n(BSR=0)", "20-40\n(BSR>0)", "40-60", "60-80"]
    x = np.arange(len(labels))
    w = 0.2
    models = [
        ("Orig_PaperMap", "原版 + PaperMap", "#6c757d"),
        ("Orig_OpenBSRMap", "原版 + OpenBSRMap", "#1f77b4"),
        ("Orig_OpenBSRMap_FSM", "原版 + OpenBSRMap + 状态机Hold", "#17becf"),
        ("CF_BA_PaperMap", "CF(CalibSed+OrigGen+E9k1)+PaperMap", "#ff7f0e"),
        ("CF_BA_OpenBSRMap", "CF(CalibSed+OrigGen+E9k1)+OpenBSRMap", "#2ca02c"),
    ]
    w = 0.16
    for idx, (mkey, lbl, col) in enumerate(models):
        vals = [va_res["models"][mkey]["strata"][sk]["mae"] for sk in strata_keys]
        axes[0].bar(x + (idx - 2) * w, vals, width=w, label=lbl, color=col, alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("MAE (BIS 点)")
    axes[0].set_title("H1 分层对比：logPowerRatios 掩码与状态机对 MAE 的影响 (Val SQI>90)")
    axes[0].legend(fontsize=8)

    # Panel 2: C2_p vs C2_ob median across DevSR bins inside BIS 0-45
    sr_bins = [("0", (d_val["dev_sr"] == 0)), ("(0,2]", (d_val["dev_sr"] > 0) & (d_val["dev_sr"] <= 2)),
               ("(2,5]", (d_val["dev_sr"] > 2) & (d_val["dev_sr"] <= 5)), ("(5,15]", (d_val["dev_sr"] > 5) & (d_val["dev_sr"] <= 15)),
               ("(15,50]", (d_val["dev_sr"] > 15) & (d_val["dev_sr"] <= 50))]
    bx = np.arange(len(sr_bins))
    c2_p_med, c2_ob_med, bis_med = [], [], []
    deep = m_sqi90 & (d_val["bis"] < 45.0)
    for _, bm in sr_bins:
        mm = deep & bm
        c2_p_med.append(float(np.nanmedian(d_val["c2_p_ch1"][mm])))
        c2_ob_med.append(float(np.nanmedian(d_val["c2_ob_ch1"][mm])))
    axes[1].plot(bx, c2_p_med, "o--", lw=2.0, color="#ff7f0e", label="C2 (Paper <=5uV 掩码)")
    axes[1].plot(bx, c2_ob_med, "s-", lw=2.2, color="#1f77b4", label="C2 (OpenBSR 掩码)")
    axes[1].axhline(-30.0, color="#d62728", ls=":", lw=1.4, label="分段界限 C2=-30")
    axes[1].set_xticks(bx)
    axes[1].set_xticklabels([b[0] for b in sr_bins])
    axes[1].set_xlabel("商业 DevSR 区间 (%) [BIS < 45, SQI > 90]")
    axes[1].set_ylabel("C2 中位数 (dB)")
    axes[1].set_title("抑制期间微弱爆发/低电压噪声向 C2 渗透核查")
    axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    p1 = fig_dir / "e13_h1_bsrmap_ablation.png"
    fig.savefig(p1)
    plt.close(fig)
    paths.append(p1)

    # Figure 2: Onset trajectory [-60s .. +120s] around DevSR > 0
    if onset["n_events"] >= 5:
        fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.6), sharex=True)
        tt = onset["t_rel_s"]
        axes[0].plot(tt, onset["dev_sr_med"], lw=2.2, color="#111111", label="商业 BIS/SR (%)")
        axes[0].plot(tt, onset["openbsr_med"], lw=2.2, color="#1f77b4", label="OpenBSR (%)")
        axes[0].plot(tt, onset["simple_bsr_med"], lw=1.8, ls="--", color="#9467bd", label="Paper SimpleBSR (%)")
        axes[0].plot(tt, onset["bis_med"], lw=2.0, color="#2ca02c", label="商业 BIS 轨迹")
        axes[0].axvline(0.0, color="#d62728", ls=":", lw=1.5, label="DevSR > 0 起始时刻 t=0")
        axes[0].set_ylabel("指数 / BSR (%)")
        axes[0].set_title(f"患者内爆发抑制起始事件研究 (n={onset['n_events']} 例独立首发事件，中位数轨迹)")
        axes[0].legend(ncol=3, fontsize=8.5)

        axes[1].plot(tt, onset["c2_p_med"], lw=2.0, ls="--", color="#ff7f0e", label="C2 (PaperMap 中位数)")
        axes[1].plot(tt, onset["c2_ob_med"], lw=2.2, color="#1f77b4", label="C2 (OpenBSRMap 中位数)")
        axes[1].fill_between(tt, onset["c2_ob_q25"], onset["c2_ob_q75"], color="#1f77b4", alpha=0.14, label="C2 (OpenBSRMap IQR)")
        axes[1].axvline(0.0, color="#d62728", ls=":", lw=1.5)
        axes[1].set_xlabel("相对 DevSR > 0 起始时间 (s)")
        axes[1].set_ylabel("C2 (dB)")
        axes[1].legend(fontsize=8.5)
        plt.tight_layout()
        p2 = fig_dir / "e13_bsr_onset_trajectories.png"
        fig.savefig(p2)
        plt.close(fig)
        paths.append(p2)
    return paths


def main() -> None:
    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e13"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    tr, va, _ = load_train_and_val(cols=E13_COLS)
    q_cfg = QualityRuleConfig()

    def _run_split(d: Dict[str, np.ndarray], split_tag: str) -> Dict[str, object]:
        warm120 = d["seg_elapsed_s"] >= 120.0
        ob_map = unpack_flag(d["flags"], d["flag_bits"]["openbsr_map_ch1"])
        q_inst = compute_instant_channel_quality(d, "ch1", q_cfg)
        hard_bad = q_inst["hard_bad"]

        # 1. OpenBSR vs DevSR agreement (raw vs artifact-filtered FSM)
        fsm_raw = run_openbsr_state_machine(
            d["caseid"], d["seg"], ob_map, d["openbsr_ch1"], d["valid_psd_cnt_ob_ch1"],
            d["c1_ob_ch1"], d["c2_ob_ch1"], d["c3_ob_ch1"],
            invalid_bsr_mask=np.zeros_like(hard_bad), hold_isoelectric=True, max_hold_epochs=240,
        )
        fsm_clean = run_openbsr_state_machine(
            d["caseid"], d["seg"], ob_map, d["openbsr_ch1"], d["valid_psd_cnt_ob_ch1"],
            d["c1_ob_ch1"], d["c2_ob_ch1"], d["c3_ob_ch1"],
            invalid_bsr_mask=hard_bad, hold_isoelectric=True, max_hold_epochs=240,
        )

        m_sqi90 = warm120 & np.isfinite(d["bis"]) & (d["dev_sqi"] > 90.0)
        m_all = warm120 & np.isfinite(d["bis"]) & (~hard_bad)

        sr_eval = {
            "sqi90_paper_simple": _sr_metrics(d["simple_bsr_ch1"], d["dev_sr"], m_sqi90),
            "sqi90_openbsr_raw": _sr_metrics(d["openbsr_ch1"], d["dev_sr"], m_sqi90),
            "sqi90_openbsr_fsm": _sr_metrics(fsm_clean["bsr_clean"], d["dev_sr"], m_sqi90),
            "all_nohard_openbsr_raw": _sr_metrics(d["openbsr_ch1"], d["dev_sr"], m_all),
            "all_nohard_openbsr_fsm": _sr_metrics(fsm_clean["bsr_clean"], d["dev_sr"], m_all),
        }

        # Physical profile of False Positives (OpenBSR > 2 when DevSR == 0)
        m_sr0 = warm120 & np.isfinite(d["dev_sr"]) & (d["dev_sr"] == 0.0)
        fp_mask = m_sr0 & (d["openbsr_ch1"] > 2.0)
        tn_mask = m_sr0 & (d["openbsr_ch1"] <= 2.0)
        fp_audit = {
            "n_devsr0": int(np.sum(m_sr0)),
            "n_fp_openbsr_gt2": int(np.sum(fp_mask)),
            "fp_pct": float(100.0 * np.mean(fp_mask[m_sr0])) if np.any(m_sr0) else float("nan"),
            "fp_hard_bad_frac": float(np.mean(hard_bad[fp_mask])) if np.any(fp_mask) else float("nan"),
            "fp_sqi_lt90_frac": float(np.mean(d["dev_sqi"][fp_mask] <= 90.0)) if np.any(fp_mask) else float("nan"),
            "fp_seg_lt20min_frac": float(np.mean(d["seg_elapsed_s"][fp_mask] < 1200.0)) if np.any(fp_mask) else float("nan"),
            "fp_med_std2s": float(np.nanmedian(d["std_2s_ch1"][fp_mask])) if np.any(fp_mask) else float("nan"),
            "tn_med_std2s": float(np.nanmedian(d["std_2s_ch1"][tn_mask])) if np.any(tn_mask) else float("nan"),
            "fp_med_bis": float(np.nanmedian(d["bis"][fp_mask])) if np.any(fp_mask) else float("nan"),
            "tn_med_bis": float(np.nanmedian(d["bis"][tn_mask])) if np.any(tn_mask) else float("nan"),
            "fp_med_obtrend": float(np.nanmedian(d["ob_trend_ch1"][fp_mask])) if np.any(fp_mask) else float("nan"),
            "tn_med_obtrend": float(np.nanmedian(d["ob_trend_ch1"][tn_mask])) if np.any(tn_mask) else float("nan"),
        }

        # Isoelectric state G=NaN (valid_psd_cnt == 0) audit
        zero_cnt_mask = warm120 & np.isfinite(d["bis"]) & (d["valid_psd_cnt_ob_ch1"] == 0)
        iso_audit = {
            "n_zero_psd_epochs_sqi90": int(np.sum(zero_cnt_mask & (d["dev_sqi"] > 90.0))),
            "n_zero_psd_epochs_all": int(np.sum(zero_cnt_mask)),
            "med_dev_sr_when_zero_psd": float(np.nanmedian(d["dev_sr"][zero_cnt_mask])) if np.any(zero_cnt_mask) else float("nan"),
            "med_bis_when_zero_psd": float(np.nanmedian(d["bis"][zero_cnt_mask])) if np.any(zero_cnt_mask) else float("nan"),
        }

        # 2. Hypothesis H1 & FSM Counterfactuals
        preds = {
            "Orig_PaperMap": _mixer_with_fsm(d["c1_p_ch1"], d["c2_p_ch1"], d["c3_p_ch1"], d["simple_bsr_ch1"], "orig", "orig", "paper_orig")["final"],
            "Orig_OpenBSRMap_NoHold": _mixer_with_fsm(d["c1_ob_ch1"], d["c2_ob_ch1"], d["c3_ob_ch1"], d["openbsr_ch1"], "orig", "orig", "openbsr_orig")["final"],
            "Orig_OpenBSRMap": _mixer_with_fsm(fsm_raw["C1_held"], fsm_raw["C2_held"], fsm_raw["C3_held"], fsm_raw["bsr_raw"], "orig", "orig", "openbsr_orig")["final"],
            "Orig_OpenBSRMap_FSM": _mixer_with_fsm(fsm_clean["C1_held"], fsm_clean["C2_held"], fsm_clean["C3_held"], fsm_clean["bsr_clean"], "orig", "orig", "openbsr_orig")["final"],
            "Orig_Hybrid_PaperSpec_OpenBSR": _mixer_with_fsm(d["c1_p_ch1"], d["c2_p_ch1"], d["c3_p_ch1"], d["openbsr_ch1"], "orig", "orig", "openbsr_orig")["final"],
            "CF_BA_PaperMap": _mixer_with_fsm(d["c1_p_ch1"], d["c2_p_ch1"], d["c3_p_ch1"], d["openbsr_ch1"], "calib_e6_3", "orig", "openbsr_e9_k1")["final"],
            "CF_BA_OpenBSRMap": _mixer_with_fsm(fsm_clean["C1_held"], fsm_clean["C2_held"], fsm_clean["C3_held"], fsm_clean["bsr_clean"], "calib_e6_3", "orig", "openbsr_e9_k1")["final"],
        }

        # Compare strictly on common finite universe vs individual coverage check
        common_finite = m_sqi90 & np.isfinite(preds["Orig_PaperMap"]) & np.isfinite(preds["Orig_OpenBSRMap"])
        bsr_ref = np.where(np.isfinite(d["dev_sr"]), d["dev_sr"], d["openbsr_ch1"])

        mod_sqi90 = eval_models_across_strata(preds, d["bis"], bsr_ref, d["subjectid"], m_sqi90)
        mod_common = eval_models_across_strata(preds, d["bis"], bsr_ref, d["subjectid"], common_finite)
        boot = bootstrap_paired_comparisons(
            [
                ("Orig_Hybrid_PaperSpec_OpenBSR", "Orig_OpenBSRMap"),
                ("CF_BA_PaperMap", "CF_BA_OpenBSRMap"),
                ("Orig_OpenBSRMap_NoHold", "Orig_OpenBSRMap"),
                ("Orig_OpenBSRMap", "Orig_OpenBSRMap_FSM"),
            ],
            preds, d["bis"], bsr_ref, d["subjectid"], m_sqi90,
            strata_names=("ALL", "BIS_0_20", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80"),
        )
        return {
            "split": split_tag,
            "sr_eval": sr_eval,
            "fp_audit": fp_audit,
            "iso_audit": iso_audit,
            "models": mod_sqi90,
            "models_common_finite": mod_common,
            "bootstrap": boot,
        }

    tr_res = _run_split(tr, "train")
    va_res = _run_split(va, "validation")
    m_val_sqi90 = (va["seg_elapsed_s"] >= 120.0) & np.isfinite(va["bis"]) & (va["dev_sqi"] > 90.0)
    onset_val = _compute_onset_trajectories(va, m_val_sqi90)
    fig_paths = _plot_e13_figures(fig_dir, va_res, onset_val, va, m_val_sqi90)

    payload = {"train": tr_res, "validation": va_res, "onset_val": onset_val}
    save_json_clean(rep_dir / "e13_results.json", payload)

    # Render concise evidence-tagged markdown report
    va_sr = va_res["sr_eval"]["sqi90_openbsr_raw"]
    va_sr_f = va_res["sr_eval"]["sqi90_openbsr_fsm"]
    fp = va_res["fp_audit"]
    iso = va_res["iso_audit"]
    lines = [
        "# E13 研究报告：OpenBSR 抑制状态机审计与频谱掩码假设 (H1) 验证",
        "",
        "> **证据标注**：OpenBSR 与 SimpleBSR 数学结构属 **A 类（Connor 2022/2025 原文公开公式）**；等电点状态保持与伪迹排除属 **B/C 类可解释确定性状态机**。全部结果在本地 `658` 例训练集与 `141` 例独立验证集完成，未触碰任何测试集。",
        "",
        "## 一、OpenBSR 与商业 BIS/SR 一致性及误报来源（141 例验证集）",
        "",
        "| 掩码与方案 | 相关性 r | Lin CCC | MAE (%) | Bias (%) | Within 2% | 假阳性 (DevSR=0 时 BSR>1%) | 假阴性 (DevSR>0 时 BSR=0) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, lbl in [
        ("sqi90_paper_simple", "SQI>90 Paper Simple <=5uV"),
        ("sqi90_openbsr_raw", "SQI>90 原始 OpenBSR (Level A)"),
        ("sqi90_openbsr_fsm", "SQI>90 OpenBSR + 硬伪迹排除 FSM"),
        ("all_nohard_openbsr_fsm", "全量无硬伪迹 OpenBSR + FSM"),
    ]:
        s = va_res["sr_eval"][k]
        lines.append(
            f"| {lbl} | {s['pearson']:.4f} | {s['ccc']:.4f} | {s['mae']:.3f} | {s['bias']:+.3f} | "
            f"{100*s['within2']:.2f}% | {100*s['fp_rate_when_devsr0']:.2f}% | {100*s['fn_rate_when_devsrgt0']:.2f}% |"
        )
    lines.extend([
        "",
        "### 假阳性与持续等电点状态剖析（Validation）",
        f"- **DevSR == 0 区间总数**: `{fp['n_devsr0']:,}` 帧，其中 `OpenBSR > 2%` 共 `{fp['n_fp_openbsr_gt2']:,}` 帧 (`{fp['fp_pct']:.2f}%`)。",
        f"- **假阳性物理特征**: 硬伪迹占比 `{100*fp['fp_hard_bad_frac']:.1f}%`，DevSQI<=90 占比 `{100*fp['fp_sqi_lt90_frac']:.1f}%`，20 分钟参考未稳定期 (<20 min) 占比 `{100*fp['fp_seg_lt20min_frac']:.1f}%`；中位 `std_2s` = `{fp['fp_med_std2s']:.2f} uV` (vs 真阴性 `{fp['tn_med_std2s']:.2f} uV`)，中位 BIS = `{fp['fp_med_bis']:.1f}` (vs `{fp['tn_med_bis']:.1f}`)。",
        f"- **持续等电点 (`valid_psd_cnt == 0`, 即 30s 谱全屏蔽导致 `G=NaN`)**: 共 `{iso['n_zero_psd_epochs_all']:,}` 帧（SQI>90 下 `{iso['n_zero_psd_epochs_sqi90']:,}` 帧），商业中位 DevSR = `{iso['med_dev_sr_when_zero_psd']:.1f}%`，中位 BIS = `{iso['med_bis_when_zero_psd']:.1f}`。",
        "",
        "## 二、决策闸门 Hypothesis H1：OpenBSR 掩码替代 <=5uV 掩码是否改善 `logPowerRatios()`（Val SQI>90）",
        "",
        "| 模型变体 | 全局 MAE | 全局 r | 20-40 (BSR=0) | 20-40 (BSR>0) | 0-20 | 40-60 | 60-80 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mkey, lbl in [
        ("Orig_Hybrid_PaperSpec_OpenBSR", "原版公式 + PaperMap 频谱 + OpenBSR"),
        ("Orig_OpenBSRMap_NoHold", "原版公式 + OpenBSRMap 频谱 (无 Hold)"),
        ("Orig_OpenBSRMap", "原版公式 + OpenBSRMap 频谱 + Hold"),
        ("Orig_OpenBSRMap_FSM", "原版公式 + OpenBSRMap + 硬伪迹FSM"),
        ("CF_BA_PaperMap", "CF(CalibSed+OrigGen+E9k1) + PaperMap 频谱"),
        ("CF_BA_OpenBSRMap", "CF(CalibSed+OrigGen+E9k1) + OpenBSRMap + Hold"),
    ]:
        st = va_res["models"][mkey]["strata"]
        lines.append(
            f"| {lbl} | {st['ALL']['mae']:.3f} | {st['ALL']['pearson']:.4f} | "
            f"{st['BIS_20_40_BSR0']['mae']:.3f} ({st['BIS_20_40_BSR0']['bias']:+.2f}) | "
            f"{st['BIS_20_40_BSRgt0']['mae']:.3f} ({st['BIS_20_40_BSRgt0']['bias']:+.2f}) | "
            f"{st['BIS_0_20']['mae']:.3f} | {st['BIS_40_60']['mae']:.3f} | {st['BIS_60_80']['mae']:.3f} |"
        )
    lines.extend(["", "## 三、患者级配对 Bootstrap (2000 次重抽样，Validation SQI>90)", ""])
    for pair_k, dmap in va_res["bootstrap"].items():
        all_b = dmap.get("ALL", {})
        b20_gt = dmap.get("BIS_20_40_BSRgt0", {})
        lines.append(
            f"- **{pair_k}**: ALL ΔMAE = `{all_b.get('pooled_delta_mae', float('nan')):+.3f}` "
            f"`[{all_b.get('pooled_delta_mae_ci95', [float('nan'), float('nan')])[0]:+.3f}, {all_b.get('pooled_delta_mae_ci95', [float('nan'), float('nan')])[1]:+.3f}]` "
            f"(`{all_b.get('pct_subjects_mae_improved', float('nan')):.1f}%` 患者改善); "
            f"20-40 BSR>0 ΔMAE = `{b20_gt.get('pooled_delta_mae', float('nan')):+.3f}` "
            f"`[{b20_gt.get('pooled_delta_mae_ci95', [float('nan'), float('nan')])[0]:+.3f}, {b20_gt.get('pooled_delta_mae_ci95', [float('nan'), float('nan')])[1]:+.3f}]`"
        )
    lines.extend(["", f"## 四、患者内 BSR 首发事件研究 (n={onset_val['n_events']} 例)", ""])
    (rep_dir / "E13_OpenBSR与抑制状态机审计报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"E13 DONE -> {rep_dir / 'E13_OpenBSR与抑制状态机审计报告.md'}", flush=True)


if __name__ == "__main__":
    main()
