"""E26: Final Strictly Locked White-Box v2 Verification Across Train (658), Val (141), and Untouched Blind (300).

Loads frozen ``bis_reconstruction/configs/locked_pipeline.json`` (v1) and
``bis_reconstruction/configs/locked_pipeline_v2.json`` (v2) with ZERO parameter fitting
or threshold adjustment. Evaluates one split sequentially at a time to keep memory bounded,
verifies zero subject overlap between Train/Val and E20 Blind (300), and produces the complete
final verification tables, paired subject-level bootstrap CIs (2000 reps), 4 figures, JSON, and report.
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
    SQI_STATE_UNKNOWN_HOLD,
    SQI_STATE_VALID_GOOD,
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
from bis_reconstruction.core.io_loader import (  # noqa: E402
    load_subject_map,
    load_vista_reconstruct_split,
)
from bis_reconstruction.core.metrics import compute_basic_metrics, compute_coverage_and_max_gap  # noqa: E402
from bis_reconstruction.core.output_timing import causal_shift_epochs  # noqa: E402

LOCKED_V1_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline.json"
LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"
BLIND_CACHE_DEFAULT = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1_e20_blind"

E26_COLS: List[str] = list(
    dict.fromkeys(
        [
            "bis",
            "dev_sqi",
            "dev_sr",
            "dev_emg",
            "dev_sef",
            "ch1_ch2_corr_2s",
            "sef95_30_30s_ch1",
            *EEG_ONLY_INFERENCE_COLS,
        ]
    )
)

MODEL_ORDER: Tuple[str, ...] = (
    "M0_Orig_OpenIBIS",
    "M1_Locked_v1_E20_M2",
    "M2_Locked_v2_Ch1Only",
    "M3_Locked_v2_Full_Raw",
    "M4_Locked_v2_Full_4StateHeld",
)


def _evaluate_one_split(
    split_label: str,
    cache_dir: Path,
    split_key: str,
    subject_map: Dict[int, str],
    locked_v1: Dict[str, Any],
    locked_v2: Dict[str, Any],
    *,
    allow_blind_split: bool = False,
) -> Tuple[Dict[str, Any], Set[str]]:
    print(f"[E26] Loading {split_label} from {cache_dir} (allow_blind={allow_blind_split})...", flush=True)
    d = load_vista_reconstruct_split(
        cache_dir,
        split_key,
        subject_map,
        cols=E26_COLS,
        allow_blind_split=allow_blind_split,
    )
    n_cases = int(d["n_cases"])
    n_subjects = int(d["n_subjects"])
    n_epochs = int(len(d["bis"]))
    subjects = {str(s) for s in d["subject_labels"]}

    print(f"[E26] Running locked v1 & v2 EEG-only inference on {split_label} (cases={n_cases}, epochs={n_epochs:,})...", flush=True)
    out_v1 = infer_locked_from_eeg_dict(d, locked_v1)
    out_v2 = infer_v2_from_eeg_dict(d, locked_v2)

    preds: Dict[str, np.ndarray] = {
        "M0_Orig_OpenIBIS": out_v1["orig_ch1"],
        "M1_Locked_v1_E20_M2": out_v1["e14_5_locked"],
        "M2_Locked_v2_Ch1Only": out_v2["v2_ch1_only"],
        "M3_Locked_v2_Full_Raw": out_v2["v2_locked_raw"],
        "M4_Locked_v2_Full_4StateHeld": out_v2["v2_locked_held"],
    }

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

    bsr_v1 = out_v1["f1"]["bsr_clean"]
    bsr_v2 = out_v2["bsr_e24_ch1"]
    bsr_ref = np.where(sr_ok, sr, bsr_v2)

    # Masks
    r2_bal_gate = out_v1["operating_points"]["Rule2ch_Bal(70/60)"]["gate"]
    sqi_state = out_v2["sqi_state"]
    cvm = out_v2["channel_valid_mask"]

    eval_masks: Dict[str, np.ndarray] = {
        "DevSQI_gt90": warm & sqi_ok & (sqi > 90.0),
        "DevSQI_ge15": warm & sqi_ok & (sqi >= 15.0),
        "LegacyRule_Balanced_and_DevSQI_ge15": warm & r2_bal_gate & sqi_ok & (sqi >= 15.0),
        "Rule4State_Strict_and_DevSQI_ge15": warm & (sqi_state == SQI_STATE_VALID_GOOD) & sqi_ok & (sqi >= 15.0),
        "Rule4State_RT_and_DevSQI_ge15": warm & np.isin(sqi_state, [SQI_STATE_VALID_GOOD, SQI_STATE_UNKNOWN_HOLD]) & sqi_ok & (sqi >= 15.0),
        "Ch1Outage_Mask2_DevSQI_ge15": warm & (cvm == 2) & sqi_ok & (sqi >= 15.0),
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
        masks_res[mname] = eval_models_across_strata(preds, bis, bsr_ref, subjectid, mk, selected_strata=strata_keep)

    # BSR agreement audit (v1 vs v2)
    bsr_agreement: Dict[str, Any] = {}
    for mname in ("DevSQI_gt90", "Rule4State_Strict_and_DevSQI_ge15"):
        mk_sr = eval_masks[mname] & sr_ok
        bsr_agreement[mname] = {}
        for bname, barr in [("v1_Clean126", bsr_v1), ("v2_E24_B4", bsr_v2)]:
            fin = mk_sr & np.isfinite(barr)
            m = compute_basic_metrics(barr[fin], sr[fin])
            m["within2"] = float(np.mean(np.abs(barr[fin] - sr[fin]) <= 2.0)) if np.any(fin) else float("nan")
            m["fp_awake_pct"] = float(100.0 * np.mean(barr[fin & (bis >= 60.0) & (sr <= 0.0)] > 0.0)) if np.any(fin & (bis >= 60.0) & (sr <= 0.0)) else float("nan")
            bsr_agreement[mname][bname] = m

    # Dynamic phases on DevSQI_gt90
    d30 = causal_shift_epochs(bis, caseid, seg, -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(bis, caseid, seg, 30)
    slope_ok = np.isfinite(d30)
    phase_masks = {
        "STEADY": eval_masks["DevSQI_gt90"] & slope_ok & (np.abs(d30) <= 3.0),
        "INDUCTION": eval_masks["DevSQI_gt90"] & slope_ok & (d30 <= -8.0),
        "EMERGENCE": eval_masks["DevSQI_gt90"] & slope_ok & (d30 >= 8.0),
    }
    phase_res: Dict[str, Any] = {}
    for pn, pm in phase_masks.items():
        phase_res[pn] = {
            mk_n: compute_basic_metrics(preds[mk_n][pm & np.isfinite(preds[mk_n])], bis[pm & np.isfinite(preds[mk_n])])
            for mk_n in MODEL_ORDER
        }

    # EMG strata on DevSQI_gt90 & BIS 40..80 & BSR==0
    emg_base = eval_masks["DevSQI_gt90"] & (bis >= 40.0) & (bis < 80.0) & (np.nan_to_num(bsr_ref, nan=0.0) <= 0.0) & np.isfinite(emg)
    emg_res: Dict[str, Any] = {}
    for elbl, lo_e, hi_e in [("<30", -99.0, 30.0), ("30-40", 30.0, 40.0), ("40-50", 40.0, 50.0), (">=50", 50.0, 999.0)]:
        em = emg_base & (emg >= lo_e) & (emg < hi_e)
        emg_res[elbl] = {
            mk_n: compute_basic_metrics(preds[mk_n][em & np.isfinite(preds[mk_n])], bis[em & np.isfinite(preds[mk_n])])
            for mk_n in MODEL_ORDER
        }

    # 4-State SQI Operating Points, Suppression Retention, & M1_sub_active_eeg diagnostics
    sup_sr40_ge50 = warm & sqi_ok & (sqi >= 50.0) & (bis < 20.0) & sr_ok & (sr >= 40.0)
    sup_sr20_ge50 = warm & sqi_ok & (sqi >= 50.0) & (bis < 20.0) & ((sr_ok & (sr >= 20.0)) | (d["std_2s_ch1"] < 5.0))
    sup_sr20_gt90 = warm & sqi_ok & (sqi > 90.0) & sr_ok & (sr >= 20.0)

    c1_lt15 = warm & (bis < 20.0) & sqi_ok & (sqi < 15.0)
    m1_flat = c1_lt15 & (out_v1["iq1_hard_bad"] | (d["std_2s_ch1"] < 1.8) | (d["repeat_frac_ch1"] > 0.5))
    m1_sup = c1_lt15 & (~m1_flat) & ((bsr_v1 >= 20.0) | (sr_ok & (sr >= 20.0)) | (d["std_2s_ch1"] < 5.0))
    m1_sub_active = c1_lt15 & (~m1_flat) & (~m1_sup)

    op_masks = {
        "Legacy_Rule2ch_Bal": warm & r2_bal_gate,
        "Rule4State_Strict_VALID_GOOD": warm & (sqi_state == SQI_STATE_VALID_GOOD),
        "Rule4State_RT_WithHold": warm & np.isin(sqi_state, [SQI_STATE_VALID_GOOD, SQI_STATE_UNKNOWN_HOLD]),
    }
    op_summary: Dict[str, Any] = {}
    for oname, omk in op_masks.items():
        cov = compute_coverage_and_max_gap(omk, warm, caseid, seg, step_sec=0.5)
        op_summary[oname] = {
            **cov,
            "sup_ret_sr40_sqi50_pct": float(100.0 * np.mean(omk[sup_sr40_ge50])) if np.any(sup_sr40_ge50) else float("nan"),
            "sup_ret_sr20_sqi50_pct": float(100.0 * np.mean(omk[sup_sr20_ge50])) if np.any(sup_sr20_ge50) else float("nan"),
            "sup_ret_sr20_sqi90_pct": float(100.0 * np.mean(omk[sup_sr20_gt90])) if np.any(sup_sr20_gt90) else float("nan"),
            "n_m1_sub_active_eeg": int(np.sum(m1_sub_active)),
            "m1_sub_active_leaked_pct": float(100.0 * np.mean(omk[m1_sub_active])) if np.any(m1_sub_active) else float("nan"),
            "m1_sub_active_flagged_pct": float(100.0 * (1.0 - np.mean(omk[m1_sub_active]))) if np.any(m1_sub_active) else float("nan"),
        }

    # Paired subject-level 2000-rep bootstrap CIs
    boot: Dict[str, Any] = {
        "DevSQI_gt90": bootstrap_paired_comparisons(
            [("M1_Locked_v1_E20_M2", "M3_Locked_v2_Full_Raw"), ("M0_Orig_OpenIBIS", "M3_Locked_v2_Full_Raw")],
            preds, bis, bsr_ref, subjectid, eval_masks["DevSQI_gt90"],
            strata_names=("ALL", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80"),
            n_boot=2000,
        ),
        "Rule4State_Strict_and_DevSQI_ge15": bootstrap_paired_comparisons(
            [("M1_Locked_v1_E20_M2", "M3_Locked_v2_Full_Raw"), ("M0_Orig_OpenIBIS", "M3_Locked_v2_Full_Raw")],
            preds, bis, bsr_ref, subjectid, eval_masks["Rule4State_Strict_and_DevSQI_ge15"],
            strata_names=("ALL", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80"),
            n_boot=2000,
        ),
        "Rule4State_RT_and_DevSQI_ge15": bootstrap_paired_comparisons(
            [("M1_Locked_v1_E20_M2", "M4_Locked_v2_Full_4StateHeld"), ("M0_Orig_OpenIBIS", "M4_Locked_v2_Full_4StateHeld")],
            preds, bis, bsr_ref, subjectid, eval_masks["Rule4State_RT_and_DevSQI_ge15"],
            strata_names=("ALL",),
            n_boot=2000,
        ),
    }

    res = {
        "cohort": {"n_cases": n_cases, "n_subjects": n_subjects, "n_epochs": n_epochs, "n_warm": int(np.sum(warm))},
        "bsr_agreement": bsr_agreement,
        "masks_eval": masks_res,
        "dynamic_phases_gt90": phase_res,
        "emg_strata_gt90": emg_res,
        "operating_points": op_summary,
        "bootstrap": boot,
    }
    del d, out_v1, out_v2, preds
    gc.collect()
    return res, subjects


def _plot_e26_figures(
    fig_dir: Path,
    tr: Dict[str, Any],
    va: Dict[str, Any],
    bl: Dict[str, Any],
) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Val vs Blind 300 generalization across key BIS strata (DevSQI>90)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    strata_k = ["ALL", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_80_100"]
    st_lbls = ["ALL", "20-40\nBSR=0", "20-40\nBSR>0", "40-60", "60-80", "80-100"]
    m_show = [
        ("M0_Orig_OpenIBIS", "Orig OpenIBIS", "#7f7f7f"),
        ("M1_Locked_v1_E20_M2", "Locked v1 (E20 M2)", "#ff7f0e"),
        ("M3_Locked_v2_Full_Raw", "Locked v2 (Full White-Box)", "#2ca02c"),
    ]
    for ax, (ttl, sp) in zip(axes, [("(A) Validation (141 例) DevSQI > 90", va), ("(B) Blind Test (300 例全新受试者) DevSQI > 90", bl)]):
        xp = np.arange(len(strata_k))
        bw = 0.25
        mdict = sp["masks_eval"]["DevSQI_gt90"]
        for i, (mk, lbl, col) in enumerate(m_show):
            ax.bar(xp + (i - 1) * bw, [mdict[mk]["strata"][sk]["mae"] for sk in strata_k], bw, label=lbl, color=col)
        ax.set_xticks(xp)
        ax.set_xticklabels(st_lbls, fontsize=8.5)
        ax.set_ylabel("MAE (BIS 点)")
        ax.set_title(ttl)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "e26_val_vs_blind_strata_mae.png", dpi=150)
    plt.close(fig)

    # Fig 2: Train vs Val vs Blind across 5 evaluation regimes + Ch1Outage fallback
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    mask_keys = [
        ("DevSQI_gt90", "Dev>90"),
        ("Rule4State_Strict_and_DevSQI_ge15", "4State_Strict\n∩ >=15"),
        ("Rule4State_RT_and_DevSQI_ge15", "4State_Hold\n∩ >=15"),
        ("Ch1Outage_Mask2_DevSQI_ge15", "Ch1Outage\nMask=2"),
    ]
    xp = np.arange(len(mask_keys))
    bw = 0.25
    for idx, (mk, lbl, col) in enumerate([
        ("M1_Locked_v1_E20_M2", "Locked v1 (E20 M2)", "#ff7f0e"),
        ("M3_Locked_v2_Full_Raw", "Locked v2 (Raw)", "#1f77b4"),
        ("M4_Locked_v2_Full_4StateHeld", "Locked v2 (4-State Held)", "#2ca02c"),
    ]):
        axes[0].bar(xp + (idx - 1) * bw, [bl["masks_eval"][mkey][mk]["pooled_all"]["mae"] for mkey, _ in mask_keys], bw, label=lbl, color=col)
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels([lbl for _, lbl in mask_keys], fontsize=8.8)
    axes[0].set_ylabel("MAE (BIS 点)")
    axes[0].set_title("(A) Blind 300 自主评估口径与单通道故障脱险 MAE")
    axes[0].legend(fontsize=8.5)

    cohorts = [("Train 658", tr), ("Val 141", va), ("Blind 300", bl)]
    xc = np.arange(len(cohorts))
    for idx, (mk, lbl, col) in enumerate([
        ("M0_Orig_OpenIBIS", "Orig OpenIBIS", "#7f7f7f"),
        ("M1_Locked_v1_E20_M2", "Locked v1", "#ff7f0e"),
        ("M3_Locked_v2_Full_Raw", "Locked v2", "#2ca02c"),
    ]):
        axes[1].plot(xc, [sp["masks_eval"]["DevSQI_gt90"][mk]["pooled_all"]["pearson"] for _, sp in cohorts], "o-", lw=2.2, color=col, label=lbl)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels([c for c, _ in cohorts])
    axes[1].set_ylabel("Pearson r (DevSQI > 90)")
    axes[1].set_title("(B) 三队列相关系数一致性与零过拟合迁移")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "e26_blind_regimes_and_generalization.png", dpi=150)
    plt.close(fig)

    # Fig 3: EMG strata & Dynamic phases on Blind 300
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.2))
    ebins = ["<30", "30-40", "40-50", ">=50"]
    xe = np.arange(len(ebins))
    axes[0].plot(xe, [bl["emg_strata_gt90"][b]["M0_Orig_OpenIBIS"]["mae"] for b in ebins], "o-", lw=2, color="#7f7f7f", label="Orig OpenIBIS")
    axes[0].plot(xe, [bl["emg_strata_gt90"][b]["M1_Locked_v1_E20_M2"]["mae"] for b in ebins], "^-", lw=2, color="#ff7f0e", label="Locked v1")
    axes[0].plot(xe, [bl["emg_strata_gt90"][b]["M3_Locked_v2_Full_Raw"]["mae"] for b in ebins], "s-", lw=2.3, color="#2ca02c", label="Locked v2")
    axes[0].set_xticks(xe)
    axes[0].set_xticklabels([f"{b} dB" for b in ebins])
    axes[0].set_ylabel("MAE (BIS 点)")
    axes[0].set_title("(A) Blind 300 强 EMG 抗扰分段对比 (BIS 40-80)")
    axes[0].legend(fontsize=8.5)

    pkeys = ["STEADY", "INDUCTION", "EMERGENCE"]
    xp2 = np.arange(len(pkeys))
    for i, (mk, lbl, col) in enumerate(m_show):
        axes[1].bar(xp2 + (i - 1) * 0.25, [bl["dynamic_phases_gt90"][pk][mk]["mae"] for pk in pkeys], 0.25, label=lbl, color=col)
    axes[1].set_xticks(xp2)
    axes[1].set_xticklabels(["稳态\nSTEADY", "麻醉诱导\nINDUCTION", "苏醒恢复\nEMERGENCE"])
    axes[1].set_ylabel("MAE (BIS 点)")
    axes[1].set_title("(B) Blind 300 诱导/稳态/苏醒动态追踪精度")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "e26_blind_emg_and_dynamic_phases.png", dpi=150)
    plt.close(fig)

    # Fig 4: Blind 300 Paired Bootstrap CI Forest (Locked v2 vs Locked v1)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    rows: List[Tuple[str, float, Tuple[float, float]]] = []
    b_gt90 = bl["bootstrap"]["DevSQI_gt90"]["M3_Locked_v2_Full_Raw - M1_Locked_v1_E20_M2"]
    for st, lbl in [
        ("ALL", "Blind Dev>90 ALL"),
        ("BIS_20_40_BSR0", "Blind Dev>90 20-40 (BSR=0)"),
        ("BIS_20_40_BSRgt0", "Blind Dev>90 20-40 (BSR>0)"),
        ("BIS_40_60", "Blind Dev>90 40-60"),
        ("BIS_60_80", "Blind Dev>90 60-80"),
    ]:
        r = b_gt90[st]
        rows.append((lbl, r["pooled_delta_mae"], tuple(r["pooled_delta_mae_ci95"])))
    b_rt = bl["bootstrap"]["Rule4State_Strict_and_DevSQI_ge15"]["M3_Locked_v2_Full_Raw - M1_Locked_v1_E20_M2"]["ALL"]
    rows.append(("Blind 4State_Strict∩>=15 ALL", b_rt["pooled_delta_mae"], tuple(b_rt["pooled_delta_mae_ci95"])))
    b_hold = bl["bootstrap"]["Rule4State_RT_and_DevSQI_ge15"]["M4_Locked_v2_Full_4StateHeld - M1_Locked_v1_E20_M2"]["ALL"]
    rows.append(("Blind 4State_Hold∩>=15 ALL", b_hold["pooled_delta_mae"], tuple(b_hold["pooled_delta_mae_ci95"])))

    y = np.arange(len(rows))
    for i, (lbl, dm, ci) in enumerate(rows):
        col = "#2ca02c" if ci[1] < 0 else ("#d62728" if ci[0] > 0 else "#1f77b4")
        ax.errorbar(dm, i, xerr=[[dm - ci[0]], [ci[1] - dm]], fmt="o", color=col, capsize=4, lw=2.2)
    ax.axvline(0.0, color="#333333", ls="--", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("ΔMAE = MAE(Locked v2) - MAE(Locked v1) [负值表示 v2 显著更优]")
    ax.set_title("Blind 300 患者级 2000 次配对 Bootstrap ΔMAE 95% 置信区间")
    fig.tight_layout()
    fig.savefig(fig_dir / "e26_blind_bootstrap_ci_forest.png", dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    locked_v1 = json.loads(LOCKED_V1_PATH.read_text(encoding="utf-8"))
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    e11_cfg = json.loads(Path(CFG_DEFAULT).read_text(encoding="utf-8"))
    smap = load_subject_map(Path(e11_cfg["data"]["nas_clinical_csv"]))

    tr_res, tr_subs = _evaluate_one_split("Train_658", CACHE_V1_DEFAULT, "train", smap, locked_v1, locked_v2, allow_blind_split=False)
    va_res, va_subs = _evaluate_one_split("Val_141", CACHE_V1_DEFAULT, "validation", smap, locked_v1, locked_v2, allow_blind_split=False)
    bl_res, bl_subs = _evaluate_one_split("Blind_300", BLIND_CACHE_DEFAULT, "e20_blind", smap, locked_v1, locked_v2, allow_blind_split=True)

    assert len(tr_subs & va_subs) == 0, "Train/Val subject leakage detected!"
    assert len(bl_subs & (tr_subs | va_subs)) == 0, "Blind cohort subject leakage with Train/Val detected!"

    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e26"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)
    _plot_e26_figures(fig_dir, tr_res, va_res, bl_res)

    results = {
        "locked_v2_version": locked_v2.get("version"),
        "subject_disjoint_verified": True,
        "train_658": tr_res,
        "validation_141": va_res,
        "blind_300": bl_res,
    }
    save_json_clean(rep_dir / "e26_results.json", results)

    # Write final Markdown report
    lines: List[str] = [
        "# E26 最终锁定白盒 BIS 算法（v2）三队列贯通验证与盲测总报告",
        "",
        f"> **严格锁定与盲测声明**：本验证锁定 [locked_pipeline_v2.json](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/configs/locked_pipeline_v2.json)（严格基于 Train `658` 例拟合冻结），一次性顺序评估 `Train (658)`、`Validation (141)` 与 `E20 Untouched Blind ({bl_res['cohort']['n_cases']} 例 / {bl_res['cohort']['n_subjects']} 位受试者 / {bl_res['cohort']['n_epochs']:,} epochs)`。程序断言核查三队列受试者两两交集严格为 **`0`**；全程零深度学习 / GBDT，推理与 4-State SQI **100% 仅读 `EEG1_WAV` + `EEG2_WAV`**。",
        "",
        "## 一、核心指标跨越汇总（Orig OpenIBIS -> Locked v1 E20 -> Locked v2 Full）",
        "",
        "| 队列 | 评估口径 | 指标 | Orig OpenIBIS | Locked v1 (E20 M2) | Locked v2 (Raw / 4-State Held) | v2 vs v1 Δ |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for sname, sp in [("Train 658", tr_res), ("Val 141", va_res), ("**Blind 300**", bl_res)]:
        d90 = sp["masks_eval"]["DevSQI_gt90"]
        p0, p1, p3 = d90["M0_Orig_OpenIBIS"]["pooled_all"], d90["M1_Locked_v1_E20_M2"]["pooled_all"], d90["M3_Locked_v2_Full_Raw"]["pooled_all"]
        lines.append(f"| {sname} | `DevSQI > 90` | MAE (Pearson r) | {p0['mae']:.3f} ({p0['pearson']:.4f}) | {p1['mae']:.3f} ({p1['pearson']:.4f}) | **{p3['mae']:.3f} ({p3['pearson']:.4f})** | **{p3['mae'] - p1['mae']:+.3f} ({p3['pearson'] - p1['pearson']:+.4f})** |")

        d15 = sp["masks_eval"]["Rule4State_Strict_and_DevSQI_ge15"]
        r0, r1, r3 = d15["M0_Orig_OpenIBIS"]["pooled_all"], d15["M1_Locked_v1_E20_M2"]["pooled_all"], d15["M3_Locked_v2_Full_Raw"]["pooled_all"]
        lines.append(f"| {sname} | `Rule4State_Strict ∩ >=15` | MAE (Pearson r) | {r0['mae']:.3f} ({r0['pearson']:.4f}) | {r1['mae']:.3f} ({r1['pearson']:.4f}) | **{r3['mae']:.3f} ({r3['pearson']:.4f})** | **{r3['mae'] - r1['mae']:+.3f} ({r3['pearson'] - r1['pearson']:+.4f})** |")

        rh = sp["masks_eval"]["Rule4State_RT_and_DevSQI_ge15"]
        h1, h4 = rh["M1_Locked_v1_E20_M2"]["pooled_all"], rh["M4_Locked_v2_Full_4StateHeld"]["pooled_all"]
        lines.append(f"| {sname} | `Rule4State_RT(WithHold) ∩ >=15` | MAE (Pearson r) | {rh['M0_Orig_OpenIBIS']['pooled_all']['mae']:.3f} | {h1['mae']:.3f} ({h1['pearson']:.4f}) | **{h4['mae']:.3f} ({h4['pearson']:.4f})** | **{h4['mae'] - h1['mae']:+.3f} ({h4['pearson'] - h1['pearson']:+.4f})** |")

        co = sp["masks_eval"]["Ch1Outage_Mask2_DevSQI_ge15"]
        c1, c3 = co["M1_Locked_v1_E20_M2"]["pooled_all"], co["M3_Locked_v2_Full_Raw"]["pooled_all"]
        lines.append(f"| {sname} | `Ch1Outage (Mask=2) ∩ >=15` | MAE (Pearson r) | {co['M0_Orig_OpenIBIS']['pooled_all']['mae']:.3f} | {c1['mae']:.3f} ({c1['pearson']:.4f}) | **{c3['mae']:.3f} ({c3['pearson']:.4f})** | **{c3['mae'] - c1['mae']:+.3f}** |")

    lines.extend([
        "",
        "## 二、Val (141) 与 Blind (300) 分麻醉深度层级 MAE (Bias) 精细对比（`DevSQI > 90`）",
        "",
        "| 队列 / 方案 | 全局 MAE | r / CCC | 0-20 | 20-40 (BSR=0) | 20-40 (BSR>0) | 40-60 | 60-80 | 80-100 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for sname, sp in [("Val 141", va_res), ("Blind 300", bl_res)]:
        d90 = sp["masks_eval"]["DevSQI_gt90"]
        for mk, mlbl in [
            ("M0_Orig_OpenIBIS", "Orig OpenIBIS"),
            ("M1_Locked_v1_E20_M2", "Locked v1 (E20 M2)"),
            ("M2_Locked_v2_Ch1Only", "Locked v2 (Ch1-Only)"),
            ("M3_Locked_v2_Full_Raw", "**Locked v2 (Full)**"),
        ]:
            pa, st = d90[mk]["pooled_all"], d90[mk]["strata"]
            lines.append(
                f"| {sname} `{mlbl}` | {pa['mae']:.3f} | {pa['pearson']:.4f} / {pa['ccc']:.4f} | "
                f"{st['BIS_0_20']['mae']:.2f} | "
                f"{st['BIS_20_40_BSR0']['mae']:.2f} ({st['BIS_20_40_BSR0']['bias']:+.1f}) | "
                f"{st['BIS_20_40_BSRgt0']['mae']:.2f} ({st['BIS_20_40_BSRgt0']['bias']:+.1f}) | "
                f"{st['BIS_40_60']['mae']:.2f} ({st['BIS_40_60']['bias']:+.1f}) | "
                f"{st['BIS_60_80']['mae']:.2f} ({st['BIS_60_80']['bias']:+.1f}) | "
                f"{st['BIS_80_100']['mae']:.2f} ({st['BIS_80_100']['bias']:+.1f}) |"
            )

    lines.extend([
        "",
        "## 三、独立运行 4-State Rule-SQI、真抑制保真与 OpenBSR (E24 B4) 表现",
        "",
        "| 队列 | 工作点 | Warm 覆盖率 | 最长盲区 P95 (s) | 抑制保真 (`SR>=40 & SQI>=50`) | 抑制保真 (`SR>=20 & SQI>90`) | `M1_sub_active_eeg` 拦截 / 放行 |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    for sname, sp in [("Train 658", tr_res), ("Val 141", va_res), ("Blind 300", bl_res)]:
        for oname in ("Legacy_Rule2ch_Bal", "Rule4State_Strict_VALID_GOOD", "Rule4State_RT_WithHold"):
            r = sp["operating_points"][oname]
            lines.append(
                f"| {sname} | `{oname}` | {100*r['coverage']:.2f}% | {r['p95_case_max_gap_s']:.1f} | "
                f"{r['sup_ret_sr40_sqi50_pct']:.2f}% | {r['sup_ret_sr20_sqi90_pct']:.2f}% | "
                f"拦截 `{r['m1_sub_active_flagged_pct']:.1f}%` / 放行 `{r['m1_sub_active_leaked_pct']:.1f}%` (`n={r['n_m1_sub_active_eeg']:,}`) |"
            )

    lines.extend(["", "### OpenBSR `v2 (E24 B4)` vs `v1 (Clean126)` 一致性与清醒误触发 (`DevSQI > 90`)"])
    for sname, sp in [("Val 141", va_res), ("Blind 300", bl_res)]:
        b1 = sp["bsr_agreement"]["DevSQI_gt90"]["v1_Clean126"]
        b2 = sp["bsr_agreement"]["DevSQI_gt90"]["v2_E24_B4"]
        lines.append(
            f"- **{sname}**: `v1` MAE=`{b1['mae']:.3f}%`, r=`{b1['pearson']:.4f}`, Awake_FP=`{b1['fp_awake_pct']:.2f}%` -> "
            f"**`v2`** MAE=`{b2['mae']:.3f}%`, r=`{b2['pearson']:.4f}`, Awake_FP=`{b2['fp_awake_pct']:.2f}%`, Within2%=`{100*b2['within2']:.2f}%`"
        )

    lines.extend([
        "",
        "## 四、盲测 300 例 2000 次患者级配对 Bootstrap 与动态/EMG 鲁棒性",
        "",
        "| Blind 300 口径 | 对比 | ΔMAE (`CI95`) | 患者改善比例 | ΔPearson r (`CI95`) |",
        "|---|---|---|---:|---|",
    ])
    for mlabel, bkey, pk, st_name in [
        ("`DevSQI>90` ALL", "DevSQI_gt90", "M3_Locked_v2_Full_Raw - M1_Locked_v1_E20_M2", "ALL"),
        ("`DevSQI>90` 20-40(BSR=0)", "DevSQI_gt90", "M3_Locked_v2_Full_Raw - M1_Locked_v1_E20_M2", "BIS_20_40_BSR0"),
        ("`DevSQI>90` 20-40(BSR>0)", "DevSQI_gt90", "M3_Locked_v2_Full_Raw - M1_Locked_v1_E20_M2", "BIS_20_40_BSRgt0"),
        ("`DevSQI>90` 40-60", "DevSQI_gt90", "M3_Locked_v2_Full_Raw - M1_Locked_v1_E20_M2", "BIS_40_60"),
        ("`DevSQI>90` 60-80", "DevSQI_gt90", "M3_Locked_v2_Full_Raw - M1_Locked_v1_E20_M2", "BIS_60_80"),
        ("`4State_Strict∩>=15` ALL", "Rule4State_Strict_and_DevSQI_ge15", "M3_Locked_v2_Full_Raw - M1_Locked_v1_E20_M2", "ALL"),
        ("`4State_Hold∩>=15` ALL", "Rule4State_RT_and_DevSQI_ge15", "M4_Locked_v2_Full_4StateHeld - M1_Locked_v1_E20_M2", "ALL"),
        ("`DevSQI>90` ALL (vs Orig)", "DevSQI_gt90", "M3_Locked_v2_Full_Raw - M0_Orig_OpenIBIS", "ALL"),
    ]:
        r = bl_res["bootstrap"][bkey][pk][st_name]
        ci, cir = r["pooled_delta_mae_ci95"], r["pooled_delta_r_ci95"]
        lines.append(f"| {mlabel} | `{pk}` | **{r['pooled_delta_mae']:+.3f}** `[{ci[0]:+.3f}, {ci[1]:+.3f}]` | {r['pct_subjects_mae_improved']:.1f}% | **{r['pooled_delta_r']:+.4f}** `[{cir[0]:+.4f}, {cir[1]:+.4f}]` |")

    lines.extend([
        "",
        "## 五、最终图表索引",
        "",
        "- 验证集与盲测 300 全分层精度对比：[e26_val_vs_blind_strata_mae.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e26/figures/e26_val_vs_blind_strata_mae.png)",
        "- 多评估口径、Ch1 故障脱险及三队列迁移图：[e26_blind_regimes_and_generalization.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e26/figures/e26_blind_regimes_and_generalization.png)",
        "- 盲测强 EMG 抗扰与诱导/稳态/苏醒动态响应：[e26_blind_emg_and_dynamic_phases.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e26/figures/e26_blind_emg_and_dynamic_phases.png)",
        "- 盲测 300 例配对 Bootstrap CI 森林图：[e26_blind_bootstrap_ci_forest.png](file:///G:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e26/figures/e26_blind_bootstrap_ci_forest.png)",
    ])

    out_md = rep_dir / "E26_最终白盒算法锁定验证与盲测总报告.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[E26] COMPLETE in {time.perf_counter() - t0:.1f}s -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
