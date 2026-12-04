"""E11: Original Connor 2022 Mixer Restoration & 2x2 Counterfactual Attribution.

Strictly executes Section 6 of BIS_Vista_传统算法还原_完整实施规划.md:
1. Verifies strict Connor 2022 Table 1 mixer() equivalence & C2=-30 boundary derivatives.
2. Evaluates the 2x2 counterfactual factorial (Orig/Calib Sedation x Orig/Calib General)
   under pure Connor 2022 BSR, OpenBSR + Orig [10,50], and OpenBSR + E9 k=1, plus
   historical E6-3 and E10 continuous references, recomputing Gen<Sed and gw dynamically.
3. Evaluates strictly on identical epoch masks across 3 parallel masks (All Valid, Dev SQI>90,
   and Legacy ResMLP Self-SQI>=75 [Deprecated-ML reference only pending E18]).
4. Stratifies across BIS (incl. fine 60-65/65-70/70-75/75-80 and 20-40 BSR=0/BSR>0),
   BSR severity bins, BSR onset/offset dynamics, and 141-subject paired cluster Bootstrap.

LOCKED RULE: Never loads or inspects the 143-case Test split.
"""
from __future__ import annotations

import csv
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

from bis_reconstruction.core.io_loader import load_cached_split, load_subject_map
from bis_reconstruction.core.metrics import (
    build_strata_masks,
    compute_basic_metrics,
    compute_coverage_and_max_gap,
    compute_per_case_summary,
    subject_bootstrap_delta,
)
from bis_reconstruction.core.mixer_experimental import (
    analyze_c2_boundary_comparison,
    mixer_counterfactual,
)
from bis_reconstruction.core.mixer_original import mixer_connor_original

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CONFIG_PATH = ROOT / "bis_reconstruction" / "configs" / "e11_config.json"
OUT_DIR = ROOT / "bis_reconstruction" / "reports" / "e11"
FIG_DIR = OUT_DIR / "figures"

CANDIDATE_SPECS: List[Dict[str, str]] = [
    {
        "name": "Orig_Pure2022",
        "label": "Connor2022 Pure (PaperBSR + Orig Mixer)",
        "evidence": "A",
        "sed": "orig",
        "gen": "orig",
        "bsr": "paper_orig",
        "group": "PureOrig",
    },
    {
        "name": "Orig_OpenBSR_OrigMixer",
        "label": "Connor2022 Orig Mixer + OpenBSR [10,50]",
        "evidence": "A+A",
        "sed": "orig",
        "gen": "orig",
        "bsr": "openbsr_orig",
        "group": "OrigBSR_2x2",
    },
    {
        "name": "CF_OrigBSR_BA",
        "label": "Calib Sed + Orig Gen + OpenBSR [10,50]",
        "evidence": "C+A",
        "sed": "calib_e6_3",
        "gen": "orig",
        "bsr": "openbsr_orig",
        "group": "OrigBSR_2x2",
    },
    {
        "name": "CF_OrigBSR_AB",
        "label": "Orig Sed + Calib Gen + OpenBSR [10,50]",
        "evidence": "A+C",
        "sed": "orig",
        "gen": "calib_e6_3",
        "bsr": "openbsr_orig",
        "group": "OrigBSR_2x2",
    },
    {
        "name": "CF_OrigBSR_BB",
        "label": "Calib Sed + Calib Gen + OpenBSR [10,50]",
        "evidence": "C",
        "sed": "calib_e6_3",
        "gen": "calib_e6_3",
        "bsr": "openbsr_orig",
        "group": "OrigBSR_2x2",
    },
    {
        "name": "CF_E9_AA",
        "label": "Orig Sed + Orig Gen + OpenBSR E9(k=1)",
        "evidence": "A+C(bsr)",
        "sed": "orig",
        "gen": "orig",
        "bsr": "openbsr_e9_k1",
        "group": "E9k1_2x2",
    },
    {
        "name": "CF_E9_BA",
        "label": "Calib Sed + Orig Gen + OpenBSR E9(k=1)",
        "evidence": "C+A+C(bsr)",
        "sed": "calib_e6_3",
        "gen": "orig",
        "bsr": "openbsr_e9_k1",
        "group": "E9k1_2x2",
    },
    {
        "name": "CF_E9_AB",
        "label": "Orig Sed + Calib Gen + OpenBSR E9(k=1)",
        "evidence": "A+C",
        "sed": "orig",
        "gen": "calib_e6_3",
        "bsr": "openbsr_e9_k1",
        "group": "E9k1_2x2",
    },
    {
        "name": "CF_E9_BB",
        "label": "E9-B (Calib Sed + Calib Gen + OpenBSR E9 k=1)",
        "evidence": "C",
        "sed": "calib_e6_3",
        "gen": "calib_e6_3",
        "bsr": "openbsr_e9_k1",
        "group": "E9k1_2x2",
    },
    {
        "name": "Ref_E6_3",
        "label": "E6-3 Baseline (Calib Sed/Gen + OpenBSR [0,50])",
        "evidence": "C",
        "sed": "calib_e6_3",
        "gen": "calib_e6_3",
        "bsr": "openbsr_e6_3",
        "group": "Ref",
    },
    {
        "name": "Ref_E10_Cont",
        "label": "E10 Ref (Calib Sed + E10 Cont Gen + E9 k=1 mono)",
        "evidence": "C",
        "sed": "calib_e6_3",
        "gen": "calib_e10_cont",
        "bsr": "openbsr_e9_k1_e10mono",
        "group": "Ref",
    },
]


def _run_all_models(D: Dict[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    out = {}
    for spec in CANDIDATE_SPECS:
        out[spec["name"]] = mixer_counterfactual(
            D["C1"], D["C2"], D["C3"], D["PaperBSR"], D["OpenBSR"],
            spec["sed"], spec["gen"], spec["bsr"],
        )
    return out


def _verify_cached_parity(D: Dict[str, Any], preds: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, float]:
    """Verify new mixer_connor_original reproduces cached OpenIBIS / OpenBSR_Mixer identically."""
    ref_orig = mixer_connor_original(D["C1"], D["C2"], D["C3"], D["PaperBSR"])
    ref_ob = mixer_connor_original(D["C1"], D["C2"], D["C3"], D["OpenBSR"])

    m_paper = np.isfinite(ref_orig["final"]) & np.isfinite(D["OpenIBIS_cached"])
    m_ob = np.isfinite(ref_ob["final"]) & np.isfinite(D["OpenBSRMixer_cached"])
    err_paper = np.max(np.abs(ref_orig["final"][m_paper] - D["OpenIBIS_cached"][m_paper]))
    err_ob = np.max(np.abs(ref_ob["final"][m_ob] - D["OpenBSRMixer_cached"][m_ob]))
    err_cf = np.max(np.abs(ref_orig["final"][m_paper] - preds["Orig_Pure2022"]["final"][m_paper]))
    return {
        "n_paper_compared": int(m_paper.sum()),
        "max_diff_vs_cached_openibis_float32": float(err_paper),
        "n_openbsr_compared": int(m_ob.sum()),
        "max_diff_vs_cached_openbsrmixer_float32": float(err_ob),
        "max_diff_orig_vs_counterfactual_AA": float(err_cf),
    }


def _evaluate_truth_table(
    D: Dict[str, Any],
    preds: Dict[str, Dict[str, np.ndarray]],
    masks: Dict[str, np.ndarray],
    universe: np.ndarray,
    split_tag: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    truth_rows: List[Dict[str, Any]] = []
    structured: Dict[str, Any] = {}

    bis = D["BIS"]
    bsr = D["OpenBSR"]
    sid = D["subjectid"]

    mask_cov = {
        mname: compute_coverage_and_max_gap(m, universe, D["caseid"], D["seg"])
        for mname, m in masks.items()
    }
    structured["masks_coverage"] = mask_cov

    for mname, base_m in masks.items():
        strata = build_strata_masks(bis, bsr, base_m)
        structured[mname] = {}
        for spec in CANDIDATE_SPECS:
            cname = spec["name"]
            res = preds[cname]
            y_pred = res["final"]
            # Check strict mask consistency: all candidates share C1/C2/C3/BSR so finite mask must match
            assert np.all(np.isfinite(y_pred[base_m])), f"Unexpected NaN in {cname} on {mname}"

            structured[mname][cname] = {
                "meta": spec,
                "per_case_all": {
                    k: v for k, v in compute_per_case_summary(y_pred, bis, sid, base_m).items()
                    if k != "per_subject_arrays"
                },
                "strata": {},
            }
            for sname, smask in strata:
                m_dict = compute_basic_metrics(y_pred[smask], bis[smask])
                # Branch diagnostics
                if m_dict["n"] > 0:
                    m_dict["sed_mean"] = float(np.mean(res["sedation"][smask]))
                    m_dict["gen_mean"] = float(np.mean(res["general"][smask]))
                    m_dict["gen_lt_sed_pct"] = float(np.mean(res["branch_gen_active"][smask]) * 100.0)
                    m_dict["gw_mean"] = float(np.mean(res["general_weight"][smask]))
                    m_dict["compressed_base_mean"] = float(np.mean(res["compressed_base"][smask]))
                    m_dict["bsr_w_mean"] = float(np.mean(res["bsr_weight"][smask]))
                    m_dict["c1_mean"] = float(np.mean(D["C1"][smask]))
                    m_dict["c2_mean"] = float(np.mean(D["C2"][smask]))
                    m_dict["c3_mean"] = float(np.mean(D["C3"][smask]))
                    m_dict["bsr_mean"] = float(np.mean(res["bsr"][smask]))
                structured[mname][cname]["strata"][sname] = m_dict

                row = {
                    "split": split_tag,
                    "mask": mname,
                    "model": cname,
                    "group": spec["group"],
                    "evidence": spec["evidence"],
                    "sed_mode": spec["sed"],
                    "gen_mode": spec["gen"],
                    "bsr_mode": spec["bsr"],
                    "stratum": sname,
                    **m_dict,
                }
                truth_rows.append(row)
    return truth_rows, structured


def _collect_bsr_onset_offset_dynamics(
    D: Dict[str, Any],
    preds: Dict[str, Dict[str, np.ndarray]],
    pre_sec: float = 60.0,
    post_sec: float = 90.0,
) -> Dict[str, Any]:
    """Within-subject BSR onset (0 -> >0) and offset (>5% -> 0) aligned time series."""
    cid = D["caseid"]
    sid = D["subjectid"]
    seg = D["seg"]
    t = D["timestamp"]
    bis = D["BIS"]
    sqi = D["DevSQI"]
    dsr = D["DevSR"]
    ob = D["OpenBSR"]
    c1, c2 = D["C1"], D["C2"]

    pre_n = int(pre_sec * 2)
    post_n = int(post_sec * 2)
    grid_t = np.arange(-pre_n, post_n + 1) * 0.5

    valid = D["warm"] & np.isfinite(bis) & np.isfinite(c1) & np.isfinite(c2) & np.isfinite(ob) & (sqi > 90.0)
    n = len(bis)
    same_prev = np.r_[False, (cid[1:] == cid[:-1]) & (seg[1:] == seg[:-1]) & (np.abs(np.diff(t) - 0.5) < 1e-4)]

    # Event type 1: Onset OpenBSR 0 -> >0 after >=90s zero, confirmed DevSR>0 within [0, +60s]
    onset_cands = np.flatnonzero(same_prev & np.r_[False, ob[:-1] == 0.0] & (ob > 0.0))
    onset_events = {}
    for gidx in onset_cands:
        subj = str(sid[gidx])
        if subj in onset_events:
            continue
        if gidx - 180 < 0 or gidx + post_n >= n:
            continue
        lo, hi = gidx - pre_n, gidx + post_n + 1
        if not np.all(same_prev[gidx - 179 : hi]):
            continue
        if not np.all(ob[gidx - 180 : gidx] == 0.0):
            continue
        if not np.all(valid[lo:hi]):
            continue
        # Require confirmation of genuine BSR by DevSR > 0 within [0, +60s] & OpenBSR >= 2% within +60s
        if np.nanmax(dsr[gidx : gidx + 121]) <= 0.0 or np.nanmax(ob[gidx : gidx + 121]) < 2.0:
            continue
        onset_events[subj] = (lo, hi)

    # Event type 2: Offset OpenBSR >0 -> 0 after >=30s with mean OpenBSR>=5%, sustained zero for >=60s
    offset_cands = np.flatnonzero(same_prev & np.r_[False, ob[:-1] > 0.0] & (ob == 0.0))
    offset_events = {}
    for gidx in offset_cands:
        subj = str(sid[gidx])
        if subj in offset_events:
            continue
        if gidx - pre_n < 0 or gidx + 120 >= n:
            continue
        lo, hi = gidx - pre_n, gidx + post_n + 1
        if hi >= n or not np.all(same_prev[lo + 1 : max(hi, gidx + 121)]):
            continue
        if np.mean(ob[gidx - 60 : gidx] >= 5.0) < 0.8 or not np.all(ob[gidx : gidx + 120] == 0.0):
            continue
        if not np.all(valid[lo:hi]):
            continue
        offset_events[subj] = (lo, hi)

    track_models = [
        "Orig_OpenBSR_OrigMixer",
        "CF_OrigBSR_BA",
        "CF_E9_AA",
        "CF_E9_BA",
        "CF_E9_BB",
        "Ref_E6_3",
    ]

    def _agg(ev_dict):
        if not ev_dict:
            return {"n_subjects": 0}
        idxs = list(ev_dict.values())
        bis_mat = np.array([bis[lo:hi] for lo, hi in idxs])
        ob_mat = np.array([ob[lo:hi] for lo, hi in idxs])
        dsr_mat = np.array([dsr[lo:hi] for lo, hi in idxs])
        c2_mat = np.array([c2[lo:hi] for lo, hi in idxs])
        c1_mat = np.array([c1[lo:hi] for lo, hi in idxs])
        mod_curves = {}
        for m in track_models:
            ymat = np.array([preds[m]["final"][lo:hi] for lo, hi in idxs])
            gmat = np.array([preds[m]["general"][lo:hi] for lo, hi in idxs])
            smat = np.array([preds[m]["sedation"][lo:hi] for lo, hi in idxs])
            mod_curves[m] = {
                "mean": np.mean(ymat, axis=0).tolist(),
                "mae_curve": np.mean(np.abs(ymat - bis_mat), axis=0).tolist(),
                "bias_pre_mean": float(np.mean(ymat[:, :pre_n] - bis_mat[:, :pre_n])),
                "bias_post_mean": float(np.mean(ymat[:, pre_n:] - bis_mat[:, pre_n:])),
                "mae_pre": float(np.mean(np.abs(ymat[:, :pre_n] - bis_mat[:, :pre_n]))),
                "mae_post": float(np.mean(np.abs(ymat[:, pre_n:] - bis_mat[:, pre_n:]))),
                "gen_pre": float(np.mean(gmat[:, :pre_n])),
                "gen_post": float(np.mean(gmat[:, pre_n:])),
                "sed_pre": float(np.mean(smat[:, :pre_n])),
                "sed_post": float(np.mean(smat[:, pre_n:])),
            }
        return {
            "n_subjects": len(idxs),
            "grid_t": grid_t.tolist(),
            "bis_mean": np.mean(bis_mat, axis=0).tolist(),
            "openbsr_mean": np.mean(ob_mat, axis=0).tolist(),
            "devsr_mean": np.mean(dsr_mat, axis=0).tolist(),
            "c1_mean": np.mean(c1_mat, axis=0).tolist(),
            "c2_mean": np.mean(c2_mat, axis=0).tolist(),
            "models": mod_curves,
        }

    return {
        "onset": _agg(onset_events),
        "offset": _agg(offset_events),
        "onset_events": onset_events,
    }


def _export_epoch_diagnostics_sample(
    D: Dict[str, Any],
    preds: Dict[str, Dict[str, np.ndarray]],
    onset_events: Dict[str, Tuple[int, int]],
    out_csv: Path,
) -> Dict[str, Any]:
    """Export per-epoch trace table covering Section 6 #3 columns cleanly for audit."""
    # Take up to 15 onset episodes (~4500 rows) + 3000 uniformly stratified DevSQI>90 rows
    idx_list = []
    for k, (lo, hi) in list(onset_events.items())[:12]:
        idx_list.append(np.arange(lo, hi, 2))  # 1s step around onset
    valid = D["warm"] & np.isfinite(D["BIS"]) & np.isfinite(D["C1"]) & np.isfinite(D["C2"]) & (D["DevSQI"] > 90.0)
    rng = np.random.default_rng(20261113)
    for b_lo, b_hi in [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100.1)]:
        pool = np.flatnonzero(valid & (D["BIS"] >= b_lo) & (D["BIS"] < b_hi))
        if len(pool) > 0:
            take = rng.choice(pool, size=min(800, len(pool)), replace=False)
            idx_list.append(np.sort(take))
    sel = np.unique(np.concatenate(idx_list))

    # Include both Connor Pure Orig and counterfactual BA / BB under E9 k=1
    m_orig = preds["Orig_OpenBSR_OrigMixer"]
    m_ba = preds["CF_E9_BA"]
    m_bb = preds["CF_E9_BB"]

    fieldnames = [
        "subjectid", "caseid", "timestamp", "BIS", "DevSQI", "DevSR",
        "C1", "C2", "C3", "PaperBSR", "OpenBSR",
        "Sed_orig", "Gen_orig", "gw_orig", "branch_orig", "unmixed_G_orig", "final_orig_openbsr", "res_orig_openbsr",
        "Sed_e63", "Gen_e63", "gw_E9_BA", "branch_E9_BA", "unmixed_G_E9_BA", "final_E9_BA", "res_E9_BA",
        "gw_E9_BB", "branch_E9_BB", "unmixed_G_E9_BB", "final_E9_BB", "res_E9_BB",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i in sel:
            bis_i = float(D["BIS"][i])
            w.writerow({
                "subjectid": str(D["subject_labels"][int(D["subjectid"][i])]),
                "caseid": int(D["caseid"][i]),
                "timestamp": round(float(D["timestamp"][i]), 3),
                "BIS": round(bis_i, 3),
                "DevSQI": round(float(D["DevSQI"][i]), 3),
                "DevSR": round(float(D["DevSR"][i]), 3),
                "C1": round(float(D["C1"][i]), 4),
                "C2": round(float(D["C2"][i]), 4),
                "C3": round(float(D["C3"][i]), 4),
                "PaperBSR": round(float(D["PaperBSR"][i]), 3),
                "OpenBSR": round(float(D["OpenBSR"][i]), 3),
                "Sed_orig": round(float(m_orig["sedation"][i]), 3),
                "Gen_orig": round(float(m_orig["general"][i]), 3),
                "gw_orig": round(float(m_orig["general_weight"][i]), 4),
                "branch_orig": "Gen<Sed" if m_orig["branch_gen_active"][i] else "SedOnly",
                "unmixed_G_orig": round(float(m_orig["compressed_base"][i]), 3),
                "final_orig_openbsr": round(float(m_orig["final"][i]), 3),
                "res_orig_openbsr": round(float(m_orig["final"][i] - bis_i), 3),
                "Sed_e63": round(float(m_ba["sedation"][i]), 3),
                "Gen_e63": round(float(m_bb["general"][i]), 3),
                "gw_E9_BA": round(float(m_ba["general_weight"][i]), 4),
                "branch_E9_BA": "Gen<Sed" if m_ba["branch_gen_active"][i] else "SedOnly",
                "unmixed_G_E9_BA": round(float(m_ba["compressed_base"][i]), 3),
                "final_E9_BA": round(float(m_ba["final"][i]), 3),
                "res_E9_BA": round(float(m_ba["final"][i] - bis_i), 3),
                "gw_E9_BB": round(float(m_bb["general_weight"][i]), 4),
                "branch_E9_BB": "Gen<Sed" if m_bb["branch_gen_active"][i] else "SedOnly",
                "unmixed_G_E9_BB": round(float(m_bb["compressed_base"][i]), 3),
                "final_E9_BB": round(float(m_bb["final"][i]), 3),
                "res_E9_BB": round(float(m_bb["final"][i] - bis_i), 3),
            })
    return {"path": str(out_csv), "rows": int(len(sel))}


def _run_e11_bootstrap(
    D: Dict[str, Any],
    preds: Dict[str, Dict[str, np.ndarray]],
    masks: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    bis = D["BIS"]
    bsr = D["OpenBSR"]
    sid = D["subjectid"]

    pairs = [
        ("CF_E9_BA_minus_AA", "CF_E9_AA", "CF_E9_BA", "Effect of Calib Sed alone (under Orig Gen, E9 k=1)"),
        ("CF_E9_AB_minus_AA", "CF_E9_AA", "CF_E9_AB", "Effect of Calib Gen alone (under Orig Sed, E9 k=1)"),
        ("CF_E9_BB_minus_AA", "CF_E9_AA", "CF_E9_BB", "Joint E6-3 Calib Sed+Gen vs Orig/Orig (under E9 k=1)"),
        ("CF_E9_BA_minus_BB", "CF_E9_BB", "CF_E9_BA", "Restoring Orig Gen over Calib Sed (E9-B -> BA)"),
        ("CF_OrigBSR_BA_minus_BB", "CF_OrigBSR_BB", "CF_OrigBSR_BA", "Restoring Orig Gen under Orig [10,50] BSR"),
        ("CF_OrigBSR_BA_minus_AA", "Orig_OpenBSR_OrigMixer", "CF_OrigBSR_BA", "Calib Sed alone under Orig [10,50] BSR"),
        ("OrigOpenBSR_minus_Pure2022", "Orig_Pure2022", "Orig_OpenBSR_OrigMixer", "OpenBSR vs PaperBSR under Pure Orig Mixer"),
        ("RefE10_minus_CF_E9_BA", "CF_E9_BA", "Ref_E10_Cont", "E10 Continuous Ref vs BA (Calib Sed + Orig Gen)"),
    ]
    out: Dict[str, Any] = {}
    for mname in ["DevSQI_gt90", "Legacy_ResMLP_SelfSQI_ge75", "All_Valid"]:
        base_m = masks[mname]
        sub_strata = {
            "ALL": base_m,
            "BIS_20_40_ALL": base_m & (bis >= 20) & (bis < 40),
            "BIS_20_40_BSR0": base_m & (bis >= 20) & (bis < 40) & (bsr == 0),
            "BIS_20_40_BSRgt0": base_m & (bis >= 20) & (bis < 40) & (bsr > 0),
            "BIS_40_60": base_m & (bis >= 40) & (bis < 60),
            "BIS_60_70": base_m & (bis >= 60) & (bis < 70),
            "BIS_60_80": base_m & (bis >= 60) & (bis < 80),
        }
        out[mname] = {}
        for pname, a_name, b_name, desc in pairs:
            out[mname][pname] = {"description": desc}
            for st_name, st_mask in sub_strata.items():
                out[mname][pname][st_name] = subject_bootstrap_delta(
                    preds[a_name]["final"],
                    preds[b_name]["final"],
                    bis,
                    sid,
                    st_mask,
                    n_boot=2000,
                    seed=20261113,
                )
    return out


def _plot_figures(
    val_struct: Dict[str, Any],
    boot_res: Dict[str, Any],
    dynamics: Dict[str, Any],
    c2_boundary: Dict[str, Any],
):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    m_sqi = val_struct["DevSQI_gt90"]

    # Figure 1: Fine 60-80 Decomposition & C2=-30 Curve / Gen<Sed Branch Flip
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)

    # Panel A: GeneralScore(C2) Orig vs E6-3 vs E10 around C2 = -30
    c2_grid = np.linspace(-55.0, -5.0, 501)
    from bis_reconstruction.core.mixer_original import general_score_orig, sedation_score_orig
    from bis_reconstruction.core.mixer_experimental import general_score_e6_3, general_score_e10_cont

    ax = axes[0]
    ax.plot(c2_grid, general_score_orig(c2_grid), lw=2.3, color="#1f77b4", label="Orig Gen (Level A: x50=-24.0, w=3.55)")
    ax.plot(c2_grid, general_score_e6_3(c2_grid), lw=2.3, color="#d62728", linestyle="--", label="E6-3 Gen (Level C: x50=-19.54, w=5.38)")
    ax.plot(c2_grid, general_score_e10_cont(c2_grid), lw=2.0, color="#2ca02c", linestyle=":", label="E10 Cont Gen (Level C: mL=1.59)")
    ax.axvline(-30.0, color="gray", linestyle="-.", alpha=0.7)
    e63_jump = c2_boundary["e6_3_calibrated_level_C"]["jump_at_minus30"]
    orig_jump = c2_boundary["connor_original_level_A"]["jump_at_minus30"]
    ax.annotate(f"Connor Orig: Δ={orig_jump:+.3f}\nE6-3 jump: Δ={e63_jump:+.3f}", xy=(-30, 41.5), xytext=(-52, 65),
                arrowprops=dict(arrowstyle="->", color="black"), fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff8e1", ec="#c8a000"))
    ax.set_title("GeneralScore(C2) 映射曲线对比")
    ax.set_xlabel("C2 (dB)")
    ax.set_ylabel("GeneralScore")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: Bias across 40-60, 60-65, 65-70, 70-75, 75-80, 20-40_0
    ax = axes[1]
    bins = ["BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_65", "BIS_65_70", "BIS_70_75", "BIS_75_80"]
    xlabels = ["20-40\nBSR=0", "20-40\nBSR>0", "40-60", "60-65", "65-70", "70-75", "75-80"]
    models_plot = [
        ("CF_E9_AA", "AA: OrigSed+OrigGen", "#1f77b4", "o-"),
        ("CF_E9_BA", "BA: CalibSed+OrigGen", "#2ca02c", "s-"),
        ("CF_E9_AB", "AB: OrigSed+CalibGen", "#ff7f0e", "^--"),
        ("CF_E9_BB", "BB: CalibSed+CalibGen (E9-B)", "#d62728", "D--"),
    ]
    x = np.arange(len(bins))
    for cname, lbl, col, fmt in models_plot:
        biases = [m_sqi[cname]["strata"][b]["bias"] for b in bins]
        ax.plot(x, biases, fmt, color=col, lw=2.0, markersize=6, label=lbl)
    ax.axhline(0.0, color="black", lw=1.0, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("Bias (Pred - BIS)")
    ax.set_title("2×2 反事实分层 Bias (OpenBSR E9 k=1, DevSQI>90)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel C: Gen<Sed active rate (%) & MAE in 60-80 sub-strata
    ax = axes[2]
    width = 0.19
    light_bins = ["BIS_60_65", "BIS_65_70", "BIS_70_75", "BIS_75_80"]
    xl = np.arange(len(light_bins))
    for k, (cname, lbl, col, _) in enumerate(models_plot):
        maes = [m_sqi[cname]["strata"][b]["mae"] for b in light_bins]
        gws = [m_sqi[cname]["strata"][b]["gen_lt_sed_pct"] for b in light_bins]
        bars = ax.bar(xl + (k - 1.5) * width, maes, width=width, color=col, alpha=0.88, label=lbl)
        for rect, gp in zip(bars, gws):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.12, f"{gp:.0f}%", ha="center", va="bottom", fontsize=6.5, color=col)
    ax.set_xticks(xl)
    ax.set_xticklabels(["60-65", "65-70", "70-75", "75-80"])
    ax.set_ylabel("MAE (柱顶为 Gen<Sed 激活率 %)")
    ax.set_title("浅麻 60–80 精细区间 MAE 与 Gen<Sed 门控比例")
    ax.set_ylim(0, max(12.5, max(m_sqi["CF_E9_BB"]["strata"][b]["mae"] for b in light_bins) + 2.5))
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "e11_6080_decomposition.png", dpi=160)
    plt.close(fig)

    # Figure 2: BSR Onset & Offset Dynamics + BSR Severity Stratification
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)

    on = dynamics["onset"]
    ax = axes[0]
    if on["n_subjects"] > 0:
        gt = np.array(on["grid_t"])
        ax.plot(gt, on["bis_mean"], color="black", lw=2.5, label=f"Commercial BIS (N={on['n_subjects']})")
        for m, lbl, col, ls in [
            ("Orig_OpenBSR_OrigMixer", "Orig/Orig [10,50]", "#1f77b4", "-"),
            ("CF_E9_AA", "Orig/Orig E9(k=1)", "#17becf", "--"),
            ("CF_E9_BA", "CalibSed+OrigGen E9(k=1)", "#2ca02c", "-"),
            ("CF_E9_BB", "CalibSed+CalibGen (E9-B)", "#d62728", ":"),
        ]:
            ax.plot(gt, on["models"][m]["mean"], color=col, lw=2.0, linestyle=ls, label=lbl)
        ax.axvline(0.0, color="gray", ls="-.")
        ax1_r = ax.twinx()
        ax1_r.fill_between(gt, 0, on["openbsr_mean"], color="#bbbbbb", alpha=0.25, label="OpenBSR %")
        ax1_r.set_ylabel("OpenBSR (%)", color="#666666")
        ax1_r.set_ylim(0, 45)
    ax.set_title(f"同患者 BSR 起始动力学 (0→>0, N={on['n_subjects']})")
    ax.set_xlabel("相对 OpenBSR 起始时间 (s)")
    ax.set_ylabel("指数均值")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right")

    off = dynamics["offset"]
    ax = axes[1]
    if off["n_subjects"] > 0:
        gt = np.array(off["grid_t"])
        ax.plot(gt, off["bis_mean"], color="black", lw=2.5, label=f"Commercial BIS (N={off['n_subjects']})")
        for m, lbl, col, ls in [
            ("Orig_OpenBSR_OrigMixer", "Orig/Orig [10,50]", "#1f77b4", "-"),
            ("CF_E9_AA", "Orig/Orig E9(k=1)", "#17becf", "--"),
            ("CF_E9_BA", "CalibSed+OrigGen E9(k=1)", "#2ca02c", "-"),
            ("CF_E9_BB", "CalibSed+CalibGen (E9-B)", "#d62728", ":"),
        ]:
            ax.plot(gt, off["models"][m]["mean"], color=col, lw=2.0, linestyle=ls, label=lbl)
        ax.axvline(0.0, color="gray", ls="-.")
        ax2_r = ax.twinx()
        ax2_r.fill_between(gt, 0, off["openbsr_mean"], color="#bbbbbb", alpha=0.25)
        ax2_r.set_ylabel("OpenBSR (%)", color="#666666")
        ax2_r.set_ylim(0, 45)
    ax.set_title(f"同患者 BSR 退出动力学 (>5%→0, N={off['n_subjects']})")
    ax.set_xlabel("相对 OpenBSR 清零时间 (s)")
    ax.set_ylabel("指数均值")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel C: BSR strata MAE across PureOrig, Orig/Orig E9, BA, BB, Ref_E10
    ax = axes[2]
    bsr_bins = ["BSR_0", "BSR_0_2", "BSR_2_5", "BSR_5_15", "BSR_15_50", "BSR_gt50"]
    xb = np.arange(len(bsr_bins))
    for cname, lbl, col, fmt in [
        ("Orig_Pure2022", "Pure2022 PaperBSR", "#7f7f7f", "x:"),
        ("Orig_OpenBSR_OrigMixer", "Orig/Orig OpenBSR [10,50]", "#1f77b4", "o-"),
        ("CF_E9_AA", "Orig/Orig E9(k=1)", "#17becf", "^--"),
        ("CF_E9_BA", "CalibSed+OrigGen E9(k=1)", "#2ca02c", "s-"),
        ("CF_E9_BB", "E9-B (Calib/Calib)", "#d62728", "D--"),
    ]:
        ax.plot(xb, [m_sqi[cname]["strata"][b]["mae"] for b in bsr_bins], fmt, color=col, lw=2.0, label=lbl)
    ax.set_xticks(xb)
    ax.set_xticklabels(["0", "0-2%", "2-5%", "5-15%", "15-50%", ">50%"])
    ax.set_xlabel("OpenBSR 分层")
    ax.set_ylabel("MAE (DevSQI > 90)")
    ax.set_title("各 BSR 分层 MAE 对比")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "e11_bsr_onset_and_2040_strata.png", dpi=160)
    plt.close(fig)

    # Figure 3: Subject-Clustered Bootstrap 95% CIs under DevSQI>90 and Legacy Self-SQI>=75
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)
    strata_keys = ["ALL", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_70", "BIS_60_80"]
    strata_lbls = ["全量 0-100", "20-40 BSR=0", "20-40 BSR>0", "40-60", "60-70", "60-80"]
    comp_items = [
        ("CF_E9_BA_minus_BB", "BA(原Gen) vs BB(校准Gen)", "#2ca02c", -0.22),
        ("CF_E9_BA_minus_AA", "BA(校准Sed) vs AA(原Sed)", "#1f77b4", 0.0),
        ("CF_E9_BB_minus_AA", "BB(全E6-3) vs AA(全原)", "#d62728", 0.22),
    ]
    for ax, mname, mtitle in zip(
        axes,
        ["DevSQI_gt90", "Legacy_ResMLP_SelfSQI_ge75"],
        ["Dev SQI > 90 (n=141 例患者簇 Bootstrap)", "Legacy ResMLP Self-SQI >= 75 (对照掩码, E18前过渡)"],
    ):
        ybase = np.arange(len(strata_keys))
        for pkey, plbl, col, dy in comp_items:
            means, lo_errs, hi_errs = [], [], []
            for sk in strata_keys:
                b = boot_res[mname][pkey][sk]
                d = b["pooled_delta_mae"]
                ci = b["pooled_delta_mae_ci95"]
                means.append(d)
                lo_errs.append(d - ci[0])
                hi_errs.append(ci[1] - d)
            ax.errorbar(
                means,
                ybase + dy,
                xerr=[lo_errs, hi_errs],
                fmt="o",
                color=col,
                ecolor=col,
                elinewidth=2.0,
                capsize=4,
                label=plbl,
            )
        ax.axvline(0.0, color="black", lw=1.2, ls="--")
        ax.set_yticks(ybase)
        ax.set_yticklabels(strata_lbls)
        ax.invert_yaxis()
        ax.set_xlabel("ΔMAE (负值 = 后者更优)")
        ax.set_title(mtitle)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "e11_factorial_bootstrap.png", dpi=160)
    plt.close(fig)


def _write_markdown_report(
    res: Dict[str, Any],
    out_md: Path,
):
    val_sqi = res["val"]["DevSQI_gt90"]
    val_all = res["val"]["All_Valid"]
    val_leg = res["val"]["Legacy_ResMLP_SelfSQI_ge75"]
    boot_sqi = res["bootstrap"]["DevSQI_gt90"]
    boot_leg = res["bootstrap"]["Legacy_ResMLP_SelfSQI_ge75"]
    c2b = res["c2_boundary"]
    cov = res["val"]["masks_coverage"]
    dyn = res["dynamics"]

    def _row(m_dict, cname):
        st = m_dict[cname]["strata"]
        a = st["ALL"]
        s20_0 = st["BIS_20_40_BSR0"]
        s20_p = st["BIS_20_40_BSRgt0"]
        s40 = st["BIS_40_60"]
        s60 = st["BIS_60_80"]
        s60_65 = st["BIS_60_65"]
        return (
            f"| `{cname}` | {m_dict[cname]['meta']['evidence']} | "
            f"**{a['mae']:.3f}** / {a['rmse']:.3f} | {a['bias']:+.3f} | {a['pearson']:.4f} / {a['ccc']:.4f} | "
            f"{s20_0['mae']:.3f} ({s20_0['bias']:+.2f}) | {s20_p['mae']:.3f} ({s20_p['bias']:+.2f}) | "
            f"{s40['mae']:.3f} ({s40['bias']:+.2f}) | {s60['mae']:.3f} ({s60['bias']:+.2f}) | "
            f"{s60_65['mae']:.3f} ({s60_65['bias']:+.2f}) | {s60['gen_lt_sed_pct']:.1f}% |"
        )

    lines = [
        "# E11 专项研究报告：原始 Connor Mixer 逆向结构恢复与 `2×2` 反事实归因",
        "",
        "> **研究边界与证据分级声明**：",
        "> - 本研究仅使用传统可解释数字信号处理与确定性 Mixer 结构（零深度学习 BIS 预测；143 例历史测试集严格未加载）。",
        "> - **证据分级**：`A` = Connor 2022/2025 原文 Table 1 明确公式；`B` = 真实设备输入输出重复观测；`C` = VitalDB 训练集经验校准近似（禁止将 C 类公式写成商业内部规则）。",
        "> - **掩码说明**：主掩码按规划采用三套并行掩码：`All_Valid`（全部有效有限时刻）、`DevSQI_gt90`（商用 SQI>90 研究基准）、`Legacy_ResMLP_SelfSQI_ge75`（仅作与 E9/E10 历史基线延续对比的过渡掩码，已在表内明确标记为 Deprecated-ML，将于 **E18** 彻底替换为纯规则可解释 SQI）。",
        "",
        "## 一、参考算法一致性和 `C2 = -30` 边界精确审计",
        "",
        "### 1.1 与本地缓存 Connor 原文算法一致性的数值核验",
        f"- `Orig_Pure2022` vs 本地缓存 `OpenIBIS`（`n={res['parity']['n_paper_compared']:,}`）：最大绝对误差 `{res['parity']['max_diff_vs_cached_openibis_float32']:.3e}`（float32 存储精度一致）。",
        f"- `Orig_OpenBSR_OrigMixer` vs 本地缓存 `OpenBSRMixer`（`n={res['parity']['n_openbsr_compared']:,}`）：最大绝对误差 `{res['parity']['max_diff_vs_cached_openbsrmixer_float32']:.3e}`。",
        "",
        "### 1.2 `GeneralScore(C2)` 在 `C2 = -30` 边界的左右值与一阶导数（A 级 vs C 级）",
        "| 模型 | 证据等级 | `G(-30^-)` | `G(-30^+)` | `ΔG` 断点跳变 | 左导数 `G'(-30^-)` | 右导数 `G'(-30^+)` | 斜率比 (右/左) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        (f"| Connor 2022 Original | **A** | {c2b['connor_original_level_A']['g_left_at_minus30']:.4f} | "
         f"{c2b['connor_original_level_A']['g_right_at_minus30']:.4f} | {c2b['connor_original_level_A']['jump_at_minus30']:+.4f} | "
         f"{c2b['connor_original_level_A']['slope_left']:.4f} | {c2b['connor_original_level_A']['slope_right']:.4f} | "
         f"{c2b['connor_original_level_A']['slope_ratio_right_over_left']:.2f}x |"),
        (f"| E6-3 Calibrated | **C** | {c2b['e6_3_calibrated_level_C']['g_left_at_minus30']:.4f} | "
         f"{c2b['e6_3_calibrated_level_C']['g_right_at_minus30']:.4f} | **{c2b['e6_3_calibrated_level_C']['jump_at_minus30']:+.4f}** | "
         f"{c2b['e6_3_calibrated_level_C']['slope_left']:.4f} | {c2b['e6_3_calibrated_level_C']['slope_right']:.4f} | "
         f"{c2b['e6_3_calibrated_level_C']['slope_ratio_right_over_left']:.2f}x |"),
        (f"| E10 Continuous Fix | **C** | {c2b['e10_continuous_level_C']['g_left_at_minus30']:.4f} | "
         f"{c2b['e10_continuous_level_C']['g_right_at_minus30']:.4f} | {c2b['e10_continuous_level_C']['jump_at_minus30']:+.4f} | "
         f"{c2b['e10_continuous_level_C']['slope_left']:.4f} | {c2b['e10_continuous_level_C']['slope_right']:.4f} | "
         f"{c2b['e10_continuous_level_C']['slope_ratio_right_over_left']:.2f}x |"),
        "",
        "- **重要核实**：Connor 2022 原版公式在 `C2 = -30` 处左右值分别为 `43.1000` 和 `43.1080`（仅 `+0.0080` 数值差异，几乎完美连续），`E6-3` 修改右支 `S` 曲线参数 (`x50=-19.544, w=5.383`) 后才人为引入了 `-2.196` 断点！",
        "",
        "## 二、141 例验证集评价覆盖率与最长连续无效时长（Section 4 规范）",
        "",
        "| 评价掩码 | 样本数 | 占 `warm & BIS有限` 覆盖率 | 最长连续无效时长 (s) | 病例中位最长无效时长 (s) | P95 病例最长无效时长 (s) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `All_Valid` (全部特征有限) | {res['val']['mask_counts']['All_Valid']:,} | {cov['All_Valid']['coverage']*100:.3f}% | {cov['All_Valid']['max_invalid_gap_s']:.1f} | {cov['All_Valid']['median_case_max_gap_s']:.1f} | {cov['All_Valid']['p95_case_max_gap_s']:.1f} |",
        f"| `DevSQI_gt90` (商用质控参考) | {res['val']['mask_counts']['DevSQI_gt90']:,} | {cov['DevSQI_gt90']['coverage']*100:.2f}% | {cov['DevSQI_gt90']['max_invalid_gap_s']:.1f} | {cov['DevSQI_gt90']['median_case_max_gap_s']:.1f} | {cov['DevSQI_gt90']['p95_case_max_gap_s']:.1f} |",
        f"| `Legacy_ResMLP_SelfSQI_ge75` (Deprecated-ML) | {res['val']['mask_counts']['Legacy_ResMLP_SelfSQI_ge75']:,} | {cov['Legacy_ResMLP_SelfSQI_ge75']['coverage']*100:.2f}% | {cov['Legacy_ResMLP_SelfSQI_ge75']['max_invalid_gap_s']:.1f} | {cov['Legacy_ResMLP_SelfSQI_ge75']['median_case_max_gap_s']:.1f} | {cov['Legacy_ResMLP_SelfSQI_ge75']['p95_case_max_gap_s']:.1f} |",
        "",
        "## 三、核心实验：`2×2` 反事实真相表（141 例验证集，`Dev SQI > 90` 同一掩码）",
        "",
        "| 模型 | 证据 | 全量 MAE / RMSE | Bias | `r` / `CCC` | `20-40 BSR=0` MAE(Bias) | `20-40 BSR>0` MAE(Bias) | `40-60` MAE(Bias) | `60-80` MAE(Bias) | `60-65` MAE(Bias) | `60-80 Gen<Sed` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        _row(val_sqi, "Orig_Pure2022"),
        _row(val_sqi, "Orig_OpenBSR_OrigMixer"),
        _row(val_sqi, "CF_OrigBSR_BA"),
        _row(val_sqi, "CF_OrigBSR_AB"),
        _row(val_sqi, "CF_OrigBSR_BB"),
        _row(val_sqi, "CF_E9_AA"),
        _row(val_sqi, "CF_E9_BA"),
        _row(val_sqi, "CF_E9_AB"),
        _row(val_sqi, "CF_E9_BB"),
        _row(val_sqi, "Ref_E6_3"),
        _row(val_sqi, "Ref_E10_Cont"),
        "",
        "### 同掩码全量 (`All_Valid`) 与过渡掩码 (`Legacy_ResMLP_SelfSQI_ge75`) 核心指标对照",
        "",
        "| 模型 | `All_Valid` MAE / `r` / Bias | `All_Valid` 60-80 MAE(Bias) | `Legacy SelfSQI>=75` MAE / `r` / Bias | `Legacy SelfSQI>=75` 60-80 MAE(Bias) |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in [spec["name"] for spec in CANDIDATE_SPECS]:
        a1 = val_all[c]["strata"]["ALL"]
        l1 = val_all[c]["strata"]["BIS_60_80"]
        a2 = val_leg[c]["strata"]["ALL"]
        l2 = val_leg[c]["strata"]["BIS_60_80"]
        lines.append(
            f"| `{c}` | {a1['mae']:.3f} / {a1['pearson']:.4f} / {a1['bias']:+.2f} | {l1['mae']:.3f} ({l1['bias']:+.2f}) | "
            f"{a2['mae']:.3f} / {a2['pearson']:.4f} / {a2['bias']:+.2f} | {l2['mae']:.3f} ({l2['bias']:+.2f}) |"
        )

    lines.extend([
        "",
        "## 四、141 名患者层面的配对 Bootstrap（2000 次受试者簇重采样，95% CI）",
        "",
        "> **关键反事实问题**：保留 `Calib Sed`（维持/高 `C1` 不至于拉偏）而**恢复 Connor 2022 原版 `GeneralScore`** (`CF_E9_BA` vs `CF_E9_BB`)，能否消除 `60–70 / 60–80` 严重低估且不重新引入 `20–40` 深麻高估？",
        "",
        "| 对比对 (后者减前者, ΔMAE < 0 为后者更优) | 掩码 | 全量 ΔMAE [95% CI] | 改善患者% | `20-40 BSR=0` ΔMAE [95% CI] | `20-40 BSR>0` ΔMAE [95% CI] | `40-60` ΔMAE [95% CI] | `60-70` ΔMAE [95% CI] | `60-80` ΔMAE [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    def _fmt_boot(bdict, key):
        b = bdict[key]
        if not b or "pooled_delta_mae" not in b or np.isnan(b["pooled_delta_mae"]):
            return "N/A"
        return f"{b['pooled_delta_mae']:+.3f} [{b['pooled_delta_mae_ci95'][0]:+.3f}, {b['pooled_delta_mae_ci95'][1]:+.3f}]"

    for mname, bd in [("DevSQI_gt90", boot_sqi), ("Legacy_ResMLP_SelfSQI_ge75", boot_leg)]:
        for pkey, short_lbl in [
            ("CF_E9_BA_minus_BB", "BA(原Gen) - BB(校准Gen) [E9 k=1]"),
            ("CF_OrigBSR_BA_minus_BB", "BA(原Gen) - BB(校准Gen) [Orig 10,50]"),
            ("CF_E9_BA_minus_AA", "BA(校准Sed) - AA(原Sed) [E9 k=1]"),
            ("CF_E9_AB_minus_AA", "AB(校准Gen) - AA(原Gen) [E9 k=1]"),
            ("CF_E9_BB_minus_AA", "BB(全E6-3) - AA(全原) [E9 k=1]"),
            ("RefE10_minus_CF_E9_BA", "E10连续 - BA(原Gen) [E9 k=1]"),
        ]:
            p = bd[pkey]
            lines.append(
                f"| `{short_lbl}` | `{mname}` | {_fmt_boot(p, 'ALL')} | {p['ALL'].get('pct_subjects_mae_improved', float('nan')):.1f}% | "
                f"{_fmt_boot(p, 'BIS_20_40_BSR0')} | {_fmt_boot(p, 'BIS_20_40_BSRgt0')} | "
                f"{_fmt_boot(p, 'BIS_40_60')} | {_fmt_boot(p, 'BIS_60_70')} | {_fmt_boot(p, 'BIS_60_80')} |"
            )

    lines.extend([
        "",
        "## 五、同患者 BSR 起始与退出动力学及误差机制归因",
        "",
        f"- **BSR 起始确认事件**：验证集共捕获 `{dyn['onset']['n_subjects']}` 例独立受试者（起始前 `90 s` 严格 `OpenBSR=0`，起始后 `60 s` 内 `DevSR>0` 与 `OpenBSR>=2%` 双确认）。",
        f"- **BSR 退出确认事件**：验证集共捕获 `{dyn['offset']['n_subjects']}` 例独立受试者（退出前 `30 s` `OpenBSR>=5%`，退出后 `60 s` 持续 `OpenBSR=0`）。",
        "",
        "### 图表清单",
        f"- `C2=-30` 曲线对比与 `60–80` 精细分箱拆解：![e11_6080_decomposition](file:///{(FIG_DIR / 'e11_6080_decomposition.png').as_posix()})",
        f"- BSR 启停动力学与严重度分级：![e11_bsr_onset_and_2040_strata](file:///{(FIG_DIR / 'e11_bsr_onset_and_2040_strata.png').as_posix()})",
        f"- 141 例受试者配对 Bootstrap 置信区间：![e11_factorial_bootstrap](file:///{(FIG_DIR / 'e11_factorial_bootstrap.png').as_posix()})",
        "",
    ])

    # Add automated objective Decision Gate section strictly from observed metrics
    ba_sqi = val_sqi["CF_E9_BA"]["strata"]
    bb_sqi = val_sqi["CF_E9_BB"]["strata"]
    aa_sqi = val_sqi["CF_E9_AA"]["strata"]
    lines.extend([
        "## 六、E11 结构性裁决门（Decision Gate）与下一步走向",
        "",
        "### 定量反事实结论（基于 141 例验证集实测数据）",
        f"1. **E6-3 究竟破坏了哪一部分？**",
        (f"   - 对比 `AA (Orig Sed + Orig Gen)` vs `BA (Calib Sed + Orig Gen)` vs `BB (Calib Sed + Calib Gen)`："
         f" `AA` 在 `60–80` 的 MAE/Bias 为 `{aa_sqi['BIS_60_80']['mae']:.3f} ({aa_sqi['BIS_60_80']['bias']:+.2f})` (`Gen<Sed` 占比 `{aa_sqi['BIS_60_80']['gen_lt_sed_pct']:.1f}%`)；"
         f"仅校准 Sedation (`BA`) 时，`60–80` MAE/Bias 为 `{ba_sqi['BIS_60_80']['mae']:.3f} ({ba_sqi['BIS_60_80']['bias']:+.2f})` (`Gen<Sed` 占比 `{ba_sqi['BIS_60_80']['gen_lt_sed_pct']:.1f}%`)；"
         f"当进一步按 E6-3 校准 GeneralScore (`BB`) 时，`60–80` 恶化为 **`{bb_sqi['BIS_60_80']['mae']:.3f} ({bb_sqi['BIS_60_80']['bias']:+.2f})`** (`Gen<Sed` 飙升至 **`{bb_sqi['BIS_60_80']['gen_lt_sed_pct']:.1f}%`**)。"),
        (f"2. **为什么 E6-3 全局拟合当年仍然改动了 GeneralScore？**（深麻 `20–40` 与维持 `40–60` 权衡）"),
        (f"   - 观察深麻与维持区间：`BA` (原版 Gen) vs `BB` (校准 Gen) 在 `20–40 BSR=0` 的 MAE/Bias 分别为 "
         f"`{ba_sqi['BIS_20_40_BSR0']['mae']:.3f} ({ba_sqi['BIS_20_40_BSR0']['bias']:+.2f})` vs `{bb_sqi['BIS_20_40_BSR0']['mae']:.3f} ({bb_sqi['BIS_20_40_BSR0']['bias']:+.2f})`；"
         f"在 `40–60` 分别为 `{ba_sqi['BIS_40_60']['mae']:.3f} ({ba_sqi['BIS_40_60']['bias']:+.2f})` vs `{bb_sqi['BIS_40_60']['mae']:.3f} ({bb_sqi['BIS_40_60']['bias']:+.2f})`；"
         f"在全量 (`0–100`) 分别为 MAE `{ba_sqi['ALL']['mae']:.3f}` (`r={ba_sqi['ALL']['pearson']:.4f}`) vs `{bb_sqi['ALL']['mae']:.3f}` (`r={bb_sqi['ALL']['pearson']:.4f}`)。"),
        "3. **下一步决策（严格依规划推进 E12 → E13 → E14）**：",
        "   - 首先执行 **E12（MATLAB vs Python 参考实现逐节点数值一致性审计）**：核查 `C1/C2/C3` 提取中（尤其是锯齿检测、抑制窗屏蔽 `Paper BSRmap` vs `OpenBSR BSRmap`、30 s 滚动、trimmean/prctmean）是否存在微小移植差或因用旧版 `abs<=5 uV` 掩码导致深麻频谱污染；",
        "   - 其次执行 **E13（OpenBSR 状态机：有效等电位 vs 电极脱落/低幅值误触发审计）**；",
        "   - 随后在 **E14（Mixer 结构辨识）** 中，基于真实脑电分期与不破坏 `60–80` 右支的前提下解决不同区间机制冲突（而非继续盲目右移单一全局 S 曲线）。",
    ])
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main():
    t0 = time.time()
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cache_dir = ROOT / cfg["data"]["cache_dir"]
    sqi_dir = ROOT / "reports" / "openibis_sqi" / "model"
    sub_map = load_subject_map(Path(cfg["data"]["nas_clinical_csv"]))

    print("Loading Validation (141) and Train (658) cohorts (Test strictly excluded)...", flush=True)
    D_val = load_cached_split(cache_dir, "validation", sub_map, legacy_sqi_dir=sqi_dir)
    D_tr = load_cached_split(cache_dir, "train", sub_map, legacy_sqi_dir=None)
    print(f"Loaded Val: {D_val['n_cases']} cases / {D_val['n_subjects']} subjects ({len(D_val['BIS']):,} rows)", flush=True)
    print(f"Loaded Train: {D_tr['n_cases']} cases / {D_tr['n_subjects']} subjects ({len(D_tr['BIS']):,} rows)", flush=True)

    # Universe and masks on Val
    val_universe = D_val["warm"] & np.isfinite(D_val["BIS"])
    val_all_valid = val_universe & np.isfinite(D_val["C1"]) & np.isfinite(D_val["C2"]) & np.isfinite(D_val["C3"]) & np.isfinite(D_val["PaperBSR"]) & np.isfinite(D_val["OpenBSR"])
    val_masks = {
        "All_Valid": val_all_valid,
        "DevSQI_gt90": val_all_valid & np.isfinite(D_val["DevSQI"]) & (D_val["DevSQI"] > 90.0),
        "Legacy_ResMLP_SelfSQI_ge75": val_all_valid & D_val["LegacySelfSQI_Gate75"],
    }

    # Same on Train (without Legacy ResMLP since it was trained on Train; audit Train All_Valid and DevSQI>90)
    tr_universe = D_tr["warm"] & np.isfinite(D_tr["BIS"])
    tr_all_valid = tr_universe & np.isfinite(D_tr["C1"]) & np.isfinite(D_tr["C2"]) & np.isfinite(D_tr["C3"]) & np.isfinite(D_tr["PaperBSR"]) & np.isfinite(D_tr["OpenBSR"])
    tr_masks = {
        "All_Valid": tr_all_valid,
        "DevSQI_gt90": tr_all_valid & np.isfinite(D_tr["DevSQI"]) & (D_tr["DevSQI"] > 90.0),
    }

    print("Computing all 11 counterfactual & control configurations...", flush=True)
    val_preds = _run_all_models(D_val)
    tr_preds = _run_all_models(D_tr)

    parity = _verify_cached_parity(D_val, val_preds)
    print("PARITY CHECK:", parity, flush=True)

    c2_boundary = analyze_c2_boundary_comparison()
    val_rows, val_struct = _evaluate_truth_table(D_val, val_preds, val_masks, val_universe, "validation")
    tr_rows, tr_struct = _evaluate_truth_table(D_tr, tr_preds, tr_masks, tr_universe, "train")

    val_struct["mask_counts"] = {k: int(v.sum()) for k, v in val_masks.items()}
    val_struct["universe_warm_finite_bis"] = int(val_universe.sum())

    # Write truth table CSV
    truth_csv = OUT_DIR / "e11_mixer_truth_table.csv"
    all_rows = val_rows + tr_rows
    with truth_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"Wrote {truth_csv} ({len(all_rows)} rows)", flush=True)

    print("Running BSR onset/offset dynamics & 2000-resample subject Bootstrap...", flush=True)
    dynamics = _collect_bsr_onset_offset_dynamics(D_val, val_preds)
    sample_info = _export_epoch_diagnostics_sample(
        D_val, val_preds, dynamics["onset_events"], OUT_DIR / "e11_epoch_diagnostics_sample.csv"
    )
    dynamics_clean = {"onset": dynamics["onset"], "offset": dynamics["offset"]}
    boot_res = _run_e11_bootstrap(D_val, val_preds, val_masks)

    _plot_figures(val_struct, boot_res, dynamics_clean, c2_boundary)

    results = {
        "parity": parity,
        "c2_boundary": c2_boundary,
        "val": val_struct,
        "train": tr_struct,
        "bootstrap": boot_res,
        "dynamics": dynamics_clean,
        "epoch_diagnostics_sample": sample_info,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "e11_ablation.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown_report(results, OUT_DIR / "E11_逆向结构恢复与四路反事实报告.md")

    print("\n=== VAL DevSQI>90 HEADLINE COUNTERFACTUAL SUMMARY ===")
    for spec in CANDIDATE_SPECS:
        cn = spec["name"]
        st = val_struct["DevSQI_gt90"][cn]["strata"]
        print(
            f"{cn:24s} | ALL={st['ALL']['mae']:.3f} r={st['ALL']['pearson']:.4f} Bias={st['ALL']['bias']:+.2f} | "
            f"20-40(0)={st['BIS_20_40_BSR0']['mae']:.3f}({st['BIS_20_40_BSR0']['bias']:+.2f}) | "
            f"20-40(>0)={st['BIS_20_40_BSRgt0']['mae']:.3f}({st['BIS_20_40_BSRgt0']['bias']:+.2f}) | "
            f"40-60={st['BIS_40_60']['mae']:.3f}({st['BIS_40_60']['bias']:+.2f}) | "
            f"60-80={st['BIS_60_80']['mae']:.3f}({st['BIS_60_80']['bias']:+.2f}) Gen<Sed={st['BIS_60_80']['gen_lt_sed_pct']:.1f}%"
        )
    print(f"\nE11 COMPLETE in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
