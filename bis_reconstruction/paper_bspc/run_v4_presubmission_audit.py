"""V4 Pre-Submission Audit Script for SD-BIS (BSPC Round-3 Major Revision).

Strictly read-only on locked caches, configs, core modules, and NAS VitalDB files.
Produces `major_revision_audit_v4.json` containing:
1. Exact 1,399/1,399 VitalDB `subjectid` uniqueness verification across all 4 cohorts.
2. Exact 5-way M3 -> M6 Holdout (n=300) partition check summing to 6,694,557 epochs.
3. Table 4 pairwise common-valid OpenIBIS vs. SD-BIS benchmark on Holdout.
4. Risk-Coverage matched-coverage 2,000-replicate subject-clustered bootstrap CI.
5. Patient-level & contiguous-run clinical overestimation risk audit for BSR Awake Clear
   and Low-Amp Guard under genuine burst suppression (SR_ref >= 5%).
6. 16-case Holdout 128 Hz real commercial BIS/BIS reference comparison across
   M4_ArbBase, M5_Coupled, and M6_SD_BIS (core MAE, blanking s/case, switching steps).
7. Clean subprocess single-core workstation CPU & RSS memory profile (without tracemalloc).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if VITALDB_WHEEL.exists() and str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

import vitaldb  # noqa: E402

from bis_reconstruction.core.e30_pipeline import _select_active_channel  # noqa: E402
from bis_reconstruction.core.e30d_cache import build_dual_raw_psd_fields  # noqa: E402
from bis_reconstruction.core.e31_pipeline import E31Config, infer_e31_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.e32_pipeline import E32Config, infer_e32_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict  # noqa: E402
from bis_reconstruction.core.ingest_timebase import stitch_dual_eeg_segments  # noqa: E402
from bis_reconstruction.core.io_loader import load_subject_map  # noqa: E402
from bis_reconstruction.core.mixer_original import mixer_connor_original  # noqa: E402
from bis_reconstruction.experiments.e30b_sqi_audit import (  # noqa: E402
    FS_HZ,
    _SimpleTrack,
    _inject_fault_waveform,
)
from bis_reconstruction.experiments.e30e_independent_validation import load_locked_e30d_config  # noqa: E402
from bis_reconstruction.experiments.e31_calibration_and_audit import _resolve_vital_dir  # noqa: E402
from bis_reconstruction.experiments.e32_calibration_and_audit import resolve_nas_path  # noqa: E402
from bis_reconstruction.paper_bspc.run_major_revision_audits import (  # noqa: E402
    E31_CFG_PATH,
    E32_CFG_PATH,
    HO_FEAT_DIR,
    HO_MAN_PATH,
    _load_full_case,
)

PAPER_DIR = ROOT / "bis_reconstruction" / "paper_bspc"
MANIFEST_PATH = PAPER_DIR / "reproducibility_manifest.json"
OUT_V4_PATH = PAPER_DIR / "major_revision_audit_v4.json"

RC_FINE_THRS: Tuple[float, ...] = (
    0.0, 20.0, 40.0, 50.0, 60.0, 65.0, 68.0, 70.0, 72.0,
    74.0, 75.0, 76.0, 77.0, 78.0, 79.0, 80.0, 82.0, 85.0,
)


def _run_lengths(mask: np.ndarray, seg: np.ndarray) -> List[int]:
    """Return contiguous True run lengths (in 0.5-s epochs) respecting segment breaks."""
    runs: List[int] = []
    cur = 0
    prev_seg = None
    for m, s in zip(mask, seg):
        if m and (prev_seg is None or s == prev_seg):
            cur += 1
        elif m:
            if cur > 0:
                runs.append(cur)
            cur = 1
        else:
            if cur > 0:
                runs.append(cur)
                cur = 0
        prev_seg = s
    if cur > 0:
        runs.append(cur)
    return runs


def _empty_bsr_risk() -> Dict[str, Any]:
    return {
        "n_ep": 0,
        "n_cases": 0,
        "sum_e_m6": 0.0,
        "sum_e_alt": 0.0,
        "sum_ae_m6": 0.0,
        "sum_ae_alt": 0.0,
        "shift_ge15": 0,
        "shift_ge20": 0,
        "shift_ge15_cases": 0,
        "shift_ge20_cases": 0,
        "ref_lt40_n": 0,
        "m6_ge50_when_lt40": 0,
        "alt_ge50_when_lt40": 0,
        "m6_ge60_when_lt40": 0,
        "alt_ge60_when_lt40": 0,
        "new_fl50_n": 0,
        "new_fl60_n": 0,
        "new_fl50_cases": 0,
        "new_fl60_cases": 0,
    }


def _accumulate_bsr_case(
    cid: int,
    trig: np.ndarray,
    seg: np.ndarray,
    bis: np.ndarray,
    y6: np.ndarray,
    y_alt: np.ndarray,
    risk: Dict[str, Any],
    case_list: List[Dict[str, Any]],
    runs_all: List[int],
    fl50_runs: List[int],
    fl60_runs: List[int],
) -> None:
    n_t = int(np.sum(trig))
    if n_t == 0:
        return
    risk["n_ep"] += n_t
    risk["n_cases"] += 1
    diff_shift = y6[trig] - y_alt[trig]
    e6 = y6[trig] - bis[trig]
    ea = y_alt[trig] - bis[trig]
    risk["sum_e_m6"] += float(np.sum(e6))
    risk["sum_e_alt"] += float(np.sum(ea))
    risk["sum_ae_m6"] += float(np.sum(np.abs(e6)))
    risk["sum_ae_alt"] += float(np.sum(np.abs(ea)))

    s15 = int(np.sum(diff_shift >= 15.0))
    s20 = int(np.sum(diff_shift >= 20.0))
    risk["shift_ge15"] += s15
    risk["shift_ge20"] += s20
    if s15 > 0:
        risk["shift_ge15_cases"] += 1
    if s20 > 0:
        risk["shift_ge20_cases"] += 1

    lt40 = trig & (bis < 40.0)
    risk["ref_lt40_n"] += int(np.sum(lt40))
    m6_50 = lt40 & (y6 >= 50.0)
    alt_50 = lt40 & (y_alt >= 50.0)
    m6_60 = lt40 & (y6 >= 60.0)
    alt_60 = lt40 & (y_alt >= 60.0)
    new_50 = m6_50 & (~alt_50)
    new_60 = m6_60 & (~alt_60)

    risk["m6_ge50_when_lt40"] += int(np.sum(m6_50))
    risk["alt_ge50_when_lt40"] += int(np.sum(alt_50))
    risk["m6_ge60_when_lt40"] += int(np.sum(m6_60))
    risk["alt_ge60_when_lt40"] += int(np.sum(alt_60))
    risk["new_fl50_n"] += int(np.sum(new_50))
    risk["new_fl60_n"] += int(np.sum(new_60))
    if np.any(new_50):
        risk["new_fl50_cases"] += 1
        fl50_runs.extend(_run_lengths(new_50, seg))
    if np.any(new_60):
        risk["new_fl60_cases"] += 1
        fl60_runs.extend(_run_lengths(new_60, seg))

    c_runs = _run_lengths(trig, seg)
    runs_all.extend(c_runs)
    case_list.append(
        {
            "cid": int(cid),
            "n_ep": n_t,
            "dur_s": float(n_t * 0.5),
            "max_run_s": float(max(c_runs) * 0.5) if c_runs else 0.0,
            "mean_shift": round(float(np.mean(diff_shift)), 3),
            "max_shift": round(float(np.max(diff_shift)), 3),
            "m6_mae": round(float(np.mean(np.abs(e6))), 3),
            "alt_mae": round(float(np.mean(np.abs(ea))), 3),
            "new_fl50": int(np.sum(new_50)),
            "new_fl60": int(np.sum(new_60)),
        }
    )


def _v4_holdout_worker(cids: List[int]) -> Dict[str, Any]:
    cfg_32 = E32Config.from_json(E32_CFG_PATH)
    cfg_nla = replace(cfg_32, bsr_mixer_cfg=replace(cfg_32.bsr_mixer_cfg, bsr_low_amp_guard_enabled=False))
    cfg_naw = replace(cfg_32, bsr_mixer_cfg=replace(cfg_32.bsr_mixer_cfg, bsr_awake_clear_enabled=False))

    aw_risk, la_risk = _empty_bsr_risk(), _empty_bsr_risk()
    aw_cases, la_cases = [], []
    aw_runs, la_runs = [], []
    aw_fl50_runs, aw_fl60_runs = [], []
    la_fl50_runs, la_fl60_runs = [], []

    rc_case_m6: List[Tuple[int, float]] = []
    rc_case_m3: Dict[float, List[Tuple[int, float]]] = {t: [] for t in RC_FINE_THRS}
    ob_com = {k: [0, 0.0, 0.0, 0.0, 0.0] for k in ("D90", "DS15", "WARM", "LOW", "HIGH_EMG", "BSR")}
    part_cnt = {
        "warm_total": 0,
        "both_valid_act1": 0,
        "both_valid_act2_rescue": 0,
        "m6_valid_m3_nan": 0,
        "both_nan": 0,
        "m6_blank_m3_valid_total": 0,
    }

    for cid in cids:
        feats, ev = _load_full_case(HO_FEAT_DIR, cid)
        bis, dsqi, dsr = ev["bis"], ev["dev_sqi"], ev["dev_sr"]
        seg, seg_t = feats["seg"], feats["seg_elapsed_s"]
        fin_bis = np.isfinite(bis)
        warm = (seg_t >= 15.0) & fin_bis
        d90 = fin_bis & np.isfinite(dsqi) & (dsqi > 90.0)
        ds15 = fin_bis & np.isfinite(dsqi) & (dsqi >= 15.0)
        low_sqi = ds15 & (dsqi < 75.0)
        high_hf = ds15 & ((feats["pow_47_63_db_ch1"] > -10.0) | (feats["hf_47_63_frac_ch1"] >= 0.15))
        bsr_gen = ds15 & np.isfinite(dsr) & (dsr >= 5.0)

        o6 = infer_e32_from_eeg_dict(feats, cfg_32)
        ola = infer_e32_from_eeg_dict(feats, cfg_nla)
        oaw = infer_e32_from_eeg_dict(feats, cfg_naw)
        ob = np.asarray(
            mixer_connor_original(feats["c1_ob_ch1"], feats["c2_ob_ch1"], feats["c3_ob_ch1"], feats["openbsr_ch1"])["final"],
            dtype=np.float64,
        )

        y6 = np.asarray(o6["bis_out"], dtype=np.float64)
        yla = np.asarray(ola["bis_out"], dtype=np.float64)
        yaw = np.asarray(oaw["bis_out"], dtype=np.float64)
        y3 = np.asarray(o6["ch1"]["bis_raw"], dtype=np.float64)
        q1 = np.asarray(o6["ch1"]["sqi"], dtype=np.float64)
        act32 = np.asarray(o6["active_channel"], dtype=np.int8)

        f6 = np.isfinite(y6)
        f3 = np.isfinite(y3)
        fin6 = warm & f6

        part_cnt["warm_total"] += int(np.sum(warm))
        part_cnt["both_valid_act1"] += int(np.sum(warm & f3 & f6 & (act32 == 1)))
        part_cnt["both_valid_act2_rescue"] += int(np.sum(warm & f3 & f6 & (act32 == 2)))
        part_cnt["m6_valid_m3_nan"] += int(np.sum(warm & (~f3) & f6))
        part_cnt["both_nan"] += int(np.sum(warm & (~f3) & (~f6)))
        part_cnt["m6_blank_m3_valid_total"] += int(np.sum(warm & f3 & (~f6)))

        rc_case_m6.append((int(np.sum(fin6)), float(np.sum(np.abs(y6[fin6] - bis[fin6])))))
        fin_q1 = warm & f3 & np.isfinite(q1)
        for thr in RC_FINE_THRS:
            mk = fin_q1 & (q1 >= thr)
            rc_case_m3[thr].append((int(np.sum(mk)), float(np.sum(np.abs(y3[mk] - bis[mk])))))

        com_ob = np.isfinite(ob) & f6
        for sk, sm in (
            ("D90", d90 & com_ob),
            ("DS15", ds15 & com_ob),
            ("WARM", warm & com_ob),
            ("LOW", low_sqi & com_ob),
            ("HIGH_EMG", high_hf & com_ob),
            ("BSR", bsr_gen & com_ob),
        ):
            ns = int(np.sum(sm))
            if ns:
                ob_com[sk][0] += ns
                ob_com[sk][1] += float(np.sum(np.abs(ob[sm] - bis[sm])))
                ob_com[sk][2] += float(np.sum(np.abs(y6[sm] - bis[sm])))
                ob_com[sk][3] += float(np.sum(ob[sm] - bis[sm]))
                ob_com[sk][4] += float(np.sum(y6[sm] - bis[sm]))

        b_m6 = np.where(act32 == 1, o6["ch1"]["bsr_iso"], np.where(act32 == 2, o6["ch2"]["bsr_iso"], np.nan))
        b_nla = np.where(act32 == 1, ola["ch1"]["bsr_iso"], np.where(act32 == 2, ola["ch2"]["bsr_iso"], np.nan))
        b_naw = np.where(act32 == 1, oaw["ch1"]["bsr_iso"], np.where(act32 == 2, oaw["ch2"]["bsr_iso"], np.nan))
        sr5 = np.isfinite(dsr) & (dsr >= 5.0)
        la_trig = warm & f6 & np.isfinite(yla) & np.isfinite(b_m6) & np.isfinite(b_nla) & ((b_nla - b_m6) > 0.5) & sr5
        aw_trig = warm & f6 & np.isfinite(yaw) & np.isfinite(b_m6) & np.isfinite(b_naw) & ((b_naw - b_m6) > 0.5) & sr5

        _accumulate_bsr_case(cid, aw_trig, seg, bis, y6, yaw, aw_risk, aw_cases, aw_runs, aw_fl50_runs, aw_fl60_runs)
        _accumulate_bsr_case(cid, la_trig, seg, bis, y6, yla, la_risk, la_cases, la_runs, la_fl50_runs, la_fl60_runs)

    return {
        "part_cnt": part_cnt,
        "rc_case_m6": rc_case_m6,
        "rc_case_m3": rc_case_m3,
        "ob_com": ob_com,
        "aw_risk": aw_risk,
        "la_risk": la_risk,
        "aw_cases": aw_cases,
        "la_cases": la_cases,
        "aw_runs": aw_runs,
        "la_runs": la_runs,
        "aw_fl50_runs": aw_fl50_runs,
        "aw_fl60_runs": aw_fl60_runs,
        "la_fl50_runs": la_fl50_runs,
        "la_fl60_runs": la_fl60_runs,
    }


def _summarize_bsr(risk: Dict[str, Any], c_list: List[Dict[str, Any]], runs_all: List[int], fl50_r: List[int], fl60_r: List[int]) -> Dict[str, Any]:
    c_sorted = sorted(c_list, key=lambda x: x["n_ep"], reverse=True)
    tot = max(int(risk["n_ep"]), 1)
    durs = np.asarray([c["dur_s"] for c in c_sorted], dtype=np.float64)
    runs_s = np.asarray(runs_all, dtype=np.float64) * 0.5 if runs_all else np.asarray([0.0])
    fl50_s = np.asarray(fl50_r, dtype=np.float64) * 0.5 if fl50_r else np.asarray([0.0])
    fl60_s = np.asarray(fl60_r, dtype=np.float64) * 0.5 if fl60_r else np.asarray([0.0])
    return {
        "n_epochs": int(risk["n_ep"]),
        "total_duration_s": float(risk["n_ep"] * 0.5),
        "n_cases": int(risk["n_cases"]),
        "concentration_top1_pct": float(c_sorted[0]["n_ep"] / tot * 100.0),
        "concentration_top3_pct": float(sum(c["n_ep"] for c in c_sorted[:3]) / tot * 100.0),
        "concentration_top5_pct": float(sum(c["n_ep"] for c in c_sorted[:5]) / tot * 100.0),
        "per_case_dur_median_s": float(np.median(durs)),
        "per_case_dur_iqr_s": [float(np.percentile(durs, 25)), float(np.percentile(durs, 75))],
        "per_case_dur_max_s": float(np.max(durs)),
        "n_contiguous_runs": int(len(runs_all)),
        "run_len_median_s": float(np.median(runs_s)),
        "run_len_p95_s": float(np.percentile(runs_s, 95)),
        "run_len_max_s": float(np.max(runs_s)),
        "runs_ge_10s": int(np.sum(runs_s >= 10.0)),
        "runs_ge_30s": int(np.sum(runs_s >= 30.0)),
        "runs_ge_60s": int(np.sum(runs_s >= 60.0)),
        "m6_mae": float(risk["sum_ae_m6"] / tot),
        "no_mod_mae": float(risk["sum_ae_alt"] / tot),
        "m6_bias": float(risk["sum_e_m6"] / tot),
        "no_mod_bias": float(risk["sum_e_alt"] / tot),
        "upward_shift_ge15_epochs": int(risk["shift_ge15"]),
        "upward_shift_ge15_pct": float(risk["shift_ge15"] / tot * 100.0),
        "upward_shift_ge15_cases": int(risk["shift_ge15_cases"]),
        "upward_shift_ge20_epochs": int(risk["shift_ge20"]),
        "upward_shift_ge20_pct": float(risk["shift_ge20"] / tot * 100.0),
        "upward_shift_ge20_cases": int(risk["shift_ge20_cases"]),
        "deep_ref_lt40_epochs": int(risk["ref_lt40_n"]),
        "m6_ge50_when_lt40": int(risk["m6_ge50_when_lt40"]),
        "no_mod_ge50_when_lt40": int(risk["alt_ge50_when_lt40"]),
        "new_false_light_ge50_epochs": int(risk["new_fl50_n"]),
        "new_false_light_ge50_cases": int(risk["new_fl50_cases"]),
        "new_false_light_ge50_max_run_s": float(np.max(fl50_s)),
        "new_false_light_ge50_runs_ge30s": int(np.sum(fl50_s >= 30.0)),
        "m6_ge60_when_lt40": int(risk["m6_ge60_when_lt40"]),
        "no_mod_ge60_when_lt40": int(risk["alt_ge60_when_lt40"]),
        "new_false_light_ge60_epochs": int(risk["new_fl60_n"]),
        "new_false_light_ge60_cases": int(risk["new_fl60_cases"]),
        "new_false_light_ge60_max_run_s": float(np.max(fl60_s)),
        "new_false_light_ge60_runs_ge30s": int(np.sum(fl60_s >= 30.0)),
        "top5_cases": c_sorted[:5],
    }


def verify_subject_disjointness() -> Dict[str, Any]:
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    clin_csv = resolve_nas_path("clinical_data.csv")
    sub_map = load_subject_map(clin_csv)
    cohort_subs: Dict[str, List[str]] = {}
    seen_subs: set[str] = set()
    counts: Dict[str, Dict[str, int]] = {}
    for cname, cids in man["cohort_caseids"].items():
        subs = [str(sub_map[int(c)]) for c in cids]
        uniq = set(subs)
        overlap = len(seen_subs & uniq)
        assert len(cids) == len(uniq), f"Intra-cohort duplicate subjectid in {cname}"
        assert overlap == 0, f"Cross-cohort subjectid overlap in {cname}: {overlap}"
        seen_subs |= uniq
        cohort_subs[cname] = subs
        counts[cname] = {"cases": len(cids), "unique_subjects": len(uniq), "cross_overlap": overlap}
    return {
        "total_cases": sum(len(v) for v in man["cohort_caseids"].values()),
        "total_unique_subjects": len(seen_subs),
        "cross_cohort_overlap": 0,
        "cohort_breakdown": counts,
        "cohort_subjectids": cohort_subs,
    }


def run_16case_clinical_ref_comparison() -> Dict[str, Any]:
    cfg_d = load_locked_e30d_config(verify_sha256=False)
    cfg_31 = E31Config.from_json(E31_CFG_PATH)
    cfg_32 = E32Config.from_json(E32_CFG_PATH)
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    chosen = [int(c) for c in man["waveform_128hz_audit_caseids"]["holdout_16"]]
    vital_dir = _resolve_vital_dir()

    protocols = (
        "F1_Flatline_Disconnect",
        "F4_ADC_Saturation",
        "F5_Electrocautery_HF",
        "F7_Periodic_Pulse",
        "D_drift_PreFault",
        "S2_Async_Dual",
    )
    models = ("M4_ArbBase", "M5_Coupled", "M6_SD_BIS")
    stats = {
        p: {
            m: {
                "core_ref_ae": [],
                "rec_ref_ae": [],
                "sw_steps": [],
                "wrong_ch_ep": 0,
                "core_n": 0,
                "blank_ep_full": 0,
            }
            for m in models
        }
        for p in protocols
    }

    for cid in chosen:
        vp = vital_dir / f"{cid:04d}.vital"
        vf = vitaldb.VitalFile(str(vp), ["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
        trk1, trk2 = vf.find_track("BIS/EEG1_WAV"), vf.find_track("BIS/EEG2_WAV")
        if trk1 is None or trk2 is None:
            continue
        feats_npz, ev_npz = _load_full_case(HO_FEAT_DIR, cid)
        segments, _ = stitch_dual_eeg_segments(trk1, trk2, float(vf.dtstart), 128.0, cfg_32.macro_gap_s)
        dsqi, hf1 = ev_npz["dev_sqi"], feats_npz["hf_47_63_frac_ch1"]
        seg_id_arr, seg_t_arr = feats_npz["seg"], feats_npz["seg_elapsed_s"]
        bis_npz = ev_npz["bis"]

        found = None
        for sg in segments:
            if len(sg.eeg1) < int(190 * FS_HZ):
                continue
            idx_sg = np.flatnonzero(seg_id_arr == int(sg.seg_id))
            if len(idx_sg) < 380:
                continue
            for k0 in range(30, len(idx_sg) - 380, 20):
                sl = idx_sg[k0 : k0 + 380]
                if np.mean(dsqi[sl] > 80.0) > 0.90 and np.mean(hf1[sl] < 0.12) > 0.90:
                    i0 = int(round(float(seg_t_arr[sl[0]]) * FS_HZ))
                    if i0 + int(190 * FS_HZ) <= len(sg.eeg1):
                        found = (sg, i0, sl[0])
                        break
            if found is not None:
                break
        if found is None:
            continue
        sg, i0, idx0 = found
        e1 = np.asarray(sg.eeg1[i0 : i0 + int(190 * FS_HZ)], dtype=np.float64)
        e2 = np.asarray(sg.eeg2[i0 : i0 + int(190 * FS_HZ)], dtype=np.float64)
        t_seg0 = float(seg_t_arr[idx0])
        idx_sg_all = np.flatnonzero(seg_id_arr == int(sg.seg_id))
        t_sg_all = seg_t_arr[idx_sg_all]
        bis_sg_all = bis_npz[idx_sg_all]

        t1_c, t2_c = _SimpleTrack(e1, 0.0), _SimpleTrack(e2, 0.0)
        t_pc = extract_eeg_only_feature_dict(t1_c, t2_c, 0.0, cid, cfg_32.macro_gap_s)["t_pc"]
        q_t = t_seg0 + t_pc
        pos = np.searchsorted(t_sg_all, q_t)
        bis_ref = np.full(len(t_pc), np.nan)
        for ii, p_idx in enumerate(pos):
            best_j, best_d = None, 0.6
            for cand in (p_idx - 1, p_idx):
                if 0 <= cand < len(t_sg_all):
                    dd = abs(float(t_sg_all[cand]) - float(q_t[ii]))
                    if dd < best_d:
                        best_d, best_j = dd, cand
            if best_j is not None:
                bis_ref[ii] = bis_sg_all[best_j]

        full_win = (t_pc >= 70.0) & (t_pc <= 100.0)
        core_win = (t_pc >= 74.0) & (t_pc <= 98.0)
        rec_win = (t_pc > 100.0) & (t_pc <= 130.0)
        sw_win = (t_pc >= 65.0) & (t_pc <= 135.0)

        def _eval(pname: str, w1: np.ndarray, w2: np.ndarray, expect_dual: bool) -> None:
            tf1, tf2 = _SimpleTrack(w1, 0.0), _SimpleTrack(w2, 0.0)
            ff = extract_eeg_only_feature_dict(tf1, tf2, 0.0, cid, cfg_32.macro_gap_s)
            ff.update(build_dual_raw_psd_fields(tf1, tf2, 0.0, cfg_32.macro_gap_s))
            o31 = infer_e31_from_eeg_dict(ff, cfg_31)
            o32 = infer_e32_from_eeg_dict(ff, cfg_32)
            act_arb = _select_active_channel(o32["ch1"], o32["ch2"], ff["caseid"], ff["seg"], cfg_d.selection)
            y_arb = np.where(act_arb == 1, o32["ch1"]["bis_raw"], np.where(act_arb == 2, o32["ch2"]["bis_raw"], np.nan))
            act_arb = np.where(np.isfinite(y_arb), act_arb, np.int8(0)).astype(np.int8)

            for mname, (yb, act) in (
                ("M4_ArbBase", (y_arb, act_arb)),
                ("M5_Coupled", (np.asarray(o31["bis_out"], dtype=np.float64), np.asarray(o31["active_channel"], dtype=np.int8))),
                ("M6_SD_BIS", (np.asarray(o32["bis_out"], dtype=np.float64), np.asarray(o32["active_channel"], dtype=np.int8))),
            ):
                st = stats[pname][mname]
                mk_c = core_win & np.isfinite(yb) & np.isfinite(bis_ref)
                mk_r = rec_win & np.isfinite(yb) & np.isfinite(bis_ref)
                if np.any(mk_c):
                    st["core_ref_ae"].extend(np.abs(yb[mk_c] - bis_ref[mk_c]).tolist())
                if np.any(mk_r):
                    st["rec_ref_ae"].extend(np.abs(yb[mk_r] - bis_ref[mk_r]).tolist())
                st["core_n"] += int(np.sum(core_win))
                st["wrong_ch_ep"] += int(np.sum(core_win & (act != 0 if expect_dual else act == 1)))
                st["blank_ep_full"] += int(np.sum(full_win & (act == 0)))
                for k in range(1, len(t_pc)):
                    if sw_win[k] and act[k - 1] in (1, 2) and act[k] in (1, 2) and act[k - 1] != act[k]:
                        if np.isfinite(yb[k - 1]) and np.isfinite(yb[k]):
                            st["sw_steps"].append(abs(float(yb[k] - yb[k - 1])))

        w1_f1 = _inject_fault_waveform(e1, "F1_Flatline_Disconnect", 70.0, 100.0)
        _eval("F1_Flatline_Disconnect", w1_f1, e2, False)
        _eval("F4_ADC_Saturation", _inject_fault_waveform(e1, "F4_ADC_Saturation", 70.0, 100.0), e2, False)
        _eval("F5_Electrocautery_HF", _inject_fault_waveform(e1, "F5_Electrocautery_HF", 70.0, 100.0), e2, False)
        _eval("F7_Periodic_Pulse", _inject_fault_waveform(e1, "F7_Periodic_Pulse", 70.0, 100.0), e2, False)

        w1_dr = e1.copy()
        t_s_arr = np.arange(len(w1_dr), dtype=np.float64) / FS_HZ
        dr_m = (t_s_arr >= 25.0) & (t_s_arr < 70.0)
        w1_dr[dr_m] += 4.2 * np.sin(2.0 * np.pi * 35.0 * t_s_arr[dr_m])
        _eval("D_drift_PreFault", _inject_fault_waveform(w1_dr, "F1_Flatline_Disconnect", 70.0, 100.0), e2, False)
        _eval("S2_Async_Dual", w1_f1, _inject_fault_waveform(e2, "F5_Electrocautery_HF", 70.0, 100.0), True)

    out: Dict[str, Any] = {}
    for p in protocols:
        out[p] = {}
        for m in models:
            st = stats[p][m]
            sw = np.asarray(st["sw_steps"], dtype=np.float64) if st["sw_steps"] else np.asarray([0.0])
            out[p][m] = {
                "core_bis_ref_mae": float(np.mean(st["core_ref_ae"])) if st["core_ref_ae"] else None,
                "rec30_bis_ref_mae": float(np.mean(st["rec_ref_ae"])) if st["rec_ref_ae"] else None,
                "wrong_ch_epochs": int(st["wrong_ch_ep"]),
                "core_total_epochs": int(st["core_n"]),
                "full_blank_sec_per_case": float(st["blank_ep_full"] * 0.5 / len(chosen)),
                "sw_count": int(len(st["sw_steps"])),
                "sw_step_median": float(np.median(sw)),
                "sw_step_p95": float(np.percentile(sw, 95)),
                "sw_step_max": float(np.max(sw)),
            }
    return out


def _profile_subproc_entry() -> None:
    """Clean single-core latency + RSS profile on cached 128 Hz clean surgical segments (no tracemalloc)."""
    cfg_32 = E32Config.from_json(E32_CFG_PATH)
    npz_path = ROOT / "LOCAL_CACHE" / "e30b_injection_clean_38.npz"
    proc = psutil.Process(os.getpid())
    if npz_path.exists():
        dat = np.load(npz_path, allow_pickle=False)
        keys = list(dat.keys())
        e1_all = np.asarray(dat["eeg1"], dtype=np.float64) if "eeg1" in keys else None
        e2_all = np.asarray(dat["eeg2"], dtype=np.float64) if "eeg2" in keys else None
        segs = []
        if e1_all is not None and e2_all is not None:
            for i in range(min(16, len(e1_all))):
                segs.append((1000 + i, np.asarray(e1_all[i], dtype=np.float64), np.asarray(e2_all[i], dtype=np.float64)))
    else:
        segs = []

    if not segs:
        man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        vital_dir = _resolve_vital_dir()
        for cid in [int(c) for c in man["waveform_128hz_audit_caseids"]["holdout_16"]]:
            vp = vital_dir / f"{cid:04d}.vital"
            vf = vitaldb.VitalFile(str(vp), ["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
            t1, t2 = vf.find_track("BIS/EEG1_WAV"), vf.find_track("BIS/EEG2_WAV")
            if t1 is None or t2 is None:
                continue
            sgs, _ = stitch_dual_eeg_segments(t1, t2, float(vf.dtstart), 128.0, cfg_32.macro_gap_s)
            for sg in sgs:
                if len(sg.eeg1) >= int(190 * FS_HZ):
                    segs.append((cid, np.asarray(sg.eeg1[: int(190 * FS_HZ)], dtype=np.float64), np.asarray(sg.eeg2[: int(190 * FS_HZ)], dtype=np.float64)))
                    break

    # Warm JIT/NumPy caches on 1st segment before baseline RSS reading
    cid0, w1_0, w2_0 = segs[0]
    t1_0, t2_0 = _SimpleTrack(w1_0, 0.0), _SimpleTrack(w2_0, 0.0)
    f0 = extract_eeg_only_feature_dict(t1_0, t2_0, 0.0, cid0, cfg_32.macro_gap_s)
    f0.update(build_dual_raw_psd_fields(t1_0, t2_0, 0.0, cfg_32.macro_gap_s))
    _ = infer_e32_from_eeg_dict(f0, cfg_32)

    rss_before_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    t_e2e = 0.0
    t_post = 0.0
    tot_epochs = 0
    for cid, e1, e2 in segs:
        t0 = time.perf_counter()
        t1_c, t2_c = _SimpleTrack(e1, 0.0), _SimpleTrack(e2, 0.0)
        fc = extract_eeg_only_feature_dict(t1_c, t2_c, 0.0, cid, cfg_32.macro_gap_s)
        fc.update(build_dual_raw_psd_fields(t1_c, t2_c, 0.0, cfg_32.macro_gap_s))
        t1 = time.perf_counter()
        _ = infer_e32_from_eeg_dict(fc, cfg_32)
        t2 = time.perf_counter()
        t_e2e += (t2 - t0)
        t_post += (t2 - t1)
        tot_epochs += len(fc["t_pc"])
    rss_after_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    # Analytical streaming state footprint (2 channels * 60-ep * 128-bin float64 FIFO + 256-sample frame + OpenBSR 63s)
    ring_bytes = 2 * (60 * 128 * 8 + 256 * 8 + 128 * 8 + 64 * 8)
    print(
        json.dumps(
            {
                "n_segments": len(segs),
                "total_epochs": int(tot_epochs),
                "e2e_total_sec": float(t_e2e),
                "e2e_ms_per_epoch": float(1000.0 * t_e2e / max(tot_epochs, 1)),
                "post_spectral_ms_per_epoch": float(1000.0 * t_post / max(tot_epochs, 1)),
                "realtime_factor_e2e": float((0.5 * tot_epochs) / max(t_e2e, 1e-9)),
                "process_rss_before_mb": float(rss_before_mb),
                "process_rss_after_mb": float(rss_after_mb),
                "process_rss_delta_mb": float(rss_after_mb - rss_before_mb),
                "analytical_streaming_state_kb": float(ring_bytes / 1024.0),
                "cpu_processor": platform.processor(),
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "total_ram_gb": float(psutil.virtual_memory().total / (1024.0**3)),
                "physical_cores": int(psutil.cpu_count(logical=False) or 0),
                "logical_cpus": int(psutil.cpu_count(logical=True) or 0),
                "cpu_max_freq_mhz": float(psutil.cpu_freq().max if psutil.cpu_freq() else 0.0),
            }
        )
    )


def main() -> None:
    if "--profile-subproc" in sys.argv:
        _profile_subproc_entry()
        return

    t0 = time.time()
    print("[V4 Audit] 1. Verifying 1,399/1,399 VitalDB subjectid disjointness...")
    subj_audit = verify_subject_disjointness()
    subj_summary = {k: v for k, v in subj_audit.items() if k != "cohort_subjectids"}
    print(f"  -> {subj_summary['total_unique_subjects']}/{subj_summary['total_cases']} unique subjects, overlap={subj_summary['cross_cohort_overlap']}")

    print("[V4 Audit] 2. Running 8-worker Holdout 300 partition, RC bootstrap, OpenIBIS common-valid, & BSR clinical risk...")
    ho_man = json.loads(HO_MAN_PATH.read_text(encoding="utf-8"))
    ho_cids = [int(c) for c in ho_man["splits"]["e32_holdout"]]
    shards = [ho_cids[i::8] for i in range(8) if ho_cids[i::8]]
    parts = []
    with ProcessPoolExecutor(max_workers=len(shards)) as ex:
        for res in ex.map(_v4_holdout_worker, shards):
            parts.append(res)

    part_cnt = {k: 0 for k in parts[0]["part_cnt"]}
    rc_m6_all: List[Tuple[int, float]] = []
    rc_m3_all: Dict[float, List[Tuple[int, float]]] = {t: [] for t in RC_FINE_THRS}
    ob_com = {k: [0, 0.0, 0.0, 0.0, 0.0] for k in ("D90", "DS15", "WARM", "LOW", "HIGH_EMG", "BSR")}
    aw_risk, la_risk = _empty_bsr_risk(), _empty_bsr_risk()
    aw_cases, la_cases, aw_runs, la_runs = [], [], [], []
    aw_fl50_r, aw_fl60_r, la_fl50_r, la_fl60_r = [], [], [], []

    for r in parts:
        for k in part_cnt:
            part_cnt[k] += r["part_cnt"][k]
        rc_m6_all.extend(r["rc_case_m6"])
        for t in RC_FINE_THRS:
            rc_m3_all[t].extend(r["rc_case_m3"][t])
        for sk in ob_com:
            for j in range(5):
                ob_com[sk][j] += r["ob_com"][sk][j]
        for dst, src in ((aw_risk, r["aw_risk"]), (la_risk, r["la_risk"])):
            for rk in dst:
                dst[rk] += src[rk]
        aw_cases.extend(r["aw_cases"]); la_cases.extend(r["la_cases"])
        aw_runs.extend(r["aw_runs"]); la_runs.extend(r["la_runs"])
        aw_fl50_r.extend(r["aw_fl50_runs"]); aw_fl60_r.extend(r["aw_fl60_runs"])
        la_fl50_r.extend(r["la_fl50_runs"]); la_fl60_r.extend(r["la_fl60_runs"])

    part_sum = (
        part_cnt["both_valid_act1"]
        + part_cnt["both_valid_act2_rescue"]
        + part_cnt["m6_valid_m3_nan"]
        + part_cnt["both_nan"]
        + part_cnt["m6_blank_m3_valid_total"]
    )
    assert part_sum == part_cnt["warm_total"] == 6694557, f"Partition sum mismatch: {part_sum} vs {part_cnt['warm_total']}"

    # Risk-coverage matched bootstrap (2,000 subject-clustered replicates across [20.0, 40.0])
    tot_warm = part_cnt["warm_total"]
    m6_arr = np.asarray(rc_m6_all, dtype=np.float64)
    m6_cov = float(m6_arr[:, 0].sum() / tot_warm * 100.0)
    m6_mae = float(m6_arr[:, 1].sum() / m6_arr[:, 0].sum())
    thrs_sorted = sorted(RC_FINE_THRS)
    rc_table = []
    for thr in thrs_sorted:
        arr = np.asarray(rc_m3_all[thr], dtype=np.float64)
        rc_table.append({"sqi_thr": thr, "cov": float(arr[:, 0].sum() / tot_warm * 100.0), "mae": float(arr[:, 1].sum() / arr[:, 0].sum())})
    b_lo, b_hi = thrs_sorted[0], thrs_sorted[-1]
    for i in range(len(rc_table) - 1):
        if rc_table[i]["cov"] >= m6_cov >= rc_table[i + 1]["cov"]:
            b_lo, b_hi = rc_table[i]["sqi_thr"], rc_table[i + 1]["sqi_thr"]
            break
    arr_lo = np.asarray(rc_m3_all[b_lo], dtype=np.float64)
    arr_hi = np.asarray(rc_m3_all[b_hi], dtype=np.float64)
    rng = np.random.default_rng(20261203)
    n_c = len(ho_cids)
    deltas_interp: List[float] = []
    for _ in range(2000):
        idx = rng.integers(0, n_c, size=n_c)
        n6_b, e6_b = m6_arr[idx, 0].sum(), m6_arr[idx, 1].sum()
        n_lo_b, e_lo_b = arr_lo[idx, 0].sum(), arr_lo[idx, 1].sum()
        n_hi_b, e_hi_b = arr_hi[idx, 0].sum(), arr_hi[idx, 1].sum()
        w = min(max((n_lo_b - n6_b) / max(n_lo_b - n_hi_b, 1e-9), 0.0), 1.0)
        mae3_b = (1.0 - w) * (e_lo_b / n_lo_b) + w * (e_hi_b / n_hi_b)
        deltas_interp.append(float((e6_b / n6_b) - mae3_b))
    w0 = (arr_lo[:, 0].sum() - m6_arr[:, 0].sum()) / (arr_lo[:, 0].sum() - arr_hi[:, 0].sum())
    mae3_pt = float((1.0 - w0) * (arr_lo[:, 1].sum() / arr_lo[:, 0].sum()) + w0 * (arr_hi[:, 1].sum() / arr_hi[:, 0].sum()))

    ob_common_out = {}
    for sk, (ns, sae_ob, sae_m6, se_ob, se_m6) in ob_com.items():
        m_ob, m_m6 = sae_ob / max(ns, 1), sae_m6 / max(ns, 1)
        ob_common_out[sk] = {
            "n": int(ns),
            "openibis_mae": float(m_ob),
            "openibis_bias": float(se_ob / max(ns, 1)),
            "sd_bis_mae": float(m_m6),
            "sd_bis_bias": float(se_m6 / max(ns, 1)),
            "pct_reduction": float((1.0 - m_m6 / m_ob) * 100.0),
        }

    print("[V4 Audit] 3. Running 16-case Holdout 128 Hz clinical BIS/BIS reference comparison...")
    f128_clin = run_16case_clinical_ref_comparison()

    print("[V4 Audit] 4. Running clean single-core subprocess hardware/RSS memory profile...")
    sub_res = subprocess.run(
        [sys.executable, str(__file__), "--profile-subproc"],
        capture_output=True,
        text=True,
        check=True,
    )
    hw_profile = json.loads(sub_res.stdout.strip().splitlines()[-1])

    out = {
        "subject_disjointness_audit": subj_summary,
        "holdout300_exact_5way_partition": part_cnt,
        "holdout300_openibis_vs_sdbis_pairwise_common_valid": ob_common_out,
        "holdout300_risk_coverage_matched_bootstrap": {
            "m6_cov_pct": m6_cov,
            "m6_mae": m6_mae,
            "m3_bracket_thrs": [b_lo, b_hi],
            "m3_matched_mae": mae3_pt,
            "delta_m6_minus_m3": float(m6_mae - mae3_pt),
            "ci95_lo": float(np.percentile(deltas_interp, 2.5)),
            "ci95_hi": float(np.percentile(deltas_interp, 97.5)),
        },
        "holdout300_bsr_clinical_risk": {
            "awake_clear_sr_ge5": _summarize_bsr(aw_risk, aw_cases, aw_runs, aw_fl50_r, aw_fl60_r),
            "low_amp_guard_sr_ge5": _summarize_bsr(la_risk, la_cases, la_runs, la_fl50_r, la_fl60_r),
        },
        "holdout16_128hz_clinical_bis_ref_comparison": f128_clin,
        "workstation_hardware_memory_profile": hw_profile,
        "elapsed_sec": float(time.time() - t0),
    }
    OUT_V4_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[V4 Audit] ALL DONE in {out['elapsed_sec']:.1f}s -> {OUT_V4_PATH}")


if __name__ == "__main__":
    main()
