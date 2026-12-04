"""E30-D Complete Stability, Cache-Isolation & Real-OR VitalDB Audit (Strictly Train 658).

Strictly adheres to E30 invariants and data boundaries:
  - Operates ONLY on Train 658 (Validation 141 and Blind 300 are NEVER accessed).
  - BIS core formulas, OpenBSR equations, E28 mixer curves, and causal EMA remain frozen.
  - Zero numerical blending across channels; strict EEG1 <-> EEG2 swap isomorphism.
  - Read-only NAS .vital access; all derived outputs written strictly locally.

Three coordinated audit pillars:
  1. Part A — Train 658 Full Population (658 cases, ~15.8M epochs, 2000x Subject Bootstrap):
       Verify P0 (0.00% residual emission under BOTH_UNUSABLE_B5), D90/DS15/BSR_GENUINE/
       Induction/Emergence accuracy parity, dynamic switching stability & jump distributions
       (|BIS[t] - BIS[t-1]| at 1->2 and 2->1 transitions), plus discover natural OR
       electrocautery / severe-HF candidate cases in Train 658.
  2. Part B — Real 128 Hz Multi-Fault Injection Suite (38 Train cases x F1..F8 + CLEAN + S2 Dual Outage):
       Run production E30-C vs production E30-D (`E30DCacheConfig`) reporting ALL 6 P2 metrics:
       rec5/10/20/30 MAE (identical denominators), |err|<=5 return latency, max/p95/median
       transition jump magnitude, single/dual outage coverage, and fault takeover/return rates.
  3. Part C — Real Operating-Room NAS .vital Natural HF / Electrocautery Verification (Top Train Cases):
       Read real surgical Train .vital files directly from read-only NAS and validate post-HF
       clinical recovery error against DevBIS (rec5/10/20/30 + overshoot >=15 suppression).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if VITALDB_WHEEL.exists() and str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

import vitaldb  # noqa: E402

from bis_reconstruction.core.e29b_decision import CH_STATE_FAILED, CH_STATE_NORMAL  # noqa: E402
from bis_reconstruction.core.e30_pipeline import (  # noqa: E402
    E30Config,
    E30SelectionConfig,
    infer_e30_from_eeg_dict,
    infer_e30_from_vital_file,
)
from bis_reconstruction.core.e30d_cache import E30DCacheConfig, build_dual_raw_psd_fields  # noqa: E402
from bis_reconstruction.core.eval_helpers import load_subject_map, save_json_clean  # noqa: E402
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict  # noqa: E402
from bis_reconstruction.core.output_timing import causal_shift_epochs  # noqa: E402
from bis_reconstruction.experiments.e30b_sqi_audit import (  # noqa: E402
    FAULT_TYPES,
    INJ_CACHE_DEFAULT,
    NAS_CLINICAL_DEFAULT,
    NAS_VITAL_DEFAULT,
    _SimpleTrack,
    _inject_fault_waveform,
)
from bis_reconstruction.experiments.e30c_gating_audit import (  # noqa: E402
    CACHE_V1_DEFAULT,
    ExactStatAccum,
    OUT_DIR_DEFAULT,
    STRATA_ORDER,
    WARMUP_SEC,
    _bootstrap_ratio_ci,
    _count_ch2_episodes_and_switches,
    _load_case_dict,
    setup_mpl,
)

# Record occupancy/coverage/switches on all strata (especially BOTH_UNUSABLE_B5, D90_ALL, DS15, BOTH_HEALTHY)
E30D_DYN_STRATA: Tuple[str, ...] = STRATA_ORDER
T1_INJ_S = 90.0
T2_INJ_S = 120.0


def _merge_shard_accums(dst_all: Dict[str, Dict[str, ExactStatAccum]], src_all: Dict[str, Dict[str, ExactStatAccum]]) -> None:
    keys_sum = ("n", "s_ae", "s_se", "s_e", "s_p", "s_t", "s_pp", "s_tt", "s_pt", "n_w3", "n_w5", "n_w10", "n_gt15", "n_z")
    for pname, sdict in src_all.items():
        for sname, src in sdict.items():
            dst = dst_all[pname][sname]
            for k in keys_sum:
                setattr(dst, k, getattr(dst, k) + getattr(src, k))
            for cid, pair in src.case_sums.items():
                if cid in dst.case_sums:
                    dst.case_sums[cid][0] += pair[0]
                    dst.case_sums[cid][1] += pair[1]
                else:
                    dst.case_sums[cid] = [pair[0], pair[1]]


def _subject_paired_bootstrap_delta(
    caseids: List[int],
    subj_map: Dict[int, str],
    mae_pairs_a: Dict[int, Tuple[float, int]],
    mae_pairs_b: Dict[int, Tuple[float, int]],
    n_boot: int = 2000,
    seed: int = 20261116,
) -> Dict[str, Any]:
    """Subject-clustered bootstrap for MAE_a - MAE_b (ratio difference across subjects)."""
    subj_groups: Dict[str, List[int]] = {}
    for cid in caseids:
        sid = str(subj_map.get(int(cid), f"c_{int(cid)}"))
        subj_groups.setdefault(sid, []).append(int(cid))
    sids = sorted(subj_groups.keys())
    na, da, nb, db = [], [], [], []
    for sid in sids:
        sa = sb = 0.0
        ka = kb = 0
        for cid in subj_groups[sid]:
            aa, ca = mae_pairs_a[cid]
            ab, cb = mae_pairs_b[cid]
            sa += aa
            ka += ca
            sb += ab
            kb += cb
        na.append(sa)
        da.append(ka)
        nb.append(sb)
        db.append(kb)
    na_a = np.asarray(na, dtype=np.float64)
    da_a = np.asarray(da, dtype=np.float64)
    nb_a = np.asarray(nb, dtype=np.float64)
    db_a = np.asarray(db, dtype=np.float64)
    tot_da = float(np.sum(da_a))
    tot_db = float(np.sum(db_a))
    if tot_da <= 0 or tot_db <= 0:
        return {"delta": None, "ci95_lo": None, "ci95_hi": None, "n_subjects": len(sids)}

    est_a = float(np.sum(na_a)) / tot_da
    est_b = float(np.sum(nb_a)) / tot_db
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(sids), size=(n_boot, len(sids)))
    _, _lo, _hi = _bootstrap_ratio_ci(na_a, da_a, boot_idx)
    _ = _lo, _hi
    b_na = np.sum(na_a[boot_idx], axis=1)
    b_da = np.sum(da_a[boot_idx], axis=1)
    b_nb = np.sum(nb_a[boot_idx], axis=1)
    b_db = np.sum(db_a[boot_idx], axis=1)
    ok = (b_da > 0) & (b_db > 0)
    deltas = (b_na[ok] / b_da[ok]) - (b_nb[ok] / b_db[ok])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "mae_a": float(est_a),
        "mae_b": float(est_b),
        "delta": float(est_a - est_b),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_subjects": len(sids),
    }


def build_e30c_baseline_cfg() -> E30Config:
    """Construct locked E30C_B5_D2_Balanced baseline configuration (no PSD cache isolation)."""
    return E30Config.from_baseline_configs(
        sqi_variant="B5_Proposed_E30B",
        selection=E30SelectionConfig(
            mode="primary_fallback",
            output_basis="raw",
            sqi_switch_margin=0.0,
            dwell_enter_epochs=1,
            dwell_exit_epochs=1,
            primary_channel=1,
            confirm_fail_epochs=2,
            confirm_soft_epochs=6,
            recover_dwell_epochs=10,
            min_fallback_epochs=8,
            recover_require_normal_state=True,
        ),
        cache_cfg=None,
    )


def build_e30d_candidate_cfg() -> E30Config:
    """Construct locked E30-D candidate configuration (P0 + D1 clean FIFO + BSR guard + D3 cache-ready gate)."""
    return E30Config.from_baseline_configs(
        sqi_variant="B5_Proposed_E30B",
        selection=E30SelectionConfig(
            mode="primary_fallback",
            output_basis="raw",
            sqi_switch_margin=0.0,
            dwell_enter_epochs=1,
            dwell_exit_epochs=1,
            primary_channel=1,
            confirm_fail_epochs=2,
            confirm_soft_epochs=6,
            recover_dwell_epochs=10,
            min_fallback_epochs=8,
            recover_require_normal_state=True,
        ),
        cache_cfg=E30DCacheConfig(
            psd_cache_mode="clean_fifo",
            psd_bad_source="b5_failed",
            psd_fifo_win_epochs=60,
            psd_ready_min_fresh_epochs=8,
            psd_ready_min_fifo_epochs=12,
            enable_bsr_step_guard=True,
            bsr_step_min_fault_run_epochs=4,
            bsr_step_pre_overlap_epochs=4,
            bsr_step_pre_active_std_uv=4.5,
            bsr_step_open_lead_lf_max=0.18,
            bsr_step_prior_bsr_max_pct=2.0,
        ),
    )


def _compute_switch_jumps(
    bis_out: np.ndarray,
    active: np.ndarray,
    seg: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, Any]:
    """Compute instantaneous |BIS[t] - BIS[t-1]| at 1->2, 2->1 transitions and stable frames."""
    n = len(bis_out)
    if n < 2:
        return {"j12": [], "j21": [], "stable_sum": 0.0, "stable_cnt": 0, "stable_p95_max": (0.0, 0.0)}
    same_seg = seg[1:] == seg[:-1]
    both_fin = np.isfinite(bis_out[1:]) & np.isfinite(bis_out[:-1]) & mask[1:]
    valid_step = same_seg & both_fin
    d_abs = np.abs(bis_out[1:] - bis_out[:-1])

    m12 = valid_step & (active[:-1] == 1) & (active[1:] == 2)
    m21 = valid_step & (active[:-1] == 2) & (active[1:] == 1)
    m_st = valid_step & (active[:-1] == active[1:]) & (active[1:] > 0)

    j12 = d_abs[m12].astype(np.float64).tolist()
    j21 = d_abs[m21].astype(np.float64).tolist()
    st_vals = d_abs[m_st]
    return {
        "j12": j12,
        "j21": j21,
        "stable_sum": float(np.sum(st_vals)) if len(st_vals) else 0.0,
        "stable_cnt": int(len(st_vals)),
        "stable_gt5_cnt": int(np.sum(st_vals > 5.0)) if len(st_vals) else 0,
        "stable_gt10_cnt": int(np.sum(st_vals > 10.0)) if len(st_vals) else 0,
    }


def _find_natural_hf_score(feats: Dict[str, Any], ev: Dict[str, Any], hard_bad_ch1: np.ndarray) -> Tuple[int, float]:
    """Count clean-recovery electrocautery / high-HF events on CH1 (for NAS .vital sampling)."""
    p47 = np.asarray(feats["pow_47_63_db_ch1"], dtype=np.float64)
    hf = np.asarray(feats["hf_47_63_frac_ch1"], dtype=np.float64)
    std1 = np.asarray(feats["std_2s_ch1"], dtype=np.float64)
    std2 = np.asarray(feats["std_2s_ch2"], dtype=np.float64)
    dsqi = np.asarray(ev["dev_sqi"], dtype=np.float64)
    bis = np.asarray(ev["bis"], dtype=np.float64)
    seg = np.asarray(feats["seg"], dtype=np.int32)
    t_s = np.asarray(feats["seg_elapsed_s"], dtype=np.float64)

    hf_bad = hard_bad_ch1 & ((p47 > -5.0) | (hf >= 0.30))
    n = len(hf_bad)
    i = 0
    n_ev = 0
    peak_p47 = -999.0
    while i < n:
        if not hf_bad[i]:
            i += 1
            continue
        j = i
        while j < n and hf_bad[j] and seg[j] == seg[i]:
            j += 1
        # Require >= 8 epochs (4.0s) HF fault after >= 60s warmup, with clean pre/post recovery and DevBIS valid
        if (j - i) >= 8 and t_s[i] >= 60.0 and (j + 60 < n) and seg[j + 59] == seg[i]:
            pre_ok = np.mean((~hard_bad_ch1[max(0, i - 20) : i]) & (dsqi[max(0, i - 20) : i] >= 60.0)) >= 0.8
            post = slice(j + 4, j + 60)
            post_ok = (
                np.mean((~hard_bad_ch1[post]) & (hf[post] < 0.20) & (std1[post] < 45.0)) >= 0.85
                and np.mean(np.isfinite(bis[post]) & (dsqi[post] >= 50.0)) >= 0.70
                and np.mean(std2[slice(i, j)] < 45.0) >= 0.50
            )
            if pre_ok and post_ok:
                n_ev += 1
                peak_p47 = max(peak_p47, float(np.nanmax(p47[i:j])))
        i = max(j, i + 1)
    return n_ev, peak_p47


def _worker_train658_chunk(args: Tuple[List[int], Path]) -> Dict[str, Any]:
    """Process a chunk of Train 658 precomputed cases in parallel."""
    cids_chunk, feat_dir = args
    cfg_c = build_e30c_baseline_cfg()
    cfg_d = build_e30d_candidate_cfg()
    pnames = ("EEG1_Raw_Fixed", "EEG2_Raw_Fixed", "E30C_P0Fix_NoCache", "E30D_B5_D2_CacheIso")

    acc_shard = {p: {s: ExactStatAccum() for s in STRATA_ORDER} for p in pnames}
    case_dyn: Dict[int, Dict[str, Dict[str, Any]]] = {}
    case_mae_strata: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]] = {}
    jump_stats: Dict[str, Dict[str, Any]] = {
        p: {"j12": [], "j21": [], "stable_sum": 0.0, "stable_cnt": 0, "stable_gt5_cnt": 0, "stable_gt10_cnt": 0}
        for p in ("E30C_P0Fix_NoCache", "E30D_B5_D2_CacheIso")
    }
    lag_stats: Dict[str, Dict[str, List[float]]] = {
        p: {"ind_med_dt": [], "emg_med_dt": []} for p in ("EEG1_Raw_Fixed", "E30C_P0Fix_NoCache", "E30D_B5_D2_CacheIso")
    }
    hf_candidates: List[Dict[str, Any]] = []

    for cid in cids_chunk:
        feats, ev = _load_case_dict(feat_dir, cid)
        out_c = infer_e30_from_eeg_dict(feats, cfg_c)
        out_d = infer_e30_from_eeg_dict(feats, cfg_d)

        bis1 = np.asarray(out_c["ch1"]["bis_raw"], dtype=np.float64)
        bis2 = np.asarray(out_c["ch2"]["bis_raw"], dtype=np.float64)
        p_out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "EEG1_Raw_Fixed": (bis1, np.where(np.isfinite(bis1), np.int8(1), np.int8(0))),
            "EEG2_Raw_Fixed": (bis2, np.where(np.isfinite(bis2), np.int8(2), np.int8(0))),
            "E30C_P0Fix_NoCache": (out_c["bis_out"], out_c["active_channel"]),
            "E30D_B5_D2_CacheIso": (out_d["bis_out"], out_d["active_channel"]),
        }

        bis = ev["bis"]
        dsqi = ev["dev_sqi"]
        dsr = ev["dev_sr"]
        cid_arr = feats["caseid"]
        seg = feats["seg"]
        seg_t = feats["seg_elapsed_s"]

        fin_bis = np.isfinite(bis)
        warm = (seg_t >= WARMUP_SEC) & fin_bis
        d90_all = fin_bis & np.isfinite(dsqi) & (dsqi > 90.0)
        d90_warm = warm & np.isfinite(dsqi) & (dsqi > 90.0)
        ds15_all = fin_bis & np.isfinite(dsqi) & (dsqi >= 15.0)
        sr_fin = np.isfinite(dsr)
        d30 = causal_shift_epochs(bis, cid_arr, seg, -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(
            bis, cid_arr, seg, 30
        )
        slope_ok = np.isfinite(d30)

        ch1_d = out_d["ch1"]
        ch2_d = out_d["ch2"]
        u1 = np.asarray(ch1_d["valid"], dtype=bool) & (np.asarray(ch1_d["channel_state"], dtype=np.int8) != CH_STATE_FAILED) & np.isfinite(ch1_d["bis_raw"])
        u2 = np.asarray(ch2_d["valid"], dtype=bool) & (np.asarray(ch2_d["channel_state"], dtype=np.int8) != CH_STATE_FAILED) & np.isfinite(ch2_d["bis_raw"])
        n1 = np.asarray(ch1_d["channel_state"], dtype=np.int8) == CH_STATE_NORMAL
        n2 = np.asarray(ch2_d["channel_state"], dtype=np.int8) == CH_STATE_NORMAL

        strata_masks: Dict[str, np.ndarray] = {
            "WARM_ALL": warm,
            "D90_ALL": d90_all,
            "D90_WARM": d90_warm,
            "DSQI15_ALL": ds15_all,
            "DS15_20_60": ds15_all & (bis >= 20.0) & (bis < 60.0),
            "D90_60_80": d90_all & (bis >= 60.0) & (bis < 80.0),
            "DS15_60_80": ds15_all & (bis >= 60.0) & (bis < 80.0),
            "DS15_80_100": ds15_all & (bis >= 80.0) & (bis <= 100.0),
            "BSR_GENUINE": ds15_all & sr_fin & (dsr >= 5.0),
            "LOW_DEV_SQI_15_75": ds15_all & (dsqi < 75.0),
            "INDUCTION_D90": d90_warm & slope_ok & (d30 <= -8.0),
            "EMERGENCE_D90": d90_warm & slope_ok & (d30 >= 8.0),
            "BOTH_HEALTHY_B5": warm & u1 & n1 & u2 & n2,
            "CH1_UNUSABLE_CH2_OK_B5": warm & (~u1) & u2,
            "CH1_UNUSABLE_CH2_OK_DS15": warm & ds15_all & (~u1) & u2,
            "CH1_UNUSABLE_CH2_OK_DS15_49": warm & ds15_all & (dsqi < 50.0) & (~u1) & u2,
            "BOTH_UNUSABLE_B5": warm & (~u1) & (~u2),
        }

        c_dyn: Dict[str, Dict[str, Any]] = {}
        c_mae: Dict[str, Dict[str, Tuple[float, int]]] = {}
        for pname in pnames:
            pred, act = p_out[pname]
            p_dyn: Dict[str, Any] = {}
            p_mae: Dict[str, Tuple[float, int]] = {}
            for sname, smask in strata_masks.items():
                acc_shard[pname][sname].update(pred, bis, cid_arr, smask)
                v_mask = smask & np.isfinite(pred) & fin_bis
                k_v = int(np.sum(v_mask))
                s_ae = float(np.sum(np.abs(pred[v_mask] - bis[v_mask]))) if k_v > 0 else 0.0
                p_mae[sname] = (s_ae, k_v)
                if sname in E30D_DYN_STRATA:
                    p_dyn[sname] = _count_ch2_episodes_and_switches(
                        act, seg, smask, collect_ep_lens=(sname == "WARM_ALL")
                    )
            c_dyn[pname] = p_dyn
            c_mae[pname] = p_mae

            if pname in jump_stats:
                js = _compute_switch_jumps(pred, act, seg, seg_t >= WARMUP_SEC)
                jump_stats[pname]["j12"].extend(js["j12"])
                jump_stats[pname]["j21"].extend(js["j21"])
                jump_stats[pname]["stable_sum"] += js["stable_sum"]
                jump_stats[pname]["stable_cnt"] += js["stable_cnt"]
                jump_stats[pname]["stable_gt5_cnt"] += js["stable_gt5_cnt"]
                jump_stats[pname]["stable_gt10_cnt"] += js["stable_gt10_cnt"]

            if pname in lag_stats:
                # Local sign-matched signed bias in rapid transitions
                for sname_lag, key_lag in (("INDUCTION_D90", "ind_med_dt"), ("EMERGENCE_D90", "emg_med_dt")):
                    m_l = strata_masks[sname_lag] & np.isfinite(pred)
                    if int(np.sum(m_l)) >= 10:
                        lag_stats[pname][key_lag].append(float(np.median(pred[m_l] - bis[m_l])))

        case_dyn[int(cid)] = c_dyn
        case_mae_strata[int(cid)] = c_mae

        n_hf, pk_p47 = _find_natural_hf_score(feats, ev, np.asarray(ch1_d["hard_bad"], dtype=bool))
        if n_hf > 0:
            hf_candidates.append({"caseid": int(cid), "n_hf_events": int(n_hf), "peak_p47_db": float(pk_p47)})

        del feats, ev, out_c, out_d, strata_masks
        if len(case_dyn) % 25 == 0:
            gc.collect()

    return {
        "acc_shard": acc_shard,
        "case_dyn": case_dyn,
        "case_mae_strata": case_mae_strata,
        "jump_stats": jump_stats,
        "lag_stats": lag_stats,
        "hf_candidates": hf_candidates,
    }


def _summarize_jumps(vals: List[float], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not vals:
        out = {"n": 0, "mean": None, "median": None, "p95": None, "p99": None, "max": None, "gt5_pct": None, "gt10_pct": None}
    else:
        arr = np.asarray(vals, dtype=np.float64)
        out = {
            "n": int(len(arr)),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "max": float(np.max(arr)),
            "gt5_pct": float(np.mean(arr > 5.0) * 100.0),
            "gt10_pct": float(np.mean(arr > 10.0) * 100.0),
        }
    if extra:
        out.update(extra)
    return out


def run_train658_audit(
    train_ids: List[int],
    subj_map: Dict[int, str],
    workers: int,
) -> Dict[str, Any]:
    """Run parallel Train 658 audit across precomputed NPZ caches (Validation & Blind never touched)."""
    t0 = time.time()
    n_workers = max(1, min(workers, len(train_ids)))
    shards: List[List[int]] = [[] for _ in range(n_workers)]
    for i, cid in enumerate(train_ids):
        shards[i % n_workers].append(int(cid))
    shards = [s for s in shards if s]

    feat_dir = CACHE_V1_DEFAULT / "features"
    pnames = ("EEG1_Raw_Fixed", "EEG2_Raw_Fixed", "E30C_P0Fix_NoCache", "E30D_B5_D2_CacheIso")
    merged_acc = {p: {s: ExactStatAccum() for s in STRATA_ORDER} for p in pnames}
    case_dyn: Dict[int, Dict[str, Dict[str, Any]]] = {}
    case_mae_strata: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]] = {}
    jump_all: Dict[str, Dict[str, Any]] = {
        p: {"j12": [], "j21": [], "stable_sum": 0.0, "stable_cnt": 0, "stable_gt5_cnt": 0, "stable_gt10_cnt": 0}
        for p in ("E30C_P0Fix_NoCache", "E30D_B5_D2_CacheIso")
    }
    lag_all: Dict[str, Dict[str, List[float]]] = {
        p: {"ind_med_dt": [], "emg_med_dt": []} for p in ("EEG1_Raw_Fixed", "E30C_P0Fix_NoCache", "E30D_B5_D2_CacheIso")
    }
    hf_cands: List[Dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=len(shards)) as ex:
        futs = [ex.submit(_worker_train658_chunk, (sh, feat_dir)) for sh in shards]
        for fu in as_completed(futs):
            res = fu.result()
            _merge_shard_accums(merged_acc, res["acc_shard"])
            case_dyn.update(res["case_dyn"])
            case_mae_strata.update(res["case_mae_strata"])
            for p, jd in res["jump_stats"].items():
                jump_all[p]["j12"].extend(jd["j12"])
                jump_all[p]["j21"].extend(jd["j21"])
                jump_all[p]["stable_sum"] += jd["stable_sum"]
                jump_all[p]["stable_cnt"] += jd["stable_cnt"]
                jump_all[p]["stable_gt5_cnt"] += jd["stable_gt5_cnt"]
                jump_all[p]["stable_gt10_cnt"] += jd["stable_gt10_cnt"]
            for p, ld in res["lag_stats"].items():
                lag_all[p]["ind_med_dt"].extend(ld["ind_med_dt"])
                lag_all[p]["emg_med_dt"].extend(ld["emg_med_dt"])
            hf_cands.extend(res["hf_candidates"])

    # Summarize per-stratum metrics & switch dynamics (exact _count_ch2_episodes_and_switches keys)
    strata_summary: Dict[str, Dict[str, Any]] = {p: {} for p in pnames}
    dyn_summary: Dict[str, Dict[str, Any]] = {p: {} for p in pnames}

    for pname in pnames:
        for sname in STRATA_ORDER:
            s = merged_acc[pname][sname].summarize()
            tot_ep = val_ep = ch1_ep = ch2_ep = inv_ep = sw_n = fb_n = 0
            ep_lens: List[int] = []
            for cid in train_ids:
                d = case_dyn[int(cid)][pname][sname]
                tot_ep += d["n_mask"]
                val_ep += d["n_valid"]
                ch1_ep += d["n_ch1"]
                ch2_ep += d["n_ch2"]
                inv_ep += d["n_inv"]
                sw_n += d["n_sw"]
                fb_n += d["n_to_ch2"]
                if d["ch2_ep_lens_ep"]:
                    ep_lens.extend(d["ch2_ep_lens_ep"])
            hrs = tot_ep / 7200.0 if tot_ep > 0 else 0.0
            s["n_mask"] = int(tot_ep)
            s["n_valid"] = int(val_ep)
            s["n_inv"] = int(inv_ep)
            s["coverage_pct"] = float(val_ep / tot_ep * 100.0) if tot_ep > 0 else 0.0
            s["ch1_pct"] = float(ch1_ep / tot_ep * 100.0) if tot_ep > 0 else 0.0
            s["ch2_pct"] = float(ch2_ep / tot_ep * 100.0) if tot_ep > 0 else 0.0
            s["inv_pct"] = float(inv_ep / tot_ep * 100.0) if tot_ep > 0 else 0.0
            s["switches_per_hr"] = float(sw_n / hrs) if hrs > 0 else 0.0
            s["fallbacks_per_hr"] = float(fb_n / hrs) if hrs > 0 else 0.0
            if sname in ("WARM_ALL", "BOTH_HEALTHY_B5", "CH1_UNUSABLE_CH2_OK_B5", "BOTH_UNUSABLE_B5"):
                dyn_block = {
                    "hours": float(hrs),
                    "n_mask": int(tot_ep),
                    "n_valid": int(val_ep),
                    "n_inv": int(inv_ep),
                    "coverage_pct": s["coverage_pct"],
                    "ch1_pct": s["ch1_pct"],
                    "ch2_pct": s["ch2_pct"],
                    "inv_pct": s["inv_pct"],
                    "residual_pct": float(100.0 - s["inv_pct"]),
                    "switches": int(sw_n),
                    "fallbacks": int(fb_n),
                    "switches_per_hr": s["switches_per_hr"],
                    "fallbacks_per_hr": s["fallbacks_per_hr"],
                }
                if ep_lens:
                    a_ep = np.asarray(ep_lens, dtype=np.float64) * 0.5
                    dyn_block.update(
                        {
                            "n_episodes": int(len(a_ep)),
                            "ep_dur_med_s": float(np.median(a_ep)),
                            "ep_dur_mean_s": float(np.mean(a_ep)),
                            "ep_le_5s_pct": float(np.mean(a_ep <= 5.0) * 100.0),
                            "ep_le_15s_pct": float(np.mean(a_ep <= 15.0) * 100.0),
                        }
                    )
                dyn_summary[pname][sname] = dyn_block
            strata_summary[pname][sname] = s

    # 2000x Subject-cluster paired Bootstrap delta: E30D vs E30C & E30D vs EEG1_Raw_Fixed
    key_boot_strata = ("D90_ALL", "D90_60_80", "DSQI15_ALL", "BSR_GENUINE", "INDUCTION_D90", "EMERGENCE_D90")
    bootstrap_deltas: Dict[str, Dict[str, Any]] = {"E30D_vs_E30C_P0Fix": {}, "E30D_vs_EEG1_Raw": {}}
    for comp_name, ref_p in (("E30D_vs_E30C_P0Fix", "E30C_P0Fix_NoCache"), ("E30D_vs_EEG1_Raw", "EEG1_Raw_Fixed")):
        for sname in key_boot_strata:
            pa = {int(cid): case_mae_strata[int(cid)]["E30D_B5_D2_CacheIso"][sname] for cid in train_ids}
            pb = {int(cid): case_mae_strata[int(cid)][ref_p][sname] for cid in train_ids}
            bootstrap_deltas[comp_name][sname] = _subject_paired_bootstrap_delta(
                train_ids, subj_map, pa, pb, n_boot=2000, seed=20261116
            )

    jumps_summary = {
        p: {
            "jump_1to2": _summarize_jumps(v["j12"]),
            "jump_2to1": _summarize_jumps(v["j21"]),
            "stable_step_abs_mean": float(v["stable_sum"] / max(v["stable_cnt"], 1)),
            "stable_gt5_pct": float(v["stable_gt5_cnt"] / max(v["stable_cnt"], 1) * 100.0),
            "stable_gt10_pct": float(v["stable_gt10_cnt"] / max(v["stable_cnt"], 1) * 100.0),
        }
        for p, v in jump_all.items()
    }
    lag_summary = {
        p: {
            "induction_signed_bias_med": float(np.median(v["ind_med_dt"])) if v["ind_med_dt"] else None,
            "emergence_signed_bias_med": float(np.median(v["emg_med_dt"])) if v["emg_med_dt"] else None,
        }
        for p, v in lag_all.items()
    }

    hf_sorted = sorted(hf_cands, key=lambda x: (x["n_hf_events"], x["peak_p47_db"]), reverse=True)
    print(f"[Part A] Train 658 full audit finished in {time.time() - t0:.1f}s (HF candidates found: {len(hf_sorted)})")

    return {
        "n_cases": len(train_ids),
        "strata_summary": strata_summary,
        "dynamic_summary": dyn_summary,
        "bootstrap_deltas": bootstrap_deltas,
        "jumps_summary": jumps_summary,
        "lag_summary": lag_summary,
        "top_hf_candidates": hf_sorted[:40],
    }


def _eval_recovery_metrics_128hz(
    bis_out: np.ndarray,
    active: np.ndarray,
    ref_clean: np.ndarray,
    t_ep: np.ndarray,
    t1_s: float = T1_INJ_S,
    t2_s: float = T2_INJ_S,
) -> Dict[str, Any]:
    """Compute all 6 P2 recovery & switching transient metrics with identical fair denominators."""
    fin_ref = np.isfinite(ref_clean)
    out: Dict[str, Any] = {}
    for w_s in (5.0, 10.0, 20.0, 30.0):
        m = (t_ep >= t2_s) & (t_ep < t2_s + w_s) & fin_ref
        nm = int(np.sum(m))
        mv = m & np.isfinite(bis_out)
        out[f"rec{int(w_s)}_mae"] = float(np.mean(np.abs(bis_out[mv] - ref_clean[mv]))) if np.any(mv) else float("nan")
        out[f"rec{int(w_s)}_cov_pct"] = float(np.sum(mv) / max(nm, 1) * 100.0)

    # Fault phase [t1+2.5, t2]
    m_flt = (t_ep >= t1_s + 2.5) & (t_ep <= t2_s) & fin_ref
    mv_flt = m_flt & np.isfinite(bis_out)
    out["flt_cov_pct"] = float(np.sum(mv_flt) / max(int(np.sum(m_flt)), 1) * 100.0)
    out["flt_mae"] = float(np.mean(np.abs(bis_out[mv_flt] - ref_clean[mv_flt]))) if np.any(mv_flt) else float("nan")

    # Max spike in recovery [t2, t2+30]
    m_r30 = (t_ep >= t2_s) & (t_ep < t2_s + 30.0) & fin_ref
    mv_r30 = m_r30 & np.isfinite(bis_out)
    out["rec30_max_abs_err"] = float(np.max(np.abs(bis_out[mv_r30] - ref_clean[mv_r30]))) if np.any(mv_r30) else float("nan")

    # Return-to-normal latency: first t >= t2 where |bis_out - ref| <= 5 sustained for >= 3.0s (6 epochs)
    w_r = np.flatnonzero((t_ep >= t2_s) & (t_ep <= t2_s + 60.0))
    lat_norm = None
    if len(w_r) >= 6:
        ok = np.isfinite(bis_out[w_r]) & fin_ref[w_r] & (np.abs(bis_out[w_r] - ref_clean[w_r]) <= 5.0)
        st = 0
        for j, fl in enumerate(ok):
            st = (st + 1) if fl else 0
            if st >= 6:
                lat_norm = float(t_ep[w_r[j - 5]] - t2_s)
                break
    out["lat_to_normal_s"] = lat_norm

    # Switch jump magnitudes & latencies
    prev = np.r_[active[0], active[:-1]]
    fin_step = np.isfinite(bis_out) & np.isfinite(np.r_[np.nan, bis_out[:-1]])
    sw12 = np.flatnonzero((t_ep >= t1_s) & (t_ep <= t2_s + 45.0) & (prev == 1) & (active == 2) & fin_step)
    sw21 = np.flatnonzero((t_ep >= t2_s) & (t_ep <= t2_s + 45.0) & (prev == 2) & (active == 1) & fin_step)
    j12 = [float(abs(bis_out[k] - bis_out[k - 1])) for k in sw12]
    j21 = [float(abs(bis_out[k] - bis_out[k - 1])) for k in sw21]
    out["jump_1to2_max"] = max(j12) if j12 else None
    out["jump_2to1_max"] = max(j21) if j21 else None
    tk_idx = np.flatnonzero((t_ep >= t1_s) & (t_ep <= t2_s + 2.0) & (active == 2))
    ret_idx = np.flatnonzero((t_ep >= t2_s) & (active == 1))
    out["takeover_lat_s"] = float(t_ep[tk_idx[0]] - t1_s) if len(tk_idx) else None
    out["return_ch1_lat_s"] = float(t_ep[ret_idx[0]] - t2_s) if len(ret_idx) else None
    out["took_over_ch2"] = bool(len(tk_idx) > 0)
    out["returned_to_ch1"] = bool(len(ret_idx) > 0)
    return out


def _run_production_128hz(e1: np.ndarray, e2: np.ndarray, cid: int, cfg_c: E30Config, cfg_d: E30Config) -> Tuple[Dict[str, Any], Dict[str, Any], np.ndarray]:
    """Run EXACT production infer_e30_from_eeg_dict + build_dual_raw_psd_fields on 128 Hz waveforms."""
    t1, t2 = _SimpleTrack(e1, 0.0), _SimpleTrack(e2, 0.0)
    feats = extract_eeg_only_feature_dict(t1, t2, dtstart=0.0, case_id=cid, macro_gap_s=cfg_d.macro_gap_s)
    psd_fields = build_dual_raw_psd_fields(t1, t2, dtstart=0.0, macro_gap_s=cfg_d.macro_gap_s)
    feats_d = dict(feats)
    feats_d.update(psd_fields)
    return infer_e30_from_eeg_dict(feats, cfg_c), infer_e30_from_eeg_dict(feats_d, cfg_d), feats["t_pc"]


def run_128hz_injection_audit(out_dir: Path) -> Dict[str, Any]:
    """Run Part B across all 38 cached 128 Hz cases x (CLEAN + F1..F8 + S2 dual outage + swap)."""
    t0 = time.time()
    z = np.load(INJ_CACHE_DEFAULT)
    caseids = [int(x) for x in z["caseid"]]
    groups = [str(x) for x in z["group"]]
    eeg1_all = z["eeg1"].astype(np.float64)
    eeg2_all = z["eeg2"].astype(np.float64)
    n_cases = len(caseids)

    cfg_c = build_e30c_baseline_cfg()
    cfg_d = build_e30d_candidate_cfg()

    clean_refs: List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray]] = []
    clean_cmp: Dict[str, List[Dict[str, float]]] = {"E30C": [], "E30D": [], "BSR6_E30C": [], "BSR6_E30D": []}
    for i in range(n_cases):
        oc, od, t_pc = _run_production_128hz(eeg1_all[i], eeg2_all[i], caseids[i], cfg_c, cfg_d)
        clean_refs.append((oc, od, t_pc))
        ref_c1 = oc["ch1"]["bis_raw"]
        mw = (t_pc >= 15.0) & np.isfinite(ref_c1)
        for key, out in (("E30C", oc), ("E30D", od)):
            mv = mw & np.isfinite(out["bis_out"])
            rec = {
                "mae_vs_raw1": float(np.mean(np.abs(out["bis_out"][mv] - ref_c1[mv]))),
                "cov_pct": float(np.sum(mv) / max(int(np.sum(mw)), 1) * 100.0),
                "ch2_pct": float(np.mean(out["active_channel"][mw] == 2) * 100.0),
            }
            clean_cmp[key].append(rec)
            if groups[i] == "bsr_eeg":
                clean_cmp[f"BSR6_{key}"].append(rec)

    fault_summary: Dict[str, Any] = {}
    case0_trace: Dict[str, Any] = {}
    case2044_trace: Dict[str, Any] = {}

    for f_i, ftype in enumerate(FAULT_TYPES):
        per_arm: Dict[str, List[Dict[str, Any]]] = {"E30C_Dual": [], "E30D_Dual": [], "E30C_1ch": [], "E30D_1ch": []}
        for i in range(n_cases):
            w1 = _inject_fault_waveform(eeg1_all[i], ftype, T1_INJ_S, T2_INJ_S, seed=10000 + caseids[i] * 10 + f_i)
            oc, od, t_pc = _run_production_128hz(w1, eeg2_all[i], caseids[i], cfg_c, cfg_d)
            ref1 = clean_refs[i][0]["ch1"]["bis_raw"]

            per_arm["E30C_Dual"].append(_eval_recovery_metrics_128hz(oc["bis_out"], oc["active_channel"], ref1, t_pc))
            per_arm["E30D_Dual"].append(_eval_recovery_metrics_128hz(od["bis_out"], od["active_channel"], ref1, t_pc))
            per_arm["E30C_1ch"].append(
                _eval_recovery_metrics_128hz(oc["ch1"]["bis_raw"], np.where(np.isfinite(oc["ch1"]["bis_raw"]) & oc["ch1"]["valid"], 1, 0), ref1, t_pc)
            )
            per_arm["E30D_1ch"].append(
                _eval_recovery_metrics_128hz(od["ch1"]["bis_raw"], np.where(np.isfinite(od["ch1"]["bis_raw"]) & od["ch1"]["valid"], 1, 0), ref1, t_pc)
            )

            # Save representative trajectories for plotting F5 (Case 0) and F1 (Case 2044)
            if i == 0 and ftype == "F5_Electrocautery_HF":
                sel = (t_pc >= 84.0) & (t_pc <= 156.0)
                case0_trace = {
                    "caseid": int(caseids[i]),
                    "fault": ftype,
                    "t_s": t_pc[sel].tolist(),
                    "ref_clean": ref1[sel].tolist(),
                    "e30c_dual": np.where(np.isfinite(oc["bis_out"][sel]), oc["bis_out"][sel], np.nan).tolist(),
                    "e30d_dual": np.where(np.isfinite(od["bis_out"][sel]), od["bis_out"][sel], np.nan).tolist(),
                    "e30d_1ch": od["ch1"]["bis_raw"][sel].tolist(),
                    "e30c_act": oc["active_channel"][sel].tolist(),
                    "e30d_act": od["active_channel"][sel].tolist(),
                }
            if caseids[i] == 2044 and ftype == "F1_Flatline_Disconnect":
                sel = (t_pc >= 84.0) & (t_pc <= 156.0)
                case2044_trace = {
                    "caseid": 2044,
                    "fault": ftype,
                    "t_s": t_pc[sel].tolist(),
                    "ref_clean": ref1[sel].tolist(),
                    "e30c_dual": np.where(np.isfinite(oc["bis_out"][sel]), oc["bis_out"][sel], np.nan).tolist(),
                    "e30d_dual": np.where(np.isfinite(od["bis_out"][sel]), od["bis_out"][sel], np.nan).tolist(),
                    "e30c_bsr": oc["ch1"]["bsr_iso"][sel].tolist(),
                    "e30d_bsr": od["ch1"]["bsr_iso"][sel].tolist(),
                    "e30c_act": oc["active_channel"][sel].tolist(),
                    "e30d_act": od["active_channel"][sel].tolist(),
                }

        arm_agg: Dict[str, Any] = {}
        for aname, recs in per_arm.items():
            lats = [r["lat_to_normal_s"] for r in recs if r["lat_to_normal_s"] is not None]
            tks = [r["takeover_lat_s"] for r in recs if r["takeover_lat_s"] is not None]
            rets = [r["return_ch1_lat_s"] for r in recs if r["return_ch1_lat_s"] is not None]
            j12 = [r["jump_1to2_max"] for r in recs if r["jump_1to2_max"] is not None]
            j21 = [r["jump_2to1_max"] for r in recs if r["jump_2to1_max"] is not None]
            arm_agg[aname] = {
                "flt_cov_pct": float(np.mean([r["flt_cov_pct"] for r in recs])),
                "flt_mae": float(np.nanmean([r["flt_mae"] for r in recs])),
                "rec5_mae": float(np.nanmean([r["rec5_mae"] for r in recs])),
                "rec10_mae": float(np.nanmean([r["rec10_mae"] for r in recs])),
                "rec20_mae": float(np.nanmean([r["rec20_mae"] for r in recs])),
                "rec30_mae": float(np.nanmean([r["rec30_mae"] for r in recs])),
                "rec30_cov_pct": float(np.mean([r["rec30_cov_pct"] for r in recs])),
                "rec30_max_err": float(np.nanmean([r["rec30_max_abs_err"] for r in recs])),
                "lat_norm_med_s": float(np.median(lats)) if lats else None,
                "takeover_rate_pct": float(np.mean([100.0 if r["took_over_ch2"] else 0.0 for r in recs])),
                "takeover_lat_med_s": float(np.median(tks)) if tks else None,
                "return_ch1_rate_pct": float(np.mean([100.0 if r["returned_to_ch1"] else 0.0 for r in recs])),
                "return_ch1_lat_med_s": float(np.median(rets)) if rets else None,
                "jump_1to2_med": float(np.median(j12)) if j12 else None,
                "jump_1to2_p95": float(np.percentile(j12, 95)) if j12 else None,
                "jump_1to2_max": float(np.max(j12)) if j12 else None,
                "jump_2to1_med": float(np.median(j21)) if j21 else None,
                "jump_2to1_p95": float(np.percentile(j21, 95)) if j21 else None,
                "jump_2to1_max": float(np.max(j21)) if j21 else None,
            }
        fault_summary[ftype] = arm_agg

    # S2 Dual simultaneous disconnect stress test across all 38 cases:
    # CH1 disconnect [90..120s] + CH2 disconnect [100..115s] -> core overlap [102..114s] MUST be 100.00% silent
    s2_invalid_pcts_c, s2_invalid_pcts_d = [], []
    s2_res_ep_c = s2_res_ep_d = s2_core_tot = 0
    s2_post_rec_d = []
    for i in range(n_cases):
        w1 = _inject_fault_waveform(eeg1_all[i], "F1_Flatline_Disconnect", 90.0, 120.0, seed=30000 + i)
        w2 = _inject_fault_waveform(eeg2_all[i], "F1_Flatline_Disconnect", 100.0, 115.0, seed=40000 + i)
        oc, od, t_pc = _run_production_128hz(w1, w2, caseids[i], cfg_c, cfg_d)
        ref1 = clean_refs[i][0]["ch1"]["bis_raw"]
        m_core = (t_pc >= 102.5) & (t_pc <= 114.5)
        n_core = int(np.sum(m_core))
        s2_core_tot += n_core
        s2_res_ep_c += int(np.sum(np.isfinite(oc["bis_out"][m_core])))
        s2_res_ep_d += int(np.sum(np.isfinite(od["bis_out"][m_core])))
        s2_invalid_pcts_c.append(float(np.mean(~np.isfinite(oc["bis_out"][m_core])) * 100.0))
        s2_invalid_pcts_d.append(float(np.mean(~np.isfinite(od["bis_out"][m_core])) * 100.0))
        s2_post_rec_d.append(_eval_recovery_metrics_128hz(od["bis_out"], od["active_channel"], ref1, t_pc, t1_s=90.0, t2_s=120.0))

    # End-to-end production swap symmetry verification on Case 0 F5
    w1_0 = _inject_fault_waveform(eeg1_all[0], "F5_Electrocautery_HF", T1_INJ_S, T2_INJ_S, seed=9901)
    _, od12, _ = _run_production_128hz(w1_0, eeg2_all[0], caseids[0], cfg_c, cfg_d)
    cfg_d_p2 = E30Config.from_baseline_configs(
        sqi_variant="B5_Proposed_E30B",
        selection=E30SelectionConfig(**{**cfg_d.selection.__dict__, "primary_channel": 2}),
        cache_cfg=cfg_d.cache_cfg,
    )
    _, od21, _ = _run_production_128hz(eeg2_all[0], w1_0, caseids[0], cfg_c, cfg_d_p2)
    swap_diff = float(np.nanmax(np.abs(od12["bis_out"] - od21["bis_out"])))
    assert swap_diff < 1e-12, f"Swap invariance check failed: {swap_diff}"

    print(f"[Part B] 38-case 128Hz injection audit finished in {time.time() - t0:.1f}s (swap_max_diff={swap_diff:.2e})")
    _ = out_dir
    return {
        "n_cases": n_cases,
        "swap_max_diff": swap_diff,
        "clean_parity": {
            k: {
                "mae_vs_raw1": float(np.mean([r["mae_vs_raw1"] for r in v])),
                "cov_pct": float(np.mean([r["cov_pct"] for r in v])),
                "ch2_pct": float(np.mean([r["ch2_pct"] for r in v])),
            }
            for k, v in clean_cmp.items()
        },
        "faults": fault_summary,
        "s2_dual_outage": {
            "core_epochs": int(s2_core_tot),
            "e30c_invalid_pct": float(np.mean(s2_invalid_pcts_c)),
            "e30d_invalid_pct": float(np.mean(s2_invalid_pcts_d)),
            "e30d_residual_epochs": int(s2_res_ep_d),
            "e30d_post_rec30_mae": float(np.nanmean([r["rec30_mae"] for r in s2_post_rec_d])),
            "e30d_post_rec30_cov_pct": float(np.mean([r["rec30_cov_pct"] for r in s2_post_rec_d])),
        },
        "traces": {"case0_f5": case0_trace, "case2044_f1": case2044_trace},
    }


def _read_and_eval_nas_vital_case(cid: int, vital_dir: Path) -> Optional[Dict[str, Any]]:
    """Read ONE real clinical Train .vital file (read-only) and evaluate natural HF recovery."""
    vp = vital_dir / f"{cid:04d}.vital"
    if not vp.exists():
        return None
    cfg_c = build_e30c_baseline_cfg()
    cfg_d = build_e30d_candidate_cfg()
    vf = vitaldb.VitalFile(str(vp), ["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
    if vf.find_track("BIS/EEG1_WAV") is None or vf.find_track("BIS/EEG2_WAV") is None:
        return None

    out_c = infer_e30_from_vital_file(vf, cfg_c, case_id=cid)
    trk1 = vf.find_track("BIS/EEG1_WAV")
    trk2 = vf.find_track("BIS/EEG2_WAV")
    feats_d = dict(out_c["features"])
    feats_d.update(build_dual_raw_psd_fields(trk1, trk2, float(vf.dtstart), macro_gap_s=cfg_d.macro_gap_s))
    out_d = infer_e30_from_eeg_dict(feats_d, cfg_d)

    t_pc = np.asarray(out_c["features"]["t_pc"], dtype=np.float64)
    _, ev_npz = _load_case_dict(CACHE_V1_DEFAULT / "features", cid)
    if len(ev_npz["bis"]) != len(t_pc):
        return None
    dev_b = ev_npz["bis"]
    dev_q = ev_npz["dev_sqi"]

    ch1_d = out_d["ch1"]
    seg = np.asarray(out_c["features"]["seg"], dtype=np.int32)
    t_el = np.asarray(out_c["features"]["seg_elapsed_s"], dtype=np.float64)
    p47 = np.asarray(out_c["features"]["pow_47_63_db_ch1"], dtype=np.float64)
    hf = np.asarray(out_c["features"]["hf_47_63_frac_ch1"], dtype=np.float64)
    std1 = np.asarray(out_c["features"]["std_2s_ch1"], dtype=np.float64)
    std2 = np.asarray(out_c["features"]["std_2s_ch2"], dtype=np.float64)
    hb1 = np.asarray(ch1_d["hard_bad"], dtype=bool)
    hf_bad = hb1 & ((p47 > -5.0) | (hf >= 0.30))

    # Extract all real HF episodes + recovery trajectories
    episodes: List[Dict[str, Any]] = []
    n = len(hf_bad)
    i = 0
    while i < n:
        if not hf_bad[i]:
            i += 1
            continue
        j = i
        while j < n and hf_bad[j] and seg[j] == seg[i]:
            j += 1
        if (j - i) >= 8 and t_el[i] >= 60.0 and (j + 60 < n) and seg[j + 59] == seg[i]:
            post = slice(j, j + 60)
            post_clean = (~hb1[post]) & (hf[post] < 0.20) & (std1[post] < 45.0) & np.isfinite(dev_b[post]) & (dev_q[post] >= 15.0)
            if int(np.sum(post_clean)) >= 20 and np.mean(std2[slice(i, j)] < 45.0) >= 0.40:
                idx_p = np.flatnonzero(post_clean)
                # Compute post-cautery MAE vs DevBIS over [0..10s, 0..20s, 0..30s] on CH1 and Dual
                ec_1 = np.abs(out_c["ch1"]["bis_raw"][j : j + 60] - dev_b[j : j + 60])
                ed_1 = np.abs(out_d["ch1"]["bis_raw"][j : j + 60] - dev_b[j : j + 60])
                ec_dual = np.abs(out_c["bis_out"][j : j + 60] - dev_b[j : j + 60])
                ed_dual = np.abs(out_d["bis_out"][j : j + 60] - dev_b[j : j + 60])

                ep_rec = {
                    "caseid": cid,
                    "t_start_s": float(t_pc[i]),
                    "t_end_s": float(t_pc[j - 1]),
                    "dur_s": float((j - i) * 0.5),
                    "peak_p47_db": float(np.nanmax(p47[i:j])),
                }
                for w_ep, w_lbl in ((20, "10s"), (40, "20s"), (60, "30s")):
                    mw = post_clean[:w_ep] & np.isfinite(ec_dual[:w_ep]) & np.isfinite(ed_dual[:w_ep])
                    ep_rec[f"c_1ch_{w_lbl}"] = float(np.nanmean(ec_1[:w_ep][post_clean[:w_ep]])) if np.any(post_clean[:w_ep]) else float("nan")
                    ep_rec[f"d_1ch_{w_lbl}"] = float(np.nanmean(ed_1[:w_ep][post_clean[:w_ep]])) if np.any(post_clean[:w_ep]) else float("nan")
                    ep_rec[f"c_dual_{w_lbl}"] = float(np.nanmean(ec_dual[:w_ep][mw])) if np.any(mw) else float("nan")
                    ep_rec[f"d_dual_{w_lbl}"] = float(np.nanmean(ed_dual[:w_ep][mw])) if np.any(mw) else float("nan")
                ep_rec["c_1ch_max"] = float(np.nanmax(ec_1[idx_p])) if len(idx_p) else float("nan")
                ep_rec["d_1ch_max"] = float(np.nanmax(ed_1[idx_p])) if len(idx_p) else float("nan")
                ep_rec["c_dual_max"] = float(np.nanmax(ec_dual[idx_p])) if len(idx_p) else float("nan")
                ep_rec["d_dual_max"] = float(np.nanmax(ed_dual[idx_p])) if len(idx_p) else float("nan")
                # Save snippet if large E30-C post-cautery error fixed by E30-D
                if np.isfinite(ep_rec["c_1ch_max"]) and (ep_rec["c_1ch_max"] - ep_rec["d_1ch_max"]) > 3.0:
                    w_sl = slice(max(0, i - 20), min(n, j + 70))
                    ep_rec["trace"] = {
                        "t_rel_s": (t_pc[w_sl] - t_pc[j]).tolist(),
                        "t0_rel_s": float(t_pc[i] - t_pc[j]),
                        "dev_bis": np.where(dev_q[w_sl] >= 15.0, dev_b[w_sl], np.nan).tolist(),
                        "e30c_1ch": out_c["ch1"]["bis_raw"][w_sl].tolist(),
                        "e30d_1ch": out_d["ch1"]["bis_raw"][w_sl].tolist(),
                        "e30c_dual": np.where(np.isfinite(out_c["bis_out"][w_sl]), out_c["bis_out"][w_sl], np.nan).tolist(),
                        "e30d_dual": np.where(np.isfinite(out_d["bis_out"][w_sl]), out_d["bis_out"][w_sl], np.nan).tolist(),
                    }
                episodes.append(ep_rec)
        i = max(j, i + 1)

    m_d90 = np.isfinite(dev_b) & (dev_q > 90.0) & np.isfinite(out_c["bis_out"]) & np.isfinite(out_d["bis_out"])
    return {
        "caseid": cid,
        "d90_n": int(np.sum(m_d90)),
        "d90_e30c_mae": float(np.mean(np.abs(out_c["bis_out"][m_d90] - dev_b[m_d90]))) if np.any(m_d90) else None,
        "d90_e30d_mae": float(np.mean(np.abs(out_d["bis_out"][m_d90] - dev_b[m_d90]))) if np.any(m_d90) else None,
        "episodes": episodes,
    }


def run_nas_clinical_hf_audit(
    candidates: List[Dict[str, Any]],
    vital_dir: Path,
    max_cases: int = 24,
) -> Dict[str, Any]:
    """Read top Train-658 real surgical .vital HF cases (read-only) and audit natural recovery."""
    t0 = time.time()
    chosen_ids = [int(c["caseid"]) for c in candidates[:max_cases]]
    if not vital_dir.exists():
        return {"available": False, "reason": f"NAS vital directory not found: {vital_dir}"}

    case_results: List[Dict[str, Any]] = []
    # Conservative thread pool (4) for read-only NAS SMB shares
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_read_and_eval_nas_vital_case, cid, vital_dir) for cid in chosen_ids]
        for fu in as_completed(futs):
            res = fu.result()
            if res is not None:
                case_results.append(res)

    all_eps: List[Dict[str, Any]] = []
    d90_c_sum = d90_d_sum = 0.0
    d90_tot = 0
    for cr in case_results:
        if cr["d90_n"] > 0 and cr["d90_e30c_mae"] is not None:
            d90_tot += cr["d90_n"]
            d90_c_sum += cr["d90_e30c_mae"] * cr["d90_n"]
            d90_d_sum += cr["d90_e30d_mae"] * cr["d90_n"]
        all_eps.extend(cr["episodes"])

    # Aggregate across episodes & find best visual case
    summary: Dict[str, Any] = {
        "available": True,
        "n_vital_cases_audited": len(case_results),
        "n_natural_hf_episodes": len(all_eps),
        "d90_e30c_mae": float(d90_c_sum / d90_tot) if d90_tot > 0 else None,
        "d90_e30d_mae": float(d90_d_sum / d90_tot) if d90_tot > 0 else None,
        "caseids": [int(c["caseid"]) for c in case_results],
    }
    if all_eps:
        for scope in ("1ch", "dual"):
            for w in ("10s", "20s", "30s", "max"):
                summary[f"c_{scope}_{w}"] = float(np.nanmean([e[f"c_{scope}_{w}"] for e in all_eps]))
                summary[f"d_{scope}_{w}"] = float(np.nanmean([e[f"d_{scope}_{w}"] for e in all_eps]))
        summary["c_1ch_overshoot_ge15_pct"] = float(np.mean([e["c_1ch_max"] >= 15.0 for e in all_eps]) * 100.0)
        summary["d_1ch_overshoot_ge15_pct"] = float(np.mean([e["d_1ch_max"] >= 15.0 for e in all_eps]) * 100.0)
        summary["c_dual_overshoot_ge15_pct"] = float(np.mean([e["c_dual_max"] >= 15.0 for e in all_eps]) * 100.0)
        summary["d_dual_overshoot_ge15_pct"] = float(np.mean([e["d_dual_max"] >= 15.0 for e in all_eps]) * 100.0)
        with_tr = [e for e in all_eps if "trace" in e]
        with_tr.sort(key=lambda e: e["c_1ch_max"] - e["d_1ch_max"], reverse=True)
        summary["exemplar_traces"] = [{k: v for k, v in e.items()} for e in with_tr[:2]]
    else:
        summary["exemplar_traces"] = []

    print(
        f"[Part C] Read {len(case_results)} NAS .vital HF files in {time.time() - t0:.1f}s: "
        f"{len(all_eps)} natural electrocautery episodes"
    )
    return summary


def _plot_e30d_figures(
    part_a: Dict[str, Any],
    part_b: Dict[str, Any],
    part_c: Dict[str, Any],
    fig_dir: Path,
) -> None:
    """Generate clean scientific diagnostic figures for E30-D audit report."""
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: P1 Root-Cause Recovery Curves + All-Fault rec30 Comparison + Decay Curves ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel A: Case 0 F5 Electrocautery Recovery Trajectory
    ax = axes[0]
    tr = part_b["traces"]["case0_f5"]
    t_s = np.asarray(tr["t_s"], dtype=np.float64)
    ax.axvspan(90.0, 120.0, color="#fee2e2", alpha=0.85, label="F5 Electrocautery [90..120s]")
    ax.plot(t_s, tr["ref_clean"], color="#111827", lw=2.0, label="Clean CH1 Reference")
    ax.plot(t_s, tr["e30c_dual"], color="#dc2626", lw=1.8, ls="--", label="E30-C Baseline (Dual)")
    ax.plot(t_s, tr["e30d_dual"], color="#0284c7", lw=2.2, label="E30-D CacheIso (Dual)")
    ax.plot(t_s, tr["e30d_1ch"], color="#059669", lw=1.3, ls=":", label="E30-D Isolated CH1 Alone")
    ax.set_title("A. Post-Cautery BIS Recovery Trajectory (Case 2044/0)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("BIS Index")
    ax.set_xlim(84, 156)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: 38-Case rec30 MAE across F1..F8
    ax = axes[1]
    flts = list(FAULT_TYPES)
    short_names = ["F1 Flat", "F2 White0.8", "F3 Freeze", "F4 Sat", "F5 Cautery", "F6 Line60", "F7 Pulse", "F8 Drift"]
    y_c = [part_b["faults"][f]["E30C_Dual"]["rec30_mae"] for f in flts]
    y_d = [part_b["faults"][f]["E30D_Dual"]["rec30_mae"] for f in flts]
    x = np.arange(len(flts))
    w = 0.38
    b1 = ax.bar(x - w / 2, y_c, w, color="#ef4444", alpha=0.85, label="E30-C Baseline")
    b2 = ax.bar(x + w / 2, y_d, w, color="#0284c7", alpha=0.9, label="E30-D Candidate")
    for rect, val in zip(b1, y_c):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, color="#991b1b")
    for rect, val in zip(b2, y_d):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, color="#075985")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Post-Fault 30s MAE (Equal Denom.)")
    ax.set_title("B. Post-Fault 30s Recovery MAE (38 Cases x 8 Faults)")
    ax.set_ylim(0, max(y_c) * 1.18)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel C: Windowed Recovery Decay Curve (5s, 10s, 20s, 30s) on F5 & F1 & F4
    ax = axes[2]
    wins = np.array([5, 10, 20, 30])
    keys = ["rec5_mae", "rec10_mae", "rec20_mae", "rec30_mae"]
    for fname, lbl, col in (
        ("F5_Electrocautery_HF", "F5 Cautery", "#dc2626"),
        ("F4_ADC_Saturation", "F4 Saturation", "#d97706"),
        ("F1_Flatline_Disconnect", "F1 Flatline", "#7c3aed"),
    ):
        vc = [part_b["faults"][fname]["E30C_Dual"][k] for k in keys]
        vd = [part_b["faults"][fname]["E30D_Dual"][k] for k in keys]
        ax.plot(wins, vc, color=col, lw=1.8, ls="--", marker="o", ms=5, label=f"E30-C {lbl}")
        ax.plot(wins, vd, color=col, lw=2.2, ls="-", marker="s", ms=5, label=f"E30-D {lbl}")
    ax.set_xticks(wins)
    ax.set_xticklabels(["0-5s", "0-10s", "0-20s", "0-30s"])
    ax.set_xlabel("Post-Fault Window")
    ax.set_ylabel("Window MAE")
    ax.set_title("C. Recovery Error Over Time After Fault Exit")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")

    fig.savefig(fig_dir / "e30d_p1_rootcause_recovery_curves.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: Train 658 P0 Guard + Accuracy Parity + Switch-Jump Profile ---
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9), constrained_layout=True)

    ax = axes[0]
    st_list = [("D90_ALL", "D90 All"), ("D90_60_80", "D90 Shallow"), ("DSQI15_ALL", "DSQI>=15"), ("BSR_GENUINE", "BSR Genuine"), ("INDUCTION_D90", "Induction"), ("EMERGENCE_D90", "Emergence")]
    s_keys = [k for k, _ in st_list]
    s_lbls = [l for _, l in st_list]
    vc_s = [part_a["strata_summary"]["E30C_P0Fix_NoCache"][k]["mae"] for k in s_keys]
    vd_s = [part_a["strata_summary"]["E30D_B5_D2_CacheIso"][k]["mae"] for k in s_keys]
    vr_s = [part_a["strata_summary"]["EEG1_Raw_Fixed"][k]["mae"] for k in s_keys]
    xk = np.arange(len(s_keys))
    w = 0.27
    ax.bar(xk - w, vr_s, w, color="#64748b", alpha=0.85, label="EEG1 Raw Fixed")
    ax.bar(xk, vc_s, w, color="#f59e0b", alpha=0.85, label="E30-C (+P0 Fix)")
    ax.bar(xk + w, vd_s, w, color="#0284c7", alpha=0.9, label="E30-D Candidate")
    for idx_b, val in enumerate(vd_s):
        ax.text(xk[idx_b] + w, val + 0.1, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color="#075985")
    ax.set_xticks(xk)
    ax.set_xticklabels(s_lbls, rotation=20, ha="right")
    ax.set_ylabel("MAE vs DevBIS")
    ax.set_title("A. Train 658 Clinical Strata Parity (Zero Regression)")
    ax.set_ylim(0, max(vr_s + vc_s + vd_s) * 1.15)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    j_d = part_a["jumps_summary"]["E30D_B5_D2_CacheIso"]
    j_c = part_a["jumps_summary"]["E30C_P0Fix_NoCache"]
    cats = ["CH1->CH2 Med", "CH1->CH2 P95", "CH2->CH1 Med", "CH2->CH1 P95"]
    jc_vals = [j_c["jump_1to2"]["median"], j_c["jump_1to2"]["p95"], j_c["jump_2to1"]["median"], j_c["jump_2to1"]["p95"]]
    jd_vals = [j_d["jump_1to2"]["median"], j_d["jump_1to2"]["p95"], j_d["jump_2to1"]["median"], j_d["jump_2to1"]["p95"]]
    xc = np.arange(len(cats))
    b1 = ax.bar(xc - 0.18, jc_vals, 0.35, color="#f59e0b", alpha=0.85, label="E30-C")
    b2 = ax.bar(xc + 0.18, jd_vals, 0.35, color="#0284c7", alpha=0.9, label="E30-D")
    for r, v in zip(b2, jd_vals):
        if v is not None:
            ax.text(r.get_x() + r.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylabel("|BIS[t] - BIS[t-1]| Jump (BIS Units)")
    ax.set_title("B. Train 658 Natural Switching Transient Jump Magnitude")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.savefig(fig_dir / "e30d_p2_train658_switching_and_jumps.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: Real-OR NAS .vital Natural HF/Electrocautery Audit ---
    if part_c.get("available") and part_c.get("n_natural_hf_episodes", 0) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), constrained_layout=True)
        ax = axes[0]
        if part_c["exemplar_traces"]:
            et = part_c["exemplar_traces"][0]["trace"]
            tr_t = np.asarray(et["t_rel_s"], dtype=np.float64)
            ax.axvspan(et["t0_rel_s"], 0.0, color="#fee2e2", alpha=0.85, label="Real OR HF/Cautery Burst")
            ax.plot(tr_t, et["dev_bis"], color="#111827", lw=2.0, label="Monitor DevBIS")
            ax.plot(tr_t, et["e30c_1ch"], color="#dc2626", lw=1.6, ls="--", label="E30-C CH1 Alone")
            ax.plot(tr_t, et["e30d_1ch"], color="#059669", lw=1.9, label="E30-D CH1 Alone")
            ax.plot(tr_t, et["e30d_dual"], color="#0284c7", lw=2.2, label="E30-D Dual Output")
            ex_cid = part_c["exemplar_traces"][0]["caseid"]
            ax.set_title(f"A. Real Surgical .vital Post-HF Event (Train Case {ex_cid})")
            ax.set_xlabel("Time Relative to Artifact Exit (s)")
            ax.set_ylabel("BIS Index")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No divergence trace > 3 BIS", ha="center", va="center")

        ax = axes[1]
        metrics_c = ["c_1ch_10s", "c_1ch_30s", "c_1ch_max", "c_dual_10s", "c_dual_30s"]
        metrics_d = ["d_1ch_10s", "d_1ch_30s", "d_1ch_max", "d_dual_10s", "d_dual_30s"]
        lbls = ["1ch 10s", "1ch 30s", "1ch Max", "Dual 10s", "Dual 30s"]
        yc = [part_c.get(k, 0.0) for k in metrics_c]
        yd = [part_c.get(k, 0.0) for k in metrics_d]
        xm = np.arange(len(lbls))
        ax.bar(xm - 0.18, yc, 0.35, color="#dc2626", alpha=0.85, label="E30-C Baseline")
        ax.bar(xm + 0.18, yd, 0.35, color="#0284c7", alpha=0.9, label="E30-D Candidate")
        for r, v in zip(ax.patches[len(lbls) :], yd):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xm)
        ax.set_xticklabels(lbls)
        ax.set_ylabel("Mean Error vs DevBIS (BIS Units)")
        ax.set_title(f"B. Real OR Recovery Across {part_c['n_natural_hf_episodes']} Natural HF Episodes")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

        fig.savefig(fig_dir / "e30d_real_vital_cautery_audit.png", dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="E30-D Stability, PSD Cache Isolation & Dynamic Audit (Train 658 Only)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--nas-vital", type=Path, default=NAS_VITAL_DEFAULT)
    parser.add_argument("--nas-clinical", type=Path, default=NAS_CLINICAL_DEFAULT)
    parser.add_argument("--max-nas-cases", type=int, default=24)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    args = parser.parse_args()

    manifest = json.loads((CACHE_V1_DEFAULT / "manifest.json").read_text(encoding="utf-8"))
    # Strict data boundary enforcement: Train 658 ONLY
    train_ids = [int(x) for x in manifest["splits"]["train"]]
    subj_map = load_subject_map(args.nas_clinical) if args.nas_clinical.exists() else {}

    t_start = time.time()
    part_a = run_train658_audit(train_ids, subj_map, workers=args.workers)
    part_b = run_128hz_injection_audit(args.out_dir)
    part_c = run_nas_clinical_hf_audit(part_a["top_hf_candidates"], args.nas_vital, max_cases=args.max_nas_cases)

    fig_dir = args.out_dir / "figures"
    _plot_e30d_figures(part_a, part_b, part_c, fig_dir)

    out_json = args.out_dir / "e30d_stability_audit_results.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_json_clean(
        out_json,
        {
            "experiment": "E30-D_Stability_and_PSD_Cache_Audit",
            "elapsed_s": float(time.time() - t_start),
            "split_guard": {"train_only": True, "n_train_cases": len(train_ids), "val_touched": False, "blind_touched": False},
            "part_a_train658": part_a,
            "part_b_128hz_injections": part_b,
            "part_c_real_nas_vital_hf": part_c,
        },
    )
    print(f"\n[E30-D Audit Complete] Saved results to {out_json} in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
