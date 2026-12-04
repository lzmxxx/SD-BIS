"""E30-E Locked Independent Validation Pipeline (E30-D.1 Train Baseline / E30-E1 Validation 141 / E30-E2 Blind 300).

Enforces strict progressive split hygiene & algorithm lock invariants:
  - Stage ``refresh_train658``: Re-runs ONLY Train 658 under the exact locked E30-D.1 real-time 30s
    ``clean_fifo`` codebase to generate ``e30d1_locked_train_baseline.json``.
  - Stage ``val141``: Enforces exact SHA256 lock against ``e30d_config.json``, evaluates ONLY the 141
    unseen validation subjects (Blind 300 NEVER touched), verifies all 6 generalization gates plus
    12 unseen Val-141 read-only NAS ``.vital`` 128 Hz consistency & F1/F4/F5/F7/S2/120s fault tests.
  - Stage ``blind300``: Requires ``e30e_val141_results.json`` with ``gate_passed == True`` and valid
    SHA256 code lock, runs ONE-SHOT evaluation on the 300 blinded subjects across all 7 requested
    clinical & statistical dimensions plus 12 unseen Blind-300 NAS 128 Hz ``.vital`` checks.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import vitaldb

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if VITALDB_WHEEL.exists() and str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

from bis_reconstruction.core.e29b_decision import CH_STATE_FAILED, CH_STATE_NORMAL  # noqa: E402
from bis_reconstruction.core.e30_pipeline import E30Config, E30SelectionConfig, infer_e30_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.e30d_cache import E30DCacheConfig, build_dual_raw_psd_fields  # noqa: E402
from bis_reconstruction.core.eval_helpers import load_subject_map, save_json_clean  # noqa: E402
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict  # noqa: E402
from bis_reconstruction.core.ingest_timebase import stitch_dual_eeg_segments  # noqa: E402
from bis_reconstruction.core.output_timing import causal_shift_epochs  # noqa: E402
from bis_reconstruction.experiments.e30b_sqi_audit import (  # noqa: E402
    FS_HZ,
    NAS_CLINICAL_DEFAULT,
    NAS_VITAL_DEFAULT,
    _SimpleTrack,
    _inject_fault_waveform,
)
from bis_reconstruction.experiments.e30c_gating_audit import (  # noqa: E402
    CACHE_V1_DEFAULT,
    ExactStatAccum,
    OUT_DIR_DEFAULT,
    WARMUP_SEC,
    _count_ch2_episodes_and_switches,
    _load_case_dict,
    setup_mpl,
)
from bis_reconstruction.experiments.e30d_stability_audit import (  # noqa: E402
    _compute_switch_jumps,
    _eval_recovery_metrics_128hz,
    _merge_shard_accums,
    _subject_paired_bootstrap_delta,
    _summarize_jumps,
    build_e30c_baseline_cfg,
    build_e30d_candidate_cfg,
)

BLIND_CACHE_DEFAULT = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1_e20_blind"
E30D_CONFIG_PATH = ROOT / "bis_reconstruction" / "configs" / "e30d_config.json"

CORE_LOCK_FILES: Tuple[str, ...] = (
    "bis_reconstruction/core/connor_reference.py",
    "bis_reconstruction/core/openbsr.py",
    "bis_reconstruction/core/e28_pipeline.py",
    "bis_reconstruction/core/e29b_decision.py",
    "bis_reconstruction/core/e30b_sqi.py",
    "bis_reconstruction/core/e30d_cache.py",
    "bis_reconstruction/core/e30_pipeline.py",
    "bis_reconstruction/configs/locked_pipeline_v2.json",
    "bis_reconstruction/configs/e28_config.json",
    "bis_reconstruction/configs/e29b_config.json",
    "bis_reconstruction/configs/e30b_config.json",
    "bis_reconstruction/configs/e30c_config.json",
)

COHORT_POLICIES: Tuple[str, ...] = (
    "EEG1_Raw_Fixed",
    "EEG2_Raw_Fixed",
    "E30C_P0Fix_NoCache",
    "E30D_B5_D2_CacheIsolated",
)

E30E_STRATA_ORDER: Tuple[str, ...] = (
    "WARM_ALL",
    "D90_ALL",
    "D90_WARM",
    "D90_60_80",
    "DSQI15_ALL",
    "DS15_0_20",
    "DS15_20_40",
    "DS15_40_60",
    "DS15_60_80",
    "DS15_80_100",
    "BSR_GENUINE",
    "LOW_DEV_SQI_15_75",
    "HIGH_HF_EMG_DS15",
    "DISCONNECT_CH1_CH2_OK_DS15",
    "INDUCTION_D90",
    "EMERGENCE_D90",
    "INDUCTION_DS15",
    "EMERGENCE_DS15",
    "BOTH_HEALTHY_B5",
    "CH1_UNUSABLE_CH2_OK_B5",
    "CH1_UNUSABLE_CH2_OK_DS15",
    "CH1_UNUSABLE_CH2_OK_DS15_49",
    "BOTH_UNUSABLE_B5",
)

COMMON_VALID_STRATA: Tuple[str, ...] = (
    "D90_ALL",
    "D90_60_80",
    "DSQI15_ALL",
    "DS15_60_80",
    "BSR_GENUINE",
    "INDUCTION_D90",
    "EMERGENCE_D90",
)


def resolve_nas_path(rel_sub: str = "vital_files") -> Path:
    """Resolve current accessible read-only NAS directory cleanly."""
    base_old = NAS_VITAL_DEFAULT.parent
    cands = (
        Path(r"\\172.21.133.95\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0") / rel_sub,
        base_old / rel_sub,
    )
    for p in cands:
        try:
            if p.exists():
                return p
        except OSError:
            continue
    return cands[0]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def compute_core_sha256_map() -> Dict[str, str]:
    """Compute SHA256 hashes of all frozen E30-D core code and baseline configs."""
    return {rel: _sha256(ROOT / rel) for rel in CORE_LOCK_FILES}


def load_locked_e30d_config(verify_sha256: bool = True) -> E30Config:
    """Load E30Config + E30DCacheConfig directly from locked e30d_config.json and verify code hashes."""
    raw = json.loads(E30D_CONFIG_PATH.read_text(encoding="utf-8"))
    if verify_sha256:
        locked_hashes = raw.get("locked_code_sha256")
        if not locked_hashes:
            raise RuntimeError("e30d_config.json missing locked_code_sha256; run E30-D.1 lock first.")
        cur_hashes = compute_core_sha256_map()
        mismatches = [k for k, v in locked_hashes.items() if cur_hashes.get(k) != v]
        if mismatches:
            raise RuntimeError(f"Locked code SHA256 mismatch on: {mismatches}")

    sel_cfg = E30SelectionConfig(**raw["selection"])
    cache_cfg = E30DCacheConfig(**raw["cache_isolation"])
    return E30Config.from_baseline_configs(
        sqi_variant=raw["sqi_variant"],
        selection=sel_cfg,
        cache_cfg=cache_cfg,
    )


def _worker_cohort_chunk(args: Tuple[List[int], Path, bool]) -> Dict[str, Any]:
    """Process a cohort shard for all policies cleanly on precomputed NPZ files."""
    cids_chunk, feat_dir, verify_hash = args
    cfg_c = build_e30c_baseline_cfg()
    cfg_d = load_locked_e30d_config(verify_sha256=verify_hash)

    acc_own = {p: {s: ExactStatAccum() for s in E30E_STRATA_ORDER} for p in COHORT_POLICIES}
    acc_com = {p: {s: ExactStatAccum() for s in COMMON_VALID_STRATA} for p in COHORT_POLICIES}
    case_dyn: Dict[int, Dict[str, Dict[str, Any]]] = {}
    case_mae_own: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]] = {}
    case_mae_com: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]] = {}
    jumps: Dict[str, Dict[str, Any]] = {
        p: {"j12": [], "j21": [], "stable_sum": 0.0, "stable_cnt": 0, "stable_gt5_cnt": 0, "stable_gt10_cnt": 0}
        for p in ("E30C_P0Fix_NoCache", "E30D_B5_D2_CacheIsolated")
    }
    lag_bias: Dict[str, Dict[str, List[float]]] = {
        p: {"ind_med": [], "emg_med": []} for p in COHORT_POLICIES
    }
    vital_probe_meta: List[Dict[str, Any]] = []

    for cid in cids_chunk:
        feats, ev = _load_case_dict(feat_dir, cid)
        out_c = infer_e30_from_eeg_dict(feats, cfg_c)
        out_d = infer_e30_from_eeg_dict(feats, cfg_d)

        # Keep pure raw single-channel baseline identical to locked E30-C/E28 baseline reference
        bis1 = np.asarray(out_c["ch1"]["bis_raw"], dtype=np.float64)
        bis2 = np.asarray(out_c["ch2"]["bis_raw"], dtype=np.float64)
        p_out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "EEG1_Raw_Fixed": (bis1, np.where(np.isfinite(bis1), np.int8(1), np.int8(0))),
            "EEG2_Raw_Fixed": (bis2, np.where(np.isfinite(bis2), np.int8(2), np.int8(0))),
            "E30C_P0Fix_NoCache": (out_c["bis_out"], out_c["active_channel"]),
            "E30D_B5_D2_CacheIsolated": (out_d["bis_out"], out_d["active_channel"]),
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

        p47_1 = np.asarray(feats["pow_47_63_db_ch1"], dtype=np.float64)
        hf_1 = np.asarray(feats["hf_47_63_frac_ch1"], dtype=np.float64)
        high_hf_1 = ds15_all & ((p47_1 > -10.0) | (hf_1 >= 0.15))
        disc_ch1_ok2 = warm & ds15_all & np.asarray(ch1_d["is_disconnected"], dtype=bool) & u2

        strata_masks: Dict[str, np.ndarray] = {
            "WARM_ALL": warm,
            "D90_ALL": d90_all,
            "D90_WARM": d90_warm,
            "D90_60_80": d90_all & (bis >= 60.0) & (bis < 80.0),
            "DSQI15_ALL": ds15_all,
            "DS15_0_20": ds15_all & (bis >= 0.0) & (bis < 20.0),
            "DS15_20_40": ds15_all & (bis >= 20.0) & (bis < 40.0),
            "DS15_40_60": ds15_all & (bis >= 40.0) & (bis < 60.0),
            "DS15_60_80": ds15_all & (bis >= 60.0) & (bis < 80.0),
            "DS15_80_100": ds15_all & (bis >= 80.0) & (bis <= 100.0),
            "BSR_GENUINE": ds15_all & sr_fin & (dsr >= 5.0),
            "LOW_DEV_SQI_15_75": ds15_all & (dsqi < 75.0),
            "HIGH_HF_EMG_DS15": high_hf_1,
            "DISCONNECT_CH1_CH2_OK_DS15": disc_ch1_ok2,
            "INDUCTION_D90": d90_warm & slope_ok & (d30 <= -8.0),
            "EMERGENCE_D90": d90_warm & slope_ok & (d30 >= 8.0),
            "INDUCTION_DS15": warm & ds15_all & slope_ok & (d30 <= -8.0),
            "EMERGENCE_DS15": warm & ds15_all & slope_ok & (d30 >= 8.0),
            "BOTH_HEALTHY_B5": warm & u1 & n1 & u2 & n2,
            "CH1_UNUSABLE_CH2_OK_B5": warm & (~u1) & u2,
            "CH1_UNUSABLE_CH2_OK_DS15": warm & ds15_all & (~u1) & u2,
            "CH1_UNUSABLE_CH2_OK_DS15_49": warm & ds15_all & (dsqi < 50.0) & (~u1) & u2,
            "BOTH_UNUSABLE_B5": warm & (~u1) & (~u2),
        }

        common_valid_all = np.ones(len(bis), dtype=bool)
        for pname in COHORT_POLICIES:
            common_valid_all &= np.isfinite(p_out[pname][0])

        c_dyn: Dict[str, Dict[str, Any]] = {}
        c_mae_own: Dict[str, Dict[str, Tuple[float, int]]] = {}
        c_mae_com: Dict[str, Dict[str, Tuple[float, int]]] = {}
        for pname in COHORT_POLICIES:
            pred, act = p_out[pname]
            p_dyn: Dict[str, Any] = {}
            p_own: Dict[str, Tuple[float, int]] = {}
            p_com: Dict[str, Tuple[float, int]] = {}
            for sname, smask in strata_masks.items():
                acc_own[pname][sname].update(pred, bis, cid_arr, smask)
                vm = smask & np.isfinite(pred) & fin_bis
                kv = int(np.sum(vm))
                p_own[sname] = (float(np.sum(np.abs(pred[vm] - bis[vm]))) if kv > 0 else 0.0, kv)
                if sname in E30E_STRATA_ORDER:
                    p_dyn[sname] = _count_ch2_episodes_and_switches(
                        act, seg, smask, collect_ep_lens=(sname == "WARM_ALL")
                    )
            for sname in COMMON_VALID_STRATA:
                cm = strata_masks[sname] & common_valid_all & fin_bis
                acc_com[pname][sname].update(pred, bis, cid_arr, cm)
                kc = int(np.sum(cm))
                p_com[sname] = (float(np.sum(np.abs(pred[cm] - bis[cm]))) if kc > 0 else 0.0, kc)

            c_dyn[pname] = p_dyn
            c_mae_own[pname] = p_own
            c_mae_com[pname] = p_com

            if pname in jumps:
                js = _compute_switch_jumps(pred, act, seg, seg_t >= WARMUP_SEC)
                jumps[pname]["j12"].extend(js["j12"])
                jumps[pname]["j21"].extend(js["j21"])
                jumps[pname]["stable_sum"] += js["stable_sum"]
                jumps[pname]["stable_cnt"] += js["stable_cnt"]
                jumps[pname]["stable_gt5_cnt"] += js["stable_gt5_cnt"]
                jumps[pname]["stable_gt10_cnt"] += js["stable_gt10_cnt"]

            for s_l, k_l in (("INDUCTION_D90", "ind_med"), ("EMERGENCE_D90", "emg_med")):
                ml = strata_masks[s_l] & np.isfinite(pred)
                if int(np.sum(ml)) >= 10:
                    lag_bias[pname][k_l].append(float(np.median(pred[ml] - bis[ml])))

        case_dyn[int(cid)] = c_dyn
        case_mae_own[int(cid)] = c_mae_own
        case_mae_com[int(cid)] = c_mae_com

        # Collect metadata strictly for stratified 128 Hz NAS vital spot verification (clean segments / state shifts / HF)
        clean_ok = np.isfinite(bis) & (dsqi >= 80.0) & (hf_1 < 0.15) & (np.asarray(feats["std_2s_ch1"]) >= 1.5) & (np.asarray(feats["std_2s_ch1"]) <= 60.0)
        best_db = 0.0
        best_win = None
        if len(bis) >= 640:
            for s in range(0, len(bis) - 640, 40):
                if seg[s] != seg[s + 639] or seg_t[s] < 10.0:
                    continue
                if np.mean(clean_ok[s : s + 640]) < 0.90:
                    continue
                db = float(np.nanmedian(bis[s + 440 : s + 520]) - np.nanmedian(bis[s + 140 : s + 200]))
                if abs(db) > abs(best_db):
                    best_db = db
                    best_win = (int(seg[s]), float(seg_t[s]))

        # Also locate a clean 190s (380-epoch) steady/BSR segment for standard fault injections
        clean_190 = None
        if len(bis) >= 400:
            for s in range(20, len(bis) - 380, 40):
                if seg[s] == seg[s + 379] and np.mean(clean_ok[s : s + 380]) >= 0.95:
                    clean_190 = (int(seg[s]), float(seg_t[s]))
                    break

        vital_probe_meta.append(
            {
                "caseid": int(cid),
                "n_epochs": int(len(bis)),
                "best_shift": float(best_db),
                "shift_win": best_win,
                "clean_190": clean_190,
                "shallow_frac": float(np.mean(d90_all & (bis >= 60.0) & (bis < 80.0))),
                "bsr_n": int(np.sum(strata_masks["BSR_GENUINE"])),
                "hf_bad_n": int(np.sum(np.asarray(ch1_d["hard_bad"], dtype=bool) & ((p47_1 > -5.0) | (hf_1 >= 0.30)))),
            }
        )

        del feats, ev, out_c, out_d, strata_masks
        if len(case_dyn) % 25 == 0:
            gc.collect()

    return {
        "acc_own": acc_own,
        "acc_com": acc_com,
        "case_dyn": case_dyn,
        "case_mae_own": case_mae_own,
        "case_mae_com": case_mae_com,
        "jumps": jumps,
        "lag_bias": lag_bias,
        "vital_probe_meta": vital_probe_meta,
    }


def _summarize_patient_dist(case_maes: List[float]) -> Dict[str, Any]:
    if not case_maes:
        return {"n": 0}
    a = np.asarray(case_maes, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "min": float(np.min(a)),
        "p10": float(np.percentile(a, 10)),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
        "le3_pct": float(np.mean(a <= 3.0) * 100.0),
        "le5_pct": float(np.mean(a <= 5.0) * 100.0),
        "le7_pct": float(np.mean(a <= 7.0) * 100.0),
        "gt10_cnt": int(np.sum(a > 10.0)),
        "gt10_pct": float(np.mean(a > 10.0) * 100.0),
    }


def run_cohort_evaluation(
    cohort_name: str,
    caseids: List[int],
    feat_dir: Path,
    subj_map: Dict[int, str],
    workers: int,
    verify_hash: bool = True,
) -> Dict[str, Any]:
    """Evaluate all E30-E policies identically over a full cohort with 2000x Subject Bootstrap."""
    t0 = time.time()
    n_workers = max(1, min(workers, len(caseids)))
    shards: List[List[int]] = [[] for _ in range(n_workers)]
    for idx, cid in enumerate(caseids):
        shards[idx % n_workers].append(int(cid))
    shards = [s for s in shards if s]

    merged_own = {p: {s: ExactStatAccum() for s in E30E_STRATA_ORDER} for p in COHORT_POLICIES}
    merged_com = {p: {s: ExactStatAccum() for s in COMMON_VALID_STRATA} for p in COHORT_POLICIES}
    case_dyn: Dict[int, Dict[str, Dict[str, Any]]] = {}
    case_mae_own: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]] = {}
    case_mae_com: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]] = {}
    jumps_all: Dict[str, Dict[str, Any]] = {
        p: {"j12": [], "j21": [], "stable_sum": 0.0, "stable_cnt": 0, "stable_gt5_cnt": 0, "stable_gt10_cnt": 0}
        for p in ("E30C_P0Fix_NoCache", "E30D_B5_D2_CacheIsolated")
    }
    lag_all: Dict[str, Dict[str, List[float]]] = {p: {"ind_med": [], "emg_med": []} for p in COHORT_POLICIES}
    probe_meta: List[Dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=len(shards)) as ex:
        futs = [ex.submit(_worker_cohort_chunk, (sh, feat_dir, verify_hash)) for sh in shards]
        for fu in as_completed(futs):
            res = fu.result()
            _merge_shard_accums(merged_own, res["acc_own"])
            _merge_shard_accums(merged_com, res["acc_com"])
            case_dyn.update(res["case_dyn"])
            case_mae_own.update(res["case_mae_own"])
            case_mae_com.update(res["case_mae_com"])
            for p, jd in res["jumps"].items():
                jumps_all[p]["j12"].extend(jd["j12"])
                jumps_all[p]["j21"].extend(jd["j21"])
                jumps_all[p]["stable_sum"] += jd["stable_sum"]
                jumps_all[p]["stable_cnt"] += jd["stable_cnt"]
                jumps_all[p]["stable_gt5_cnt"] += jd["stable_gt5_cnt"]
                jumps_all[p]["stable_gt10_cnt"] += jd["stable_gt10_cnt"]
            for p, ld in res["lag_bias"].items():
                lag_all[p]["ind_med"].extend(ld["ind_med"])
                lag_all[p]["emg_med"].extend(ld["emg_med"])
            probe_meta.extend(res["vital_probe_meta"])

    strata_summary: Dict[str, Dict[str, Any]] = {p: {} for p in COHORT_POLICIES}
    common_summary: Dict[str, Dict[str, Any]] = {p: {} for p in COHORT_POLICIES}
    dyn_summary: Dict[str, Dict[str, Any]] = {p: {} for p in COHORT_POLICIES}
    patient_dist: Dict[str, Dict[str, Any]] = {p: {} for p in COHORT_POLICIES}

    for pname in COHORT_POLICIES:
        for sname in E30E_STRATA_ORDER:
            s = merged_own[pname][sname].summarize()
            tot_ep = val_ep = ch1_ep = ch2_ep = inv_ep = sw_n = fb_n = 0
            ep_lens: List[int] = []
            for cid in caseids:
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
            s["residual_pct"] = float(100.0 - s["inv_pct"])
            s["switches_per_hr"] = float(sw_n / hrs) if hrs > 0 else 0.0
            s["fallbacks_per_hr"] = float(fb_n / hrs) if hrs > 0 else 0.0
            strata_summary[pname][sname] = s

            if sname in ("WARM_ALL", "BOTH_HEALTHY_B5", "CH1_UNUSABLE_CH2_OK_B5", "BOTH_UNUSABLE_B5"):
                dblock = {
                    "hours": float(hrs),
                    "n_mask": int(tot_ep),
                    "n_valid": int(val_ep),
                    "n_inv": int(inv_ep),
                    "coverage_pct": s["coverage_pct"],
                    "ch1_pct": s["ch1_pct"],
                    "ch2_pct": s["ch2_pct"],
                    "inv_pct": s["inv_pct"],
                    "residual_pct": s["residual_pct"],
                    "switches": int(sw_n),
                    "fallbacks": int(fb_n),
                    "switches_per_hr": s["switches_per_hr"],
                    "fallbacks_per_hr": s["fallbacks_per_hr"],
                }
                if ep_lens:
                    a_ep = np.asarray(ep_lens, dtype=np.float64) * 0.5
                    dblock.update(
                        {
                            "n_episodes": int(len(a_ep)),
                            "ep_dur_med_s": float(np.median(a_ep)),
                            "ep_le_5s_pct": float(np.mean(a_ep <= 5.0) * 100.0),
                            "ep_le_15s_pct": float(np.mean(a_ep <= 15.0) * 100.0),
                        }
                    )
                dyn_summary[pname][sname] = dblock

            if sname in ("D90_ALL", "DSQI15_ALL", "D90_60_80"):
                cmaes = [v[0] / v[1] for v in merged_own[pname][sname].case_sums.values() if v[1] > 0]
                patient_dist[pname][sname] = _summarize_patient_dist(cmaes)

        for sname in COMMON_VALID_STRATA:
            common_summary[pname][sname] = merged_com[pname][sname].summarize()

    # Raw patient D90/DS15 distribution list for E30-D histogram plotting
    raw_patient_maes = {
        "D90_ALL_E30D": [v[0] / v[1] for v in merged_own["E30D_B5_D2_CacheIsolated"]["D90_ALL"].case_sums.values() if v[1] > 0],
        "D90_ALL_EEG1": [v[0] / v[1] for v in merged_own["EEG1_Raw_Fixed"]["D90_ALL"].case_sums.values() if v[1] > 0],
        "DSQI15_ALL_E30D": [v[0] / v[1] for v in merged_own["E30D_B5_D2_CacheIsolated"]["DSQI15_ALL"].case_sums.values() if v[1] > 0],
        "DSQI15_ALL_EEG1": [v[0] / v[1] for v in merged_own["EEG1_Raw_Fixed"]["DSQI15_ALL"].case_sums.values() if v[1] > 0],
    }

    # 2000x Subject-cluster paired Bootstrap on BOTH own-valid AND common-valid intersections
    boot_own: Dict[str, Dict[str, Any]] = {}
    boot_com: Dict[str, Dict[str, Any]] = {}
    for label, ref_p in (
        ("E30D_vs_EEG1_Raw", "EEG1_Raw_Fixed"),
        ("E30D_vs_EEG2_Raw", "EEG2_Raw_Fixed"),
        ("E30D_vs_E30C_P0Fix", "E30C_P0Fix_NoCache"),
    ):
        boot_own[label] = {}
        boot_com[label] = {}
        for sname in COMMON_VALID_STRATA:
            pa = {int(c): case_mae_own[int(c)]["E30D_B5_D2_CacheIsolated"][sname] for c in caseids}
            pb = {int(c): case_mae_own[int(c)][ref_p][sname] for c in caseids}
            boot_own[label][sname] = _subject_paired_bootstrap_delta(caseids, subj_map, pa, pb, n_boot=2000, seed=20261117)

            pac = {int(c): case_mae_com[int(c)]["E30D_B5_D2_CacheIsolated"][sname] for c in caseids}
            pbc = {int(c): case_mae_com[int(c)][ref_p][sname] for c in caseids}
            boot_com[label][sname] = _subject_paired_bootstrap_delta(caseids, subj_map, pac, pbc, n_boot=2000, seed=20261117)

    jumps_summary = {
        p: {
            "jump_1to2": _summarize_jumps(v["j12"]),
            "jump_2to1": _summarize_jumps(v["j21"]),
            "stable_step_abs_mean": float(v["stable_sum"] / max(v["stable_cnt"], 1)),
            "stable_gt5_pct": float(v["stable_gt5_cnt"] / max(v["stable_cnt"], 1) * 100.0),
        }
        for p, v in jumps_all.items()
    }
    lag_summary = {
        p: {
            "induction_signed_bias_med": float(np.median(v["ind_med"])) if v["ind_med"] else None,
            "emergence_signed_bias_med": float(np.median(v["emg_med"])) if v["emg_med"] else None,
        }
        for p, v in lag_all.items()
    }

    print(f"[{cohort_name}] Evaluated {len(caseids)} cases in {time.time() - t0:.1f}s")
    return {
        "cohort": cohort_name,
        "n_cases": len(caseids),
        "strata_summary": strata_summary,
        "common_valid_summary": common_summary,
        "dynamic_summary": dyn_summary,
        "patient_distribution": patient_dist,
        "raw_patient_maes": raw_patient_maes,
        "bootstrap_own_valid": boot_own,
        "bootstrap_common_valid": boot_com,
        "jumps_summary": jumps_summary,
        "lag_summary": lag_summary,
        "vital_probe_meta": probe_meta,
    }


def _select_unseen_nas_cases(probe_meta: List[Dict[str, Any]], vital_dir: Path, n_total: int = 12) -> List[Dict[str, Any]]:
    """Select stratified unseen cohort .vital files (state shifts, clean, shallow, BSR/HF) from NAS."""
    exists_fn = lambda c: (vital_dir / f"{int(c):04d}.vital").exists()
    ind_p = [m for m in sorted(probe_meta, key=lambda r: r["best_shift"]) if m["best_shift"] <= -15.0 and m["shift_win"] and exists_fn(m["caseid"])]
    emg_p = [m for m in sorted(probe_meta, key=lambda r: r["best_shift"], reverse=True) if m["best_shift"] >= 15.0 and m["shift_win"] and exists_fn(m["caseid"])]
    hf_p = [m for m in sorted(probe_meta, key=lambda r: r["hf_bad_n"], reverse=True) if m["clean_190"] and exists_fn(m["caseid"])]
    bsr_sh_p = [m for m in sorted(probe_meta, key=lambda r: (r["bsr_n"], r["shallow_frac"]), reverse=True) if m["clean_190"] and exists_fn(m["caseid"])]

    chosen: List[Dict[str, Any]] = []
    seen = set()
    per_bucket = max(2, n_total // 4)
    for bname, pool in (("induction", ind_p), ("emergence", emg_p), ("hf_artifact", hf_p), ("bsr_shallow", bsr_sh_p)):
        k = 0
        for m in pool:
            cid = int(m["caseid"])
            if cid not in seen:
                rec = dict(m)
                rec["bucket"] = bname
                chosen.append(rec)
                seen.add(cid)
                k += 1
                if k >= per_bucket:
                    break
    return chosen


def _eval_unseen_vital_worker(item: Dict[str, Any], feat_dir: Path, vital_dir: Path, verify_hash: bool) -> Dict[str, Any]:
    """Run real 128 Hz raw vs .npz consistency + F1/F4/F5/F7/S2/120s fault verification on one unseen .vital case."""
    cid = int(item["caseid"])
    vp = vital_dir / f"{cid:04d}.vital"
    cfg_c = build_e30c_baseline_cfg()
    cfg_d = load_locked_e30d_config(verify_sha256=verify_hash)

    vf = None
    for attempt in range(3):
        try:
            vf = vitaldb.VitalFile(str(vp), ["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
            break
        except OSError:
            time.sleep(0.6 * (attempt + 1))
    if vf is None:
        return {"caseid": cid, "error": "nas_open_failed"}

    trk1 = vf.find_track("BIS/EEG1_WAV")
    trk2 = vf.find_track("BIS/EEG2_WAV")
    if trk1 is None or trk2 is None:
        return {"caseid": cid, "error": "missing_eeg"}

    feats_raw = extract_eeg_only_feature_dict(trk1, trk2, float(vf.dtstart), case_id=cid, macro_gap_s=cfg_d.macro_gap_s)
    feats_raw_psd = dict(feats_raw)
    feats_raw_psd.update(build_dual_raw_psd_fields(trk1, trk2, float(vf.dtstart), macro_gap_s=cfg_d.macro_gap_s))
    feats_npz, ev_npz = _load_case_dict(feat_dir, cid)

    out_raw = infer_e30_from_eeg_dict(feats_raw_psd, cfg_d)
    out_npz = infer_e30_from_eeg_dict(feats_npz, cfg_d)

    cons: Dict[str, Any] = {"caseid": cid, "bucket": item["bucket"], "aligned": len(out_raw["bis_out"]) == len(out_npz["bis_out"])}
    if cons["aligned"]:
        warm = np.asarray(feats_raw["seg_elapsed_s"]) >= WARMUP_SEC
        b_raw, b_npz = out_raw["bis_out"], out_npz["bis_out"]
        hb1 = np.asarray(out_raw["ch1"]["hard_bad"], dtype=bool)
        hb2 = np.asarray(out_raw["ch2"]["hard_bad"], dtype=bool)
        cs_hb = np.r_[0, np.cumsum((hb1 | hb2).astype(np.int64))]
        idx = np.arange(len(b_raw))
        no_art = warm & ((cs_hb[idx + 1] - cs_hb[np.maximum(0, idx - 70)]) == 0)
        mc = no_art & np.isfinite(b_raw) & np.isfinite(b_npz)
        mw = warm & np.isfinite(b_raw) & np.isfinite(b_npz)
        dev_b, dev_q = ev_npz["bis"], ev_npz["dev_sqi"]
        md90 = np.isfinite(dev_b) & (dev_q > 90.0) & mw
        cons.update(
            {
                "n_clean": int(np.sum(mc)),
                "clean_bis_mae": float(np.mean(np.abs(b_raw[mc] - b_npz[mc]))) if np.any(mc) else 0.0,
                "act_agree_pct": float(np.mean(out_raw["active_channel"][warm] == out_npz["active_channel"][warm]) * 100.0),
                "sqi1_mae": float(np.mean(np.abs(out_raw["ch1"]["sqi"][warm] - out_npz["ch1"]["sqi"][warm]))),
                "d90_n": int(np.sum(md90)),
                "d90_raw_mae": float(np.mean(np.abs(b_raw[md90] - dev_b[md90]))) if np.any(md90) else None,
                "d90_npz_mae": float(np.mean(np.abs(b_npz[md90] - dev_b[md90]))) if np.any(md90) else None,
            }
        )

    # Run real 128 Hz fault injections on clean 190s (or 340s for 120s state shift) waveform from this unseen patient
    segments, _ = stitch_dual_eeg_segments(trk1, trk2, float(vf.dtstart), 128.0, cfg_d.macro_gap_s)
    seg_map = {int(s.seg_id): s for s in segments}
    inj_30s: List[Dict[str, Any]] = []
    inj_120s: List[Dict[str, Any]] = []

    w190_info = item.get("clean_190") or item.get("shift_win")
    if w190_info and w190_info[0] in seg_map:
        sg = seg_map[int(w190_info[0])]
        i0 = max(0, int(round(float(w190_info[1]) * FS_HZ)))
        if i0 + int(190 * FS_HZ) <= len(sg.eeg1):
            e1 = np.asarray(sg.eeg1[i0 : i0 + int(190 * FS_HZ)], dtype=np.float64)
            e2 = np.asarray(sg.eeg2[i0 : i0 + int(190 * FS_HZ)], dtype=np.float64)
            t1_c, t2_c = _SimpleTrack(e1, 0.0), _SimpleTrack(e2, 0.0)
            fc = extract_eeg_only_feature_dict(t1_c, t2_c, 0.0, cid, cfg_d.macro_gap_s)
            fc.update(build_dual_raw_psd_fields(t1_c, t2_c, 0.0, cfg_d.macro_gap_s))
            ref1 = infer_e30_from_eeg_dict(fc, cfg_d)["ch1"]["bis_raw"]
            t_pc = fc["t_pc"]
            for ft in ("F1_Flatline_Disconnect", "F4_ADC_Saturation", "F5_Electrocautery_HF", "F7_Periodic_Pulse"):
                w1 = _inject_fault_waveform(e1, ft, 90.0, 120.0, seed=70000 + cid * 10)
                t1_f = _SimpleTrack(w1, 0.0)
                ff = extract_eeg_only_feature_dict(t1_f, t2_c, 0.0, cid, cfg_d.macro_gap_s)
                ff.update(build_dual_raw_psd_fields(t1_f, t2_c, 0.0, cfg_d.macro_gap_s))
                oc = infer_e30_from_eeg_dict(ff, cfg_c)
                od = infer_e30_from_eeg_dict(ff, cfg_d)
                inj_30s.append(
                    {
                        "caseid": cid,
                        "fault": ft,
                        "e30c": _eval_recovery_metrics_128hz(oc["bis_out"], oc["active_channel"], ref1, t_pc, 90.0, 120.0),
                        "e30d": _eval_recovery_metrics_128hz(od["bis_out"], od["active_channel"], ref1, t_pc, 90.0, 120.0),
                    }
                )
            # S2 Dual Outage [90..120 on CH1, 100..115 on CH2]
            w1_s2 = _inject_fault_waveform(e1, "F1_Flatline_Disconnect", 90.0, 120.0, seed=81000 + cid)
            w2_s2 = _inject_fault_waveform(e2, "F1_Flatline_Disconnect", 100.0, 115.0, seed=82000 + cid)
            t1_s, t2_s = _SimpleTrack(w1_s2, 0.0), _SimpleTrack(w2_s2, 0.0)
            fs2 = extract_eeg_only_feature_dict(t1_s, t2_s, 0.0, cid, cfg_d.macro_gap_s)
            fs2.update(build_dual_raw_psd_fields(t1_s, t2_s, 0.0, cfg_d.macro_gap_s))
            ods2 = infer_e30_from_eeg_dict(fs2, cfg_d)
            mc = (t_pc >= 102.5) & (t_pc <= 114.5)
            inj_30s.append(
                {
                    "caseid": cid,
                    "fault": "S2_DualOutage",
                    "core_ep": int(np.sum(mc)),
                    "residual_ep": int(np.sum(np.isfinite(ods2["bis_out"][mc]))),
                    "e30d": _eval_recovery_metrics_128hz(ods2["bis_out"], ods2["active_channel"], ref1, t_pc, 90.0, 120.0),
                }
            )

    sw_info = item.get("shift_win")
    if sw_info and abs(float(item.get("best_shift", 0.0))) >= 15.0 and int(sw_info[0]) in seg_map:
        sg = seg_map[int(sw_info[0])]
        i0 = max(0, int(round(float(sw_info[1]) * FS_HZ)))
        if i0 + int(340 * FS_HZ) <= len(sg.eeg1):
            e1 = np.asarray(sg.eeg1[i0 : i0 + int(340 * FS_HZ)], dtype=np.float64)
            e2 = np.asarray(sg.eeg2[i0 : i0 + int(340 * FS_HZ)], dtype=np.float64)
            t1_c, t2_c = _SimpleTrack(e1, 0.0), _SimpleTrack(e2, 0.0)
            fc = extract_eeg_only_feature_dict(t1_c, t2_c, 0.0, cid, cfg_d.macro_gap_s)
            fc.update(build_dual_raw_psd_fields(t1_c, t2_c, 0.0, cfg_d.macro_gap_s))
            ref1 = infer_e30_from_eeg_dict(fc, cfg_d)["ch1"]["bis_raw"]
            t_pc = fc["t_pc"]
            for ft in ("F1_Flatline_Disconnect", "F5_Electrocautery_HF"):
                w1 = _inject_fault_waveform(e1, ft, 100.0, 220.0, seed=90000 + cid)
                t1_f = _SimpleTrack(w1, 0.0)
                ff = extract_eeg_only_feature_dict(t1_f, t2_c, 0.0, cid, cfg_d.macro_gap_s)
                ff.update(build_dual_raw_psd_fields(t1_f, t2_c, 0.0, cfg_d.macro_gap_s))
                od = infer_e30_from_eeg_dict(ff, cfg_d)
                inj_120s.append(
                    {
                        "caseid": cid,
                        "shift": float(item["best_shift"]),
                        "fault": ft,
                        "e30d": _eval_recovery_metrics_128hz(od["bis_out"], od["active_channel"], ref1, t_pc, 100.0, 220.0),
                    }
                )

    return {"caseid": cid, "cons": cons, "inj_30s": inj_30s, "inj_120s": inj_120s}


def run_unseen_nas_verification(
    probe_meta: List[Dict[str, Any]],
    feat_dir: Path,
    vital_dir: Path,
    n_cases: int = 12,
    verify_hash: bool = True,
) -> Dict[str, Any]:
    """Run real read-only 128 Hz NAS verification across stratified unseen patients."""
    t0 = time.time()
    chosen = _select_unseen_nas_cases(probe_meta, vital_dir, n_total=n_cases)
    outs: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_eval_unseen_vital_worker, it, feat_dir, vital_dir, verify_hash) for it in chosen]
        for fu in as_completed(futs):
            outs.append(fu.result())

    aligned = [o["cons"] for o in outs if o.get("cons", {}).get("aligned")]
    nc_tot = sum(c["n_clean"] for c in aligned)
    d90_tot = sum(c["d90_n"] for c in aligned if c.get("d90_n", 0) > 0)

    cons_summary = {
        "n_vital_cases": len(aligned),
        "clean_bis_mae": float(sum(c["clean_bis_mae"] * c["n_clean"] for c in aligned) / max(nc_tot, 1)),
        "act_agree_pct": float(np.mean([c["act_agree_pct"] for c in aligned])) if aligned else None,
        "sqi1_mae": float(np.mean([c["sqi1_mae"] for c in aligned])) if aligned else None,
        "d90_raw_mae": float(sum(c["d90_raw_mae"] * c["d90_n"] for c in aligned if c.get("d90_n", 0) > 0) / max(d90_tot, 1)) if d90_tot > 0 else None,
        "d90_npz_mae": float(sum(c["d90_npz_mae"] * c["d90_n"] for c in aligned if c.get("d90_n", 0) > 0) / max(d90_tot, 1)) if d90_tot > 0 else None,
    }

    inj30_all = [r for o in outs for r in o.get("inj_30s", [])]
    inj30_summary: Dict[str, Any] = {}
    for ft in ("F1_Flatline_Disconnect", "F4_ADC_Saturation", "F5_Electrocautery_HF", "F7_Periodic_Pulse"):
        sub = [r for r in inj30_all if r["fault"] == ft]
        if not sub:
            continue
        j21_c = [r["e30c"]["jump_2to1_max"] for r in sub if r["e30c"]["jump_2to1_max"] is not None]
        j21_d = [r["e30d"]["jump_2to1_max"] for r in sub if r["e30d"]["jump_2to1_max"] is not None]
        inj30_summary[ft] = {
            "n": len(sub),
            "e30c_rec30_mae": float(np.nanmean([r["e30c"]["rec30_mae"] for r in sub])),
            "e30d_rec30_mae": float(np.nanmean([r["e30d"]["rec30_mae"] for r in sub])),
            "e30d_rec10_mae": float(np.nanmean([r["e30d"]["rec10_mae"] for r in sub])),
            "e30d_flt_cov_pct": float(np.mean([r["e30d"]["flt_cov_pct"] for r in sub])),
            "e30d_rec30_cov_pct": float(np.mean([r["e30d"]["rec30_cov_pct"] for r in sub])),
            "e30d_tk_pct": float(np.mean([100.0 if r["e30d"]["took_over_ch2"] else 0.0 for r in sub])),
            "e30d_ret_pct": float(np.mean([100.0 if r["e30d"]["returned_to_ch1"] else 0.0 for r in sub])),
            "e30c_j21_p95": float(np.percentile(j21_c, 95)) if j21_c else None,
            "e30d_j21_p95": float(np.percentile(j21_d, 95)) if j21_d else None,
        }

    s2_sub = [r for r in inj30_all if r["fault"] == "S2_DualOutage"]
    if s2_sub:
        c_tot = sum(r["core_ep"] for r in s2_sub)
        r_tot = sum(r["residual_ep"] for r in s2_sub)
        inj30_summary["S2_DualOutage"] = {
            "n": len(s2_sub),
            "core_epochs": int(c_tot),
            "residual_epochs": int(r_tot),
            "invalid_pct": float(100.0 * (c_tot - r_tot) / max(c_tot, 1)),
            "post_rec30_mae": float(np.nanmean([r["e30d"]["rec30_mae"] for r in s2_sub])),
        }

    inj120_all = [r for o in outs for r in o.get("inj_120s", [])]
    inj120_summary: Dict[str, Any] = {}
    for ft in ("F1_Flatline_Disconnect", "F5_Electrocautery_HF"):
        sub = [r for r in inj120_all if r["fault"] == ft]
        if sub:
            j21_d = [r["e30d"]["jump_2to1_max"] for r in sub if r["e30d"]["jump_2to1_max"] is not None]
            inj120_summary[ft] = {
                "n": len(sub),
                "mean_abs_shift": float(np.mean([abs(r["shift"]) for r in sub])),
                "e30d_rec30_mae": float(np.nanmean([r["e30d"]["rec30_mae"] for r in sub])),
                "e30d_j21_p95": float(np.percentile(j21_d, 95)) if j21_d else None,
            }

    print(f"[Unseen NAS 128Hz Check] {len(aligned)} cases done in {time.time() - t0:.1f}s")
    return {
        "chosen_caseids": [int(c["caseid"]) for c in chosen],
        "raw_vs_npz": cons_summary,
        "inj_30s": inj30_summary,
        "inj_120s_shift": inj120_summary,
    }


def evaluate_val141_gates(val_res: Dict[str, Any], nas_res: Dict[str, Any], train_ref: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate objective pass/fail generalization criteria on Validation 141 against Train 658."""
    sd_val = val_res["strata_summary"]["E30D_B5_D2_CacheIsolated"]
    s1_val = val_res["strata_summary"]["EEG1_Raw_Fixed"]
    sd_tr = train_ref["strata_summary"]["E30D_B5_D2_CacheIsolated"]

    dual_unusable_inv = float(val_res["dynamic_summary"]["E30D_B5_D2_CacheIsolated"]["BOTH_UNUSABLE_B5"]["inv_pct"])
    cov_d90 = float(sd_val["D90_ALL"]["coverage_pct"])
    cov_ds15 = float(sd_val["DSQI15_ALL"]["coverage_pct"])

    checks = {
        "gate_1_d90_all_generalization": {
            "train_e30d": float(sd_tr["D90_ALL"]["mae"]),
            "val_e30d": float(sd_val["D90_ALL"]["mae"]),
            "val_eeg1_raw": float(s1_val["D90_ALL"]["mae"]),
            "common_delta_vs_eeg1": float(val_res["bootstrap_common_valid"]["E30D_vs_EEG1_Raw"]["D90_ALL"]["delta"]),
            "passed": bool(sd_val["D90_ALL"]["mae"] <= s1_val["D90_ALL"]["mae"] + 0.05 and sd_val["D90_ALL"]["mae"] <= sd_tr["D90_ALL"]["mae"] + 0.60),
        },
        "gate_2_shallow_no_degradation": {
            "train_d90_60_80": float(sd_tr["D90_60_80"]["mae"]),
            "val_e30d_d90_60_80": float(sd_val["D90_60_80"]["mae"]),
            "val_eeg1_d90_60_80": float(s1_val["D90_60_80"]["mae"]),
            "passed": bool(sd_val["D90_60_80"]["mae"] <= s1_val["D90_60_80"]["mae"] + 0.08),
        },
        "gate_3_dsqi15_reproduced": {
            "train_ds15": float(sd_tr["DSQI15_ALL"]["mae"]),
            "val_e30d_ds15": float(sd_val["DSQI15_ALL"]["mae"]),
            "val_eeg1_ds15": float(s1_val["DSQI15_ALL"]["mae"]),
            "common_delta_vs_eeg1": float(val_res["bootstrap_common_valid"]["E30D_vs_EEG1_Raw"]["DSQI15_ALL"]["delta"]),
            "passed": bool(sd_val["DSQI15_ALL"]["mae"] <= s1_val["DSQI15_ALL"]["mae"] + 0.02 and sd_val["DSQI15_ALL"]["mae"] <= sd_tr["DSQI15_ALL"]["mae"] + 0.40),
        },
        "gate_4_both_unusable_100pct_stop": {
            "val_invalid_pct": dual_unusable_inv,
            "val_residual_ep": int(val_res["dynamic_summary"]["E30D_B5_D2_CacheIsolated"]["BOTH_UNUSABLE_B5"]["n_valid"]),
            "passed": bool(abs(dual_unusable_inv - 100.0) < 1e-6),
        },
        "gate_5_coverage_stable": {
            "val_d90_cov_pct": cov_d90,
            "val_ds15_cov_pct": cov_ds15,
            "passed": bool(cov_d90 >= 95.0 and cov_ds15 >= 94.0),
        },
        "gate_6_fault_recovery_unseen_128hz": {
            "f5_e30c_rec30": float(nas_res["inj_30s"]["F5_Electrocautery_HF"]["e30c_rec30_mae"]),
            "f5_e30d_rec30": float(nas_res["inj_30s"]["F5_Electrocautery_HF"]["e30d_rec30_mae"]),
            "f1_e30d_rec30": float(nas_res["inj_30s"]["F1_Flatline_Disconnect"]["e30d_rec30_mae"]),
            "s2_invalid_pct": float(nas_res["inj_30s"]["S2_DualOutage"]["invalid_pct"]),
            "passed": bool(
                nas_res["inj_30s"]["F5_Electrocautery_HF"]["e30d_rec30_mae"] <= 4.0
                and nas_res["inj_30s"]["F1_Flatline_Disconnect"]["e30d_rec30_mae"] <= 4.0
                and abs(nas_res["inj_30s"]["S2_DualOutage"]["invalid_pct"] - 100.0) < 1e-6
            ),
        },
    }
    all_ok = all(v["passed"] for v in checks.values())
    return {"gate_passed": bool(all_ok), "checks": checks}


def _plot_cohort_comparison(
    train_res: Optional[Dict[str, Any]],
    val_res: Optional[Dict[str, Any]],
    blind_res: Optional[Dict[str, Any]],
    fig_path: Path,
    title_suffix: str,
) -> None:
    """Plot clean generalization comparison, depth profile, and per-patient distribution."""
    setup_mpl()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    cohorts = [c for c in (train_res, val_res, blind_res) if c is not None]
    primary = cohorts[-1]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel A: Cross-Split Generalization on Key Strata (E30-D vs EEG1_Raw)
    ax = axes[0]
    labels = ["D90 All", "D90 60-80", "DS15 All", "BSR Gen", "Induction", "Emergence"]
    keys = ["D90_ALL", "D90_60_80", "DSQI15_ALL", "BSR_GENUINE", "INDUCTION_D90", "EMERGENCE_D90"]
    x = np.arange(len(keys))
    w = 0.25
    colors = ["#475569", "#0284c7", "#059669"]
    for idx_c, coh in enumerate(cohorts):
        offset = (idx_c - (len(cohorts) - 1) / 2.0) * w
        vals = [coh["strata_summary"]["E30D_B5_D2_CacheIsolated"][k]["mae"] for k in keys]
        bars = ax.bar(x + offset, vals, w, color=colors[idx_c % 3], alpha=0.9, label=f"{coh['cohort']} E30-D (n={coh['n_cases']})")
        if idx_c == len(cohorts) - 1:
            for r, v in zip(bars, vals):
                ax.text(r.get_x() + r.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("MAE vs DevBIS")
    ax.set_title("A. Cross-Split Generalization (Frozen E30-D)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel B: Anesthesia Depth-Zone Comparison on Target Cohort (EEG1 vs EEG2 vs E30-D)
    ax = axes[1]
    dkeys = ["DS15_0_20", "DS15_20_40", "DS15_40_60", "DS15_60_80", "DS15_80_100", "INDUCTION_D90", "EMERGENCE_D90"]
    dlbls = ["0-20", "20-40", "40-60", "60-80", "80-100", "Induc", "Emerg"]
    xd = np.arange(len(dkeys))
    for i_p, (pname, plbl, pcol) in enumerate(
        (
            ("EEG1_Raw_Fixed", "EEG1 Fixed", "#64748b"),
            ("EEG2_Raw_Fixed", "EEG2 Fixed", "#f59e0b"),
            ("E30D_B5_D2_CacheIsolated", "E30-D Gated", "#0284c7"),
        )
    ):
        vals = [primary["strata_summary"][pname][k]["mae"] for k in dkeys]
        ax.bar(xd + (i_p - 1) * 0.26, vals, 0.26, color=pcol, alpha=0.9, label=plbl)
    ax.set_xticks(xd)
    ax.set_xticklabels(dlbls, fontsize=8.5)
    ax.set_ylabel("MAE vs DevBIS")
    ax.set_title(f"B. Depth & Dynamic Profile ({primary['cohort']})")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: Per-Patient D90 & DS15 MAE Distribution on Target Cohort
    ax = axes[2]
    d90_pats = primary["raw_patient_maes"]["D90_ALL_E30D"]
    ds15_pats = primary["raw_patient_maes"]["DSQI15_ALL_E30D"]
    bins = np.linspace(0, 16, 33)
    ax.hist(d90_pats, bins=bins, alpha=0.75, color="#0284c7", edgecolor="white", label=f"D90 (med={np.median(d90_pats):.2f}, p90={np.percentile(d90_pats, 90):.2f})")
    ax.hist(ds15_pats, bins=bins, alpha=0.45, color="#f59e0b", edgecolor="white", label=f"DS15 (med={np.median(ds15_pats):.2f}, p90={np.percentile(ds15_pats, 90):.2f})")
    ax.axvline(np.median(d90_pats), color="#0369a1", ls="--", lw=1.8)
    ax.set_xlabel("Per-Patient MAE (BIS Units)")
    ax.set_ylabel("Number of Patients")
    ax.set_title(f"C. Patient-Level Error Distribution ({title_suffix})")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def _plot_blind300_fault_and_paired(blind_res: Dict[str, Any], nas_bl: Dict[str, Any], fig_path: Path) -> None:
    """Plot Blind 300 common-valid paired deltas (vs EEG1/EEG2) and unseen 128 Hz fault recovery."""
    setup_mpl()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)

    ax = axes[0]
    strata = ["D90_ALL", "D90_60_80", "DSQI15_ALL", "BSR_GENUINE", "INDUCTION_D90", "EMERGENCE_D90"]
    slbls = ["D90 All", "D90 Shallow", "DSQI>=15", "BSR Gen", "Induction", "Emergence"]
    y = np.arange(len(strata))
    for offset, comp, col, lbl in (
        (-0.16, "E30D_vs_EEG1_Raw", "#0284c7", "Delta vs EEG1 Raw"),
        (+0.16, "E30D_vs_EEG2_Raw", "#d97706", "Delta vs EEG2 Raw"),
    ):
        d_vals = [blind_res["bootstrap_common_valid"][comp][s]["delta"] for s in strata]
        lo_err = [d_vals[i] - blind_res["bootstrap_common_valid"][comp][strata[i]]["ci95_lo"] for i in range(len(strata))]
        hi_err = [blind_res["bootstrap_common_valid"][comp][strata[i]]["ci95_hi"] - d_vals[i] for i in range(len(strata))]
        ax.errorbar(d_vals, y + offset, xerr=[lo_err, hi_err], fmt="o", color=col, capsize=4, lw=1.8, ms=6, label=lbl)
    ax.axvline(0.0, color="#111827", ls="--", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(slbls)
    ax.invert_yaxis()
    ax.set_xlabel("Common-Valid Paired MAE Delta (Negative = E30-D Better)")
    ax.set_title("A. Blind 300 Common-Valid Paired Bootstrap 95% CI")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left")

    ax = axes[1]
    inj = nas_bl.get("inj_30s", {})
    inj120 = nas_bl.get("inj_120s_shift", {})
    cats = [
        ("F1 Flat", inj.get("F1_Flatline_Disconnect", {}).get("e30c_rec30_mae", 0.0), inj.get("F1_Flatline_Disconnect", {}).get("e30d_rec30_mae", 0.0)),
        ("F4 Sat", inj.get("F4_ADC_Saturation", {}).get("e30c_rec30_mae", 0.0), inj.get("F4_ADC_Saturation", {}).get("e30d_rec30_mae", 0.0)),
        ("F5 Cautery", inj.get("F5_Electrocautery_HF", {}).get("e30c_rec30_mae", 0.0), inj.get("F5_Electrocautery_HF", {}).get("e30d_rec30_mae", 0.0)),
        ("F7 Pulse", inj.get("F7_Periodic_Pulse", {}).get("e30c_rec30_mae", 0.0), inj.get("F7_Periodic_Pulse", {}).get("e30d_rec30_mae", 0.0)),
        ("120s F5", np.nan, inj120.get("F5_Electrocautery_HF", {}).get("e30d_rec30_mae", 0.0)),
    ]
    xk = np.arange(len(cats))
    yc = [c[1] if np.isfinite(c[1]) else 0.0 for c in cats]
    yd = [c[2] for c in cats]
    w = 0.36
    b1 = ax.bar(xk[:-1] - w / 2, yc[:-1], w, color="#ef4444", alpha=0.85, label="E30-C Baseline")
    b2 = ax.bar(xk + np.array([w / 2, w / 2, w / 2, w / 2, 0.0]), yd, w, color="#0284c7", alpha=0.9, label="E30-D Locked")
    for r, v in zip(b1, yc[:-1]):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color="#991b1b")
    for r, v in zip(b2, yd):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#075985")
    ax.set_xticks(xk)
    ax.set_xticklabels([c[0] for c in cats])
    ax.set_ylabel("Post-Fault 30s Recovery MAE")
    ax.set_title(f"B. Unseen Blind-300 128Hz NAS Recovery (n={nas_bl['raw_vs_npz']['n_vital_cases']})")
    ax.set_ylim(0, max(yc + yd) * 1.18)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="E30-E Locked Independent Validation (Train / Val141 / Blind300)")
    parser.add_argument("--stage", choices=("refresh_train658", "val141", "blind300"), required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--user-approved-option-a", action="store_true")
    args = parser.parse_args()

    clin_csv = resolve_nas_path("clinical_data.csv")
    if not clin_csv.exists():
        clin_csv = NAS_CLINICAL_DEFAULT
    subj_map = load_subject_map(clin_csv) if clin_csv.exists() else {}
    vital_dir = resolve_nas_path("vital_files")
    manifest_v1 = json.loads((CACHE_V1_DEFAULT / "manifest.json").read_text(encoding="utf-8"))

    if args.stage == "refresh_train658":
        train_ids = [int(x) for x in manifest_v1["splits"]["train"]]
        train_res = run_cohort_evaluation("Train_658", train_ids, CACHE_V1_DEFAULT / "features", subj_map, args.workers, verify_hash=False)
        out_p = args.out_dir / "e30d1_locked_train_baseline.json"
        clean_tr = {k: v for k, v in train_res.items() if k != "vital_probe_meta"}
        save_json_clean(out_p, clean_tr)
        print(f"[E30-D.1] Saved locked Train 658 baseline: {out_p}")
        return

    train_ref_path = args.out_dir / "e30d1_locked_train_baseline.json"
    if not train_ref_path.exists():
        raise FileNotFoundError(f"Run --stage refresh_train658 first: missing {train_ref_path}")
    train_ref = json.loads(train_ref_path.read_text(encoding="utf-8"))

    if args.stage == "val141":
        # Strictly verify SHA256 lock and evaluate ONLY Validation 141
        _ = load_locked_e30d_config(verify_sha256=True)
        val_ids = [int(x) for x in manifest_v1["splits"]["validation"]]
        val_res = run_cohort_evaluation("Validation_141", val_ids, CACHE_V1_DEFAULT / "features", subj_map, args.workers, verify_hash=True)
        nas_val = run_unseen_nas_verification(val_res["vital_probe_meta"], CACHE_V1_DEFAULT / "features", vital_dir, n_cases=12, verify_hash=True)
        gates = evaluate_val141_gates(val_res, nas_val, train_ref)

        val_clean = {k: v for k, v in val_res.items() if k not in ("vital_probe_meta",)}
        out_p = args.out_dir / "e30e_val141_results.json"
        save_json_clean(
            out_p,
            {
                "stage": "E30-E1_Validation_141",
                "blind_touched": False,
                "locked_sha256": compute_core_sha256_map(),
                "val141": val_clean,
                "nas_128hz_unseen_check": nas_val,
                "gates": gates,
            },
        )
        _plot_cohort_comparison(train_ref, val_res, None, args.out_dir / "figures" / "e30e_val141_generalization.png", "Validation 141")
        print(f"\n[E30-E1 Validation 141] gate_passed={gates['gate_passed']} | Saved {out_p}")
        for gk, gv in gates["checks"].items():
            print(f"  {gk:36s}: passed={gv['passed']} | {gv}")
        return

    if args.stage == "blind300":
        # Hard guard: must verify E30-E1 Val 141 exists (passed or user-approved Option A) AND SHA256 lock holds
        _ = load_locked_e30d_config(verify_sha256=True)
        val_path = args.out_dir / "e30e_val141_results.json"
        if not val_path.exists():
            raise RuntimeError("Missing E30-E1 Validation 141 results; cannot run Blind 300.")
        val_prev = json.loads(val_path.read_text(encoding="utf-8"))
        val_passed = bool(val_prev.get("gates", {}).get("gate_passed", False))
        if (not val_passed) and (not args.user_approved_option_a):
            raise RuntimeError("Validation 141 gates did not pass and --user-approved-option-a not set; Blind 300 blocked.")

        manifest_bl = json.loads((BLIND_CACHE_DEFAULT / "manifest.json").read_text(encoding="utf-8"))
        blind_ids = [int(x) for x in manifest_bl["splits"]["e20_blind"]]
        blind_res = run_cohort_evaluation("Blind_300", blind_ids, BLIND_CACHE_DEFAULT / "features", subj_map, args.workers, verify_hash=True)
        nas_bl = run_unseen_nas_verification(blind_res["vital_probe_meta"], BLIND_CACHE_DEFAULT / "features", vital_dir, n_cases=16, verify_hash=True)

        blind_clean = {k: v for k, v in blind_res.items() if k not in ("vital_probe_meta",)}
        out_p = args.out_dir / "e30e_blind300_results.json"
        save_json_clean(
            out_p,
            {
                "stage": "E30-E2_Blind_300_OneShot",
                "blind_entry_mode": "auto_gate_passed" if val_passed else "user_approved_option_a_after_val141_review",
                "locked_sha256": compute_core_sha256_map(),
                "blind300": blind_clean,
                "nas_128hz_unseen_check": nas_bl,
            },
        )
        _plot_cohort_comparison(train_ref, val_prev["val141"], blind_res, args.out_dir / "figures" / "e30e_blind300_final.png", "Blind 300")
        _plot_blind300_fault_and_paired(blind_res, nas_bl, args.out_dir / "figures" / "e30e_blind300_fault_and_paired.png")
        print(f"\n[E30-E2 Blind 300 Complete] Saved final one-shot results: {out_p}")


if __name__ == "__main__":
    main()
