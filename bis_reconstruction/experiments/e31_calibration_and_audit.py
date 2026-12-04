"""E31 Calibration, Validation 141 Gate Audit, and Blind 300 Anti-Regression Check.

Strict Data-Isolation Governance:
  1. ``--stage train658`` evaluates E31 ablations & fits/locks ``bis_reconstruction/configs/e31_config.json``
     strictly on Train 658 (plus Train NAS 128 Hz .vital verification). Neither Validation 141
     nor Blind 300 is read or touched during calibration.
  2. ``--stage val141`` loads locked ``e31_config.json``, verifies BOTH E30 (12 files) and E31
     core/config SHA256 locks, and runs the formal E31 generalization gate on Validation 141
     (including 12 unseen Validation NAS 128 Hz .vital streams).
  3. ``--stage blind300`` verifies SHA256 locks remain unbroken after Validation 141 review
     and executes a strictly read-only anti-regression & 128 Hz verification on Blind 300.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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
from bis_reconstruction.core.e30_pipeline import infer_e30_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.e30d_cache import E30DCacheConfig, build_dual_raw_psd_fields  # noqa: E402
from bis_reconstruction.core.e31_bsr_and_mixer import E31BSRAndMixerConfig  # noqa: E402
from bis_reconstruction.core.e31_pipeline import (  # noqa: E402
    E31Config,
    E31SelectionConfig,
    export_e31_config_dict,
    infer_e31_from_eeg_dict,
)
from bis_reconstruction.core.eval_helpers import load_subject_map, save_json_clean, setup_mpl  # noqa: E402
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
    WARMUP_SEC,
    _count_ch2_episodes_and_switches,
    _load_case_dict,
)
from bis_reconstruction.experiments.e30d_stability_audit import (  # noqa: E402
    _compute_switch_jumps,
    _eval_recovery_metrics_128hz,
    _merge_shard_accums,
    _subject_paired_bootstrap_delta,
    _summarize_jumps,
)
from bis_reconstruction.experiments.e30e_independent_validation import (  # noqa: E402
    BLIND_CACHE_DEFAULT,
    CORE_LOCK_FILES as E30_CORE_LOCK_FILES,
    E30D_CONFIG_PATH,
    E30E_STRATA_ORDER,
    _select_unseen_nas_cases,
    _summarize_patient_dist,
    load_locked_e30d_config,
    resolve_nas_path,
)

OUT_DIR_E31 = ROOT / "bis_reconstruction" / "reports" / "e31"
E31_CONFIG_PATH = ROOT / "bis_reconstruction" / "configs" / "e31_config.json"

E31_LOCK_FILES: Tuple[str, ...] = (
    *E30_CORE_LOCK_FILES,
    "bis_reconstruction/core/e31_bsr_and_mixer.py",
    "bis_reconstruction/core/e31_pipeline.py",
)

E31_POLICIES: Tuple[str, ...] = (
    "EEG1_Raw_Fixed",
    "EEG2_Raw_Fixed",
    "E30D_B5_D2_CacheIsolated",
    "E31_ZeroBlend_ACD",
    "E31_Locked",
)

KEY_COMMON_STRATA: Tuple[str, ...] = (
    "D90_ALL",
    "D90_60_80",
    "DSQI15_ALL",
    "DS15_60_80",
    "LOW_DEV_SQI_15_75",
    "BSR_GENUINE",
    "INDUCTION_D90",
    "EMERGENCE_D90",
)


def _resolve_vital_dir() -> Path:
    for cand in (
        Path(r"\\172.21.133.95\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0\vital_files"),
        NAS_VITAL_DEFAULT,
    ):
        try:
            if cand.exists():
                return cand
        except OSError:
            continue
    return NAS_VITAL_DEFAULT


def compute_e31_sha256_map() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for rel in E31_LOCK_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing locked file: {p}")
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def verify_e30_and_e31_locks(require_e31_config: bool = True) -> None:
    _ = load_locked_e30d_config(verify_sha256=True)
    if require_e31_config:
        if not E31_CONFIG_PATH.exists():
            raise FileNotFoundError(f"Missing E31 config: {E31_CONFIG_PATH}; run --stage train658 first.")
        raw = json.loads(E31_CONFIG_PATH.read_text(encoding="utf-8"))
        cur = compute_e31_sha256_map()
        locked = raw.get("locked_code_sha256", {})
        mismatches = [k for k, v in locked.items() if cur.get(k) != v]
        if mismatches or len(locked) < len(E31_LOCK_FILES):
            raise RuntimeError(f"E31 SHA256 lock mismatch/incomplete: {mismatches}")


def build_locked_candidate_e31_cfg(*, zero_blend_only: bool = False) -> E31Config:
    if E31_CONFIG_PATH.exists() and not zero_blend_only:
        return E31Config.from_json(E31_CONFIG_PATH)
    sel = E31SelectionConfig(
        mode="primary_fallback",
        primary_channel=1,
        confirm_fail_epochs=2,
        confirm_soft_epochs=6,
        confirm_soft_cache_ready_epochs=16,
        recover_dwell_epochs=10,
        min_fallback_epochs=8,
        recover_require_normal_state=True,
        fallback_sqi_margin=14.0,
        backup_min_sqi=72.0,
        blank_on_unconfirmed_fp=False,
        enable_pair_offset_cal=(not zero_blend_only),
        pair_offset_tau_sec=180.0,
        pair_offset_max_abs_bis=6.0,
        pair_offset_max_diff_bis=15.0,
        enable_slew_rate_guard=(not zero_blend_only),
        slew_step_max=2.0,
        slew_recover_max=4.0,
        slew_gap_reset_epochs=5,
        slew_max_window_epochs=40,
    )
    bm = E31BSRAndMixerConfig()
    return E31Config.from_baseline_configs(
        cache_cfg=E30DCacheConfig(psd_cache_mode="clean_fifo", psd_bad_source="b5_failed"),
        bsr_mixer_cfg=bm,
        selection=sel,
    )


def _count_sw12_transitions(act: np.ndarray, seg: np.ndarray, mask: np.ndarray) -> int:
    same_prev = np.r_[False, (seg[1:] == seg[:-1]) & mask[1:] & mask[:-1]]
    prev_act = np.r_[act[0], act[:-1]]
    return int(np.sum(same_prev & (act != prev_act) & (act != 0) & (prev_act != 0)))


def _worker_chunk(args: Tuple[List[int], Path, bool]) -> Dict[str, Any]:
    cids, feat_dir, verify_locks = args
    cfg_d = load_locked_e30d_config(verify_sha256=verify_locks)
    cfg_31 = E31Config.from_json(E31_CONFIG_PATH) if E31_CONFIG_PATH.exists() else build_locked_candidate_e31_cfg(zero_blend_only=False)
    cfg_31_zb = E31Config(
        locked_v2_cfg=cfg_31.locked_v2_cfg,
        e28_cfg=cfg_31.e28_cfg,
        quality_cfg=cfg_31.quality_cfg,
        openbsr_e24_cfg=cfg_31.openbsr_e24_cfg,
        base_rule_cfg=cfg_31.base_rule_cfg,
        b5_sqi_cfg=cfg_31.b5_sqi_cfg,
        cache_cfg=cfg_31.cache_cfg,
        bsr_mixer_cfg=cfg_31.bsr_mixer_cfg,
        selection=E31SelectionConfig(
            **{**cfg_31.selection.__dict__, "enable_pair_offset_cal": False, "enable_slew_rate_guard": False}
        ),
    )

    acc_own = {p: {s: ExactStatAccum() for s in E30E_STRATA_ORDER} for p in E31_POLICIES}
    acc_com = {p: {s: ExactStatAccum() for s in KEY_COMMON_STRATA} for p in E31_POLICIES}
    case_dyn: Dict[int, Dict[str, Dict[str, Any]]] = {}
    case_mae_own: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]] = {}
    case_mae_com: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]] = {}
    jumps: Dict[str, Dict[str, Any]] = {
        p: {"j12": [], "j21": [], "stable_sum": 0.0, "stable_cnt": 0, "stable_gt5_cnt": 0, "stable_gt10_cnt": 0}
        for p in ("E30D_B5_D2_CacheIsolated", "E31_ZeroBlend_ACD", "E31_Locked")
    }
    lag_bias: Dict[str, Dict[str, List[float]]] = {p: {"ind_med": [], "emg_med": []} for p in E31_POLICIES}
    # Quantile/tail samples (exact max per policy & stratum, plus downsampled error arrays for fast exact percentile estimate)
    err_tails: Dict[str, Dict[str, Any]] = {
        p: {s: {"max": -1.0, "max_cid": 0, "samples": []} for s in ("D90_ALL", "DSQI15_ALL", "WARM_ALL")}
        for p in ("EEG1_Raw_Fixed", "E30D_B5_D2_CacheIsolated", "E31_Locked")
    }
    vital_probe_meta: List[Dict[str, Any]] = []

    for cid in cids:
        feats, ev = _load_case_dict(feat_dir, cid)
        out_d = infer_e30_from_eeg_dict(feats, cfg_d)
        out_31zb = infer_e31_from_eeg_dict(feats, cfg_31_zb)
        out_31 = infer_e31_from_eeg_dict(feats, cfg_31)

        bis1 = np.asarray(out_d["ch1"]["bis_raw"], dtype=np.float64)
        bis2 = np.asarray(out_d["ch2"]["bis_raw"], dtype=np.float64)
        p_out = {
            "EEG1_Raw_Fixed": (bis1, np.where(np.isfinite(bis1), np.int8(1), np.int8(0))),
            "EEG2_Raw_Fixed": (bis2, np.where(np.isfinite(bis2), np.int8(2), np.int8(0))),
            "E30D_B5_D2_CacheIsolated": (out_d["bis_out"], out_d["active_channel"]),
            "E31_ZeroBlend_ACD": (out_31zb["bis_out"], out_31zb["active_channel"]),
            "E31_Locked": (out_31["bis_out"], out_31["active_channel"]),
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

        ch1_d, ch2_d = out_d["ch1"], out_d["ch2"]
        u1 = np.asarray(ch1_d["valid"], dtype=bool) & (np.asarray(ch1_d["channel_state"], dtype=np.int8) != CH_STATE_FAILED) & np.isfinite(ch1_d["bis_raw"])
        u2 = np.asarray(ch2_d["valid"], dtype=bool) & (np.asarray(ch2_d["channel_state"], dtype=np.int8) != CH_STATE_FAILED) & np.isfinite(ch2_d["bis_raw"])
        n1 = np.asarray(ch1_d["channel_state"], dtype=np.int8) == CH_STATE_NORMAL
        n2 = np.asarray(ch2_d["channel_state"], dtype=np.int8) == CH_STATE_NORMAL

        p47_1 = np.asarray(feats["pow_47_63_db_ch1"], dtype=np.float64)
        hf_1 = np.asarray(feats["hf_47_63_frac_ch1"], dtype=np.float64)
        high_hf_1 = ds15_all & ((p47_1 > -10.0) | (hf_1 >= 0.15))
        disc_ch1_ok2 = warm & ds15_all & np.asarray(ch1_d["is_disconnected"], dtype=bool) & u2

        strata_masks = {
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
        for pname in E31_POLICIES:
            common_valid_all &= np.isfinite(p_out[pname][0])

        c_dyn, c_own, c_com = {}, {}, {}
        for pname in E31_POLICIES:
            pred, act = p_out[pname]
            p_dyn, p_own, p_com = {}, {}, {}
            for sname, smask in strata_masks.items():
                acc_own[pname][sname].update(pred, bis, cid_arr, smask)
                vm = smask & np.isfinite(pred) & fin_bis
                kv = int(np.sum(vm))
                p_own[sname] = (float(np.sum(np.abs(pred[vm] - bis[vm]))) if kv > 0 else 0.0, kv)
                dc = _count_ch2_episodes_and_switches(act, seg, smask, collect_ep_lens=(sname == "WARM_ALL"))
                dc["n_sw12"] = _count_sw12_transitions(act, seg, smask)
                p_dyn[sname] = dc
            for sname in KEY_COMMON_STRATA:
                cm = strata_masks[sname] & common_valid_all & fin_bis
                acc_com[pname][sname].update(pred, bis, cid_arr, cm)
                kc = int(np.sum(cm))
                p_com[sname] = (float(np.sum(np.abs(pred[cm] - bis[cm]))) if kc > 0 else 0.0, kc)
            c_dyn[pname], c_own[pname], c_com[pname] = p_dyn, p_own, p_com

            if pname in jumps:
                js = _compute_switch_jumps(pred, act, seg, seg_t >= WARMUP_SEC)
                jumps[pname]["j12"].extend(js["j12"])
                jumps[pname]["j21"].extend(js["j21"])
                jumps[pname]["stable_sum"] += js["stable_sum"]
                jumps[pname]["stable_cnt"] += js["stable_cnt"]
                jumps[pname]["stable_gt5_cnt"] += js["stable_gt5_cnt"]
                jumps[pname]["stable_gt10_cnt"] += js["stable_gt10_cnt"]

            if pname in err_tails:
                for ts in ("D90_ALL", "DSQI15_ALL", "WARM_ALL"):
                    vm = strata_masks[ts] & np.isfinite(pred) & fin_bis
                    if np.any(vm):
                        ae_v = np.abs(pred[vm] - bis[vm])
                        mx = float(np.max(ae_v))
                        if mx > err_tails[pname][ts]["max"]:
                            err_tails[pname][ts]["max"] = mx
                            err_tails[pname][ts]["max_cid"] = int(cid)
                        err_tails[pname][ts]["samples"].append(ae_v[::10].astype(np.float32))

            for sl, kl in (("INDUCTION_D90", "ind_med"), ("EMERGENCE_D90", "emg_med")):
                ml = strata_masks[sl] & np.isfinite(pred)
                if int(np.sum(ml)) >= 10:
                    lag_bias[pname][kl].append(float(np.median(pred[ml] - bis[ml])))

        case_dyn[int(cid)] = c_dyn
        case_mae_own[int(cid)] = c_own
        case_mae_com[int(cid)] = c_com

        # Collect 128Hz NAS window metadata
        clean_ok = np.isfinite(bis) & (dsqi >= 80.0) & (hf_1 < 0.15) & (feats["std_2s_ch1"] >= 1.5) & (feats["std_2s_ch1"] <= 60.0)
        best_db, best_win, clean_190 = 0.0, None, None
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
        if len(bis) >= 400:
            for s in range(20, len(bis) - 380, 40):
                if seg[s] != seg[s + 379] or seg_t[s] < 10.0:
                    continue
                if np.mean(clean_ok[s : s + 380]) >= 0.95:
                    clean_190 = (int(seg[s]), float(seg_t[s]))
                    break
        vital_probe_meta.append(
            {
                "caseid": int(cid),
                "best_shift": float(best_db),
                "shift_win": best_win,
                "clean_190": clean_190,
                "bsr_n": int(np.sum(fin_bis & sr_fin & (dsr >= 10.0) & (dsqi >= 30.0))),
                "shallow_frac": float(np.mean(d90_all & (bis >= 60.0) & (bis < 80.0))) if len(bis) else 0.0,
                "hf_bad_n": int(np.sum(high_hf_1)),
            }
        )

    for p in err_tails:
        for ts in err_tails[p]:
            lst = err_tails[p][ts]["samples"]
            err_tails[p][ts]["samples"] = np.concatenate(lst) if lst else np.empty(0, dtype=np.float32)

    return {
        "acc_own": acc_own,
        "acc_com": acc_com,
        "case_dyn": case_dyn,
        "case_mae_own": case_mae_own,
        "case_mae_com": case_mae_com,
        "jumps": jumps,
        "lag_bias": lag_bias,
        "err_tails": err_tails,
        "vital_probe_meta": vital_probe_meta,
    }


def run_cohort_e31(
    cohort_name: str,
    caseids: List[int],
    feat_dir: Path,
    subj_map: Dict[int, str],
    workers: int,
    verify_locks: bool,
) -> Dict[str, Any]:
    t0 = time.time()
    n_w = max(1, min(workers, len(caseids)))
    shards = [caseids[i::n_w] for i in range(n_w)]
    merged_own = {p: {s: ExactStatAccum() for s in E30E_STRATA_ORDER} for p in E31_POLICIES}
    merged_com = {p: {s: ExactStatAccum() for s in KEY_COMMON_STRATA} for p in E31_POLICIES}
    case_dyn: Dict[int, Any] = {}
    case_mae_own: Dict[int, Any] = {}
    case_mae_com: Dict[int, Any] = {}
    jumps_all = {p: {"j12": [], "j21": [], "stable_sum": 0.0, "stable_cnt": 0, "stable_gt5_cnt": 0, "stable_gt10_cnt": 0} for p in ("E30D_B5_D2_CacheIsolated", "E31_ZeroBlend_ACD", "E31_Locked")}
    lag_all = {p: {"ind_med": [], "emg_med": []} for p in E31_POLICIES}
    tail_merge = {p: {s: {"max": -1.0, "max_cid": 0, "samples": []} for s in ("D90_ALL", "DSQI15_ALL", "WARM_ALL")} for p in ("EEG1_Raw_Fixed", "E30D_B5_D2_CacheIsolated", "E31_Locked")}
    probe_meta: List[Dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=n_w) as ex:
        futs = [ex.submit(_worker_chunk, (sh, feat_dir, verify_locks and (idx == 0))) for idx, sh in enumerate(shards)]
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
            for p, td in res["err_tails"].items():
                for ts, val in td.items():
                    if val["max"] > tail_merge[p][ts]["max"]:
                        tail_merge[p][ts]["max"] = val["max"]
                        tail_merge[p][ts]["max_cid"] = val["max_cid"]
                    if len(val["samples"]):
                        tail_merge[p][ts]["samples"].append(val["samples"])
            probe_meta.extend(res["vital_probe_meta"])

    strata_summary = {p: {} for p in E31_POLICIES}
    common_summary = {p: {} for p in E31_POLICIES}
    dyn_summary = {p: {} for p in E31_POLICIES}
    patient_dist = {p: {} for p in E31_POLICIES}

    for pname in E31_POLICIES:
        for sname in E30E_STRATA_ORDER:
            s = merged_own[pname][sname].summarize()
            tot_ep = val_ep = ch1_ep = ch2_ep = inv_ep = sw_n = sw12_n = fb_n = 0
            ep_lens: List[int] = []
            for cid in caseids:
                d = case_dyn[int(cid)][pname][sname]
                tot_ep += d["n_mask"]; val_ep += d["n_valid"]; ch1_ep += d["n_ch1"]; ch2_ep += d["n_ch2"]
                inv_ep += d["n_inv"]; sw_n += d["n_sw"]; sw12_n += d["n_sw12"]; fb_n += d["n_to_ch2"]
                if d["ch2_ep_lens_ep"]:
                    ep_lens.extend(d["ch2_ep_lens_ep"])
            hrs = tot_ep / 7200.0 if tot_ep > 0 else 0.0
            s.update(
                {
                    "n_mask": int(tot_ep),
                    "n_valid": int(val_ep),
                    "n_inv": int(inv_ep),
                    "coverage_pct": float(val_ep / tot_ep * 100.0) if tot_ep > 0 else 0.0,
                    "ch1_pct": float(ch1_ep / tot_ep * 100.0) if tot_ep > 0 else 0.0,
                    "ch2_pct": float(ch2_ep / tot_ep * 100.0) if tot_ep > 0 else 0.0,
                    "inv_pct": float(inv_ep / tot_ep * 100.0) if tot_ep > 0 else 0.0,
                    "residual_pct": float(100.0 - (inv_ep / tot_ep * 100.0)) if tot_ep > 0 else 0.0,
                    "switches_per_hr": float(sw_n / hrs) if hrs > 0 else 0.0,
                    "sw12_per_hr": float(sw12_n / hrs) if hrs > 0 else 0.0,
                    "fallbacks_per_hr": float(fb_n / hrs) if hrs > 0 else 0.0,
                }
            )
            strata_summary[pname][sname] = s
            if sname in ("WARM_ALL", "BOTH_HEALTHY_B5", "CH1_UNUSABLE_CH2_OK_B5", "BOTH_UNUSABLE_B5"):
                dblock = {k: s[k] for k in ("n_mask", "n_valid", "n_inv", "coverage_pct", "ch1_pct", "ch2_pct", "inv_pct", "residual_pct", "switches_per_hr", "sw12_per_hr", "fallbacks_per_hr")}
                dblock["hours"] = float(hrs)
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
        for sname in KEY_COMMON_STRATA:
            common_summary[pname][sname] = merged_com[pname][sname].summarize()

    tail_summary = {p: {} for p in tail_merge}
    for p, td in tail_merge.items():
        for ts, val in td.items():
            arr = np.concatenate(val["samples"]) if val["samples"] else np.empty(0, dtype=np.float32)
            tail_summary[p][ts] = {
                "max_abs_err": float(val["max"]),
                "max_cid": int(val["max_cid"]),
                "p50": float(np.percentile(arr, 50)) if len(arr) else None,
                "p90": float(np.percentile(arr, 90)) if len(arr) else None,
                "p95": float(np.percentile(arr, 95)) if len(arr) else None,
                "p99": float(np.percentile(arr, 99)) if len(arr) else None,
                "p999": float(np.percentile(arr, 99.9)) if len(arr) else None,
            }

    boot_own, boot_com = {}, {}
    for label, cand, ref in (
        ("E31_vs_E30D", "E31_Locked", "E30D_B5_D2_CacheIsolated"),
        ("E31_vs_EEG1_Raw", "E31_Locked", "EEG1_Raw_Fixed"),
        ("E31_vs_EEG2_Raw", "E31_Locked", "EEG2_Raw_Fixed"),
        ("E31_vs_ZeroBlend", "E31_Locked", "E31_ZeroBlend_ACD"),
    ):
        boot_own[label], boot_com[label] = {}, {}
        for sname in KEY_COMMON_STRATA:
            pa = {int(c): case_mae_own[int(c)][cand][sname] for c in caseids}
            pb = {int(c): case_mae_own[int(c)][ref][sname] for c in caseids}
            boot_own[label][sname] = _subject_paired_bootstrap_delta(caseids, subj_map, pa, pb, n_boot=2000, seed=20261118)
            pac = {int(c): case_mae_com[int(c)][cand][sname] for c in caseids}
            pbc = {int(c): case_mae_com[int(c)][ref][sname] for c in caseids}
            boot_com[label][sname] = _subject_paired_bootstrap_delta(caseids, subj_map, pac, pbc, n_boot=2000, seed=20261118)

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
    raw_pats = {
        "D90_ALL_E31": [v[0] / v[1] for v in merged_own["E31_Locked"]["D90_ALL"].case_sums.values() if v[1] > 0],
        "D90_ALL_E30D": [v[0] / v[1] for v in merged_own["E30D_B5_D2_CacheIsolated"]["D90_ALL"].case_sums.values() if v[1] > 0],
        "DSQI15_ALL_E31": [v[0] / v[1] for v in merged_own["E31_Locked"]["DSQI15_ALL"].case_sums.values() if v[1] > 0],
    }

    print(f"[E31 {cohort_name}] Evaluated {len(caseids)} cases in {time.time() - t0:.1f}s")
    return {
        "cohort": cohort_name,
        "n_cases": len(caseids),
        "strata_summary": strata_summary,
        "common_valid_summary": common_summary,
        "dynamic_summary": dyn_summary,
        "patient_distribution": patient_dist,
        "raw_patient_maes": raw_pats,
        "epoch_tail_summary": tail_summary,
        "bootstrap_own_valid": boot_own,
        "bootstrap_common_valid": boot_com,
        "jumps_summary": jumps_summary,
        "lag_summary": lag_summary,
        "vital_probe_meta": probe_meta,
    }


def _eval_one_vital_e31(item: Dict[str, Any], feat_dir: Path, vital_dir: Path, verify_locks: bool) -> Dict[str, Any]:
    cid = int(item["caseid"])
    vp = vital_dir / f"{cid:04d}.vital"
    cfg_d = load_locked_e30d_config(verify_sha256=verify_locks)
    cfg_31 = E31Config.from_json(E31_CONFIG_PATH) if E31_CONFIG_PATH.exists() else build_locked_candidate_e31_cfg()

    vf = None
    for attempt in range(3):
        try:
            vf = vitaldb.VitalFile(str(vp), ["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
            break
        except OSError:
            time.sleep(0.6 * (attempt + 1))
    if vf is None:
        return {"caseid": cid, "error": "nas_open_failed"}

    trk1, trk2 = vf.find_track("BIS/EEG1_WAV"), vf.find_track("BIS/EEG2_WAV")
    if trk1 is None or trk2 is None:
        return {"caseid": cid, "error": "missing_eeg"}

    feats_raw = extract_eeg_only_feature_dict(trk1, trk2, float(vf.dtstart), case_id=cid, macro_gap_s=cfg_31.macro_gap_s)
    feats_raw_psd = dict(feats_raw)
    feats_raw_psd.update(build_dual_raw_psd_fields(trk1, trk2, float(vf.dtstart), macro_gap_s=cfg_31.macro_gap_s))
    feats_npz, ev_npz = _load_case_dict(feat_dir, cid)

    out_raw = infer_e31_from_eeg_dict(feats_raw_psd, cfg_31)
    out_npz = infer_e31_from_eeg_dict(feats_npz, cfg_31)

    cons: Dict[str, Any] = {"caseid": cid, "bucket": item.get("bucket", "train"), "aligned": len(out_raw["bis_out"]) == len(out_npz["bis_out"])}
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

    segments, _ = stitch_dual_eeg_segments(trk1, trk2, float(vf.dtstart), 128.0, cfg_31.macro_gap_s)
    seg_map = {int(s.seg_id): s for s in segments}
    inj_30s, inj_120s = [], []

    w190_info = item.get("clean_190") or item.get("shift_win")
    if w190_info and w190_info[0] in seg_map:
        sg = seg_map[int(w190_info[0])]
        i0 = max(0, int(round(float(w190_info[1]) * FS_HZ)))
        if i0 + int(190 * FS_HZ) <= len(sg.eeg1):
            e1 = np.asarray(sg.eeg1[i0 : i0 + int(190 * FS_HZ)], dtype=np.float64)
            e2 = np.asarray(sg.eeg2[i0 : i0 + int(190 * FS_HZ)], dtype=np.float64)
            t1_c, t2_c = _SimpleTrack(e1, 0.0), _SimpleTrack(e2, 0.0)
            fc = extract_eeg_only_feature_dict(t1_c, t2_c, 0.0, cid, cfg_31.macro_gap_s)
            fc.update(build_dual_raw_psd_fields(t1_c, t2_c, 0.0, cfg_31.macro_gap_s))
            ref_d = infer_e30_from_eeg_dict(fc, cfg_d)["ch1"]["bis_raw"]
            ref_31 = infer_e31_from_eeg_dict(fc, cfg_31)["ch1"]["bis_raw"]
            t_pc = fc["t_pc"]

            for ft in ("F1_Flatline_Disconnect", "F4_ADC_Saturation", "F5_Electrocautery_HF", "F7_Periodic_Pulse"):
                w1 = _inject_fault_waveform(e1, ft, 90.0, 120.0, seed=70000 + cid * 10)
                t1_f = _SimpleTrack(w1, 0.0)
                ff = extract_eeg_only_feature_dict(t1_f, t2_c, 0.0, cid, cfg_31.macro_gap_s)
                ff.update(build_dual_raw_psd_fields(t1_f, t2_c, 0.0, cfg_31.macro_gap_s))
                od = infer_e30_from_eeg_dict(ff, cfg_d)
                o31 = infer_e31_from_eeg_dict(ff, cfg_31)
                inj_30s.append(
                    {
                        "caseid": cid,
                        "fault": ft,
                        "e30d": _eval_recovery_metrics_128hz(od["bis_out"], od["active_channel"], ref_d, t_pc, 90.0, 120.0),
                        "e31": _eval_recovery_metrics_128hz(o31["bis_out"], o31["active_channel"], ref_31, t_pc, 90.0, 120.0),
                    }
                )

            w1_d = _inject_fault_waveform(e1, "F1_Flatline_Disconnect", 90.0, 120.0, seed=70000 + cid * 10)
            w2_d = _inject_fault_waveform(e2, "F1_Flatline_Disconnect", 90.0, 120.0, seed=70000 + cid * 10 + 1)
            tf1_d, tf2_d = _SimpleTrack(w1_d, 0.0), _SimpleTrack(w2_d, 0.0)
            ff_d = extract_eeg_only_feature_dict(tf1_d, tf2_d, 0.0, cid, cfg_31.macro_gap_s)
            ff_d.update(build_dual_raw_psd_fields(tf1_d, tf2_d, 0.0, cfg_31.macro_gap_s))
            o31_s2 = infer_e31_from_eeg_dict(ff_d, cfg_31)
            core = (t_pc >= 93.0) & (t_pc <= 117.0)
            inj_30s.append(
                {
                    "caseid": cid,
                    "fault": "S2_DualOutage",
                    "core_ep": int(np.sum(core)),
                    "residual_ep": int(np.sum(np.isfinite(o31_s2["bis_out"][core]))),
                    "e31": _eval_recovery_metrics_128hz(o31_s2["bis_out"], o31_s2["active_channel"], ref_31, t_pc, 90.0, 120.0),
                }
            )

    sw_info = item.get("shift_win")
    if sw_info and sw_info[0] in seg_map:
        sg = seg_map[int(sw_info[0])]
        i0 = max(0, int(round(float(sw_info[1]) * FS_HZ)))
        if i0 + int(340 * FS_HZ) <= len(sg.eeg1):
            e1s = np.asarray(sg.eeg1[i0 : i0 + int(340 * FS_HZ)], dtype=np.float64)
            e2s = np.asarray(sg.eeg2[i0 : i0 + int(340 * FS_HZ)], dtype=np.float64)
            t1_s, t2_s = _SimpleTrack(e1s, 0.0), _SimpleTrack(e2s, 0.0)
            fc = extract_eeg_only_feature_dict(t1_s, t2_s, 0.0, cid, cfg_31.macro_gap_s)
            fc.update(build_dual_raw_psd_fields(t1_s, t2_s, 0.0, cfg_31.macro_gap_s))
            ref_d = infer_e30_from_eeg_dict(fc, cfg_d)["ch1"]["bis_raw"]
            ref_31 = infer_e31_from_eeg_dict(fc, cfg_31)["ch1"]["bis_raw"]
            t_pc = fc["t_pc"]
            for ft in ("F1_Flatline_Disconnect", "F5_Electrocautery_HF"):
                w1 = _inject_fault_waveform(e1s, ft, 100.0, 220.0, seed=80000 + cid * 10)
                t1_f = _SimpleTrack(w1, 0.0)
                ff = extract_eeg_only_feature_dict(t1_f, t2_s, 0.0, cid, cfg_31.macro_gap_s)
                ff.update(build_dual_raw_psd_fields(t1_f, t2_s, 0.0, cfg_31.macro_gap_s))
                od = infer_e30_from_eeg_dict(ff, cfg_d)
                o31 = infer_e31_from_eeg_dict(ff, cfg_31)
                inj_120s.append(
                    {
                        "caseid": cid,
                        "shift": float(item["best_shift"]),
                        "fault": ft,
                        "e30d": _eval_recovery_metrics_128hz(od["bis_out"], od["active_channel"], ref_d, t_pc, 100.0, 220.0),
                        "e31": _eval_recovery_metrics_128hz(o31["bis_out"], o31["active_channel"], ref_31, t_pc, 100.0, 220.0),
                    }
                )
    return {"caseid": cid, "cons": cons, "inj_30s": inj_30s, "inj_120s": inj_120s}


def run_nas_128hz_e31(
    probe_meta: List[Dict[str, Any]],
    feat_dir: Path,
    vital_dir: Path,
    n_cases: int,
    verify_locks: bool,
) -> Dict[str, Any]:
    t0 = time.time()
    chosen = _select_unseen_nas_cases(probe_meta, vital_dir, n_total=n_cases)
    outs: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_eval_one_vital_e31, it, feat_dir, vital_dir, verify_locks) for it in chosen]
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
        j21_d = [r["e30d"]["jump_2to1_max"] for r in sub if r["e30d"]["jump_2to1_max"] is not None]
        j21_31 = [r["e31"]["jump_2to1_max"] for r in sub if r["e31"]["jump_2to1_max"] is not None]
        inj30_summary[ft] = {
            "n": len(sub),
            "e30d_rec30_mae": float(np.nanmean([r["e30d"]["rec30_mae"] for r in sub])),
            "e31_rec30_mae": float(np.nanmean([r["e31"]["rec30_mae"] for r in sub])),
            "e31_rec10_mae": float(np.nanmean([r["e31"]["rec10_mae"] for r in sub])),
            "e31_flt_cov_pct": float(np.mean([r["e31"]["flt_cov_pct"] for r in sub])),
            "e31_rec30_cov_pct": float(np.mean([r["e31"]["rec30_cov_pct"] for r in sub])),
            "e30d_j21_p95": float(np.percentile(j21_d, 95)) if j21_d else None,
            "e31_j21_p95": float(np.percentile(j21_31, 95)) if j21_31 else None,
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
            "post_rec30_mae": float(np.nanmean([r["e31"]["rec30_mae"] for r in s2_sub])),
        }
    inj120_all = [r for o in outs for r in o.get("inj_120s", [])]
    inj120_summary = {}
    for ft in ("F1_Flatline_Disconnect", "F5_Electrocautery_HF"):
        sub = [r for r in inj120_all if r["fault"] == ft]
        if sub:
            j21_31 = [r["e31"]["jump_2to1_max"] for r in sub if r["e31"]["jump_2to1_max"] is not None]
            inj120_summary[ft] = {
                "n": len(sub),
                "mean_abs_shift": float(np.mean([abs(r["shift"]) for r in sub])),
                "e30d_rec30_mae": float(np.nanmean([r["e30d"]["rec30_mae"] for r in sub])),
                "e31_rec30_mae": float(np.nanmean([r["e31"]["rec30_mae"] for r in sub])),
                "e31_j21_p95": float(np.percentile(j21_31, 95)) if j21_31 else None,
            }
    print(f"[E31 NAS 128Hz Check] {len(aligned)} cases done in {time.time() - t0:.1f}s")
    return {
        "chosen_caseids": [int(c["caseid"]) for c in chosen],
        "raw_vs_npz": cons_summary,
        "inj_30s": inj30_summary,
        "inj_120s_shift": inj120_summary,
    }


def evaluate_e31_gates(val_res: Dict[str, Any], nas_res: Dict[str, Any], train_res: Dict[str, Any]) -> Dict[str, Any]:
    s31_v = val_res["strata_summary"]["E31_Locked"]
    sd_v = val_res["strata_summary"]["E30D_B5_D2_CacheIsolated"]
    s1_v = val_res["strata_summary"]["EEG1_Raw_Fixed"]
    s31_t = train_res["strata_summary"]["E31_Locked"]
    j31 = val_res["jumps_summary"]["E31_Locked"]

    sw12_hr = float(val_res["dynamic_summary"]["E31_Locked"]["WARM_ALL"]["sw12_per_hr"])
    j12_p95 = float(j31["jump_1to2"]["p95"] or 0.0)
    j21_p95 = float(j31["jump_2to1"]["p95"] or 0.0)
    dual_inv = float(val_res["dynamic_summary"]["E31_Locked"]["BOTH_UNUSABLE_B5"]["inv_pct"])
    f1_rec = float(nas_res["inj_30s"]["F1_Flatline_Disconnect"]["e31_rec30_mae"])
    f5_rec = float(nas_res["inj_30s"]["F5_Electrocautery_HF"]["e31_rec30_mae"])

    checks = {
        "gate_1_d90_all_beat_e30d": {
            "train_e31": float(s31_t["D90_ALL"]["mae"]),
            "val_e31": float(s31_v["D90_ALL"]["mae"]),
            "val_e30d": float(sd_v["D90_ALL"]["mae"]),
            "val_eeg1": float(s1_v["D90_ALL"]["mae"]),
            "passed": bool(s31_v["D90_ALL"]["mae"] <= sd_v["D90_ALL"]["mae"] and s31_v["D90_ALL"]["mae"] <= s1_v["D90_ALL"]["mae"] + 0.02),
        },
        "gate_2_shallow_val_recovered": {
            "val_e31_d90_60_80": float(s31_v["D90_60_80"]["mae"]),
            "val_e30d_d90_60_80": float(sd_v["D90_60_80"]["mae"]),
            "val_eeg1_d90_60_80": float(s1_v["D90_60_80"]["mae"]),
            "passed": bool(s31_v["D90_60_80"]["mae"] <= min(4.56, s1_v["D90_60_80"]["mae"])),
        },
        "gate_3_ds15_and_lowsqi_improved": {
            "val_e31_ds15": float(s31_v["DSQI15_ALL"]["mae"]),
            "val_e30d_ds15": float(sd_v["DSQI15_ALL"]["mae"]),
            "val_e31_lowsqi": float(s31_v["LOW_DEV_SQI_15_75"]["mae"]),
            "val_e30d_lowsqi": float(sd_v["LOW_DEV_SQI_15_75"]["mae"]),
            "passed": bool(s31_v["DSQI15_ALL"]["mae"] < sd_v["DSQI15_ALL"]["mae"] and s31_v["LOW_DEV_SQI_15_75"]["mae"] < sd_v["LOW_DEV_SQI_15_75"]["mae"]),
        },
        "gate_4_sw12_rate_le_14": {
            "val_sw12_per_hr": sw12_hr,
            "val_e30d_sw12_per_hr": float(val_res["dynamic_summary"]["E30D_B5_D2_CacheIsolated"]["WARM_ALL"]["sw12_per_hr"]),
            "passed": bool(sw12_hr <= 14.0),
        },
        "gate_5_jump_p95_le_6": {
            "val_j12_p95": j12_p95,
            "val_j21_p95": j21_p95,
            "passed": bool(j12_p95 <= 6.0 and j21_p95 <= 6.0),
        },
        "gate_6_p0_100pct_stop": {
            "val_dual_invalid_pct": dual_inv,
            "s2_vital_invalid_pct": float(nas_res["inj_30s"]["S2_DualOutage"]["invalid_pct"]),
            "passed": bool(abs(dual_inv - 100.0) < 1e-6 and abs(nas_res["inj_30s"]["S2_DualOutage"]["invalid_pct"] - 100.0) < 1e-6),
        },
        "gate_7_128hz_fault_recovery": {
            "f1_e31_rec30": f1_rec,
            "f1_e30d_rec30": float(nas_res["inj_30s"]["F1_Flatline_Disconnect"]["e30d_rec30_mae"]),
            "f5_e31_rec30": f5_rec,
            "f5_e30d_rec30": float(nas_res["inj_30s"]["F5_Electrocautery_HF"]["e30d_rec30_mae"]),
            "passed": bool(f1_rec <= 3.50 and f5_rec <= 3.50),
        },
    }
    return {"gate_passed": all(v["passed"] for v in checks.values()), "checks": checks}


def _plot_e31_summary(tr_res: Dict[str, Any], val_res: Dict[str, Any], bl_res: Optional[Dict[str, Any]], nas_bl: Optional[Dict[str, Any]], fig_path: Path) -> None:
    setup_mpl()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    ref_coh = bl_res if bl_res is not None else val_res
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), constrained_layout=True)

    # Panel A: E30-D vs E31_ZeroBlend vs E31_Locked across key strata
    ax = axes[0]
    keys = ["D90_ALL", "D90_60_80", "DSQI15_ALL", "BSR_GENUINE", "LOW_DEV_SQI_15_75", "WARM_ALL"]
    lbls = ["D90 All", "D90 Shallow", "DSQI>=15", "BSR Gen", "Low SQI", "Warm All"]
    x = np.arange(len(keys))
    w = 0.25
    for idx_p, (pname, plbl, col) in enumerate((
        ("E30D_B5_D2_CacheIsolated", "E30-D Locked", "#64748b"),
        ("E31_ZeroBlend_ACD", "E31 ZeroBlend (ACD)", "#f59e0b"),
        ("E31_Locked", "E31 Locked (ABCD)", "#059669"),
    )):
        vals = [ref_coh["strata_summary"][pname][k]["mae"] for k in keys]
        bars = ax.bar(x + (idx_p - 1) * w, vals, w, color=col, alpha=0.92, label=plbl)
        if idx_p == 2:
            for r, v in zip(bars, vals):
                ax.text(r.get_x() + r.get_width() / 2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=20, ha="right")
    ax.set_ylabel("MAE vs Commercial BIS")
    ax.set_title(f"A. E30-D vs E31 ({ref_coh['cohort']})")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel B: Switch Rate & P95 Jump Improvement
    ax = axes[1]
    cats = ["1<->2 Switches/h", "1->2 Jump P95", "2->1 Jump P95"]
    e30_vals = [
        ref_coh["dynamic_summary"]["E30D_B5_D2_CacheIsolated"]["WARM_ALL"]["sw12_per_hr"],
        ref_coh["jumps_summary"]["E30D_B5_D2_CacheIsolated"]["jump_1to2"]["p95"],
        ref_coh["jumps_summary"]["E30D_B5_D2_CacheIsolated"]["jump_2to1"]["p95"],
    ]
    e31_vals = [
        ref_coh["dynamic_summary"]["E31_Locked"]["WARM_ALL"]["sw12_per_hr"],
        ref_coh["jumps_summary"]["E31_Locked"]["jump_1to2"]["p95"],
        ref_coh["jumps_summary"]["E31_Locked"]["jump_2to1"]["p95"],
    ]
    xb = np.arange(len(cats))
    b1 = ax.bar(xb - 0.18, e30_vals, 0.36, color="#64748b", label="E30-D Locked")
    b2 = ax.bar(xb + 0.18, e31_vals, 0.36, color="#0284c7", label="E31 Locked")
    for r, v in zip(b1, e30_vals):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    for r, v in zip(b2, e31_vals):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#0369a1")
    ax.set_xticks(xb)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Rate (/hr) or BIS Step (P95)")
    ax.set_title("B. Switching Chatter & Transient Jump Reduction")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: Paired Delta (E31 vs E30-D, Common Valid 95% Bootstrap CI)
    ax = axes[2]
    s_boot = ["D90_ALL", "D90_60_80", "DSQI15_ALL", "LOW_DEV_SQI_15_75", "BSR_GENUINE"]
    s_lbls = ["D90 All", "D90 Shallow", "DSQI>=15", "Low SQI", "BSR Gen"]
    y = np.arange(len(s_boot))
    d_vals = [ref_coh["bootstrap_common_valid"]["E31_vs_E30D"][k]["delta"] for k in s_boot]
    lo_e = [d_vals[i] - ref_coh["bootstrap_common_valid"]["E31_vs_E30D"][s_boot[i]]["ci95_lo"] for i in range(len(s_boot))]
    hi_e = [ref_coh["bootstrap_common_valid"]["E31_vs_E30D"][s_boot[i]]["ci95_hi"] - d_vals[i] for i in range(len(s_boot))]
    ax.errorbar(d_vals, y, xerr=[lo_e, hi_e], fmt="o", color="#059669", capsize=4, lw=2.0, ms=6.5, label="E31 - E30D (95% CI)")
    ax.axvline(0.0, color="#111827", ls="--", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(s_lbls)
    ax.invert_yaxis()
    ax.set_xlabel("Common-Valid MAE Delta (Negative = E31 Better)")
    ax.set_title(f"C. Paired Bootstrap Gain ({ref_coh['cohort']})")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8)

    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["train658", "val141", "blind300"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    OUT_DIR_E31.mkdir(parents=True, exist_ok=True)
    manifest_v1 = json.loads((CACHE_V1_DEFAULT / "manifest.json").read_text(encoding="utf-8"))
    clin_csv = resolve_nas_path("clinical_data.csv")
    if not clin_csv.exists():
        clin_csv = NAS_CLINICAL_DEFAULT
    subj_map = load_subject_map(clin_csv) if clin_csv.exists() else {}
    vital_dir = _resolve_vital_dir()

    if args.stage == "train658":
        # Strictly verify E30 locks unbroken before calibrating & locking E31
        verify_e30_and_e31_locks(require_e31_config=False)
        cfg_31 = build_locked_candidate_e31_cfg(zero_blend_only=False)
        sha_map = compute_e31_sha256_map()
        # Temporarily write initial config so worker pool loads identical params cleanly
        save_json_clean(E31_CONFIG_PATH, export_e31_config_dict(cfg_31, status="calibrating_train658", policy_name="E31_Locked", sha256_map=sha_map))

        train_ids = [int(x) for x in manifest_v1["splits"]["train"]]
        tr_res = run_cohort_e31("Train_658", train_ids, CACHE_V1_DEFAULT / "features", subj_map, args.workers, verify_locks=True)
        nas_tr = run_nas_128hz_e31(tr_res["vital_probe_meta"], CACHE_V1_DEFAULT / "features", vital_dir, n_cases=12, verify_locks=True)

        tr_clean = {k: v for k, v in tr_res.items() if k != "vital_probe_meta"}
        s31 = tr_res["strata_summary"]["E31_Locked"]
        highlights = {
            "d90_all_mae": float(s31["D90_ALL"]["mae"]),
            "d90_60_80_mae": float(s31["D90_60_80"]["mae"]),
            "dsqi15_all_mae": float(s31["DSQI15_ALL"]["mae"]),
            "low_sqi_mae": float(s31["LOW_DEV_SQI_15_75"]["mae"]),
            "bsr_genuine_mae": float(s31["BSR_GENUINE"]["mae"]),
            "sw12_per_hr": float(tr_res["dynamic_summary"]["E31_Locked"]["WARM_ALL"]["sw12_per_hr"]),
            "j12_p95": float(tr_res["jumps_summary"]["E31_Locked"]["jump_1to2"]["p95"]),
            "j21_p95": float(tr_res["jumps_summary"]["E31_Locked"]["jump_2to1"]["p95"]),
            "both_unusable_inv_pct": float(tr_res["dynamic_summary"]["E31_Locked"]["BOTH_UNUSABLE_B5"]["inv_pct"]),
            "f5_rec30_mae": float(nas_tr["inj_30s"]["F5_Electrocautery_HF"]["e31_rec30_mae"]),
            "f1_rec30_mae": float(nas_tr["inj_30s"]["F1_Flatline_Disconnect"]["e31_rec30_mae"]),
        }
        save_json_clean(
            E31_CONFIG_PATH,
            export_e31_config_dict(cfg_31, status="locked_for_val141_and_blind300_regression", policy_name="E31_Locked", sha256_map=sha_map, train_highlights=highlights),
        )
        save_json_clean(OUT_DIR_E31 / "e31_train658_results.json", {"stage": "E31_Train658", "locked_sha256": sha_map, "train658": tr_clean, "nas_128hz_check": nas_tr})
        print(f"[E31 Train658 Locked] Config saved & locked at {E31_CONFIG_PATH}")
        return

    verify_e30_and_e31_locks(require_e31_config=True)
    tr_prev = json.loads((OUT_DIR_E31 / "e31_train658_results.json").read_text(encoding="utf-8"))["train658"]

    if args.stage == "val141":
        val_ids = [int(x) for x in manifest_v1["splits"]["validation"]]
        val_res = run_cohort_e31("Validation_141", val_ids, CACHE_V1_DEFAULT / "features", subj_map, args.workers, verify_locks=True)
        nas_val = run_nas_128hz_e31(val_res["vital_probe_meta"], CACHE_V1_DEFAULT / "features", vital_dir, n_cases=12, verify_locks=True)
        gates = evaluate_e31_gates(val_res, nas_val, tr_prev)
        val_clean = {k: v for k, v in val_res.items() if k != "vital_probe_meta"}
        out_p = OUT_DIR_E31 / "e31_val141_results.json"
        save_json_clean(out_p, {"stage": "E31_Validation141", "locked_sha256": compute_e31_sha256_map(), "val141": val_clean, "nas_128hz_check": nas_val, "gates": gates})
        _plot_e31_summary(tr_prev, val_res, None, nas_val, OUT_DIR_E31 / "figures" / "e31_val141_summary.png")
        print(f"[E31 Val141] gate_passed={gates['gate_passed']} | Saved {out_p}")
        for gk, gv in gates["checks"].items():
            print(f"  {gk:32s}: passed={gv['passed']} | {gv}")
        return

    if args.stage == "blind300":
        val_p = OUT_DIR_E31 / "e31_val141_results.json"
        if not val_p.exists():
            raise RuntimeError("Missing e31_val141_results.json; run --stage val141 first.")
        val_prev = json.loads(val_p.read_text(encoding="utf-8"))["val141"]
        manifest_bl = json.loads((BLIND_CACHE_DEFAULT / "manifest.json").read_text(encoding="utf-8"))
        blind_ids = [int(x) for x in manifest_bl["splits"]["e20_blind"]]
        bl_res = run_cohort_e31("Blind_300_ReadOnly", blind_ids, BLIND_CACHE_DEFAULT / "features", subj_map, args.workers, verify_locks=True)
        nas_bl = run_nas_128hz_e31(bl_res["vital_probe_meta"], BLIND_CACHE_DEFAULT / "features", vital_dir, n_cases=16, verify_locks=True)
        bl_clean = {k: v for k, v in bl_res.items() if k != "vital_probe_meta"}
        out_p = OUT_DIR_E31 / "e31_blind300_regression.json"
        save_json_clean(out_p, {"stage": "E31_Blind300_ReadOnly_Regression", "locked_sha256": compute_e31_sha256_map(), "blind300": bl_clean, "nas_128hz_check": nas_bl})
        _plot_e31_summary(tr_prev, val_prev, bl_res, nas_bl, OUT_DIR_E31 / "figures" / "e31_blind300_comparison.png")
        print(f"[E31 Blind300 Anti-Regression Complete] Saved {out_p}")


if __name__ == "__main__":
    main()
