"""E32 Calibration, Validation 141 Gate Audit, Blind 300 Benchmark, and Fresh Holdout 300 Verification.

Strict Data-Isolation Governance:
  1. ``--stage train658`` benchmarks & locks ``bis_reconstruction/configs/e32_config.json``
     strictly on Train 658 (+ 12 Train NAS 128 Hz .vital streams). Neither Validation 141,
     Blind 300, nor Holdout 300 is touched during calibration.
  2. ``--stage val141`` loads locked ``e32_config.json``, verifies E30 (12 files), E31 (2 files),
     and E32 (1 file) SHA256 locks, and evaluates Validation 141 (+ 12 unseen Val 128 Hz .vital).
  3. ``--stage blind300`` verifies SHA256 locks and runs read-only comparison on E20 Blind 300
     against E30-D and E31 (+ 16 Blind 128 Hz .vital).
  4. ``--stage extract_holdout300`` samples N=300 completely unseen unique subjects from read-only
     NAS VitalDB files with ZERO overlap against ALL seen subjects (Train 658 + Val 141 +
     E20 Blind 300 + Legacy/Excluded) into ``LOCAL_CACHE/vista_reconstruct_v1_e32_holdout300``.
  5. ``--stage holdout300`` verifies unbroken SHA256 locks and executes ONE-SHOT locked
     generalization evaluation on the fresh 300-subject Holdout cohort (+ 16 Holdout 128 Hz .vital).
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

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
from bis_reconstruction.core.e30d_cache import build_dual_raw_psd_fields  # noqa: E402
from bis_reconstruction.core.e31_pipeline import E31Config, infer_e31_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.e32_pipeline import (  # noqa: E402
    E32Config,
    export_e32_config_dict,
    infer_e32_from_eeg_dict,
)
from bis_reconstruction.core.eval_helpers import load_subject_map, save_json_clean, setup_mpl  # noqa: E402
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict  # noqa: E402
from bis_reconstruction.core.ingest_timebase import load_sha256_map, stitch_dual_eeg_segments  # noqa: E402
from bis_reconstruction.core.output_timing import causal_shift_epochs  # noqa: E402
from bis_reconstruction.core.spectral_features import FEATURE_COLS, FLAG_BITS, SCHEMA_VERSION  # noqa: E402
from bis_reconstruction.experiments.e20_final_blind import _gather_forbidden_subjects  # noqa: E402
from bis_reconstruction.experiments.e30b_sqi_audit import FS_HZ, NAS_CLINICAL_DEFAULT, _SimpleTrack, _inject_fault_waveform  # noqa: E402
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
    E30E_STRATA_ORDER,
    _select_unseen_nas_cases,
    _summarize_patient_dist,
    load_locked_e30d_config,
    resolve_nas_path,
)
from bis_reconstruction.experiments.e31_calibration_and_audit import (  # noqa: E402
    E31_CONFIG_PATH,
    _count_sw12_transitions,
    _resolve_vital_dir,
)
from bis_reconstruction.experiments.unified_extract import process_one_case  # noqa: E402

OUT_DIR_E32 = ROOT / "bis_reconstruction" / "reports" / "e32"
E32_CONFIG_PATH = ROOT / "bis_reconstruction" / "configs" / "e32_config.json"
HOLDOUT_CACHE_DEFAULT = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1_e32_holdout300"

E32_LOCK_FILES: Tuple[str, ...] = (
    *E30_CORE_LOCK_FILES,
    "bis_reconstruction/core/e31_bsr_and_mixer.py",
    "bis_reconstruction/core/e31_pipeline.py",
    "bis_reconstruction/core/e32_pipeline.py",
)

E32_POLICIES: Tuple[str, ...] = (
    "EEG1_Base_E30D",
    "EEG2_Base_E30D",
    "E32_Ch1_Only",
    "E30D_B5_D2_CacheIsolated",
    "E31_Locked",
    "E32_Locked",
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


def compute_e32_sha256_map() -> Dict[str, str]:
    out = {}
    for rel in E32_LOCK_FILES:
        h = hashlib.sha256()
        h.update((ROOT / rel).read_bytes())
        out[rel] = h.hexdigest()
    return out


def verify_e32_locks(require_e32_config: bool = True) -> None:
    load_locked_e30d_config(verify_sha256=True)
    if not E32_CONFIG_PATH.exists():
        if require_e32_config:
            raise RuntimeError(f"Missing locked E32 config at {E32_CONFIG_PATH}")
        return
    raw = json.loads(E32_CONFIG_PATH.read_text(encoding="utf-8"))
    locked = raw.get("locked_code_sha256") or {}
    cur = compute_e32_sha256_map()
    mismatches = [k for k, v in locked.items() if cur.get(k) != v]
    if mismatches:
        raise RuntimeError(f"Locked E32 code SHA256 mismatch on: {mismatches}")


def _gather_all_seen_for_e32(subject_map: Dict[int, str]) -> Tuple[Set[int], Set[str]]:
    seen_cids, forbidden_subs = _gather_forbidden_subjects(subject_map)
    if BLIND_CACHE_DEFAULT.exists():
        bl_man = BLIND_CACHE_DEFAULT / "manifest.json"
        if bl_man.exists():
            m_bl = json.loads(bl_man.read_text(encoding="utf-8"))
            for lst in m_bl.get("splits", {}).values():
                seen_cids.update(int(x) for x in lst)
    forbidden_subs = {subject_map[c] for c in seen_cids if c in subject_map}
    return seen_cids, forbidden_subs


def extract_fresh_holdout300(
    target_cases: int = 300,
    seed: int = 20261118,
    workers: int = 8,
    holdout_cache: Path = HOLDOUT_CACHE_DEFAULT,
) -> Dict[str, Any]:
    vital_dir = _resolve_vital_dir()
    nas_root = vital_dir.parent
    clin_csv = resolve_nas_path("clinical_data.csv")
    if not clin_csv.exists():
        clin_csv = NAS_CLINICAL_DEFAULT
    subject_map = load_subject_map(clin_csv)
    sha_map = load_sha256_map(nas_root)
    seen_cids, forbidden_subs = _gather_all_seen_for_e32(subject_map)

    man_path = holdout_cache / "manifest.json"
    ready_path = holdout_cache / "READY.json"
    if ready_path.exists() and man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        cids = [int(x) for x in man.get("splits", {}).get("e32_holdout", [])]
        if len(cids) == target_cases:
            subs = {subject_map[c] for c in cids if c in subject_map}
            assert len(set(cids) & seen_cids) == 0, "Holdout case overlap with seen cohorts!"
            assert len(subs & forbidden_subs) == 0, "Holdout subject overlap with seen cohorts!"
            print(f"[E32 Holdout] Cache already complete & verified disjoint ({len(cids)} cases, {len(subs)} subjects).", flush=True)
            return man

    untouched_by_sub: Dict[str, List[int]] = {}
    for rel in sha_map:
        if not (rel.startswith("vital_files/") and rel.endswith(".vital")):
            continue
        cid = int(Path(rel).stem)
        if cid in seen_cids or cid not in subject_map:
            continue
        sid = subject_map[cid]
        if sid in forbidden_subs:
            continue
        untouched_by_sub.setdefault(sid, []).append(cid)

    sub_list = sorted(untouched_by_sub.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sub_list))
    candidates: List[int] = []
    for idx in perm:
        cids_s = sorted(untouched_by_sub[sub_list[idx]])
        candidates.append(int(cids_s[rng.integers(0, len(cids_s))]))

    feat_dir = holdout_cache / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    audit_path = holdout_cache / "e32_extract_audit.jsonl"

    t0 = time.perf_counter()
    ok_results: List[Dict[str, Any]] = []
    all_audit: List[Dict[str, Any]] = []
    cand_iter = iter(enumerate(candidates))
    max_in_flight = max(workers + 2, 10)

    with ProcessPoolExecutor(max_workers=workers) as pool, audit_path.open("w", encoding="utf-8") as logf:
        in_flight: Dict[Any, Tuple[int, int]] = {}
        exhausted = False

        def _submit_next() -> bool:
            nonlocal exhausted
            try:
                order_idx, cid = next(cand_iter)
            except StopIteration:
                exhausted = True
                return False
            rel = f"vital_files/{cid:04d}.vital"
            vpath = nas_root / "vital_files" / f"{cid:04d}.vital"
            opath = feat_dir / f"{cid:04d}.npz"
            fut = pool.submit(process_one_case, (cid, "e32_holdout", str(vpath), sha_map[rel], str(opath), False))
            in_flight[fut] = (order_idx, cid)
            return True

        while len(in_flight) < max_in_flight and _submit_next():
            pass

        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                order_idx, cid = in_flight.pop(fut)
                r = fut.result()
                r["order_idx"] = order_idx
                r["subjectid"] = subject_map[cid]
                all_audit.append(r)
                logf.write(json.dumps(r) + "\n")
                if r.get("status") in ("ok", "cached"):
                    ok_results.append(r)
                    if len(ok_results) % 25 == 0 or len(ok_results) == target_cases:
                        el = time.perf_counter() - t0
                        print(f"[E32 Holdout Extract {len(ok_results)}/{target_cases}] scanned={len(all_audit)} elapsed={el:.1f}s last={cid:04d}", flush=True)
            while len(ok_results) < target_cases and len(in_flight) < max_in_flight and not exhausted:
                if not _submit_next():
                    break

    ok_results.sort(key=lambda x: x["order_idx"])
    assert len(ok_results) >= target_cases, f"Only found {len(ok_results)} untouched cases (< {target_cases})!"
    selected = ok_results[:target_cases]
    for extra in ok_results[target_cases:]:
        ep = feat_dir / f"{int(extra['caseid']):04d}.npz"
        if ep.exists():
            ep.unlink()

    sel_cids = [int(r["caseid"]) for r in selected]
    sel_subs = {subject_map[c] for c in sel_cids}
    assert len(sel_subs) == target_cases
    assert len(set(sel_cids) & seen_cids) == 0, "CASE OVERLAP DETECTED!"
    assert len(sel_subs & forbidden_subs) == 0, "SUBJECT OVERLAP DETECTED!"

    man = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nas_read_only": True,
        "sha256_verified_all": True,
        "seed": seed,
        "splits": {"e32_holdout": sel_cids},
        "subject_counts": {"e32_holdout": len(sel_subs)},
        "disjoint_from_train_val_legacy_and_e20blind": True,
        "n_seen_forbidden_cases": len(seen_cids),
        "n_seen_forbidden_subjects": len(forbidden_subs),
        "n_scanned_candidates": len(all_audit),
        "feature_cols": FEATURE_COLS,
        "flag_bits": FLAG_BITS,
        "total_epochs": int(sum(int(r["n_epochs"]) for r in selected)),
    }
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    ready_path.write_text(json.dumps({"ready": True, "n_cases": len(sel_cids)}, indent=2), encoding="utf-8")
    save_json_clean(
        holdout_cache / "e32_cohort_audit.json",
        {
            "selected_count": len(selected),
            "scanned_count": len(all_audit),
            "disjoint_cases_checked": len(seen_cids),
            "disjoint_subjects_checked": len(forbidden_subs),
        },
    )
    print(f"[E32 Holdout Extract] Complete ({len(sel_cids)} cases, {man['total_epochs']:,} epochs) -> {holdout_cache}")
    return man


def _worker_chunk(args: Tuple[List[int], Path, bool]) -> Dict[str, Any]:
    cids, feat_dir, verify_locks = args
    cfg_d = load_locked_e30d_config(verify_sha256=verify_locks)
    cfg_31 = E31Config.from_json(E31_CONFIG_PATH)
    cfg_32 = E32Config.from_json(E32_CONFIG_PATH) if E32_CONFIG_PATH.exists() else E32Config.from_baseline_configs()

    acc_own = {p: {s: ExactStatAccum() for s in E30E_STRATA_ORDER} for p in E32_POLICIES}
    acc_com = {p: {s: ExactStatAccum() for s in KEY_COMMON_STRATA} for p in E32_POLICIES}
    case_dyn: Dict[int, Dict[str, Dict[str, Any]]] = {}
    case_mae_own: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]] = {}
    case_mae_com: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]] = {}
    jumps: Dict[str, Dict[str, Any]] = {
        p: {"j12": [], "j21": [], "stable_sum": 0.0, "stable_cnt": 0, "stable_gt5_cnt": 0, "stable_gt10_cnt": 0}
        for p in ("E30D_B5_D2_CacheIsolated", "E31_Locked", "E32_Locked")
    }
    lag_bias: Dict[str, Dict[str, List[float]]] = {p: {"ind_med": [], "emg_med": []} for p in E32_POLICIES}
    err_tails: Dict[str, Dict[str, Any]] = {
        p: {s: {"max": -1.0, "max_cid": 0, "samples": []} for s in ("D90_ALL", "DSQI15_ALL", "WARM_ALL")}
        for p in ("EEG1_Base_E30D", "E32_Ch1_Only", "E30D_B5_D2_CacheIsolated", "E31_Locked", "E32_Locked")
    }
    vital_probe_meta: List[Dict[str, Any]] = []

    for cid in cids:
        feats, ev = _load_case_dict(feat_dir, cid)
        out_d = infer_e30_from_eeg_dict(feats, cfg_d)
        out_31 = infer_e31_from_eeg_dict(feats, cfg_31)
        out_32 = infer_e32_from_eeg_dict(feats, cfg_32)

        # Runtime audit guarantee of strict unmodified single-channel passthrough on every epoch
        act32 = out_32["active_channel"]
        b32 = out_32["bis_out"]
        assert np.array_equal(b32[act32 == 1], out_32["ch1"]["bis_raw"][act32 == 1]), f"E32 CH1 passthrough mismatch on {cid}"
        assert np.array_equal(b32[act32 == 2], out_32["ch2"]["bis_raw"][act32 == 2]), f"E32 CH2 passthrough mismatch on {cid}"
        assert np.all(np.isnan(b32[act32 == 0])), f"E32 P0 violation on {cid}"

        bis1_d = np.asarray(out_d["ch1"]["bis_raw"], dtype=np.float64)
        bis2_d = np.asarray(out_d["ch2"]["bis_raw"], dtype=np.float64)
        bis1_32 = np.asarray(out_32["ch1"]["bis_raw"], dtype=np.float64)
        p_out = {
            "EEG1_Base_E30D": (bis1_d, np.where(np.isfinite(bis1_d), np.int8(1), np.int8(0))),
            "EEG2_Base_E30D": (bis2_d, np.where(np.isfinite(bis2_d), np.int8(2), np.int8(0))),
            "E32_Ch1_Only": (bis1_32, np.where(np.isfinite(bis1_32), np.int8(1), np.int8(0))),
            "E30D_B5_D2_CacheIsolated": (out_d["bis_out"], out_d["active_channel"]),
            "E31_Locked": (out_31["bis_out"], out_31["active_channel"]),
            "E32_Locked": (b32, act32),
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
        for pname in E32_POLICIES:
            common_valid_all &= np.isfinite(p_out[pname][0])

        c_dyn, c_own, c_com = {}, {}, {}
        for pname in E32_POLICIES:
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


def run_cohort_e32(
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
    merged_own = {p: {s: ExactStatAccum() for s in E30E_STRATA_ORDER} for p in E32_POLICIES}
    merged_com = {p: {s: ExactStatAccum() for s in KEY_COMMON_STRATA} for p in E32_POLICIES}
    case_dyn: Dict[int, Any] = {}
    case_mae_own: Dict[int, Any] = {}
    case_mae_com: Dict[int, Any] = {}
    jumps_all = {p: {"j12": [], "j21": [], "stable_sum": 0.0, "stable_cnt": 0, "stable_gt5_cnt": 0, "stable_gt10_cnt": 0} for p in ("E30D_B5_D2_CacheIsolated", "E31_Locked", "E32_Locked")}
    lag_all = {p: {"ind_med": [], "emg_med": []} for p in E32_POLICIES}
    tail_merge = {p: {s: {"max": -1.0, "max_cid": 0, "samples": []} for s in ("D90_ALL", "DSQI15_ALL", "WARM_ALL")} for p in ("EEG1_Base_E30D", "E32_Ch1_Only", "E30D_B5_D2_CacheIsolated", "E31_Locked", "E32_Locked")}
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
            for p in E32_POLICIES:
                lag_all[p]["ind_med"].extend(res["lag_bias"][p]["ind_med"])
                lag_all[p]["emg_med"].extend(res["lag_bias"][p]["emg_med"])
            for p, td in res["err_tails"].items():
                for ts, val in td.items():
                    if val["max"] > tail_merge[p][ts]["max"]:
                        tail_merge[p][ts]["max"] = val["max"]
                        tail_merge[p][ts]["max_cid"] = val["max_cid"]
                    if len(val["samples"]):
                        tail_merge[p][ts]["samples"].append(val["samples"])
            probe_meta.extend(res["vital_probe_meta"])
            del res
            gc.collect()

    strata_summary = {p: {} for p in E32_POLICIES}
    common_summary = {p: {} for p in E32_POLICIES}
    dyn_summary = {p: {} for p in E32_POLICIES}
    patient_dist = {p: {} for p in E32_POLICIES}

    for pname in E32_POLICIES:
        for sname in E30E_STRATA_ORDER:
            s = merged_own[pname][sname].summarize()
            if sname in ("WARM_ALL", "BOTH_HEALTHY_B5", "CH1_UNUSABLE_CH2_OK_B5", "BOTH_UNUSABLE_B5"):
                tot_ep = val_ep = ch1_ep = ch2_ep = inv_ep = sw_n = sw12_n = fb_n = 0
                ep_lens: List[int] = []
                for cid in caseids:
                    d = case_dyn[int(cid)][pname][sname]
                    tot_ep += d["n_mask"]; val_ep += d["n_valid"]; ch1_ep += d["n_ch1"]; ch2_ep += d["n_ch2"]
                    inv_ep += d["n_inv"]; sw_n += d["n_sw"]; sw12_n += d["n_sw12"]; fb_n += d["n_to_ch2"]
                    if d["ch2_ep_lens_ep"]:
                        ep_lens.extend(d["ch2_ep_lens_ep"])
                hrs = tot_ep / 7200.0 if tot_ep > 0 else 0.0
                dblock = {
                    "n_mask": int(tot_ep), "n_valid": int(val_ep), "n_inv": int(inv_ep),
                    "coverage_pct": float(val_ep / tot_ep * 100.0) if tot_ep > 0 else 0.0,
                    "ch1_pct": float(ch1_ep / tot_ep * 100.0) if tot_ep > 0 else 0.0,
                    "ch2_pct": float(ch2_ep / tot_ep * 100.0) if tot_ep > 0 else 0.0,
                    "inv_pct": float(inv_ep / tot_ep * 100.0) if tot_ep > 0 else 0.0,
                    "residual_pct": float(100.0 - (inv_ep / tot_ep * 100.0)) if tot_ep > 0 else 0.0,
                    "switches_per_hr": float(sw_n / hrs) if hrs > 0 else 0.0,
                    "sw12_per_hr": float(sw12_n / hrs) if hrs > 0 else 0.0,
                    "fallbacks_per_hr": float(fb_n / hrs) if hrs > 0 else 0.0,
                    "hours": float(hrs),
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
            strata_summary[pname][sname] = s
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
        ("E32_vs_E30D", "E32_Locked", "E30D_B5_D2_CacheIsolated"),
        ("E32_vs_E31", "E32_Locked", "E31_Locked"),
        ("E32_vs_EEG1_Base", "E32_Locked", "EEG1_Base_E30D"),
        ("E32_vs_EEG2_Base", "E32_Locked", "EEG2_Base_E30D"),
        ("E32_vs_E32_Ch1Only", "E32_Locked", "E32_Ch1_Only"),
        ("E32Ch1_vs_EEG1Base", "E32_Ch1_Only", "EEG1_Base_E30D"),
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

    print(f"[E32 {cohort_name}] Evaluated {len(caseids)} cases in {time.time() - t0:.1f}s")
    return {
        "cohort": cohort_name,
        "n_cases": len(caseids),
        "strata_summary": strata_summary,
        "common_valid_summary": common_summary,
        "dynamic_summary": dyn_summary,
        "patient_distribution": patient_dist,
        "epoch_tail_summary": tail_summary,
        "bootstrap_own_valid": boot_own,
        "bootstrap_common_valid": boot_com,
        "jumps_summary": jumps_summary,
        "lag_summary": lag_summary,
        "vital_probe_meta": probe_meta,
    }


def _eval_one_vital_e32(item: Dict[str, Any], feat_dir: Path, vital_dir: Path, verify_locks: bool) -> Dict[str, Any]:
    cid = int(item["caseid"])
    vp = vital_dir / f"{cid:04d}.vital"
    cfg_d = load_locked_e30d_config(verify_sha256=verify_locks)
    cfg_31 = E31Config.from_json(E31_CONFIG_PATH)
    cfg_32 = E32Config.from_json(E32_CONFIG_PATH) if E32_CONFIG_PATH.exists() else E32Config.from_baseline_configs()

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

    feats_raw = extract_eeg_only_feature_dict(trk1, trk2, float(vf.dtstart), case_id=cid, macro_gap_s=cfg_32.macro_gap_s)
    feats_raw_psd = dict(feats_raw)
    feats_raw_psd.update(build_dual_raw_psd_fields(trk1, trk2, float(vf.dtstart), macro_gap_s=cfg_32.macro_gap_s))
    feats_npz, ev_npz = _load_case_dict(feat_dir, cid)

    out_raw = infer_e32_from_eeg_dict(feats_raw_psd, cfg_32)
    out_npz = infer_e32_from_eeg_dict(feats_npz, cfg_32)

    cons: Dict[str, Any] = {"caseid": cid, "bucket": item.get("bucket", "cohort"), "aligned": len(out_raw["bis_out"]) == len(out_npz["bis_out"])}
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

    segments, _ = stitch_dual_eeg_segments(trk1, trk2, float(vf.dtstart), 128.0, cfg_32.macro_gap_s)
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
            fc = extract_eeg_only_feature_dict(t1_c, t2_c, 0.0, cid, cfg_32.macro_gap_s)
            fc.update(build_dual_raw_psd_fields(t1_c, t2_c, 0.0, cfg_32.macro_gap_s))
            ref_d = infer_e30_from_eeg_dict(fc, cfg_d)["ch1"]["bis_raw"]
            ref_31 = infer_e31_from_eeg_dict(fc, cfg_31)["ch1"]["bis_raw"]
            ref_32 = infer_e32_from_eeg_dict(fc, cfg_32)["ch1"]["bis_raw"]
            t_pc = fc["t_pc"]

            for ft in ("F1_Flatline_Disconnect", "F4_ADC_Saturation", "F5_Electrocautery_HF", "F7_Periodic_Pulse"):
                w1 = _inject_fault_waveform(e1, ft, 90.0, 120.0, seed=70000 + cid * 10)
                t1_f = _SimpleTrack(w1, 0.0)
                ff = extract_eeg_only_feature_dict(t1_f, t2_c, 0.0, cid, cfg_32.macro_gap_s)
                ff.update(build_dual_raw_psd_fields(t1_f, t2_c, 0.0, cfg_32.macro_gap_s))
                od = infer_e30_from_eeg_dict(ff, cfg_d)
                o31 = infer_e31_from_eeg_dict(ff, cfg_31)
                o32 = infer_e32_from_eeg_dict(ff, cfg_32)
                inj_30s.append(
                    {
                        "caseid": cid,
                        "fault": ft,
                        "e30d": _eval_recovery_metrics_128hz(od["bis_out"], od["active_channel"], ref_d, t_pc, 90.0, 120.0),
                        "e31": _eval_recovery_metrics_128hz(o31["bis_out"], o31["active_channel"], ref_31, t_pc, 90.0, 120.0),
                        "e32": _eval_recovery_metrics_128hz(o32["bis_out"], o32["active_channel"], ref_32, t_pc, 90.0, 120.0),
                    }
                )

            w1_d = _inject_fault_waveform(e1, "F1_Flatline_Disconnect", 90.0, 120.0, seed=70000 + cid * 10)
            w2_d = _inject_fault_waveform(e2, "F5_Electrocautery_HF", 90.0, 120.0, seed=70000 + cid * 10 + 1)
            tf1_d, tf2_d = _SimpleTrack(w1_d, 0.0), _SimpleTrack(w2_d, 0.0)
            ff_d = extract_eeg_only_feature_dict(tf1_d, tf2_d, 0.0, cid, cfg_32.macro_gap_s)
            ff_d.update(build_dual_raw_psd_fields(tf1_d, tf2_d, 0.0, cfg_32.macro_gap_s))
            o32_s2 = infer_e32_from_eeg_dict(ff_d, cfg_32)
            core = (t_pc >= 93.0) & (t_pc <= 117.0)
            rec = (t_pc > 120.0) & (t_pc <= 150.0)
            inj_30s.append(
                {
                    "caseid": cid,
                    "fault": "S2_DualOutage",
                    "core_epochs": int(np.sum(core)),
                    "residual_epochs": int(np.sum(np.isfinite(o32_s2["bis_out"][core]))),
                    "post_rec30_mae": float(np.nanmean(np.abs(o32_s2["bis_out"][rec] - ref_32[rec]))) if np.any(rec) else None,
                }
            )

    if item.get("shift_win") and item["shift_win"][0] in seg_map:
        sg = seg_map[int(item["shift_win"][0])]
        i0 = max(0, int(round(float(item["shift_win"][1]) * FS_HZ)))
        if i0 + int(320 * FS_HZ) <= len(sg.eeg1):
            e1 = np.asarray(sg.eeg1[i0 : i0 + int(320 * FS_HZ)], dtype=np.float64)
            e2 = np.asarray(sg.eeg2[i0 : i0 + int(320 * FS_HZ)], dtype=np.float64)
            t1_c, t2_c = _SimpleTrack(e1, 0.0), _SimpleTrack(e2, 0.0)
            fc = extract_eeg_only_feature_dict(t1_c, t2_c, 0.0, cid, cfg_32.macro_gap_s)
            fc.update(build_dual_raw_psd_fields(t1_c, t2_c, 0.0, cfg_32.macro_gap_s))
            ref_d = infer_e30_from_eeg_dict(fc, cfg_d)["ch1"]["bis_raw"]
            ref_32 = infer_e32_from_eeg_dict(fc, cfg_32)["ch1"]["bis_raw"]
            t_pc = fc["t_pc"]
            for ft in ("F1_Flatline_Disconnect", "F5_Electrocautery_HF"):
                w1 = _inject_fault_waveform(e1, ft, 120.0, 240.0, seed=80000 + cid * 10)
                t1_f = _SimpleTrack(w1, 0.0)
                ff = extract_eeg_only_feature_dict(t1_f, t2_c, 0.0, cid, cfg_32.macro_gap_s)
                ff.update(build_dual_raw_psd_fields(t1_f, t2_c, 0.0, cfg_32.macro_gap_s))
                od = infer_e30_from_eeg_dict(ff, cfg_d)
                o32 = infer_e32_from_eeg_dict(ff, cfg_32)
                inj_120s.append(
                    {
                        "caseid": cid,
                        "fault": ft,
                        "abs_shift": abs(float(item["best_shift"])),
                        "e30d": _eval_recovery_metrics_128hz(od["bis_out"], od["active_channel"], ref_d, t_pc, 120.0, 240.0),
                        "e32": _eval_recovery_metrics_128hz(o32["bis_out"], o32["active_channel"], ref_32, t_pc, 120.0, 240.0),
                    }
                )
    return {"consistency": cons, "inj_30s": inj_30s, "inj_120s": inj_120s}


def run_nas_128hz_e32(
    probe_meta: List[Dict[str, Any]],
    feat_dir: Path,
    vital_dir: Path,
    n_cases: int,
    verify_locks: bool,
) -> Dict[str, Any]:
    t0 = time.time()
    chosen = _select_unseen_nas_cases(probe_meta, vital_dir, n_total=n_cases)
    out_rows = []
    with ThreadPoolExecutor(max_workers=min(4, len(chosen))) as ex:
        futs = [ex.submit(_eval_one_vital_e32, item, feat_dir, vital_dir, verify_locks and (i == 0)) for i, item in enumerate(chosen)]
        for fu in as_completed(futs):
            r = fu.result()
            if "error" not in r:
                out_rows.append(r)

    cons_l = [r["consistency"] for r in out_rows if r["consistency"].get("aligned")]
    inj30 = [x for r in out_rows for x in r["inj_30s"]]
    inj120 = [x for r in out_rows for x in r["inj_120s"]]

    agg_30: Dict[str, Any] = {}
    for ft in ("F1_Flatline_Disconnect", "F4_ADC_Saturation", "F5_Electrocautery_HF", "F7_Periodic_Pulse"):
        sub = [x for x in inj30 if x["fault"] == ft]
        j21_d = [abs(x["e30d"]["jump_2to1_max"]) for x in sub if x["e30d"].get("jump_2to1_max") is not None]
        j21_32 = [abs(x["e32"]["jump_2to1_max"]) for x in sub if x["e32"].get("jump_2to1_max") is not None]
        agg_30[ft] = {
            "n": len(sub),
            "e30d_rec30_mae": float(np.nanmean([x["e30d"]["rec30_mae"] for x in sub])) if sub else None,
            "e31_rec30_mae": float(np.nanmean([x["e31"]["rec30_mae"] for x in sub])) if sub else None,
            "e32_rec30_mae": float(np.nanmean([x["e32"]["rec30_mae"] for x in sub])) if sub else None,
            "e32_rec10_mae": float(np.nanmean([x["e32"]["rec10_mae"] for x in sub])) if sub else None,
            "e32_flt_cov_pct": float(np.nanmean([x["e32"]["flt_cov_pct"] for x in sub])) if sub else None,
            "e32_rec30_cov_pct": float(np.nanmean([x["e32"]["rec30_cov_pct"] for x in sub])) if sub else None,
            "e30d_j21_p95": float(np.percentile(j21_d, 95)) if j21_d else None,
            "e32_raw_j21_p95": float(np.percentile(j21_32, 95)) if j21_32 else None,
        }
    s2 = [x for x in inj30 if x["fault"] == "S2_DualOutage"]
    tot_c = sum(x["core_epochs"] for x in s2)
    tot_r = sum(x["residual_epochs"] for x in s2)
    agg_30["S2_DualOutage"] = {
        "n": len(s2), "core_epochs": int(tot_c), "residual_epochs": int(tot_r),
        "invalid_pct": float((1.0 - tot_r / max(1, tot_c)) * 100.0),
        "post_rec30_mae": float(np.nanmean([x["post_rec30_mae"] for x in s2 if x.get("post_rec30_mae") is not None])) if s2 else None,
    }
    agg_120: Dict[str, Any] = {}
    for ft in ("F1_Flatline_Disconnect", "F5_Electrocautery_HF"):
        sub = [x for x in inj120 if x["fault"] == ft]
        agg_120[ft] = {
            "n": len(sub),
            "mean_abs_shift": float(np.nanmean([x["abs_shift"] for x in sub])) if sub else None,
            "e30d_rec30_mae": float(np.nanmean([x["e30d"]["rec30_mae"] for x in sub])) if sub else None,
            "e32_rec30_mae": float(np.nanmean([x["e32"]["rec30_mae"] for x in sub])) if sub else None,
        }
    nc_tot = sum(c.get("n_clean", 0) for c in cons_l)
    d90_tot = sum(c.get("d90_n", 0) for c in cons_l if c.get("d90_n", 0) > 0)
    print(f"[E32 NAS 128Hz Check] {len(out_rows)} cases done in {time.time() - t0:.1f}s")
    return {
        "chosen_caseids": [int(x["caseid"]) for x in chosen],
        "raw_vs_npz": {
            "n_vital_cases": len(cons_l),
            "clean_bis_mae": float(sum(c["clean_bis_mae"] * c["n_clean"] for c in cons_l) / max(nc_tot, 1)) if cons_l else None,
            "act_agree_pct": float(np.mean([c["act_agree_pct"] for c in cons_l])) if cons_l else None,
            "sqi1_mae": float(np.mean([c["sqi1_mae"] for c in cons_l])) if cons_l else None,
            "d90_raw_mae": float(sum(c["d90_raw_mae"] * c["d90_n"] for c in cons_l if c.get("d90_n", 0) > 0) / max(d90_tot, 1)) if d90_tot > 0 else None,
            "d90_npz_mae": float(sum(c["d90_npz_mae"] * c["d90_n"] for c in cons_l if c.get("d90_n", 0) > 0) / max(d90_tot, 1)) if d90_tot > 0 else None,
        },
        "inj_30s": agg_30,
        "inj_120s_shift": agg_120,
    }


def evaluate_e32_gates(val_res: Dict[str, Any], nas_res: Dict[str, Any]) -> Dict[str, Any]:
    s32 = val_res["strata_summary"]["E32_Locked"]
    s31 = val_res["strata_summary"]["E31_Locked"]
    sd = val_res["strata_summary"]["E30D_B5_D2_CacheIsolated"]
    s1 = val_res["strata_summary"]["EEG1_Base_E30D"]

    d_warm = val_res["dynamic_summary"]["E32_Locked"]["WARM_ALL"]
    d_bh = val_res["dynamic_summary"]["E32_Locked"]["BOTH_HEALTHY_B5"]
    d_bu = val_res["dynamic_summary"]["E32_Locked"]["BOTH_UNUSABLE_B5"]
    f1_rec = float(nas_res["inj_30s"]["F1_Flatline_Disconnect"]["e32_rec30_mae"])
    f5_rec = float(nas_res["inj_30s"]["F5_Electrocautery_HF"]["e32_rec30_mae"])

    checks = {
        "gate_1_d90_all_beat_e30d_and_eeg1": {
            "val_e32": float(s32["D90_ALL"]["mae"]),
            "val_e31": float(s31["D90_ALL"]["mae"]),
            "val_e30d": float(sd["D90_ALL"]["mae"]),
            "val_eeg1": float(s1["D90_ALL"]["mae"]),
            "passed": bool(s32["D90_ALL"]["mae"] < sd["D90_ALL"]["mae"] and s32["D90_ALL"]["mae"] <= s1["D90_ALL"]["mae"]),
        },
        "gate_2_shallow_val_beat_e30d": {
            "val_e32_d90_60_80": float(s32["D90_60_80"]["mae"]),
            "val_e31_d90_60_80": float(s31["D90_60_80"]["mae"]),
            "val_e30d_d90_60_80": float(sd["D90_60_80"]["mae"]),
            "val_eeg1_d90_60_80": float(s1["D90_60_80"]["mae"]),
            "passed": bool(s32["D90_60_80"]["mae"] < sd["D90_60_80"]["mae"]),
        },
        "gate_3_ds15_and_lowsqi_beat_e30d": {
            "val_e32_ds15": float(s32["DSQI15_ALL"]["mae"]),
            "val_e30d_ds15": float(sd["DSQI15_ALL"]["mae"]),
            "val_e32_lowsqi": float(s32["LOW_DEV_SQI_15_75"]["mae"]),
            "val_e30d_lowsqi": float(sd["LOW_DEV_SQI_15_75"]["mae"]),
            "passed": bool(s32["DSQI15_ALL"]["mae"] < sd["DSQI15_ALL"]["mae"] and s32["LOW_DEV_SQI_15_75"]["mae"] < sd["LOW_DEV_SQI_15_75"]["mae"]),
        },
        "gate_4_bsr_genuine_beat_e30d": {
            "val_e32_bsr": float(s32["BSR_GENUINE"]["mae"]),
            "val_e30d_bsr": float(sd["BSR_GENUINE"]["mae"]),
            "passed": bool(s32["BSR_GENUINE"]["mae"] < sd["BSR_GENUINE"]["mae"]),
        },
        "gate_5_chatter_and_both_healthy_controlled": {
            "val_fb_per_hr": float(d_warm["fallbacks_per_hr"]),
            "val_sw12_per_hr": float(d_warm["sw12_per_hr"]),
            "val_both_healthy_ch2_pct": float(d_bh["ch2_pct"]),
            "passed": bool(d_warm["fallbacks_per_hr"] <= 10.0 and d_warm["sw12_per_hr"] <= 14.0 and d_bh["ch2_pct"] < 1.0),
        },
        "gate_6_p0_100pct_stop": {
            "val_dual_invalid_pct": float(d_bu["inv_pct"]),
            "s2_vital_invalid_pct": float(nas_res["inj_30s"]["S2_DualOutage"]["invalid_pct"]),
            "passed": bool(abs(d_bu["inv_pct"] - 100.0) < 1e-6 and abs(nas_res["inj_30s"]["S2_DualOutage"]["invalid_pct"] - 100.0) < 1e-6),
        },
        "gate_7_128hz_fault_recovery": {
            "f1_e32_rec30": f1_rec,
            "f1_e30d_rec30": float(nas_res["inj_30s"]["F1_Flatline_Disconnect"]["e30d_rec30_mae"]),
            "f5_e32_rec30": f5_rec,
            "f5_e30d_rec30": float(nas_res["inj_30s"]["F5_Electrocautery_HF"]["e30d_rec30_mae"]),
            "clean_bis_mae": float(nas_res["raw_vs_npz"]["clean_bis_mae"]),
            "passed": bool(f1_rec <= 3.50 and f5_rec <= 3.50 and (nas_res["raw_vs_npz"]["clean_bis_mae"] < 0.05)),
        },
    }
    return {"gate_passed": all(v["passed"] for v in checks.values()), "checks": checks}


def _plot_e32_summary(coh_res: Dict[str, Any], fig_path: Path) -> None:
    setup_mpl()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), constrained_layout=True)

    # Panel A: EEG1 vs E30-D vs E31 vs E32_Ch1_Only vs E32_Locked across key strata
    ax = axes[0]
    keys = ["D90_ALL", "D90_60_80", "DSQI15_ALL", "BSR_GENUINE", "LOW_DEV_SQI_15_75", "WARM_ALL"]
    lbls = ["D90 All", "D90 Shallow", "DSQI>=15", "BSR Gen", "Low SQI", "Warm All"]
    x = np.arange(len(keys))
    w = 0.19
    series = (
        ("E30D_B5_D2_CacheIsolated", "E30-D Locked", "#64748b"),
        ("E31_Locked", "E31 Locked", "#f59e0b"),
        ("E32_Ch1_Only", "E32 CH1 Isolated", "#0284c7"),
        ("E32_Locked", "E32 Strictly Indep.", "#059669"),
    )
    for idx_p, (pname, plbl, col) in enumerate(series):
        vals = [coh_res["strata_summary"][pname][k]["mae"] for k in keys]
        bars = ax.bar(x + (idx_p - 1.5) * w, vals, w, color=col, alpha=0.92, label=plbl)
        if idx_p == 3:
            for r, v in zip(bars, vals):
                ax.text(r.get_x() + r.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=20, ha="right")
    ax.set_ylabel("MAE vs Commercial BIS")
    ax.set_title(f"A. Strict Independent E32 vs E30-D/E31 ({coh_res['cohort']})")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel B: Arbitration Hygiene (Fallbacks/hr, Both-Healthy Mistake %, Total Sw/hr)
    ax = axes[1]
    cats = ["Fallbacks / h", "Total Switches / h", "BothHealthy CH2 (%) x10"]
    def _v3(p):
        dy = coh_res["dynamic_summary"][p]
        return [dy["WARM_ALL"]["fallbacks_per_hr"], dy["WARM_ALL"]["switches_per_hr"], dy["BOTH_HEALTHY_B5"]["ch2_pct"] * 10.0]
    e30_v, e32_v = _v3("E30D_B5_D2_CacheIsolated"), _v3("E32_Locked")
    xb = np.arange(len(cats))
    b1 = ax.bar(xb - 0.18, e30_v, 0.36, color="#64748b", label="E30-D Locked")
    b2 = ax.bar(xb + 0.18, e32_v, 0.36, color="#059669", label="E32 Locked")
    for r, v in zip(b1, e30_v):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.4, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    for r, v in zip(b2, e32_v):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.4, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#065f46")
    ax.set_xticks(xb)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Rate (/hr) or 10x Mistake %")
    ax.set_title("B. Quality-Only Switching Discipline (No Slew Mask)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: Paired Common-Valid Bootstrap Delta vs E30-D and vs E32_Ch1_Only
    ax = axes[2]
    s_boot = ["D90_ALL", "D90_60_80", "DSQI15_ALL", "LOW_DEV_SQI_15_75", "BSR_GENUINE"]
    s_lbls = ["D90 All", "D90 Shallow", "DSQI>=15", "Low SQI", "BSR Gen"]
    y = np.arange(len(s_boot))
    d_vals = [coh_res["bootstrap_common_valid"]["E32_vs_E30D"][k]["delta"] for k in s_boot]
    lo_e = [d_vals[i] - coh_res["bootstrap_common_valid"]["E32_vs_E30D"][s_boot[i]]["ci95_lo"] for i in range(len(s_boot))]
    hi_e = [coh_res["bootstrap_common_valid"]["E32_vs_E30D"][s_boot[i]]["ci95_hi"] - d_vals[i] for i in range(len(s_boot))]
    ax.errorbar(d_vals, y, xerr=[lo_e, hi_e], fmt="o", color="#059669", capsize=4, lw=2.0, ms=6.5, label="E32 - E30D (95% CI)")
    ax.axvline(0.0, color="#111827", ls="--", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(s_lbls)
    ax.invert_yaxis()
    ax.set_xlabel("Common-Valid MAE Delta (Negative = E32 Better)")
    ax.set_title(f"C. Paired Subject Bootstrap ({coh_res['cohort']})")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8)

    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["train658", "val141", "blind300", "extract_holdout300", "holdout300"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    OUT_DIR_E32.mkdir(parents=True, exist_ok=True)
    if args.stage == "extract_holdout300":
        extract_fresh_holdout300(target_cases=300, seed=20261118, workers=args.workers)
        return

    manifest_v1 = json.loads((CACHE_V1_DEFAULT / "manifest.json").read_text(encoding="utf-8"))
    clin_csv = resolve_nas_path("clinical_data.csv")
    if not clin_csv.exists():
        clin_csv = NAS_CLINICAL_DEFAULT
    subj_map = load_subject_map(clin_csv) if clin_csv.exists() else {}
    vital_dir = _resolve_vital_dir()

    if args.stage == "train658":
        verify_e32_locks(require_e32_config=False)
        cfg_32 = E32Config.from_baseline_configs()
        sha_map = compute_e32_sha256_map()
        save_json_clean(E32_CONFIG_PATH, export_e32_config_dict(cfg_32, status="calibrating_train658", policy_name="E32_Locked", sha256_map=sha_map))

        train_ids = [int(x) for x in manifest_v1["splits"]["train"]]
        tr_res = run_cohort_e32("Train_658", train_ids, CACHE_V1_DEFAULT / "features", subj_map, args.workers, verify_locks=True)
        nas_tr = run_nas_128hz_e32(tr_res["vital_probe_meta"], CACHE_V1_DEFAULT / "features", vital_dir, n_cases=12, verify_locks=True)

        tr_clean = {k: v for k, v in tr_res.items() if k != "vital_probe_meta"}
        s32 = tr_res["strata_summary"]["E32_Locked"]
        highlights = {
            "d90_all_mae": float(s32["D90_ALL"]["mae"]),
            "d90_60_80_mae": float(s32["D90_60_80"]["mae"]),
            "dsqi15_all_mae": float(s32["DSQI15_ALL"]["mae"]),
            "low_sqi_mae": float(s32["LOW_DEV_SQI_15_75"]["mae"]),
            "bsr_genuine_mae": float(s32["BSR_GENUINE"]["mae"]),
            "fallbacks_per_hr": float(tr_res["dynamic_summary"]["E32_Locked"]["WARM_ALL"]["fallbacks_per_hr"]),
            "both_unusable_inv_pct": float(tr_res["dynamic_summary"]["E32_Locked"]["BOTH_UNUSABLE_B5"]["inv_pct"]),
            "f5_rec30_mae": float(nas_tr["inj_30s"]["F5_Electrocautery_HF"]["e32_rec30_mae"]),
            "f1_rec30_mae": float(nas_tr["inj_30s"]["F1_Flatline_Disconnect"]["e32_rec30_mae"]),
        }
        save_json_clean(
            E32_CONFIG_PATH,
            export_e32_config_dict(cfg_32, status="locked_strict_independent_for_val_blind_holdout", policy_name="E32_Locked", sha256_map=sha_map, train_highlights=highlights),
        )
        save_json_clean(OUT_DIR_E32 / "e32_train658_results.json", {"stage": "E32_Train658", "locked_sha256": sha_map, "train658": tr_clean, "nas_128hz_check": nas_tr})
        _plot_e32_summary(tr_clean, OUT_DIR_E32 / "figures" / "e32_train658_summary.png")
        print(f"[E32 Train658 Locked] Config saved & locked at {E32_CONFIG_PATH}")
        return

    verify_e32_locks(require_e32_config=True)

    if args.stage == "val141":
        val_ids = [int(x) for x in manifest_v1["splits"]["validation"]]
        val_res = run_cohort_e32("Validation_141", val_ids, CACHE_V1_DEFAULT / "features", subj_map, args.workers, verify_locks=True)
        nas_val = run_nas_128hz_e32(val_res["vital_probe_meta"], CACHE_V1_DEFAULT / "features", vital_dir, n_cases=12, verify_locks=True)
        gates = evaluate_e32_gates(val_res, nas_val)
        val_clean = {k: v for k, v in val_res.items() if k != "vital_probe_meta"}
        out_p = OUT_DIR_E32 / "e32_val141_results.json"
        save_json_clean(out_p, {"stage": "E32_Validation141", "locked_sha256": compute_e32_sha256_map(), "val141": val_clean, "nas_128hz_check": nas_val, "gates": gates})
        _plot_e32_summary(val_clean, OUT_DIR_E32 / "figures" / "e32_val141_summary.png")
        print(f"[E32 Val141] gate_passed={gates['gate_passed']} | Saved {out_p}")
        for gk, gv in gates["checks"].items():
            print(f"  {gk:38s}: passed={gv['passed']} | {gv}")
        return

    if args.stage == "blind300":
        man_bl = json.loads((BLIND_CACHE_DEFAULT / "manifest.json").read_text(encoding="utf-8"))
        blind_ids = [int(x) for x in man_bl["splits"]["e20_blind"]]
        bl_res = run_cohort_e32("Legacy_Blind_300", blind_ids, BLIND_CACHE_DEFAULT / "features", subj_map, args.workers, verify_locks=True)
        nas_bl = run_nas_128hz_e32(bl_res["vital_probe_meta"], BLIND_CACHE_DEFAULT / "features", vital_dir, n_cases=16, verify_locks=True)
        bl_clean = {k: v for k, v in bl_res.items() if k != "vital_probe_meta"}
        out_p = OUT_DIR_E32 / "e32_blind300_comparison.json"
        save_json_clean(out_p, {"stage": "E32_LegacyBlind300", "locked_sha256": compute_e32_sha256_map(), "blind300": bl_clean, "nas_128hz_check": nas_bl})
        _plot_e32_summary(bl_clean, OUT_DIR_E32 / "figures" / "e32_blind300_comparison.png")
        print(f"[E32 Legacy Blind300 Benchmark Complete] Saved {out_p}")
        return

    if args.stage == "holdout300":
        man_ho_p = HOLDOUT_CACHE_DEFAULT / "manifest.json"
        if not man_ho_p.exists():
            raise RuntimeError(f"Missing {man_ho_p}; run --stage extract_holdout300 first.")
        man_ho = json.loads(man_ho_p.read_text(encoding="utf-8"))
        ho_ids = [int(x) for x in man_ho["splits"]["e32_holdout"]]
        seen_cids, forbidden_subs = _gather_all_seen_for_e32(subj_map)
        ho_subs = {subj_map[c] for c in ho_ids if c in subj_map}
        assert len(set(ho_ids) & seen_cids) == 0, "Holdout caseid overlap detected!"
        assert len(ho_subs & forbidden_subs) == 0, "Holdout subjectid overlap detected!"

        ho_res = run_cohort_e32("Fresh_Holdout_300_Untouched", ho_ids, HOLDOUT_CACHE_DEFAULT / "features", subj_map, args.workers, verify_locks=True)
        nas_ho = run_nas_128hz_e32(ho_res["vital_probe_meta"], HOLDOUT_CACHE_DEFAULT / "features", vital_dir, n_cases=16, verify_locks=True)
        ho_clean = {k: v for k, v in ho_res.items() if k != "vital_probe_meta"}
        out_p = OUT_DIR_E32 / "e32_holdout300_results.json"
        save_json_clean(
            out_p,
            {
                "stage": "E32_Fresh_Holdout300_OneShotBlind",
                "locked_sha256": compute_e32_sha256_map(),
                "disjoint_verification": {"n_cases": len(ho_ids), "n_unique_subjects": len(ho_subs), "overlap_cases": 0, "overlap_subjects": 0},
                "holdout300": ho_clean,
                "nas_128hz_check": nas_ho,
            },
        )
        _plot_e32_summary(ho_clean, OUT_DIR_E32 / "figures" / "e32_holdout300_summary.png")
        print(f"[E32 Fresh Holdout300 One-Shot Complete] Saved {out_p}")


if __name__ == "__main__":
    main()
