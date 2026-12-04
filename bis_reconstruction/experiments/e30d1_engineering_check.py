"""E30-D.1 Final Pre-Lock Engineering Check (Strictly Train 658 Only).

Performs the three exact engineering verification checks before E30-E independent validation:
  1. Long-Duration Fault Stress Test (60s and 120s faults WITH large anesthesia depth shift):
       Selects real clinical Train 658 surgical segments experiencing strong induction (BIS drop >=20),
       emergence (BIS rise >=20), and maintenance/BSR, injects 60s [100..160s] and 120s [100..220s]
       F1_Flatline / F4_Saturation / F5_Electrocautery faults during the depth transition, and verifies
       whether stale pre-fault spectral cache causes post-fault anomaly or delayed tracking.
  2. Full 128 Hz Raw EEG vs Precomputed .npz Consistency Audit:
       Across 16 diverse Train cases read directly from read-only NAS .vital files, compares
       full-case raw 128 Hz infer_e30_from_vital_file against precomputed .npz infer_e30_from_eeg_dict
       on BIS MAE/max diff, SQI (q_inst, sqi), valid/state agreement, active_channel agreement,
       and clean vs artifact-adjacent delta attribution.
  3. Reproducibility & Version Lock Integrity:
       Records exact SHA256 hashes of all frozen core modules & E30 configs cleanly without touching
       Validation 141 or Blind 300.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if VITALDB_WHEEL.exists() and str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

import vitaldb  # noqa: E402

from bis_reconstruction.core.e30_pipeline import infer_e30_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.e30d_cache import build_dual_raw_psd_fields  # noqa: E402
from bis_reconstruction.core.eval_helpers import save_json_clean  # noqa: E402
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict  # noqa: E402
from bis_reconstruction.core.ingest_timebase import stitch_dual_eeg_segments  # noqa: E402
from bis_reconstruction.experiments.e30b_sqi_audit import (  # noqa: E402
    FS_HZ,
    NAS_VITAL_DEFAULT,
    _SimpleTrack,
    _inject_fault_waveform,
)


def _resolve_nas_vital_dir() -> Path:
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


NAS_VITAL_ACTIVE = _resolve_nas_vital_dir()
from bis_reconstruction.experiments.e30c_gating_audit import CACHE_V1_DEFAULT, OUT_DIR_DEFAULT, _load_case_dict  # noqa: E402
from bis_reconstruction.experiments.e30d_stability_audit import (  # noqa: E402
    _eval_recovery_metrics_128hz,
    build_e30c_baseline_cfg,
    build_e30d_candidate_cfg,
)

LOCKED_CODE_AND_CONFIG_FILES: Tuple[str, ...] = (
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
    "bis_reconstruction/configs/e30d_config.json",
)


def _select_diverse_train_cases(train_ids: List[int]) -> List[Dict[str, Any]]:
    """Select 16 diverse Train cases (4 Induction, 4 Emergence, 4 Shallow/Maint, 4 BSR/Artifact) from Train NPZs only."""
    feat_dir = CACHE_V1_DEFAULT / "features"
    cfg_d = build_e30d_candidate_cfg()
    ind_pool, emg_pool, maint_pool, bsr_pool = [], [], [], []

    for cid in train_ids:
        feats, ev = _load_case_dict(feat_dir, cid)
        bis = ev["bis"]
        dsqi = ev["dev_sqi"]
        dsr = ev["dev_sr"]
        seg = np.asarray(feats["seg"], dtype=np.int32)
        t_el = np.asarray(feats["seg_elapsed_s"], dtype=np.float64)
        n = len(bis)

        # Quick hard-bad mask using out_d ch1
        hf = np.asarray(feats["hf_47_63_frac_ch1"], dtype=np.float64)
        std1 = np.asarray(feats["std_2s_ch1"], dtype=np.float64)
        clean = np.isfinite(bis) & (dsqi >= 80.0) & (hf < 0.15) & (std1 >= 1.5) & (std1 <= 60.0)

        # Find best 320s (640-epoch) continuous window for induction & emergence state shift over [100..220s]
        win_ep = 640
        best_ind = (0.0, None)
        best_emg = (0.0, None)
        if n >= win_ep:
            for s in range(0, n - win_ep, 40):
                if seg[s] != seg[s + win_ep - 1] or t_el[s] < 10.0:
                    continue
                if np.mean(clean[s : s + win_ep]) < 0.90:
                    continue
                b_pre = float(np.nanmedian(bis[s + 140 : s + 200]))
                b_post = float(np.nanmedian(bis[s + 440 : s + 520]))
                db = b_post - b_pre
                if db < best_ind[0]:
                    best_ind = (db, (int(seg[s]), float(t_el[s]), b_pre, b_post))
                if db > best_emg[0]:
                    best_emg = (db, (int(seg[s]), float(t_el[s]), b_pre, b_post))

        if best_ind[1] is not None and best_ind[0] <= -18.0:
            ind_pool.append({"caseid": cid, "group": "induction", "delta_bis": best_ind[0], "seg": best_ind[1][0], "t0": best_ind[1][1], "b_pre": best_ind[1][2], "b_post": best_ind[1][3]})
        if best_emg[1] is not None and best_emg[0] >= 18.0:
            emg_pool.append({"caseid": cid, "group": "emergence", "delta_bis": best_emg[0], "seg": best_emg[1][0], "t0": best_emg[1][1], "b_pre": best_emg[1][2], "b_post": best_emg[1][3]})

        d90 = np.isfinite(bis) & (dsqi > 90.0)
        shallow_frac = float(np.mean(d90 & (bis >= 60.0) & (bis < 80.0)))
        bsr_n = int(np.sum(np.isfinite(dsr) & (dsr >= 10.0) & (dsqi >= 30.0)))
        if (NAS_VITAL_ACTIVE / f"{cid:04d}.vital").exists():
            if bsr_n >= 200:
                bsr_pool.append({"caseid": cid, "group": "bsr_artifact", "bsr_n": bsr_n})
            if shallow_frac >= 0.08:
                maint_pool.append({"caseid": cid, "group": "maintenance_shallow", "shallow_frac": shallow_frac})

    _ = cfg_d
    # Deterministic diverse selection of 16 existing Train .vital files
    ind_pool = [x for x in sorted(ind_pool, key=lambda r: r["delta_bis"]) if (NAS_VITAL_ACTIVE / f"{x['caseid']:04d}.vital").exists()]
    emg_pool = [x for x in sorted(emg_pool, key=lambda r: r["delta_bis"], reverse=True) if (NAS_VITAL_ACTIVE / f"{x['caseid']:04d}.vital").exists()]

    chosen: List[Dict[str, Any]] = []
    seen = set()
    for pool in (ind_pool, emg_pool, sorted(bsr_pool, key=lambda r: r["bsr_n"], reverse=True), sorted(maint_pool, key=lambda r: r["shallow_frac"], reverse=True)):
        cnt = 0
        for item in pool:
            if item["caseid"] not in seen:
                chosen.append(item)
                seen.add(item["caseid"])
                cnt += 1
                if cnt >= 4:
                    break
    return chosen


def _open_vital_safe(vp: Path, tracks: List[str]) -> Any:
    last_err = None
    for attempt in range(3):
        try:
            return vitaldb.VitalFile(str(vp), tracks)
        except OSError as exc:
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
    raise last_err  # type: ignore[misc]


def _eval_one_vital_case(item: Dict[str, Any]) -> Dict[str, Any]:
    """Read one NAS Train .vital file and run BOTH Check 1 (60s/120s depth-shift stress) and Check 2 (Raw vs NPZ)."""
    cid = int(item["caseid"])
    vp = NAS_VITAL_ACTIVE / f"{cid:04d}.vital"
    cfg_c = build_e30c_baseline_cfg()
    cfg_d = build_e30d_candidate_cfg()

    vf = _open_vital_safe(vp, ["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
    trk1 = vf.find_track("BIS/EEG1_WAV")
    trk2 = vf.find_track("BIS/EEG2_WAV")
    feats_raw = extract_eeg_only_feature_dict(trk1, trk2, float(vf.dtstart), case_id=cid, macro_gap_s=cfg_d.macro_gap_s)
    feats_raw_psd = dict(feats_raw)
    feats_raw_psd.update(build_dual_raw_psd_fields(trk1, trk2, float(vf.dtstart), macro_gap_s=cfg_d.macro_gap_s))

    # Load precomputed .npz
    feats_npz, ev_npz = _load_case_dict(CACHE_V1_DEFAULT / "features", cid)
    out_raw = infer_e30_from_eeg_dict(feats_raw_psd, cfg_d)
    out_npz = infer_e30_from_eeg_dict(feats_npz, cfg_d)

    # Check 2 alignment Check: ensure same grid length
    n_raw = len(out_raw["bis_out"])
    n_npz = len(out_npz["bis_out"])
    cons_rec: Dict[str, Any] = {"caseid": cid, "group": item["group"], "n_raw": n_raw, "n_npz": n_npz}
    if n_raw == n_npz:
        t_el = np.asarray(feats_raw["seg_elapsed_s"], dtype=np.float64)
        bis_raw = np.asarray(out_raw["bis_out"], dtype=np.float64)
        bis_npz = np.asarray(out_npz["bis_out"], dtype=np.float64)
        act_raw = np.asarray(out_raw["active_channel"], dtype=np.int8)
        act_npz = np.asarray(out_npz["active_channel"], dtype=np.int8)
        sqi1_raw = np.asarray(out_raw["ch1"]["sqi"], dtype=np.float64)
        sqi1_npz = np.asarray(out_npz["ch1"]["sqi"], dtype=np.float64)
        v1_raw = np.asarray(out_raw["ch1"]["valid"], dtype=bool)
        v1_npz = np.asarray(out_npz["ch1"]["valid"], dtype=bool)
        hb1 = np.asarray(out_raw["ch1"]["hard_bad"], dtype=bool)
        hb2 = np.asarray(out_raw["ch2"]["hard_bad"], dtype=bool)

        warm = t_el >= 15.0
        # Build mask of strictly artifact-free history (no hard_bad in preceding 35s on CH1 or CH2)
        cs_hb = np.r_[0, np.cumsum((hb1 | hb2).astype(np.int64))]
        idx = np.arange(n_raw)
        no_recent_art = warm & ((cs_hb[idx + 1] - cs_hb[np.maximum(0, idx - 70)]) == 0)

        both_fin_w = warm & np.isfinite(bis_raw) & np.isfinite(bis_npz)
        both_fin_clean = no_recent_art & np.isfinite(bis_raw) & np.isfinite(bis_npz)

        dev_b = np.asarray(ev_npz["bis"], dtype=np.float64)
        dev_q = np.asarray(ev_npz["dev_sqi"], dtype=np.float64)
        d90_m = np.isfinite(dev_b) & (dev_q > 90.0) & both_fin_w
        ds15_m = np.isfinite(dev_b) & (dev_q >= 15.0) & both_fin_w

        cons_rec.update(
            {
                "aligned": True,
                "n_warm": int(np.sum(warm)),
                "n_clean_no_recent_art": int(np.sum(both_fin_clean)),
                "bis_clean_mae": float(np.mean(np.abs(bis_raw[both_fin_clean] - bis_npz[both_fin_clean]))) if np.any(both_fin_clean) else None,
                "bis_clean_max": float(np.max(np.abs(bis_raw[both_fin_clean] - bis_npz[both_fin_clean]))) if np.any(both_fin_clean) else None,
                "bis_all_warm_mae": float(np.mean(np.abs(bis_raw[both_fin_w] - bis_npz[both_fin_w]))) if np.any(both_fin_w) else None,
                "sqi1_warm_mae": float(np.mean(np.abs(sqi1_raw[warm] - sqi1_npz[warm]))),
                "sqi1_clean_mae": float(np.mean(np.abs(sqi1_raw[no_recent_art] - sqi1_npz[no_recent_art]))) if np.any(no_recent_art) else None,
                "valid1_agree_pct": float(np.mean(v1_raw[warm] == v1_npz[warm]) * 100.0),
                "act_warm_agree_pct": float(np.mean(act_raw[warm] == act_npz[warm]) * 100.0),
                "act_clean_agree_pct": float(np.mean(act_raw[no_recent_art] == act_npz[no_recent_art]) * 100.0) if np.any(no_recent_art) else None,
                "d90_n": int(np.sum(d90_m)),
                "d90_raw_mae_vs_dev": float(np.mean(np.abs(bis_raw[d90_m] - dev_b[d90_m]))) if np.any(d90_m) else None,
                "d90_npz_mae_vs_dev": float(np.mean(np.abs(bis_npz[d90_m] - dev_b[d90_m]))) if np.any(d90_m) else None,
                "ds15_n": int(np.sum(ds15_m)),
                "ds15_raw_mae_vs_dev": float(np.mean(np.abs(bis_raw[ds15_m] - dev_b[ds15_m]))) if np.any(ds15_m) else None,
                "ds15_npz_mae_vs_dev": float(np.mean(np.abs(bis_npz[ds15_m] - dev_b[ds15_m]))) if np.any(ds15_m) else None,
            }
        )
    else:
        cons_rec["aligned"] = False

    # Check 1: Long-duration 60s and 120s faults DURING anesthesia state transition (induction/emergence)
    long_stress: List[Dict[str, Any]] = []
    if item["group"] in ("induction", "emergence"):
        segments, _ = stitch_dual_eeg_segments(trk1, trk2, dtstart=float(vf.dtstart), fs=128.0, macro_gap_s=cfg_d.macro_gap_s)
        target_seg = None
        for sg in segments:
            if int(sg.seg_id) == int(item["seg"]):
                target_seg = sg
                break
        if target_seg is not None:
            # Slice 340s waveform starting around t0 (ensure [0..340s] covers warmup + [100..220s] + 120s rec)
            t0_seg = float(item["t0"])
            i0 = max(0, int(round(t0_seg * FS_HZ)))
            n_samp = int(round(340.0 * FS_HZ))
            if i0 + n_samp <= len(target_seg.eeg1):
                e1_w = np.asarray(target_seg.eeg1[i0 : i0 + n_samp], dtype=np.float64)
                e2_w = np.asarray(target_seg.eeg2[i0 : i0 + n_samp], dtype=np.float64)
                t1_tr, t2_tr = _SimpleTrack(e1_w, 0.0), _SimpleTrack(e2_w, 0.0)
                fc = extract_eeg_only_feature_dict(t1_tr, t2_tr, 0.0, cid, cfg_d.macro_gap_s)
                fc_psd = dict(fc)
                fc_psd.update(build_dual_raw_psd_fields(t1_tr, t2_tr, 0.0, cfg_d.macro_gap_s))
                ref_out = infer_e30_from_eeg_dict(fc_psd, cfg_d)
                ref_c1 = np.asarray(ref_out["ch1"]["bis_raw"], dtype=np.float64)
                t_pc = np.asarray(fc["t_pc"], dtype=np.float64)

                # Depth transition delta of the clean undisturbed CH1 reference during [100..220s]
                b_100 = float(np.nanmedian(ref_c1[(t_pc >= 90.0) & (t_pc < 100.0)]))
                b_160 = float(np.nanmedian(ref_c1[(t_pc >= 155.0) & (t_pc < 165.0)]))
                b_220 = float(np.nanmedian(ref_c1[(t_pc >= 215.0) & (t_pc < 225.0)]))

                for dur_s in (60.0, 120.0):
                    t_end = 100.0 + dur_s
                    for ftype in ("F1_Flatline_Disconnect", "F4_ADC_Saturation", "F5_Electrocautery_HF"):
                        w1_f = _inject_fault_waveform(e1_w, ftype, 100.0, t_end, seed=50000 + cid * 10 + int(dur_s))
                        tf1 = _SimpleTrack(w1_f, 0.0)
                        ff = extract_eeg_only_feature_dict(tf1, t2_tr, 0.0, cid, cfg_d.macro_gap_s)
                        ff_psd = dict(ff)
                        ff_psd.update(build_dual_raw_psd_fields(tf1, t2_tr, 0.0, cfg_d.macro_gap_s))
                        oc = infer_e30_from_eeg_dict(ff, cfg_c)
                        od = infer_e30_from_eeg_dict(ff_psd, cfg_d)

                        mc_d = _eval_recovery_metrics_128hz(oc["bis_out"], oc["active_channel"], ref_c1, t_pc, t1_s=100.0, t2_s=t_end)
                        md_d = _eval_recovery_metrics_128hz(od["bis_out"], od["active_channel"], ref_c1, t_pc, t1_s=100.0, t2_s=t_end)
                        md_1 = _eval_recovery_metrics_128hz(
                            od["ch1"]["bis_raw"], np.where(np.isfinite(od["ch1"]["bis_raw"]) & od["ch1"]["valid"], 1, 0), ref_c1, t_pc, t1_s=100.0, t2_s=t_end
                        )
                        long_stress.append(
                            {
                                "caseid": cid,
                                "group": item["group"],
                                "dur_s": dur_s,
                                "fault": ftype,
                                "ref_b_100": b_100,
                                "ref_b_end": b_160 if dur_s == 60.0 else b_220,
                                "shift_during_fault": (b_160 - b_100) if dur_s == 60.0 else (b_220 - b_100),
                                "e30c_dual": mc_d,
                                "e30d_dual": md_d,
                                "e30d_1ch": md_1,
                            }
                        )

    return {"consistency": cons_rec, "long_stress": long_stress}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    manifest = json.loads((CACHE_V1_DEFAULT / "manifest.json").read_text(encoding="utf-8"))
    # Strict guard: ONLY train split read in E30-D.1
    train_ids = [int(x) for x in manifest["splits"]["train"]]

    chosen = _select_diverse_train_cases(train_ids)
    print(f"[E30-D.1] Selected {len(chosen)} diverse Train cases: {[c['caseid'] for c in chosen]}")

    case_outputs: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_eval_one_vital_case, item) for item in chosen]
        for fu in as_completed(futs):
            case_outputs.append(fu.result())

    # Aggregate Check 1 (60s & 120s faults under Induction & Emergence depth shift)
    long_recs: List[Dict[str, Any]] = []
    cons_recs: List[Dict[str, Any]] = []
    for co in case_outputs:
        cons_recs.append(co["consistency"])
        long_recs.extend(co["long_stress"])

    print("\n=== CHECK 1: 60s & 120s Faults Under Active Anesthesia State Change (Train Only) ===")
    check1_summary: Dict[str, Any] = {}
    for dur in (60.0, 120.0):
        check1_summary[f"{int(dur)}s"] = {}
        for ftype in ("F1_Flatline_Disconnect", "F4_ADC_Saturation", "F5_Electrocautery_HF"):
            sub = [r for r in long_recs if r["dur_s"] == dur and r["fault"] == ftype]
            if not sub:
                continue
            shifts = [abs(r["shift_during_fault"]) for r in sub]
            agg = {
                "n": len(sub),
                "mean_abs_shift_bis": float(np.mean(shifts)),
                "e30c_dual_rec5": float(np.nanmean([r["e30c_dual"]["rec5_mae"] for r in sub])),
                "e30c_dual_rec10": float(np.nanmean([r["e30c_dual"]["rec10_mae"] for r in sub])),
                "e30c_dual_rec20": float(np.nanmean([r["e30c_dual"]["rec20_mae"] for r in sub])),
                "e30c_dual_rec30": float(np.nanmean([r["e30c_dual"]["rec30_mae"] for r in sub])),
                "e30d_dual_rec5": float(np.nanmean([r["e30d_dual"]["rec5_mae"] for r in sub])),
                "e30d_dual_rec10": float(np.nanmean([r["e30d_dual"]["rec10_mae"] for r in sub])),
                "e30d_dual_rec20": float(np.nanmean([r["e30d_dual"]["rec20_mae"] for r in sub])),
                "e30d_dual_rec30": float(np.nanmean([r["e30d_dual"]["rec30_mae"] for r in sub])),
                "e30d_dual_cov30": float(np.mean([r["e30d_dual"]["rec30_cov_pct"] for r in sub])),
                "e30d_1ch_rec5": float(np.nanmean([r["e30d_1ch"]["rec5_mae"] for r in sub])),
                "e30d_1ch_rec10": float(np.nanmean([r["e30d_1ch"]["rec10_mae"] for r in sub])),
                "e30d_1ch_rec30": float(np.nanmean([r["e30d_1ch"]["rec30_mae"] for r in sub])),
                "e30c_j21_p95": float(np.percentile([r["e30c_dual"]["jump_2to1_max"] for r in sub if r["e30c_dual"]["jump_2to1_max"] is not None], 95)),
                "e30d_j21_p95": float(np.percentile([r["e30d_dual"]["jump_2to1_max"] for r in sub if r["e30d_dual"]["jump_2to1_max"] is not None], 95)),
                "e30d_ret_lat_med": float(np.median([r["e30d_dual"]["return_ch1_lat_s"] for r in sub if r["e30d_dual"]["return_ch1_lat_s"] is not None])),
            }
            check1_summary[f"{int(dur)}s"][ftype] = agg
            print(
                f"  [{int(dur):3d}s | {ftype:24s}] shift={agg['mean_abs_shift_bis']:.1f} | "
                f"E30C Dual rec5/10/20/30={agg['e30c_dual_rec5']:.2f}/{agg['e30c_dual_rec10']:.2f}/{agg['e30c_dual_rec20']:.2f}/{agg['e30c_dual_rec30']:.2f} (j21_p95={agg['e30c_j21_p95']:.1f}) | "
                f"E30D Dual={agg['e30d_dual_rec5']:.2f}/{agg['e30d_dual_rec10']:.2f}/{agg['e30d_dual_rec20']:.2f}/{agg['e30d_dual_rec30']:.2f} (j21_p95={agg['e30d_j21_p95']:.1f}, ret={agg['e30d_ret_lat_med']:.2f}s) | "
                f"E30D 1ch rec5/30={agg['e30d_1ch_rec5']:.2f}/{agg['e30d_1ch_rec30']:.2f}"
            )

    # Aggregate Check 2 (Raw 128Hz vs Precomputed NPZ Consistency)
    aligned = [c for c in cons_recs if c.get("aligned")]
    n_clean_tot = sum(c["n_clean_no_recent_art"] for c in aligned)
    n_warm_tot = sum(c["n_warm"] for c in aligned)
    d90_tot = sum(c["d90_n"] for c in aligned)
    ds15_tot = sum(c["ds15_n"] for c in aligned)
    check2_summary = {
        "n_cases_audited": len(aligned),
        "n_warm_epochs": int(n_warm_tot),
        "n_clean_no_recent_art_epochs": int(n_clean_tot),
        "clean_bis_mae": float(sum(c["bis_clean_mae"] * c["n_clean_no_recent_art"] for c in aligned) / max(n_clean_tot, 1)),
        "clean_bis_max_diff": float(max(c["bis_clean_max"] for c in aligned)),
        "all_warm_bis_mae": float(sum(c["bis_all_warm_mae"] * c["n_warm"] for c in aligned) / max(n_warm_tot, 1)),
        "sqi1_warm_mae": float(sum(c["sqi1_warm_mae"] * c["n_warm"] for c in aligned) / max(n_warm_tot, 1)),
        "sqi1_clean_mae": float(sum(c["sqi1_clean_mae"] * c["n_clean_no_recent_art"] for c in aligned) / max(n_clean_tot, 1)),
        "valid1_agree_pct": float(sum(c["valid1_agree_pct"] * c["n_warm"] for c in aligned) / max(n_warm_tot, 1)),
        "act_warm_agree_pct": float(sum(c["act_warm_agree_pct"] * c["n_warm"] for c in aligned) / max(n_warm_tot, 1)),
        "act_clean_agree_pct": float(sum(c["act_clean_agree_pct"] * c["n_clean_no_recent_art"] for c in aligned) / max(n_clean_tot, 1)),
        "d90_n": int(d90_tot),
        "d90_raw_mae_vs_dev": float(sum(c["d90_raw_mae_vs_dev"] * c["d90_n"] for c in aligned if c["d90_n"] > 0) / max(d90_tot, 1)),
        "d90_npz_mae_vs_dev": float(sum(c["d90_npz_mae_vs_dev"] * c["d90_n"] for c in aligned if c["d90_n"] > 0) / max(d90_tot, 1)),
        "ds15_n": int(ds15_tot),
        "ds15_raw_mae_vs_dev": float(sum(c["ds15_raw_mae_vs_dev"] * c["ds15_n"] for c in aligned if c["ds15_n"] > 0) / max(ds15_tot, 1)),
        "ds15_npz_mae_vs_dev": float(sum(c["ds15_npz_mae_vs_dev"] * c["ds15_n"] for c in aligned if c["ds15_n"] > 0) / max(ds15_tot, 1)),
    }
    print("\n=== CHECK 2: 128 Hz Raw Vital vs Precomputed NPZ Consistency ===")
    for k, v in check2_summary.items():
        print(f"  {k:32s}: {v}")

    # Check 3: Exact Lock SHA256 Fingerprint
    hashes = {rel: _sha256_file(ROOT / rel) for rel in LOCKED_CODE_AND_CONFIG_FILES}
    out_path = OUT_DIR_DEFAULT / "e30d1_engineering_check_results.json"
    save_json_clean(
        out_path,
        {
            "stage": "E30-D.1",
            "elapsed_s": float(time.time() - t0),
            "split_guard": {"train_only": True, "val_touched": False, "blind_touched": False},
            "selected_train_cases": chosen,
            "check1_long_fault_depth_shift": check1_summary,
            "check1_case_details": long_recs,
            "check2_raw_vs_npz_consistency": check2_summary,
            "check2_per_case": cons_recs,
            "check3_locked_sha256": hashes,
        },
    )
    print(f"\n[E30-D.1 Complete] Saved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
