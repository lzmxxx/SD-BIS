"""Comprehensive read-only empirical audits and reproducibility manifest generator
for the BSPC Major Revision of SD-BIS.

Zero locked parameters, locked modules, or evaluation caches are altered.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if VITALDB_WHEEL.exists() and str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

import vitaldb  # noqa: E402

from bis_reconstruction.core.e30_pipeline import infer_e30_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.e30d_cache import build_dual_raw_psd_fields  # noqa: E402
from bis_reconstruction.core.e31_pipeline import E31Config, infer_e31_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.e32_pipeline import E32Config, infer_e32_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict  # noqa: E402
from bis_reconstruction.core.ingest_timebase import stitch_dual_eeg_segments  # noqa: E402
from bis_reconstruction.core.mixer_e14 import e14_mixer  # noqa: E402
from bis_reconstruction.core.mixer_original import mixer_connor_original  # noqa: E402
from bis_reconstruction.core.spectral_features import COL_IDX, FLAG_BITS  # noqa: E402
from bis_reconstruction.experiments.e30b_sqi_audit import FS_HZ, _SimpleTrack, _inject_fault_waveform  # noqa: E402
from bis_reconstruction.experiments.e30c_gating_audit import COLS_UNION  # noqa: E402
from bis_reconstruction.experiments.e30e_independent_validation import load_locked_e30d_config  # noqa: E402
from bis_reconstruction.experiments.e31_calibration_and_audit import _resolve_vital_dir  # noqa: E402

PAPER_DIR = ROOT / "bis_reconstruction" / "paper_bspc"
REPORT_E32_DIR = ROOT / "bis_reconstruction" / "reports" / "e32"
E32_CFG_PATH = ROOT / "bis_reconstruction" / "configs" / "e32_config.json"
E31_CFG_PATH = ROOT / "bis_reconstruction" / "configs" / "e31_config.json"
V1_FEAT_DIR = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1" / "features"
V1_MAN_PATH = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1" / "manifest.json"
BLIND_MAN_PATH = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1_e20_blind" / "manifest.json"
HO_FEAT_DIR = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1_e32_holdout300" / "features"
HO_MAN_PATH = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1_e32_holdout300" / "manifest.json"

AUDIT_JSON_PATH = PAPER_DIR / "major_revision_audit.json"
MANIFEST_OUT_PATH = PAPER_DIR / "reproducibility_manifest.json"

EXTRA_COLS = ["bis_nearest", "dt_bis_asof", "dev_emg"]
ALL_LOAD_COLS = list(dict.fromkeys([*COLS_UNION, *EXTRA_COLS]))
SEL_FULL_IDX = np.asarray([COL_IDX[c] for c in ALL_LOAD_COLS], dtype=np.int64)

LAG_SHIFTS_S = [-10.0, -5.0, -3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
WARMUP_HORIZONS_S = [15.0, 30.0, 63.0, 150.0]
STRATA_KEYS = ("D90_ALL", "DSQI15_ALL", "WARM_ALL", "LOW_DEV_SQI_15_75", "HIGH_HF_EMG_DS15", "BSR_GENUINE")


def _load_full_case(feat_dir: Path, cid: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    npz_path = feat_dir / f"{int(cid):04d}.npz"
    with np.load(npz_path, allow_pickle=False) as z:
        x_sel = z["x"][:, SEL_FULL_IDX]
        flags = np.asarray(z["flags"], dtype=np.uint32)
        t_mat = np.asarray(z["time"], dtype=np.float64)
        seg = np.asarray(z["seg_id"], dtype=np.int32)
    n = len(seg)
    feats: Dict[str, Any] = {
        "caseid": np.full(n, int(cid), dtype=np.int32),
        "seg": seg,
        "t_pc": t_mat[:, 0].astype(np.float64, copy=False),
        "seg_elapsed_s": t_mat[:, 1].astype(np.float64, copy=False),
        "flags": flags,
        "flag_bits": dict(FLAG_BITS),
    }
    for j, cname in enumerate(ALL_LOAD_COLS):
        feats[cname] = x_sel[:, j].astype(np.float64, copy=False)
    ev = {
        "bis": feats["bis"],
        "bis_nearest": feats["bis_nearest"],
        "dt_bis_asof": feats["dt_bis_asof"],
        "dev_sqi": feats["dev_sqi"],
        "dev_sr": feats["dev_sr"],
        "dev_emg": feats["dev_emg"],
    }
    return feats, ev


def _shift_within_segments(arr: np.ndarray, seg: np.ndarray, step_epochs: int) -> np.ndarray:
    """Shift prediction index by `step_epochs` within contiguous segments (step > 0 means pred[i + k] vs ref[i])."""
    n = len(arr)
    if step_epochs == 0:
        return arr.copy()
    out = np.full(n, np.nan, dtype=np.float64)
    edges = np.flatnonzero(seg[1:] != seg[:-1]) + 1
    bounds = np.r_[0, edges, n]
    for s, e in zip(bounds[:-1], bounds[1:]):
        seg_len = int(e - s)
        if seg_len <= abs(step_epochs):
            continue
        if step_epochs > 0:
            out[s : e - step_epochs] = arr[s + step_epochs : e]
        else:
            k = -step_epochs
            out[s + k : e] = arr[s : e - k]
    return out


def _holdout_worker(cids: List[int]) -> Dict[str, Any]:
    cfg_d = load_locked_e30d_config(verify_sha256=False)
    cfg_31 = E31Config.from_json(E31_CFG_PATH)
    cfg_32 = E32Config.from_json(E32_CFG_PATH)
    e14_consts = cfg_32.e28_cfg.build_e14_constants(cfg_32.locked_v2_cfg)

    cfg_no_emg = replace(cfg_32, emg_env_cfg=replace(cfg_32.emg_env_cfg, enable_p47_window_align=False))
    cfg_no_bsr = replace(
        cfg_32,
        bsr_mixer_cfg=replace(cfg_32.bsr_mixer_cfg, bsr_low_amp_guard_enabled=False, bsr_awake_clear_enabled=False),
    )
    cfg_no_damp = replace(cfg_32, bsr_mixer_cfg=replace(cfg_32.bsr_mixer_cfg, enable_transient_art_damping=False))

    model_names = (
        "M0_OpenIBIS",
        "M1_RecalCurves",
        "M2_SingleChBase",
        "M3_SingleChEnv",
        "M4_DualChRaw",
        "M5_DualChCoupled",
        "M6_SD_BIS",
        "LOO_NoEmgEnv",
        "LOO_NoBsrGuard",
        "LOO_NoArtDamp",
    )

    # Accumulators [model][stratum] = [n_mask, n_valid, sae, sse]
    acc = {m: {s: [0, 0, 0.0, 0.0] for s in STRATA_KEYS} for m in model_names}
    # False blanking & cause counts on D90_ALL for M6_SD_BIS & M4_DualChRaw & M2_SingleChBase
    fb_stats = {
        "d90_total": 0,
        "M2_SingleChBase_nan": 0,
        "M4_DualChRaw_nan": 0,
        "M6_SD_BIS_nan": 0,
        "e32_ch1_fail_causes": {
            "line50_60": 0,
            "hf_noise": 0,
            "low_amp_or_open": 0,
            "repeat_freeze": 0,
            "transient_to_fail_or_dc": 0,
        },
        "e32_both_fail_causes": {
            "line50_60": 0,
            "hf_noise": 0,
            "low_amp_or_open": 0,
            "repeat_freeze": 0,
            "other": 0,
        },
    }
    ep_counts = {
        "total_epochs": 0,
        "seg_lt_15s": 0,
        "seg_ge_15s_all": 0,
        "seg_ge_15s_bis_nan": 0,
        "post_warmup_valid_bis": 0,
    }

    # Alignment: [asof_vs_nearest][stratum] = [n, sae, se]
    align_acc = {
        mode: {s: [0, 0.0, 0.0] for s in ("D90_ALL", "DSQI15_ALL", "WARM_ALL", "BSR_GENUINE")}
        for mode in ("causal_asof", "nearest", "openibis_asof", "openibis_nearest")
    }
    dt_asof_hist_samples: List[np.ndarray] = []

    # Lag shifts: [dt_s][stratum] = [n, sae]
    lag_acc = {dt_s: {s: [0, 0.0] for s in ("D90_ALL", "DSQI15_ALL")} for dt_s in LAG_SHIFTS_S}

    # Warmup horizons: [W][stratum] = [n, sae]
    warm_acc = {w: {s: [0, 0.0] for s in ("D90_ALL", "DSQI15_ALL", "WARM_ALL", "BSR_GENUINE")} for w in WARMUP_HORIZONS_S}

    # EMG verification (DSQI15_ALL) + line50_60 stratification
    # Pearson moments: x, y, x2, y2, xy, n
    emg_corr_acc = {
        grp: {var: [0, 0.0, 0.0, 0.0, 0.0, 0.0] for var in ("p47_raw", "p47_env")}
        for grp in ("ALL_DS15", "LOW_LINE_LT5", "HIGH_LINE_GE5")
    }
    emg_spearman_sub = {grp: {"p47_raw": [], "p47_env": [], "dev_emg": []} for grp in ("ALL_DS15", "LOW_LINE_LT5", "HIGH_LINE_GE5")}
    emg_line_strata = {
        sub: {mod: [0, 0.0, 0.0] for mod in ("M6_SD_BIS", "LOO_NoEmgEnv")}
        for sub in ("HIGH_EMG_LOW_LINE", "HIGH_EMG_HIGH_LINE", "LOW_SQI_LOW_LINE", "LOW_SQI_HIGH_LINE")
    }

    for cid in cids:
        feats, ev = _load_full_case(HO_FEAT_DIR, cid)
        bis = ev["bis"]
        bis_near = ev["bis_nearest"]
        dt_asof = ev["dt_bis_asof"]
        dsqi = ev["dev_sqi"]
        dsr = ev["dev_sr"]
        demg = ev["dev_emg"]
        seg = feats["seg"]
        seg_t = feats["seg_elapsed_s"]

        n = len(bis)
        fin_bis = np.isfinite(bis)
        lt15 = seg_t < 15.0
        ge15 = ~lt15
        ep_counts["total_epochs"] += n
        ep_counts["seg_lt_15s"] += int(np.sum(lt15))
        ep_counts["seg_ge_15s_all"] += int(np.sum(ge15))
        ep_counts["seg_ge_15s_bis_nan"] += int(np.sum(ge15 & (~fin_bis)))
        ep_counts["post_warmup_valid_bis"] += int(np.sum(ge15 & fin_bis))

        ob_ch1 = np.asarray(
            mixer_connor_original(feats["c1_ob_ch1"], feats["c2_ob_ch1"], feats["c3_ob_ch1"], feats["openbsr_ch1"])["final"],
            dtype=np.float64,
        )
        m1_ch1 = np.asarray(
            e14_mixer(
                feats["c1_ob_ch1"], feats["c2_ob_ch1"], feats["c3_ob_ch1"], feats["openbsr_ch1"],
                feats["pow_47_63_db_ch1"], e14_consts,
                use_emg_deconv=False, use_bsr_comp_nl=False, use_calibrated_curves=True, use_soft_gate=True,
            )["final"],
            dtype=np.float64,
        )

        out_d = infer_e30_from_eeg_dict(feats, cfg_d)
        out_31 = infer_e31_from_eeg_dict(feats, cfg_31)
        out_32 = infer_e32_from_eeg_dict(feats, cfg_32)
        out_ne = infer_e32_from_eeg_dict(feats, cfg_no_emg)
        out_nb = infer_e32_from_eeg_dict(feats, cfg_no_bsr)
        out_nd = infer_e32_from_eeg_dict(feats, cfg_no_damp)

        preds = {
            "M0_OpenIBIS": ob_ch1,
            "M1_RecalCurves": m1_ch1,
            "M2_SingleChBase": np.asarray(out_d["ch1"]["bis_raw"], dtype=np.float64),
            "M3_SingleChEnv": np.asarray(out_32["ch1"]["bis_raw"], dtype=np.float64),
            "M4_DualChRaw": np.asarray(out_d["bis_out"], dtype=np.float64),
            "M5_DualChCoupled": np.asarray(out_31["bis_out"], dtype=np.float64),
            "M6_SD_BIS": np.asarray(out_32["bis_out"], dtype=np.float64),
            "LOO_NoEmgEnv": np.asarray(out_ne["bis_out"], dtype=np.float64),
            "LOO_NoBsrGuard": np.asarray(out_nb["bis_out"], dtype=np.float64),
            "LOO_NoArtDamp": np.asarray(out_nd["bis_out"], dtype=np.float64),
        }

        warm = ge15 & fin_bis
        d90 = fin_bis & np.isfinite(dsqi) & (dsqi > 90.0)
        ds15 = fin_bis & np.isfinite(dsqi) & (dsqi >= 15.0)
        low_sqi = ds15 & (dsqi < 75.0)
        p47_1 = feats["pow_47_63_db_ch1"]
        hf_1 = feats["hf_47_63_frac_ch1"]
        line_1 = feats["line50_60_frac_ch1"]
        high_hf = ds15 & ((p47_1 > -10.0) | (hf_1 >= 0.15))
        bsr_gen = ds15 & np.isfinite(dsr) & (dsr >= 5.0)

        masks = {
            "D90_ALL": d90,
            "DSQI15_ALL": ds15,
            "WARM_ALL": warm,
            "LOW_DEV_SQI_15_75": low_sqi,
            "HIGH_HF_EMG_DS15": high_hf,
            "BSR_GENUINE": bsr_gen,
        }

        for mname, pr in preds.items():
            fin_p = np.isfinite(pr)
            for sname, smask in masks.items():
                n_m = int(np.sum(smask))
                vm = smask & fin_p
                nv = int(np.sum(vm))
                acc[mname][sname][0] += n_m
                acc[mname][sname][1] += nv
                if nv > 0:
                    err = pr[vm] - bis[vm]
                    acc[mname][sname][2] += float(np.sum(np.abs(err)))
                    acc[mname][sname][3] += float(np.sum(err))

        # High-SQI False Blanking Audit
        fb_stats["d90_total"] += int(np.sum(d90))
        fb_stats["M2_SingleChBase_nan"] += int(np.sum(d90 & (~np.isfinite(preds["M2_SingleChBase"]))))
        fb_stats["M4_DualChRaw_nan"] += int(np.sum(d90 & (~np.isfinite(preds["M4_DualChRaw"]))))
        m6_nan = d90 & (~np.isfinite(preds["M6_SD_BIS"]))
        fb_stats["M6_SD_BIS_nan"] += int(np.sum(m6_nan))

        if np.any(m6_nan):
            std1 = feats["std_2s_ch1"][m6_nan]
            rep1 = feats["repeat_frac_ch1"][m6_nan]
            ln1 = line_1[m6_nan]
            hf1m = hf_1[m6_nan]
            is_ln = ln1 > 0.26
            is_hf = (~is_ln) & (hf1m > 0.30)
            is_rep = (~is_ln) & (~is_hf) & (rep1 > 0.35)
            is_la = (~is_ln) & (~is_hf) & (~is_rep) & (std1 < 1.9)
            is_oth = (~is_ln) & (~is_hf) & (~is_rep) & (~is_la)
            fb_stats["e32_both_fail_causes"]["line50_60"] += int(np.sum(is_ln))
            fb_stats["e32_both_fail_causes"]["hf_noise"] += int(np.sum(is_hf))
            fb_stats["e32_both_fail_causes"]["repeat_freeze"] += int(np.sum(is_rep))
            fb_stats["e32_both_fail_causes"]["low_amp_or_open"] += int(np.sum(is_la))
            fb_stats["e32_both_fail_causes"]["other"] += int(np.sum(is_oth))

        ch1_bad_d90 = d90 & (~np.isfinite(out_32["ch1"]["bis_raw"]) | (np.asarray(out_32["ch1"]["channel_state"]) == 2))
        if np.any(ch1_bad_d90):
            std1 = feats["std_2s_ch1"][ch1_bad_d90]
            rep1 = feats["repeat_frac_ch1"][ch1_bad_d90]
            ln1 = line_1[ch1_bad_d90]
            hf1m = hf_1[ch1_bad_d90]
            is_ln = ln1 > 0.26
            is_hf = (~is_ln) & (hf1m > 0.30)
            is_rep = (~is_ln) & (~is_hf) & (rep1 > 0.35)
            is_la = (~is_ln) & (~is_hf) & (~is_rep) & (std1 < 1.9)
            is_oth = (~is_ln) & (~is_hf) & (~is_rep) & (~is_la)
            fb_stats["e32_ch1_fail_causes"]["line50_60"] += int(np.sum(is_ln))
            fb_stats["e32_ch1_fail_causes"]["hf_noise"] += int(np.sum(is_hf))
            fb_stats["e32_ch1_fail_causes"]["repeat_freeze"] += int(np.sum(is_rep))
            fb_stats["e32_ch1_fail_causes"]["low_amp_or_open"] += int(np.sum(is_la))
            fb_stats["e32_ch1_fail_causes"]["transient_to_fail_or_dc"] += int(np.sum(is_oth))

        # Causal vs Nearest Time Alignment
        e32_p = preds["M6_SD_BIS"]
        fin_dt = d90 & np.isfinite(dt_asof)
        if np.any(fin_dt):
            dt_asof_hist_samples.append(dt_asof[fin_dt][::25].astype(np.float32))
        for sname in ("D90_ALL", "DSQI15_ALL", "WARM_ALL", "BSR_GENUINE"):
            if sname == "WARM_ALL":
                m_c = ge15 & fin_bis & np.isfinite(e32_p)
                m_n = ge15 & np.isfinite(bis_near) & np.isfinite(e32_p)
                mo_c = ge15 & fin_bis & np.isfinite(ob_ch1)
                mo_n = ge15 & np.isfinite(bis_near) & np.isfinite(ob_ch1)
            elif sname == "D90_ALL":
                m_c = fin_bis & np.isfinite(dsqi) & (dsqi > 90.0) & np.isfinite(e32_p)
                m_n = np.isfinite(bis_near) & np.isfinite(dsqi) & (dsqi > 90.0) & np.isfinite(e32_p)
                mo_c = fin_bis & np.isfinite(dsqi) & (dsqi > 90.0) & np.isfinite(ob_ch1)
                mo_n = np.isfinite(bis_near) & np.isfinite(dsqi) & (dsqi > 90.0) & np.isfinite(ob_ch1)
            elif sname == "DSQI15_ALL":
                m_c = fin_bis & np.isfinite(dsqi) & (dsqi >= 15.0) & np.isfinite(e32_p)
                m_n = np.isfinite(bis_near) & np.isfinite(dsqi) & (dsqi >= 15.0) & np.isfinite(e32_p)
                mo_c = fin_bis & np.isfinite(dsqi) & (dsqi >= 15.0) & np.isfinite(ob_ch1)
                mo_n = np.isfinite(bis_near) & np.isfinite(dsqi) & (dsqi >= 15.0) & np.isfinite(ob_ch1)
            else:
                m_c = fin_bis & np.isfinite(dsqi) & (dsqi >= 15.0) & np.isfinite(dsr) & (dsr >= 5.0) & np.isfinite(e32_p)
                m_n = np.isfinite(bis_near) & np.isfinite(dsqi) & (dsqi >= 15.0) & np.isfinite(dsr) & (dsr >= 5.0) & np.isfinite(e32_p)
                mo_c = fin_bis & np.isfinite(dsqi) & (dsqi >= 15.0) & np.isfinite(dsr) & (dsr >= 5.0) & np.isfinite(ob_ch1)
                mo_n = np.isfinite(bis_near) & np.isfinite(dsqi) & (dsqi >= 15.0) & np.isfinite(dsr) & (dsr >= 5.0) & np.isfinite(ob_ch1)

            for lbl, mk, pd_v, rf_v in (
                ("causal_asof", m_c, e32_p, bis),
                ("nearest", m_n, e32_p, bis_near),
                ("openibis_asof", mo_c, ob_ch1, bis),
                ("openibis_nearest", mo_n, ob_ch1, bis_near),
            ):
                if np.any(mk):
                    d_v = pd_v[mk] - rf_v[mk]
                    align_acc[lbl][sname][0] += int(len(d_v))
                    align_acc[lbl][sname][1] += float(np.sum(np.abs(d_v)))
                    align_acc[lbl][sname][2] += float(np.sum(d_v))

        # Lag sweep across segments
        for dt_s in LAG_SHIFTS_S:
            k_ep = int(round(dt_s * 2.0))
            p_sh = _shift_within_segments(e32_p, seg, k_ep)
            for sname in ("D90_ALL", "DSQI15_ALL"):
                vm = masks[sname] & np.isfinite(p_sh)
                if np.any(vm):
                    lag_acc[dt_s][sname][0] += int(np.sum(vm))
                    lag_acc[dt_s][sname][1] += float(np.sum(np.abs(p_sh[vm] - bis[vm])))

        # Warmup horizon sensitivity
        for w_s in WARMUP_HORIZONS_S:
            hw = seg_t >= w_s
            for sname in ("D90_ALL", "DSQI15_ALL", "WARM_ALL", "BSR_GENUINE"):
                vm = masks[sname] & hw & np.isfinite(e32_p)
                if np.any(vm):
                    warm_acc[w_s][sname][0] += int(np.sum(vm))
                    warm_acc[w_s][sname][1] += float(np.sum(np.abs(e32_p[vm] - bis[vm])))

        # EMG validation against commercial dev_emg & 50/60 Hz stratification
        p47_env_1 = np.asarray(out_32["ch1"]["p47_eff"], dtype=np.float64)
        base_emg = ds15 & np.isfinite(demg) & np.isfinite(p47_1) & np.isfinite(p47_env_1)
        g_masks = {
            "ALL_DS15": base_emg,
            "LOW_LINE_LT5": base_emg & (line_1 < 0.05),
            "HIGH_LINE_GE5": base_emg & (line_1 >= 0.05),
        }
        for grp, gm in g_masks.items():
            if not np.any(gm):
                continue
            y_ref = demg[gm]
            for vname, x_arr in (("p47_raw", p47_1[gm]), ("p47_env", p47_env_1[gm])):
                st = emg_corr_acc[grp][vname]
                st[0] += int(len(x_arr))
                st[1] += float(np.sum(x_arr))
                st[2] += float(np.sum(y_ref))
                st[3] += float(np.sum(x_arr * x_arr))
                st[4] += float(np.sum(y_ref * y_ref))
                st[5] += float(np.sum(x_arr * y_ref))
            emg_spearman_sub[grp]["p47_raw"].append(p47_1[gm][::20].astype(np.float32))
            emg_spearman_sub[grp]["p47_env"].append(p47_env_1[gm][::20].astype(np.float32))
            emg_spearman_sub[grp]["dev_emg"].append(y_ref[::20].astype(np.float32))

        ls_masks = {
            "HIGH_EMG_LOW_LINE": high_hf & (line_1 < 0.05),
            "HIGH_EMG_HIGH_LINE": high_hf & (line_1 >= 0.05),
            "LOW_SQI_LOW_LINE": low_sqi & (line_1 < 0.05),
            "LOW_SQI_HIGH_LINE": low_sqi & (line_1 >= 0.05),
        }
        for sname, sm in ls_masks.items():
            for mname, pr in (("M6_SD_BIS", e32_p), ("LOO_NoEmgEnv", preds["LOO_NoEmgEnv"])):
                vm = sm & np.isfinite(pr)
                if np.any(vm):
                    dv = pr[vm] - bis[vm]
                    emg_line_strata[sname][mname][0] += int(len(dv))
                    emg_line_strata[sname][mname][1] += float(np.sum(np.abs(dv)))
                    emg_line_strata[sname][mname][2] += float(np.sum(dv))

    return {
        "acc": acc,
        "fb_stats": fb_stats,
        "ep_counts": ep_counts,
        "align_acc": align_acc,
        "dt_asof_sub": np.concatenate(dt_asof_hist_samples) if dt_asof_hist_samples else np.empty(0, dtype=np.float32),
        "lag_acc": lag_acc,
        "warm_acc": warm_acc,
        "emg_corr_acc": emg_corr_acc,
        "emg_spearman_sub": {
            g: {k: np.concatenate(v) if v else np.empty(0, dtype=np.float32) for k, v in d.items()}
            for g, d in emg_spearman_sub.items()
        },
        "emg_line_strata": emg_line_strata,
    }


def _val_sensitivity_worker(cids: List[int]) -> Dict[str, Any]:
    cfg_base = E32Config.from_json(E32_CFG_PATH)
    tau_grid = [5.0, 10.0, 20.0, 30.0, 45.0, 60.0]
    margin_grid = [8.0, 12.0, 16.0, 20.0, 24.0]

    tau_acc = {tau: {s: [0, 0.0] for s in ("D90_ALL", "DSQI15_ALL", "LOW_DEV_SQI_15_75", "BSR_GENUINE")} for tau in tau_grid}
    mar_acc = {m: {"ds15_n": 0, "ds15_sae": 0.0, "sw12": 0, "warm_n": 0, "bh_n": 0, "bh_ch2": 0} for m in margin_grid}

    for cid in cids:
        feats, ev = _load_full_case(V1_FEAT_DIR, cid)
        bis, dsqi, dsr = ev["bis"], ev["dev_sqi"], ev["dev_sr"]
        seg, seg_t = feats["seg"], feats["seg_elapsed_s"]
        fin_bis = np.isfinite(bis)
        warm = (seg_t >= 15.0) & fin_bis
        d90 = fin_bis & np.isfinite(dsqi) & (dsqi > 90.0)
        ds15 = fin_bis & np.isfinite(dsqi) & (dsqi >= 15.0)
        low_sqi = ds15 & (dsqi < 75.0)
        bsr_gen = ds15 & np.isfinite(dsr) & (dsr >= 5.0)
        s_masks = {"D90_ALL": d90, "DSQI15_ALL": ds15, "LOW_DEV_SQI_15_75": low_sqi, "BSR_GENUINE": bsr_gen}

        for tau in tau_grid:
            c_tau = cfg_base if abs(tau - 30.0) < 1e-6 else replace(cfg_base, emg_env_cfg=replace(cfg_base.emg_env_cfg, p47_env_tau_down_sec=tau))
            out = infer_e32_from_eeg_dict(feats, c_tau)
            pr = np.asarray(out["bis_out"], dtype=np.float64)
            for sname, sm in s_masks.items():
                vm = sm & np.isfinite(pr)
                if np.any(vm):
                    tau_acc[tau][sname][0] += int(np.sum(vm))
                    tau_acc[tau][sname][1] += float(np.sum(np.abs(pr[vm] - bis[vm])))

        for margin in margin_grid:
            c_m = cfg_base if abs(margin - 16.0) < 1e-6 else replace(cfg_base, selection=replace(cfg_base.selection, fallback_sqi_margin=margin))
            out = infer_e32_from_eeg_dict(feats, c_m)
            pr = np.asarray(out["bis_out"], dtype=np.float64)
            act = np.asarray(out["active_channel"], dtype=np.int8)
            ch1_n = np.asarray(out["ch1"]["channel_state"], dtype=np.int8) == 0
            ch2_n = np.asarray(out["ch2"]["channel_state"], dtype=np.int8) == 0
            bh = warm & ch1_n & ch2_n
            vm15 = ds15 & np.isfinite(pr)
            if np.any(vm15):
                mar_acc[margin]["ds15_n"] += int(np.sum(vm15))
                mar_acc[margin]["ds15_sae"] += float(np.sum(np.abs(pr[vm15] - bis[vm15])))
            mar_acc[margin]["warm_n"] += int(np.sum(warm))
            mar_acc[margin]["bh_n"] += int(np.sum(bh))
            mar_acc[margin]["bh_ch2"] += int(np.sum(bh & (act == 2)))
            edges = (seg[1:] == seg[:-1])
            sw12 = int(np.sum(warm[1:] & warm[:-1] & edges & (act[:-1] == 1) & (act[1:] == 2)))
            mar_acc[margin]["sw12"] += sw12

    return {"tau_acc": tau_acc, "mar_acc": mar_acc}


def run_holdout_128hz_detection_and_correlated_faults() -> Dict[str, Any]:
    ho_rep = json.loads((REPORT_E32_DIR / "e32_holdout300_results.json").read_text(encoding="utf-8"))
    chosen = [int(c) for c in ho_rep["nas_128hz_check"]["chosen_caseids"]]
    cfg_32 = E32Config.from_json(E32_CFG_PATH)
    vital_dir = _resolve_vital_dir()

    single_faults = ("F1_Flatline_Disconnect", "F4_ADC_Saturation", "F5_Electrocautery_HF", "F7_Periodic_Pulse")
    buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in (*single_faults, "S2_Async_Dual", "C_cau_CorrBilateral", "C_line_CorrBilateral")}

    t0 = time.time()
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
                        found = (sg, i0)
                        break
            if found is not None:
                break
        if found is None:
            # Fallback to any clean >=190s segment
            for sg in segments:
                if len(sg.eeg1) >= int(190 * FS_HZ):
                    found = (sg, 0)
                    break
        if found is None:
            continue

        sg, i0 = found
        e1 = np.asarray(sg.eeg1[i0 : i0 + int(190 * FS_HZ)], dtype=np.float64)
        e2 = np.asarray(sg.eeg2[i0 : i0 + int(190 * FS_HZ)], dtype=np.float64)
        t1_c, t2_c = _SimpleTrack(e1, 0.0), _SimpleTrack(e2, 0.0)
        fc = extract_eeg_only_feature_dict(t1_c, t2_c, 0.0, cid, cfg_32.macro_gap_s)
        fc.update(build_dual_raw_psd_fields(t1_c, t2_c, 0.0, cfg_32.macro_gap_s))
        ref_32 = infer_e32_from_eeg_dict(fc, cfg_32)["ch1"]["bis_raw"]
        t_pc = fc["t_pc"]

        fault_win = (t_pc >= 70.0) & (t_pc <= 100.0)
        core = (t_pc >= 74.0) & (t_pc <= 98.0)
        rec = (t_pc > 100.0) & (t_pc <= 130.0)

        def _eval_fault(w1: np.ndarray, w2: np.ndarray, expect_dual: bool) -> Dict[str, Any]:
            tf1, tf2 = _SimpleTrack(w1, 0.0), _SimpleTrack(w2, 0.0)
            ff = extract_eeg_only_feature_dict(tf1, tf2, 0.0, cid, cfg_32.macro_gap_s)
            ff.update(build_dual_raw_psd_fields(tf1, tf2, 0.0, cfg_32.macro_gap_s))
            o32 = infer_e32_from_eeg_dict(ff, cfg_32)
            ob = np.asarray(
                mixer_connor_original(ff["c1_ob_ch1"], ff["c2_ob_ch1"], ff["c3_ob_ch1"], ff["openbsr_ch1"])["final"],
                dtype=np.float64,
            )
            act = np.asarray(o32["active_channel"], dtype=np.int8)
            bis_o = np.asarray(o32["bis_out"], dtype=np.float64)

            if expect_dual:
                det_mask = fault_win & (act == 0)
                miss_mask = core & (act != 0)
                blank_pct = float(np.mean(act[core] == 0) * 100.0)
            else:
                det_mask = fault_win & (act != 1)
                miss_mask = core & (act == 1)
                blank_pct = float(np.mean(act[core] == 0) * 100.0)

            lat_s = float(t_pc[np.flatnonzero(det_mask)[0]] - 70.0) if np.any(det_mask) else 30.0
            miss_pct = float(np.mean(miss_mask) * 100.0)
            rec_ok = rec & np.isfinite(bis_o) & np.isfinite(ref_32)
            rec_mae = float(np.mean(np.abs(bis_o[rec_ok] - ref_32[rec_ok]))) if np.any(rec_ok) else float("nan")
            ob_ok = core & np.isfinite(ob) & np.isfinite(ref_32)
            ob_mae = float(np.mean(np.abs(ob[ob_ok] - ref_32[ob_ok]))) if np.any(ob_ok) else float("nan")
            return {
                "caseid": cid,
                "detect_lat_s": lat_s,
                "missed_pct": miss_pct,
                "blank_pct": blank_pct,
                "rec30_mae": rec_mae,
                "openibis_fault_mae": ob_mae,
            }

        for ft in single_faults:
            w1 = _inject_fault_waveform(e1, ft, 70.0, 100.0, seed=71000 + cid * 10)
            buckets[ft].append(_eval_fault(w1, e2, expect_dual=False))

        w1_s2 = _inject_fault_waveform(e1, "F1_Flatline_Disconnect", 70.0, 100.0, seed=72000 + cid * 10)
        w2_s2 = _inject_fault_waveform(e2, "F5_Electrocautery_HF", 70.0, 100.0, seed=72001 + cid * 10)
        buckets["S2_Async_Dual"].append(_eval_fault(w1_s2, w2_s2, expect_dual=True))

        # Identical correlated HF electrocautery burst simultaneously on CH1 & CH2
        w1_cc = _inject_fault_waveform(e1, "F5_Electrocautery_HF", 70.0, 100.0, seed=73000 + cid * 10)
        w2_cc = _inject_fault_waveform(e2, "F5_Electrocautery_HF", 70.0, 100.0, seed=73000 + cid * 10)
        buckets["C_cau_CorrBilateral"].append(_eval_fault(w1_cc, w2_cc, expect_dual=True))

        # Synchronized bilateral 60 Hz mains surge simultaneously on CH1 & CH2
        w1_cl = _inject_fault_waveform(e1, "F6_Powerline_60Hz", 70.0, 100.0, seed=74000 + cid * 10)
        w2_cl = _inject_fault_waveform(e2, "F6_Powerline_60Hz", 70.0, 100.0, seed=74000 + cid * 10)
        buckets["C_line_CorrBilateral"].append(_eval_fault(w1_cl, w2_cl, expect_dual=True))

    summary = {}
    for k, rows in buckets.items():
        lats = [r["detect_lat_s"] for r in rows]
        misses = [r["missed_pct"] for r in rows]
        blanks = [r["blank_pct"] for r in rows]
        recs = [r["rec30_mae"] for r in rows if np.isfinite(r["rec30_mae"])]
        obs = [r["openibis_fault_mae"] for r in rows if np.isfinite(r["openibis_fault_mae"])]
        summary[k] = {
            "n": len(rows),
            "detect_lat_median_s": float(np.median(lats)),
            "detect_lat_p95_s": float(np.percentile(lats, 95)),
            "detect_lat_max_s": float(np.max(lats)),
            "missed_pct_mean": float(np.mean(misses)),
            "blank_pct_mean": float(np.mean(blanks)),
            "rec30_mae_mean": float(np.mean(recs)) if recs else None,
            "openibis_fault_mae_mean": float(np.mean(obs)) if obs else None,
        }
    print(f"[Revision Audit] 16-case Holdout 128Hz fault detection & correlated audit done in {time.time()-t0:.1f}s")
    return summary


def build_reproducibility_manifest() -> Dict[str, Any]:
    v1_man = json.loads(V1_MAN_PATH.read_text(encoding="utf-8"))
    bl_man = json.loads(BLIND_MAN_PATH.read_text(encoding="utf-8"))
    ho_man = json.loads(HO_MAN_PATH.read_text(encoding="utf-8"))
    cfg_32 = json.loads(E32_CFG_PATH.read_text(encoding="utf-8"))

    tr_rep = json.loads((REPORT_E32_DIR / "e32_train658_results.json").read_text(encoding="utf-8"))
    va_rep = json.loads((REPORT_E32_DIR / "e32_val141_results.json").read_text(encoding="utf-8"))
    bl_rep = json.loads((REPORT_E32_DIR / "e32_blind300_comparison.json").read_text(encoding="utf-8"))
    ho_rep = json.loads((REPORT_E32_DIR / "e32_holdout300_results.json").read_text(encoding="utf-8"))

    manifest = {
        "schema_version": "sd_bis_bspc_reproducibility_v1",
        "software_environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "cohort_caseids": {
            "calibration_658": [int(c) for c in v1_man["splits"]["train"]],
            "validation_141": [int(c) for c in v1_man["splits"]["validation"]],
            "internal_test_300": [int(c) for c in bl_man["splits"]["e20_blind"]],
            "holdout_300": [int(c) for c in ho_man["splits"]["e32_holdout"]],
        },
        "waveform_128hz_audit_caseids": {
            "calibration_12": [int(c) for c in tr_rep["nas_128hz_check"]["chosen_caseids"]],
            "validation_12": [int(c) for c in va_rep["nas_128hz_check"]["chosen_caseids"]],
            "internal_test_16": [int(c) for c in bl_rep["nas_128hz_check"]["chosen_caseids"]],
            "holdout_16": [int(c) for c in ho_rep["nas_128hz_check"]["chosen_caseids"]],
        },
        "locked_e32_config": cfg_32,
        "locked_module_sha256": ho_rep["locked_sha256"],
    }
    MANIFEST_OUT_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[Revision Audit] Saved reproducibility manifest ->", MANIFEST_OUT_PATH)
    return manifest


def main() -> None:
    t0 = time.time()
    build_reproducibility_manifest()

    ho_man = json.loads(HO_MAN_PATH.read_text(encoding="utf-8"))
    ho_cids = [int(c) for c in ho_man["splits"]["e32_holdout"]]
    shards_ho = [ho_cids[i::8] for i in range(8) if ho_cids[i::8]]

    v1_man = json.loads(V1_MAN_PATH.read_text(encoding="utf-8"))
    va_cids = [int(c) for c in v1_man["splits"]["validation"]]
    shards_va = [va_cids[i::6] for i in range(6) if va_cids[i::6]]

    print("[Revision Audit] Running Holdout 300 decomposition, LOO, alignment, warmup, and EMG audits...")
    ho_parts = []
    with ProcessPoolExecutor(max_workers=len(shards_ho)) as ex:
        for res in ex.map(_holdout_worker, shards_ho):
            ho_parts.append(res)

    # Merge Holdout results
    model_names = list(ho_parts[0]["acc"].keys())
    merged_acc = {m: {s: [0, 0, 0.0, 0.0] for s in STRATA_KEYS} for m in model_names}
    merged_ep = {k: 0 for k in ho_parts[0]["ep_counts"]}
    merged_fb = {
        "d90_total": 0, "M2_SingleChBase_nan": 0, "M4_DualChRaw_nan": 0, "M6_SD_BIS_nan": 0,
        "e32_ch1_fail_causes": {k: 0 for k in ho_parts[0]["fb_stats"]["e32_ch1_fail_causes"]},
        "e32_both_fail_causes": {k: 0 for k in ho_parts[0]["fb_stats"]["e32_both_fail_causes"]},
    }
    merged_align = {
        mode: {s: [0, 0.0, 0.0] for s in ("D90_ALL", "DSQI15_ALL", "WARM_ALL", "BSR_GENUINE")}
        for mode in ho_parts[0]["align_acc"]
    }
    merged_lag = {dt_s: {s: [0, 0.0] for s in ("D90_ALL", "DSQI15_ALL")} for dt_s in LAG_SHIFTS_S}
    merged_warm = {w: {s: [0, 0.0] for s in ("D90_ALL", "DSQI15_ALL", "WARM_ALL", "BSR_GENUINE")} for w in WARMUP_HORIZONS_S}
    merged_emg_corr = {
        grp: {var: [0, 0.0, 0.0, 0.0, 0.0, 0.0] for var in ("p47_raw", "p47_env")}
        for grp in ho_parts[0]["emg_corr_acc"]
    }
    merged_emg_sp = {
        grp: {var: [] for var in ("p47_raw", "p47_env", "dev_emg")}
        for grp in ho_parts[0]["emg_spearman_sub"]
    }
    merged_line_strata = {
        sub: {mod: [0, 0.0, 0.0] for mod in ("M6_SD_BIS", "LOO_NoEmgEnv")}
        for sub in ho_parts[0]["emg_line_strata"]
    }
    dt_asof_all = []

    for r in ho_parts:
        for m in model_names:
            for s in STRATA_KEYS:
                for j in range(4):
                    merged_acc[m][s][j] += r["acc"][m][s][j]
        for k in merged_ep:
            merged_ep[k] += r["ep_counts"][k]
        for k in ("d90_total", "M2_SingleChBase_nan", "M4_DualChRaw_nan", "M6_SD_BIS_nan"):
            merged_fb[k] += r["fb_stats"][k]
        for c in merged_fb["e32_ch1_fail_causes"]:
            merged_fb["e32_ch1_fail_causes"][c] += r["fb_stats"]["e32_ch1_fail_causes"][c]
        for c in merged_fb["e32_both_fail_causes"]:
            merged_fb["e32_both_fail_causes"][c] += r["fb_stats"]["e32_both_fail_causes"][c]
        for mode in merged_align:
            for s in merged_align[mode]:
                for j in range(3):
                    merged_align[mode][s][j] += r["align_acc"][mode][s][j]
        for dt_s in LAG_SHIFTS_S:
            for s in ("D90_ALL", "DSQI15_ALL"):
                merged_lag[dt_s][s][0] += r["lag_acc"][dt_s][s][0]
                merged_lag[dt_s][s][1] += r["lag_acc"][dt_s][s][1]
        for w in WARMUP_HORIZONS_S:
            for s in merged_warm[w]:
                merged_warm[w][s][0] += r["warm_acc"][w][s][0]
                merged_warm[w][s][1] += r["warm_acc"][w][s][1]
        for g in merged_emg_corr:
            for v in ("p47_raw", "p47_env"):
                for j in range(6):
                    merged_emg_corr[g][v][j] += r["emg_corr_acc"][g][v][j]
            for k in ("p47_raw", "p47_env", "dev_emg"):
                merged_emg_sp[g][k].append(r["emg_spearman_sub"][g][k])
        for sub in merged_line_strata:
            for mod in ("M6_SD_BIS", "LOO_NoEmgEnv"):
                for j in range(3):
                    merged_line_strata[sub][mod][j] += r["emg_line_strata"][sub][mod][j]
        dt_asof_all.append(r["dt_asof_sub"])

    decomp_out = {}
    for m in model_names:
        decomp_out[m] = {}
        for s in STRATA_KEYS:
            nm, nv, sae, se = merged_acc[m][s]
            decomp_out[m][s] = {
                "n_mask": nm,
                "n_valid": nv,
                "coverage_pct": 100.0 * nv / max(nm, 1),
                "mae": sae / max(nv, 1),
                "bias": se / max(nv, 1),
            }

    dt_cat = np.concatenate(dt_asof_all)
    fb_out = {
        **merged_fb,
        "M2_SingleChBase_false_blank_pct": 100.0 * merged_fb["M2_SingleChBase_nan"] / max(merged_fb["d90_total"], 1),
        "M4_DualChRaw_false_blank_pct": 100.0 * merged_fb["M4_DualChRaw_nan"] / max(merged_fb["d90_total"], 1),
        "M6_SD_BIS_false_blank_pct": 100.0 * merged_fb["M6_SD_BIS_nan"] / max(merged_fb["d90_total"], 1),
    }

    align_out = {
        mode: {
            s: {"n": merged_align[mode][s][0], "mae": merged_align[mode][s][1] / max(merged_align[mode][s][0], 1), "bias": merged_align[mode][s][2] / max(merged_align[mode][s][0], 1)}
            for s in merged_align[mode]
        }
        for mode in merged_align
    }
    dt_summary = {
        "n_sub": int(len(dt_cat)),
        "mean_s": float(np.mean(dt_cat)),
        "median_s": float(np.median(dt_cat)),
        "p25_s": float(np.percentile(dt_cat, 25)),
        "p75_s": float(np.percentile(dt_cat, 75)),
        "p95_s": float(np.percentile(dt_cat, 95)),
    }

    lag_out = {
        str(dt_s): {
            s: {"n": merged_lag[dt_s][s][0], "mae": merged_lag[dt_s][s][1] / max(merged_lag[dt_s][s][0], 1)}
            for s in ("D90_ALL", "DSQI15_ALL")
        }
        for dt_s in LAG_SHIFTS_S
    }
    warm_out = {
        str(int(w)): {
            s: {"n": merged_warm[w][s][0], "mae": merged_warm[w][s][1] / max(merged_warm[w][s][0], 1)}
            for s in ("D90_ALL", "DSQI15_ALL", "WARM_ALL", "BSR_GENUINE")
        }
        for w in WARMUP_HORIZONS_S
    }

    emg_corr_out = {}
    for g in merged_emg_corr:
        emg_corr_out[g] = {}
        y_sp = np.concatenate(merged_emg_sp[g]["dev_emg"])
        for v in ("p47_raw", "p47_env"):
            nn, sx, sy, sxx, syy, sxy = merged_emg_corr[g][v]
            cov = sxy - (sx * sy) / nn
            vx = max(sxx - (sx * sx) / nn, 1e-12)
            vy = max(syy - (sy * sy) / nn, 1e-12)
            pear_r = float(cov / np.sqrt(vx * vy))
            x_sp = np.concatenate(merged_emg_sp[g][v])
            sp_rho = float(spearmanr(x_sp, y_sp).statistic)
            emg_corr_out[g][v] = {"n": int(nn), "pearson_r": pear_r, "spearman_rho_sub": sp_rho, "n_sub": int(len(x_sp))}

    line_strata_out = {
        sub: {
            mod: {
                "n": merged_line_strata[sub][mod][0],
                "mae": merged_line_strata[sub][mod][1] / max(merged_line_strata[sub][mod][0], 1),
                "bias": merged_line_strata[sub][mod][2] / max(merged_line_strata[sub][mod][0], 1),
            }
            for mod in ("M6_SD_BIS", "LOO_NoEmgEnv")
        }
        for sub in merged_line_strata
    }

    print("[Revision Audit] Running Validation 141 hyperparameter sensitivity sweeps...")
    va_parts = []
    with ProcessPoolExecutor(max_workers=len(shards_va)) as ex:
        for res in ex.map(_val_sensitivity_worker, shards_va):
            va_parts.append(res)

    tau_grid = [5.0, 10.0, 20.0, 30.0, 45.0, 60.0]
    margin_grid = [8.0, 12.0, 16.0, 20.0, 24.0]
    tau_merged = {tau: {s: [0, 0.0] for s in ("D90_ALL", "DSQI15_ALL", "LOW_DEV_SQI_15_75", "BSR_GENUINE")} for tau in tau_grid}
    mar_merged = {m: {"ds15_n": 0, "ds15_sae": 0.0, "sw12": 0, "warm_n": 0, "bh_n": 0, "bh_ch2": 0} for m in margin_grid}
    for r in va_parts:
        for tau in tau_grid:
            for s in tau_merged[tau]:
                tau_merged[tau][s][0] += r["tau_acc"][tau][s][0]
                tau_merged[tau][s][1] += r["tau_acc"][tau][s][1]
        for m in margin_grid:
            for k in mar_merged[m]:
                mar_merged[m][k] += r["mar_acc"][m][k]

    val_sens_out = {
        "tau_dn_sweep": {
            str(int(tau)): {s: tau_merged[tau][s][1] / max(tau_merged[tau][s][0], 1) for s in tau_merged[tau]}
            for tau in tau_grid
        },
        "margin_sweep": {
            str(int(m)): {
                "ds15_mae": mar_merged[m]["ds15_sae"] / max(mar_merged[m]["ds15_n"], 1),
                "sw12_per_hr": mar_merged[m]["sw12"] / (mar_merged[m]["warm_n"] / 7200.0),
                "both_healthy_ch2_pct": 100.0 * mar_merged[m]["bh_ch2"] / max(mar_merged[m]["bh_n"], 1),
            }
            for m in margin_grid
        },
    }

    print("[Revision Audit] Running 16-case Holdout 128 Hz detection latency & correlated fault tests...")
    fault_128hz_out = run_holdout_128hz_detection_and_correlated_faults()

    out = {
        "holdout300_epoch_accounting": merged_ep,
        "holdout300_decomposition": decomp_out,
        "holdout300_false_blanking_d90": fb_out,
        "holdout300_time_alignment": align_out,
        "holdout300_dt_bis_asof": dt_summary,
        "holdout300_lag_sweep": lag_out,
        "holdout300_warmup_sensitivity": warm_out,
        "holdout300_emg_validation": emg_corr_out,
        "holdout300_emg_line_strata": line_strata_out,
        "val141_sensitivity": val_sens_out,
        "holdout16_128hz_detection_and_correlated": fault_128hz_out,
        "elapsed_sec": float(time.time() - t0),
    }
    AUDIT_JSON_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Revision Audit] Completed ALL audits in {out['elapsed_sec']:.1f}s -> {AUDIT_JSON_PATH}")


if __name__ == "__main__":
    main()
