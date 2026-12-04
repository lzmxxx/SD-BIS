"""Comprehensive V3 Major Revision empirical audits for the BSPC SD-BIS manuscript.

Resolves every Round-2 reviewer methodological question strictly read-only on locked caches
and NAS VitalDB .vital files, without altering any locked E30/E31/E32 file or config:
1. Separates Own-Valid vs Strictly Common-Valid MAE & coverage across Holdout 300
   for M0..M6 + M3_Gated + pure arbiter-only control M4_ArbBase + separated BSR LOO-2a/2b.
2. Computes exact mathematical decomposition of M3_SingleChEnv -> M6_SD_BIS all-epoch MAE
   into CH1 consensus, CH2 rescue, and selective fault abstention strata.
3. Computes full Risk-Coverage frontier comparing M3 (SQI-gated) vs SD-BIS.
4. Executes targeted patient- and epoch-level audits separating `bsr_low_amp_guard` vs
   `bsr_awake_clear` on triggered non-suppressed vs genuine burst-suppression regimes.
5. Compares OpenIBIS, M4_ArbBase, M5_Coupled, and M6_SD_BIS directly on the 16 Holdout
   128 Hz files across 0-4s onset transients, full [70, 100]s fault interval, [74, 98]s
   core window, Clopper-Pearson 95% bounds, CH2 offset/slew distortion, and D_drift_PreFault.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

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
    _select_active_channel,
    infer_e30_from_eeg_dict,
)
from bis_reconstruction.core.e30d_cache import build_dual_raw_psd_fields  # noqa: E402
from bis_reconstruction.core.e31_pipeline import E31Config, infer_e31_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.e32_pipeline import E32Config, infer_e32_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict  # noqa: E402
from bis_reconstruction.core.ingest_timebase import stitch_dual_eeg_segments  # noqa: E402
from bis_reconstruction.core.mixer_e14 import e14_mixer  # noqa: E402
from bis_reconstruction.core.mixer_original import mixer_connor_original  # noqa: E402
from bis_reconstruction.experiments.e30b_sqi_audit import (  # noqa: E402
    FS_HZ,
    _SimpleTrack,
    _inject_fault_waveform,
)
from bis_reconstruction.experiments.e30e_independent_validation import load_locked_e30d_config  # noqa: E402
from bis_reconstruction.experiments.e31_calibration_and_audit import _resolve_vital_dir  # noqa: E402
from bis_reconstruction.paper_bspc.run_major_revision_audits import (  # noqa: E402
    E31_CFG_PATH,
    E32_CFG_PATH,
    HO_FEAT_DIR,
    HO_MAN_PATH,
    REPORT_E32_DIR,
    STRATA_KEYS,
    _load_full_case,
)

PAPER_DIR = ROOT / "bis_reconstruction" / "paper_bspc"
OUT_V3_PATH = PAPER_DIR / "major_revision_audit_v3.json"

ALL_MODELS: Tuple[str, ...] = (
    "M0_OpenIBIS",
    "M1_RecalCurves",
    "M2_SingleChBase",
    "M3_SingleChEnv",
    "M3_Gated",
    "M4_ArbBase",
    "M4_DualChRaw",
    "M5_DualChCoupled",
    "M6_SD_BIS",
    "LOO_NoEmgEnv",
    "LOO_NoLowAmpGuard",
    "LOO_NoAwakeClear",
    "LOO_NoArtDamp",
)
COMMON5_MODELS: Tuple[str, ...] = (
    "M3_SingleChEnv",
    "M4_ArbBase",
    "M4_DualChRaw",
    "M5_DualChCoupled",
    "M6_SD_BIS",
)
COMMON_FULL_MODELS: Tuple[str, ...] = (
    "M2_SingleChBase",
    "M3_SingleChEnv",
    "M3_Gated",
    "M4_ArbBase",
    "M4_DualChRaw",
    "M5_DualChCoupled",
    "M6_SD_BIS",
    "LOO_NoLowAmpGuard",
    "LOO_NoAwakeClear",
)
DUAL_ARB_MODELS: Tuple[str, ...] = (
    "M4_ArbBase",
    "M4_DualChRaw",
    "M5_DualChCoupled",
    "M6_SD_BIS",
)
BOOT_STRATA: Tuple[str, ...] = (
    "D90_ALL",
    "DSQI15_ALL",
    "LOW_DEV_SQI_15_75",
    "BSR_GENUINE",
    "WARM_ALL",
)
SQI_GRID = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 65.0, 70.0, 75.0, 78.0, 80.0, 82.0, 85.0, 88.0, 90.0, 92.0, 95.0, 97.0]


def _count_arb_dynamics(
    act: np.ndarray,
    warm: np.ndarray,
    bh: np.ndarray,
    seg: np.ndarray,
) -> Dict[str, int]:
    """Count warm fallback, CH1->CH2 switches, and both-healthy CH2 epochs strictly matching E32 audit."""
    same_seg = seg[1:] == seg[:-1]
    w_pair = warm[1:] & warm[:-1] & same_seg
    valid_a = (act == 1) | (act == 2)
    sw12 = int(np.sum(w_pair & (act[:-1] == 1) & (act[1:] == 2)))
    fb = int(np.sum(w_pair & valid_a[:-1] & valid_a[1:] & (act[:-1] != act[1:]) & (act[1:] == 2)))
    return {
        "warm_n": int(np.sum(warm)),
        "fb": fb,
        "sw12": sw12,
        "bh_n": int(np.sum(bh)),
        "bh_ch2": int(np.sum(bh & (act == 2))),
    }


def _holdout_v3_worker(cids: List[int]) -> Dict[str, Any]:
    cfg_d = load_locked_e30d_config(verify_sha256=False)
    cfg_31 = E31Config.from_json(E31_CFG_PATH)
    cfg_32 = E32Config.from_json(E32_CFG_PATH)
    e14_consts = cfg_32.e28_cfg.build_e14_constants(cfg_32.locked_v2_cfg)

    cfg_ne = replace(cfg_32, emg_env_cfg=replace(cfg_32.emg_env_cfg, enable_p47_window_align=False))
    cfg_nla = replace(cfg_32, bsr_mixer_cfg=replace(cfg_32.bsr_mixer_cfg, bsr_low_amp_guard_enabled=False))
    cfg_naw = replace(cfg_32, bsr_mixer_cfg=replace(cfg_32.bsr_mixer_cfg, bsr_awake_clear_enabled=False))
    cfg_nd = replace(cfg_32, bsr_mixer_cfg=replace(cfg_32.bsr_mixer_cfg, enable_transient_art_damping=False))

    own_acc = {m: {s: [0, 0, 0.0, 0.0] for s in STRATA_KEYS} for m in ALL_MODELS}
    com5_acc = {m: {s: [0, 0.0, 0.0] for s in STRATA_KEYS} for m in COMMON5_MODELS}
    comf_acc = {m: {s: [0, 0.0, 0.0] for s in STRATA_KEYS} for m in COMMON_FULL_MODELS}
    dyn_acc = {m: {"warm_n": 0, "fb": 0, "sw12": 0, "bh_n": 0, "bh_ch2": 0} for m in DUAL_ARB_MODELS}

    # Per-case arrays for exact 2000-rep subject-clustered bootstrap on common-valid epochs
    boot_pairs = {
        pair: {s: [] for s in BOOT_STRATA}
        for pair in ("M6_vs_M3", "M6_vs_M4ArbBase", "M6_vs_M3Gated")
    }

    # Exact decomposition of M3_SingleChEnv -> M6_SD_BIS across WARM_ALL
    decomp_bins = {
        k: [0, 0.0, 0.0, 0.0, 0.0]  # n, sae_m3, sae_m6, se_m3, se_m6
        for k in (
            "warm_total",
            "both_valid_act1",
            "both_valid_act2_rescue",
            "m6_blank_m3_valid_total",
            "m6_blank_m3_valid_sqi_lt15_or_nan",
            "m6_blank_m3_valid_sqi_15_75",
            "m6_blank_m3_valid_sqi_75_90",
            "m6_blank_m3_valid_sqi_gt90_false_blank",
            "m6_valid_m3_nan",
            "both_nan",
        )
    }

    # Risk-coverage frontier across SQI_GRID
    rc_m3 = [[0, 0.0] for _ in SQI_GRID]
    rc_m6 = [[0, 0.0] for _ in SQI_GRID]
    rc_warm_total = 0

    # Targeted BSR Guard & Awake Clear audit
    guard_specs = (
        ("lowamp_all", "la"),
        ("lowamp_sr0_bis50", "la"),
        ("lowamp_sr0_bis60", "la"),
        ("lowamp_sr0_bsr5", "la"),
        ("lowamp_sr5", "la"),
        ("awake_all", "aw"),
        ("awake_sr0_bis50", "aw"),
        ("awake_sr0_bis60", "aw"),
        ("awake_sr5", "aw"),
    )
    bsr_acc = {k: [0, 0, 0.0, 0.0, 0.0, 0.0, 0.0] for k, _ in guard_specs}
    # [n_ep, n_cases, sae_m6, sae_alt, se_m6, se_alt, severe_alt_bsr_ge5]

    for cid in cids:
        feats, ev = _load_full_case(HO_FEAT_DIR, cid)
        bis, dsqi, dsr = ev["bis"], ev["dev_sqi"], ev["dev_sr"]
        seg, seg_t = feats["seg"], feats["seg_elapsed_s"]
        fin_bis = np.isfinite(bis)
        ge15 = seg_t >= 15.0
        warm = ge15 & fin_bis
        d90 = fin_bis & np.isfinite(dsqi) & (dsqi > 90.0)
        ds15 = fin_bis & np.isfinite(dsqi) & (dsqi >= 15.0)
        low_sqi = ds15 & (dsqi < 75.0)
        high_hf = ds15 & ((feats["pow_47_63_db_ch1"] > -10.0) | (feats["hf_47_63_frac_ch1"] >= 0.15))
        bsr_gen = ds15 & np.isfinite(dsr) & (dsr >= 5.0)

        masks = {
            "D90_ALL": d90,
            "DSQI15_ALL": ds15,
            "WARM_ALL": warm,
            "LOW_DEV_SQI_15_75": low_sqi,
            "HIGH_HF_EMG_DS15": high_hf,
            "BSR_GENUINE": bsr_gen,
        }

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
        out_ne = infer_e32_from_eeg_dict(feats, cfg_ne)
        out_nla = infer_e32_from_eeg_dict(feats, cfg_nla)
        out_naw = infer_e32_from_eeg_dict(feats, cfg_naw)
        out_nd = infer_e32_from_eeg_dict(feats, cfg_nd)

        ch1_32, ch2_32 = out_32["ch1"], out_32["ch2"]
        y1_32 = np.asarray(ch1_32["bis_raw"], dtype=np.float64)
        y2_32 = np.asarray(ch2_32["bis_raw"], dtype=np.float64)
        m3_gated = np.where(
            np.asarray(ch1_32["valid"], dtype=bool) & (np.asarray(ch1_32["channel_state"], dtype=np.int8) != CH_STATE_FAILED),
            y1_32,
            np.nan,
        )
        act_arb_base = _select_active_channel(ch1_32, ch2_32, feats["caseid"], seg, cfg_d.selection)
        y_arb_base = np.where(act_arb_base == 1, y1_32, np.where(act_arb_base == 2, y2_32, np.nan))
        act_arb_base = np.where(np.isfinite(y_arb_base), act_arb_base, np.int8(0)).astype(np.int8)

        preds = {
            "M0_OpenIBIS": ob_ch1,
            "M1_RecalCurves": m1_ch1,
            "M2_SingleChBase": np.asarray(out_d["ch1"]["bis_raw"], dtype=np.float64),
            "M3_SingleChEnv": y1_32,
            "M3_Gated": m3_gated,
            "M4_ArbBase": y_arb_base,
            "M4_DualChRaw": np.asarray(out_d["bis_out"], dtype=np.float64),
            "M5_DualChCoupled": np.asarray(out_31["bis_out"], dtype=np.float64),
            "M6_SD_BIS": np.asarray(out_32["bis_out"], dtype=np.float64),
            "LOO_NoEmgEnv": np.asarray(out_ne["bis_out"], dtype=np.float64),
            "LOO_NoLowAmpGuard": np.asarray(out_nla["bis_out"], dtype=np.float64),
            "LOO_NoAwakeClear": np.asarray(out_naw["bis_out"], dtype=np.float64),
            "LOO_NoArtDamp": np.asarray(out_nd["bis_out"], dtype=np.float64),
        }

        fin_map = {m: np.isfinite(pr) for m, pr in preds.items()}
        for mname, pr in preds.items():
            fp = fin_map[mname]
            for sname, smask in masks.items():
                n_m = int(np.sum(smask))
                vm = smask & fp
                nv = int(np.sum(vm))
                own_acc[mname][sname][0] += n_m
                own_acc[mname][sname][1] += nv
                if nv > 0:
                    err = pr[vm] - bis[vm]
                    own_acc[mname][sname][2] += float(np.sum(np.abs(err)))
                    own_acc[mname][sname][3] += float(np.sum(err))

        # Common-valid masks (5 key models and full 9 models)
        com5_fin = np.ones(len(bis), dtype=bool)
        for mname in COMMON5_MODELS:
            com5_fin &= fin_map[mname]
        comf_fin = np.ones(len(bis), dtype=bool)
        for mname in COMMON_FULL_MODELS:
            comf_fin &= fin_map[mname]

        for sname, smask in masks.items():
            vm5 = smask & com5_fin
            nv5 = int(np.sum(vm5))
            if nv5 > 0:
                for mname in COMMON5_MODELS:
                    err = preds[mname][vm5] - bis[vm5]
                    com5_acc[mname][sname][0] += nv5
                    com5_acc[mname][sname][1] += float(np.sum(np.abs(err)))
                    com5_acc[mname][sname][2] += float(np.sum(err))
            vmf = smask & comf_fin
            nvf = int(np.sum(vmf))
            if nvf > 0:
                for mname in COMMON_FULL_MODELS:
                    err = preds[mname][vmf] - bis[vmf]
                    comf_acc[mname][sname][0] += nvf
                    comf_acc[mname][sname][1] += float(np.sum(np.abs(err)))
                    comf_acc[mname][sname][2] += float(np.sum(err))

        # Dynamics on DUAL_ARB_MODELS
        bh_32 = warm & (np.asarray(ch1_32["channel_state"], dtype=np.int8) == CH_STATE_NORMAL) & (
            np.asarray(ch2_32["channel_state"], dtype=np.int8) == CH_STATE_NORMAL
        )
        bh_d = warm & (np.asarray(out_d["ch1"]["channel_state"], dtype=np.int8) == CH_STATE_NORMAL) & (
            np.asarray(out_d["ch2"]["channel_state"], dtype=np.int8) == CH_STATE_NORMAL
        )
        bh_31 = warm & (np.asarray(out_31["ch1"]["channel_state"], dtype=np.int8) == CH_STATE_NORMAL) & (
            np.asarray(out_31["ch2"]["channel_state"], dtype=np.int8) == CH_STATE_NORMAL
        )
        for mname, act_arr, bh_arr in (
            ("M4_ArbBase", act_arb_base, bh_32),
            ("M4_DualChRaw", np.asarray(out_d["active_channel"], dtype=np.int8), bh_d),
            ("M5_DualChCoupled", np.asarray(out_31["active_channel"], dtype=np.int8), bh_31),
            ("M6_SD_BIS", np.asarray(out_32["active_channel"], dtype=np.int8), bh_32),
        ):
            d_cnt = _count_arb_dynamics(act_arr, warm, bh_arr, seg)
            for dk, dv in d_cnt.items():
                dyn_acc[mname][dk] += dv

        # Paired cluster bootstrap per-case stats
        y6 = preds["M6_SD_BIS"]
        f6 = fin_map["M6_SD_BIS"]
        for pair, mb_name in (
            ("M6_vs_M3", "M3_SingleChEnv"),
            ("M6_vs_M4ArbBase", "M4_ArbBase"),
            ("M6_vs_M3Gated", "M3_Gated"),
        ):
            yb = preds[mb_name]
            fb = fin_map[mb_name]
            for sname in BOOT_STRATA:
                vm = masks[sname] & f6 & fb
                nv = int(np.sum(vm))
                if nv > 0:
                    sae6 = float(np.sum(np.abs(y6[vm] - bis[vm])))
                    saeb = float(np.sum(np.abs(yb[vm] - bis[vm])))
                    boot_pairs[pair][sname].append((nv, sae6, saeb))

        # Exact mathematical decomposition of M3 -> M6 on WARM_ALL
        f3 = fin_map["M3_SingleChEnv"]
        y3 = preds["M3_SingleChEnv"]
        act32 = np.asarray(out_32["active_channel"], dtype=np.int8)
        m_blank = warm & f3 & (~f6)
        sqi_nan_or_lt15 = (~np.isfinite(dsqi)) | (dsqi < 15.0)
        sqi_15_75 = np.isfinite(dsqi) & (dsqi >= 15.0) & (dsqi <= 75.0)
        sqi_75_90 = np.isfinite(dsqi) & (dsqi > 75.0) & (dsqi <= 90.0)
        sqi_gt90 = np.isfinite(dsqi) & (dsqi > 90.0)

        for tag, mk in (
            ("warm_total", warm),
            ("both_valid_act1", warm & f3 & f6 & (act32 == 1)),
            ("both_valid_act2_rescue", warm & f3 & f6 & (act32 == 2)),
            ("m6_blank_m3_valid_total", m_blank),
            ("m6_blank_m3_valid_sqi_lt15_or_nan", m_blank & sqi_nan_or_lt15),
            ("m6_blank_m3_valid_sqi_15_75", m_blank & sqi_15_75),
            ("m6_blank_m3_valid_sqi_75_90", m_blank & sqi_75_90),
            ("m6_blank_m3_valid_sqi_gt90_false_blank", m_blank & sqi_gt90),
            ("m6_valid_m3_nan", warm & (~f3) & f6),
            ("both_nan", warm & (~f3) & (~f6)),
        ):
            cnt = int(np.sum(mk))
            if cnt == 0:
                continue
            decomp_bins[tag][0] += cnt
            m3_ok = mk & f3
            if np.any(m3_ok):
                e3 = y3[m3_ok] - bis[m3_ok]
                decomp_bins[tag][1] += float(np.sum(np.abs(e3)))
                decomp_bins[tag][3] += float(np.sum(e3))
            m6_ok = mk & f6
            if np.any(m6_ok):
                e6 = y6[m6_ok] - bis[m6_ok]
                decomp_bins[tag][2] += float(np.sum(np.abs(e6)))
                decomp_bins[tag][4] += float(np.sum(e6))

        # Risk-Coverage frontier on WARM_ALL
        rc_warm_total += int(np.sum(warm))
        q1 = np.asarray(ch1_32["sqi"], dtype=np.float64)
        q2 = np.asarray(ch2_32["sqi"], dtype=np.float64)
        q_act = np.where(act32 == 1, q1, np.where(act32 == 2, q2, -1.0))
        fin_q1 = warm & f3 & np.isfinite(q1)
        for idx_g, thr in enumerate(SQI_GRID):
            ok3 = fin_q1 & (q1 >= thr)
            if np.any(ok3):
                rc_m3[idx_g][0] += int(np.sum(ok3))
                rc_m3[idx_g][1] += float(np.sum(np.abs(y3[ok3] - bis[ok3])))
            ok6 = warm & f6 & (q_act >= thr)
            if np.any(ok6):
                rc_m6[idx_g][0] += int(np.sum(ok6))
                rc_m6[idx_g][1] += float(np.sum(np.abs(y6[ok6] - bis[ok6])))

        # Targeted BSR safeguard audit (separated Low-Amp Guard vs Awake Clear)
        b_m6 = np.where(act32 == 1, out_32["ch1"]["bsr_iso"], np.where(act32 == 2, out_32["ch2"]["bsr_iso"], np.nan))
        b_nla = np.where(act32 == 1, out_nla["ch1"]["bsr_iso"], np.where(act32 == 2, out_nla["ch2"]["bsr_iso"], np.nan))
        b_naw = np.where(act32 == 1, out_naw["ch1"]["bsr_iso"], np.where(act32 == 2, out_naw["ch2"]["bsr_iso"], np.nan))
        y_nla = preds["LOO_NoLowAmpGuard"]
        y_naw = preds["LOO_NoAwakeClear"]

        la_fired = warm & f6 & np.isfinite(y_nla) & np.isfinite(b_m6) & np.isfinite(b_nla) & ((b_nla - b_m6) > 0.5)
        aw_fired = warm & f6 & np.isfinite(y_naw) & np.isfinite(b_m6) & np.isfinite(b_naw) & ((b_naw - b_m6) > 0.5)
        sr0 = np.isfinite(dsr) & (dsr < 1.0)
        sr5 = np.isfinite(dsr) & (dsr >= 5.0)

        spec_masks = {
            "lowamp_all": (la_fired, y_nla, b_nla),
            "lowamp_sr0_bis50": (la_fired & sr0 & (bis >= 50.0), y_nla, b_nla),
            "lowamp_sr0_bis60": (la_fired & sr0 & (bis >= 60.0), y_nla, b_nla),
            "lowamp_sr0_bsr5": (la_fired & sr0 & (b_nla >= 5.0), y_nla, b_nla),
            "lowamp_sr5": (la_fired & sr5, y_nla, b_nla),
            "awake_all": (aw_fired, y_naw, b_naw),
            "awake_sr0_bis50": (aw_fired & sr0 & (bis >= 50.0), y_naw, b_naw),
            "awake_sr0_bis60": (aw_fired & sr0 & (bis >= 60.0), y_naw, b_naw),
            "awake_sr5": (aw_fired & sr5, y_naw, b_naw),
        }
        for skey, (sm, y_alt, b_alt) in spec_masks.items():
            cnt = int(np.sum(sm))
            if cnt == 0:
                continue
            d6 = y6[sm] - bis[sm]
            da = y_alt[sm] - bis[sm]
            rec = bsr_acc[skey]
            rec[0] += cnt
            rec[1] += 1
            rec[2] += float(np.sum(np.abs(d6)))
            rec[3] += float(np.sum(np.abs(da)))
            rec[4] += float(np.sum(d6))
            rec[5] += float(np.sum(da))
            rec[6] += float(np.sum(b_alt[sm] >= 5.0))

    return {
        "own_acc": own_acc,
        "com5_acc": com5_acc,
        "comf_acc": comf_acc,
        "dyn_acc": dyn_acc,
        "boot_pairs": boot_pairs,
        "decomp_bins": decomp_bins,
        "rc_m3": rc_m3,
        "rc_m6": rc_m6,
        "rc_warm_total": rc_warm_total,
        "bsr_acc": bsr_acc,
    }


def _run_cluster_bootstrap(case_tuples: List[Tuple[int, float, float]], n_boot: int = 2000, seed: int = 20261203) -> Dict[str, Any]:
    arr = np.asarray(case_tuples, dtype=np.float64)
    k = len(arr)
    n_tot = int(np.sum(arr[:, 0]))
    mae_a = float(np.sum(arr[:, 1]) / max(n_tot, 1))
    mae_b = float(np.sum(arr[:, 2]) / max(n_tot, 1))
    delta = mae_a - mae_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    samp = arr[idx]  # (B, k, 3)
    sums = samp.sum(axis=1)
    boot_delta = (sums[:, 1] / np.maximum(sums[:, 0], 1.0)) - (sums[:, 2] / np.maximum(sums[:, 0], 1.0))
    return {
        "n_epochs": n_tot,
        "n_cases": k,
        "mae_a": mae_a,
        "mae_b": mae_b,
        "delta": delta,
        "ci95_lo": float(np.percentile(boot_delta, 2.5)),
        "ci95_hi": float(np.percentile(boot_delta, 97.5)),
    }


def _clopper_pearson_upper(k_events: int, n_trials: int, alpha: float = 0.05) -> float:
    """Exact one-sided upper 95% confidence limit; when k=0, equals 1 - alpha**(1/n)."""
    if k_events == 0:
        return float((1.0 - (alpha ** (1.0 / n_trials))) * 100.0)
    from scipy.stats import beta  # local import

    return float(beta.ppf(1.0 - alpha, k_events + 1, n_trials - k_events) * 100.0)


def _inject_prefault_drift(sig: np.ndarray, t_drift1: float = 25.0, t_drift2: float = 70.0) -> np.ndarray:
    """Inject mild sub-threshold 35 Hz high-frequency bias (does not trip hard/soft SQI fails)."""
    out = np.asarray(sig, dtype=np.float64).copy()
    i1 = int(round(t_drift1 * FS_HZ))
    i2 = int(round(t_drift2 * FS_HZ))
    t_loc = np.arange(i2 - i1, dtype=np.float64) / FS_HZ
    out[i1:i2] += 4.2 * np.sin(2.0 * np.pi * 35.0 * t_loc)
    return out


def run_16case_128hz_model_comparison() -> Dict[str, Any]:
    ho_rep = json.loads((REPORT_E32_DIR / "e32_holdout300_results.json").read_text(encoding="utf-8"))
    chosen = [int(c) for c in ho_rep["nas_128hz_check"]["chosen_caseids"]]
    cfg_d = load_locked_e30d_config(verify_sha256=False)
    cfg_31 = E31Config.from_json(E31_CFG_PATH)
    cfg_32 = E32Config.from_json(E32_CFG_PATH)
    vital_dir = _resolve_vital_dir()

    protocols = (
        "F1_Flatline_Disconnect",
        "F4_ADC_Saturation",
        "F5_Electrocautery_HF",
        "F7_Periodic_Pulse",
        "S2_Async_Dual",
        "C_cau_CorrBilateral",
        "C_line_CorrBilateral",
        "D_drift_PreFault",
    )
    models = ("M4_ArbBase", "M5_Coupled", "M6_SD_BIS", "OpenIBIS")
    buckets: Dict[str, Dict[str, List[Dict[str, Any]]]] = {p: {m: [] for m in models} for p in protocols}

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

        trans_0_4 = (t_pc >= 70.0) & (t_pc < 74.0)
        full_win = (t_pc >= 70.0) & (t_pc <= 100.0)
        core_win = (t_pc >= 74.0) & (t_pc <= 98.0)
        rec_win = (t_pc > 100.0) & (t_pc <= 130.0)

        def _eval_protocol(pname: str, w1: np.ndarray, w2: np.ndarray, expect_dual: bool) -> None:
            tf1, tf2 = _SimpleTrack(w1, 0.0), _SimpleTrack(w2, 0.0)
            ff = extract_eeg_only_feature_dict(tf1, tf2, 0.0, cid, cfg_32.macro_gap_s)
            ff.update(build_dual_raw_psd_fields(tf1, tf2, 0.0, cfg_32.macro_gap_s))

            o31 = infer_e31_from_eeg_dict(ff, cfg_31)
            o32 = infer_e32_from_eeg_dict(ff, cfg_32)
            act_arb = _select_active_channel(o32["ch1"], o32["ch2"], ff["caseid"], ff["seg"], cfg_d.selection)
            y_arb = np.where(act_arb == 1, o32["ch1"]["bis_raw"], np.where(act_arb == 2, o32["ch2"]["bis_raw"], np.nan))
            act_arb = np.where(np.isfinite(y_arb), act_arb, np.int8(0)).astype(np.int8)
            ob = np.asarray(
                mixer_connor_original(ff["c1_ob_ch1"], ff["c2_ob_ch1"], ff["c3_ob_ch1"], ff["openbsr_ch1"])["final"],
                dtype=np.float64,
            )

            eval_specs = {
                "M4_ArbBase": (y_arb, act_arb, o32["ch2"]["bis_raw"]),
                "M5_Coupled": (np.asarray(o31["bis_out"], dtype=np.float64), np.asarray(o31["active_channel"], dtype=np.int8), np.asarray(o31["ch2"]["bis_raw"], dtype=np.float64)),
                "M6_SD_BIS": (np.asarray(o32["bis_out"], dtype=np.float64), np.asarray(o32["active_channel"], dtype=np.int8), np.asarray(o32["ch2"]["bis_raw"], dtype=np.float64)),
                "OpenIBIS": (ob, np.where(np.isfinite(ob), np.int8(1), np.int8(0)), np.full_like(ob, np.nan)),
            }

            for mname, (yb, act, y2_raw) in eval_specs.items():
                if mname == "OpenIBIS":
                    det_lat = None
                    miss_pct = None
                elif expect_dual:
                    det_m = full_win & (act == 0)
                    det_lat = float(t_pc[np.flatnonzero(det_m)[0]] - 70.0) if np.any(det_m) else 30.0
                    miss_pct = float(np.mean(act[core_win] != 0) * 100.0)
                else:
                    det_m = full_win & (act != 1)
                    det_lat = float(t_pc[np.flatnonzero(det_m)[0]] - 70.0) if np.any(det_m) else 30.0
                    miss_pct = float(np.mean(act[core_win] == 1) * 100.0)

                # Pre-detection transient (epochs in [70, 74) where faulty CH1 or unblanked output emits)
                if mname == "OpenIBIS":
                    pre_m = trans_0_4 & np.isfinite(yb) & np.isfinite(ref_32)
                elif expect_dual:
                    pre_m = trans_0_4 & (act != 0) & np.isfinite(yb) & np.isfinite(ref_32)
                else:
                    pre_m = trans_0_4 & (act == 1) & np.isfinite(yb) & np.isfinite(ref_32)
                pre_ep = int(np.sum(pre_m))
                pre_mae = float(np.mean(np.abs(yb[pre_m] - ref_32[pre_m]))) if pre_ep > 0 else 0.0
                pre_max = float(np.max(np.abs(yb[pre_m] - ref_32[pre_m]))) if pre_ep > 0 else 0.0

                full_blank_pct = float(np.mean(~np.isfinite(yb[full_win])) * 100.0)
                full_avail_pct = 100.0 - full_blank_pct
                core_blank_pct = float(np.mean(~np.isfinite(yb[core_win])) * 100.0)
                core_ok = core_win & np.isfinite(yb) & np.isfinite(ref_32)
                core_mae = float(np.mean(np.abs(yb[core_ok] - ref_32[core_ok]))) if np.any(core_ok) else float("nan")

                # Distortion during CH2 takeover vs raw CH2
                ch2_take = full_win & (act == 2) & np.isfinite(yb) & np.isfinite(y2_raw)
                ch2_dist_mean = float(np.mean(np.abs(yb[ch2_take] - y2_raw[ch2_take]))) if np.any(ch2_take) else float("nan")
                ch2_dist_max = float(np.max(np.abs(yb[ch2_take] - y2_raw[ch2_take]))) if np.any(ch2_take) else float("nan")

                rec_ok = rec_win & np.isfinite(yb) & np.isfinite(ref_32)
                rec30_mae = float(np.mean(np.abs(yb[rec_ok] - ref_32[rec_ok]))) if np.any(rec_ok) else float("nan")

                buckets[pname][mname].append({
                    "caseid": cid,
                    "detect_lat_s": det_lat,
                    "missed_pct": miss_pct,
                    "pre04_ep": pre_ep,
                    "pre04_mae": pre_mae,
                    "pre04_max": pre_max,
                    "full_blank_pct": full_blank_pct,
                    "full_avail_pct": full_avail_pct,
                    "core_blank_pct": core_blank_pct,
                    "core_mae": core_mae,
                    "ch2_dist_mean": ch2_dist_mean,
                    "ch2_dist_max": ch2_dist_max,
                    "rec30_mae": rec30_mae,
                })

        for ft in ("F1_Flatline_Disconnect", "F4_ADC_Saturation", "F5_Electrocautery_HF", "F7_Periodic_Pulse"):
            _eval_protocol(ft, _inject_fault_waveform(e1, ft, 70.0, 100.0, seed=71000 + cid * 10), e2, expect_dual=False)

        _eval_protocol(
            "S2_Async_Dual",
            _inject_fault_waveform(e1, "F1_Flatline_Disconnect", 70.0, 100.0, seed=72000 + cid * 10),
            _inject_fault_waveform(e2, "F5_Electrocautery_HF", 70.0, 100.0, seed=72001 + cid * 10),
            expect_dual=True,
        )
        _eval_protocol(
            "C_cau_CorrBilateral",
            _inject_fault_waveform(e1, "F5_Electrocautery_HF", 70.0, 100.0, seed=73000 + cid * 10),
            _inject_fault_waveform(e2, "F5_Electrocautery_HF", 70.0, 100.0, seed=73000 + cid * 10),
            expect_dual=True,
        )
        _eval_protocol(
            "C_line_CorrBilateral",
            _inject_fault_waveform(e1, "F6_Powerline_60Hz", 70.0, 100.0, seed=74000 + cid * 10),
            _inject_fault_waveform(e2, "F6_Powerline_60Hz", 70.0, 100.0, seed=74000 + cid * 10),
            expect_dual=True,
        )
        w1_pre = _inject_prefault_drift(e1, 25.0, 70.0)
        w1_df = _inject_fault_waveform(w1_pre, "F1_Flatline_Disconnect", 70.0, 100.0, seed=75000 + cid * 10)
        _eval_protocol("D_drift_PreFault", w1_df, e2, expect_dual=False)

    out: Dict[str, Any] = {}
    for pname in protocols:
        out[pname] = {}
        for mname in models:
            rows = buckets[pname][mname]
            n = len(rows)
            def _mean(k: str) -> Any:
                vals = [r[k] for r in rows if r[k] is not None and np.isfinite(r[k])]
                return float(np.mean(vals)) if vals else None
            def _max(k: str) -> Any:
                vals = [r[k] for r in rows if r[k] is not None and np.isfinite(r[k])]
                return float(np.max(vals)) if vals else None
            lats = [r["detect_lat_s"] for r in rows if r["detect_lat_s"] is not None]
            miss_ep_zero = sum(1 for r in rows if r["missed_pct"] is not None and r["missed_pct"] > 0.0)
            out[pname][mname] = {
                "n": n,
                "detect_lat_median_s": float(np.median(lats)) if lats else None,
                "detect_lat_p95_s": float(np.percentile(lats, 95)) if lats else None,
                "detect_lat_max_s": float(np.max(lats)) if lats else None,
                "missed_pct_mean": _mean("missed_pct"),
                "missed_episodes": miss_ep_zero,
                "cp95_upper_pct": _clopper_pearson_upper(miss_ep_zero, n) if lats else None,
                "pre04_ep_mean": _mean("pre04_ep"),
                "pre04_mae_mean": _mean("pre04_mae"),
                "pre04_max_worst": _max("pre04_max"),
                "full_blank_pct": _mean("full_blank_pct"),
                "full_avail_pct": _mean("full_avail_pct"),
                "core_blank_pct": _mean("core_blank_pct"),
                "core_mae_mean": _mean("core_mae"),
                "ch2_dist_mean": _mean("ch2_dist_mean"),
                "ch2_dist_max": _max("ch2_dist_max"),
                "rec30_mae_mean": _mean("rec30_mae"),
            }
    out["_clopper_pearson_56cases_0_events_pct"] = _clopper_pearson_upper(0, 56)
    print(f"[V3 Audit] 16-case 128Hz M4_ArbBase vs M5 vs M6 comparison done in {time.time()-t0:.1f}s")
    return out


def main() -> None:
    t0 = time.time()
    ho_man = json.loads(HO_MAN_PATH.read_text(encoding="utf-8"))
    ho_cids = [int(c) for c in ho_man["splits"]["e32_holdout"]]
    shards = [ho_cids[i::8] for i in range(8) if ho_cids[i::8]]

    print("[V3 Audit] Running full Holdout 300 V3 matrix (Own/Common-Valid, Risk-Coverage, M3->M6 Decomp, Targeted BSR Guards)...")
    parts = []
    with ProcessPoolExecutor(max_workers=len(shards)) as ex:
        for res in ex.map(_holdout_v3_worker, shards):
            parts.append(res)

    own_m = {m: {s: [0, 0, 0.0, 0.0] for s in STRATA_KEYS} for m in ALL_MODELS}
    com5_m = {m: {s: [0, 0.0, 0.0] for s in STRATA_KEYS} for m in COMMON5_MODELS}
    comf_m = {m: {s: [0, 0.0, 0.0] for s in STRATA_KEYS} for m in COMMON_FULL_MODELS}
    dyn_m = {m: {"warm_n": 0, "fb": 0, "sw12": 0, "bh_n": 0, "bh_ch2": 0} for m in DUAL_ARB_MODELS}
    boot_m = {pair: {s: [] for s in BOOT_STRATA} for pair in ("M6_vs_M3", "M6_vs_M4ArbBase", "M6_vs_M3Gated")}
    decomp_m = {k: [0, 0.0, 0.0, 0.0, 0.0] for k in parts[0]["decomp_bins"]}
    rc3_m = [[0, 0.0] for _ in SQI_GRID]
    rc6_m = [[0, 0.0] for _ in SQI_GRID]
    rc_tot = 0
    bsr_m = {k: [0, 0, 0.0, 0.0, 0.0, 0.0, 0.0] for k in parts[0]["bsr_acc"]}

    for r in parts:
        for m in ALL_MODELS:
            for s in STRATA_KEYS:
                for j in range(4):
                    own_m[m][s][j] += r["own_acc"][m][s][j]
        for m in COMMON5_MODELS:
            for s in STRATA_KEYS:
                for j in range(3):
                    com5_m[m][s][j] += r["com5_acc"][m][s][j]
        for m in COMMON_FULL_MODELS:
            for s in STRATA_KEYS:
                for j in range(3):
                    comf_m[m][s][j] += r["comf_acc"][m][s][j]
        for m in DUAL_ARB_MODELS:
            for dk in dyn_m[m]:
                dyn_m[m][dk] += r["dyn_acc"][m][dk]
        for pair in boot_m:
            for s in BOOT_STRATA:
                boot_m[pair][s].extend(r["boot_pairs"][pair][s])
        for k in decomp_m:
            for j in range(5):
                decomp_m[k][j] += r["decomp_bins"][k][j]
        for i in range(len(SQI_GRID)):
            rc3_m[i][0] += r["rc_m3"][i][0]; rc3_m[i][1] += r["rc_m3"][i][1]
            rc6_m[i][0] += r["rc_m6"][i][0]; rc6_m[i][1] += r["rc_m6"][i][1]
        rc_tot += r["rc_warm_total"]
        for k in bsr_m:
            for j in range(7):
                bsr_m[k][j] += r["bsr_acc"][k][j]

    own_out = {
        m: {
            s: {
                "n_mask": own_m[m][s][0],
                "n_valid": own_m[m][s][1],
                "coverage_pct": 100.0 * own_m[m][s][1] / max(own_m[m][s][0], 1),
                "blank_pct": 100.0 * (own_m[m][s][0] - own_m[m][s][1]) / max(own_m[m][s][0], 1),
                "mae": own_m[m][s][2] / max(own_m[m][s][1], 1),
                "bias": own_m[m][s][3] / max(own_m[m][s][1], 1),
            }
            for s in STRATA_KEYS
        }
        for m in ALL_MODELS
    }
    com5_out = {
        m: {
            s: {
                "n": com5_m[m][s][0],
                "mae": com5_m[m][s][1] / max(com5_m[m][s][0], 1),
                "bias": com5_m[m][s][2] / max(com5_m[m][s][0], 1),
            }
            for s in STRATA_KEYS
        }
        for m in COMMON5_MODELS
    }
    comf_out = {
        m: {
            s: {
                "n": comf_m[m][s][0],
                "mae": comf_m[m][s][1] / max(comf_m[m][s][0], 1),
                "bias": comf_m[m][s][2] / max(comf_m[m][s][0], 1),
            }
            for s in STRATA_KEYS
        }
        for m in COMMON_FULL_MODELS
    }
    dyn_out = {
        m: {
            "warm_hrs": dyn_m[m]["warm_n"] / 7200.0,
            "fb_per_hr": dyn_m[m]["fb"] / max(dyn_m[m]["warm_n"] / 7200.0, 1e-9),
            "sw12_per_hr": dyn_m[m]["sw12"] / max(dyn_m[m]["warm_n"] / 7200.0, 1e-9),
            "both_healthy_ch2_pct": 100.0 * dyn_m[m]["bh_ch2"] / max(dyn_m[m]["bh_n"], 1),
        }
        for m in DUAL_ARB_MODELS
    }
    boot_out = {
        pair: {
            s: _run_cluster_bootstrap(boot_m[pair][s], n_boot=2000, seed=20261203)
            for s in BOOT_STRATA
        }
        for pair in boot_m
    }

    warm_tot_n = decomp_m["warm_total"][0]
    decomp_out = {}
    for k, (cnt, s3, s6, b3, b6) in decomp_m.items():
        decomp_out[k] = {
            "n": cnt,
            "pct_of_warm": 100.0 * cnt / max(warm_tot_n, 1),
            "m3_mae": s3 / max(cnt, 1) if s3 > 0 else None,
            "m6_mae": s6 / max(cnt, 1) if s6 > 0 else None,
            "m3_bias": b3 / max(cnt, 1) if s3 > 0 else None,
            "m6_bias": b6 / max(cnt, 1) if s6 > 0 else None,
        }

    rc3_rows = [
        {"sqi_thr": thr, "n": int(rc3_m[i][0]), "coverage_pct": 100.0 * rc3_m[i][0] / max(rc_tot, 1), "mae": rc3_m[i][1] / max(rc3_m[i][0], 1)}
        for i, thr in enumerate(SQI_GRID)
    ]
    rc6_rows = [
        {"sqi_thr": thr, "n": int(rc6_m[i][0]), "coverage_pct": 100.0 * rc6_m[i][0] / max(rc_tot, 1), "mae": rc6_m[i][1] / max(rc6_m[i][0], 1)}
        for i, thr in enumerate(SQI_GRID)
    ]
    # Interpolate M3 MAE at M6's exact native WARM_ALL coverage
    m6_native_cov = own_out["M6_SD_BIS"]["WARM_ALL"]["coverage_pct"]
    cov_arr = np.asarray([r["coverage_pct"] for r in rc3_rows][::-1], dtype=np.float64)
    mae_arr = np.asarray([r["mae"] for r in rc3_rows][::-1], dtype=np.float64)
    m3_matched_mae = float(np.interp(m6_native_cov, cov_arr, mae_arr))

    bsr_out = {}
    for k, (nep, nca, s6, sa, b6, ba, sev) in bsr_m.items():
        bsr_out[k] = {
            "n_epochs": nep,
            "n_cases": nca,
            "m6_mae": s6 / max(nep, 1),
            "no_mod_mae": sa / max(nep, 1),
            "m6_bias": b6 / max(nep, 1),
            "no_mod_bias": ba / max(nep, 1),
            "delta_mae_m6_minus_nomod": (s6 - sa) / max(nep, 1),
            "severe_alt_bsr_ge5_epochs": int(sev),
        }

    print("[V3 Audit] Running 16-case Holdout 128 Hz M4_ArbBase vs M5 vs M6 fault stress tests...")
    f128 = run_16case_128hz_model_comparison()

    out = {
        "holdout300_own_valid": own_out,
        "holdout300_common5_valid": com5_out,
        "holdout300_common_full_valid": comf_out,
        "holdout300_dual_dynamics": dyn_out,
        "holdout300_common_valid_bootstraps": boot_out,
        "holdout300_m3_to_m6_exact_decomp": decomp_out,
        "holdout300_risk_coverage": {
            "warm_total_epochs": rc_tot,
            "m3_sqi_frontier": rc3_rows,
            "m6_sqi_frontier": rc6_rows,
            "m3_gated_native": {
                "coverage_pct": own_out["M3_Gated"]["WARM_ALL"]["coverage_pct"],
                "mae": own_out["M3_Gated"]["WARM_ALL"]["mae"],
            },
            "m6_native": {
                "coverage_pct": m6_native_cov,
                "mae": own_out["M6_SD_BIS"]["WARM_ALL"]["mae"],
            },
            "m3_interpolated_at_m6_cov_mae": m3_matched_mae,
        },
        "holdout300_targeted_bsr_safeguards": bsr_out,
        "holdout16_128hz_model_comparison": f128,
        "elapsed_sec": float(time.time() - t0),
    }
    OUT_V3_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[V3 Audit] ALL DONE in {out['elapsed_sec']:.1f}s -> {OUT_V3_PATH}")


if __name__ == "__main__":
    main()
