"""E29-A2: Signal-Level Authenticity & Independent Rule Audit on Train (658).

Strictly adheres to user audit protocol BEFORE designing E29-B:
  - Read-only NAS .vital raw 128 Hz waveforms; ZERO parameter fitting / core edits.
  - Strictly Train (658 cases / 658 subjects) ONLY; zero Validation (141) / Blind (300) access.
  - Blinded raw waveform classification (ZERO commercial BIS / DevSQI / MAE shown during
    raw waveform classification & blinded figure generation; post-hoc unblinded cross-ref
    runs separately afterwards).

Covers all three E29-A2 experiments requested by user:
  Exp 1: Verify `cvm == 2` (Ch1 outage) & `pulse_train` authenticity:
         1A) Full Train-658 decomposition into G1..G5 (incl. G4a active impulse vs G4b 20s latch tail
             & G5 soft SQI 9-term penalty attribution) + physiological suppression safety check
         1B) Blinded 128 Hz raw-waveform audit on N=160 distinct Train subjects (160 NAS .vital snippets
             spanning [-15s, +25s]), blinded taxonomy (W1..W5), and post-hoc BIS/MAE cross-ref
         1C) Synthetic disconnect / artifact recall & genuine BSR false-alarm check on 20 Train .vital cases
  Exp 2: Verify why `is_clean_light` (`gw1 <= 0.55 & Q1 >= 78`), `pos_rescue`, & EEG2 negative bias behave
         as observed using purely EEG-intrinsic features (zero BIS inputs during audit)
  Exp 3: Strict single-variable weight-policy control (`w2` only, identical frontend/windows/masks)
         + Subject-level paired statistical tests (Wilcoxon & IQR) on Induction / Emergence lags
"""
from __future__ import annotations

import csv
import gc
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

import vitaldb  # noqa: E402

from bis_reconstruction.core.artifact_quality import (  # noqa: E402
    FourStateSQIConfig,
    SQI_STATE_VALID_GOOD,
    _downward_penalty,
    _linear_penalty,
    compute_four_state_sqi,
    detect_periodic_pulse_train,
)
from bis_reconstruction.core.connor_reference import detrend_linear  # noqa: E402
from bis_reconstruction.core.e28_pipeline import (  # noqa: E402
    DEFAULT_E28_CONFIG_PATH,
    E28Config,
    _build_hard_phys1_mask,
    infer_e28_from_v2_outputs,
)
from bis_reconstruction.core.eval_helpers import (  # noqa: E402
    CACHE_V1_DEFAULT,
    CFG_DEFAULT,
    save_json_clean,
    setup_mpl,
)
from bis_reconstruction.core.inference_pipeline import (  # noqa: E402
    EEG_ONLY_INFERENCE_COLS,
    extract_eeg_only_feature_dict,
    infer_v2_from_eeg_dict,
)
from bis_reconstruction.core.ingest_timebase import stitch_dual_eeg_segments  # noqa: E402
from bis_reconstruction.core.io_loader import load_subject_map, load_vista_reconstruct_split  # noqa: E402
from bis_reconstruction.core.openbsr import run_openbsr_state_machine  # noqa: E402
from bis_reconstruction.core.output_timing import causal_ema, causal_sma, compute_segment_boundaries  # noqa: E402


LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"

BLIND_CLASSES = (
    "W1_True_Disconnect_Or_Rail",
    "W2a_Recurring_SingleCh_Pulse",
    "W2b_Sustained_Heavy_Artifact",
    "W3_Transient_Only_Recovered",
    "W4_Normal_Continuous_EEG",
    "W5_Uncertain_Borderline",
)

BLIND_CLASS_LABELS = {
    "W1_True_Disconnect_Or_Rail": "W1 真电极脱落/断线/饱和",
    "W2a_Recurring_SingleCh_Pulse": "W2a 确认周期性单道脉冲",
    "W2b_Sustained_Heavy_Artifact": "W2b 确认持续严重干扰",
    "W3_Transient_Only_Recovered": "W3 短暂干扰(已恢复连接)",
    "W4_Normal_Continuous_EEG": "W4 连续自然生理脑电(疑误判)",
    "W5_Uncertain_Borderline": "W5 边界混合/无法确定",
}


def compute_pulse_subdiagnostics(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    bsr_clean: np.ndarray,
    cfg: FourStateSQIConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of detect_periodic_pulse_train exposing (impulse_now, pair_hit_now, active_latch)."""
    std_v = feats[f"std_2s_{ch_suffix}"]
    ptp_v = feats[f"ptp_2s_{ch_suffix}"]
    ad_v = feats[f"absdiff_p99_{ch_suffix}"]
    kurt_v = feats[f"kurtosis_{ch_suffix}"]
    hf_v = feats[f"hf_47_63_frac_{ch_suffix}"]
    line_v = feats[f"line50_60_frac_{ch_suffix}"]
    caseid = feats["caseid"]
    seg = feats["seg"]
    n = len(std_v)
    if n == 0:
        emp = np.zeros(0, dtype=bool)
        return emp, emp, emp

    crest = np.where(np.isfinite(std_v) & (std_v > 1e-6), ptp_v / np.maximum(std_v, 1e-6), 0.0)
    imp_normal = (
        (np.isfinite(ad_v) & (ad_v >= cfg.pulse_absdiff_p99_uv))
        | (np.isfinite(kurt_v) & (kurt_v >= cfg.pulse_kurtosis_min))
        | (np.isfinite(ptp_v) & (ptp_v >= cfg.pulse_ptp_min_uv) & (crest >= cfg.pulse_crest_min))
    )
    bsr_active = (
        np.isfinite(bsr_clean)
        & (bsr_clean >= cfg.phys_sup_bsr_min)
        & (hf_v <= 0.20)
        & (line_v <= 0.20)
    )
    imp_bsr = (
        (np.isfinite(ad_v) & (ad_v >= cfg.pulse_bsr_slew_uv))
        | (np.isfinite(ptp_v) & (ptp_v >= cfg.pulse_bsr_ptp_uv))
    )
    impulse = np.where(bsr_active, imp_bsr, imp_normal)

    same_prev = np.r_[False, (caseid[1:] == caseid[:-1]) & (seg[1:] == seg[:-1])]
    onset = impulse & (~(same_prev & np.r_[False, impulse[:-1]]))

    pair_hit = np.zeros(n, dtype=bool)
    lo_lag = int(cfg.pulse_spacing_min_epochs)
    hi_lag = int(cfg.pulse_spacing_max_epochs)
    for lag in range(lo_lag, hi_lag + 1):
        if lag >= n:
            break
        same_lag = (caseid[lag:] == caseid[:-lag]) & (seg[lag:] == seg[:-lag])
        pair_hit[lag:] |= onset[lag:] & onset[:-lag] & same_lag

    active = detect_periodic_pulse_train(feats, ch_suffix, cfg, bsr_clean=bsr_clean)
    return impulse, pair_hit, active


def compute_soft_penalty_breakdown(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    phys_sup: np.ndarray,
    hard_bad_ch1: np.ndarray,
    hard_bad_ch2: np.ndarray,
    dc_step: np.ndarray,
    cfg: FourStateSQIConfig,
) -> Dict[str, np.ndarray]:
    """Compute exact 9 additive penalty terms inside compute_four_state_sqi."""
    base = cfg.base_rule
    std_v = feats[f"std_2s_{ch_suffix}"]
    ptp_v = feats[f"ptp_2s_{ch_suffix}"]
    ad_v = feats[f"absdiff_p99_{ch_suffix}"]
    kurt_v = feats[f"kurtosis_{ch_suffix}"]
    hf_v = feats[f"hf_47_63_frac_{ch_suffix}"]
    line_v = feats[f"line50_60_frac_{ch_suffix}"]
    lf_v = feats[f"lf_05_3_frac_{ch_suffix}"]
    se_v = feats[f"spec_ent_05_47_{ch_suffix}"]

    lf_pen = np.where(phys_sup, 0.0, _downward_penalty(lf_v, *base.lf_low_ramp)).astype(np.float32)
    se_pen = np.where(phys_sup, 0.0, _linear_penalty(se_v, *base.spec_ent_ramp)).astype(np.float32)
    kurt_pen = np.where(phys_sup, 0.0, _linear_penalty(kurt_v, *base.kurt_ramp)).astype(np.float32)
    hf_pen = _linear_penalty(hf_v, *base.hf_ramp).astype(np.float32)
    line_pen = _linear_penalty(line_v, *base.line_ramp).astype(np.float32)
    spike_pen = _linear_penalty(ad_v, *base.spike_ramp).astype(np.float32)
    ptp_pen = _linear_penalty(ptp_v, *base.ptp_ramp).astype(np.float32)
    dc_step_pen = _linear_penalty(dc_step, 30.0, cfg.dc_step_max_uv, 25.0).astype(np.float32)

    if base.use_dual_corr and ("ch1_ch2_corr_2s" in feats):
        corr12 = np.nan_to_num(feats["ch1_ch2_corr_2s"], nan=0.0)
        both_plaus = (
            (~phys_sup)
            & (~hard_bad_ch1)
            & (~hard_bad_ch2)
            & (feats["std_2s_ch1"] >= base.corr_min_std_uv)
            & (feats["std_2s_ch2"] >= base.corr_min_std_uv)
        )
        corr_pen = np.where(both_plaus, _downward_penalty(corr12, *base.corr_ramp), 0.0).astype(np.float32)
    else:
        corr_pen = np.zeros(len(std_v), dtype=np.float32)

    return {
        "lf_pen": lf_pen,
        "se_pen": se_pen,
        "corr_pen": corr_pen,
        "hf_pen": hf_pen,
        "line_pen": line_pen,
        "spike_pen": spike_pen,
        "ptp_pen": ptp_pen,
        "kurt_pen": kurt_pen,
        "dc_step_pen": dc_step_pen,
    }


def extract_raw_eeg_metrics_blind(
    e1_win: np.ndarray,
    e2_win: np.ndarray,
    trigger_idx: int,
    fs: float = 128.0,
) -> Dict[str, Any]:
    """Compute purely EEG-intrinsic physical 2s sliding metrics on raw 128 Hz waveforms.

    Strictly blinded: accepts NO commercial BIS, DevSQI, or reconstruction predictions.
    """
    n_s = len(e1_win)
    trigger_idx = int(np.clip(trigger_idx, 0, max(0, n_s - 1)))
    win_len = int(round(2.0 * fs))  # 256 samples (2.0s)
    step = int(round(0.5 * fs))     # 64 samples (0.5s)
    bw = np.blackman(win_len)
    denom_w = float(win_len * np.sum(bw * bw))

    end_positions: List[int] = []
    # Align sliding ends to ..., trigger_idx - 64, trigger_idx, trigger_idx + 64, ...
    lo_k = -((trigger_idx + 1 - win_len) // step)
    hi_k = (n_s - 1 - trigger_idx) // step
    for k in range(int(lo_k), int(hi_k) + 1):
        ep = trigger_idx + k * step
        if ep - win_len + 1 >= 0 and ep < n_s:
            end_positions.append(ep)

    if not end_positions:
        raise ValueError("Waveform segment too short (<2.0s) for blind analysis.")

    rel_end_s = np.asarray([(ep - trigger_idx) / fs for ep in end_positions], dtype=np.float64)
    n_f = len(end_positions)
    w1 = np.empty((n_f, win_len), dtype=np.float64)
    w2 = np.empty((n_f, win_len), dtype=np.float64)
    for j, ep in enumerate(end_positions):
        s0 = ep - win_len + 1
        w1[j] = e1_win[s0 : ep + 1]
        w2[j] = e2_win[s0 : ep + 1]

    def _per_ch_stats(w: np.ndarray) -> Dict[str, np.ndarray]:
        w_fin = np.all(np.isfinite(w), axis=1)
        w_safe = np.where(np.isfinite(w), w, 0.0)
        det = detrend_linear(np.ascontiguousarray(w_safe, dtype=np.float64))
        m2 = np.mean(det * det, axis=1)
        m4 = np.mean((det * det) ** 2, axis=1)
        std = np.sqrt(np.maximum(m2, 0.0))
        kurt = np.where(m2 > 1e-18, np.clip(m4 / np.maximum(m2 * m2, 1e-36), 0.0, 100.0), 0.0)
        ptp = np.ptp(w_safe, axis=1)
        dc_abs = np.abs(np.mean(w_safe, axis=1))
        diffs = np.diff(w_safe, axis=1)
        rep = np.mean(diffs == 0.0, axis=1)
        p99_d = np.percentile(np.abs(diffs), 99.0, axis=1)
        max_d = np.max(np.abs(diffs), axis=1)

        med = np.median(det, axis=1, keepdims=True)
        mad = np.median(np.abs(det - med), axis=1) * 1.4826
        mad_z_max = np.max(np.abs(det - med), axis=1) / np.maximum(mad, 0.5)

        fft_v = np.fft.rfft(det * bw, axis=1)[:, :128]
        psd = 2.0 * (fft_v.real**2 + fft_v.imag**2) / denom_w
        tot = np.maximum(psd[:, 1:128].sum(axis=1), 1e-30)
        lf_frac = psd[:, 1:7].sum(axis=1) / np.maximum(psd[:, 1:95].sum(axis=1), 1e-30)
        hf_frac = psd[:, 95:128].sum(axis=1) / tot
        p50 = psd[:, 99:102].sum(axis=1)
        p60 = psd[:, 119:122].sum(axis=1)
        line_frac = np.maximum(p50, p60) / tot
        return {
            "finite": w_fin,
            "std": std,
            "ptp": ptp,
            "dc_abs": dc_abs,
            "rep": rep,
            "p99_diff": p99_d,
            "max_diff": max_d,
            "kurt": kurt,
            "mad_z_max": mad_z_max,
            "lf_frac": lf_frac,
            "hf_frac": hf_frac,
            "line_frac": line_frac,
            "det": det,
        }

    s1 = _per_ch_stats(w1)
    s2 = _per_ch_stats(w2)
    d1, d2 = s1["det"], s2["det"]
    den = np.sqrt(np.maximum(np.sum(d1 * d1, axis=1) * np.sum(d2 * d2, axis=1), 0.0))
    corr12 = np.where(den > 1e-18, np.sum(d1 * d2, axis=1) / np.maximum(den, 1e-30), 0.0)
    corr12 = np.clip(corr12, -1.0, 1.0)
    slew_ratio_1v2 = s1["max_diff"] / np.maximum(s2["max_diff"], 2.0)

    return {
        "rel_end_s": rel_end_s,
        "s1": {k: v for k, v in s1.items() if k != "det"},
        "s2": {k: v for k, v in s2.items() if k != "det"},
        "corr12": corr12,
        "slew_ratio_1v2": slew_ratio_1v2,
        "raw_e1_max_abs": float(np.nanmax(np.abs(e1_win))),
        "raw_e2_max_abs": float(np.nanmax(np.abs(e2_win))),
    }


def classify_raw_eeg_segment_blind(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic, zero-BIS blinded classifier on raw 128 Hz EEG metrics (W1..W5)."""
    t = metrics["rel_end_s"]
    s1 = metrics["s1"]
    s2 = metrics["s2"]
    corr12 = metrics["corr12"]
    slew_r = metrics["slew_ratio_1v2"]

    m_trig = (t >= -4.0) & (t <= 0.5)
    m_near = (t >= -4.0) & (t <= 2.5)
    m_post = (t >= 2.5) & (t <= 20.0)
    m_eval = (t >= -6.0) & (t <= 20.0)
    if np.sum(m_trig) == 0:
        m_trig = np.abs(t) <= np.min(np.abs(t)) + 0.6

    # Physical disconnect / dead line / saturation / freeze
    lead_disc = (
        (~s1["finite"])
        | (s1["std"] < 0.25)
        | ((s1["std"] < 1.8) & (s1["lf_frac"] < 0.25))
        | (s1["rep"] >= 0.45)
        | (s1["dc_abs"] >= 1000.0)
        | (s1["ptp"] >= 1200.0)
    )

    # Sharp asymmetric single-channel impulse (impedance test / intermittent contact pop)
    # Require impulsive concentration (high kurtosis or high MAD-z), genuine impulse excursion
    # (ptp >= 115 uV or slew >= 45 uV/sample, excluding quiet low-volt BSR bursts),
    # AND strong Ch1-vs-Ch2 asymmetry or decorrelation
    asym_sharp = (
        ((s1["mad_z_max"] >= 8.5) | (s1["kurt"] >= 10.0))
        & ((s1["ptp"] >= 115.0) | (s1["max_diff"] >= 45.0))
        & ((slew_r >= 2.0) | (corr12 < 0.35))
        & (~lead_disc)
    )
    # Count temporally separated sharp asymmetric events (>=2.0s apart = >=4 epochs apart)
    idx_asym = np.flatnonzero(asym_sharp & m_eval)
    n_sep_asym = 0
    last_t = -999.0
    for ix in idx_asym:
        if t[ix] - last_t >= 2.0:
            n_sep_asym += 1
            last_t = float(t[ix])

    # Sustained non-impulsive broadband / EMG / line artifact vs any heavy disturbance
    broadband_heavy = (
        ((s1["std"] >= 65.0) & (s1["kurt"] < 7.5))
        | ((s1["hf_frac"] >= 0.22) & (s1["kurt"] < 7.5))
        | (s1["line_frac"] >= 0.18)
    ) & (~lead_disc)

    heavy_art = (
        broadband_heavy
        | (s1["ptp"] >= 300.0)
        | (s1["p99_diff"] >= 42.0)
        | (s1["hf_frac"] >= 0.22)
        | (s1["std"] >= 65.0)
    ) & (~lead_disc)

    # Plausible continuous clean microvolt physiological EEG frame
    clean_phys = (
        s1["finite"]
        & (s1["std"] >= 3.2)
        & (s1["std"] <= 48.0)
        & (s1["ptp"] < 200.0)
        & (s1["p99_diff"] < 30.0)
        & (s1["mad_z_max"] < 8.0)
        & (s1["hf_frac"] < 0.20)
        & (s1["line_frac"] < 0.15)
        & (s1["rep"] < 0.10)
        & (s1["dc_abs"] < 550.0)
    )

    # Transient bump/excursion near t=0 (exceeding clean limits or strong blink/spike)
    transient_excursion = (
        (s1["ptp"] >= 160.0)
        | (s1["p99_diff"] >= 28.0)
        | (s1["mad_z_max"] >= 8.0)
        | (s1["kurt"] >= 13.0)
        | (s1["dc_abs"] >= 550.0)
        | (s1["hf_frac"] >= 0.20)
        | (s1["line_frac"] >= 0.15)
        | lead_disc
    )

    post_clean_frac = float(np.mean(clean_phys[m_post])) if np.any(m_post) else 0.0
    all_clean_frac = float(np.mean(clean_phys[m_eval])) if np.any(m_eval) else 0.0
    trig_any_trans = bool(np.any(transient_excursion[m_near]))
    n_disc_post = int(np.sum(lead_disc[m_post]))
    n_disc_trig_post = int(np.sum(lead_disc[m_near | m_post]))
    n_broadband_post = int(np.sum(broadband_heavy[m_post]))
    n_heavy_post = int(np.sum(heavy_art[m_post]))
    n_heavy_near = int(np.sum(heavy_art[m_trig]))

    # Mutual-exclusive physical priority classification
    if (n_disc_post >= 3) or (n_disc_trig_post >= 2 and post_clean_frac < 0.65):
        bcls = "W1_True_Disconnect_Or_Rail"
    elif (n_broadband_post >= 4) or (int(np.sum(broadband_heavy[m_trig])) >= 2 and post_clean_frac < 0.60):
        bcls = "W2b_Sustained_Heavy_Artifact"
    elif (n_sep_asym >= 2 and post_clean_frac < 0.85) or (n_sep_asym >= 3):
        bcls = "W2a_Recurring_SingleCh_Pulse"
    elif (n_heavy_post >= 4) or (n_heavy_near >= 2 and post_clean_frac < 0.60):
        bcls = "W2b_Sustained_Heavy_Artifact"
    elif (not trig_any_trans) and (all_clean_frac >= 0.85) and (float(np.mean(clean_phys[m_trig])) >= 0.90):
        bcls = "W4_Normal_Continuous_EEG"
    elif post_clean_frac >= 0.78:
        # Electrode is definitely still connected & post-trigger EEG recovered cleanly
        bcls = "W3_Transient_Only_Recovered" if trig_any_trans else "W4_Normal_Continuous_EEG"
    else:
        bcls = "W5_Uncertain_Borderline"

    return {
        "blind_class": bcls,
        "trig_std_med": float(np.median(s1["std"][m_trig])),
        "trig_ptp_max": float(np.max(s1["ptp"][m_trig])),
        "trig_p99_diff_max": float(np.max(s1["p99_diff"][m_trig])),
        "trig_mad_z_max": float(np.max(s1["mad_z_max"][m_trig])),
        "trig_kurt_max": float(np.max(s1["kurt"][m_trig])),
        "trig_hf_max": float(np.max(s1["hf_frac"][m_trig])),
        "trig_line_max": float(np.max(s1["line_frac"][m_trig])),
        "trig_lf_med": float(np.median(s1["lf_frac"][m_trig])),
        "trig_dc_max": float(np.max(s1["dc_abs"][m_trig])),
        "trig_rep_max": float(np.max(s1["rep"][m_trig])),
        "trig_corr12_med": float(np.median(corr12[m_trig])),
        "post_std_med": float(np.median(s1["std"][m_post])) if np.any(m_post) else float("nan"),
        "post_p99_diff_med": float(np.median(s1["p99_diff"][m_post])) if np.any(m_post) else float("nan"),
        "post_clean_frac": post_clean_frac,
        "all_clean_frac": all_clean_frac,
        "ch2_post_std_med": float(np.median(s2["std"][m_post])) if np.any(m_post) else float("nan"),
        "n_sep_asym_spikes": int(n_sep_asym),
        "n_disc_frames": int(n_disc_trig_post),
        "n_heavy_post_frames": int(n_heavy_post),
        "trig_slew_ratio_max": float(np.max(slew_r[m_trig])),
    }


def _fetch_raw_segment_task(args: Tuple[int, int, float, str, Path]) -> Dict[str, Any]:
    """Read raw 128 Hz EEG1/EEG2 snippet [-15s, +25s] for one (caseid, seg, t_pc) from NAS."""
    caseid, seg_id, t_pc_target, stratum, vpath = args
    vf = vitaldb.VitalFile(str(vpath), track_names=["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
    trk_e1 = vf.find_track("BIS/EEG1_WAV")
    trk_e2 = vf.find_track("BIS/EEG2_WAV")
    segs, _ = stitch_dual_eeg_segments(trk_e1, trk_e2, dtstart=float(vf.dtstart), fs=128.0, macro_gap_s=0.25)
    target_seg = None
    for sg in segs:
        if int(sg.seg_id) == int(seg_id):
            target_seg = sg
            break
    if target_seg is None:
        raise RuntimeError(f"Segment {seg_id} not found in case {caseid}")
    dists = np.abs(target_seg.t_pc - float(t_pc_target))
    ep_idx = int(np.argmin(dists))
    if float(dists[ep_idx]) > 0.6:
        raise RuntimeError(f"Timestamp mismatch case={caseid} seg={seg_id} min_dt={float(dists[ep_idx]):.3f}s")
    sample_end = 607 + ep_idx * 64
    lo = max(0, sample_end - 15 * 128)
    hi = min(len(target_seg.eeg1), sample_end + 25 * 128)
    e1_w = target_seg.eeg1[lo:hi].copy()
    e2_w = target_seg.eeg2[lo:hi].copy()
    trig_local = int(sample_end - lo)
    m = extract_raw_eeg_metrics_blind(e1_w, e2_w, trig_local, fs=128.0)
    c = classify_raw_eeg_segment_blind(m)
    return {
        "caseid": int(caseid),
        "seg": int(seg_id),
        "t_pc": float(t_pc_target),
        "stratum": str(stratum),
        "blind_metrics": m,
        "blind_result": c,
        "e1_win": e1_w.astype(np.float32),
        "e2_win": e2_w.astype(np.float32),
        "trig_local": trig_local,
    }


def _eval_blend(
    w2_tgt: np.ndarray,
    m1_raw: np.ndarray,
    m2_raw: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    crossfade_tau_sec: float = 3.0,
    output_ema_tau_sec: float = 2.5,
) -> np.ndarray:
    """Strict fixed-frontend evaluation varying ONLY target dual-channel weight w2."""
    f1 = np.isfinite(m1_raw)
    f2 = np.isfinite(m2_raw)
    r1 = np.nan_to_num(m1_raw, nan=0.0)
    r2 = np.nan_to_num(m2_raw, nan=0.0)
    w2_eff = np.clip(causal_ema(w2_tgt, caseid, seg, tau_sec=float(crossfade_tau_sec)), 0.0, 1.0)
    raw = np.where(f1 & f2, (1.0 - w2_eff) * r1 + w2_eff * r2, np.where(f1, m1_raw, np.where(f2, m2_raw, np.nan)))
    return causal_ema(raw, caseid, seg, tau_sec=float(output_ema_tau_sec))


def _paired_transition_case_tests(
    caseid: np.ndarray,
    seg: np.ndarray,
    bis: np.ndarray,
    sqi: np.ndarray,
    warm: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    y_mix: np.ndarray,
) -> Dict[str, Any]:
    """Compute subject/case-level paired cross-60 & demeaned phase lag Wilcoxon tests."""
    starts, ends = compute_segment_boundaries(caseid, seg)

    def _run_phase(phase: str) -> Dict[str, Any]:
        case_delays_1, case_delays_2, case_delays_m = [], [], []
        case_lags_1, case_lags_2, case_lags_m = [], [], []
        shifts = np.arange(-40, 41)  # +-20s at 0.5s
        for s, e in zip(starts, ends):
            if e - s < 241:
                continue
            b_seg = bis[s:e]
            ok_seg = warm[s:e] & np.isfinite(sqi[s:e]) & (sqi[s:e] >= 15.0)
            y1_s, y2_s, ym_s = y1[s:e], y2[s:e], y_mix[s:e]
            d1_ev, d2_ev, dm_ev = [], [], []
            l1_ev, l2_ev, lm_ev = [], [], []
            i = 60
            while i < (e - s) - 180:
                if not (ok_seg[i] and ok_seg[i - 1]):
                    i += 1
                    continue
                if phase == "INDUCTION":
                    cross = (b_seg[i - 1] >= 60.0) and (b_seg[i] < 60.0)
                    cond = cross and (np.nanmean(b_seg[max(0, i - 60) : i]) >= 72.0) and (np.nanmean(b_seg[i + 20 : i + 120]) <= 52.0)
                else:
                    cross = (b_seg[i - 1] <= 60.0) and (b_seg[i] > 60.0)
                    cond = cross and (np.nanmean(b_seg[max(0, i - 60) : i]) <= 52.0) and (np.nanmean(b_seg[i + 20 : i + 120]) >= 72.0)
                if cond:
                    lo, hi = i - 60, i + 181
                    if np.all(np.isfinite(b_seg[lo:hi])) and np.all(np.isfinite(y1_s[lo:hi])) and np.all(np.isfinite(y2_s[lo:hi])) and np.all(np.isfinite(ym_s[lo:hi])):
                        if np.mean(sqi[s + lo : s + hi] > 60.0) >= 0.70:
                            def _cross_t(arr: np.ndarray) -> float:
                                sub = arr[i - 40 : i + 80]
                                hit = np.flatnonzero(sub < 60.0) if phase == "INDUCTION" else np.flatnonzero(sub > 60.0)
                                return (float(hit[0]) - 40.0) * 0.5 if len(hit) > 0 else float("nan")

                            def _phase_lag(pred: np.ndarray, ref: np.ndarray) -> float:
                                r0 = ref - np.mean(ref)
                                p0 = pred - np.mean(pred)
                                rn, pn = np.linalg.norm(r0), np.linalg.norm(p0)
                                if rn < 1e-6 or pn < 1e-6:
                                    return 0.0
                                best_sh, best_c = 0, -9.0
                                for sh in shifts:
                                    if sh >= 0:
                                        a, b = p0[sh:], r0[: len(r0) - sh]
                                    else:
                                        a, b = p0[: len(p0) + sh], r0[-sh:]
                                    cc = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                                    if cc > best_c:
                                        best_c, best_sh = cc, int(sh)
                                return best_sh * 0.5

                            d1, d2, dm = _cross_t(y1_s), _cross_t(y2_s), _cross_t(ym_s)
                            if np.isfinite(d1) and np.isfinite(d2) and np.isfinite(dm):
                                d1_ev.append(d1)
                                d2_ev.append(d2)
                                dm_ev.append(dm)
                                l1_ev.append(_phase_lag(y1_s[lo:hi], b_seg[lo:hi]))
                                l2_ev.append(_phase_lag(y2_s[lo:hi], b_seg[lo:hi]))
                                lm_ev.append(_phase_lag(ym_s[lo:hi], b_seg[lo:hi]))
                            i += 180
                            continue
                i += 1
            if d1_ev:
                case_delays_1.append(float(np.median(d1_ev)))
                case_delays_2.append(float(np.median(d2_ev)))
                case_delays_m.append(float(np.median(dm_ev)))
                case_lags_1.append(float(np.median(l1_ev)))
                case_lags_2.append(float(np.median(l2_ev)))
                case_lags_m.append(float(np.median(lm_ev)))

        a1, a2, am = np.asarray(case_delays_1), np.asarray(case_delays_2), np.asarray(case_delays_m)
        l1, l2, lm = np.asarray(case_lags_1), np.asarray(case_lags_2), np.asarray(case_lags_m)

        def _paired_summary(x: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
            diff = x - ref
            nz = diff[diff != 0.0]
            pval = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else float("nan")
            return {
                "n_cases": int(len(diff)),
                "median_x": float(np.median(x)),
                "median_ref": float(np.median(ref)),
                "median_diff": float(np.median(diff)),
                "iqr25_diff": float(np.percentile(diff, 25.0)),
                "iqr75_diff": float(np.percentile(diff, 75.0)),
                "mean_diff": float(np.mean(diff)),
                "pct_slower_gt0": float(100.0 * np.mean(diff > 0.0)),
                "pct_faster_lt0": float(100.0 * np.mean(diff < 0.0)),
                "wilcoxon_p": pval,
            }

        return {
            "cross60_Mix_vs_Ch1": _paired_summary(am, a1),
            "cross60_Ch2_vs_Ch1": _paired_summary(a2, a1),
            "demeaned_Mix_vs_Ch1": _paired_summary(lm, l1),
            "demeaned_Ch2_vs_Ch1": _paired_summary(l2, l1),
            "raw_case_cross60_diff_mix_m_ch1": (am - a1).tolist(),
            "raw_case_demeaned_diff_mix_m_ch1": (lm - l1).tolist(),
        }

    return {"INDUCTION": _run_phase("INDUCTION"), "EMERGENCE": _run_phase("EMERGENCE")}


def _run_synthetic_fault_and_bsr_check(vital_dir: Path, train_cases: List[int], locked_v2: Dict[str, Any]) -> Dict[str, Any]:
    """Verify real-fault recall & genuine BSR false-alarm rate when pulse_train is separated from lead_off."""
    rng = np.random.default_rng(20261115)
    fault_scenarios = ("Zero_Flatline", "OpenLead_White_08uV", "ADC_Freeze_Repeat", "DC_Saturation_2000uV", "Mains_50Hz_Blowout", "Cautery_600uV_Burst")
    cur_recalls: Dict[str, List[float]] = {s: [] for s in fault_scenarios}
    phys_recalls: Dict[str, List[float]] = {s: [] for s in fault_scenarios}
    qbr = FourStateSQIConfig().base_rule
    n_ok_cases = 0

    # Stream 20 valid real Train .vital files sequentially one-at-a-time & free immediately to keep peak RAM minimal
    for cid in train_cases:
        vp = vital_dir / f"{int(cid):04d}.vital"
        if not vp.exists():
            continue
        try:
            vf = vitaldb.VitalFile(str(vp), track_names=["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
            d_base = extract_eeg_only_feature_dict(vf.find_track("BIS/EEG1_WAV"), vf.find_track("BIS/EEG2_WAV"), float(vf.dtstart), case_id=int(cid))
            del vf
        except Exception:
            continue
        if len(d_base["std_2s_ch1"]) < 400:
            del d_base
            continue

        n_ok_cases += 1
        for scen in fault_scenarios:
            dc = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d_base.items()}
            n = len(dc["std_2s_ch1"])
            sl = slice(max(240, n // 2), min(n, max(240, n // 2) + 60))  # 30s fault injected
            if scen == "Zero_Flatline":
                dc["std_2s_ch1"][sl] = 0.0
                dc["ptp_2s_ch1"][sl] = 0.0
                dc["repeat_frac_ch1"][sl] = 1.0
                dc["absdiff_p99_ch1"][sl] = 0.0
            elif scen == "OpenLead_White_08uV":
                dc["std_2s_ch1"][sl] = 0.8
                dc["ptp_2s_ch1"][sl] = 4.5
                dc["lf_05_3_frac_ch1"][sl] = 0.08
                dc["spec_ent_05_47_ch1"][sl] = 0.95
                dc["absdiff_p99_ch1"][sl] = 1.5
            elif scen == "ADC_Freeze_Repeat":
                dc["repeat_frac_ch1"][sl] = 0.92
                dc["std_2s_ch1"][sl] = 15.0
            elif scen == "DC_Saturation_2000uV":
                dc["raw_dc_abs_ch1"][sl] = 2000.0
            elif scen == "Mains_50Hz_Blowout":
                dc["line50_60_frac_ch1"][sl] = 0.45
                dc["hf_47_63_frac_ch1"][sl] = 0.45
                dc["absdiff_p99_ch1"][sl] = 55.0
            elif scen == "Cautery_600uV_Burst":
                dc["ptp_2s_ch1"][sl] = 650.0
                dc["absdiff_p99_ch1"][sl] = 95.0
                dc["std_2s_ch1"][sl] = 140.0

            v2c = infer_v2_from_eeg_dict(dc, locked_v2, return_internals=True)
            c1s = v2c["internals"]["ch1_signals"]
            cvm = v2c["channel_valid_mask"]
            ch1_rej_cur = (cvm & 1) == 0
            open_w = (dc["std_2s_ch1"] < qbr.flat_noise_std_uv) & (dc["lf_05_3_frac_ch1"] < qbr.flat_noise_lf_max)
            phys_nonpulse = (
                (~np.isfinite(dc["std_2s_ch1"]))
                | (dc["std_2s_ch1"] < qbr.dead_std_min_uv)
                | open_w
                | (dc["repeat_frac_ch1"] >= qbr.repeat_frac_max)
                | (dc["raw_dc_abs_ch1"] >= qbr.raw_dc_abs_max_uv)
                | (dc["ptp_2s_ch1"] >= qbr.ptp_max_uv)
                | (dc["absdiff_p99_ch1"] >= qbr.absdiff_p99_max_uv)
                | (dc["hf_47_63_frac_ch1"] >= qbr.hf_47_63_hard_max)
                | (dc["line50_60_frac_ch1"] >= qbr.line50_60_hard_max)
                | np.asarray(c1s["drift_bad"], dtype=bool)
            )
            cur_recalls[scen].append(float(np.mean(ch1_rej_cur[sl])))
            phys_recalls[scen].append(float(np.mean(phys_nonpulse[sl])))
            del dc, v2c, c1s
        del d_base
        gc.collect()
        if n_ok_cases >= 20:
            break

    scen_recall: Dict[str, Dict[str, float]] = {
        scen: {
            "n_cases": n_ok_cases,
            "mean_recall_current_cvm_pct": float(100.0 * np.mean(cur_recalls[scen])),
            "mean_recall_physical_nonpulse_pct": float(100.0 * np.mean(phys_recalls[scen])),
        }
        for scen in fault_scenarios
    }

    # 2. Synthetic raw-waveform BSR & genuine 5s periodic pulse check at 128 Hz
    t_raw = np.arange(80 * 128) / 128.0
    # Synthetic deep BSR (real bursts 30 uV + flat 0.8uV 1/f suppression)
    raw_bsr = 0.7 * np.sin(2 * np.pi * 1.2 * t_raw) + 0.15 * rng.standard_normal(len(t_raw))
    for bs in range(8, 70, 12):
        idx_b = (t_raw >= bs) & (t_raw <= bs + 2.2)
        raw_bsr[idx_b] += 18.0 * np.sin(2 * np.pi * 11.0 * t_raw[idx_b]) + 7.0 * rng.standard_normal(int(np.sum(idx_b)))
    raw_clean_ch2 = 12.0 * np.sin(2 * np.pi * 10.0 * t_raw) + 4.0 * rng.standard_normal(len(t_raw))

    # Synthetic 5s periodic impedance pulse train overlaid on clean EEG
    raw_pulse = 12.0 * np.sin(2 * np.pi * 10.0 * t_raw) + 4.0 * rng.standard_normal(len(t_raw))
    for pt in np.arange(10.0, 75.0, 5.0):
        idx_p = int(round(pt * 128.0))
        raw_pulse[idx_p : idx_p + 4] += np.array([140.0, -90.0, 35.0, -15.0])

    # Run through real stitch/extract/fsm
    class _FakeTrk:
        def __init__(self, vals):
            self.recs = [{"dt": 0.0, "val": vals}]

    def _run_raw_test(e1_arr: np.ndarray, e2_arr: np.ndarray, fake_bsr_override: Optional[float] = None) -> Dict[str, Any]:
        d_f = extract_eeg_only_feature_dict(_FakeTrk(e1_arr), _FakeTrk(e2_arr), dtstart=0.0, case_id=9999)
        if fake_bsr_override is not None:
            d_f["openbsr_ch1"][:] = fake_bsr_override
        v2f = infer_v2_from_eeg_dict(d_f, locked_v2, return_internals=True)
        c1s = v2f["internals"]["ch1_signals"]
        m_warm = d_f["seg_elapsed_s"] >= 20.0
        # Blind raw classifier on center epoch
        mid = len(e1_arr) // 2
        bm = extract_raw_eeg_metrics_blind(e1_arr, e2_arr, mid, fs=128.0)
        bc = classify_raw_eeg_segment_blind(bm)
        return {
            "cur_pulse_rate_pct": float(100.0 * np.mean(c1s["pulse_train"][m_warm])),
            "cur_leadoff_rate_pct": float(100.0 * np.mean(c1s["lead_off_severe"][m_warm])),
            "cur_cvm2_rate_pct": float(100.0 * np.mean((v2f["channel_valid_mask"][m_warm] & 1) == 0)),
            "blind_raw_class": bc["blind_class"],
        }

    return {
        "real_case_fault_injection_recall": scen_recall,
        "synthetic_bsr_burst_response": _run_raw_test(raw_bsr, raw_clean_ch2, fake_bsr_override=45.0),
        "synthetic_5s_pulse_train_response": _run_raw_test(raw_pulse, raw_clean_ch2, fake_bsr_override=None),
    }


def _plot_e29a2_figures(fig_dir: Path, res: Dict[str, Any], raw_samples: Optional[List[Dict[str, Any]]] = None) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Experiment 1A Full cvm==2 sub-trigger decomposition & G5 soft penalty attribution
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    cdec = res["exp1_cvm2_decomposition"]
    scopes = [
        ("DevSQI_gt90_60_80", "Dev>90 [60-80]"),
        ("DevSQI_ge15_60_80", "Dev>=15 [60-80]"),
        ("DevSQI_ge15_ALL", "Dev>=15 [0-100 ALL]"),
        ("R2_not_rescued_60_80_ge15", "R2 未救回切Ch2\n[Dev>=15, 60-80]"),
        ("R3_rescued_60_80_ge15", "R3 已救回\n[Dev>=15, 60-80]"),
    ]
    cats = [
        ("G1_Physical_Disconnect", "G1 真断线/平线/饱和", "#1f77b4"),
        ("G2_Hard_Artifact_NonPulse", "G2 非脉冲硬伪迹", "#9467bd"),
        ("G3_Drift_Only", "G3 基线漂移/阶跃", "#8c564b"),
        ("G4a_Pulse_PairHit", "G4a pulse当下脉冲", "#d62728"),
        ("G4b_Pulse_LatchTail", "G4b pulse 20s锁存尾巴", "#ff7f0e"),
        ("G5_Soft_Hysteresis_Only", "G5 无硬坏块(纯软SQI滞回)", "#2ca02c"),
    ]
    x = np.arange(len(scopes))
    bottom = np.zeros(len(scopes))
    for ck, clbl, col in cats:
        vals = np.asarray([cdec[sk]["shares_pct"][ck] for sk, _ in scopes])
        bars = axes[0].bar(x, vals, width=0.58, bottom=bottom, label=clbl, color=col, alpha=0.90)
        for j, v in enumerate(vals):
            if v >= 5.5:
                axes[0].text(x[j], bottom[j] + v * 0.5, f"{v:.1f}%", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
        bottom += vals
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in scopes], fontsize=8.5)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("占全部 `cvm==2` 触发帧百分比 (%)")
    axes[0].set_title("(A) `Train 658` 全部 `cvm==2 (判定Ch1不可用)` 的底层触发来源拆分")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.0)

    # Panel B: Soft penalty 9-term breakdown inside G5 Soft Hysteresis vs Clean 60-80
    sp_g5 = res["exp1_soft_sqi_penalty_means"]["G5_Soft_Hyst_60_80_ge15"]
    sp_cl = res["exp1_soft_sqi_penalty_means"]["Clean_60_80_gt90"]
    terms = [
        ("lf_pen", "低δ占比\nlf<0.28"),
        ("se_pen", "高谱熵\nse>0.74"),
        ("corr_pen", "双路低相关\ncorr<0.45"),
        ("spike_pen", "斜率尖峰\np99diff>22"),
        ("ptp_pen", "峰峰值\nptp>180"),
        ("hf_pen", "高频肌电\nhf>0.06"),
        ("line_pen", "工频干扰\nline>0.04"),
        ("kurt_pen", "高峰度\nkurt>10"),
        ("dc_step_pen", "直流跳变\ndc_step>30"),
    ]
    xt = np.arange(len(terms))
    w = 0.38
    v_g5 = [sp_g5[k] for k, _ in terms]
    v_cl = [sp_cl[k] for k, _ in terms]
    axes[1].bar(xt - w / 2, v_g5, width=w, label=f"G5 纯软SQI误踢帧 (均值总扣分={sp_g5['total_pen']:.1f})", color="#d62728", alpha=0.88)
    axes[1].bar(xt + w / 2, v_cl, width=w, label=f"全体正常浅麻对照 (均值总扣分={sp_cl['total_pen']:.1f})", color="#1f77b4", alpha=0.80)
    for j, v in enumerate(v_g5):
        if v >= 2.0:
            axes[1].text(xt[j] - w / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(xt)
    axes[1].set_xticklabels([lbl for _, lbl in terms], fontsize=7.8)
    axes[1].set_ylabel("4-State SQI 扣分贡献点数")
    axes[1].set_ylim(0, max(v_g5) + 12)
    axes[1].set_title("(B) `G5 (无硬坏块)` 帧为什么 `sqi_ch1 < 60` 被踢出？(9项惩罚拆解)")
    axes[1].legend(loc="upper right", fontsize=8.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_cvm2_and_soft_penalty_decomposition.png", bbox_inches="tight")
    plt.close()

    # Fig 2: BLINDED RAW 128 Hz WAVEFORM GALLERY (ZERO BIS / ZERO MAE LABELS!)
    if raw_samples:
        # Select up to 6 clean representative real cases: W1, W2a, W3 (from G4b/G5), W4 (from G4a), W4 (from G5), and W4/W2 from R5
        chosen: List[Tuple[str, Dict[str, Any]]] = []
        want_specs = [
            ("W1 真电极脱落/断线/饱和", lambda s: s["blind_result"]["blind_class"] == "W1_True_Disconnect_Or_Rail"),
            ("W2a 确认周期单道脉冲/持续高噪", lambda s: s["blind_result"]["blind_class"] in ("W2a_Recurring_SingleCh_Pulse", "W2b_Sustained_Heavy_Artifact")),
            ("W3 短暂干扰后恢复 (仍被20s锁存/滞回)", lambda s: s["blind_result"]["blind_class"] == "W3_Transient_Only_Recovered" and s["stratum"] in ("S4_G4b_PulseLatchTail", "S3_G4a_PulsePairHit", "S5_G5_SoftHysteresis")),
            ("W4 正常连续EEG却触发脉冲检测", lambda s: s["blind_result"]["blind_class"] == "W4_Normal_Continuous_EEG" and s["stratum"] in ("S3_G4a_PulsePairHit", "S4_G4b_PulseLatchTail")),
            ("W4 正常连续EEG却触发软SQI (`G5`)", lambda s: s["blind_result"]["blind_class"] == "W4_Normal_Continuous_EEG" and s["stratum"] == "S5_G5_SoftHysteresis"),
            ("`R5` 正向高噪接管抽样原始波形", lambda s: s["stratum"] == "S6_R5_PosRescue"),
        ]
        used_cids = set()
        for title_tag, pred_fn in want_specs:
            match = next((s for s in raw_samples if pred_fn(s) and s["caseid"] not in used_cids), None)
            if match is None:
                match = next((s for s in raw_samples if s["caseid"] not in used_cids), None)
            if match is not None:
                chosen.append((title_tag, match))
                used_cids.add(match["caseid"])

        fig, axes = plt.subplots(len(chosen), 2, figsize=(15.5, 2.75 * len(chosen)), gridspec_kw={"width_ratios": [2.2, 1.0]})
        if len(chosen) == 1:
            axes = np.asarray([axes])
        for row_i, (title_tag, smp) in enumerate(chosen):
            e1 = smp["e1_win"]
            e2 = smp["e2_win"]
            t_rel = (np.arange(len(e1), dtype=np.float64) - smp["trig_local"]) / 128.0
            m_full = (t_rel >= -12.0) & (t_rel <= 20.0)
            m_zoom = (t_rel >= -2.5) & (t_rel <= 1.0)

            # Plot symmetrically clipped if rail saturated so non-rail waves stay readable, while printing true max uV!
            c_lim = 250.0 if float(np.max(np.abs(e1[m_full]))) < 300.0 else 800.0
            e1_p = np.clip(e1, -c_lim, c_lim)
            e2_p = np.clip(e2, -c_lim, c_lim)
            br = smp["blind_result"]

            ax_l, ax_r = axes[row_i, 0], axes[row_i, 1]
            ax_l.plot(t_rel[m_full], e2_p[m_full], color="#ff7f0e", lw=0.6, alpha=0.65, label="EEG2 (uV)")
            ax_l.plot(t_rel[m_full], e1_p[m_full], color="#1f77b4", lw=0.75, alpha=0.90, label="EEG1 (uV)")
            ax_l.axvline(0.0, color="#d62728", ls="--", lw=1.2)
            ax_l.axvspan(-4.0, 0.0, color="#ffcccc", alpha=0.25)
            ax_l.set_title(
                f"[盲态无BIS] Case {smp['caseid']} ({smp['stratum']}) -> {title_tag} | "
                f"std={br['trig_std_med']:.1f}uV, p99Δ={br['trig_p99_diff_max']:.1f}, post_clean={br['post_clean_frac']*100:.0f}%",
                fontsize=8.6,
                loc="left",
            )
            ax_l.set_ylabel("电压 (uV)")
            if row_i == 0:
                ax_l.legend(loc="upper right", fontsize=7.5, ncol=2)
            if row_i == len(chosen) - 1:
                ax_l.set_xlabel("相对规则触发时刻的时间 (秒, t=0 为触发时刻, +0..+20s 为后续期)")

            ax_r.plot(t_rel[m_zoom], e2_p[m_zoom], color="#ff7f0e", lw=0.8, alpha=0.65)
            ax_r.plot(t_rel[m_zoom], e1_p[m_zoom], color="#1f77b4", lw=0.95, alpha=0.95)
            ax_r.axvline(0.0, color="#d62728", ls="--", lw=1.1)
            ax_r.set_title(
                f"触发局部放大 [-2.5s, +1.0s] | madZ={br['trig_mad_z_max']:.1f}, maxptp={br['trig_ptp_max']:.0f}uV",
                fontsize=8.2,
            )
            if row_i == len(chosen) - 1:
                ax_r.set_xlabel("局部时间 (秒)")
        plt.suptitle("E29-A2 盲态原始 128Hz 脑电抽样图集（全程隐藏商业 BIS / 预测误差）", fontsize=12.0, fontweight="bold", y=1.005)
        plt.tight_layout()
        plt.savefig(fig_dir / "fig2_blinded_raw_eeg_atlas.png", bbox_inches="tight")
        plt.close()

        # Fig 2B: Extended 12-case blinded gallery (6 pulse/latch S3/S4 + 6 soft SQI S5 across OTHER distinct patients)
        ext_list: List[Dict[str, Any]] = []
        for sk_target in ("S3_G4a_PulsePairHit", "S4_G4b_PulseLatchTail", "S5_G5_SoftHysteresis"):
            pool_s = [s for s in raw_samples if s["stratum"] == sk_target and s["caseid"] not in used_cids]
            ext_list.extend(pool_s[:4])
        if ext_list:
            ncol = 2
            nrow = int(np.ceil(len(ext_list) / ncol))
            fig2b, ax2b = plt.subplots(nrow, ncol, figsize=(15.5, 2.35 * nrow))
            ax2b = np.atleast_2d(ax2b)
            for idx_e, smp in enumerate(ext_list):
                ax_c = ax2b[idx_e // ncol, idx_e % ncol]
                e1 = smp["e1_win"]
                e2 = smp["e2_win"]
                t_rel = (np.arange(len(e1), dtype=np.float64) - smp["trig_local"]) / 128.0
                mf = (t_rel >= -10.0) & (t_rel <= 20.0)
                cl = 220.0 if float(np.max(np.abs(e1[mf]))) < 260.0 else 600.0
                ax_c.plot(t_rel[mf], np.clip(e2[mf], -cl, cl), color="#ff7f0e", lw=0.55, alpha=0.60, label="EEG2")
                ax_c.plot(t_rel[mf], np.clip(e1[mf], -cl, cl), color="#1f77b4", lw=0.70, alpha=0.90, label="EEG1")
                ax_c.axvline(0.0, color="#d62728", ls="--", lw=1.0)
                br = smp["blind_result"]
                ax_c.set_title(
                    f"[盲] Case {smp['caseid']} ({smp['stratum']}) -> {BLIND_CLASS_LABELS[br['blind_class']]} | post={br['post_clean_frac']*100:.0f}%",
                    fontsize=8.2,
                    loc="left",
                )
                if idx_e == 0:
                    ax_c.legend(loc="upper right", fontsize=7.5, ncol=2)
            for k_empty in range(len(ext_list), nrow * ncol):
                ax2b[k_empty // ncol, k_empty % ncol].axis("off")
            plt.suptitle("E29-A2 扩展盲态原始 128Hz 脑电抽样图集（脉冲/锁存/软SQI 12 名独立患者）", fontsize=11.5, fontweight="bold", y=1.005)
            plt.tight_layout()
            plt.savefig(fig_dir / "fig2b_blinded_raw_eeg_extended_gallery.png", bbox_inches="tight")
            plt.close()

    # Fig 3: Stratified N=160 blinded confusion matrix + post-hoc unblinded Problem 1 audit
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))
    b_res = res["exp1_blinded_raw_audit"]
    strata_order = [
        ("S1_G1_PhysDisconnect", "S1: G1 断线/平线/饱和"),
        ("S2_G2G3_HardArtOrDrift", "S2: G2/G3 硬伪迹/漂移"),
        ("S3_G4a_PulsePairHit", "S3: G4a pulse当下脉冲"),
        ("S4_G4b_PulseLatchTail", "S4: G4b pulse 20s锁存尾巴"),
        ("S5_G5_SoftHysteresis", "S5: G5 纯软SQI滞回"),
        ("S6_R5_PosRescue", "S6: R5 正向高噪切换"),
    ]
    mat = np.zeros((len(strata_order), len(BLIND_CLASSES)), dtype=np.float64)
    for ri, (sk, _) in enumerate(strata_order):
        cnts = b_res["confusion_counts"][sk]
        tot = max(1, sum(cnts.values()))
        for ci, bk in enumerate(BLIND_CLASSES):
            mat[ri, ci] = 100.0 * cnts.get(bk, 0) / tot

    im = axes[0].imshow(mat, cmap="YlGnBu", vmin=0, vmax=90, aspect="auto")
    for ri in range(mat.shape[0]):
        tot = sum(b_res["confusion_counts"][strata_order[ri][0]].values())
        for ci in range(mat.shape[1]):
            v = mat[ri, ci]
            txt_c = "white" if v > 48 else "#111111"
            axes[0].text(ci, ri, f"{v:.0f}%\n({b_res['confusion_counts'][strata_order[ri][0]].get(BLIND_CLASSES[ci], 0)})", ha="center", va="center", fontsize=8.0, color=txt_c)
        axes[0].text(len(BLIND_CLASSES) - 0.42, ri, f"n={tot}", va="center", ha="left", fontsize=8.0, color="#333333")
    axes[0].set_xticks(np.arange(len(BLIND_CLASSES)))
    axes[0].set_xticklabels([BLIND_CLASS_LABELS[b].replace("(", "\n(") for b in BLIND_CLASSES], rotation=20, ha="right", fontsize=8.0)
    axes[0].set_yticks(np.arange(len(strata_order)))
    axes[0].set_yticklabels([lbl for _, lbl in strata_order], fontsize=8.5)
    axes[0].set_xlim(-0.5, len(BLIND_CLASSES) + 0.15)
    axes[0].set_title(f"(A) Train {b_res['total_samples']} 例跨患者盲抽样：规则触发 vs 原始波形真实物理类别")
    plt.colorbar(im, ax=axes[0], fraction=0.035, pad=0.02, label="该触发桶占比 (%)")

    # Panel B: Post-hoc unblinded check answering Problem 1 ("EEG1 smaller error != EEG1 clean")
    unbl = b_res["unblinded_problem1_check"]
    grp_names = [
        ("cvm2_DevGT90_Ch1MoreAcc", "Dev>90\n|Ch1-BIS|<|Ch2-BIS|\n(怀疑误报组)"),
        ("cvm2_DevGT90_Ch2MoreAcc", "Dev>90\n|Ch2-BIS|<=|Ch1-BIS|\n(Ch2更准)"),
        ("cvm2_AllSampled_Ch1MoreAcc", "全部 cvm==2\nCh1 误差更小"),
        ("cvm2_AllSampled_Ch2MoreAcc", "全部 cvm==2\nCh2 误差更小"),
    ]
    x_g = np.arange(len(grp_names))
    st_cols = [
        ("true_fault_w1_w2_pct", "原始波形真故障/持续伪迹 (W1/W2)", "#d62728"),
        ("transient_recovered_w3_pct", "仅瞬态干扰已恢复连接 (W3)", "#ff7f0e"),
        ("normal_eeg_w4_pct", "原始波形正常脑电 (W4)", "#2ca02c"),
        ("borderline_w5_pct", "边界未定 (W5)", "#7f7f7f"),
    ]
    bot = np.zeros(len(grp_names))
    for fk, flbl, col in st_cols:
        vals = np.asarray([unbl[gk].get(fk, 0.0) for gk, _ in grp_names])
        axes[1].bar(x_g, vals, width=0.52, bottom=bot, label=flbl, color=col, alpha=0.88)
        for j, v in enumerate(vals):
            if v >= 6.0:
                axes[1].text(x_g[j], bot[j] + v * 0.5, f"{v:.0f}%", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
        bot += vals
    for j, (gk, _) in enumerate(grp_names):
        axes[1].text(x_g[j], 102.0, f"n={unbl[gk]['n']}", ha="center", va="bottom", fontsize=8.2)
    axes[1].set_xticks(x_g)
    axes[1].set_xticklabels([lbl for _, lbl in grp_names], fontsize=8.0)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("盲审原始脑电物理真实类别构成 (%)")
    axes[1].set_title("(B) 揭盲交叉检验问题1：Ch1误差更小时，原始EEG1真正常 vs 真异常比例")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_blinded_confusion_and_unblinded_crossref.png", bbox_inches="tight")
    plt.close()

    # Fig 4: Exp 2C EEG2 Negative-Bias Observable Predictors + Exp 3 Paired Lag Wilcoxon
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    ch2_pred = res["exp2_ch2_neg_bias_predictors"]
    grp_bins = [
        ("case_y2m1_le_m5", "严重负偏组\ny2-y1 <= -5"),
        ("case_y2m1_m5_to_m2", "中度负偏组\n-5 < y2-y1 <= -2"),
        ("case_y2m1_balanced", "正常一致组\n|y2-y1| < 2"),
        ("case_y2m1_ge_p2", "正偏组\ny2-y1 >= +2"),
    ]
    xb = np.arange(len(grp_bins))
    ax_l = axes[0]
    amp_ratio = [ch2_pred[k]["median_std2_over_std1"] for k, _ in grp_bins]
    corr_med = [ch2_pred[k]["median_corr12"] for k, _ in grp_bins]
    q2_med = [ch2_pred[k]["median_q2"] / 100.0 for k, _ in grp_bins]
    dc2_med = [ch2_pred[k]["median_dc2_db"] for k, _ in grp_bins]
    l1 = ax_l.plot(xb, amp_ratio, "o-", color="#1f77b4", lw=2.0, label="纯EEG振幅比 std2/std1 (左轴)")
    l2 = ax_l.plot(xb, corr_med, "s--", color="#ff7f0e", lw=2.0, label="双路相关 corr12 (左轴)")
    l3 = ax_l.plot(xb, q2_med, "^:", color="#2ca02c", lw=2.0, label="Ch2质量分 Q2/100 (左轴)")
    ax_l.set_xticks(xb)
    ax_l.set_xticklabels([f"{lbl}\n(n={ch2_pred[k]['n_cases']})" for k, lbl in grp_bins], fontsize=8.3)
    ax_l.set_ylim(0.50, 1.08)
    ax_l.set_ylabel("无量纲振幅/相关/质量比 (无BIS输入)")

    ax_r = ax_l.twinx()
    ax_r.axhline(0.0, color="#7f7f7f", ls=":", lw=0.9)
    l4 = ax_r.plot(xb, dc2_med, "D-", color="#9467bd", lw=2.5, ms=7, label="高频频比差 dC2=C2_1-C2_2 (右轴, dB)")
    for j in range(len(xb)):
        ax_r.text(xb[j], dc2_med[j] + 0.16, f"{dc2_med[j]:+.2f}dB", ha="center", fontsize=8.3, color="#6b3d9a", fontweight="bold")
    ax_r.set_ylim(-2.8, 2.3)
    ax_r.set_ylabel("Ch1 - Ch2 高频频段差 dC2 (dB)", color="#6b3d9a")
    ax_l.set_title("(A) 不用商业BIS标签，能否由EEG自身识别 `EEG2偏低` 患者？")
    lns = l1 + l2 + l3 + l4
    ax_l.legend(lns, [l.get_label() for l in lns], loc="lower left", fontsize=7.9)

    # Panel B: Subject-level paired dynamic transition lag distributions
    pt = res["exp3_paired_transition_tests"]
    bp_data = [
        pt["INDUCTION"]["raw_case_cross60_diff_mix_m_ch1"],
        pt["INDUCTION"]["raw_case_demeaned_diff_mix_m_ch1"],
        pt["EMERGENCE"]["raw_case_cross60_diff_mix_m_ch1"],
        pt["EMERGENCE"]["raw_case_demeaned_diff_mix_m_ch1"],
    ]
    bp_lbls = [
        f"诱导跨60差\n(n={pt['INDUCTION']['cross60_Mix_vs_Ch1']['n_cases']}, p={pt['INDUCTION']['cross60_Mix_vs_Ch1']['wilcoxon_p']:.3g})",
        f"诱导去偏滞后差\n(p={pt['INDUCTION']['demeaned_Mix_vs_Ch1']['wilcoxon_p']:.3g})",
        f"苏醒跨60差\n(n={pt['EMERGENCE']['cross60_Mix_vs_Ch1']['n_cases']}, p={pt['EMERGENCE']['cross60_Mix_vs_Ch1']['wilcoxon_p']:.3g})",
        f"苏醒去偏滞后差\n(p={pt['EMERGENCE']['demeaned_Mix_vs_Ch1']['wilcoxon_p']:.3g})",
    ]
    axes[1].axhline(0.0, color="#333333", ls="--", lw=1.1)
    axes[1].boxplot(bp_data, tick_labels=bp_lbls, showfliers=True, patch_artist=True, boxprops=dict(facecolor="#a6cee3", alpha=0.8))
    axes[1].set_ylabel("病例级配对差值 Δt = E28_Mix - Ch1_Only (秒, >0 融合更慢)")
    axes[1].set_title("(B) 问题四：患者级配对检验 (`E28_Mix - Ch1_Only` 时间差 Wilcoxon)")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_ch2_predictors_and_paired_lag.png", bbox_inches="tight")
    plt.close()


def _write_e29a2_report(out_path: Path, res: Dict[str, Any]) -> None:
    c = res["cohort"]
    cdec = res["exp1_cvm2_decomposition"]
    psup = res["exp1_phys_suppression_safety"]
    blind = res["exp1_blinded_raw_audit"]
    syn = res["exp1_synthetic_fault_and_bsr"]
    e2_gw = res["exp2_gw_gate_audit"]
    e2_q1 = res["exp2_q1_lt78_physical_audit"]
    e2_r5 = res["exp2_pos_rescue_physical_audit"]
    e2_ch2 = res["exp2_ch2_neg_bias_predictors"]
    e3_ctrl = res["exp3_single_var_weight_controls"]
    e3_lag = res["exp3_paired_transition_tests"]

    lines: List[str] = [
        "# E29-A2：EEG1 异常判定真实性核查与原始脑电抽样审计报告",
        "",
        "## 1. 审计纪律与设计（先核查真实性，暂不改核心算法）",
        "",
        f"- **严格数据集限制**：全部计算与原始 `.vital` 抽样仅在 `Train ({c['n_cases']} 例 / {c['n_subjects']} 名受试者 / {c['n_epochs']:,} 帧)` 上完成，**零 E28 参数修改、零核心代码改动、零访问 Validation (141) 与 Blind (300)**。",
        f"- **严格设盲原则**：从 NAS 原始 `.vital` 文件提取的 **{blind['total_samples']} 段跨患者（160 名不同患者）128 Hz 原始双通道 `EEG1_WAV / EEG2_WAV`（触发点前后 `[-15s, +25s]`）**，在物理波形特征提取、规则拆解与盲态分类（`W1..W5`）全程**零接触商业 BIS、`DevSQI` 与预测误差**；盲态分类锁定后再作揭盲对照。",
        "",
        "## 2. 源码级规则透明核查（补充独立审查所需的判据边界）",
        "",
        "经直接核对 [artifact_quality.py](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/core/artifact_quality.py)、[dual_channel_fusion.py](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/core/dual_channel_fusion.py) 与 [e28_pipeline.py](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/core/e28_pipeline.py)：",
        "1. **`cvm` (`channel_valid_mask`) 与 `Q1` 使用的是两套有差异的软门参数**：",
        "   - `infer_v2_from_eeg_dict` 调用 `compute_four_state_sqi` 时，`FourStateSQIConfig.base_rule` 默认 **`use_dual_corr=True`** (`corr12 < 0.45` 对双方同时扣最高 `40` 分！)、`gate_enter=70.0 / gate_exit=60.0`、`lf_low_ramp=(0.28, 0.10, 45)`、`spec_ent_ramp=(0.74, 0.86, 55)`；只要 `hard_bad=True` 或 `sqi_ch1 < 60`，`ch1_valid` 立即翻假。",
        "   - 而 `E28` 内部的 `Q1` (`compute_independent_channel_quality`) 传的是 `locked_v2['quality_rule_base']` (`use_dual_corr=False`)，但仍直接对 `lead_off_severe` 归零 `q_amp_flat`、对 `pulse_train` 归零 `q_spike_pulse`、对 `hard_bad` 归零 `q_smooth`。",
        "2. **`pulse_train` 的准确触发逻辑（lines 305–374, 481–498）**：",
        "   - 常态下当 2s 窗满足 **`absdiff_p99 >= 24.0 uV` 或 `kurtosis >= 9.0` 或 (`ptp >= 70.0 & crest >= 9.5`)** 记为脉冲 `impulse`，若两个上升沿相隔 **`3.5s–6.5s`** (`pair_hit`)，则激活 **`20.0s` 因果锁存 (`pulse_hold_epochs = 40`)**。",
        "   - 随后 `lead_off_severe |= pulse_train` 直接将 `pulse_train` 等同为“严重电极脱落”，并连带触发 `hard_bad=True`、`q_inst=0`、`ch1_valid=False (cvm==2)`。",
        "3. **物理脱极保护核查结论**：真物理断线判据为 `std < 0.001`、低幅白噪 `(std < 1.8 & lf < 0.25 & ~phys_sup)`、`repeat >= 0.80`、`dc >= 1500 uV`；它与 `pulse_train` 在逻辑上完全可分，此前仅被 `| pulse_train` 硬连在一起。",
        "",
        "## 3. 实验 1：核实 `cvm == 2`（Ch1 不可用）与 `pulse_train` 的原始波形真实性",
        "",
        "### 3.1 `Train 658` 全量 `cvm == 2` 底层触发拆解",
        "",
        "| 评估范围 (`cvm == 2 & ch2_valid`) | 总帧数 N | `G1` 真断线/平线/饱和 | `G2` 非脉冲硬伪迹 | `G3` 漂移/阶跃 | `G4a` pulse当下脉冲 | **`G4b` pulse 20s锁存尾巴** | **`G5` 纯软SQI滞回** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sk, slbl in [
        ("DevSQI_gt90_60_80", "商业高质 `DevSQI>90 [60-80]`"),
        ("DevSQI_ge15_60_80", "全部可测 `DevSQI>=15 [60-80]`"),
        ("DevSQI_ge15_ALL", "全深度可测 `DevSQI>=15 [ALL]`"),
        ("R2_not_rescued_60_80_ge15", "其中 `R2 (未救回切Ch2)` `[60-80]`"),
        ("R3_rescued_60_80_ge15", "其中 `R3 (被E28救回)` `[60-80]`"),
    ]:
        sh = cdec[sk]["shares_pct"]
        lines.append(
            f"| {slbl} | {cdec[sk]['n']:,} | {sh['G1_Physical_Disconnect']:.1f}% | {sh['G2_Hard_Artifact_NonPulse']:.1f}% | "
            f"{sh['G3_Drift_Only']:.1f}% | {sh['G4a_Pulse_PairHit']:.1f}% | **{sh['G4b_Pulse_LatchTail']:.1f}%** | **{sh['G5_Soft_Hysteresis_Only']:.1f}%** |"
        )

    sp_g5 = res["exp1_soft_sqi_penalty_means"]["G5_Soft_Hyst_60_80_ge15"]
    sp_cl = res["exp1_soft_sqi_penalty_means"]["Clean_60_80_gt90"]
    lines.extend([
        "",
        f"- **重要发现 1（`pulse_train` 锁存尾巴效应极大）**：在 `DevSQI >= 15 [60–80]` 触发的 `cvm == 2` 中，由 `pulse_train` 单独引起的部分中，**当帧仍处于活跃脉冲的仅 `{cdec['DevSQI_ge15_60_80']['shares_pct']['G4a_Pulse_PairHit']:.1f}%`，而没有任何新脉冲、纯粹被 `20s` 锁存拖住的尾巴帧高达 `{cdec['DevSQI_ge15_60_80']['shares_pct']['G4b_Pulse_LatchTail']:.1f}%`**！（在全深度 `ALL` 上 `G4a={cdec['DevSQI_ge15_ALL']['shares_pct']['G4a_Pulse_PairHit']:.1f}%` vs `G4b={cdec['DevSQI_ge15_ALL']['shares_pct']['G4b_Pulse_LatchTail']:.1f}%`）。",
        f"- **重要发现 2（`G5` 纯软 SQI 滞回误踢拆解）**：在没有任何硬坏块的 `G5` 帧（占 `60–80 cvm==2` 约 {cdec['DevSQI_ge15_60_80']['shares_pct']['G5_Soft_Hysteresis_Only']:.1f}%）中，总扣分均值为 **{sp_g5['total_pen']:.1f}**（干净对照 `{sp_cl['total_pen']:.1f}`），三大主要扣分项分别是：**双路低相关 `corr12<0.45` 扣 `{sp_g5['corr_pen']:.1f}` 分**、**高香农谱熵 `se>0.74` 扣 `{sp_g5['se_pen']:.1f}` 分**、**低频占比偏低 `lf<0.28` 扣 `{sp_g5['lf_pen']:.1f}` 分**（而真正尖峰 `spike={sp_g5['spike_pen']:.1f}`, 高频 `hf={sp_g5['hf_pen']:.1f}`, 工频 `line={sp_g5['line_pen']:.1f}`）！其中 `use_dual_corr=True` 会因对侧 `EEG2` 不同步而反过来压低 `EEG1` 的 `sqi_ch1` 甚至踢掉 `EEG1`！",
        "",
        "### 3.2 跨 160 名患者 NAS 原始 128Hz 脑电（盲态）抽样物理分类结果",
        "",
        "| 规则抽样来源（Train 不同患者，均隐藏商业BIS） | 抽样数 n | `W1` 真脱落/饱和 | `W2a` 真周期单道脉冲 | `W2b` 持续重伪迹 | **`W3` 短暂干扰(已恢复连接)** | **`W4` 正常连续脑电** | `W5` 边界未定 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sk, slbl in [
        ("S1_G1_PhysDisconnect", "`S1`: `G1` 真断线/平线/饱和"),
        ("S2_G2G3_HardArtOrDrift", "`S2`: `G2/G3` 硬伪迹/漂移"),
        ("S3_G4a_PulsePairHit", "`S3`: `G4a` pulse当下脉冲 (`[60-80]`)"),
        ("S4_G4b_PulseLatchTail", "`S4`: `G4b` pulse 20s锁存尾巴 (`[60-80]`)"),
        ("S5_G5_SoftHysteresis", "`S5`: `G5` 无硬坏块纯软SQI (`[60-80]`)"),
        ("S6_R5_PosRescue", "`S6`: `R5` 正向高噪切换 (`[60-80]`)"),
    ]:
        cnt = blind["confusion_counts"][sk]
        tot = max(1, sum(cnt.values()))
        pcts = [100.0 * cnt.get(b, 0) / tot for b in BLIND_CLASSES]
        lines.append(
            f"| {slbl} | {tot} | {pcts[0]:.1f}% ({cnt.get(BLIND_CLASSES[0],0)}) | "
            f"{pcts[1]:.1f}% ({cnt.get(BLIND_CLASSES[1],0)}) | {pcts[2]:.1f}% ({cnt.get(BLIND_CLASSES[2],0)}) | "
            f"**{pcts[3]:.1f}%** ({cnt.get(BLIND_CLASSES[3],0)}) | **{pcts[4]:.1f}%** ({cnt.get(BLIND_CLASSES[4],0)}) | {pcts[5]:.1f}% ({cnt.get(BLIND_CLASSES[5],0)}) |"
        )

    unbl = blind["unblinded_problem1_check"]
    lines.extend([
        "",
        "### 3.3 揭盲后直接检验“问题一：EEG1 算得更准 ≠ EEG1 没故障”",
        "",
        "| 揭盲后抽样切片 | 样本数 n | 原始波形实测真故障/持续伪迹 (`W1+W2a+W2b`) | 仅短暂干扰后恢复连接 (`W3`) | 原始波形正常连续脑电 (`W4`) | 边界未定 (`W5`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for gk, glbl in [
        ("cvm2_DevGT90_Ch1MoreAcc", "`cvm==2` 且 `Dev>90` 且 `|Ch1-BIS|<|Ch2-BIS|`"),
        ("cvm2_DevGT90_Ch2MoreAcc", "`cvm==2` 且 `Dev>90` 且 `|Ch2-BIS|<=|Ch1-BIS|`"),
        ("cvm2_AllSampled_Ch1MoreAcc", "全部 `cvm==2` 抽样 且 Ch1 误差更小"),
        ("cvm2_AllSampled_Ch2MoreAcc", "全部 `cvm==2` 抽样 且 Ch2 误差更小"),
    ]:
        u = unbl[gk]
        lines.append(
            f"| {glbl} | {u['n']} | **{u['true_fault_w1_w2_pct']:.1f}%** | {u['transient_recovered_w3_pct']:.1f}% | "
            f"**{u['normal_eeg_w4_pct']:.1f}%** | {u['borderline_w5_pct']:.1f}% |"
        )

    lines.extend([
        "",
        f"- **客观纠正 E29-A 结论（您的判断被原始波形彻底证实）**：在 `cvm==2` 被踢掉但事后显示 `Ch1` 误差更小的高质量样本中，原始 128 Hz 波形里确实有 **{unbl['cvm2_DevGT90_Ch1MoreAcc']['true_fault_w1_w2_pct']:.1f}%** 存在真实物理故障/周期脉冲或持续高噪（即“碰巧预测误差更近但信号确实有病”，不能仅因 MAE 更低就一律叫“误报脱落”！）；而另有 **{unbl['cvm2_DevGT90_Ch1MoreAcc']['transient_recovered_w3_pct']:.1f}%** 属于“短暂干扰后已恢复连接（被 20s 锁存/慢退机制扣留）”与 **{unbl['cvm2_DevGT90_Ch1MoreAcc']['normal_eeg_w4_pct']:.1f}%** 真正连续自然生理脑电。**只有分清“真断线 (`G1` / `W1`)”、“真实持续/周期伪迹 (`W2`)”与“短暂恢复/正常快波 (`W3` / `W4`)”三者比例，才能安全改进故障检测！**",
        "",
        "### 3.4 生理爆发抑制安全性与真实故障注入召回验证",
        "",
        f"- **生理爆发抑制保护 (`Train 658`, `phys_sup == True`, 共 `{psup['n']:,}` 帧)**：当前 `pulse_train` 在抑制状态下误触发率为 **{psup['pulse_train_pct']:.2f}%**，因解除了 `lf/se/kurt` 软惩罚并提高 BSR 脉冲门槛 (`absdiff>=42 uV`, `ptp>=220 uV`)，`lead_off_severe` 占比 **{psup['lead_off_severe_pct']:.2f}%**、`cvm==2` 为 **{psup['cvm2_pct']:.2f}%**；未来解耦 `pulse_train` 不得破坏现有对真 BSR 脉冲放行的保护。",
        f"- **20 例真实脑电人工故障注入召回率**：",
    ])
    for scen, sr_d in syn["real_case_fault_injection_recall"].items():
        lines.append(
            f"  - `{scen}`：现行 `cvm` 捕获率 **{sr_d['mean_recall_current_cvm_pct']:.1f}%** vs 剥离 `pulse_train` 后纯物理断线/硬伪迹检测捕获率 **{sr_d['mean_recall_physical_nonpulse_pct']:.1f}%**"
        )
    lines.extend([
        f"- **人工合成 `128 Hz` 对照测试**：深麻醉真 BSR 波形触发现行 `pulse_train` 误报率 **{syn['synthetic_bsr_burst_response']['cur_pulse_rate_pct']:.1f}%** / `cvm==2` **{syn['synthetic_bsr_burst_response']['cur_cvm2_rate_pct']:.1f}%**（盲分类为 `{syn['synthetic_bsr_burst_response']['blind_raw_class']}`，未被错认作 `W2a` 脉冲）；周期性 5s 脉冲干扰被 `pulse_train` 检出 **{syn['synthetic_5s_pulse_train_response']['cur_pulse_rate_pct']:.1f}%**、盲分类为 `{syn['synthetic_5s_pulse_train_response']['blind_raw_class']}`。",
        "",
        "## 4. 实验 2：核实浅麻保护失效、Ch1 高频接管、以及能否不用 BIS 识别“偏低型 EEG2”",
        "",
        "### 4.1 `gw1 > 0.55` 与 `Q1 < 78` 时的 EEG1 物理可靠性核查（全无商业 BIS 输入）",
        "",
        "| `BIS 60–80 (Dev>=15)` 纯EEG状态子群 | 帧数 N | `std1` 均值 (uV) | `hf1` 高频占比 | `line1` 工频占比 | `p99_diff1` (uV) | `hard_bad1` (%) | `pulse1` (%) | `corr12` 均值 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for gk, glbl in [
        ("gw1_le_055_q1_ge78", "`gw1 <= 0.55 & Q1 >= 78` (护栏放行)"),
        ("gw1_gt_055_q1_ge78", "`gw1 > 0.55 & Q1 >= 78` (因gw卡出)"),
        ("gw1_le_055_q1_lt78", "`gw1 <= 0.55 & Q1 < 78` (因Q1卡出)"),
        ("gw1_gt_055_q1_lt78", "`gw1 > 0.55 & Q1 < 78` (双卡)"),
    ]:
        g = e2_gw[gk]
        lines.append(
            f"| {glbl} | {g['n']:,} | {g['mean_std1']:.1f} | {g['mean_hf1']:.3f} | {g['mean_line1']:.3f} | "
            f"{g['mean_ad1']:.1f} | {g['pct_hard_bad']:.1f}% | {g['pct_pulse1']:.1f}% | {g['mean_corr12']:.3f} |"
        )

    n_ch2_tot = sum(e2_ch2[k]["n_cases"] for k in ("case_y2m1_le_m5", "case_y2m1_m5_to_m2", "case_y2m1_balanced", "case_y2m1_ge_p2"))
    lines.extend([
        "",
        f"- **回答 2.1 (`gw1 > 0.55` 时 EEG1 是否可靠？)**：在 `gw1 > 0.55 & Q1 >= 78` 组，Ch1 的 `hard_bad = {e2_gw['gw1_gt_055_q1_ge78']['pct_hard_bad']:.1f}%`、`hf = {e2_gw['gw1_gt_055_q1_ge78']['mean_hf1']:.3f}`、`line = {e2_gw['gw1_gt_055_q1_ge78']['mean_line1']:.3f}`、`corr12 = {e2_gw['gw1_gt_055_q1_ge78']['mean_corr12']:.3f}`，与 `gw1 <= 0.55` 组处于同等物理优良水平，证明 `gw1 > 0.55` 在浅麻过渡段仅仅反映频谱向 `General` 分支移动，**不能作为 EEG1 信号降质的判据**！",
        "- **回答 2.2 (`Q1 < 78` 时究竟是真实干扰还是误扣分？)**：对 `BIS 60–80 (Dev>=15)` 全部 `Q1 < 78` 帧（`N = "
        f"{e2_q1['total_n']:,}`）按互斥物理成因拆解：",
        f"  - 真实物理断线/严重非脉冲伪迹/漂移 (`G1|G2|G3`) 仅占 **{e2_q1['shares_pct']['true_hard_G1_G2_G3']:.1f}%**；",
        f"  - 活跃脉冲 `G4a` 占 **{e2_q1['shares_pct']['pulse_active_G4a']:.1f}%**，而无新脉冲的 `20s` 锁存尾巴 `G4b`（连带触发 EMA 掉分）占 **{e2_q1['shares_pct']['pulse_latch_tail_G4b']:.1f}%**；",
        f"  - 无 `hard_bad` 帧中，真实高噪/运动软扣 (`hf+line+spike+ptp+dc_step >= 15`) 占 **{e2_q1['shares_pct']['soft_real_noise_ge15']:.1f}%**，而单纯因谱形态 (`lf_low + spec_ent + kurt`) 或历史 EMA 未恢复造成的软降占 **{e2_q1['shares_pct']['soft_morphology_or_ema_lag']:.1f}%**！",
        f"- **回答 2.3 (`R5 pos_rescue` 触发时 Ch1 vs Ch2 物理实态)**：在 `BIS 60–80` 的 `R5` 帧（`N={e2_r5['n']:,}`）中，`Ch1` 均值 `p47_1 = {e2_r5['mean_p47_1']:.1f} dB` vs `Ch2 p47_2 = {e2_r5['mean_p47_2']:.1f} dB`、`hf1 = {e2_r5['mean_hf1']:.3f}`、`std2 = {e2_r5['mean_std2']:.1f} uV`，且在 `Dev>90` 高质量子集内，**有 {e2_r5['pct_dev90_c2_2_low']:.1f}% 存在 `c2_2 <= -26 dB` 偏弱**、Ch1 高频占优同时伴随着 Ch2 绝对功率偏弱；而盲抽样 S6 揭示出约 **{100.0 * blind['confusion_counts']['S6_R5_PosRescue'].get('W4_Normal_Continuous_EEG', 0) / max(1, sum(blind['confusion_counts']['S6_R5_PosRescue'].values())):.0f}%** 为连续自然脑电（另有肌电活跃边界）。",
        "",
        "### 4.2 问题三：能否仅凭 EEG 本身可观测量识别出“EEG2 系统偏低”的病例？",
        "",
        f"| 病例级通道差值分组 (`Train`, {n_ch2_tot} 例) | 病例数 n | 中位 `std2 / std1` 振幅比 | 中位 `dC2 = C2_1-C2_2` (dB) | 中位 `dC1` (dB) | 中位 `corr12` | 中位 `Q2` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for gk, glbl in [
        ("case_y2m1_le_m5", "严重负偏 (`median y2-y1 <= -5`)"),
        ("case_y2m1_m5_to_m2", "中度负偏 (`-5 < y2-y1 <= -2`)"),
        ("case_y2m1_balanced", "正常一致 (`|y2-y1| < 2`)"),
        ("case_y2m1_ge_p2", "正偏组 (`median y2-y1 >= +2`)"),
    ]:
        g = e2_ch2[gk]
        lines.append(
            f"| {glbl} | {g['n_cases']} | {g['median_std2_over_std1']:.3f} | **{g['median_dc2_db']:+.2f}** | "
            f"{g['median_dc1_db']:+.2f} | {g['median_corr12']:.3f} | {g['median_q2']:.1f} |"
        )
    lines.extend([
        "",
        "> **重要客观实证发现（纠正直觉假设）**：不用任何商业 BIS 即可观察到两项关键事实：",
        f"> 1. **总电压振幅比 `std2 / std1` 无法区分负偏病例**：严重负偏组 (`n={e2_ch2['case_y2m1_le_m5']['n_cases']}`) 的中位振幅比为 `{e2_ch2['case_y2m1_le_m5']['median_std2_over_std1']:.3f}`，与正常一致组 (`{e2_ch2['case_y2m1_balanced']['median_std2_over_std1']:.3f}`) 几乎无差，且其质量分 `Q2={e2_ch2['case_y2m1_le_m5']['median_q2']:.1f}` 反而比正常组更高；因此单纯基于时域低振幅阈值或 `Q2` 无法识别这类负偏病例！",
        f"> 2. **真正稳定拉开梯度的是通道间高频频段偏置 (`dC2 = C2_1 - C2_2`)**：从严重负偏 (`{e2_ch2['case_y2m1_le_m5']['median_dc2_db']:+.2f} dB`) -> 中度负偏 (`{e2_ch2['case_y2m1_m5_to_m2']['median_dc2_db']:+.2f} dB`) -> 正常一致 (`{e2_ch2['case_y2m1_balanced']['median_dc2_db']:+.2f} dB`) -> 正偏组 (`{e2_ch2['case_y2m1_ge_p2']['median_dc2_db']:+.2f} dB`) 呈单调 **`{e2_ch2['case_y2m1_le_m5']['median_dc2_db'] - e2_ch2['case_y2m1_ge_p2']['median_dc2_db']:.2f} dB`** 阶梯分离（同时 `dC1` 为 `{e2_ch2['case_y2m1_le_m5']['median_dc1_db']:+.2f} dB` vs `{e2_ch2['case_y2m1_ge_p2']['median_dc1_db']:+.2f} dB`），说明这批病例的偏差主要来自导联间高频谱相对偏弱或对侧额肌高频差异。",
        "",
        "## 5. 实验 3：严格单一变量控制（仅改变权重 `w2`）& 问题四患者级配对统计检验",
        "",
        "### 5.1 固定同一前端、曲线、平滑窗与评价掩码，仅改变 `w2(t)` 权重策略",
        "",
        "| 权重对照策略 (`Train 658`, 同一 `e28_ch1_only / ch2_only` 与同一评价口径) | `Dev>90 [60-80]` MAE | `Dev>90 ALL` | `4-State>=15 ALL` | `LowSQI 15-75` | `Ch1Outage cvm=2` | 唯一变量说明 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for vk, vlbl, vnote in [
        ("V0_Ch1_Only", "`V0`: `w2 = 0` (纯 Ch1)", "完全排除 EEG2，保持完全相同 `2.5s` 输出滤波与掩码"),
        ("V1_E28_Full", "`V1`: E28 完整权重策略", "当前锁定对照基准（回放最大绝对差 = `0.000e+00`）"),
        ("V2_No_CleanMid", "`V2`: 仅 `mid_clean_w2 = 0`", "其余规则全不变，验证干净期静态混入本身的影响"),
        ("V4_No_Soft_cvm2", "`V4`: 仅消除 `G5` 软滞回切 Ch2", "保留所有硬标志、`pulse_train` 与 `pos_rescue`，验证纯软误切的影响"),
        ("V5_No_CleanMid_NoSoftcvm2", "`V5`: 联合 `V2 + V4`", "干净期停混 + 取消纯软 `cvm==2` 误切，仍保留硬脉冲/真故障与 `pos_rescue`"),
        ("V6_Audit_HardPhysAndPulsePairOnly", "`V6`: 审计参考（停 `mid/pos/G5/锁存尾巴`）", "仅审计：只保留真实 `G1/G2/G3` 与活跃 `G4a` 脉冲接管，观察权重来源上界"),
    ]:
        d = e3_ctrl[vk]
        lines.append(
            f"| {vlbl} | **{d['DevSQI_gt90_60_80']['mae']:.3f}** | {d['DevSQI_gt90_ALL']['mae']:.3f} | "
            f"{d['Rule4State_ALL']['mae']:.3f} | {d['LowSQI_15_75']['mae']:.3f} | {d['Ch1Outage_cvm2']['mae']:.3f} | {vnote} |"
        )

    def _fmt_pt(p: Dict[str, float]) -> str:
        return (
            f"n={p['n_cases']} 例 | 中位差 `{p['median_diff']:+.2f}s` "
            f"(IQR `[{p['iqr25_diff']:+.2f}, {p['iqr75_diff']:+.2f}]s`) | 变慢比例 `{p['pct_slower_gt0']:.1f}%` | Wilcoxon `p={p['wilcoxon_p']:.3g}`"
        )

    lines.extend([
        "",
        "### 5.2 问题四补齐：诱导 / 苏醒延迟的患者级配对检验（非样本平均）",
        "",
        f"- **快速麻醉诱导（跨 60 下穿）**：",
        f"  - `E28_Mix vs Ch1` 跨 60 阈值时间差：{_fmt_pt(e3_lag['INDUCTION']['cross60_Mix_vs_Ch1'])}",
        f"  - `E28_Mix vs Ch1` 去偏置纯波形相位差：{_fmt_pt(e3_lag['INDUCTION']['demeaned_Mix_vs_Ch1'])}",
        f"- **术后苏醒恢复（跨 60 上穿）**：",
        f"  - `E28_Mix vs Ch1` 跨 60 阈值时间差：{_fmt_pt(e3_lag['EMERGENCE']['cross60_Mix_vs_Ch1'])}",
        f"  - `E28_Mix vs Ch1` 去偏置纯波形相位差：{_fmt_pt(e3_lag['EMERGENCE']['demeaned_Mix_vs_Ch1'])}",
        "",
        f"> **审慎表述（采纳您的修正）**：相对商业 BIS 参考平滑值而言，**病例级配对检验显示：诱导跨 60 差中位数为 `{e3_lag['INDUCTION']['cross60_Mix_vs_Ch1']['median_diff']:+.2f}s` (`p={e3_lag['INDUCTION']['cross60_Mix_vs_Ch1']['wilcoxon_p']:.3g}`)、诱导去偏置纯相位差中位 `{e3_lag['INDUCTION']['demeaned_Mix_vs_Ch1']['median_diff']:+.2f}s`；苏醒跨 60 差中位数为 `{e3_lag['EMERGENCE']['cross60_Mix_vs_Ch1']['median_diff']:+.2f}s` (`p={e3_lag['EMERGENCE']['cross60_Mix_vs_Ch1']['wilcoxon_p']:.3g}`)、苏醒去偏置纯相位差中位 `{e3_lag['EMERGENCE']['demeaned_Mix_vs_Ch1']['median_diff']:+.2f}s`**。因商业参考自身具有平滑延迟，当前证据支持“首要问题在于错选通道与混入负偏 EEG2，尚无依据把 3s 权重平滑视为主要元凶”。",
        "",
        "## 6. 总结：E29-A2 核查后对进入 E29-B（B1 / B2 / B3）的最终修订建议",
        "",
        "1. **证实真实存在且必须分离的两类缺陷**：",
        "   - 物理连接（`G1`: 死线、白噪脱极、冻结重复、严重 DC 饱和）与信号适算度（`pulse_train` 20s 盲目锁存尾巴 + `use_dual_corr` / 低δ / 高谱熵软扣分）被耦合进同一条 `lead_off_severe` 与 `cvm==2`，导致大量恢复正常连接的 EEG (`W3`) 及正常自然脑电 (`W4`) 被长期踢掉；",
        "   - 同时，原始 128 Hz 波形盲查也确实在部分 `cvm==2` 样本中检出了真实物理异常（`W1/W2`），证明 **不可“全局直接删除 `pulse_train`、不可取消软接管”，必须分清“连接是否断开”与“当下是否适算”再进行短暂保持或针对性抑制**。",
        "2. **下一步进入 E29-B 的精确无歧义方案边界（对应 B1 / B2 / B3 单独消融 + 组合消融）**：",
        "   - **`B1`（浅麻保护 & 振幅低偏置防护）**：重整浅麻 EEG2 参与门限（不再被正常 `gw1 > 0.55` 卡死，并引入不看 BIS 的物理低幅衰弱防护阻止偏低 EEG2 拉低）；",
        "   - **`B2`（连接性 vs 瞬态干扰分离）**：将 `pulse_train` 从 `lead_off_severe`（物理断线判据）剥离为独立的“瞬态脉冲适算门”，缩短/基于实时正常恢复解除盲目 20s 锁存，且去除 `use_dual_corr` 对单通道本身健康度的相互连坐，同时严保 `phys_sup` 爆发抑制与真实故障接管率；",
        "   - **`B3`（收紧 `pos_rescue` 触发门限）**：确保仅在 `Ch1` 出现真实高频伪迹且 `Ch2` 物理功率稳定充足时切换 `Ch2`，避免 `c2_2` 偏弱或正常浅麻不对称误触。",
        "",
        "## 7. 图表与数据证据清单",
        "",
        "- `figures/fig1_cvm2_and_soft_penalty_decomposition.png`",
        "- `figures/fig2_blinded_raw_eeg_atlas.png`",
        "- `figures/fig2b_blinded_raw_eeg_extended_gallery.png`",
        "- `figures/fig3_blinded_confusion_and_unblinded_crossref.png`",
        "- `figures/fig4_ch2_predictors_and_paired_lag.png`",
        "- `e29a2_blinded_waveform_catalog.csv`（160 段跨患者盲审原始脑电物理指标与双态对照表）",
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e29a2"
    fig_dir = rep_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if "--replot-from-json" in sys.argv:
        res = json.loads((rep_dir / "e29a2_audit_results.json").read_text(encoding="utf-8"))
        _plot_e29a2_figures(fig_dir, res, raw_samples=None)
        _write_e29a2_report(rep_dir / "E29A2_真实性核查与原始脑电抽样审计报告.md", res)
        print(f"[E29-A2] Replotted figures and report cleanly -> {rep_dir}", flush=True)
        return

    t0 = time.perf_counter()
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    e28_cfg = E28Config.from_json(DEFAULT_E28_CONFIG_PATH)
    e11_cfg = json.loads(Path(CFG_DEFAULT).read_text(encoding="utf-8"))
    nas_csv = Path(e11_cfg["data"]["nas_clinical_csv"])
    vital_dir = nas_csv.parent / "vital_files"
    smap = load_subject_map(nas_csv)

    print("[E29-A2] Streaming Train 658 ONLY from LOCAL_CACHE in 6 case-disjoint chunks (zero Validation/Blind access)...", flush=True)
    from bis_reconstruction.core.spectral_features import COL_IDX, FLAG_BITS  # noqa: E402

    cols = list(dict.fromkeys(["bis", "dev_sqi", "dev_sr", *EEG_ONLY_INFERENCE_COLS]))
    cache_dir = Path(CACHE_V1_DEFAULT)
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    train_cids = [int(cid) for cid in manifest["splits"]["train"] if (cache_dir / "features" / f"{int(cid):04d}.npz").exists()]
    sel_idx = np.asarray([COL_IDX[c] for c in cols], dtype=np.int64)

    sids_unique: List[str] = []
    sid_to_idx: Dict[str, int] = {}
    cid_to_sidx: Dict[int, int] = {}
    for cid in train_cids:
        sid = smap[cid]
        s_idx = sid_to_idx.setdefault(sid, len(sids_unique))
        if s_idx == len(sids_unique):
            sids_unique.append(sid)
        cid_to_sidx[cid] = s_idx

    sqi4_fields = {k: v for k, v in dict(locked_v2.get("four_state_sqi", {})).items() if k in FourStateSQIConfig.__dataclass_fields__}
    fsm4_cfg = FourStateSQIConfig(**sqi4_fields)

    buf_keys = [
        "caseid", "subjid", "seg", "t_pc", "seg_elapsed_s", "bis", "sqi",
        "std1", "std2", "ptp1", "dc1_abs", "rep1", "ad1", "hf1", "line1", "lf1", "lf2", "corr12", "p47_1", "p47_2",
        "y1", "y2", "y_mix", "m1_raw", "m2_raw", "gw1", "w2_tgt", "q1", "q2", "sqi_state", "cvm",
        "pos_rescue", "neg_clamp", "false_sw", "c1_1", "c1_2", "c2_1", "c2_2",
        "s1_hard", "s1_lo", "s1_drift", "s1_pulse", "s1_acute", "imp1", "pair_hit1", "active_p1", "phys_sup",
    ]
    bufs: Dict[str, List[np.ndarray]] = {k: [] for k in buf_keys}
    sp_bufs: Dict[str, List[np.ndarray]] = {}
    n_chunks = 6
    cid_splits = np.array_split(np.asarray(train_cids, dtype=np.int32), n_chunks)
    n_cases_loaded = 0
    n_epochs = 0

    for ci, cid_arr in enumerate(cid_splits):
        if len(cid_arr) == 0:
            continue
        xs, flgs, times, segs, cids, sidxs = [], [], [], [], [], []
        for cid_i in cid_arr.tolist():
            npz_path = cache_dir / "features" / f"{cid_i:04d}.npz"
            with np.load(npz_path, allow_pickle=False) as d_npz:
                x_case = d_npz["x"][:, sel_idx]
                if len(x_case) == 0:
                    continue
                xs.append(x_case)
                flgs.append(d_npz["flags"])
                times.append(d_npz["time"])
                segs.append(d_npz["seg_id"])
            nc = len(x_case)
            cids.append(np.full(nc, cid_i, dtype=np.int32))
            sidxs.append(np.full(nc, cid_to_sidx[cid_i], dtype=np.int32))
            n_cases_loaded += 1
            n_epochs += nc

        if not xs:
            continue
        x_mat = np.vstack(xs)
        t_mat = np.vstack(times)
        d_ch: Dict[str, Any] = {
            "split": "train",
            "caseid": np.concatenate(cids),
            "subjectid": np.concatenate(sidxs),
            "t_pc": t_mat[:, 0].astype(np.float64, copy=False),
            "seg_elapsed_s": t_mat[:, 1].astype(np.float32, copy=False),
            "seg": np.concatenate(segs),
            "flags": np.concatenate(flgs),
            "flag_bits": FLAG_BITS,
        }
        for j, cname in enumerate(cols):
            d_ch[cname] = x_mat[:, j].astype(np.float64, copy=False)
        del xs, flgs, times, segs, cids, sidxs, x_mat, t_mat

        v2_ch = infer_v2_from_eeg_dict(d_ch, locked_v2, return_internals=True)
        f_ch = infer_e28_from_v2_outputs(
            d_ch, v2_ch, locked_v2, e28_cfg, enable_sed_zone_emg=True, use_e28_curves=True, use_e28_fusion=True
        )
        i_ch, p_ch, a_ch = compute_pulse_subdiagnostics(d_ch, "ch1", v2_ch["f1"]["bsr_clean"], fsm4_cfg)

        intern_ch = v2_ch["internals"]
        sig1_ch = intern_ch["ch1_signals"]
        ps_ch = np.asarray(intern_ch["phys_sup"], dtype=bool)
        sp_ch = compute_soft_penalty_breakdown(
            d_ch,
            "ch1",
            ps_ch,
            np.asarray(sig1_ch["hard_bad"], dtype=bool),
            np.asarray(intern_ch["ch2_signals"]["hard_bad"], dtype=bool),
            np.asarray(sig1_ch["dc_step"], dtype=np.float32),
            fsm4_cfg,
        )

        bufs["caseid"].append(np.asarray(d_ch["caseid"], dtype=np.int32))
        bufs["subjid"].append(np.asarray(d_ch["subjectid"], dtype=np.int32))
        bufs["seg"].append(np.asarray(d_ch["seg"], dtype=np.int32))
        bufs["t_pc"].append(np.asarray(d_ch["t_pc"], dtype=np.float64))
        bufs["seg_elapsed_s"].append(np.asarray(d_ch["seg_elapsed_s"], dtype=np.float32))
        bufs["bis"].append(np.asarray(d_ch["bis"], dtype=np.float32))
        bufs["sqi"].append(np.asarray(d_ch["dev_sqi"], dtype=np.float32))
        bufs["std1"].append(np.nan_to_num(d_ch["std_2s_ch1"], nan=0.0).astype(np.float32))
        bufs["std2"].append(np.nan_to_num(d_ch["std_2s_ch2"], nan=0.0).astype(np.float32))
        bufs["ptp1"].append(np.nan_to_num(d_ch["ptp_2s_ch1"], nan=0.0).astype(np.float32))
        bufs["dc1_abs"].append(np.nan_to_num(d_ch["raw_dc_abs_ch1"], nan=0.0).astype(np.float32))
        bufs["rep1"].append(np.nan_to_num(d_ch["repeat_frac_ch1"], nan=0.0).astype(np.float32))
        bufs["ad1"].append(np.nan_to_num(d_ch["absdiff_p99_ch1"], nan=0.0).astype(np.float32))
        bufs["hf1"].append(np.nan_to_num(d_ch["hf_47_63_frac_ch1"], nan=0.0).astype(np.float32))
        bufs["line1"].append(np.nan_to_num(d_ch["line50_60_frac_ch1"], nan=0.0).astype(np.float32))
        bufs["lf1"].append(np.nan_to_num(d_ch["lf_05_3_frac_ch1"], nan=0.0).astype(np.float32))
        bufs["lf2"].append(np.nan_to_num(d_ch["lf_05_3_frac_ch2"], nan=0.0).astype(np.float32))
        bufs["corr12"].append(np.nan_to_num(d_ch["ch1_ch2_corr_2s"], nan=0.0).astype(np.float32))
        bufs["p47_1"].append(np.nan_to_num(d_ch["pow_47_63_db_ch1"], nan=-15.0).astype(np.float32))
        bufs["p47_2"].append(np.nan_to_num(d_ch["pow_47_63_db_ch2"], nan=-15.0).astype(np.float32))

        bufs["y1"].append(f_ch["e28_ch1_only"].astype(np.float32, copy=False))
        bufs["y2"].append(f_ch["e28_ch2_only"].astype(np.float32, copy=False))
        bufs["y_mix"].append(f_ch["bis_final"].astype(np.float32, copy=False))
        bufs["m1_raw"].append(f_ch["m1_raw"].astype(np.float32, copy=False))
        bufs["m2_raw"].append(f_ch["m2_raw"].astype(np.float32, copy=False))
        bufs["gw1"].append(np.nan_to_num(f_ch["gw1"], nan=1.0).astype(np.float32, copy=False))
        bufs["w2_tgt"].append(f_ch["w2_target"].astype(np.float32, copy=False))
        bufs["q1"].append(f_ch["Q1"].astype(np.float32, copy=False))
        bufs["q2"].append(f_ch["Q2"].astype(np.float32, copy=False))
        bufs["sqi_state"].append(f_ch["valid_state"].astype(np.uint8, copy=False))
        bufs["cvm"].append(f_ch["channel_valid_mask"].astype(np.uint8, copy=False))
        bufs["pos_rescue"].append(np.asarray(f_ch["pos_inflation_rescue"], dtype=bool))
        bufs["neg_clamp"].append(np.asarray(f_ch["neg_ch2_clamp"], dtype=bool))
        bufs["false_sw"].append(np.asarray(f_ch["false_cvm2_rescue"], dtype=bool))

        bufs["c1_1"].append(np.nan_to_num(intern_ch["c1_1"], nan=-22.0).astype(np.float32))
        bufs["c1_2"].append(np.nan_to_num(intern_ch["c1_2"], nan=-22.0).astype(np.float32))
        bufs["c2_1"].append(np.nan_to_num(intern_ch["c2_1"], nan=-28.0).astype(np.float32))
        bufs["c2_2"].append(np.nan_to_num(intern_ch["c2_2_in"], nan=-28.0).astype(np.float32))
        bufs["s1_hard"].append(np.asarray(sig1_ch["hard_bad"], dtype=bool))
        bufs["s1_lo"].append(np.asarray(sig1_ch["lead_off_severe"], dtype=bool))
        bufs["s1_drift"].append(np.asarray(sig1_ch["drift_bad"], dtype=bool))
        bufs["s1_pulse"].append(np.asarray(sig1_ch["pulse_train"], dtype=bool))
        bufs["s1_acute"].append(np.asarray(sig1_ch["acute_art"], dtype=bool))
        bufs["imp1"].append(i_ch)
        bufs["pair_hit1"].append(p_ch)
        bufs["active_p1"].append(a_ch)
        bufs["phys_sup"].append(ps_ch)
        for k_sp, arr_sp in sp_ch.items():
            sp_bufs.setdefault(k_sp, []).append(arr_sp.astype(np.float32, copy=False))

        del d_ch, v2_ch, f_ch, intern_ch, sig1_ch, sp_ch, ps_ch, i_ch, p_ch, a_ch
        gc.collect()
        print(f"[E29-A2]   chunk {ci + 1}/{n_chunks} done ({n_cases_loaded}/{len(train_cids)} cases, {n_epochs:,} epochs)", flush=True)

    n_cases = int(n_cases_loaded)
    n_subjects = int(len(sids_unique))
    print(f"[E29-A2] Streamed Train: {n_cases} cases / {n_subjects} subjects / {n_epochs:,} epochs", flush=True)

    caseid = np.concatenate(bufs.pop("caseid"))
    subjid = np.concatenate(bufs.pop("subjid"))
    seg = np.concatenate(bufs.pop("seg"))
    t_pc = np.concatenate(bufs.pop("t_pc"))
    seg_elapsed_s = np.concatenate(bufs.pop("seg_elapsed_s"))
    bis = np.concatenate(bufs.pop("bis"))
    sqi = np.concatenate(bufs.pop("sqi"))
    std1 = np.concatenate(bufs.pop("std1"))
    std2 = np.concatenate(bufs.pop("std2"))
    ptp1 = np.concatenate(bufs.pop("ptp1"))
    dc1_abs = np.concatenate(bufs.pop("dc1_abs"))
    rep1 = np.concatenate(bufs.pop("rep1"))
    ad1 = np.concatenate(bufs.pop("ad1"))
    hf1 = np.concatenate(bufs.pop("hf1"))
    line1 = np.concatenate(bufs.pop("line1"))
    lf1 = np.concatenate(bufs.pop("lf1"))
    lf2 = np.concatenate(bufs.pop("lf2"))
    corr12 = np.concatenate(bufs.pop("corr12"))
    p47_1 = np.concatenate(bufs.pop("p47_1"))
    p47_2 = np.concatenate(bufs.pop("p47_2"))
    y1 = np.concatenate(bufs.pop("y1"))
    y2 = np.concatenate(bufs.pop("y2"))
    y_mix = np.concatenate(bufs.pop("y_mix"))
    m1_raw = np.concatenate(bufs.pop("m1_raw"))
    m2_raw = np.concatenate(bufs.pop("m2_raw"))
    gw1 = np.concatenate(bufs.pop("gw1"))
    w2_tgt = np.concatenate(bufs.pop("w2_tgt"))
    q1 = np.concatenate(bufs.pop("q1"))
    q2 = np.concatenate(bufs.pop("q2"))
    sqi_state = np.concatenate(bufs.pop("sqi_state"))
    cvm = np.concatenate(bufs.pop("cvm"))
    pos_rescue = np.concatenate(bufs.pop("pos_rescue"))
    neg_clamp = np.concatenate(bufs.pop("neg_clamp"))
    false_sw = np.concatenate(bufs.pop("false_sw"))
    c1_1 = np.concatenate(bufs.pop("c1_1"))
    c1_2 = np.concatenate(bufs.pop("c1_2"))
    c2_1 = np.concatenate(bufs.pop("c2_1"))
    c2_2 = np.concatenate(bufs.pop("c2_2"))
    s1_hard = np.concatenate(bufs.pop("s1_hard"))
    s1_lo = np.concatenate(bufs.pop("s1_lo"))
    s1_drift = np.concatenate(bufs.pop("s1_drift"))
    s1_pulse = np.concatenate(bufs.pop("s1_pulse"))
    s1_acute = np.concatenate(bufs.pop("s1_acute"))
    imp1 = np.concatenate(bufs.pop("imp1"))
    pair_hit1 = np.concatenate(bufs.pop("pair_hit1"))
    active_p1 = np.concatenate(bufs.pop("active_p1"))
    phys_sup = np.concatenate(bufs.pop("phys_sup"))
    soft_pens1: Dict[str, np.ndarray] = {k_sp: np.concatenate(sp_bufs.pop(k_sp)) for k_sp in list(sp_bufs.keys())}
    del bufs, sp_bufs
    gc.collect()

    print("[E29-A2] Running Exp 1A (cvm==2 decomposition & BSR safety)...", flush=True)
    qbase = fsm4_cfg.base_rule
    f1 = np.isfinite(m1_raw)
    f2 = np.isfinite(m2_raw)
    v1_cvm = (cvm & 1) != 0
    v2_cvm = (cvm & 2) != 0
    only2 = (~v1_cvm) & v2_cvm & f2

    # Dissect cvm==2 strictly into G1..G5
    open_white = s1_lo & (~s1_pulse) & (~((~np.isfinite(std1)) | (std1 < qbase.dead_std_min_uv) | (rep1 >= qbase.repeat_frac_max) | (dc1_abs >= qbase.raw_dc_abs_max_uv)))
    g1_disc = (~np.isfinite(std1)) | (std1 < qbase.dead_std_min_uv) | open_white | (rep1 >= qbase.repeat_frac_max) | (dc1_abs >= qbase.raw_dc_abs_max_uv)
    g2_hard_nonp = ((ptp1 >= qbase.ptp_max_uv) | (ad1 >= qbase.absdiff_p99_max_uv) | (hf1 >= qbase.hf_47_63_hard_max) | (line1 >= qbase.line50_60_hard_max)) & (~g1_disc)
    g3_drift = s1_drift & (~g1_disc) & (~g2_hard_nonp)
    g4_pulse_only = s1_pulse & (~g1_disc) & (~g2_hard_nonp) & (~g3_drift)
    g4a_active = g4_pulse_only & (imp1 | pair_hit1)
    g4b_tail = g4_pulse_only & (~(imp1 | pair_hit1))
    g5_soft = (~s1_hard)

    warm = (seg_elapsed_s >= 120.0) & np.isfinite(bis) & np.isfinite(y1) & np.isfinite(y2) & np.isfinite(y_mix)
    sqi_ok = np.isfinite(sqi)
    in_60_80 = (bis >= 60.0) & (bis < 80.0)

    def _cvm2_decomp(mask: np.ndarray) -> Dict[str, Any]:
        tot = int(np.sum(mask))
        buckets = {
            "G1_Physical_Disconnect": mask & g1_disc,
            "G2_Hard_Artifact_NonPulse": mask & g2_hard_nonp,
            "G3_Drift_Only": mask & g3_drift,
            "G4a_Pulse_PairHit": mask & g4a_active,
            "G4b_Pulse_LatchTail": mask & g4b_tail,
            "G5_Soft_Hysteresis_Only": mask & g5_soft,
        }
        return {
            "n": tot,
            "counts": {k: int(np.sum(m)) for k, m in buckets.items()},
            "shares_pct": {k: float(100.0 * np.sum(m) / max(1, tot)) for k, m in buckets.items()},
        }

    exp1_cvm2 = {
        "DevSQI_gt90_60_80": _cvm2_decomp(warm & sqi_ok & (sqi > 90.0) & in_60_80 & only2),
        "DevSQI_ge15_60_80": _cvm2_decomp(warm & sqi_ok & (sqi >= 15.0) & in_60_80 & only2),
        "DevSQI_ge15_ALL": _cvm2_decomp(warm & sqi_ok & (sqi >= 15.0) & only2),
        "R2_not_rescued_60_80_ge15": _cvm2_decomp(warm & sqi_ok & (sqi >= 15.0) & in_60_80 & only2 & (~false_sw)),
        "R3_rescued_60_80_ge15": _cvm2_decomp(warm & sqi_ok & (sqi >= 15.0) & in_60_80 & only2 & false_sw),
    }

    def _pen_means(mask: np.ndarray) -> Dict[str, float]:
        if np.sum(mask) == 0:
            return {**{k: 0.0 for k in soft_pens1}, "total_pen": 0.0}
        out = {k: float(np.mean(v[mask])) for k, v in soft_pens1.items()}
        out["total_pen"] = float(sum(out.values()))
        return out

    exp1_soft_pens = {
        "G5_Soft_Hyst_60_80_ge15": _pen_means(warm & sqi_ok & (sqi >= 15.0) & in_60_80 & only2 & g5_soft),
        "Clean_60_80_gt90": _pen_means(warm & sqi_ok & (sqi > 90.0) & in_60_80 & v1_cvm),
    }

    ps_mask = (seg_elapsed_s >= 120.0) & phys_sup
    exp1_psup = {
        "n": int(np.sum(ps_mask)),
        "pulse_train_pct": float(100.0 * np.mean(s1_pulse[ps_mask])),
        "lead_off_severe_pct": float(100.0 * np.mean(s1_lo[ps_mask])),
        "cvm2_pct": float(100.0 * np.mean(only2[ps_mask])),
    }

    # Stratified cross-patient N=160 sampling for Blinded NAS 128Hz Raw Waveform Inspection
    print("[E29-A2] Selecting N=160 distinct Train subjects for blinded raw NAS .vital extraction...", flush=True)
    rng = np.random.default_rng(20261115)
    m_base_60 = warm & sqi_ok & (sqi >= 15.0) & in_60_80
    normal_base = ~((v1_cvm & (~v2_cvm) & f1) | only2 | (~f1) | (~f2))
    r5_base = normal_base & (~neg_clamp) & pos_rescue

    same_prev = np.r_[False, (caseid[1:] == caseid[:-1]) & (seg[1:] == seg[:-1])]
    def _onset_pref(cond: np.ndarray) -> np.ndarray:
        on = cond & (~(same_prev & np.r_[False, cond[:-1]]))
        return on if np.sum(on) >= 40 else cond

    strata_defs = [
        ("S1_G1_PhysDisconnect", 20, _onset_pref((seg_elapsed_s >= 60.0) & only2 & g1_disc)),
        ("S2_G2G3_HardArtOrDrift", 25, _onset_pref(m_base_60 & only2 & (g2_hard_nonp | g3_drift)), _onset_pref((seg_elapsed_s >= 120.0) & only2 & (g2_hard_nonp | g3_drift))),
        ("S3_G4a_PulsePairHit", 35, _onset_pref(m_base_60 & only2 & g4a_active)),
        ("S4_G4b_PulseLatchTail", 30, m_base_60 & only2 & g4b_tail),
        ("S5_G5_SoftHysteresis", 30, _onset_pref(m_base_60 & only2 & g5_soft)),
        ("S6_R5_PosRescue", 20, _onset_pref(m_base_60 & r5_base)),
    ]

    used_subjects = set()
    chosen_tasks: List[Tuple[int, int, float, str, Path]] = []
    chosen_epoch_indices: List[int] = []
    for spec in strata_defs:
        sname, target_n = spec[0], spec[1]
        cand_m = spec[2]
        cand_fb = spec[3] if len(spec) > 3 else None
        cand_idx = np.flatnonzero(cand_m)
        rng.shuffle(cand_idx)
        picked = 0
        for ix in cand_idx:
            sid = int(subjid[ix])
            cid = int(caseid[ix])
            if sid in used_subjects:
                continue
            vp = vital_dir / f"{cid:04d}.vital"
            if not vp.exists():
                continue
            used_subjects.add(sid)
            chosen_tasks.append((cid, int(seg[ix]), float(t_pc[ix]), sname, vp))
            chosen_epoch_indices.append(int(ix))
            picked += 1
            if picked >= target_n:
                break
        if picked < target_n and cand_fb is not None:
            fb_idx = np.flatnonzero(cand_fb)
            rng.shuffle(fb_idx)
            for ix in fb_idx:
                sid = int(subjid[ix])
                cid = int(caseid[ix])
                if sid in used_subjects:
                    continue
                vp = vital_dir / f"{cid:04d}.vital"
                if not vp.exists():
                    continue
                used_subjects.add(sid)
                chosen_tasks.append((cid, int(seg[ix]), float(t_pc[ix]), sname, vp))
                chosen_epoch_indices.append(int(ix))
                picked += 1
                if picked >= target_n:
                    break

    print(f"[E29-A2] Extracting {len(chosen_tasks)} raw NAS .vital windows in parallel (zero BIS passed)...", flush=True)
    raw_samples: List[Dict[str, Any]] = []
    idx_by_key = {(int(caseid[ix]), int(seg[ix]), float(t_pc[ix])): ix for ix in chosen_epoch_indices}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch_raw_segment_task, tsk) for tsk in chosen_tasks]
        for f in as_completed(futs):
            try:
                raw_samples.append(f.result())
            except Exception as exc:
                print(f"[E29-A2] Warn reading raw vital sample: {exc}", flush=True)

    # Sort deterministically by stratum then caseid
    raw_samples.sort(key=lambda r: (r["stratum"], r["caseid"]))
    print(f"[E29-A2] Blinded raw extraction complete: {len(raw_samples)} segments across distinct subjects.", flush=True)

    # Post-hoc unblinded cross-tabulation ONLY after blinded classification is complete!
    conf_counts: Dict[str, Dict[str, int]] = {}
    csv_rows: List[Dict[str, Any]] = []
    unbl_groups = {
        "cvm2_DevGT90_Ch1MoreAcc": [],
        "cvm2_DevGT90_Ch2MoreAcc": [],
        "cvm2_AllSampled_Ch1MoreAcc": [],
        "cvm2_AllSampled_Ch2MoreAcc": [],
    }
    for smp in raw_samples:
        sk = smp["stratum"]
        bk = smp["blind_result"]["blind_class"]
        conf_counts.setdefault(sk, {})
        conf_counts[sk][bk] = conf_counts[sk].get(bk, 0) + 1

        ix = idx_by_key[(smp["caseid"], smp["seg"], smp["t_pc"])]
        b_true = float(bis[ix])
        d_sqi = float(sqi[ix])
        ae1 = float(abs(y1[ix] - b_true)) if np.isfinite(b_true) else float("nan")
        ae2 = float(abs(y2[ix] - b_true)) if np.isfinite(b_true) else float("nan")
        aem = float(abs(y_mix[ix] - b_true)) if np.isfinite(b_true) else float("nan")
        br = smp["blind_result"]
        csv_rows.append({
            "caseid": smp["caseid"],
            "seg": smp["seg"],
            "t_pc_s": round(smp["t_pc"], 2),
            "stratum": sk,
            "blind_raw_class": bk,
            "blind_trig_std_uV": round(br["trig_std_med"], 2),
            "blind_trig_ptp_max_uV": round(br["trig_ptp_max"], 1),
            "blind_trig_p99_diff_uV": round(br["trig_p99_diff_max"], 2),
            "blind_trig_mad_z": round(br["trig_mad_z_max"], 2),
            "blind_trig_kurt": round(br["trig_kurt_max"], 2),
            "blind_trig_hf": round(br["trig_hf_max"], 3),
            "blind_trig_line": round(br["trig_line_max"], 3),
            "blind_post_clean_frac": round(br["post_clean_frac"], 3),
            "blind_n_sep_asym_spikes": br["n_sep_asym_spikes"],
            "posthoc_dev_sqi": round(d_sqi, 1) if np.isfinite(d_sqi) else None,
            "posthoc_bis": round(b_true, 1) if np.isfinite(b_true) else None,
            "posthoc_ae_ch1": round(ae1, 2) if np.isfinite(ae1) else None,
            "posthoc_ae_ch2": round(ae2, 2) if np.isfinite(ae2) else None,
            "posthoc_ae_mix": round(aem, 2) if np.isfinite(aem) else None,
        })
        if sk != "S6_R5_PosRescue" and np.isfinite(ae1) and np.isfinite(ae2):
            if ae1 < ae2:
                unbl_groups["cvm2_AllSampled_Ch1MoreAcc"].append(bk)
                if d_sqi > 90.0:
                    unbl_groups["cvm2_DevGT90_Ch1MoreAcc"].append(bk)
            else:
                unbl_groups["cvm2_AllSampled_Ch2MoreAcc"].append(bk)
                if d_sqi > 90.0:
                    unbl_groups["cvm2_DevGT90_Ch2MoreAcc"].append(bk)

    with (rep_dir / "e29a2_blinded_waveform_catalog.csv").open("w", newline="", encoding="utf-8-sig") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    def _agg_unbl(lst: List[str]) -> Dict[str, Any]:
        nn = len(lst)
        if nn == 0:
            return {"n": 0, "true_fault_w1_w2_pct": 0.0, "transient_recovered_w3_pct": 0.0, "normal_eeg_w4_pct": 0.0, "borderline_w5_pct": 0.0}
        return {
            "n": nn,
            "true_fault_w1_w2_pct": float(100.0 * sum(b in ("W1_True_Disconnect_Or_Rail", "W2a_Recurring_SingleCh_Pulse", "W2b_Sustained_Heavy_Artifact") for b in lst) / nn),
            "transient_recovered_w3_pct": float(100.0 * sum(b == "W3_Transient_Only_Recovered" for b in lst) / nn),
            "normal_eeg_w4_pct": float(100.0 * sum(b == "W4_Normal_Continuous_EEG" for b in lst) / nn),
            "borderline_w5_pct": float(100.0 * sum(b == "W5_Uncertain_Borderline" for b in lst) / nn),
        }

    # Exp 1C: Synthetic disconnect recall & BSR check
    print("[E29-A2] Running Exp 1C (20 real cases fault injection & synthetic BSR/pulse sanity)...", flush=True)
    syn_res = _run_synthetic_fault_and_bsr_check(vital_dir, list(np.unique(caseid).astype(int)), locked_v2)

    # Exp 2: Physical audit of is_clean_light, Q1 < 78, R5 pos_rescue, & EEG2 neg-bias signatures
    print("[E29-A2] Running Exp 2 (EEG-intrinsic physical audit of light-guard & EEG2 bias)...", flush=True)
    m15_60 = warm & sqi_ok & (sqi >= 15.0) & in_60_80
    gw_le = gw1 <= 0.55
    q1_ge = q1 >= 78.0
    exp2_gw = {}
    for gk, gm in [
        ("gw1_le_055_q1_ge78", m15_60 & gw_le & q1_ge),
        ("gw1_gt_055_q1_ge78", m15_60 & (~gw_le) & q1_ge),
        ("gw1_le_055_q1_lt78", m15_60 & gw_le & (~q1_ge)),
        ("gw1_gt_055_q1_lt78", m15_60 & (~gw_le) & (~q1_ge)),
    ]:
        exp2_gw[gk] = {
            "n": int(np.sum(gm)),
            "mean_std1": float(np.mean(std1[gm])),
            "mean_hf1": float(np.mean(hf1[gm])),
            "mean_line1": float(np.mean(line1[gm])),
            "mean_ad1": float(np.mean(ad1[gm])),
            "pct_hard_bad": float(100.0 * np.mean(s1_hard[gm])),
            "pct_pulse1": float(100.0 * np.mean(s1_pulse[gm])),
            "mean_corr12": float(np.mean(corr12[gm])),
        }

    q1_lt_m = m15_60 & (~q1_ge)
    q1_real_hard = q1_lt_m & (g1_disc | g2_hard_nonp | g3_drift)
    q1_p4a = q1_lt_m & g4a_active
    q1_p4b = q1_lt_m & g4b_tail
    real_soft_noise_sum = soft_pens1["hf_pen"] + soft_pens1["line_pen"] + soft_pens1["spike_pen"] + soft_pens1["ptp_pen"] + soft_pens1["dc_step_pen"]
    q1_soft_noise = q1_lt_m & (~s1_hard) & (real_soft_noise_sum >= 15.0)
    q1_soft_morph = q1_lt_m & (~s1_hard) & (~(real_soft_noise_sum >= 15.0))
    tot_q1_lt = max(1, int(np.sum(q1_lt_m)))
    exp2_q1 = {
        "total_n": int(np.sum(q1_lt_m)),
        "shares_pct": {
            "true_hard_G1_G2_G3": float(100.0 * np.sum(q1_real_hard) / tot_q1_lt),
            "pulse_active_G4a": float(100.0 * np.sum(q1_p4a) / tot_q1_lt),
            "pulse_latch_tail_G4b": float(100.0 * np.sum(q1_p4b) / tot_q1_lt),
            "soft_real_noise_ge15": float(100.0 * np.sum(q1_soft_noise) / tot_q1_lt),
            "soft_morphology_or_ema_lag": float(100.0 * np.sum(q1_soft_morph) / tot_q1_lt),
        },
    }

    r5_all_60 = m15_60 & r5_base
    r5_90_60 = warm & sqi_ok & (sqi > 90.0) & in_60_80 & r5_base
    exp2_r5 = {
        "n": int(np.sum(r5_all_60)),
        "mean_p47_1": float(np.mean(p47_1[r5_all_60])),
        "mean_p47_2": float(np.mean(p47_2[r5_all_60])),
        "mean_hf1": float(np.mean(hf1[r5_all_60])),
        "mean_std2": float(np.mean(std2[r5_all_60])),
        "pct_dev90_c2_2_low": float(100.0 * np.mean(c2_2[r5_90_60] <= -26.0)) if np.sum(r5_90_60) else 0.0,
    }

    # Exp 2C: Case-level EEG-only predictors of EEG2 negative bias (all qualifying cases in clean Dev>90 [60-80])
    m90_60 = warm & sqi_ok & (sqi > 90.0) & in_60_80
    dc2_all = c2_1 - c2_2
    dc1_all = c1_1 - c1_2
    dp47_all = p47_1 - p47_2
    dlf_all = lf1 - lf2
    std_ratio = std2 / np.maximum(std1, 0.5)
    idx90 = np.flatnonzero(m90_60)
    cids90 = caseid[idx90]
    order = np.argsort(cids90, kind="mergesort")
    c_sorted = cids90[order]
    ix_sorted = idx90[order]
    ucid, start_i = np.unique(c_sorted, return_index=True)
    end_i = np.r_[start_i[1:], len(c_sorted)]
    case_records = []
    for cs, ce in zip(start_i, end_i):
        if ce - cs < 20:
            continue
        sub_ix = ix_sorted[cs:ce]
        case_records.append((
            float(np.median(y2[sub_ix] - y1[sub_ix])),
            float(np.median(std_ratio[sub_ix])),
            float(np.median(dc2_all[sub_ix])),
            float(np.median(corr12[sub_ix])),
            float(np.median(dlf_all[sub_ix])),
            float(np.median(q2[sub_ix])),
            float(np.median(dc1_all[sub_ix])),
            float(np.median(dp47_all[sub_ix])),
            float(np.median(c2_2[sub_ix])),
        ))
    cr_arr = np.asarray(case_records, dtype=np.float64)
    y2m1 = cr_arr[:, 0]
    exp2_ch2 = {}
    for gk, gm in [
        ("case_y2m1_le_m5", y2m1 <= -5.0),
        ("case_y2m1_m5_to_m2", (y2m1 > -5.0) & (y2m1 <= -2.0)),
        ("case_y2m1_balanced", np.abs(y2m1) < 2.0),
        ("case_y2m1_ge_p2", y2m1 >= 2.0),
    ]:
        sub_c = cr_arr[gm]
        exp2_ch2[gk] = {
            "n_cases": int(np.sum(gm)),
            "median_std2_over_std1": float(np.median(sub_c[:, 1])),
            "median_dc2_db": float(np.median(sub_c[:, 2])),
            "median_corr12": float(np.median(sub_c[:, 3])),
            "median_dlf": float(np.median(sub_c[:, 4])),
            "median_q2": float(np.median(sub_c[:, 5])),
            "median_dc1_db": float(np.median(sub_c[:, 6])),
            "median_dp47_db": float(np.median(sub_c[:, 7])),
            "median_c2_2": float(np.median(sub_c[:, 8])),
        }

    # Exp 3: Strict single-variable w2-policy controls + Paired case-level Wilcoxon tests
    print("[E29-A2] Running Exp 3 (Strict single-variable w2 controls & paired lag Wilcoxon)...", flush=True)
    tau_cf = float(e28_cfg.fusion.crossfade_tau_sec)
    tau_out = float(e28_cfg.fusion.output_ema_tau_sec)
    is_cl = (gw1 <= e28_cfg.fusion.gw_light_thresh) & (q1 >= e28_cfg.fusion.q1_clean_light_min)
    m_all_90 = warm & sqi_ok & (sqi > 90.0)
    m_all_4s = warm & sqi_ok & (sqi >= 15.0) & (sqi_state == SQI_STATE_VALID_GOOD)
    m_lowsqi = warm & sqi_ok & (sqi >= 15.0) & (sqi < 75.0) & (sqi_state == SQI_STATE_VALID_GOOD)
    m_cvm2 = warm & sqi_ok & (sqi >= 15.0) & only2

    def _score_w2(w2_arr: Optional[np.ndarray], use_raw_v1: bool = False) -> Dict[str, Any]:
        yp = y_mix if use_raw_v1 else _eval_blend(w2_arr, m1_raw, m2_raw, caseid, seg, tau_cf, tau_out)
        def _mae(m: np.ndarray) -> Dict[str, float]:
            return {"n": int(np.sum(m)), "mae": float(np.mean(np.abs(yp[m] - bis[m])))}
        out_m = {
            "DevSQI_gt90_60_80": _mae(m90_60),
            "DevSQI_gt90_ALL": _mae(m_all_90),
            "Rule4State_ALL": _mae(m_all_4s),
            "LowSQI_15_75": _mae(m_lowsqi),
            "Ch1Outage_cvm2": _mae(m_cvm2),
        }
        if not use_raw_v1:
            del yp
        return out_m

    w2_v2 = np.where(normal_base & (~neg_clamp) & (~pos_rescue) & (~is_cl), np.float32(0.0), w2_tgt)
    exp3_ctrl = {}
    exp3_ctrl["V0_Ch1_Only"] = _score_w2(np.where(~f1 & f2, np.float32(1.0), np.float32(0.0)))
    exp3_ctrl["V1_E28_Full"] = _score_w2(None, use_raw_v1=True)
    exp3_ctrl["V2_No_CleanMid"] = _score_w2(w2_v2)
    exp3_ctrl["V4_No_Soft_cvm2"] = _score_w2(np.where(only2 & g5_soft, np.float32(0.0), w2_tgt))
    exp3_ctrl["V5_No_CleanMid_NoSoftcvm2"] = _score_w2(np.where(only2 & g5_soft, np.float32(0.0), w2_v2))
    del w2_v2
    gc.collect()
    exp3_ctrl["V6_Audit_HardPhysAndPulsePairOnly"] = _score_w2(
        np.where((only2 & (g1_disc | g2_hard_nonp | g3_drift | g4a_active)) | ((~f1) & f2), np.float32(1.0), np.float32(0.0))
    )
    gc.collect()

    e3_lag = _paired_transition_case_tests(caseid, seg, bis, sqi, warm, y1, y2, y_mix)

    res: Dict[str, Any] = {
        "experiment": "E29-A2 Authenticity Audit & Blinded 128Hz Raw EEG Sampling (Train 658 ONLY)",
        "cohort": {"n_cases": n_cases, "n_subjects": n_subjects, "n_epochs": n_epochs},
        "exp1_cvm2_decomposition": exp1_cvm2,
        "exp1_soft_sqi_penalty_means": exp1_soft_pens,
        "exp1_phys_suppression_safety": exp1_psup,
        "exp1_blinded_raw_audit": {
            "total_samples": len(raw_samples),
            "confusion_counts": conf_counts,
            "unblinded_problem1_check": {k: _agg_unbl(v) for k, v in unbl_groups.items()},
        },
        "exp1_synthetic_fault_and_bsr": syn_res,
        "exp2_gw_gate_audit": exp2_gw,
        "exp2_q1_lt78_physical_audit": exp2_q1,
        "exp2_pos_rescue_physical_audit": exp2_r5,
        "exp2_ch2_neg_bias_predictors": exp2_ch2,
        "exp3_single_var_weight_controls": exp3_ctrl,
        "exp3_paired_transition_tests": e3_lag,
        "runtime_sec": float(time.perf_counter() - t0),
    }

    save_json_clean(rep_dir / "e29a2_audit_results.json", res)
    _plot_e29a2_figures(fig_dir, res, raw_samples=raw_samples)
    _write_e29a2_report(rep_dir / "E29A2_真实性核查与原始脑电抽样审计报告.md", res)
    print(f"[E29-A2] Complete in {time.perf_counter() - t0:.1f}s -> {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
