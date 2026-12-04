"""E17 & E18 Pure Deterministic Physical Signal Quality & Channel Selection.

Strictly rule-based / traditional DSP quality assessment (ZERO neural networks,
ZERO PyTorch, ZERO opaque ML black boxes). Separates genuine low-voltage burst
suppression / isoelectric anesthesia (which retains 1/f delta spectrum and low
spectral entropy) from frozen-ADC, open-lead white noise, saturated, spike,
mains, movement, and cautery/EMG artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from .openbsr import compute_segment_boundaries
from .output_timing import causal_ema, causal_sma


@dataclass(frozen=True)
class QualityRuleConfig:
    """Physically interpretable artifact thresholds in raw uV and spectral fractions."""

    # Hard instantaneous artifact triggers
    dead_std_min_uv: float = 1e-3       # Exact zero / digital dead line (not genuine ~0.5uV isoelectric)
    flat_noise_std_uv: float = 1.8      # Combined low-amplitude + flat-spectrum lead-off noise guard
    flat_noise_lf_max: float = 0.25     # Spares genuine 1/f isoelectric EEG (lf_05_3_frac > 0.35)
    repeat_frac_max: float = 0.80       # Frozen packet / rail repeat fraction
    raw_dc_abs_max_uv: float = 1500.0   # Severe electrode offset / saturation rail
    ptp_max_uv: float = 500.0           # Severe motion / cautery excursion
    absdiff_p99_max_uv: float = 75.0    # Steep high-voltage spike / cautery edge
    hf_47_63_hard_max: float = 0.30     # Broadband >47 Hz EMG/RF blowout
    line50_60_hard_max: float = 0.25    # Dominant 50/60 Hz mains hum
    lf_drift_ptp_uv: float = 150.0      # Huge slow eye/head drift excursion trigger (not calm delta)
    lf_drift_frac_max: float = 0.90

    # Soft penalty ramps: upward (lo, hi, weight) or downward (hi, lo, weight)
    lf_low_ramp: tuple[float, float, float] = (0.28, 0.10, 45.0)       # Abnormally low 0.5-3 Hz fraction
    spec_ent_ramp: tuple[float, float, float] = (0.74, 0.86, 55.0)     # High Shannon spectral entropy (white/flat noise)
    hf_ramp: tuple[float, float, float] = (0.06, 0.25, 45.0)
    line_ramp: tuple[float, float, float] = (0.04, 0.20, 40.0)
    spike_ramp: tuple[float, float, float] = (22.0, 65.0, 45.0)
    ptp_ramp: tuple[float, float, float] = (180.0, 450.0, 40.0)
    kurt_ramp: tuple[float, float, float] = (10.0, 30.0, 20.0)

    # Optional dual-channel spatial coherence rule (disabled by default for 1ch compatibility)
    use_dual_corr: bool = False
    corr_ramp: tuple[float, float, float] = (0.45, 0.15, 40.0)
    corr_min_std_uv: float = 3.5        # Only enforce corr check above deep suppression floor

    # Temporal aggregation & hysteresis gating
    sqi_smooth_mode: str = "ema"        # "ema" or "sma"
    sqi_window_sec: float = 15.0
    gate_enter: float = 75.0
    gate_exit: float = 65.0
    warmup_sec: float = 15.0


def _linear_penalty(x: np.ndarray, lo: float, hi: float, weight: float) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    return weight * t


def _downward_penalty(x: np.ndarray, hi: float, lo: float, weight: float) -> np.ndarray:
    t = np.clip((hi - x) / max(hi - lo, 1e-12), 0.0, 1.0)
    return weight * t


def compute_instant_channel_quality(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    cfg: QualityRuleConfig,
) -> Dict[str, np.ndarray]:
    """Compute instantaneous 0..100 quality score and hard-artifact flags for ``ch1`` or ``ch2``."""
    std_v = feats[f"std_2s_{ch_suffix}"]
    ptp_v = feats[f"ptp_2s_{ch_suffix}"]
    dc_v = feats[f"raw_dc_abs_{ch_suffix}"]
    ad_v = feats[f"absdiff_p99_{ch_suffix}"]
    rep_v = feats[f"repeat_frac_{ch_suffix}"]
    kurt_v = feats[f"kurtosis_{ch_suffix}"]
    hf_v = feats[f"hf_47_63_frac_{ch_suffix}"]
    line_v = feats[f"line50_60_frac_{ch_suffix}"]
    lf_v = feats[f"lf_05_3_frac_{ch_suffix}"]
    se_v = feats.get(f"spec_ent_05_47_{ch_suffix}")

    hard_bad = (
        (~np.isfinite(std_v))
        | (std_v < cfg.dead_std_min_uv)
        | ((std_v < cfg.flat_noise_std_uv) & (lf_v < cfg.flat_noise_lf_max))
        | (rep_v >= cfg.repeat_frac_max)
        | (dc_v >= cfg.raw_dc_abs_max_uv)
        | (ptp_v >= cfg.ptp_max_uv)
        | (ad_v >= cfg.absdiff_p99_max_uv)
        | (hf_v >= cfg.hf_47_63_hard_max)
        | (line_v >= cfg.line50_60_hard_max)
        | ((lf_v >= cfg.lf_drift_frac_max) & (ptp_v >= cfg.lf_drift_ptp_uv))
    )

    penalty = (
        _downward_penalty(lf_v, *cfg.lf_low_ramp)
        + _linear_penalty(hf_v, *cfg.hf_ramp)
        + _linear_penalty(line_v, *cfg.line_ramp)
        + _linear_penalty(ad_v, *cfg.spike_ramp)
        + _linear_penalty(ptp_v, *cfg.ptp_ramp)
        + _linear_penalty(kurt_v, *cfg.kurt_ramp)
    )
    if se_v is not None:
        penalty = penalty + _linear_penalty(se_v, *cfg.spec_ent_ramp)

    if cfg.use_dual_corr and ("ch1_ch2_corr_2s" in feats):
        corr12 = np.nan_to_num(feats["ch1_ch2_corr_2s"], nan=0.0)
        apply_corr = std_v >= cfg.corr_min_std_uv
        penalty = penalty + np.where(apply_corr, _downward_penalty(corr12, *cfg.corr_ramp), 0.0)

    q_inst = np.where(hard_bad, 0.0, np.clip(100.0 - penalty, 0.0, 100.0))
    return {"q_inst": q_inst, "hard_bad": hard_bad}


def hysteresis_sqi_gate(
    sqi: np.ndarray,
    hard_bad: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    seg_elapsed_s: np.ndarray,
    cfg: QualityRuleConfig,
) -> np.ndarray:
    """Schmitt-trigger SQI gate inside each contiguous segment with warmup enforcement."""
    starts, ends = compute_segment_boundaries(caseid, seg)
    valid = np.zeros(len(sqi), dtype=bool)
    hi = float(cfg.gate_enter)
    lo = float(cfg.gate_exit)
    warm = float(cfg.warmup_sec)

    for s, e in zip(starts, ends):
        on = False
        sub_sqi = sqi[s:e]
        sub_bad = hard_bad[s:e]
        sub_t = seg_elapsed_s[s:e]
        sub_out = valid[s:e]
        for i in range(len(sub_sqi)):
            if sub_t[i] < warm or not np.isfinite(sub_sqi[i]) or sub_bad[i]:
                on = False
                continue
            val = sub_sqi[i]
            if on:
                if val < lo:
                    on = False
            else:
                if val >= hi:
                    on = True
            sub_out[i] = on
    return valid


def compute_deterministic_sqi(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    cfg: QualityRuleConfig = QualityRuleConfig(),
) -> Dict[str, np.ndarray]:
    """Compute pure traditional DSP SQI score [0..100] and valid gate mask for one channel."""
    inst = compute_instant_channel_quality(feats, ch_suffix, cfg)
    if cfg.sqi_smooth_mode == "sma":
        sqi = causal_sma(inst["q_inst"], feats["caseid"], feats["seg"], max(1, int(round(cfg.sqi_window_sec * 2.0))))
    else:
        sqi = causal_ema(inst["q_inst"], feats["caseid"], feats["seg"], tau_sec=cfg.sqi_window_sec)
    gate = hysteresis_sqi_gate(
        sqi, inst["hard_bad"], feats["caseid"], feats["seg"], feats["seg_elapsed_s"], cfg
    )
    return {"q_inst": inst["q_inst"], "hard_bad": inst["hard_bad"], "sqi": sqi, "gate": gate}


def select_dual_channel_with_hysteresis(
    q1: np.ndarray,
    q2: np.ndarray,
    bad1: np.ndarray,
    bad2: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    margin: float = 15.0,
    dwell_epochs: int = 10,
    primary_preferring: bool = True,
    ch1_ok_floor: float = 70.0,
    return_margin: float = 5.0,
) -> np.ndarray:
    """Select active channel (1 or 2) deterministically with primary-preferring hysteresis.

    Defaults to primary Ch1 unless Ch1 hits hard_bad while Ch2 is clean, OR (if
    ``primary_preferring``) Ch1 degrades below ``ch1_ok_floor`` while Ch2 leads by
    ``margin`` for ``dwell_epochs``. Returns promptly to Ch1 once Ch1 recovers cleanly
    above ``ch1_ok_floor`` (or overtakes Ch2 within ``return_margin``).
    """
    starts, ends = compute_segment_boundaries(caseid, seg)
    choice = np.ones(len(q1), dtype=np.int8)
    for s, e in zip(starts, ends):
        cur = 1
        streak = 0
        for i in range(s, e):
            b1 = bool(bad1[i])
            b2 = bool(bad2[i])
            if cur == 1 and b1 and (not b2):
                cur = 2
                streak = 0
                choice[i] = 2
                continue
            if cur == 2 and b2 and (not b1):
                cur = 1
                streak = 0
                choice[i] = 1
                continue
            q1i = float(q1[i])
            q2i = float(q2[i])
            if primary_preferring:
                if cur == 1:
                    want_switch = (not b2) and (q1i < ch1_ok_floor) and ((q2i - q1i) > margin)
                    desired = 2 if want_switch else 1
                else:
                    want_return = (not b1) and ((q1i >= ch1_ok_floor) or ((q1i - q2i) >= -return_margin))
                    desired = 1 if want_return else 2
            else:
                dq = q2i - q1i
                desired = 2 if (cur == 1 and dq > margin) else (1 if (cur == 2 and dq < -margin) else cur)

            if desired != cur:
                streak += 1
                if streak >= dwell_epochs:
                    cur = desired
                    streak = 0
            else:
                streak = 0
            choice[i] = cur
    return choice


SQI_STATE_VALID_GOOD = 0
SQI_STATE_TRANSIENT_ARTIFACT = 1
SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS = 2
SQI_STATE_UNKNOWN_HOLD = 3

STATE_NAMES: Dict[int, str] = {
    SQI_STATE_VALID_GOOD: "VALID_GOOD",
    SQI_STATE_TRANSIENT_ARTIFACT: "TRANSIENT_ARTIFACT",
    SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS: "ELECTRODE_OFF_OR_LINE_LOSS",
    SQI_STATE_UNKNOWN_HOLD: "UNKNOWN_HOLD",
}


@dataclass(frozen=True)
class FourStateSQIConfig:
    """Configuration for 4-state deterministic Rule-SQI and hysteretic fallback."""

    base_rule: QualityRuleConfig = field(
        default_factory=lambda: QualityRuleConfig(
            gate_enter=70.0,
            gate_exit=60.0,
            use_dual_corr=True,
        )
    )

    # Sub-0.5 Hz baseline wander / asymmetric step / sustained drift detectors
    crest_ptp_std_max: float = 13.5
    ptp_min_for_crest_uv: float = 90.0
    dc_step_max_uv: float = 65.0
    sustained_vhigh_std_uv: float = 65.0
    sustained_std_win_epochs: int = 20

    # Periodic ~5s impedance-test / electrode spike train detector
    pulse_absdiff_p99_uv: float = 24.0
    pulse_kurtosis_min: float = 9.0
    pulse_crest_min: float = 9.5
    pulse_ptp_min_uv: float = 70.0
    pulse_bsr_slew_uv: float = 42.0
    pulse_bsr_ptp_uv: float = 220.0
    pulse_spacing_min_epochs: int = 7    # 3.5 s
    pulse_spacing_max_epochs: int = 13   # 6.5 s
    pulse_hold_epochs: int = 40          # 20.0 s causal latch

    # Independent physiological suppression flag (never depends on commercial BIS)
    phys_sup_bsr_min: float = 5.0
    phys_sup_std_min_uv: float = 0.20
    phys_sup_std_max_uv: float = 5.0
    phys_sup_lf_min: float = 0.28
    phys_sup_se_max: float = 0.78
    phys_sup_hf_max: float = 0.12
    phys_sup_line_max: float = 0.12
    open_lead_white_strict_std_uv: float = 0.45

    # 4-state FSM & bounded hold timing
    max_hold_sec: float = 10.0
    off_persist_sec: float = 15.0
    acute_ptp_uv: float = 250.0
    acute_absdiff_p99_uv: float = 45.0
    acute_hf_max: float = 0.25

    # Hysteretic dual-channel selection & crossfade fallback
    fallback_enter_q1_floor: float = 72.0
    fallback_margin: float = 12.0
    dwell_enter_epochs: int = 8
    fallback_exit_q1_floor: float = 78.0
    dwell_exit_epochs: int = 6
    crossfade_tau_sec: float = 3.0
    use_phys_sup_dual_blend: bool = True
    ch1_consensus_weight_boost: float = 1.15


def detect_periodic_pulse_train(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    cfg: FourStateSQIConfig = FourStateSQIConfig(),
    bsr_clean: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Detect recurring ~3.5-6.5 s periodic spike trains causally per channel."""
    std_v = feats[f"std_2s_{ch_suffix}"]
    ptp_v = feats[f"ptp_2s_{ch_suffix}"]
    ad_v = feats[f"absdiff_p99_{ch_suffix}"]
    kurt_v = feats[f"kurtosis_{ch_suffix}"]
    hf_v = feats[f"hf_47_63_frac_{ch_suffix}"]
    line_v = feats[f"line50_60_frac_{ch_suffix}"]
    bsr_c = feats.get(f"openbsr_{ch_suffix}") if bsr_clean is None else bsr_clean
    caseid = feats["caseid"]
    seg = feats["seg"]
    n = len(std_v)
    if n == 0:
        return np.zeros(0, dtype=bool)

    crest = np.where(np.isfinite(std_v) & (std_v > 1e-6), ptp_v / np.maximum(std_v, 1e-6), 0.0)
    imp_normal = (
        (np.isfinite(ad_v) & (ad_v >= cfg.pulse_absdiff_p99_uv))
        | (np.isfinite(kurt_v) & (kurt_v >= cfg.pulse_kurtosis_min))
        | (np.isfinite(ptp_v) & (ptp_v >= cfg.pulse_ptp_min_uv) & (crest >= cfg.pulse_crest_min))
    )
    if bsr_c is not None:
        bsr_active = (
            np.isfinite(bsr_c)
            & (bsr_c >= cfg.phys_sup_bsr_min)
            & (hf_v <= 0.20)
            & (line_v <= 0.20)
        )
        imp_bsr = (
            (np.isfinite(ad_v) & (ad_v >= cfg.pulse_bsr_slew_uv))
            | (np.isfinite(ptp_v) & (ptp_v >= cfg.pulse_bsr_ptp_uv))
        )
        impulse = np.where(bsr_active, imp_bsr, imp_normal)
    else:
        impulse = imp_normal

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

    hits = np.flatnonzero(pair_hit)
    if len(hits) == 0:
        return np.zeros(n, dtype=bool)

    starts, ends = compute_segment_boundaries(caseid, seg)
    seg_end_for_pos = np.empty(n, dtype=np.int64)
    for s, e in zip(starts, ends):
        seg_end_for_pos[s:e] = e

    hold = max(1, int(cfg.pulse_hold_epochs))
    diff = np.zeros(n + 1, dtype=np.int32)
    np.add.at(diff, hits, 1)
    stop_pos = np.minimum(hits + hold, seg_end_for_pos[hits])
    np.add.at(diff, stop_pos, -1)
    active = np.cumsum(diff[:-1]) > 0
    return active | pair_hit


def _compute_channel_suppression_mask(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    bsr_clean: np.ndarray,
    pulse_train: np.ndarray,
    cfg: FourStateSQIConfig,
) -> np.ndarray:
    base = cfg.base_rule
    std_v = feats[f"std_2s_{ch_suffix}"]
    ptp_v = feats[f"ptp_2s_{ch_suffix}"]
    dc_v = feats[f"raw_dc_abs_{ch_suffix}"]
    ad_v = feats[f"absdiff_p99_{ch_suffix}"]
    rep_v = feats[f"repeat_frac_{ch_suffix}"]
    hf_v = feats[f"hf_47_63_frac_{ch_suffix}"]
    line_v = feats[f"line50_60_frac_{ch_suffix}"]
    lf_v = feats[f"lf_05_3_frac_{ch_suffix}"]
    se_v = feats[f"spec_ent_05_47_{ch_suffix}"]

    bsr_active = (
        np.isfinite(bsr_clean)
        & (bsr_clean >= cfg.phys_sup_bsr_min)
        & (hf_v <= 0.20)
        & (line_v <= 0.20)
    )
    not_corrupt = (
        np.isfinite(std_v)
        & (std_v >= cfg.phys_sup_std_min_uv)
        & (dc_v < base.raw_dc_abs_max_uv)
        & (rep_v < base.repeat_frac_max)
        & (ptp_v < cfg.pulse_bsr_ptp_uv)
        & (ad_v < cfg.pulse_bsr_slew_uv)
        & (~pulse_train)
        & (hf_v <= 0.20)
        & (line_v <= 0.20)
    )
    is_open_white = (
        ((std_v < cfg.open_lead_white_strict_std_uv) & (lf_v < base.flat_noise_lf_max))
        | ((~bsr_active) & (std_v < base.flat_noise_std_uv) & (lf_v < base.flat_noise_lf_max))
    )

    lowamp_phys = (
        (std_v <= cfg.phys_sup_std_max_uv)
        & (lf_v >= cfg.phys_sup_lf_min)
        & (se_v <= cfg.phys_sup_se_max)
        & (hf_v <= cfg.phys_sup_hf_max)
        & (line_v <= cfg.phys_sup_line_max)
    )
    return not_corrupt & (~is_open_white) & (bsr_active | lowamp_phys)


def compute_physiological_suppression_flag(
    feats: Dict[str, np.ndarray],
    bsr_ch1: Optional[np.ndarray] = None,
    bsr_ch2: Optional[np.ndarray] = None,
    pulse_ch1: Optional[np.ndarray] = None,
    pulse_ch2: Optional[np.ndarray] = None,
    cfg: FourStateSQIConfig = FourStateSQIConfig(),
) -> np.ndarray:
    """Compute independent EEG-only physiological suppression flag (BSR or 1/f isoelectric)."""
    b1 = feats["openbsr_ch1"] if bsr_ch1 is None else bsr_ch1
    b2 = feats["openbsr_ch2"] if bsr_ch2 is None else bsr_ch2
    p1 = detect_periodic_pulse_train(feats, "ch1", cfg, bsr_clean=b1) if pulse_ch1 is None else pulse_ch1
    p2 = detect_periodic_pulse_train(feats, "ch2", cfg, bsr_clean=b2) if pulse_ch2 is None else pulse_ch2
    return _compute_channel_suppression_mask(feats, "ch1", b1, p1, cfg) | _compute_channel_suppression_mask(
        feats, "ch2", b2, p2, cfg
    )


def _compute_channel_4state_signals(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    pulse_train: np.ndarray,
    phys_sup: np.ndarray,
    cfg: FourStateSQIConfig,
) -> Dict[str, np.ndarray]:
    """Compute per-channel physical signals, drift/pulse flags, and lead-off severity."""
    base = cfg.base_rule
    std_v = feats[f"std_2s_{ch_suffix}"]
    ptp_v = feats[f"ptp_2s_{ch_suffix}"]
    dc_v = feats[f"raw_dc_abs_{ch_suffix}"]
    ad_v = feats[f"absdiff_p99_{ch_suffix}"]
    rep_v = feats[f"repeat_frac_{ch_suffix}"]
    kurt_v = feats[f"kurtosis_{ch_suffix}"]
    hf_v = feats[f"hf_47_63_frac_{ch_suffix}"]
    line_v = feats[f"line50_60_frac_{ch_suffix}"]
    lf_v = feats[f"lf_05_3_frac_{ch_suffix}"]
    se_v = feats[f"spec_ent_05_47_{ch_suffix}"]
    caseid = feats["caseid"]
    seg = feats["seg"]

    same_prev = np.r_[False, (caseid[1:] == caseid[:-1]) & (seg[1:] == seg[:-1])]
    dc_prev = np.r_[dc_v[0] if len(dc_v) else 0.0, dc_v[:-1]]
    dc_step = np.where(same_prev, np.abs(dc_v - dc_prev), 0.0)
    crest = np.where(np.isfinite(std_v) & (std_v > 1e-6), ptp_v / np.maximum(std_v, 1e-6), 0.0)
    rolling_std = causal_sma(std_v, caseid, seg, cfg.sustained_std_win_epochs)

    drift_bad = (
        (np.isfinite(ptp_v) & (ptp_v >= cfg.ptp_min_for_crest_uv) & (crest >= cfg.crest_ptp_std_max) & (~phys_sup))
        | (np.isfinite(dc_step) & (dc_step >= cfg.dc_step_max_uv))
        | (np.isfinite(rolling_std) & (rolling_std >= cfg.sustained_vhigh_std_uv) & (~phys_sup))
        | ((lf_v >= base.lf_drift_frac_max) & (ptp_v >= base.lf_drift_ptp_uv) & (~phys_sup))
    )

    # Low-amplitude open-lead white noise vs genuine physiological 1/f suppression
    open_lead_white = (std_v < base.flat_noise_std_uv) & (lf_v < base.flat_noise_lf_max) & (~phys_sup)
    lead_off_severe = (
        (~np.isfinite(std_v))
        | (std_v < base.dead_std_min_uv)
        | open_lead_white
        | (rep_v >= base.repeat_frac_max)
        | (dc_v >= base.raw_dc_abs_max_uv)
        | pulse_train
    )

    acute_art = (
        (ptp_v >= cfg.acute_ptp_uv)
        | (ad_v >= cfg.acute_absdiff_p99_uv)
        | (hf_v >= cfg.acute_hf_max)
        | (line_v >= base.line50_60_hard_max)
    )

    hard_bad = (
        lead_off_severe
        | (ptp_v >= base.ptp_max_uv)
        | (ad_v >= base.absdiff_p99_max_uv)
        | (hf_v >= base.hf_47_63_hard_max)
        | (line_v >= base.line50_60_hard_max)
        | drift_bad
    )

    # Exempt lf/spectral-entropy/kurtosis soft penalties during active physiological suppression
    lf_pen = np.where(phys_sup, 0.0, _downward_penalty(lf_v, *base.lf_low_ramp))
    se_pen = np.where(phys_sup, 0.0, _linear_penalty(se_v, *base.spec_ent_ramp))
    kurt_pen = np.where(phys_sup, 0.0, _linear_penalty(kurt_v, *base.kurt_ramp))
    penalty = (
        lf_pen
        + _linear_penalty(hf_v, *base.hf_ramp)
        + _linear_penalty(line_v, *base.line_ramp)
        + _linear_penalty(ad_v, *base.spike_ramp)
        + _linear_penalty(ptp_v, *base.ptp_ramp)
        + kurt_pen
        + se_pen
        + _linear_penalty(dc_step, 30.0, cfg.dc_step_max_uv, 25.0)
    )

    return {
        "hard_bad": hard_bad,
        "lead_off_severe": lead_off_severe,
        "drift_bad": drift_bad,
        "acute_art": acute_art,
        "pulse_train": pulse_train,
        "penalty_single": penalty,
        "dc_step": dc_step,
        "crest": crest,
        "rolling_std": rolling_std,
    }


def compute_four_state_sqi(
    feats: Dict[str, np.ndarray],
    bsr_ch1: Optional[np.ndarray] = None,
    bsr_ch2: Optional[np.ndarray] = None,
    cfg: FourStateSQIConfig = FourStateSQIConfig(),
) -> Dict[str, Any]:
    """Run causal 4-state Rule-SQI FSM with independent channel_valid_mask & suppression flag."""
    base = cfg.base_rule
    caseid = feats["caseid"]
    seg = feats["seg"]
    seg_t = feats["seg_elapsed_s"]
    n = len(caseid)

    b1 = feats.get("openbsr_ch1") if bsr_ch1 is None else bsr_ch1
    b2 = feats.get("openbsr_ch2") if bsr_ch2 is None else bsr_ch2
    pulse1 = detect_periodic_pulse_train(feats, "ch1", cfg, bsr_clean=b1)
    pulse2 = detect_periodic_pulse_train(feats, "ch2", cfg, bsr_clean=b2)
    phys_sup = compute_physiological_suppression_flag(feats, b1, b2, pulse1, pulse2, cfg)

    c1 = _compute_channel_4state_signals(feats, "ch1", pulse1, phys_sup, cfg)
    c2 = _compute_channel_4state_signals(feats, "ch2", pulse2, phys_sup, cfg)

    pen1 = c1["penalty_single"].copy()
    pen2 = c2["penalty_single"].copy()
    if base.use_dual_corr and ("ch1_ch2_corr_2s" in feats):
        corr12 = np.nan_to_num(feats["ch1_ch2_corr_2s"], nan=0.0)
        both_plausible = (
            (~phys_sup)
            & (~c1["hard_bad"])
            & (~c2["hard_bad"])
            & (feats["std_2s_ch1"] >= base.corr_min_std_uv)
            & (feats["std_2s_ch2"] >= base.corr_min_std_uv)
        )
        corr_pen = np.where(both_plausible, _downward_penalty(corr12, *base.corr_ramp), 0.0)
        pen1 = pen1 + corr_pen
        pen2 = pen2 + corr_pen

    q_inst_1 = np.where(c1["hard_bad"], 0.0, np.clip(100.0 - pen1, 0.0, 100.0))
    q_inst_2 = np.where(c2["hard_bad"], 0.0, np.clip(100.0 - pen2, 0.0, 100.0))

    if base.sqi_smooth_mode == "sma":
        win = max(1, int(round(base.sqi_window_sec * 2.0)))
        sqi_1 = causal_sma(q_inst_1, caseid, seg, win)
        sqi_2 = causal_sma(q_inst_2, caseid, seg, win)
    else:
        sqi_1 = causal_ema(q_inst_1, caseid, seg, tau_sec=base.sqi_window_sec)
        sqi_2 = causal_ema(q_inst_2, caseid, seg, tau_sec=base.sqi_window_sec)

    ch1_valid = hysteresis_sqi_gate(sqi_1, c1["hard_bad"], caseid, seg, seg_t, base)
    ch2_valid = hysteresis_sqi_gate(sqi_2, c2["hard_bad"], caseid, seg, seg_t, base)
    channel_valid_mask = ch1_valid.astype(np.uint8) + (2 * ch2_valid.astype(np.uint8))

    sqi_state = np.full(n, SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS, dtype=np.int8)
    is_held_output = np.zeros(n, dtype=bool)
    hold_age_s = np.zeros(n, dtype=np.float64)

    max_hold_ep = max(0, int(round(cfg.max_hold_sec * 2.0)))
    off_persist_ep = max(max_hold_ep, int(round(cfg.off_persist_sec * 2.0)))

    both_lead_off = c1["lead_off_severe"] & c2["lead_off_severe"]
    both_acute = c1["acute_art"] | c2["acute_art"]
    warm_ok = seg_t >= float(base.warmup_sec)

    starts, ends = compute_segment_boundaries(caseid, seg)
    m_l = channel_valid_mask.tolist()
    lo_l = both_lead_off.tolist()
    ac_l = both_acute.tolist()
    wk_l = warm_ok.tolist()

    for s, e in zip(starts, ends):
        ever_valid = False
        outage_ep = 0
        for i in range(s, e):
            if m_l[i] > 0:
                ever_valid = True
                outage_ep = 0
                sqi_state[i] = SQI_STATE_VALID_GOOD
                continue

            if not wk_l[i]:
                outage_ep = 0
                sqi_state[i] = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS
                continue

            outage_ep += 1
            if lo_l[i]:
                sqi_state[i] = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS
            elif ever_valid and (outage_ep <= max_hold_ep):
                sqi_state[i] = SQI_STATE_UNKNOWN_HOLD
                is_held_output[i] = True
                hold_age_s[i] = 0.5 * float(outage_ep)
            elif (ac_l[i] or ever_valid) and (outage_ep <= off_persist_ep):
                sqi_state[i] = SQI_STATE_TRANSIENT_ARTIFACT
            else:
                sqi_state[i] = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS

    return {
        "sqi_state": sqi_state,
        "channel_valid_mask": channel_valid_mask,
        "ch1_valid": ch1_valid,
        "ch2_valid": ch2_valid,
        "physiological_suppression": phys_sup,
        "is_held_output": is_held_output,
        "hold_age_s": hold_age_s,
        "sqi_ch1": sqi_1,
        "sqi_ch2": sqi_2,
        "q_inst_ch1": q_inst_1,
        "q_inst_ch2": q_inst_2,
        "ch1_signals": c1,
        "ch2_signals": c2,
    }


def apply_bounded_hold(
    bis_est: np.ndarray,
    sqi_state: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Produce separate real-time (NaN outside VALID_GOOD) and bounded-hold BIS series."""
    n = len(bis_est)
    bis_rt = np.where(sqi_state == SQI_STATE_VALID_GOOD, bis_est, np.nan)
    bis_hold = bis_rt.copy()

    starts, ends = compute_segment_boundaries(caseid, seg)
    st_l = sqi_state.tolist()
    rt_l = bis_rt.tolist()

    for s, e in zip(starts, ends):
        last_valid = float("nan")
        for i in range(s, e):
            st = st_l[i]
            val = rt_l[i]
            if st == SQI_STATE_VALID_GOOD and np.isfinite(val):
                last_valid = float(val)
            elif st == SQI_STATE_UNKNOWN_HOLD and np.isfinite(last_valid):
                bis_hold[i] = last_valid
            else:
                bis_hold[i] = float("nan")

    return {"bis_realtime": bis_rt, "bis_with_hold": bis_hold}


def select_dual_channel_strategy(
    q1_s: np.ndarray,
    q2_s: np.ndarray,
    channel_valid_mask: np.ndarray,
    phys_sup: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    cfg: FourStateSQIConfig = FourStateSQIConfig(),
    *,
    use_phys_sup_dual_blend: Optional[bool] = None,
) -> Dict[str, np.ndarray]:
    """Hysteretic Ch1-primary single-channel fallback with causal crossfade and optional BSR dual blend."""
    n = len(q1_s)
    dual_in_sup = cfg.use_phys_sup_dual_blend if use_phys_sup_dual_blend is None else bool(use_phys_sup_dual_blend)
    starts, ends = compute_segment_boundaries(caseid, seg)

    active_ch = np.ones(n, dtype=np.int8)
    w2_target = np.zeros(n, dtype=np.float64)
    switch_events = np.zeros(n, dtype=bool)

    m_l = channel_valid_mask.tolist()
    q1_l = q1_s.tolist()
    q2_l = q2_s.tolist()
    ps_l = phys_sup.tolist()
    boost = float(cfg.ch1_consensus_weight_boost)

    for s, e in zip(starts, ends):
        cur = 1
        streak = 0
        last_w2 = 0.0
        for i in range(s, e):
            mask = m_l[i]
            c1_ok = (mask & 1) != 0
            c2_ok = (mask & 2) != 0
            prev = cur

            if cur == 1 and (not c1_ok) and c2_ok:
                cur = 2
                streak = 0
            elif cur == 2 and (not c2_ok) and c1_ok:
                cur = 1
                streak = 0
            elif c1_ok and c2_ok:
                q1i = float(q1_l[i]) if np.isfinite(q1_l[i]) else 0.0
                q2i = float(q2_l[i]) if np.isfinite(q2_l[i]) else 0.0
                if cur == 1:
                    if (q1i < cfg.fallback_enter_q1_floor) and ((q2i - q1i) >= cfg.fallback_margin):
                        streak += 1
                        if streak >= cfg.dwell_enter_epochs:
                            cur = 2
                            streak = 0
                    else:
                        streak = 0
                else:
                    if q1i >= cfg.fallback_exit_q1_floor:
                        streak += 1
                        if streak >= cfg.dwell_exit_epochs:
                            cur = 1
                            streak = 0
                    else:
                        streak = 0
            else:
                streak = 0

            active_ch[i] = cur
            if i > s and cur != prev:
                switch_events[i] = True

            if mask == 0:
                w2_target[i] = last_w2
            elif cur == 2:
                last_w2 = 1.0
                w2_target[i] = 1.0
            elif dual_in_sup and ps_l[i] and c1_ok and c2_ok:
                q1w = (boost * max(float(q1_l[i]), 1.0)) ** 2
                q2w = (max(float(q2_l[i]), 1.0)) ** 2
                last_w2 = q2w / max(q1w + q2w, 1e-12)
                w2_target[i] = last_w2
            else:
                last_w2 = 0.0
                w2_target[i] = 0.0

    w2_smooth = np.clip(causal_ema(w2_target, caseid, seg, tau_sec=cfg.crossfade_tau_sec), 0.0, 1.0)
    return {
        "active_channel": active_ch,
        "w2_target": w2_target,
        "w2_smooth": w2_smooth,
        "switch_events": switch_events,
    }


def compute_adaptive_regime_dual_weights(
    raw1: np.ndarray,
    raw2: np.ndarray,
    gw1: np.ndarray,
    gw2: np.ndarray,
    c3_1: np.ndarray,
    q1_s: np.ndarray,
    q2_s: np.ndarray,
    hb1: np.ndarray,
    hb2: np.ndarray,
    channel_valid_mask: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    *,
    boost: float = 1.15,
    k_conflict: float = 6.0,
    crossfade_tau_sec: float = 3.0,
    c3_light_thresh: float = 6.0,
    c3_light_span: float = 3.0,
) -> Dict[str, np.ndarray]:
    """Compute E23-B physical regime-aware dual-channel weights with 4-state Ch1Outage fallback.

    Preserves consensus dual-channel blending in deep/general anesthesia (c3_1 >= 6 dB),
    adaptively downweights Ch2 during light-anesthesia / Sedation-General branch conflict
    (gw2 > gw1 or c3_1 < 6 dB with asymmetric negative drop on Ch2), and cleanly hands
    over to Ch2 (via causal 3.0s crossfade) during Ch1Outage (channel_valid_mask == 2).
    """
    r1 = np.asarray(raw1, dtype=np.float64)
    r2 = np.asarray(raw2, dtype=np.float64)
    g1 = np.where(np.isfinite(gw1), np.asarray(gw1, dtype=np.float64), 0.5)
    g2 = np.where(np.isfinite(gw2), np.asarray(gw2, dtype=np.float64), 0.5)

    w1_base = np.where(hb1 | (~np.isfinite(r1)), 0.0, (float(boost) * np.maximum(q1_s, 1.0)) ** 2)
    w2_base = np.where(hb2 | (~np.isfinite(r2)), 0.0, np.maximum(q2_s, 1.0) ** 2)

    c3_1_safe = np.clip(np.where(np.isfinite(c3_1), np.asarray(c3_1, dtype=np.float64), 5.0), -15.0, 25.0)
    light_ind = np.clip((float(c3_light_thresh) - c3_1_safe) / max(float(c3_light_span), 1e-6), 0.0, 1.0)
    branch_div = np.clip(g2 - g1, 0.0, 1.0) + 0.5 * light_ind
    asym_drop = np.clip((np.nan_to_num(r1) - np.nan_to_num(r2) - 1.5) / 6.0, 0.0, 1.0)
    mod_ch2 = np.exp(-float(k_conflict) * branch_div * asym_drop)

    v1 = (channel_valid_mask & 1) != 0
    v2 = (channel_valid_mask & 2) != 0
    ch1_outage = (~v1) & v2
    ch2_outage = v1 & (~v2)

    w1 = np.where(ch1_outage, 0.02 * w1_base, w1_base)
    w2 = np.where(
        ch1_outage,
        w2_base,
        np.where(ch2_outage, 0.15 * w2_base * mod_ch2, w2_base * mod_ch2),
    )

    w_sum = w1 + w2
    w2_target = np.where(w_sum > 0.0, w2 / np.maximum(w_sum, 1e-12), 0.0)
    # Force fallback indicator when ch1 unavailable even if both hard_bad flags momentarily fire
    w2_target = np.where((w_sum <= 0.0) & (~np.isfinite(r1)) & np.isfinite(r2), 1.0, w2_target)
    w2_smooth = np.clip(causal_ema(w2_target, caseid, seg, tau_sec=float(crossfade_tau_sec)), 0.0, 1.0)

    active_ch = np.where(w2_smooth >= 0.5, np.int8(2), np.int8(1))
    switch_events = np.zeros(len(r1), dtype=bool)
    if len(r1) > 1:
        same_seg = (caseid[1:] == caseid[:-1]) & (seg[1:] == seg[:-1])
        switch_events[1:] = (active_ch[1:] != active_ch[:-1]) & same_seg

    return {
        "w1": w1,
        "w2": w2,
        "w2_target": w2_target,
        "w2_smooth": w2_smooth,
        "mod_ch2": mod_ch2,
        "light_ind": light_ind,
        "active_channel": active_ch,
        "switch_events": switch_events,
    }
