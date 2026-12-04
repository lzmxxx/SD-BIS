"""E29-B Independent Dual-Channel Quality, 3-State Fault/Recovery, and Channel Decision.

White-box, strictly EEG-only deterministic architecture separating:
  1) Independent per-channel signal quality & physical reliability (B1):
     - Evaluates EEG1 and EEG2 independently (ZERO cross-channel correlation penalty
       and ZERO benign anesthesia spectral-morphology penalty inside channel validity).
     - Exposes dual-channel compatibility diagnostics separately for conditional fusion.
  2) 3-state Failure / Transient Disturbance / Normal Recovery FSM (B2):
     - CH_STATE_NORMAL (0): physically calm & continuous; recovers swiftly once consecutive
       clean windows confirm disturbance has ended (removing 15-30s EMA hangovers).
     - CH_STATE_TRANSIENT (1): active cyclic pulse train or momentary recoverable artifact;
       temporarily reduces weight / allows clean fallback, with adaptive early exit when
       verified quiet without chattering inside real 5s periodic pulse trains.
     - CH_STATE_FAILED (2): true hardware/electrode loss (flatline, open-lead white noise,
       ADC freeze, DC saturation) or active severe uncomputable hardware blowout.
  3) Channel Selection vs Conditional Fusion (B3 + B4):
     - M0: EEG1 only
     - M2: Pure independent channel selection (no forced blending of valid channels)
     - M3: Selection + conditional light-safe blending (strictly EEG-derived depth &
           convergence checks; never treats weak HF EEG2 as an EEG2 fault).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .artifact_quality import (
    FourStateSQIConfig,
    QualityRuleConfig,
    SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS,
    SQI_STATE_TRANSIENT_ARTIFACT,
    SQI_STATE_UNKNOWN_HOLD,
    SQI_STATE_VALID_GOOD,
    _downward_penalty,
    _linear_penalty,
    apply_bounded_hold,
    compute_physiological_suppression_flag,
)
from .e28_pipeline import (
    E28Config,
    _compute_switch_events_and_active,
    _feat_or_default,
    compute_e28_mixer,
)
from .mixer_e14 import E14CalibConstants
from .openbsr import compute_segment_boundaries
from .output_timing import causal_ema, causal_sma


CH_STATE_NORMAL = 0
CH_STATE_TRANSIENT = 1
CH_STATE_FAILED = 2

DEFAULT_E29B_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "e29b_config.json"


@dataclass(frozen=True)
class E29BQualityConfig:
    """White-box parameters for B1 independent quality & B2 3-state fault/recovery."""

    # Base hardware & physical artifact ramps (inherits non-corrupt physical thresholds)
    dead_std_min_uv: float = 1e-3
    flat_noise_std_uv: float = 1.8
    flat_noise_lf_max: float = 0.25
    repeat_frac_max: float = 0.80
    raw_dc_abs_max_uv: float = 1500.0
    ptp_max_uv: float = 500.0
    absdiff_p99_max_uv: float = 75.0
    hf_47_63_hard_max: float = 0.30
    line50_60_hard_max: float = 0.25
    lf_drift_ptp_uv: float = 150.0
    lf_drift_frac_max: float = 0.90

    # Sustained drift parameters
    crest_ptp_std_max: float = 13.5
    ptp_min_for_crest_uv: float = 90.0
    dc_step_max_uv: float = 65.0
    sustained_vhigh_std_uv: float = 65.0
    sustained_std_win_epochs: int = 20

    # Pure physical penalty ramps (ZERO spectral-entropy / low-delta / dual-corr false penalties!)
    hf_ramp: tuple[float, float, float] = (0.06, 0.25, 45.0)
    line_ramp: tuple[float, float, float] = (0.04, 0.20, 40.0)
    spike_ramp: tuple[float, float, float] = (22.0, 65.0, 45.0)
    ptp_ramp: tuple[float, float, float] = (180.0, 450.0, 40.0)
    dc_step_ramp: tuple[float, float, float] = (30.0, 65.0, 25.0)
    repeat_ramp: tuple[float, float, float] = (0.05, 0.80, 50.0)
    dc_abs_ramp: tuple[float, float, float] = (1000.0, 1500.0, 35.0)

    # Periodic pulse train (3.5-6.5s) & B2 bounded/early-exit recovery
    pulse_absdiff_p99_uv: float = 24.0
    pulse_kurtosis_min: float = 9.0
    pulse_crest_min: float = 9.5
    pulse_ptp_min_uv: float = 70.0
    pulse_bsr_slew_uv: float = 42.0
    pulse_bsr_ptp_uv: float = 220.0
    pulse_spacing_min_epochs: int = 7
    pulse_spacing_max_epochs: int = 13
    pulse_recovery_mode: str = "early_exit"  # "fixed_20s", "short_hold", "early_exit"
    pulse_max_hold_epochs: int = 40          # 20s ceiling when continuing/noisy
    pulse_short_hold_epochs: int = 16        # 8.0s when using short_hold
    pulse_early_exit_clean_epochs: int = 14  # 7.0s (> max 6.5s inter-pulse interval) of quiet exits early
    pulse_quality_penalty: float = 45.0      # Temporary quality drop during CH_STATE_TRANSIENT pulse

    # B2 independent channel smoothing & fast clean-window recovery
    q_ema_tau_sec: float = 10.0
    warmup_sec: float = 15.0
    gate_enter: float = 70.0
    gate_exit: float = 60.0
    clean_recover_epochs: int = 4            # 2.0s consecutive clean epochs snaps EMA & exits hangover
    clean_recover_q_floor: float = 78.0
    transient_switches_outage: bool = False  # If True, pulse/drift sets valid=False (B2 control); if False, TRANSIENT only reduces weight
    drift_switches_outage: bool = True       # If False, brief drift_bad marks CH_STATE_TRANSIENT rather than immediate hard outage

    # 4-State system SQI hold parameters
    max_hold_sec: float = 10.0
    off_persist_sec: float = 15.0
    acute_ptp_uv: float = 250.0
    acute_absdiff_p99_uv: float = 45.0
    acute_hf_max: float = 0.25

    # Physiological suppression preservation
    phys_sup_bsr_min: float = 5.0
    phys_sup_std_min_uv: float = 0.20
    phys_sup_std_max_uv: float = 5.0
    phys_sup_lf_min: float = 0.28
    phys_sup_se_max: float = 0.78
    phys_sup_hf_max: float = 0.12
    phys_sup_line_max: float = 0.12
    open_lead_white_strict_std_uv: float = 0.45


@dataclass(frozen=True)
class E29BDecisionConfig:
    """Configuration for M2 (pure selection) and M3/B4 (conditional light-safe fusion)."""

    # Decision mode: "M2_SelectOnly" or "M3_CondFusion"
    mode: str = "M2_SelectOnly"

    # Independent hysteresis for soft switching from EEG1 -> EEG2 under non-disconnect disturbance
    enable_soft_switch: bool = True
    soft_switch_q1_max: float = 68.0
    soft_switch_q2_min: float = 78.0
    soft_switch_margin: float = 14.0
    soft_switch_dwell_enter: int = 3   # 1.5s persistent disturbance before switching on soft drop
    soft_switch_dwell_exit: int = 4    # 2.0s clean recovery to return to primary EEG1
    soft_switch_q1_return: float = 75.0

    # Transient pulse downweight inside M3 when staying on Ch1 or partial offload
    transient_w2_weight: float = 0.50  # Raise EEG2 weight during CH_TRANSIENT when Ch2 is normal & consistent
    transient_switch_if_q2_good: bool = True

    # M3 conditional clean-consensus fusion (only when both NORMAL and close; zero when disagreeing)
    clean_blend_w2: float = 0.10
    clean_require_pair_close: bool = True
    max_clean_dc2_diff_db: float = 1.8
    max_clean_dy_diff: float = 6.0
    min_clean_corr12: float = 0.55
    enable_neg_ch2_clamp: bool = True
    neg_clamp_dc2_max: float = -1.8
    neg_clamp_dc1_max: float = -1.0

    # B4 continuous quality-asymmetry offload & light-anesthesia protection (strictly EEG1 Y1!)
    qual_asym_max_w2: float = 0.0
    qual_asym_qdiff_min: float = 10.0
    qual_asym_y1_cap: float = 60.0
    light_y1_ramp_lo: float = 52.0
    light_y1_ramp_hi: float = 60.0
    light_gw1_thresh: float = 0.55     # Auxiliary fast-path only when Ch1 is calm
    soft_switch_y1_cap: float = 100.0  # Gate soft switching if Y1 exceeds awake threshold

    # R5 / B4 conservative high-frequency rescue (requires multiple converging artifact signs + healthy Ch2)
    enable_hf_rescue: bool = True
    enable_mag_hf_scale: bool = False
    hf_rescue_min_evidence: int = 3    # >= 3 independent converging indicators
    hf_rescue_light_extra_ev: int = 0  # +1 extra indicator required when Y1 >= hf_rescue_light_thresh
    hf_rescue_light_thresh: float = 58.0
    hf_rescue_light_w2_cap: float = 1.0
    hf_rescue_awake_cap: float = 100.0 # Suppress false awake EMG switching (e.g. 74.0 in B4)
    hf_rescue_awake_y2_min: float = 0.0 # If >0, require Y2 >= this too for awake guard (bilateral awake only)
    hf_rescue_dc2_min: float = 1.8
    hf_rescue_dc1_min: float = 1.2
    hf_rescue_dp47_min: float = 3.2
    hf_rescue_p47_1_min: float = -8.0
    hf_rescue_q1_max: float = 78.0
    hf_rescue_q2_min: float = 82.0
    hf_rescue_c2_2_floor: float = -31.5
    hf_rescue_std2_min: float = 6.0
    hf_rescue_max_weight: float = 0.65

    # Output dynamics (kept at locked E28 values)
    crossfade_tau_sec: float = 3.0
    output_ema_tau_sec: float = 2.5


def detect_pulse_train_b2(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    bsr_clean: Optional[np.ndarray],
    cfg: E29BQualityConfig,
) -> Dict[str, np.ndarray]:
    """Detect cyclic ~3.5-6.5s periodic pulses with fixed_20s, short_hold, or early_exit recovery."""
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
        return {"pulse_train": np.zeros(0, dtype=bool), "impulse": np.zeros(0, dtype=bool), "pair_hit": np.zeros(0, dtype=bool)}

    crest = np.where(np.isfinite(std_v) & (std_v > 1e-6), ptp_v / np.maximum(std_v, 1e-6), 0.0)
    imp_normal = (
        (np.isfinite(ad_v) & (ad_v >= cfg.pulse_absdiff_p99_uv))
        | (np.isfinite(kurt_v) & (kurt_v >= cfg.pulse_kurtosis_min))
        | (np.isfinite(ptp_v) & (ptp_v >= cfg.pulse_ptp_min_uv) & (crest >= cfg.pulse_crest_min))
    )
    if bsr_c is not None:
        bsr_act = np.isfinite(bsr_c) & (bsr_c >= cfg.phys_sup_bsr_min) & (hf_v <= 0.20) & (line_v <= 0.20)
        imp_bsr = (np.isfinite(ad_v) & (ad_v >= cfg.pulse_bsr_slew_uv)) | (np.isfinite(ptp_v) & (ptp_v >= cfg.pulse_bsr_ptp_uv))
        impulse = np.where(bsr_act, imp_bsr, imp_normal)
    else:
        impulse = imp_normal

    same_prev = np.r_[False, (caseid[1:] == caseid[:-1]) & (seg[1:] == seg[:-1])]
    onset = impulse & (~(same_prev & np.r_[False, impulse[:-1]]))

    pair_hit = np.zeros(n, dtype=bool)
    for lag in range(int(cfg.pulse_spacing_min_epochs), int(cfg.pulse_spacing_max_epochs) + 1):
        if lag >= n:
            break
        same_lag = (caseid[lag:] == caseid[:-lag]) & (seg[lag:] == seg[:-lag])
        pair_hit[lag:] |= onset[lag:] & onset[:-lag] & same_lag

    starts, ends = compute_segment_boundaries(caseid, seg)
    mode = str(cfg.pulse_recovery_mode)
    if mode == "fixed_20s":
        hold = max(1, int(cfg.pulse_max_hold_epochs))
        diff = np.zeros(n + 1, dtype=np.int32)
        hits = np.flatnonzero(pair_hit)
        if len(hits) == 0:
            return {"pulse_train": np.zeros(n, dtype=bool), "impulse": impulse, "pair_hit": pair_hit}
        seg_end_pos = np.empty(n, dtype=np.int64)
        for s, e in zip(starts, ends):
            seg_end_pos[s:e] = e
        np.add.at(diff, hits, 1)
        np.add.at(diff, np.minimum(hits + hold, seg_end_pos[hits]), -1)
        return {"pulse_train": (np.cumsum(diff[:-1]) > 0) | pair_hit, "impulse": impulse, "pair_hit": pair_hit}

    if mode == "short_hold":
        hold = max(1, int(cfg.pulse_short_hold_epochs))
        diff = np.zeros(n + 1, dtype=np.int32)
        hits = np.flatnonzero(pair_hit)
        if len(hits) == 0:
            return {"pulse_train": np.zeros(n, dtype=bool), "impulse": impulse, "pair_hit": pair_hit}
        seg_end_pos = np.empty(n, dtype=np.int64)
        for s, e in zip(starts, ends):
            seg_end_pos[s:e] = e
        np.add.at(diff, hits, 1)
        np.add.at(diff, np.minimum(hits + hold, seg_end_pos[hits]), -1)
        return {"pulse_train": (np.cumsum(diff[:-1]) > 0) | pair_hit, "impulse": impulse, "pair_hit": pair_hit}

    # "early_exit": retain 20s ceiling while impulses/noise persist, unlock early after N consecutive clean windows
    max_hold = max(1, int(cfg.pulse_max_hold_epochs))
    clean_req = max(1, int(cfg.pulse_early_exit_clean_epochs))
    quiet = (~impulse) & (hf_v < 0.12) & (line_v < 0.10) & (ptp_v < 160.0) & (ad_v < 22.0)

    active = np.zeros(n, dtype=bool)
    ph_l, imp_l, qt_l = pair_hit.tolist(), impulse.tolist(), quiet.tolist()
    for s, e in zip(starts, ends):
        rem = 0
        q_streak = 0
        for i in range(s, e):
            if ph_l[i]:
                rem = max_hold
                q_streak = 0
            elif rem > 0:
                if imp_l[i]:
                    rem = max(rem, min(max_hold, 16))
                    q_streak = 0
                elif qt_l[i]:
                    q_streak += 1
                    rem -= 1
                    if q_streak >= clean_req:
                        rem = 0
                else:
                    q_streak = 0
                    rem -= 1
            active[i] = rem > 0
    return {"pulse_train": active | pair_hit, "impulse": impulse, "pair_hit": pair_hit}


def _to_four_state_equiv(cfg: E29BQualityConfig) -> FourStateSQIConfig:
    return FourStateSQIConfig(
        base_rule=QualityRuleConfig(
            dead_std_min_uv=cfg.dead_std_min_uv,
            flat_noise_std_uv=cfg.flat_noise_std_uv,
            flat_noise_lf_max=cfg.flat_noise_lf_max,
            repeat_frac_max=cfg.repeat_frac_max,
            raw_dc_abs_max_uv=cfg.raw_dc_abs_max_uv,
            ptp_max_uv=cfg.ptp_max_uv,
            absdiff_p99_max_uv=cfg.absdiff_p99_max_uv,
            hf_47_63_hard_max=cfg.hf_47_63_hard_max,
            line50_60_hard_max=cfg.line50_60_hard_max,
            lf_drift_ptp_uv=cfg.lf_drift_ptp_uv,
            lf_drift_frac_max=cfg.lf_drift_frac_max,
            use_dual_corr=False,
            sqi_window_sec=cfg.q_ema_tau_sec,
            gate_enter=cfg.gate_enter,
            gate_exit=cfg.gate_exit,
            warmup_sec=cfg.warmup_sec,
        ),
        pulse_absdiff_p99_uv=cfg.pulse_absdiff_p99_uv,
        pulse_kurtosis_min=cfg.pulse_kurtosis_min,
        pulse_crest_min=cfg.pulse_crest_min,
        pulse_ptp_min_uv=cfg.pulse_ptp_min_uv,
        pulse_bsr_slew_uv=cfg.pulse_bsr_slew_uv,
        pulse_bsr_ptp_uv=cfg.pulse_bsr_ptp_uv,
        phys_sup_bsr_min=cfg.phys_sup_bsr_min,
        phys_sup_std_min_uv=cfg.phys_sup_std_min_uv,
        phys_sup_std_max_uv=cfg.phys_sup_std_max_uv,
        phys_sup_lf_min=cfg.phys_sup_lf_min,
        phys_sup_se_max=cfg.phys_sup_se_max,
        phys_sup_hf_max=cfg.phys_sup_hf_max,
        phys_sup_line_max=cfg.phys_sup_line_max,
        open_lead_white_strict_std_uv=cfg.open_lead_white_strict_std_uv,
    )


def compute_e29b_independent_channel_quality(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    bsr_clean: Optional[np.ndarray],
    phys_sup: np.ndarray,
    cfg: E29BQualityConfig = E29BQualityConfig(),
    *,
    pulse_info: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Evaluate ONE channel strictly from its own waveform features (zero cross-channel leakage)."""
    std_v = np.asarray(feats[f"std_2s_{ch_suffix}"], dtype=np.float64)
    ptp_v = np.asarray(feats[f"ptp_2s_{ch_suffix}"], dtype=np.float64)
    dc_v = np.asarray(feats[f"raw_dc_abs_{ch_suffix}"], dtype=np.float64)
    ad_v = np.asarray(feats[f"absdiff_p99_{ch_suffix}"], dtype=np.float64)
    rep_v = np.asarray(feats[f"repeat_frac_{ch_suffix}"], dtype=np.float64)
    hf_v = np.asarray(feats[f"hf_47_63_frac_{ch_suffix}"], dtype=np.float64)
    line_v = np.asarray(feats[f"line50_60_frac_{ch_suffix}"], dtype=np.float64)
    lf_v = np.asarray(feats[f"lf_05_3_frac_{ch_suffix}"], dtype=np.float64)
    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    seg = np.asarray(feats["seg"], dtype=np.int32)
    seg_t = np.asarray(feats["seg_elapsed_s"], dtype=np.float64)
    ps = np.asarray(phys_sup, dtype=bool)
    n = len(std_v)

    if pulse_info is None:
        pulse_info = detect_pulse_train_b2(feats, ch_suffix, bsr_clean, cfg)
    pulse_train = np.asarray(pulse_info["pulse_train"], dtype=bool)

    same_prev = np.r_[False, (caseid[1:] == caseid[:-1]) & (seg[1:] == seg[:-1])]
    dc_prev = np.r_[dc_v[0] if n else 0.0, dc_v[:-1]]
    dc_step = np.where(same_prev, np.abs(dc_v - dc_prev), 0.0)
    crest = np.where(np.isfinite(std_v) & (std_v > 1e-6), ptp_v / np.maximum(std_v, 1e-6), 0.0)
    rolling_std = causal_sma(std_v, caseid, seg, cfg.sustained_std_win_epochs)

    # Tier 1: True Physical Channel Failure (electrode loss, dead/open lead, ADC freeze, DC saturation)
    open_lead_white = (std_v < cfg.flat_noise_std_uv) & (lf_v < cfg.flat_noise_lf_max) & (~ps)
    is_disconnected = (
        (~np.isfinite(std_v))
        | (std_v < cfg.dead_std_min_uv)
        | open_lead_white
        | (rep_v >= cfg.repeat_frac_max)
        | (dc_v >= cfg.raw_dc_abs_max_uv)
    )

    # Severe continuous uncomputable corruption (non-pulse physical artifact)
    severe_hard_art = (
        (ptp_v >= cfg.ptp_max_uv)
        | (ad_v >= cfg.absdiff_p99_max_uv)
        | (hf_v >= cfg.hf_47_63_hard_max)
        | (line_v >= cfg.line50_60_hard_max)
    )
    drift_bad = (
        (np.isfinite(ptp_v) & (ptp_v >= cfg.ptp_min_for_crest_uv) & (crest >= cfg.crest_ptp_std_max) & (~ps))
        | (np.isfinite(dc_step) & (dc_step >= cfg.dc_step_max_uv))
        | (np.isfinite(rolling_std) & (rolling_std >= cfg.sustained_vhigh_std_uv) & (~ps))
        | ((lf_v >= cfg.lf_drift_frac_max) & (ptp_v >= cfg.lf_drift_ptp_uv) & (~ps))
    )
    acute_art = (
        (ptp_v >= cfg.acute_ptp_uv)
        | (ad_v >= cfg.acute_absdiff_p99_uv)
        | (hf_v >= cfg.acute_hf_max)
        | (line_v >= cfg.line50_60_hard_max)
    )

    hard_unusable = (
        is_disconnected
        | severe_hard_art
        | (drift_bad if cfg.drift_switches_outage else False)
        | (pulse_train if cfg.transient_switches_outage else False)
    )
    is_transient = (~is_disconnected) & (~severe_hard_art) & (pulse_train | drift_bad | acute_art)

    # Tier 2: Pure physical artifact penalty (ZERO lf_low, spec_ent, kurtosis, or cross-corr)
    p_amp = np.where(ps, 0.0, _downward_penalty(std_v, 4.5, cfg.flat_noise_std_uv, 40.0))
    p_dc = _linear_penalty(dc_v, *cfg.dc_abs_ramp)
    p_rep = _linear_penalty(rep_v, *cfg.repeat_ramp)
    p_hf = _linear_penalty(hf_v, *cfg.hf_ramp)
    p_line = _linear_penalty(line_v, *cfg.line_ramp)
    p_spike = _linear_penalty(ad_v, *cfg.spike_ramp)
    p_ptp = _linear_penalty(ptp_v, *cfg.ptp_ramp)
    p_dcs = _linear_penalty(dc_step, *cfg.dc_step_ramp)
    p_pulse = np.where(pulse_train & (~is_disconnected), cfg.pulse_quality_penalty, 0.0)

    phys_pen = p_amp + p_dc + p_rep + p_hf + p_line + p_spike + p_ptp + p_dcs + p_pulse
    q_inst = np.where(hard_unusable, 0.0, np.clip(100.0 - phys_pen, 0.0, 100.0))

    # Tier 3: Causal smoothing with fast verified clean-streak recovery out of hangover
    alpha = 0.5 / (float(cfg.q_ema_tau_sec) + 0.5)
    starts, ends = compute_segment_boundaries(caseid, seg)
    q_smooth = np.empty(n, dtype=np.float64)
    ch_valid = np.zeros(n, dtype=bool)
    ch_state = np.full(n, CH_STATE_FAILED, dtype=np.int8)
    clean_streak_arr = np.zeros(n, dtype=np.int32)

    hu_l = hard_unusable.tolist()
    disc_l = is_disconnected.tolist()
    tr_l = is_transient.tolist()
    qi_l = q_inst.tolist()
    t_l = seg_t.tolist()
    warm = float(cfg.warmup_sec)
    hi = float(cfg.gate_enter)
    lo = float(cfg.gate_exit)
    k_rec = max(1, int(cfg.clean_recover_epochs))
    rec_floor = float(cfg.clean_recover_q_floor)

    for s, e in zip(starts, ends):
        ema_v = float(qi_l[s])
        on = False
        c_streak = 0
        for i in range(s, e):
            qi = float(qi_l[i])
            if disc_l[i] or hu_l[i] or (not np.isfinite(qi)):
                ema_v = ema_v + alpha * (0.0 - ema_v)
                c_streak = 0
                on = False
                st = CH_STATE_FAILED if (disc_l[i] or not tr_l[i]) else CH_STATE_TRANSIENT
            else:
                if (not tr_l[i]) and (qi >= rec_floor):
                    c_streak += 1
                else:
                    c_streak = 0
                # Fast exit from post-artifact EMA lag once K clean consecutive windows confirm recovery
                if (not on) and (c_streak >= k_rec) and (ema_v < qi):
                    ema_v = qi
                else:
                    ema_v = ema_v + alpha * (qi - ema_v)

                if t_l[i] < warm:
                    on = False
                elif on:
                    if ema_v < lo:
                        on = False
                else:
                    if ema_v >= hi or (c_streak >= k_rec and qi >= hi):
                        on = True

                if on:
                    st = CH_STATE_TRANSIENT if tr_l[i] else CH_STATE_NORMAL
                else:
                    st = CH_STATE_TRANSIENT if (tr_l[i] or c_streak > 0 or ema_v >= 40.0) else CH_STATE_FAILED

            q_smooth[i] = 0.0 if hu_l[i] else max(0.0, min(100.0, ema_v))
            ch_valid[i] = on
            ch_state[i] = st
            clean_streak_arr[i] = c_streak

    return {
        "q": q_smooth,
        "q_inst": q_inst,
        "valid": ch_valid,
        "channel_state": ch_state,
        "is_disconnected": is_disconnected,
        "severe_hard_art": severe_hard_art,
        "drift_bad": drift_bad,
        "acute_art": acute_art,
        "pulse_train": pulse_train,
        "hard_unusable": hard_unusable,
        "is_transient": is_transient,
        "clean_streak": clean_streak_arr,
        "dc_step": dc_step,
        "crest": crest,
        "penalties": {
            "p_hf": p_hf,
            "p_line": p_line,
            "p_spike": p_spike,
            "p_ptp": p_ptp,
            "p_dc_step": p_dcs,
            "p_pulse": p_pulse,
            "p_total_phys": phys_pen,
        },
    }


def compute_e29b_sqi_system(
    feats: Dict[str, np.ndarray],
    bsr_ch1: Optional[np.ndarray] = None,
    bsr_ch2: Optional[np.ndarray] = None,
    cfg: E29BQualityConfig = E29BQualityConfig(),
) -> Dict[str, Any]:
    """Run B1+B2 independent dual-channel quality evaluation and 4-state global SQI FSM."""
    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    seg = np.asarray(feats["seg"], dtype=np.int32)
    seg_t = np.asarray(feats["seg_elapsed_s"], dtype=np.float64)
    n = len(caseid)
    b1 = feats.get("openbsr_ch1") if bsr_ch1 is None else bsr_ch1
    b2 = feats.get("openbsr_ch2") if bsr_ch2 is None else bsr_ch2

    p1 = detect_pulse_train_b2(feats, "ch1", b1, cfg)
    p2 = detect_pulse_train_b2(feats, "ch2", b2, cfg)
    ps_cfg = _to_four_state_equiv(cfg)
    phys_sup = compute_physiological_suppression_flag(
        feats, b1, b2, p1["pulse_train"], p2["pulse_train"], ps_cfg
    )

    q1_res = compute_e29b_independent_channel_quality(feats, "ch1", b1, phys_sup, cfg, pulse_info=p1)
    q2_res = compute_e29b_independent_channel_quality(feats, "ch2", b2, phys_sup, cfg, pulse_info=p2)

    v1 = q1_res["valid"]
    v2 = q2_res["valid"]
    cvm = v1.astype(np.uint8) + (2 * v2.astype(np.uint8))

    sqi_state = np.full(n, SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS, dtype=np.int8)
    is_held = np.zeros(n, dtype=bool)
    max_hold_ep = max(0, int(round(cfg.max_hold_sec * 2.0)))
    off_persist_ep = max(max_hold_ep, int(round(cfg.off_persist_sec * 2.0)))
    both_disc = q1_res["is_disconnected"] & q2_res["is_disconnected"]
    both_trans = q1_res["is_transient"] | q2_res["is_transient"]
    warm_ok = seg_t >= float(cfg.warmup_sec)

    starts, ends = compute_segment_boundaries(caseid, seg)
    m_l, bd_l, bt_l, wk_l = cvm.tolist(), both_disc.tolist(), both_trans.tolist(), warm_ok.tolist()
    for s, e in zip(starts, ends):
        ever_valid = False
        outage_ep = 0
        for i in range(s, e):
            if m_l[i] > 0:
                ever_valid = True
                outage_ep = 0
                sqi_state[i] = SQI_STATE_VALID_GOOD
            elif not wk_l[i]:
                outage_ep = 0
                sqi_state[i] = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS
            else:
                outage_ep += 1
                if bd_l[i]:
                    sqi_state[i] = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS
                elif ever_valid and (outage_ep <= max_hold_ep):
                    sqi_state[i] = SQI_STATE_UNKNOWN_HOLD
                    is_held[i] = True
                elif (bt_l[i] or ever_valid) and (outage_ep <= off_persist_ep):
                    sqi_state[i] = SQI_STATE_TRANSIENT_ARTIFACT
                else:
                    sqi_state[i] = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS

    return {
        "sqi_state": sqi_state,
        "channel_valid_mask": cvm,
        "ch1_valid": v1,
        "ch2_valid": v2,
        "ch1_state": q1_res["channel_state"],
        "ch2_state": q2_res["channel_state"],
        "physiological_suppression": phys_sup,
        "is_held_output": is_held,
        "sqi_ch1": q1_res["q"],
        "sqi_ch2": q2_res["q"],
        "q_inst_ch1": q1_res["q_inst"],
        "q_inst_ch2": q2_res["q_inst"],
        "ch1_signals": q1_res,
        "ch2_signals": q2_res,
    }


def compute_e29b_dual_consistency(
    feats: Dict[str, np.ndarray],
    c1_1: np.ndarray,
    c2_1: np.ndarray,
    c1_2: np.ndarray,
    c2_2: np.ndarray,
    y1_smooth: np.ndarray,
    y2_smooth: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute separate inter-channel spectral & index agreement metrics (never mutates Q1/Q2)."""
    n = len(c1_1)
    p47_1 = _feat_or_default(feats, "pow_47_63_db_ch1", n, -15.0)
    p47_2 = _feat_or_default(feats, "pow_47_63_db_ch2", n, -15.0)
    corr12 = _feat_or_default(feats, "ch1_ch2_corr_2s", n, 0.5)

    c1_1s, c1_2s = np.nan_to_num(c1_1, nan=-22.0), np.nan_to_num(c1_2, nan=-22.0)
    c2_1s, c2_2s = np.nan_to_num(c2_1, nan=-28.0), np.nan_to_num(c2_2, nan=-28.0)
    y1_s, y2_s = np.nan_to_num(y1_smooth, nan=50.0), np.nan_to_num(y2_smooth, nan=50.0)

    return {
        "dc1": c1_1s - c1_2s,
        "dc2": c2_1s - c2_2s,
        "dp47": p47_1 - p47_2,
        "p47_1": p47_1,
        "p47_2": p47_2,
        "c2_2": c2_2s,
        "dy": y1_s - y2_s,
        "corr12": corr12,
    }


def run_e29b_decision(
    feats: Dict[str, np.ndarray],
    m1_raw: np.ndarray,
    m2_raw: np.ndarray,
    gw1: np.ndarray,
    c1_1: np.ndarray,
    c2_1: np.ndarray,
    c1_2: np.ndarray,
    c2_2: np.ndarray,
    sqi_sys: Dict[str, Any],
    cfg: E29BDecisionConfig = E29BDecisionConfig(),
) -> Dict[str, Any]:
    """Select EEG1 / EEG2 or conditionally fuse from B1+B2 independent channel assessments."""
    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    seg = np.asarray(feats["seg"], dtype=np.int32)
    r1 = np.asarray(m1_raw, dtype=np.float64)
    r2 = np.asarray(m2_raw, dtype=np.float64)
    gw1_s = np.nan_to_num(np.asarray(gw1, dtype=np.float64), nan=1.0)
    f1, f2 = np.isfinite(r1), np.isfinite(r2)
    n = len(r1)

    y1_self = causal_ema(r1, caseid, seg, tau_sec=float(cfg.output_ema_tau_sec))
    y2_self = causal_ema(r2, caseid, seg, tau_sec=float(cfg.output_ema_tau_sec))
    compat = compute_e29b_dual_consistency(feats, c1_1, c2_1, c1_2, c2_2, y1_self, y2_self)

    v1 = np.asarray(sqi_sys["ch1_valid"], dtype=bool)
    v2 = np.asarray(sqi_sys["ch2_valid"], dtype=bool)
    q1 = np.asarray(sqi_sys["sqi_ch1"], dtype=np.float64)
    q2 = np.asarray(sqi_sys["sqi_ch2"], dtype=np.float64)
    st1 = np.asarray(sqi_sys["ch1_state"], dtype=np.int8)
    s1 = sqi_sys["ch1_signals"]
    std2 = _feat_or_default(feats, "std_2s_ch2", n, 0.0)

    y1_s = np.nan_to_num(y1_self, nan=50.0)
    y2_s = np.nan_to_num(y2_self, nan=50.0)
    both_awake = (y1_s >= cfg.hf_rescue_awake_cap) & (
        True if cfg.hf_rescue_awake_y2_min <= 0.0 else (y2_s >= cfg.hf_rescue_awake_y2_min)
    )
    not_both_awake = ~both_awake

    # Hysteretic soft-switch decision when Ch1 has sustained quality drop and Ch2 is clean
    soft_pref_ch2 = np.zeros(n, dtype=bool)
    if cfg.enable_soft_switch:
        starts, ends = compute_segment_boundaries(caseid, seg)
        v1_l, v2_l, f2_l = v1.tolist(), v2.tolist(), f2.tolist()
        q1_l, q2_l, y1_l, y2_l = q1.tolist(), q2.tolist(), y1_s.tolist(), y2_s.tolist()
        y2_aw_min = float(cfg.hf_rescue_awake_y2_min)
        for s, e in zip(starts, ends):
            cur2 = False
            streak = 0
            for i in range(s, e):
                if (not v1_l[i]) and v2_l[i] and f2_l[i]:
                    cur2 = True
                    streak = 0
                elif not (v2_l[i] and f2_l[i]):
                    cur2 = False
                    streak = 0
                elif not cur2:
                    soft_awake = (y1_l[i] > cfg.soft_switch_y1_cap) and ((y2_aw_min <= 0.0) or (y2_l[i] >= y2_aw_min))
                    want = (
                        (q1_l[i] <= cfg.soft_switch_q1_max)
                        and (q2_l[i] >= cfg.soft_switch_q2_min)
                        and ((q2_l[i] - q1_l[i]) >= cfg.soft_switch_margin)
                        and (not soft_awake)
                    )
                    streak = streak + 1 if want else 0
                    if streak >= int(cfg.soft_switch_dwell_enter):
                        cur2 = True
                        streak = 0
                else:
                    back = v1_l[i] and ((q1_l[i] >= cfg.soft_switch_q1_return) or (q1_l[i] >= q2_l[i] - 5.0))
                    streak = streak + 1 if back else 0
                    if streak >= int(cfg.soft_switch_dwell_exit):
                        cur2 = False
                        streak = 0
                soft_pref_ch2[i] = cur2

    # Base discrete selection decision (shared foundation of M2 and M3)
    w2 = np.zeros(n, dtype=np.float64)
    only2 = (~v1) & v2 & f2
    only1 = v1 & (~v2) & f1
    both_ok = v1 & v2 & f1 & f2

    # When Ch1 failed/unusable and Ch2 valid -> switch cleanly to Ch2; soft_pref_ch2 -> switch to Ch2
    use_ch2_hard = only2 | (both_ok & soft_pref_ch2)
    w2 = np.where(use_ch2_hard, 1.0, 0.0)

    pos_rescue_mask = np.zeros(n, dtype=bool)
    if cfg.mode == "M3_CondFusion":
        ch1_calm = (st1 == CH_STATE_NORMAL) & (~s1["is_transient"]) & (q1 >= 80.0)
        ch2_calm = (np.asarray(sqi_sys["ch2_state"], dtype=np.int8) == CH_STATE_NORMAL) & (q2 >= 80.0)
        pair_close = (
            (np.abs(compat["dc2"]) <= cfg.max_clean_dc2_diff_db)
            & (np.abs(compat["dy"]) <= cfg.max_clean_dy_diff)
            & (compat["corr12"] >= cfg.min_clean_corr12)
        )
        neg_clamp = (
            ((compat["dc2"] <= cfg.neg_clamp_dc2_max) & (compat["dc1"] <= cfg.neg_clamp_dc1_max))
            if cfg.enable_neg_ch2_clamp
            else np.zeros(n, dtype=bool)
        )
        # B4 light-anesthesia preservation strictly using EEG1's own smooth Y1 (never BIS!)
        light_ramp = np.clip((y1_s - cfg.light_y1_ramp_lo) / max(cfg.light_y1_ramp_hi - cfg.light_y1_ramp_lo, 1e-6), 0.0, 1.0)
        light_prot = np.maximum(light_ramp, np.where(ch1_calm & (gw1_s <= cfg.light_gw1_thresh), 1.0, 0.0))

        # 1) Conditional consensus fusion in maintenance/deep anesthesia
        if cfg.clean_require_pair_close:
            clean_elig = both_ok & (~use_ch2_hard) & ch1_calm & ch2_calm & pair_close & (~neg_clamp)
            w2_clean = np.where(clean_elig, cfg.clean_blend_w2 * (1.0 - light_prot), 0.0)
        else:
            ch2_ok_blend = (np.asarray(sqi_sys["ch2_state"], dtype=np.int8) == CH_STATE_NORMAL) & (q2 >= 75.0)
            q_ratio = np.clip(q2 / np.maximum(q1 + q2, 1.0), 0.35, 0.70) * 2.0
            clean_elig = both_ok & (~use_ch2_hard) & (st1 != CH_STATE_FAILED) & ch2_ok_blend & (~neg_clamp)
            w2_clean = np.where(clean_elig, np.clip(cfg.clean_blend_w2 * q_ratio, 0.0, 0.65) * (1.0 - light_prot), 0.0)
        w2 = np.maximum(w2, w2_clean)

        # 2) Temporary transient disturbance & quality-asymmetry offload (when Ch2 is clean & higher quality)
        ch2_ready = both_ok & (q2 >= 75.0) & (std2 >= cfg.hf_rescue_std2_min) & (~neg_clamp)
        if cfg.transient_w2_weight > 0.0:
            is_trans_only = (st1 == CH_STATE_TRANSIENT) & (~use_ch2_hard) & ch2_ready & not_both_awake
            w2 = np.where(is_trans_only, np.maximum(w2, cfg.transient_w2_weight), w2)
        if cfg.qual_asym_max_w2 > 0.0:
            q_diff = q2 - q1
            asym_ok = both_ok & (~use_ch2_hard) & (q2 >= 80.0) & (q_diff >= cfg.qual_asym_qdiff_min) & (y1_s < cfg.qual_asym_y1_cap) & (~neg_clamp)
            asym_frac = np.clip((q_diff - cfg.qual_asym_qdiff_min) / 25.0, 0.0, 1.0)
            w2 = np.where(asym_ok, np.maximum(w2, cfg.qual_asym_max_w2 * asym_frac), w2)

        # 3) B4 conservative HF-disturbance rescue requiring converging multi-evidence + verified healthy Ch2
        if cfg.enable_hf_rescue:
            ev_dc2 = (compat["dc2"] >= cfg.hf_rescue_dc2_min).astype(np.int8)
            ev_dc1 = (compat["dc1"] >= cfg.hf_rescue_dc1_min).astype(np.int8)
            ev_dp47 = (compat["dp47"] >= cfg.hf_rescue_dp47_min).astype(np.int8)
            ev_p47 = (compat["p47_1"] >= cfg.hf_rescue_p47_1_min).astype(np.int8)
            ev_q1 = (q1 < cfg.hf_rescue_q1_max).astype(np.int8)
            ev_count = ev_dc2 + ev_dc1 + ev_dp47 + ev_p47 + ev_q1
            req_ev = int(cfg.hf_rescue_min_evidence) + np.where(
                y1_s >= cfg.hf_rescue_light_thresh, int(cfg.hf_rescue_light_extra_ev), 0
            )
            ch2_hf_healthy = (
                both_ok
                & not_both_awake
                & (q2 >= cfg.hf_rescue_q2_min)
                & (compat["c2_2"] >= cfg.hf_rescue_c2_2_floor)
                & (std2 >= cfg.hf_rescue_std2_min)
                & (np.asarray(sqi_sys["ch2_signals"]["is_transient"], dtype=bool) == False)
            )
            pos_rescue_mask = ch2_hf_healthy & (ev_count >= req_ev)
            if cfg.enable_mag_hf_scale:
                mag_sev = (
                    0.45
                    + 0.30 * np.clip((compat["dc2"] - cfg.hf_rescue_dc2_min) / 3.0, 0.0, 1.0)
                    + 0.15 * np.clip((compat["dp47"] - cfg.hf_rescue_dp47_min) / 5.0, 0.0, 1.0)
                    + 0.10 * np.clip((ev_count - int(cfg.hf_rescue_min_evidence)) / 2.0, 0.0, 1.0)
                )
                sev = np.clip(mag_sev, 0.45, 1.0)
            else:
                sev = np.clip((ev_count - int(cfg.hf_rescue_min_evidence) + 1) / 3.0, 0.35, 1.0)
            w2_hf = np.minimum(cfg.hf_rescue_max_weight * sev, np.where(y1_s >= cfg.hf_rescue_light_thresh, cfg.hf_rescue_light_w2_cap, 1.0))
            w2 = np.where(pos_rescue_mask, np.maximum(w2, w2_hf), w2)

    # Hard single-channel & finite safeguards
    w2 = np.where(only1, 0.0, np.where(only2, 1.0, w2))
    w2 = np.where(~f2, 0.0, np.where(~f1, 1.0, w2))

    w2_smooth = np.clip(causal_ema(w2, caseid, seg, tau_sec=float(cfg.crossfade_tau_sec)), 0.0, 1.0)
    raw_blend = np.where(f1 & f2, (1.0 - w2_smooth) * r1 + w2_smooth * r2, np.where(f1, r1, np.where(f2, r2, np.nan)))
    bis_final = causal_ema(raw_blend, caseid, seg, tau_sec=float(cfg.output_ema_tau_sec))
    held = apply_bounded_hold(bis_final, sqi_sys["sqi_state"], caseid, seg)
    active_ch, switch_events = _compute_switch_events_and_active(w2_smooth, f1, f2, caseid, seg)

    return {
        "bis_final": bis_final,
        "bis_realtime": held["bis_realtime"],
        "bis_with_hold": held["bis_with_hold"],
        "w2": w2_smooth,
        "w2_target": w2,
        "active_channel": active_ch,
        "switch_events": switch_events,
        "soft_pref_ch2": soft_pref_ch2,
        "pos_rescue_mask": pos_rescue_mask,
        "y1_self": y1_self,
        "y2_self": y2_self,
        "compat": compat,
    }


def infer_e29b_from_v2_outputs(
    feats: Dict[str, Any],
    v2_out: Dict[str, Any],
    locked_v2_cfg: Dict[str, Any],
    e28_cfg: E28Config,
    q_cfg: E29BQualityConfig = E29BQualityConfig(),
    d_cfg: E29BDecisionConfig = E29BDecisionConfig(),
) -> Dict[str, Any]:
    """Run E29-B independent quality + 3-state FSM + selection/fusion on E28 Y1/Y2 features."""
    intern = v2_out["internals"]
    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    seg = np.asarray(feats["seg"], dtype=np.int32)
    c1_1, c2_1, c3_1 = intern["c1_1"], intern["c2_1"], intern["c3_1"]
    c1_2, c2_2, c3_2 = intern["c1_2"], intern["c2_2_in"], intern["c3_2"]
    bsr_1, bsr_2 = v2_out["bsr_e24_ch1"], v2_out["bsr_e24_ch2"]
    p47_1 = feats["pow_47_63_db_ch1"]
    p47_2 = feats["pow_47_63_db_ch2"]

    ec = e28_cfg.build_e14_constants(locked_v2_cfg)
    r1 = compute_e28_mixer(c1_1, c2_1, c3_1, bsr_1, p47_1, ec, e28_cfg.sed_zone_emg, enable_sed_zone_emg=True)
    r2 = compute_e28_mixer(c1_2, c2_2, c3_2, bsr_2, p47_2, ec, e28_cfg.sed_zone_emg, enable_sed_zone_emg=True)

    sqi_sys = compute_e29b_sqi_system(feats, bsr_ch1=v2_out["f1"]["bsr_clean"], bsr_ch2=v2_out["f2"]["bsr_clean"], cfg=q_cfg)
    dec = run_e29b_decision(
        feats=feats,
        m1_raw=r1["final"],
        m2_raw=r2["final"],
        gw1=r1["general_weight"],
        c1_1=c1_1,
        c2_1=c2_1,
        c1_2=c1_2,
        c2_2=c2_2,
        sqi_sys=sqi_sys,
        cfg=d_cfg,
    )
    return {
        **dec,
        **sqi_sys,
        "m1_raw": r1["final"],
        "m2_raw": r2["final"],
        "gw1": r1["general_weight"],
        "gw2": r2["general_weight"],
    }


def infer_e29b_from_eeg_dict(
    feats: Dict[str, Any],
    locked_v2_cfg: Dict[str, Any],
    e28_cfg: E28Config,
    q_cfg: E29BQualityConfig = E29BQualityConfig(),
    d_cfg: E29BDecisionConfig = E29BDecisionConfig(),
) -> Dict[str, Any]:
    """End-to-end strictly EEG-only E29-B inference from extracted EEG feature dict."""
    from .inference_pipeline import infer_v2_from_eeg_dict

    v2_out = infer_v2_from_eeg_dict(feats, locked_v2_cfg, return_internals=True)
    return infer_e29b_from_v2_outputs(feats, v2_out, locked_v2_cfg, e28_cfg, q_cfg, d_cfg)


@dataclass
class E29BConfig:
    """Complete frozen E29-B independent quality + 3-state FSM + decision configuration."""

    quality: E29BQualityConfig = field(default_factory=E29BQualityConfig)
    decision: E29BDecisionConfig = field(default_factory=E29BDecisionConfig)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "E29BConfig":
        """Load E29BConfig from a parsed ``e29b_config.json`` mapping."""
        q_raw = raw.get("quality", {})
        q_kwargs: Dict[str, Any] = {}
        for k, v in q_raw.items():
            if k in E29BQualityConfig.__dataclass_fields__:
                q_kwargs[k] = tuple(float(x) for x in v) if isinstance(v, list) else v
        d_raw = raw.get("decision", {})
        d_kwargs = {k: v for k, v in d_raw.items() if k in E29BDecisionConfig.__dataclass_fields__}
        return cls(
            quality=E29BQualityConfig(**q_kwargs),
            decision=E29BDecisionConfig(**d_kwargs),
            metadata=dict(raw.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, path: Path = DEFAULT_E29B_CONFIG_PATH) -> "E29BConfig":
        """Load frozen E29BConfig from disk."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a JSON-friendly dictionary."""
        q_d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self.quality).items()}
        return {
            "quality": q_d,
            "decision": asdict(self.decision),
            "metadata": dict(self.metadata),
        }

    def save_json(self, path: Path = DEFAULT_E29B_CONFIG_PATH) -> Path:
        """Write configuration JSON to disk cleanly."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out_p


def infer_e29b_from_vital_file(
    vf,
    locked_v2_cfg: Dict[str, Any],
    e28_cfg: Optional[E28Config] = None,
    e29b_cfg: Optional[E29BConfig] = None,
    *,
    case_id: int = 0,
) -> Dict[str, Any]:
    """Run end-to-end E29-B inference from an opened VitalFile (reads ONLY EEG1_WAV and EEG2_WAV)."""
    from .inference_pipeline import extract_eeg_only_feature_dict

    e28_c = e28_cfg or E28Config.from_json()
    b_c = e29b_cfg or E29BConfig()
    trk_e1 = vf.find_track("BIS/EEG1_WAV")
    trk_e2 = vf.find_track("BIS/EEG2_WAV")
    macro_gap_s = float(locked_v2_cfg["ingest"]["macro_gap_s"])
    d = extract_eeg_only_feature_dict(trk_e1, trk_e2, float(vf.dtstart), case_id=case_id, macro_gap_s=macro_gap_s)
    out = infer_e29b_from_eeg_dict(d, locked_v2_cfg, e28_c, b_c.quality, b_c.decision)
    out["features"] = d
    return out
