"""E30-B strictly single-channel independent SQI variants and 3-state physical audit engine.

Design invariants (enforced unconditionally across all B0..B5 variants):
1. Strict physical single-channel isolation: accepts ONLY features from ONE channel
   (`ch_suffix`), NEVER accesses `corr12`, the opposite channel, or commercial tracks.
2. Symmetrical parameterization: exact identical logic & thresholds apply to EEG1 and EEG2.
3. Frozen BIS core: does NOT modify OpenBSR, `compute_e28_mixer`, `causal_ema`, or hold.
4. Clear 3-state separation:
   - `CH_STATE_NORMAL (0)`: clean EEG (incl. shallow [60-100]) & genuine physiological BSR.
   - `CH_STATE_TRANSIENT (1)`: reversible pulses, drift/motion, moderate EMG/HF/line (NOT FAILED).
   - `CH_STATE_FAILED (2)`: hard physical failure (disconnect, open-lead noise, flatline,
     digital freeze, extreme saturation/HF/line). Channel forbidden (`sqi=0`, `valid=False`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Optional, Tuple

import numpy as np

from bis_reconstruction.core.artifact_quality import (
    FourStateSQIConfig,
    SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS,
    SQI_STATE_TRANSIENT_ARTIFACT,
    SQI_STATE_UNKNOWN_HOLD,
    SQI_STATE_VALID_GOOD,
    _compute_channel_suppression_mask,
    _downward_penalty,
    _linear_penalty,
)
from bis_reconstruction.core.e29b_decision import (
    CH_STATE_FAILED,
    CH_STATE_NORMAL,
    CH_STATE_TRANSIENT,
    E29BDecisionConfig,
    E29BQualityConfig,
    _to_four_state_equiv,
    causal_sma,
    compute_e29b_independent_channel_quality,
    compute_segment_boundaries,
    detect_pulse_train_b2,
)


VARIANT_NAMES = (
    "B0_Baseline_E29B",
    "B1_NoHFSoft",
    "B2_NoDriftHardDrop",
    "B3_NoPulseSoft",
    "B4_ShallowProtect",
    "B5_Proposed_E30B",
)


@dataclass(frozen=True)
class E30BSQIConfig:
    """Self-contained parameters for E30-B Proposed 3-state independent SQI (`B5`)."""

    variant_name: str = "B5_Proposed_E30B"

    # Tier 1a: Hard disconnect / open-lead / freeze / rail saturation -> FAILED (2)
    dead_std_min_uv: float = 0.45
    open_lead_std_uv: float = 1.9
    open_lead_lf_max: float = 0.25
    open_lead_se_min: float = 0.82
    open_lead_line_min: float = 0.28
    open_lead_hf_min: float = 0.28
    repeat_frac_hard_max: float = 0.35
    raw_dc_abs_hard_max_uv: float = 2500.0

    # Tier 1b: Severe continuous hardware/electrocautery corruption -> FAILED (2)
    ptp_hard_max_uv: float = 600.0
    absdiff_p99_hard_max_uv: float = 120.0
    hf_47_63_hard_max: float = 0.30
    line50_60_hard_max: float = 0.26
    dc_step_hard_max_uv: float = 220.0

    # Physiological burst suppression (BSR) mask: NEVER exempt open-lead white noise!
    phys_sup_bsr_min: float = 5.0
    phys_sup_std_min_uv: float = 0.50
    phys_sup_std_max_uv: float = 5.0
    phys_sup_lf_min: float = 0.30
    phys_sup_se_max: float = 0.78
    phys_sup_hf_max: float = 0.20
    phys_sup_line_max: float = 0.20
    phys_sup_ptp_max_uv: float = 220.0
    phys_sup_ad_max_uv: float = 42.0

    # Tier 2: Reversible transient triggers -> TRANSIENT (1) (NOT FAILED, NOT q_inst=0!)
    pulse_absdiff_p99_uv: float = 34.0
    pulse_kurtosis_min: float = 14.0
    pulse_crest_min: float = 10.0
    pulse_ptp_min_uv: float = 120.0
    pulse_bsr_slew_uv: float = 48.0
    pulse_bsr_ptp_uv: float = 240.0
    pulse_spacing_min_epochs: int = 2
    pulse_spacing_max_epochs: int = 16
    pulse_max_hold_epochs: int = 12       # 6.0 s safety ceiling
    pulse_early_exit_clean_epochs: int = 4  # 2.0 s quiet verification
    pulse_quiet_ptp_max_uv: float = 190.0
    pulse_quiet_ad_max_uv: float = 28.0
    pulse_quiet_hf_max: float = 0.14
    pulse_quiet_line_max: float = 0.12

    lf_drift_frac_max: float = 0.92
    lf_drift_ptp_uv: float = 175.0
    crest_ptp_std_max: float = 14.5
    ptp_min_for_crest_uv: float = 160.0
    dc_step_trans_uv: float = 78.0
    sustained_vhigh_std_uv: float = 95.0
    sustained_std_win_epochs: int = 12
    hf_trans_min: float = 0.14
    line_trans_min: float = 0.12
    acute_ptp_uv: float = 280.0
    acute_absdiff_p99_uv: float = 50.0

    # Tier 3: Smooth physiological non-overlapping soft penalty ramps (q_inst in [0, 100])
    hf_ramp: Tuple[float, float, float] = (0.055, 0.24, 42.0)
    line_ramp: Tuple[float, float, float] = (0.05, 0.25, 38.0)
    spike_ramp: Tuple[float, float, float] = (30.0, 90.0, 34.0)
    ptp_ramp: Tuple[float, float, float] = (210.0, 520.0, 34.0)
    dc_step_ramp: Tuple[float, float, float] = (40.0, 100.0, 32.0)
    kurt_ramp: Tuple[float, float, float] = (11.5, 26.0, 20.0)
    repeat_ramp: Tuple[float, float, float] = (0.08, 0.35, 45.0)
    dc_abs_ramp: Tuple[float, float, float] = (1200.0, 2500.0, 30.0)
    pulse_soft_penalty: float = 28.0
    drift_soft_penalty: float = 36.0

    # Tier 4: Asymmetric causal smoothing + quiet-verified recovery
    q_ema_tau_down_sec: float = 2.0
    q_ema_tau_up_sec: float = 2.5
    warmup_sec: float = 15.0
    gate_enter: float = 70.0
    gate_exit: float = 58.0
    clean_recover_epochs: int = 4     # 2.0 s consecutive verified clean before fast re-enable
    clean_recover_q_floor: float = 75.0
    transient_switches_outage: bool = False
    drift_switches_outage: bool = False


def make_b0_to_b4_quality_cfg(variant_name: str, base_cfg: Optional[E29BQualityConfig] = None) -> E29BQualityConfig:
    """Build exact single-factor ablation `E29BQualityConfig` for B0..B4."""
    q0 = base_cfg if base_cfg is not None else E29BDecisionConfig.from_json().quality
    if variant_name == "B0_Baseline_E29B":
        return q0
    if variant_name == "B1_NoHFSoft":
        return replace(q0, hf_ramp=(1.0, 1.0, 0.0))
    if variant_name == "B2_NoDriftHardDrop":
        return replace(q0, drift_switches_outage=False)
    if variant_name == "B3_NoPulseSoft":
        return replace(
            q0,
            pulse_quality_penalty=0.0,
            pulse_recovery_mode="early_exit",
            pulse_early_exit_clean_epochs=2,
            pulse_short_hold_epochs=2,
            pulse_max_hold_epochs=6,
        )
    if variant_name == "B4_ShallowProtect":
        return replace(
            q0,
            pulse_absdiff_p99_uv=34.0,
            pulse_kurtosis_min=14.0,
            pulse_ptp_min_uv=120.0,
            lf_drift_frac_max=0.94,
            lf_drift_ptp_uv=220.0,
            dc_step_max_uv=100.0,
            sustained_vhigh_std_uv=95.0,
            spike_ramp=(30.0, 90.0, 35.0),
            ptp_ramp=(210.0, 500.0, 35.0),
            dc_step_ramp=(48.0, 115.0, 25.0),
        )
    raise ValueError(f"Unknown E29-B ablation variant: {variant_name!r}")


def _compute_bsr_phys_sup_mask_e30b(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    bsr_clean: np.ndarray,
    pulse_active: np.ndarray,
    cfg: E30BSQIConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute physical cortical suppression mask while NEVER exempting open-lead white noise."""
    std_v = np.asarray(feats[f"std_2s_{ch_suffix}"], dtype=np.float64)
    ptp_v = np.asarray(feats[f"ptp_2s_{ch_suffix}"], dtype=np.float64)
    dc_v = np.asarray(feats[f"raw_dc_abs_{ch_suffix}"], dtype=np.float64)
    ad_v = np.asarray(feats[f"absdiff_p99_{ch_suffix}"], dtype=np.float64)
    rep_v = np.asarray(feats[f"repeat_frac_{ch_suffix}"], dtype=np.float64)
    hf_v = np.asarray(feats[f"hf_47_63_frac_{ch_suffix}"], dtype=np.float64)
    line_v = np.asarray(feats[f"line50_60_frac_{ch_suffix}"], dtype=np.float64)
    lf_v = np.asarray(feats[f"lf_05_3_frac_{ch_suffix}"], dtype=np.float64)
    se_v = np.asarray(feats[f"spec_ent_05_47_{ch_suffix}"], dtype=np.float64)

    # CRITICAL FIX vs B0: Unconditionally detect open-lead white/hum noise regardless of lingering bsr_clean!
    # True cortical BSR always exhibits steep 1/f slow delta energy (LF >= 0.40) when RMS drops < 1.9 uV;
    # broadband white noise (flat PSD: lf < 0.28 or se > 0.78) or open 50/60 Hz hum is physically disconnected.
    is_open_white = (
        (np.isfinite(std_v) & (std_v < cfg.dead_std_min_uv))
        | (
            np.isfinite(std_v)
            & (std_v < cfg.open_lead_std_uv)
            & (
                (lf_v < cfg.open_lead_lf_max)
                | (se_v > cfg.open_lead_se_min)
                | (line_v >= cfg.open_lead_line_min)
                | (hf_v >= cfg.open_lead_hf_min)
            )
        )
    )

    bsr_active = (
        np.isfinite(bsr_clean)
        & (bsr_clean >= cfg.phys_sup_bsr_min)
        & (hf_v <= cfg.phys_sup_hf_max)
        & (line_v <= cfg.phys_sup_line_max)
    )
    not_corrupt = (
        np.isfinite(std_v)
        & (std_v >= cfg.phys_sup_std_min_uv)
        & (dc_v < cfg.raw_dc_abs_hard_max_uv)
        & (rep_v < cfg.repeat_frac_hard_max)
        & (ptp_v < cfg.phys_sup_ptp_max_uv)
        & (ad_v < cfg.phys_sup_ad_max_uv)
        & (~pulse_active)
        & (hf_v <= cfg.phys_sup_hf_max)
        & (line_v <= cfg.phys_sup_line_max)
    )
    lowamp_phys = (
        (std_v <= cfg.phys_sup_std_max_uv)
        & (lf_v >= cfg.phys_sup_lf_min)
        & (se_v <= cfg.phys_sup_se_max)
        & (hf_v <= cfg.phys_sup_hf_max)
        & (line_v <= cfg.phys_sup_line_max)
    )
    phys_sup = not_corrupt & (~is_open_white) & (bsr_active | lowamp_phys)
    return phys_sup, is_open_white


def _detect_pulses_e30b(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    bsr_clean: np.ndarray,
    cfg: E30BSQIConfig,
) -> Dict[str, np.ndarray]:
    """Detect narrow impulse bursts & fast quiet-verified exit (symmetric, single-channel)."""
    std_v = np.asarray(feats[f"std_2s_{ch_suffix}"], dtype=np.float64)
    ptp_v = np.asarray(feats[f"ptp_2s_{ch_suffix}"], dtype=np.float64)
    ad_v = np.asarray(feats[f"absdiff_p99_{ch_suffix}"], dtype=np.float64)
    kurt_v = np.asarray(feats[f"kurtosis_{ch_suffix}"], dtype=np.float64)
    hf_v = np.asarray(feats[f"hf_47_63_frac_{ch_suffix}"], dtype=np.float64)
    line_v = np.asarray(feats[f"line50_60_frac_{ch_suffix}"], dtype=np.float64)
    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    seg = np.asarray(feats["seg"], dtype=np.int32)
    n = len(std_v)
    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return {"pulse_train": empty, "impulse": empty, "pair_hit": empty}

    crest = np.where(np.isfinite(std_v) & (std_v > 1e-6), ptp_v / np.maximum(std_v, 1e-6), 0.0)
    imp_normal = (
        (np.isfinite(ad_v) & (ad_v >= cfg.pulse_absdiff_p99_uv))
        | (np.isfinite(kurt_v) & (kurt_v >= cfg.pulse_kurtosis_min))
        | (np.isfinite(ptp_v) & (ptp_v >= cfg.pulse_ptp_min_uv) & (crest >= cfg.pulse_crest_min))
    )
    bsr_act = np.isfinite(bsr_clean) & (bsr_clean >= cfg.phys_sup_bsr_min) & (hf_v <= 0.20) & (line_v <= 0.20)
    imp_bsr = (np.isfinite(ad_v) & (ad_v >= cfg.pulse_bsr_slew_uv)) | (np.isfinite(ptp_v) & (ptp_v >= cfg.pulse_bsr_ptp_uv))
    impulse = np.where(bsr_act, imp_bsr, imp_normal)

    same_prev = np.r_[False, (caseid[1:] == caseid[:-1]) & (seg[1:] == seg[:-1])]
    onset = impulse & (~(same_prev & np.r_[False, impulse[:-1]]))
    pair_hit = np.zeros(n, dtype=bool)
    for lag in range(int(cfg.pulse_spacing_min_epochs), int(cfg.pulse_spacing_max_epochs) + 1):
        if lag >= n:
            break
        same_lag = (caseid[lag:] == caseid[:-lag]) & (seg[lag:] == seg[:-lag])
        pair_hit[lag:] |= onset[lag:] & onset[:-lag] & same_lag

    # Early exit latch on genuine pair_hit OR active continuous impulse, unlocking after K quiet epochs
    starts, ends = compute_segment_boundaries(caseid, seg)
    max_hold = max(1, int(cfg.pulse_max_hold_epochs))
    clean_req = max(1, int(cfg.pulse_early_exit_clean_epochs))
    quiet = (
        (~impulse)
        & (hf_v < cfg.pulse_quiet_hf_max)
        & (line_v < cfg.pulse_quiet_line_max)
        & (ptp_v < cfg.pulse_quiet_ptp_max_uv)
        & (ad_v < cfg.pulse_quiet_ad_max_uv)
    )
    active = np.zeros(n, dtype=bool)
    ph_l, imp_l, qt_l = pair_hit.tolist(), impulse.tolist(), quiet.tolist()
    for s, e in zip(starts, ends):
        rem = 0
        q_streak = 0
        for i in range(s, e):
            if ph_l[i]:
                rem = max_hold
                q_streak = 0
            elif imp_l[i]:
                # Keep impulse epochs themselves flagged immediately without locking a long tail
                active[i] = True
                if rem > 0:
                    rem = max(rem, min(max_hold, 4))
                q_streak = 0
                continue
            elif rem > 0:
                if qt_l[i]:
                    q_streak += 1
                    rem -= 1
                    if q_streak >= clean_req:
                        rem = 0
                else:
                    q_streak = 0
                    rem -= 1
            active[i] = (rem > 0) or imp_l[i]

    return {"pulse_train": active | pair_hit | impulse, "impulse": impulse, "pair_hit": pair_hit}


def compute_b5_e30b_channel_sqi(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    bsr_clean: np.ndarray,
    cfg: E30BSQIConfig = E30BSQIConfig(),
) -> Dict[str, Any]:
    """Run Proposed E30-B (`B5`) strictly single-channel 3-state SQI."""
    std_v = np.asarray(feats[f"std_2s_{ch_suffix}"], dtype=np.float64)
    ptp_v = np.asarray(feats[f"ptp_2s_{ch_suffix}"], dtype=np.float64)
    dc_v = np.asarray(feats[f"raw_dc_abs_{ch_suffix}"], dtype=np.float64)
    ad_v = np.asarray(feats[f"absdiff_p99_{ch_suffix}"], dtype=np.float64)
    rep_v = np.asarray(feats[f"repeat_frac_{ch_suffix}"], dtype=np.float64)
    kurt_v = np.asarray(feats[f"kurtosis_{ch_suffix}"], dtype=np.float64)
    hf_v = np.asarray(feats[f"hf_47_63_frac_{ch_suffix}"], dtype=np.float64)
    line_v = np.asarray(feats[f"line50_60_frac_{ch_suffix}"], dtype=np.float64)
    lf_v = np.asarray(feats[f"lf_05_3_frac_{ch_suffix}"], dtype=np.float64)
    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    seg = np.asarray(feats["seg"], dtype=np.int32)
    seg_t = np.asarray(feats["seg_elapsed_s"], dtype=np.float64)
    n = len(std_v)

    # First check pulse activity without bsr mask bias, then compute phys_sup
    pulse_info = _detect_pulses_e30b(feats, ch_suffix, bsr_clean, cfg)
    pulse_train = np.asarray(pulse_info["pulse_train"], dtype=bool)
    phys_sup, is_open_white = _compute_bsr_phys_sup_mask_e30b(feats, ch_suffix, bsr_clean, pulse_train, cfg)

    same_prev = np.r_[False, (caseid[1:] == caseid[:-1]) & (seg[1:] == seg[:-1])]
    dc_prev = np.r_[dc_v[0] if n else 0.0, dc_v[:-1]]
    dc_step = np.where(same_prev, np.abs(dc_v - dc_prev), 0.0)
    crest = np.where(np.isfinite(std_v) & (std_v > 1e-6), ptp_v / np.maximum(std_v, 1e-6), 0.0)
    rolling_std = causal_sma(std_v, caseid, seg, cfg.sustained_std_win_epochs)

    # Tier 1: Genuine Physical Hard Faults -> FAILED (2)
    is_disconnected = (
        (~np.isfinite(std_v))
        | (~np.isfinite(ptp_v))
        | is_open_white
        | (rep_v >= cfg.repeat_frac_hard_max)
        | (dc_v >= cfg.raw_dc_abs_hard_max_uv)
    )
    severe_hard_art = (
        (ptp_v >= cfg.ptp_hard_max_uv)
        | (ad_v >= cfg.absdiff_p99_hard_max_uv)
        | (hf_v >= cfg.hf_47_63_hard_max)
        | (line_v >= cfg.line50_60_hard_max)
        | (dc_step >= cfg.dc_step_hard_max_uv)
    )
    hard_bad = is_disconnected | severe_hard_art

    # Tier 2: Reversible Artifacts -> TRANSIENT (1) (drift NEVER sets hard_bad=True!)
    drift_bad = (
        (np.isfinite(ptp_v) & (ptp_v >= cfg.ptp_min_for_crest_uv) & (crest >= cfg.crest_ptp_std_max) & (~phys_sup))
        | (np.isfinite(dc_step) & (dc_step >= cfg.dc_step_trans_uv))
        | (
            np.isfinite(rolling_std)
            & (rolling_std >= cfg.sustained_vhigh_std_uv)
            & np.isfinite(std_v)
            & (std_v >= 45.0)
            & (~phys_sup)
        )
        | ((lf_v >= cfg.lf_drift_frac_max) & (ptp_v >= cfg.lf_drift_ptp_uv) & (~phys_sup))
    )
    moderate_art = (
        (ptp_v >= cfg.acute_ptp_uv)
        | (ad_v >= cfg.acute_absdiff_p99_uv)
        | (hf_v >= cfg.hf_trans_min)
        | (line_v >= cfg.line_trans_min)
    )
    moderate_persist = moderate_art & same_prev & np.r_[False, moderate_art[:-1]]
    is_transient = (~hard_bad) & (pulse_train | drift_bad | moderate_art)
    # State transition triggers on persistent artifacts or sub-gate instantaneous quality, avoiding 1-epoch chatter when healthy
    transient_state_flag = (~hard_bad) & (pulse_train | drift_bad | moderate_persist)

    # Tier 3: Non-overlapping continuous quality penalties
    p_amp = np.where(phys_sup, 0.0, _downward_penalty(std_v, 4.5, cfg.open_lead_std_uv, 40.0))
    p_dc = _linear_penalty(dc_v, *cfg.dc_abs_ramp)
    p_rep = _linear_penalty(rep_v, *cfg.repeat_ramp)
    p_hf = _linear_penalty(hf_v, *cfg.hf_ramp)
    p_line = _linear_penalty(line_v, *cfg.line_ramp)
    p_spike = _linear_penalty(ad_v, *cfg.spike_ramp)
    p_ptp = _linear_penalty(ptp_v, *cfg.ptp_ramp)
    p_dcs = _linear_penalty(dc_step, *cfg.dc_step_ramp)
    p_kurt = np.where(phys_sup, 0.0, _linear_penalty(kurt_v, *cfg.kurt_ramp))
    p_pulse = np.where(pulse_train & (~hard_bad), cfg.pulse_soft_penalty, 0.0)
    p_drift = np.where(drift_bad & (~hard_bad), cfg.drift_soft_penalty, 0.0)

    phys_pen = p_amp + p_dc + p_rep + p_hf + p_line + np.maximum(p_spike + p_ptp, p_pulse) + p_dcs + p_kurt + p_drift
    q_inst = np.where(hard_bad, 0.0, np.clip(100.0 - phys_pen, 0.0, 100.0))

    # Tier 4: Asymmetric causal EMA + quiet-verified recovery (no blind 8-15s lag)
    alpha_dn = 0.5 / (float(cfg.q_ema_tau_down_sec) + 0.5)
    alpha_up = 0.5 / (float(cfg.q_ema_tau_up_sec) + 0.5)
    starts, ends = compute_segment_boundaries(caseid, seg)

    q_smooth = np.empty(n, dtype=np.float64)
    ch_valid = np.zeros(n, dtype=bool)
    ch_state = np.full(n, CH_STATE_FAILED, dtype=np.int8)
    sqi_state = np.full(n, SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS, dtype=np.int8)
    is_held = np.zeros(n, dtype=bool)
    clean_streak_arr = np.zeros(n, dtype=np.int32)

    hb_l = hard_bad.tolist()
    tr_l = is_transient.tolist()
    trs_l = transient_state_flag.tolist()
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
            if hb_l[i] or (not np.isfinite(qi)):
                # Immediately drop EMA quickly and enter FAILED (2)
                ema_v = ema_v + max(alpha_dn, 0.40) * (0.0 - ema_v)
                c_streak = 0
                on = False
                st = CH_STATE_FAILED
                sqi_st = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS
            else:
                if (not tr_l[i]) and (qi >= rec_floor):
                    c_streak += 1
                else:
                    c_streak = 0

                if (not on) and (c_streak >= k_rec) and (ema_v < qi):
                    # Quiet-verified exit: snap smoothly to current verified clean quality
                    ema_v = qi
                elif qi < ema_v:
                    ema_v = ema_v + alpha_dn * (qi - ema_v)
                else:
                    ema_v = ema_v + alpha_up * (qi - ema_v)

                if t_l[i] < warm:
                    on = False
                    st = CH_STATE_FAILED if ema_v < 25.0 else (CH_STATE_TRANSIENT if tr_l[i] else CH_STATE_NORMAL)
                    sqi_st = SQI_STATE_UNKNOWN_HOLD
                else:
                    if on:
                        if ema_v < lo:
                            on = False
                    else:
                        if ema_v >= hi or (c_streak >= k_rec and qi >= hi):
                            on = True

                    if trs_l[i] or (tr_l[i] and ((not on) or (qi < lo))):
                        st = CH_STATE_TRANSIENT
                        sqi_st = SQI_STATE_TRANSIENT_ARTIFACT
                    elif on:
                        st = CH_STATE_NORMAL
                        sqi_st = SQI_STATE_VALID_GOOD
                    elif c_streak > 0 or ema_v >= 35.0:
                        st = CH_STATE_TRANSIENT
                        sqi_st = SQI_STATE_TRANSIENT_ARTIFACT
                    else:
                        st = CH_STATE_FAILED
                        sqi_st = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS

            q_smooth[i] = 0.0 if hb_l[i] else max(0.0, min(100.0, ema_v))
            ch_valid[i] = on
            ch_state[i] = st
            sqi_state[i] = sqi_st
            is_held[i] = False
            clean_streak_arr[i] = c_streak

    return {
        "sqi": q_smooth,
        "q_inst": q_inst,
        "valid": ch_valid,
        "channel_state": ch_state,
        "sqi_state": sqi_state,
        "is_held": is_held,
        "is_disconnected": is_disconnected,
        "is_transient": is_transient,
        "phys_sup": phys_sup,
        "hard_bad": hard_bad,
        "pulse_train": pulse_train,
        "drift_bad": drift_bad,
        "dc_step": dc_step,
        "clean_streak": clean_streak_arr,
        "penalties": {
            "p_amp": p_amp,
            "p_hf": p_hf,
            "p_line": p_line,
            "p_spike": p_spike,
            "p_ptp": p_ptp,
            "p_dc_step": p_dcs,
            "p_kurt": p_kurt,
            "p_pulse": p_pulse,
            "p_drift": p_drift,
            "p_total_phys": phys_pen,
        },
    }


def evaluate_sqi_variant(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    bsr_clean: np.ndarray,
    variant_name: str,
    b0_cfg: Optional[E29BQualityConfig] = None,
    b5_cfg: Optional[E30BSQIConfig] = None,
) -> Dict[str, Any]:
    """Unified dispatcher for B0..B5 on ONE strictly isolated channel (`ch1` or `ch2` or `ch`)."""
    if variant_name == "B5_Proposed_E30B":
        return compute_b5_e30b_channel_sqi(feats, ch_suffix, bsr_clean, b5_cfg or E30BSQIConfig())

    q_cfg = make_b0_to_b4_quality_cfg(variant_name, b0_cfg)
    pulse_info = detect_pulse_train_b2(feats, ch_suffix, bsr_clean, q_cfg)
    ps_cfg: FourStateSQIConfig = _to_four_state_equiv(q_cfg)
    phys_sup = _compute_channel_suppression_mask(feats, ch_suffix, bsr_clean, pulse_info["pulse_train"], ps_cfg)
    sqi_res = compute_e29b_independent_channel_quality(
        feats, ch_suffix, bsr_clean, phys_sup, q_cfg, pulse_info=pulse_info,
    )
    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    seg = np.asarray(feats["seg"], dtype=np.int32)
    seg_t = np.asarray(feats["seg_elapsed_s"], dtype=np.float64)
    starts, ends = compute_segment_boundaries(caseid, seg)

    # Mirror _compute_single_channel_sqi_state exact 4-state mapping for B0..B4
    n = len(seg_t)
    valid = np.asarray(sqi_res["valid"], dtype=bool)
    is_disc = np.asarray(sqi_res["is_disconnected"], dtype=bool)
    is_tr = np.asarray(sqi_res["is_transient"], dtype=bool)
    sqi_state = np.full(n, SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS, dtype=np.int8)
    is_held = np.zeros(n, dtype=bool)
    max_hold_ep = max(0, int(round(q_cfg.max_hold_sec * 2.0)))
    off_persist_ep = max(max_hold_ep, int(round(q_cfg.off_persist_sec * 2.0)))
    warm_ok = seg_t >= float(q_cfg.warmup_sec)
    v_l, d_l, t_l, w_l = valid.tolist(), is_disc.tolist(), is_tr.tolist(), warm_ok.tolist()
    for s, e in zip(starts, ends):
        ever_valid = False
        outage_ep = 0
        for i in range(s, e):
            if v_l[i]:
                ever_valid = True
                outage_ep = 0
                sqi_state[i] = SQI_STATE_VALID_GOOD
            elif not w_l[i]:
                outage_ep = 0
                sqi_state[i] = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS
            else:
                outage_ep += 1
                if d_l[i]:
                    sqi_state[i] = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS
                elif ever_valid and (outage_ep <= max_hold_ep):
                    sqi_state[i] = SQI_STATE_UNKNOWN_HOLD
                    is_held[i] = True
                elif (t_l[i] or ever_valid) and (outage_ep <= off_persist_ep):
                    sqi_state[i] = SQI_STATE_TRANSIENT_ARTIFACT
                else:
                    sqi_state[i] = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS

    return {
        "sqi": sqi_res["q"],
        "q_inst": sqi_res["q_inst"],
        "valid": valid,
        "channel_state": sqi_res["channel_state"],
        "sqi_state": sqi_state,
        "is_held": is_held,
        "is_disconnected": is_disc,
        "is_transient": is_tr,
        "phys_sup": phys_sup,
        "hard_bad": np.asarray(sqi_res["hard_unusable"], dtype=bool),
        "pulse_train": np.asarray(sqi_res["pulse_train"], dtype=bool),
        "drift_bad": np.asarray(sqi_res["drift_bad"], dtype=bool),
        "dc_step": np.asarray(sqi_res["dc_step"], dtype=np.float64),
        "clean_streak": sqi_res["clean_streak"],
        "penalties": sqi_res["penalties"],
    }


def export_b5_config_dict(cfg: E30BSQIConfig = E30BSQIConfig()) -> Dict[str, Any]:
    return asdict(cfg)
