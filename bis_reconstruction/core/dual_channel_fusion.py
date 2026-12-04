"""Standalone E27 Dual-Channel Quality Scoring & Adaptive Fusion Module.

Strictly preserves frozen Locked-v2 preprocessing, OpenBSR (E24 B4), 4-State Rule-SQI,
and General(C1, C2, C3) Mixer (E25). Computes:
1) Strictly independent single-channel self-quality scores Q1(t), Q2(t) in [0, 100]
   with five interpretable physical subscores (amplitude/flatline, drift, spike/pulse,
   HF/line noise, continuity), WITHOUT using cross-channel correlation inside Q_c.
2) Separate dual-channel spectral & branch compatibility score S_compat(t) in [0, 1]
   measuring symmetric branch agreement |gw2 - gw1|, spectral offsets |dC1|, |dC2|, |dC3|,
   causal slow BIS bias |dm_slow|, and waveform correlation.
3) Unified white-box fusion state machine supporting:
   - mode="c1_fallback": EEG1-primary + EEG2 hysteresis outage fallback (Scheme C1)
   - mode="c2_quality_weighted": Independent Q1/Q2 quality-weighted fusion + fallback (Scheme C2)
   - mode="c3_quality_compat": Q1/Q2 + S_compat + symmetric branch conflict + fallback (Scheme C3)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np

from .artifact_quality import (
    FourStateSQIConfig,
    QualityRuleConfig,
    _linear_penalty,
    _downward_penalty,
    apply_bounded_hold,
)
from .output_timing import causal_ema, compute_segment_boundaries

REGIME_BOTH_BAD = 0
REGIME_BOTH_GOOD = 1
REGIME_CH1_BETTER = 2
REGIME_CH2_BETTER = 3
REGIME_CH1_OUTAGE = 4
REGIME_CH2_OUTAGE = 5


@dataclass
class DualChannelFusionConfig:
    """White-box parameters for independent Q1/Q2 scoring, compatibility, and C1/C2/C3 fusion."""

    # Independent Q1/Q2 smoothing and continuity
    q_ema_tau_sec: float = 10.0
    psd_min_good_cnt: float = 12.0
    warmup_sec: float = 15.0
    corr_min_std_uv: float = 3.5

    # Channel reliability tiers for regime reporting
    q_good_thresh: float = 82.0
    q_fair_thresh: float = 65.0
    q_dom_margin: float = 10.0

    # Hysteretic primary<->secondary fallback when Q1 degrades relative to Q2
    enable_soft_fallback: bool = True
    fallback_q1_enter: float = 68.0
    fallback_q1_exit: float = 78.0
    fallback_margin: float = 12.0
    fallback_dwell_enter: int = 4   # 2.0s at 2Hz
    fallback_dwell_exit: int = 6    # 3.0s at 2Hz

    # Base clean-consensus Ch2 prior & quality weighting (used in C2 and C3)
    w2_clean_prior: float = 0.22
    w2_clean_cap: float = 0.45
    q_weight_power: float = 2.0
    q2_adv_boost: float = 0.55      # extra shift toward Ch2 when Q2 - Q1 >= q_dom_margin
    q1_need_thresh: float = 92.0    # release S_compat gating smoothly when Q1 dips & Q2 >= Q1
    q1_need_span: float = 18.0
    q1_need_boost: float = 0.0      # >0 enables noise-shield release in C3 when Ch1 quality drops

    # Compatibility S_compat penalties (used strictly in C3)
    slow_dm_tau_sec: float = 30.0
    dgw_tol: float = 0.06
    dgw_scale: float = 0.14
    w_dgw: float = 1.8
    dc2_tol: float = 1.0
    dc2_scale: float = 1.8
    w_dc2: float = 0.9
    dc3_tol: float = 1.2
    dc3_scale: float = 2.0
    w_dc3: float = 0.65
    dc1_tol: float = 1.5
    dc1_scale: float = 2.5
    w_dc1: float = 0.45
    dm_slow_tol: float = 2.0
    dm_slow_scale: float = 3.0
    w_dm_slow: float = 1.25
    corr_tol: float = 0.70
    corr_scale: float = 0.35
    w_corr: float = 0.5

    # Outage crossfade and frozen final BIS EMA
    crossfade_tau_sec: float = 3.0
    output_ema_tau_sec: float = 2.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DualChannelFusionConfig":
        fields = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**fields)


def compute_independent_channel_quality(
    feats: Dict[str, np.ndarray],
    ch_suffix: str,
    ch_signals: Dict[str, np.ndarray],
    phys_sup: np.ndarray,
    qbase: QualityRuleConfig,
    cfg: DualChannelFusionConfig,
) -> Dict[str, Any]:
    """Compute strictly single-channel self-quality Q(t) in [0, 100] and 5 physical subscores.

    Cross-channel correlation (``ch1_ch2_corr_2s``) is intentionally excluded so noise or
    electrode issues on the opposite channel cannot degrade this channel's reliability score.
    """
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
    seg_t = feats["seg_elapsed_s"]
    caseid = feats["caseid"]
    seg = feats["seg"]

    ob_col = f"valid_psd_cnt_ob_{ch_suffix}"
    psd_cnt = feats[ob_col] if ob_col in feats else np.full(len(std_v), cfg.psd_min_good_cnt, dtype=np.float64)

    hard_bad = np.asarray(ch_signals["hard_bad"], dtype=bool)
    lead_off = np.asarray(ch_signals["lead_off_severe"], dtype=bool)
    drift_bad = np.asarray(ch_signals["drift_bad"], dtype=bool)
    pulse_tr = np.asarray(ch_signals["pulse_train"], dtype=bool)
    dc_step = np.asarray(ch_signals["dc_step"], dtype=np.float64)
    crest = np.asarray(ch_signals["crest"], dtype=np.float64)
    ps = np.asarray(phys_sup, dtype=bool)

    # 1. Amplitude, saturation & flatline detection
    p_amp = (
        np.where(ps, 0.0, _downward_penalty(std_v, 4.5, qbase.flat_noise_std_uv, 40.0))
        + _linear_penalty(ptp_v, qbase.ptp_ramp[0], qbase.ptp_ramp[1], qbase.ptp_ramp[2])
        + _linear_penalty(dc_v, 1000.0, qbase.raw_dc_abs_max_uv, 35.0)
        + _linear_penalty(rep_v, 0.05, qbase.repeat_frac_max, 50.0)
    )
    q_amp_flat = np.where(lead_off | (~np.isfinite(std_v)), 0.0, np.clip(100.0 - p_amp, 0.0, 100.0))

    # 2. Low-frequency baseline drift
    p_drift = (
        np.where(ps, 0.0, _downward_penalty(lf_v, qbase.lf_low_ramp[0], qbase.lf_low_ramp[1], qbase.lf_low_ramp[2]))
        + _linear_penalty(dc_step, 20.0, 90.0, 35.0)
        + np.where(ps | (~np.isfinite(crest)), 0.0, _linear_penalty(crest, 8.5, 16.0, 25.0))
    )
    q_drift = np.where(drift_bad, 0.0, np.clip(100.0 - p_drift, 0.0, 100.0))

    # 3. Transient spikes & periodic pulse train
    p_spike = (
        _linear_penalty(ad_v, qbase.spike_ramp[0], qbase.spike_ramp[1], qbase.spike_ramp[2])
        + np.where(ps, 0.0, _linear_penalty(kurt_v, qbase.kurt_ramp[0], qbase.kurt_ramp[1], qbase.kurt_ramp[2]))
    )
    q_spike_pulse = np.where(
        pulse_tr | (ad_v >= qbase.absdiff_p99_max_uv) | (~np.isfinite(ad_v)),
        0.0,
        np.clip(100.0 - p_spike, 0.0, 100.0),
    )

    # 4. Line 50/60 Hz & high-frequency 47-63 Hz noise
    p_hf_line = (
        _linear_penalty(hf_v, qbase.hf_ramp[0], qbase.hf_ramp[1], qbase.hf_ramp[2])
        + _linear_penalty(line_v, qbase.line_ramp[0], qbase.line_ramp[1], qbase.line_ramp[2])
        + np.where(ps, 0.0, _linear_penalty(se_v, qbase.spec_ent_ramp[0], qbase.spec_ent_ramp[1], qbase.spec_ent_ramp[2]))
    )
    q_hf_line = np.where(
        (hf_v >= qbase.hf_47_63_hard_max) | (line_v >= qbase.line50_60_hard_max) | (~np.isfinite(hf_v)),
        0.0,
        np.clip(100.0 - p_hf_line, 0.0, 100.0),
    )

    # 5. Continuity & PSD buffer readiness (preserved during physiological suppression)
    warm_frac = np.clip(seg_t / max(cfg.warmup_sec, 1e-6), 0.0, 1.0)
    psd_frac = np.clip(np.nan_to_num(psd_cnt, nan=0.0) / max(cfg.psd_min_good_cnt, 1.0), 0.0, 1.0)
    q_continuity = np.where(ps, 100.0 * warm_frac, 100.0 * warm_frac * np.maximum(psd_frac, 0.25))

    # Instantaneous single-channel quality (reuse exact single-channel penalty sum + continuity deficit)
    total_pen = p_amp + p_drift + p_spike + p_hf_line + 0.5 * (100.0 - q_continuity)
    q_inst = np.where(hard_bad, 0.0, np.clip(100.0 - total_pen, 0.0, 100.0))
    q_smooth = np.clip(causal_ema(q_inst, caseid, seg, tau_sec=float(cfg.q_ema_tau_sec)), 0.0, 100.0)
    q_smooth = np.where(hard_bad, 0.0, q_smooth)

    return {
        "q": q_smooth,
        "q_inst": q_inst,
        "hard_bad": hard_bad,
        "subscores": {
            "q_amp_flat": q_amp_flat,
            "q_drift": q_drift,
            "q_spike_pulse": q_spike_pulse,
            "q_hf_line": q_hf_line,
            "q_continuity": q_continuity,
        },
    }


def compute_spectral_branch_compatibility(
    c1_1: np.ndarray,
    c2_1: np.ndarray,
    c3_1: np.ndarray,
    c1_2: np.ndarray,
    c2_2: np.ndarray,
    c3_2: np.ndarray,
    gw1: np.ndarray,
    gw2: np.ndarray,
    m1_raw: np.ndarray,
    m2_raw: np.ndarray,
    corr12: Optional[np.ndarray],
    std1: np.ndarray,
    std2: np.ndarray,
    phys_sup: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    cfg: DualChannelFusionConfig,
) -> Dict[str, np.ndarray]:
    """Compute symmetric dual-channel compatibility S_compat in [0, 1] and physical diagnostics."""
    abs_dgw = np.abs(np.nan_to_num(gw2, nan=0.5) - np.nan_to_num(gw1, nan=0.5))
    abs_dc1 = np.abs(np.nan_to_num(c1_2 - c1_1, nan=0.0))
    abs_dc2 = np.abs(np.nan_to_num(c2_2 - c2_1, nan=0.0))
    abs_dc3 = np.abs(np.nan_to_num(c3_2 - c3_1, nan=0.0))

    dm_inst = np.nan_to_num(m2_raw - m1_raw, nan=0.0)
    dm_slow = causal_ema(dm_inst, caseid, seg, tau_sec=float(cfg.slow_dm_tau_sec))
    abs_dm_slow = np.abs(dm_slow)

    ex_dgw = np.clip((abs_dgw - cfg.dgw_tol) / max(cfg.dgw_scale, 1e-6), 0.0, 3.0)
    ex_dc1 = np.clip((abs_dc1 - cfg.dc1_tol) / max(cfg.dc1_scale, 1e-6), 0.0, 3.0)
    ex_dc2 = np.clip((abs_dc2 - cfg.dc2_tol) / max(cfg.dc2_scale, 1e-6), 0.0, 3.0)
    ex_dc3 = np.clip((abs_dc3 - cfg.dc3_tol) / max(cfg.dc3_scale, 1e-6), 0.0, 3.0)
    ex_dm_slow = np.clip((abs_dm_slow - cfg.dm_slow_tol) / max(cfg.dm_slow_scale, 1e-6), 0.0, 3.0)

    if corr12 is not None:
        c12_safe = np.nan_to_num(corr12, nan=0.5)
        apply_c = (~np.asarray(phys_sup, dtype=bool)) & (std1 >= cfg.corr_min_std_uv) & (std2 >= cfg.corr_min_std_uv)
        ex_corr = np.where(apply_c, np.clip((cfg.corr_tol - c12_safe) / max(cfg.corr_scale, 1e-6), 0.0, 2.0), 0.0)
    else:
        ex_corr = np.zeros(len(abs_dgw), dtype=np.float64)

    cost = (
        cfg.w_dgw * ex_dgw
        + cfg.w_dc1 * ex_dc1
        + cfg.w_dc2 * ex_dc2
        + cfg.w_dc3 * ex_dc3
        + cfg.w_dm_slow * ex_dm_slow
        + cfg.w_corr * ex_corr
    )
    # Suppress penalty slightly if raw channels have NaNs (covered by outage logic anyway)
    both_fin = np.isfinite(m1_raw) & np.isfinite(m2_raw)
    compat_score = np.where(both_fin, np.exp(-np.clip(cost, 0.0, 20.0)), 0.0)

    return {
        "compat_score": compat_score,
        "dm_slow": dm_slow,
        "abs_dm_slow": abs_dm_slow,
        "abs_dgw": abs_dgw,
        "abs_dc1": abs_dc1,
        "abs_dc2": abs_dc2,
        "abs_dc3": abs_dc3,
        "ex_corr": ex_corr,
    }


def _nan_safe_blend(r1: np.ndarray, r2: np.ndarray, w2: np.ndarray) -> np.ndarray:
    f1 = np.isfinite(r1)
    f2 = np.isfinite(r2)
    a1 = np.where(f1, r1, 0.0)
    a2 = np.where(f2, r2, 0.0)
    return np.where(f1 & f2, (1.0 - w2) * a1 + w2 * a2, np.where(f1, a1, np.where(f2, a2, np.nan)))


def run_e27_adaptive_fusion(
    feats: Dict[str, np.ndarray],
    m1_raw: np.ndarray,
    m2_raw: np.ndarray,
    gw1: np.ndarray,
    gw2: np.ndarray,
    c1_1: np.ndarray,
    c2_1: np.ndarray,
    c3_1: np.ndarray,
    c1_2: np.ndarray,
    c2_2: np.ndarray,
    c3_2: np.ndarray,
    fsm4: Dict[str, Any],
    qbase: QualityRuleConfig,
    cfg: DualChannelFusionConfig = DualChannelFusionConfig(),
    *,
    mode: str = "c3_quality_compat",
) -> Dict[str, Any]:
    """Run white-box adaptive dual-channel fusion under Scheme C1, C2, or C3.

    Args:
        mode:
            - "c1_fallback": EEG1-primary with hysteretic EEG2 outage fallback (M3)
            - "c2_quality_weighted": Independent Q1/Q2 weighted fusion + fallback (M4)
            - "c3_quality_compat": Independent Q1/Q2 + S_compat + symmetric conflict + fallback (M5)
    """
    valid_modes = ("c1_fallback", "c2_quality_weighted", "c3_quality_compat")
    if mode not in valid_modes:
        raise ValueError(f"Unsupported E27 fusion mode {mode!r}; expected one of {valid_modes}")

    caseid = feats["caseid"]
    seg = feats["seg"]
    sqi_state = fsm4["sqi_state"]
    cvm = fsm4["channel_valid_mask"]
    phys_sup = fsm4["physiological_suppression"]
    n = len(caseid)

    iq1_ind = compute_independent_channel_quality(feats, "ch1", fsm4["ch1_signals"], phys_sup, qbase, cfg)
    iq2_ind = compute_independent_channel_quality(feats, "ch2", fsm4["ch2_signals"], phys_sup, qbase, cfg)
    q1 = iq1_ind["q"]
    q2 = iq2_ind["q"]
    hb1 = iq1_ind["hard_bad"]
    hb2 = iq2_ind["hard_bad"]

    comp = compute_spectral_branch_compatibility(
        c1_1, c2_1, c3_1,
        c1_2, c2_2, c3_2,
        gw1, gw2,
        m1_raw, m2_raw,
        feats.get("ch1_ch2_corr_2s"),
        feats["std_2s_ch1"],
        feats["std_2s_ch2"],
        phys_sup,
        caseid,
        seg,
        cfg,
    )
    compat = comp["compat_score"]

    v1 = (cvm & 1) != 0
    v2 = (cvm & 2) != 0
    f1 = np.isfinite(m1_raw)
    f2 = np.isfinite(m2_raw)
    c1_avail = v1 & f1
    c2_avail = v2 & f2

    # Compute raw both-valid target weight for cvm==3 (when cur primary == 1)
    if mode == "c1_fallback":
        w2_both_good = np.zeros(n, dtype=np.float64)
    else:
        q1s = np.maximum(np.where(hb1, 0.0, q1), 1.0)
        q2s = np.maximum(np.where(hb2, 0.0, q2), 1.0)
        rel_ratio = np.clip((q2s / q1s) ** float(cfg.q_weight_power), 0.0, 4.0)
        q2_adv = np.clip((q2 - q1 - float(cfg.q_dom_margin)) / 15.0, 0.0, 1.0)
        w2_q = float(cfg.w2_clean_prior) * rel_ratio
        if mode == "c2_quality_weighted":
            # In C2, blend weight rises smoothly when Q2 significantly outperforms Q1
            w2_both_good = np.clip(
                w2_q + float(cfg.q2_adv_boost) * q2_adv * (1.0 - w2_q),
                0.0,
                np.maximum(float(cfg.w2_clean_cap), 0.85 * q2_adv),
            )
        else:
            # In C3, clean prior weight is gated by dual compatibility S_compat;
            # when Q2 clearly beats Q1 OR Ch1 quality Q1 degrades (< q1_need_thresh) while Q2 >= Q1,
            # smoothly release S_compat choke so healthy Ch2 can denoise mild/moderate Ch1 disturbance.
            q1_need = (
                np.clip((float(cfg.q1_need_thresh) - q1) / max(float(cfg.q1_need_span), 1e-6), 0.0, 1.0)
                * np.where(q2 >= q1, 1.0, 0.0)
            )
            compat_boost = np.maximum(
                compat,
                np.maximum(0.65 * q2_adv, float(cfg.q1_need_boost) * q1_need),
            )
            w2_q_comp = np.clip(w2_q, 0.0, float(cfg.w2_clean_cap)) * compat_boost
            w2_both_good = np.clip(
                w2_q_comp + float(cfg.q2_adv_boost) * np.maximum(q2_adv, 0.5 * float(cfg.q1_need_boost) * q1_need) * (1.0 - w2_q_comp),
                0.0,
                0.85,
            )
        w2_both_good = np.where(hb2 | (~f2), 0.0, np.where(hb1 | (~f1), 1.0, w2_both_good))

    # Hysteretic primary-channel state machine + 6-state regime classification
    starts, ends = compute_segment_boundaries(caseid, seg)
    w2_target = np.zeros(n, dtype=np.float64)
    active_ch = np.ones(n, dtype=np.int8)
    switch_events = np.zeros(n, dtype=bool)
    regime = np.zeros(n, dtype=np.int8)

    c1a_l = c1_avail.tolist()
    c2a_l = c2_avail.tolist()
    f1_l = f1.tolist()
    f2_l = f2.tolist()
    q1_l = q1.tolist()
    q2_l = q2.tolist()
    w2bg_l = w2_both_good.tolist()

    q_good = float(cfg.q_good_thresh)
    q_margin = float(cfg.q_dom_margin)
    use_soft_fb = bool(cfg.enable_soft_fallback)
    q1_enter = float(cfg.fallback_q1_enter)
    q1_exit = float(cfg.fallback_q1_exit)
    fb_margin = float(cfg.fallback_margin)
    dw_en = int(cfg.fallback_dwell_enter)
    dw_ex = int(cfg.fallback_dwell_exit)

    for s, e in zip(starts, ends):
        cur = 1
        streak = 0
        last_w2 = 0.0
        for i in range(s, e):
            ok1 = c1a_l[i]
            ok2 = c2a_l[i]
            q1i = q1_l[i]
            q2i = q2_l[i]
            prev = cur

            # Regime classification (strictly from EEG single-channel Q1/Q2 + 4-state validity)
            if ok1 and ok2:
                if (q1i - q2i) >= q_margin and q1i >= q_good:
                    regime[i] = REGIME_CH1_BETTER
                elif (q2i - q1i) >= q_margin and q2i >= q_good:
                    regime[i] = REGIME_CH2_BETTER
                else:
                    regime[i] = REGIME_BOTH_GOOD
            elif (not ok1) and ok2:
                regime[i] = REGIME_CH1_OUTAGE
            elif ok1 and (not ok2):
                regime[i] = REGIME_CH2_OUTAGE
            else:
                regime[i] = REGIME_BOTH_BAD

            # Hysteretic primary selection
            if (not ok1) and ok2:
                cur = 2
                streak = 0
            elif ok1 and (not ok2):
                cur = 1
                streak = 0
            elif ok1 and ok2:
                if use_soft_fb:
                    if cur == 1:
                        if (q1i < q1_enter) and ((q2i - q1i) >= fb_margin):
                            streak += 1
                            if streak >= dw_en:
                                cur = 2
                                streak = 0
                        else:
                            streak = 0
                    else:
                        if q1i >= q1_exit:
                            streak += 1
                            if streak >= dw_ex:
                                cur = 1
                                streak = 0
                        else:
                            streak = 0
                else:
                    cur = 1
                    streak = 0
            else:
                # Neither channel passes 4-state gate; emergency finite rescue if only one finite
                if f1_l[i] and (not f2_l[i]):
                    cur = 1
                elif f2_l[i] and (not f1_l[i]):
                    cur = 2
                streak = 0

            active_ch[i] = cur
            if i > s and cur != prev:
                switch_events[i] = True

            if (not ok1) and (not ok2):
                # Hold last weight across brief outages unless only one channel is finite
                if f1_l[i] and (not f2_l[i]):
                    w2_target[i] = 0.0
                elif f2_l[i] and (not f1_l[i]):
                    w2_target[i] = 1.0
                else:
                    w2_target[i] = last_w2
            elif cur == 2:
                last_w2 = 1.0
                w2_target[i] = 1.0
            elif ok1 and (not ok2):
                last_w2 = 0.0
                w2_target[i] = 0.0
            else:
                # Both valid and primary == 1
                val_w2 = float(w2bg_l[i])
                last_w2 = val_w2
                w2_target[i] = val_w2

    w2_smooth = np.clip(causal_ema(w2_target, caseid, seg, tau_sec=float(cfg.crossfade_tau_sec)), 0.0, 1.0)
    w1_smooth = 1.0 - w2_smooth
    raw_blend = _nan_safe_blend(m1_raw, m2_raw, w2_smooth)
    bis_final = causal_ema(raw_blend, caseid, seg, tau_sec=float(cfg.output_ema_tau_sec))
    held = apply_bounded_hold(bis_final, sqi_state, caseid, seg)

    return {
        "bis_final": bis_final,
        "bis_realtime": held["bis_realtime"],
        "bis_with_hold": held["bis_with_hold"],
        "w1": w1_smooth,
        "w2": w2_smooth,
        "w2_target": w2_target,
        "w2_both_good": w2_both_good,
        "active_channel": active_ch,
        "valid_state": sqi_state,
        "channel_regime": regime,
        "switch_events": switch_events,
        "Q1": q1,
        "Q2": q2,
        "Q1_subscores": iq1_ind["subscores"],
        "Q2_subscores": iq2_ind["subscores"],
        "compat_score": compat,
        "compat_details": comp,
    }


def infer_e27_from_v2_outputs(
    feats: Dict[str, np.ndarray],
    v2_out: Dict[str, Any],
    qbase: QualityRuleConfig,
    cfg: DualChannelFusionConfig = DualChannelFusionConfig(),
    *,
    mode: str = "c3_quality_compat",
) -> Dict[str, Any]:
    """Run E27 adaptive fusion directly on outputs from ``infer_v2_from_eeg_dict(..., return_internals=True)``."""
    intern = v2_out["internals"]
    fsm4_view = {
        "sqi_state": v2_out["sqi_state"],
        "channel_valid_mask": v2_out["channel_valid_mask"],
        "physiological_suppression": intern["phys_sup"],
        "ch1_signals": intern["ch1_signals"],
        "ch2_signals": intern["ch2_signals"],
    }
    return run_e27_adaptive_fusion(
        feats=feats,
        m1_raw=intern["m1_final"],
        m2_raw=intern["m2_final"],
        gw1=intern["gw1"],
        gw2=intern["gw2"],
        c1_1=intern["c1_1"],
        c2_1=intern["c2_1"],
        c3_1=intern["c3_1"],
        c1_2=intern["c1_2"],
        c2_2=intern["c2_2_in"],
        c3_2=intern["c3_2"],
        fsm4=fsm4_view,
        qbase=qbase,
        cfg=cfg,
        mode=mode,
    )


def infer_e27_from_eeg_dict(
    feats: Dict[str, Any],
    locked_v2_cfg: Dict[str, Any],
    fusion_cfg: DualChannelFusionConfig = DualChannelFusionConfig(),
    *,
    mode: str = "c3_quality_compat",
) -> Dict[str, Any]:
    """End-to-end E27 white-box inference strictly from an EEG-only feature dictionary."""
    from .inference_pipeline import infer_v2_from_eeg_dict

    v2_out = infer_v2_from_eeg_dict(feats, locked_v2_cfg, return_internals=True)
    qbase = QualityRuleConfig(**locked_v2_cfg["quality_rule_base"])
    fused = infer_e27_from_v2_outputs(feats, v2_out, qbase, fusion_cfg, mode=mode)
    return {
        **fused,
        "v2_ch1_only": v2_out["v2_ch1_only"],
        "v2_ch2_only": v2_out["v2_ch2_only"],
        "v2_locked_raw": v2_out["v2_locked_raw"],
        "bsr_e24_ch1": v2_out["bsr_e24_ch1"],
        "bsr_e24_ch2": v2_out["bsr_e24_ch2"],
        "channel_valid_mask": v2_out["channel_valid_mask"],
    }


def infer_e27_from_vital_file(
    vf,
    locked_v2_cfg: Dict[str, Any],
    fusion_cfg: DualChannelFusionConfig = DualChannelFusionConfig(),
    *,
    mode: str = "c3_quality_compat",
    case_id: int = 0,
) -> Dict[str, Any]:
    """Run end-to-end E27 inference directly from an opened VitalFile (reads ONLY EEG1/EEG2)."""
    from .inference_pipeline import extract_eeg_only_feature_dict

    trk_e1 = vf.find_track("BIS/EEG1_WAV")
    trk_e2 = vf.find_track("BIS/EEG2_WAV")
    macro_gap_s = float(locked_v2_cfg["ingest"]["macro_gap_s"])
    d = extract_eeg_only_feature_dict(trk_e1, trk_e2, float(vf.dtstart), case_id=case_id, macro_gap_s=macro_gap_s)
    out = infer_e27_from_eeg_dict(d, locked_v2_cfg, fusion_cfg, mode=mode)
    out["features"] = d
    return out
