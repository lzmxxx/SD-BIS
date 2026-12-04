"""E28 White-Box CurveSafe Mixer + SedZone-EMG + Light-Safe Directional Dual Fusion.

Strictly deterministic traditional signal processing & interpretable spectral rules
reading ONLY ``BIS/EEG1_WAV`` and ``BIS/EEG2_WAV`` at inference time:
  1) Bounded SedZone-EMG deconvolution active strictly inside high-C2 / HF-ratio
     sedation interference frames (leaving clean deep General and awake frames untouched).
  2) Monotone CurveSafe General(C1, C2, C3) + Sedation(C1) analytical calibration
     with zero piecewise LUT discontinuities.
  3) Light-Safe Directional Dual-Channel Fusion: preserves superior EEG1 fidelity in
     clean light sedation/awake (``gw <= gw_light_thresh & Q1 >= q1_clean_light_min``),
     switches directionally to clean EEG2 under high-frequency/spectral Ch1 inflation,
     clamps polluted EEG2 to Ch1, rescues concordant false-positive ``cvm==2`` pulse-train
     switches back to Ch1, and preserves fast hysteresis-free fallback on true Ch1 outages.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .artifact_quality import QualityRuleConfig, apply_bounded_hold
from .dual_channel_fusion import (
    DualChannelFusionConfig,
    REGIME_BOTH_BAD,
    REGIME_BOTH_GOOD,
    REGIME_CH1_BETTER,
    REGIME_CH1_OUTAGE,
    REGIME_CH2_BETTER,
    REGIME_CH2_OUTAGE,
    compute_independent_channel_quality,
)
from .mixer_e14 import E14CalibConstants, e14_mixer
from .output_timing import causal_ema, compute_segment_boundaries


DEFAULT_E28_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "e28_config.json"


@dataclass(frozen=True)
class E28SedZoneEmgConfig:
    """White-box parameters for C2/ratio-gated Sedation-zone EMG deconvolution."""

    kc1_sed: float = 0.35
    kc2_sed: float = 0.25
    c2_floor_db: float = -22.5
    c2_span_db: float = 3.0
    tau_ratio_db: float = 7.5
    ratio_span_db: float = 5.0
    bsr_fade_pct: float = 10.0
    fallback_c1_db: float = -22.0
    fallback_c2_db: float = -28.0


@dataclass(frozen=True)
class E28DirectionalFusionConfig:
    """White-box parameters for E28 Light-Safe Directional Dual-Channel Fusion."""

    gw_light_thresh: float = 0.55
    q1_clean_light_min: float = 78.0
    light_clean_w2: float = 0.0
    mid_clean_w2: float = 0.10
    q_weight_power: float = 2.0
    clean_w2_cap: float = 0.40

    pos_dc2_thresh: float = 1.5
    pos_dc1_thresh: float = 1.0
    pos_dp47_thresh: float = 2.8
    pos_c2_2_floor: float = -32.0
    pos_std2_min: float = 6.0
    pos_max_weight: float = 0.90
    pos_ramp_dc2_offset: float = 0.5
    pos_ramp_dc2_span: float = 2.2
    pos_ramp_dp47_offset: float = 1.0
    pos_ramp_dp47_span: float = 3.5

    pos_light_gw_thresh: float = 0.45
    pos_light_p47_min: float = -9.0
    pos_light_dc1_min: float = 1.8
    pos_light_q1_max: float = 78.0

    neg_dc2_thresh: float = -1.5
    neg_c2_1_floor: float = -32.0
    neg_std1_min: float = 6.0

    rescue_dc2_max: float = 1.5
    rescue_dc1_max: float = 1.2
    rescue_dp47_max: float = 3.5
    rescue_corr12_min: float = 0.55
    rescue_std1_min: float = 4.0
    rescue_w2_deep: float = 0.12
    rescue_gw_light: float = 0.45
    rescue_w2_light: float = 0.0

    hard_absdiff_p99_uv: float = 65.0
    hard_ptp_uv: float = 450.0
    hard_hf_frac: float = 0.25
    hard_line_frac: float = 0.20

    crossfade_tau_sec: float = 3.0
    output_ema_tau_sec: float = 2.5


@dataclass
class E28Config:
    """Complete frozen E28 configuration bundle."""

    e14_overrides: Dict[str, float] = field(default_factory=dict)
    sed_zone_emg: E28SedZoneEmgConfig = field(default_factory=E28SedZoneEmgConfig)
    fusion: E28DirectionalFusionConfig = field(default_factory=E28DirectionalFusionConfig)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "E28Config":
        """Load E28Config from a parsed ``e28_config.json`` mapping."""
        mx = raw.get("e28_mixer", {})
        emg_d = {k: v for k, v in mx.get("sed_zone_emg", {}).items() if k in E28SedZoneEmgConfig.__dataclass_fields__}
        fus_d = {k: v for k, v in raw.get("e28_fusion", {}).items() if k in E28DirectionalFusionConfig.__dataclass_fields__}
        return cls(
            e14_overrides={k: float(v) for k, v in mx.get("e14_overrides", {}).items()},
            sed_zone_emg=E28SedZoneEmgConfig(**emg_d),
            fusion=E28DirectionalFusionConfig(**fus_d),
        )

    @classmethod
    def from_json(cls, path: Path = DEFAULT_E28_CONFIG_PATH) -> "E28Config":
        """Load frozen E28Config from disk."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def build_e14_constants(self, locked_v2_cfg: Dict[str, Any]) -> E14CalibConstants:
        """Merge frozen v2 base constants with E28 white-box curve overrides."""
        merged = {**locked_v2_cfg["e14_constants"], **self.e14_overrides}
        return E14CalibConstants(**merged)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "e14_overrides": dict(self.e14_overrides),
            "sed_zone_emg": asdict(self.sed_zone_emg),
            "fusion": asdict(self.fusion),
        }


def apply_sed_zone_emg_compensation(
    c1: np.ndarray,
    c2: np.ndarray,
    bsr: np.ndarray,
    p47: np.ndarray,
    tau_emg_db: float,
    emg_excess_cap_db: float,
    cfg: E28SedZoneEmgConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply bounded SedZone-EMG compensation strictly on high-C2 HF-ratio epochs."""
    c1_arr = np.asarray(c1, dtype=np.float64)
    c2_arr = np.asarray(c2, dtype=np.float64)
    bsv = np.clip(np.nan_to_num(np.asarray(bsr, dtype=np.float64), nan=0.0), 0.0, 100.0)
    p47c = np.where(np.isfinite(p47), p47, tau_emg_db)
    c1s = np.where(np.isfinite(c1_arr), c1_arr, cfg.fallback_c1_db)
    c2s = np.where(np.isfinite(c2_arr), c2_arr, cfg.fallback_c2_db)

    emg_ex = np.clip(p47c - tau_emg_db, 0.0, emg_excess_cap_db)
    sed_zone = np.clip((c2s - cfg.c2_floor_db) / max(cfg.c2_span_db, 1e-6), 0.0, 1.0)
    ratio_gate = np.clip(((p47c - c1s) - cfg.tau_ratio_db) / max(cfg.ratio_span_db, 1e-6), 0.0, 1.0)
    bsr_low = np.clip(1.0 - bsv / max(cfg.bsr_fade_pct, 1e-6), 0.0, 1.0)

    emg_sed = emg_ex * ratio_gate * sed_zone * bsr_low
    c1_out = np.where(np.isfinite(c1_arr), c1_arr - cfg.kc1_sed * emg_sed, np.nan)
    c2_out = np.where(np.isfinite(c2_arr), c2_arr - cfg.kc2_sed * emg_sed, np.nan)
    return c1_out, c2_out, emg_sed


def compute_e28_mixer(
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    bsr: np.ndarray,
    p47: np.ndarray,
    ec: E14CalibConstants,
    emg_cfg: E28SedZoneEmgConfig = E28SedZoneEmgConfig(),
    *,
    enable_sed_zone_emg: bool = True,
) -> Dict[str, np.ndarray]:
    """Evaluate E28 analytical white-box CurveSafe + SedZone-EMG mixer."""
    if enable_sed_zone_emg:
        c1_adj, c2_adj, emg_sed = apply_sed_zone_emg_compensation(
            c1, c2, bsr, p47, ec.tau_emg_db, ec.emg_excess_cap_db, emg_cfg
        )
    else:
        c1_adj = np.asarray(c1, dtype=np.float64)
        c2_adj = np.asarray(c2, dtype=np.float64)
        emg_sed = np.zeros_like(c1_adj, dtype=np.float64)
    res = e14_mixer(c1_adj, c2_adj, c3, bsr, p47, ec)
    res["emg_sed_reduction"] = emg_sed
    return res


def _feat_or_default(feats: Dict[str, Any], key: str, n: int, default: float) -> np.ndarray:
    """Return float64 feature vector with NaNs filled, without eagerly allocating unused defaults."""
    arr = feats[key] if key in feats else np.full(n, default, dtype=np.float64)
    return np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=default)


def _build_hard_phys1_mask(
    feats: Dict[str, np.ndarray],
    sig1: Dict[str, np.ndarray],
    cfg: E28DirectionalFusionConfig,
) -> np.ndarray:
    """Identify unambiguously corrupted Ch1 epochs that must not be rescued from cvm==2."""
    lead_off_severe = np.asarray(sig1["lead_off_severe"], dtype=bool)
    pulse_train = np.asarray(sig1["pulse_train"], dtype=bool)
    drift_bad = np.asarray(sig1["drift_bad"], dtype=bool)
    n = len(lead_off_severe)
    absdiff = _feat_or_default(feats, "absdiff_p99_ch1", n, 0.0)
    ptp = _feat_or_default(feats, "ptp_2s_ch1", n, 0.0)
    hf = _feat_or_default(feats, "hf_47_63_frac_ch1", n, 0.0)
    line = _feat_or_default(feats, "line50_60_frac_ch1", n, 0.0)
    return (
        (lead_off_severe & (~pulse_train))
        | drift_bad
        | (absdiff >= cfg.hard_absdiff_p99_uv)
        | (ptp >= cfg.hard_ptp_uv)
        | (hf >= cfg.hard_hf_frac)
        | (line >= cfg.hard_line_frac)
    )


def _compute_switch_events_and_active(
    w2_smooth: np.ndarray,
    fin1: np.ndarray,
    fin2: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive active primary channel (0/1/2) and causal intra-segment switch events."""
    n = len(w2_smooth)
    active_ch = np.zeros(n, dtype=np.int8)
    prefer_ch2 = fin2 & ((~fin1) | (w2_smooth >= 0.5))
    prefer_ch1 = fin1 & (~prefer_ch2)
    active_ch = np.where(prefer_ch1, 1, np.where(prefer_ch2, 2, 0)).astype(np.int8)

    switch_events = np.zeros(n, dtype=bool)
    starts, ends = compute_segment_boundaries(caseid, seg)
    for s, e in zip(starts, ends):
        if e - s > 1:
            switch_events[s + 1 : e] = active_ch[s + 1 : e] != active_ch[s : e - 1]
    return active_ch, switch_events


def run_e28_directional_fusion(
    feats: Dict[str, np.ndarray],
    m1_raw: np.ndarray,
    m2_raw: np.ndarray,
    gw1: np.ndarray,
    c1_1: np.ndarray,
    c2_1: np.ndarray,
    c1_2: np.ndarray,
    c2_2: np.ndarray,
    fsm4: Dict[str, Any],
    qbase: QualityRuleConfig,
    cfg: E28DirectionalFusionConfig = E28DirectionalFusionConfig(),
    *,
    q_cfg: Optional[DualChannelFusionConfig] = None,
) -> Dict[str, Any]:
    """Run E28 Light-Safe Directional Dual-Channel Fusion using E27 independent Q1/Q2 scores."""
    q_conf = q_cfg or DualChannelFusionConfig(
        crossfade_tau_sec=cfg.crossfade_tau_sec,
        output_ema_tau_sec=cfg.output_ema_tau_sec,
    )
    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    seg = np.asarray(feats["seg"], dtype=np.int32)
    cvm = np.asarray(fsm4["channel_valid_mask"], dtype=np.int32)
    sqi_state = np.asarray(fsm4["sqi_state"], dtype=np.int32)
    phys_sup = np.asarray(fsm4["physiological_suppression"], dtype=bool)

    sig1 = fsm4["ch1_signals"]
    sig2 = fsm4["ch2_signals"]
    iq1_ind = compute_independent_channel_quality(feats, "ch1", sig1, phys_sup, qbase, q_conf)
    iq2_ind = compute_independent_channel_quality(feats, "ch2", sig2, phys_sup, qbase, q_conf)
    q1 = np.asarray(iq1_ind["q"], dtype=np.float64)
    q2 = np.asarray(iq2_ind["q"], dtype=np.float64)

    r1 = np.asarray(m1_raw, dtype=np.float64)
    r2 = np.asarray(m2_raw, dtype=np.float64)
    gw1_s = np.nan_to_num(np.asarray(gw1, dtype=np.float64), nan=1.0)
    f1 = np.isfinite(r1)
    f2 = np.isfinite(r2)
    n = len(r1)

    p47_1 = _feat_or_default(feats, "pow_47_63_db_ch1", n, -15.0)
    p47_2 = _feat_or_default(feats, "pow_47_63_db_ch2", n, -15.0)
    corr12 = _feat_or_default(feats, "ch1_ch2_corr_2s", n, 0.5)
    std1 = _feat_or_default(feats, "std_2s_ch1", n, 0.0)
    std2 = _feat_or_default(feats, "std_2s_ch2", n, 0.0)

    c1_1s = np.nan_to_num(c1_1, nan=-22.0)
    c1_2s = np.nan_to_num(c1_2, nan=-22.0)
    c2_1s = np.nan_to_num(c2_1, nan=-28.0)
    c2_2s = np.nan_to_num(c2_2, nan=-28.0)

    dc2 = c2_1s - c2_2s
    dc1 = c1_1s - c1_2s
    dp47 = p47_1 - p47_2
    c2_2_ge_floor = c2_2s >= cfg.pos_c2_2_floor
    del c1_1s, c1_2s, c2_2s, p47_2

    v1_cvm = (cvm & 1) != 0
    v2_cvm = (cvm & 2) != 0
    hard_phys1 = _build_hard_phys1_mask(feats, sig1, cfg)

    # 1. Clean quality-weighted consensus prior, zeroed in clean light sedation/awake
    q_ratio = np.clip((np.maximum(q2, 1.0) / np.maximum(q1, 1.0)) ** cfg.q_weight_power, 0.20, 3.0)
    is_clean_light = (gw1_s <= cfg.gw_light_thresh) & (q1 >= cfg.q1_clean_light_min)
    w2 = np.where(is_clean_light, cfg.light_clean_w2, np.clip(cfg.mid_clean_w2 * q_ratio, 0.0, cfg.clean_w2_cap))

    # 2. Directed Ch1 high-noise spectral inflation rescue -> shift smoothly toward clean Ch2
    pos_base = (
        (dc2 >= cfg.pos_dc2_thresh)
        & (dc1 >= cfg.pos_dc1_thresh)
        & (dp47 >= cfg.pos_dp47_thresh)
        & c2_2_ge_floor
        & (std2 >= cfg.pos_std2_min)
        & v2_cvm
        & f2
    )
    pos_light_guard = (
        (gw1_s > cfg.pos_light_gw_thresh)
        | (p47_1 >= cfg.pos_light_p47_min)
        | (dc1 >= cfg.pos_light_dc1_min)
        | (q1 < cfg.pos_light_q1_max)
    )
    pos_mask = pos_base & pos_light_guard
    sev_dc2 = np.clip((dc2 - (cfg.pos_dc2_thresh - cfg.pos_ramp_dc2_offset)) / max(cfg.pos_ramp_dc2_span, 1e-6), 0.0, 1.0)
    sev_dp47 = np.clip((dp47 - (cfg.pos_dp47_thresh - cfg.pos_ramp_dp47_offset)) / max(cfg.pos_ramp_dp47_span, 1e-6), 0.0, 1.0)
    w2 = np.where(pos_mask, np.maximum(w2, cfg.pos_max_weight * sev_dc2 * sev_dp47), w2)

    # 3. Directed Ch2 high-noise inflation guard -> clamp cleanly to Ch1
    neg_mask = (dc2 <= cfg.neg_dc2_thresh) & (c2_1s >= cfg.neg_c2_1_floor) & (std1 >= cfg.neg_std1_min) & v1_cvm & f1
    w2 = np.where(neg_mask, 0.0, w2)
    del c2_2_ge_floor, q_ratio, is_clean_light, pos_base, pos_light_guard, sev_dc2, sev_dp47, c2_1s, p47_1, std2

    # 4. Concordant false-switch rescue inside cvm == 2 (retaining real Ch1 failures on Ch2)
    only2 = (~v1_cvm) & v2_cvm & f2
    false_sw = (
        only2
        & f1
        & (~hard_phys1)
        & (dc2 < cfg.rescue_dc2_max)
        & (dc1 < cfg.rescue_dc1_max)
        & (dp47 < cfg.rescue_dp47_max)
        & (corr12 >= cfg.rescue_corr12_min)
        & (std1 >= cfg.rescue_std1_min)
    )
    rescue_w = np.where(gw1_s <= cfg.rescue_gw_light, cfg.rescue_w2_light, cfg.rescue_w2_deep)
    w2 = np.where(only2 & (~false_sw), 1.0, np.where(false_sw, rescue_w, w2))
    del hard_phys1, dc2, dc1, dp47, corr12, std1, gw1_s, rescue_w

    # 5. Single-channel outage & finite-value safeguards
    w2 = np.where(v1_cvm & (~v2_cvm) & f1, 0.0, w2)
    w2 = np.where(~f2, 0.0, np.where(~f1, 1.0, w2))

    w2_smooth = np.clip(causal_ema(w2, caseid, seg, tau_sec=float(cfg.crossfade_tau_sec)), 0.0, 1.0)
    w1_smooth = 1.0 - w2_smooth
    raw_blend = np.where(f1 & f2, w1_smooth * r1 + w2_smooth * r2, np.where(f1, r1, np.where(f2, r2, np.nan)))
    bis_final = causal_ema(raw_blend, caseid, seg, tau_sec=float(cfg.output_ema_tau_sec))
    del raw_blend, r1, r2
    held = apply_bounded_hold(bis_final, sqi_state, caseid, seg)

    active_ch, switch_events = _compute_switch_events_and_active(w2_smooth, f1, f2, caseid, seg)

    # Interpretable regime classification
    regime = np.full(n, REGIME_BOTH_BAD, dtype=np.int8)
    both_usable = (v1_cvm & v2_cvm) | false_sw
    regime = np.where(v1_cvm & (~v2_cvm), REGIME_CH2_OUTAGE, regime)
    regime = np.where(only2 & (~false_sw), REGIME_CH1_OUTAGE, regime)
    ch2_better = both_usable & ((q2 >= q1 + q_conf.q_dom_margin) | pos_mask)
    ch1_better = both_usable & (~ch2_better) & ((q1 >= q2 + q_conf.q_dom_margin) | neg_mask)
    regime = np.where(both_usable, REGIME_BOTH_GOOD, regime)
    regime = np.where(ch1_better, REGIME_CH1_BETTER, regime)
    regime = np.where(ch2_better, REGIME_CH2_BETTER, regime)

    return {
        "bis_final": bis_final,
        "bis_realtime": held["bis_realtime"],
        "bis_with_hold": held["bis_with_hold"],
        "w1": w1_smooth,
        "w2": w2_smooth,
        "w2_target": w2,
        "active_channel": active_ch,
        "valid_state": sqi_state,
        "channel_regime": regime,
        "switch_events": switch_events,
        "Q1": q1,
        "Q2": q2,
        "Q1_subscores": iq1_ind["subscores"],
        "Q2_subscores": iq2_ind["subscores"],
        "pos_inflation_rescue": pos_mask,
        "neg_ch2_clamp": neg_mask,
        "false_cvm2_rescue": false_sw,
    }


def infer_e28_from_v2_outputs(
    feats: Dict[str, np.ndarray],
    v2_out: Dict[str, Any],
    locked_v2_cfg: Dict[str, Any],
    e28_cfg: Optional[E28Config] = None,
    *,
    enable_sed_zone_emg: bool = True,
    use_e28_curves: bool = True,
    use_e28_fusion: bool = True,
    fallback_e27_cfg: Optional[DualChannelFusionConfig] = None,
) -> Dict[str, Any]:
    """Run E28 white-box mixer + directional dual-channel fusion on ``infer_v2_from_eeg_dict(..., return_internals=True)``."""
    cfg = e28_cfg if e28_cfg is not None else E28Config.from_json()
    intern = v2_out["internals"]
    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    seg = np.asarray(feats["seg"], dtype=np.int32)
    c1_1, c2_1, c3_1 = intern["c1_1"], intern["c2_1"], intern["c3_1"]
    c1_2, c2_2, c3_2 = intern["c1_2"], intern["c2_2_in"], intern["c3_2"]
    bsr_1, bsr_2 = v2_out["bsr_e24_ch1"], v2_out["bsr_e24_ch2"]
    p47_1 = feats["pow_47_63_db_ch1"] if "pow_47_63_db_ch1" in feats else np.full(len(c1_1), np.nan)
    p47_2 = feats["pow_47_63_db_ch2"] if "pow_47_63_db_ch2" in feats else np.full(len(c1_2), np.nan)

    if use_e28_curves or enable_sed_zone_emg:
        ec = (
            cfg.build_e14_constants(locked_v2_cfg)
            if use_e28_curves
            else E14CalibConstants(**locked_v2_cfg["e14_constants"])
        )
        res1 = compute_e28_mixer(
            c1_1, c2_1, c3_1, bsr_1, p47_1, ec, cfg.sed_zone_emg, enable_sed_zone_emg=enable_sed_zone_emg
        )
        m1_raw, gw1 = res1["final"], res1["general_weight"]
        del res1
        res2 = compute_e28_mixer(
            c1_2, c2_2, c3_2, bsr_2, p47_2, ec, cfg.sed_zone_emg, enable_sed_zone_emg=enable_sed_zone_emg
        )
        m2_raw, gw2 = res2["final"], res2["general_weight"]
        del res2
    else:
        m1_raw, m2_raw = intern["m1_final"], intern["m2_final"]
        gw1, gw2 = intern["gw1"], intern["gw2"]

    tau_out = float(cfg.fusion.output_ema_tau_sec)
    e28_ch1_only = causal_ema(m1_raw, caseid, seg, tau_sec=tau_out)
    e28_ch2_only = causal_ema(m2_raw, caseid, seg, tau_sec=tau_out)

    qbase = QualityRuleConfig(**locked_v2_cfg["quality_rule_base"])
    fsm4_view = {
        "sqi_state": v2_out["sqi_state"],
        "channel_valid_mask": v2_out["channel_valid_mask"],
        "physiological_suppression": intern["phys_sup"],
        "ch1_signals": intern["ch1_signals"],
        "ch2_signals": intern["ch2_signals"],
    }

    if use_e28_fusion:
        fused = run_e28_directional_fusion(
            feats=feats,
            m1_raw=m1_raw,
            m2_raw=m2_raw,
            gw1=gw1,
            c1_1=c1_1,
            c2_1=c2_1,
            c1_2=c1_2,
            c2_2=c2_2,
            fsm4=fsm4_view,
            qbase=qbase,
            cfg=cfg.fusion,
        )
    else:
        from .dual_channel_fusion import run_e27_adaptive_fusion

        fused = run_e27_adaptive_fusion(
            feats=feats,
            m1_raw=m1_raw,
            m2_raw=m2_raw,
            gw1=gw1,
            gw2=gw2,
            c1_1=c1_1,
            c2_1=c2_1,
            c3_1=c3_1,
            c1_2=c1_2,
            c2_2=c2_2,
            c3_2=c3_2,
            fsm4=fsm4_view,
            qbase=qbase,
            cfg=fallback_e27_cfg or DualChannelFusionConfig(enable_soft_fallback=True),
            mode="c2_quality_weighted",
        )

    return {
        **fused,
        "e28_ch1_only": e28_ch1_only,
        "e28_ch2_only": e28_ch2_only,
        "m1_raw": m1_raw,
        "m2_raw": m2_raw,
        "gw1": gw1,
        "gw2": gw2,
        "v2_ch1_only": v2_out["v2_ch1_only"],
        "v2_ch2_only": v2_out["v2_ch2_only"],
        "v2_locked_raw": v2_out["v2_locked_raw"],
        "bsr_e24_ch1": bsr_1,
        "bsr_e24_ch2": bsr_2,
        "channel_valid_mask": v2_out["channel_valid_mask"],
    }


def infer_e28_from_eeg_dict(
    feats: Dict[str, Any],
    locked_v2_cfg: Dict[str, Any],
    e28_cfg: Optional[E28Config] = None,
    *,
    enable_sed_zone_emg: bool = True,
    use_e28_curves: bool = True,
    use_e28_fusion: bool = True,
    fallback_e27_cfg: Optional[DualChannelFusionConfig] = None,
) -> Dict[str, Any]:
    """End-to-end E28 white-box inference strictly from an EEG-only feature dictionary."""
    from .inference_pipeline import infer_v2_from_eeg_dict

    v2_out = infer_v2_from_eeg_dict(feats, locked_v2_cfg, return_internals=True)
    return infer_e28_from_v2_outputs(
        feats,
        v2_out,
        locked_v2_cfg,
        e28_cfg,
        enable_sed_zone_emg=enable_sed_zone_emg,
        use_e28_curves=use_e28_curves,
        use_e28_fusion=use_e28_fusion,
        fallback_e27_cfg=fallback_e27_cfg,
    )


def infer_e28_from_vital_file(
    vf,
    locked_v2_cfg: Dict[str, Any],
    e28_cfg: Optional[E28Config] = None,
    *,
    case_id: int = 0,
) -> Dict[str, Any]:
    """Run end-to-end E28 inference from an opened VitalFile (reads ONLY EEG1_WAV and EEG2_WAV)."""
    from .inference_pipeline import extract_eeg_only_feature_dict

    trk_e1 = vf.find_track("BIS/EEG1_WAV")
    trk_e2 = vf.find_track("BIS/EEG2_WAV")
    macro_gap_s = float(locked_v2_cfg["ingest"]["macro_gap_s"])
    d = extract_eeg_only_feature_dict(trk_e1, trk_e2, float(vf.dtstart), case_id=case_id, macro_gap_s=macro_gap_s)
    out = infer_e28_from_eeg_dict(d, locked_v2_cfg, e28_cfg)
    out["features"] = d
    return out
