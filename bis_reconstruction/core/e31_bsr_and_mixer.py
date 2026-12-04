"""E31-C & E31-D White-Box Adaptive BSR, Cortical Safeguard, and Artifact-Memory Mixer.

Builds strictly atop the frozen E28 / Connor / OpenBSR white-box building blocks
(without modifying any locked E30 core file SHA256 hashes):
  1. E31-C Single-Channel Adaptive BSR Refinement:
     - Online active cortical RMS baseline (`std_base`) preventing naturally
       attenuated forehead montages (`std_base < max_attenuated_base_uv`) from
       falsely triggering burst suppression in non-deep anesthesia.
     - Causal awake-recovery hangover decay releasing stale 63s trailing BSR once
       sustained non-suppressed active awake/light EEG returns (`c1`, `c2`, `std`).
  2. E31-D Re-calibrated Micro-BSR Transition & Transient Artifact-Memory Damping:
     - Smooth non-cliff BSR curve (`bsr_c2_drop`, `bsr_c2_scale`, `bsr_gamma`, `bsr_slope`)
       fitted on Train 658 to prevent <2% micro-BSR noise from collapsing C2 while
       improving genuine BSR tracking.
     - Asymmetric upward EMA smoothing weighted strictly by non-hard-bad transient
       artifact memory (`pen_mem`, `art_mem`), excluding `hard_bad` frames already
       purged by E30-D `clean_fifo` so electrocautery recovery stays instantaneous.
  3. E31-C Arbitration-Layer Cortical Integrity Guard:
     - Evaluated strictly after single-channel computation in the dual-channel arbiter
       to neutralize uncorroborated high BSR on a fallback channel when the primary
       channel remains physically connected with active non-suppressed cortical delta.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from .e28_pipeline import E28SedZoneEmgConfig, apply_sed_zone_emg_compensation
from .mixer_e14 import E14CalibConstants
from .mixer_original import CONNOR_CONSTANTS, piecewise, scurve
from .openbsr import compute_clean_bsr_from_map, compute_segment_boundaries
from .output_timing import causal_ema


@dataclass(frozen=True)
class E31BSRAndMixerConfig:
    """Train-658 calibrated parameters for E31-C BSR refinement & E31-D mixer."""

    # E31-C Adaptive amplitude baseline & awake BSR hangover release
    bsr_low_amp_guard_enabled: bool = True
    bsr_std_base_tau_sec: float = 150.0
    bsr_attenuated_base_max_uv: float = 8.5
    bsr_rel_std_suppress_guard: float = 0.72
    bsr_min_phys_std_uv: float = 2.5
    bsr_nondeep_c2_floor_db: float = -24.5

    bsr_awake_clear_enabled: bool = True
    bsr_awake_clear_epochs: int = 16
    bsr_awake_c1_min_db: float = -14.5
    bsr_awake_c2_min_db: float = -19.5
    bsr_awake_std_min_uv: float = 5.0
    bsr_awake_decay_factor: float = 0.65

    # E31-C Arbitration-layer cortical integrity guard on backup high BSR
    cortical_fallback_bsr_guard_enabled: bool = True
    cortical_backup_bsr_min_pct: float = 12.0
    cortical_pri_bsr_max_pct: float = 3.0
    cortical_pri_std_min_uv: float = 5.0
    cortical_pri_lf_min: float = 0.35
    cortical_pri_c2_min_db: float = -24.5

    # E31-D BSR curve constants calibrated strictly on Train 658
    bsr_c2_drop: float = 10.5
    bsr_c2_scale: float = 2.8
    bsr_gamma: float = 1.8
    bsr_slope: float = 0.58

    # E31-D Sub-failed transient artifact-memory asymmetric output smoothing
    enable_transient_art_damping: bool = True
    art_pen_tau_sec: float = 35.0
    art_cnt_tau_sec: float = 30.0
    art_pen_thresh: float = 8.5
    art_pen_span: float = 14.0
    art_cnt_thresh: float = 0.07
    art_cnt_span: float = 0.16
    art_c2_awake_fade_db: float = -18.5
    art_c2_awake_span_db: float = 4.0
    art_extra_up_tau_sec: float = 20.0
    output_ema_tau_sec: float = 2.5


def compute_active_std_baseline(
    std_arr: np.ndarray,
    ob_map: np.ndarray,
    hard_bad: np.ndarray,
    lf_frac: np.ndarray,
    hf_frac: np.ndarray,
    c2_vals: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    tau_sec: float = 150.0,
) -> np.ndarray:
    """Compute strictly causal per-channel active EEG RMS baseline (in uV)."""
    n = len(std_arr)
    base = np.full(n, np.nan, dtype=np.float64)
    alpha = 1.0 - float(np.exp(-0.5 / max(tau_sec, 1.0)))

    std_l = np.asarray(std_arr, dtype=np.float64).tolist()
    ob_l = np.asarray(ob_map, dtype=bool).tolist()
    hb_l = np.asarray(hard_bad, dtype=bool).tolist()
    lf_l = np.asarray(lf_frac, dtype=np.float64).tolist()
    hf_l = np.asarray(hf_frac, dtype=np.float64).tolist()
    c2_l = np.asarray(c2_vals, dtype=np.float64).tolist()

    for s, e in zip(starts, ends):
        ema = np.nan
        for i in range(int(s), int(e)):
            v = std_l[i]
            if (
                np.isfinite(v)
                and (not hb_l[i])
                and (not ob_l[i])
                and np.isfinite(lf_l[i])
                and lf_l[i] >= 0.25
                and np.isfinite(hf_l[i])
                and hf_l[i] <= 0.12
                and np.isfinite(c2_l[i])
                and c2_l[i] >= -26.5
                and v >= 1.5
            ):
                if not np.isfinite(ema):
                    ema = float(v)
                else:
                    v_clamp = min(max(float(v), 0.4 * ema), 2.0 * ema)
                    ema = (1.0 - alpha) * ema + alpha * v_clamp
            base[i] = ema
    return base


def refine_single_channel_bsr_e31(
    ob_map: np.ndarray,
    bsr_e30d: np.ndarray,
    hard_bad: np.ndarray,
    std_v: np.ndarray,
    lf_v: np.ndarray,
    hf_v: np.ndarray,
    c1_v: np.ndarray,
    c2_v: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    cfg: E31BSRAndMixerConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply E31-C surgical BSR refinements strictly within one isolated channel."""
    ob_b = np.asarray(ob_map, dtype=bool)
    hb_b = np.asarray(hard_bad, dtype=bool)
    std_a = np.asarray(std_v, dtype=np.float64)
    c1_a = np.asarray(c1_v, dtype=np.float64)
    c2_a = np.asarray(c2_v, dtype=np.float64)
    bsr_in = np.asarray(bsr_e30d, dtype=np.float64)

    std_base = compute_active_std_baseline(
        std_a, ob_b, hb_b, lf_v, hf_v, c2_a, starts, ends, tau_sec=cfg.bsr_std_base_tau_sec
    )

    if cfg.bsr_low_amp_guard_enabled:
        low_amp_fp = (
            ob_b
            & np.isfinite(std_base)
            & (std_base < cfg.bsr_attenuated_base_max_uv)
            & np.isfinite(std_a)
            & (std_a > cfg.bsr_min_phys_std_uv)
            & (std_a > cfg.bsr_rel_std_suppress_guard * std_base)
            & np.isfinite(c2_a)
            & (c2_a > cfg.bsr_nondeep_c2_floor_db)
        )
        ob_refined = ob_b & (~low_amp_fp)
        bsr_clean = compute_clean_bsr_from_map(ob_refined, hb_b, starts, ends, win_epochs=126, exclude_invalid=True)
        # Preserve E30-D step-collapse isolation upper bound
        bsr_out = np.minimum(bsr_clean, bsr_in)
    else:
        ob_refined = ob_b.copy()
        bsr_out = bsr_in.copy()

    if cfg.bsr_awake_clear_enabled:
        decayed = bsr_out.copy()
        ob_l = ob_refined.tolist()
        hb_l = hb_b.tolist()
        c1_l = c1_a.tolist()
        c2_l = c2_a.tolist()
        std_l = std_a.tolist()
        req = max(1, int(cfg.bsr_awake_clear_epochs))
        fac_step = float(cfg.bsr_awake_decay_factor)
        for s, e in zip(starts, ends):
            calm_cnt = 0
            fac = 1.0
            for i in range(int(s), int(e)):
                awake_act = (
                    (not ob_l[i])
                    and (not hb_l[i])
                    and np.isfinite(c1_l[i])
                    and (c1_l[i] > cfg.bsr_awake_c1_min_db)
                    and np.isfinite(c2_l[i])
                    and (c2_l[i] > cfg.bsr_awake_c2_min_db)
                    and np.isfinite(std_l[i])
                    and (std_l[i] >= cfg.bsr_awake_std_min_uv)
                )
                if awake_act:
                    calm_cnt += 1
                    if calm_cnt >= req:
                        fac *= fac_step
                else:
                    calm_cnt = 0
                    fac = 1.0
                decayed[i] = bsr_out[i] * fac
        bsr_out = decayed

    return bsr_out, ob_refined, std_base


def _eval_general_curve(
    c2_in: np.ndarray,
    y_m60: float,
    y_m30: float,
    right_emax: float,
    right_x50: float,
    right_xwidth: float,
    split_c2: float,
) -> np.ndarray:
    z_split = np.clip((split_c2 - right_x50) / right_xwidth, -500.0, 500.0)
    z_cur = np.clip((c2_in - right_x50) / right_xwidth, -500.0, 500.0)
    s_split = 1.0 / (1.0 + np.exp(z_split))
    s_cur = 1.0 / (1.0 + np.exp(z_cur))
    right = right_emax * (s_split - s_cur)
    slope_left = (y_m30 - y_m60) / (split_c2 - CONNOR_CONSTANTS.gen_left_xp[0])
    left = y_m30 + slope_left * (c2_in - split_c2)
    return np.where(np.isnan(c2_in), np.nan, np.where(c2_in < split_c2, left, y_m30 + right))


def compute_e31_mixer(
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    bsr: np.ndarray,
    p47: np.ndarray,
    ec: E14CalibConstants,
    emg_cfg: E28SedZoneEmgConfig,
    e31_cfg: E31BSRAndMixerConfig,
) -> Dict[str, np.ndarray]:
    """Evaluate E31-D white-box mixer with recalibrated BSR transition constants."""
    c1v = np.asarray(c1, dtype=np.float64)
    c2v = np.asarray(c2, dtype=np.float64)
    c3v = np.asarray(c3, dtype=np.float64)
    bsrv = np.asarray(bsr, dtype=np.float64)
    p47_arr = np.asarray(p47, dtype=np.float64)

    c1_adj, c2_adj, emg_sed = apply_sed_zone_emg_compensation(
        c1v, c2v, bsrv, p47_arr, ec.tau_emg_db, ec.emg_excess_cap_db, emg_cfg
    )

    p47_clean = np.where(np.isfinite(p47_arr), p47_arr, ec.tau_emg_db)
    emg_ex = np.clip(p47_clean - ec.tau_emg_db, 0.0, ec.emg_excess_cap_db)
    c1_e = c1_adj - ec.k_emg_c1 * emg_ex
    c2_e = c2_adj - ec.k_emg_c2 * emg_ex

    bsr_pos = np.maximum(np.where(np.isfinite(bsrv), bsrv, 0.0), 0.0)
    c2_eff = c2_e - float(e31_cfg.bsr_c2_drop) * (bsr_pos / (bsr_pos + max(float(e31_cfg.bsr_c2_scale), 1e-6)))
    c2_eff = np.where(np.isnan(bsrv), np.nan, c2_eff)

    sed = scurve(c1_e, ec.sed_eo, ec.sed_emax, ec.sed_x50, ec.sed_xwidth)

    bsr_non_sup = np.clip(1.0 - bsr_pos / 2.0, 0.0, 1.0)
    c3_safe = np.where(np.isfinite(c3v), c3v, ec.c3_gen_ref)
    c3_dev = np.clip(c3_safe - ec.c3_gen_ref, -6.0, 10.0)
    c1_safe = np.where(np.isfinite(c1_e), c1_e, ec.c1_gen_ref)
    c1_dev = np.clip(c1_safe - ec.c1_gen_ref, -8.0, 6.0)
    c2_gen_v2 = c2_eff - ec.k_c3_gen * c3_dev - ec.k_c1_gen * c1_dev
    gen_v2 = _eval_general_curve(
        c2_gen_v2, ec.gen_y_m60, ec.gen_y_m30, ec.gen_right_emax, ec.gen_right_x50, ec.gen_right_xwidth, ec.gen_split_c2
    )
    gen_b = _eval_general_curve(
        c2_eff,
        -16.21462107729205,
        41.836883059963625,
        54.80417105558765,
        -25.072596484025535,
        3.427559343049065,
        -30.0,
    )
    gen = bsr_non_sup * gen_v2 + (1.0 - bsr_non_sup) * gen_b

    raw_w = piecewise(c3v, CONNOR_CONSTANTS.gw_xp, CONNOR_CONSTANTS.gw_yp)
    gw_temp_eff = bsr_non_sup * ec.gw_gate_temp + (1.0 - bsr_non_sup) * 1.5
    gate = 1.0 / (1.0 + np.exp(np.clip((gen - sed) / np.maximum(gw_temp_eff, 1e-6), -60.0, 60.0)))
    gw = np.where(np.isnan(c3v) | np.isnan(gen) | np.isnan(sed), np.nan, raw_w * gate)

    comp = piecewise(sed * (1.0 - gw) + gen * gw, CONNOR_CONSTANTS.out_xp, CONNOR_CONSTANTS.out_yp)

    bsr_s = np.clip(50.0 - float(e31_cfg.bsr_slope) * bsrv, 0.0, 50.0)
    frac = np.clip(bsrv / 50.0, 0.0, 1.0)
    bsr_w = 1.0 - np.power(1.0 - frac, float(e31_cfg.bsr_gamma))
    bsr_s = np.where(np.isnan(bsrv), np.nan, bsr_s)
    bsr_w = np.where(np.isnan(bsrv), np.nan, bsr_w)
    out = comp * (1.0 - bsr_w) + bsr_s * bsr_w
    out = np.where(np.isfinite(bsrv) & (bsrv >= 50.0), bsr_s, out)

    return {
        "sedation": sed,
        "general": gen,
        "general_weight": gw,
        "compressed_base": comp,
        "bsr_score": bsr_s,
        "bsr_weight": bsr_w,
        "emg_sed_reduction": emg_sed,
        "final": out,
    }


def compute_transient_artifact_weight(
    q_inst: np.ndarray,
    hard_bad: np.ndarray,
    is_transient: np.ndarray,
    c2_held: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    cfg: E31BSRAndMixerConfig,
) -> np.ndarray:
    """Compute strictly sub-failed transient artifact memory weight in [0, 1].

    Excludes `hard_bad` epochs because E30-D `clean_fifo` already removes them from
    the spectral window, preserving rapid post-electrocautery recovery.
    """
    if not cfg.enable_transient_art_damping:
        return np.zeros(len(q_inst), dtype=np.float64)

    hb = np.asarray(hard_bad, dtype=bool)
    qi = np.asarray(q_inst, dtype=np.float64)
    tr = np.asarray(is_transient, dtype=bool)
    c2 = np.asarray(c2_held, dtype=np.float64)

    non_hb_pen = np.where(hb | (~np.isfinite(qi)), 0.0, np.maximum(100.0 - qi, 0.0))
    non_hb_tr = np.where((~hb) & (tr | (np.isfinite(qi) & (qi < 80.0))), 1.0, 0.0)

    pen_mem = causal_ema(non_hb_pen, caseid, seg, tau_sec=float(cfg.art_pen_tau_sec))
    cnt_mem = causal_ema(non_hb_tr, caseid, seg, tau_sec=float(cfg.art_cnt_tau_sec))

    w_pen = np.clip((pen_mem - cfg.art_pen_thresh) / max(cfg.art_pen_span, 1e-6), 0.0, 1.0)
    w_cnt = np.clip((cnt_mem - cfg.art_cnt_thresh) / max(cfg.art_cnt_span, 1e-6), 0.0, 1.0)
    sub_awake = np.clip((cfg.art_c2_awake_fade_db - np.where(np.isfinite(c2), c2, -25.0)) / max(cfg.art_c2_awake_span_db, 1e-6), 0.0, 1.0)
    return np.maximum(w_pen, w_cnt) * sub_awake


def apply_asymmetric_artifact_ema(
    x: np.ndarray,
    art_weight: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    base_tau_sec: float = 2.5,
    extra_up_tau_sec: float = 20.0,
) -> np.ndarray:
    """Causal EMA applying slower upward damping only when transient artifact memory is active."""
    x_arr = np.asarray(x, dtype=np.float64)
    aw_arr = np.asarray(art_weight, dtype=np.float64)
    if float(extra_up_tau_sec) <= 0.0 or not np.any(aw_arr > 0.0):
        return causal_ema(x_arr, caseid, seg, tau_sec=base_tau_sec)

    n = len(x_arr)
    out = np.full(n, np.nan, dtype=np.float64)
    starts, ends = compute_segment_boundaries(caseid, seg)
    a_base = 1.0 - float(np.exp(-0.5 / max(base_tau_sec, 0.05)))
    x_l = x_arr.tolist()
    aw_l = aw_arr.tolist()

    for s, e in zip(starts, ends):
        ema = np.nan
        for i in range(int(s), int(e)):
            v = x_l[i]
            if not np.isfinite(v):
                ema = np.nan
                out[i] = np.nan
                continue
            aw = aw_l[i]
            if not np.isfinite(ema):
                ema = v
            else:
                if (v > ema) and np.isfinite(aw) and (aw > 0.0):
                    tau = base_tau_sec + extra_up_tau_sec * aw
                    a = 1.0 - float(np.exp(-0.5 / max(tau, 0.05)))
                else:
                    a = a_base
                ema = (1.0 - a) * ema + a * v
            out[i] = ema
    return out
