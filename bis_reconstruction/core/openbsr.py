"""E13 Deterministic OpenBSR Finite-State Machine & Isoelectric Spectral Hold.

Strict pure-DSP / rule-based state machine separating:
  0: STATE_USABLE_NON_SUPPRESSED  (valid EEG, not suppressed)
  1: STATE_VALID_SUPPRESSION      (valid EEG classified suppressed by OpenBSR)
  2: STATE_SUSTAINED_ISOELECTRIC  (30s spectral buffer empty: valid_psd_cnt == 0)
  3: STATE_INVALID_ARTIFACT       (flatline / rail / hard spike artifact excluded from BSR)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy import signal

STATE_USABLE_NON_SUPPRESSED = 0
STATE_VALID_SUPPRESSION = 1
STATE_SUSTAINED_ISOELECTRIC = 2
STATE_INVALID_ARTIFACT = 3


def compute_segment_boundaries(caseid: np.ndarray, seg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return slice indices [starts, ends) where (caseid, seg) remain constant."""
    n = len(caseid)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    chg = np.flatnonzero((caseid[1:] != caseid[:-1]) | (seg[1:] != seg[:-1])) + 1
    starts = np.r_[0, chg]
    ends = np.r_[chg, n]
    return starts, ends


def causal_hold_last_valid(values: np.ndarray, starts: np.ndarray, ends: np.ndarray, max_hold_epochs: int = 240) -> np.ndarray:
    """Within each segment, forward-fill last finite spectral value across sustained-suppression NaNs."""
    out = values.astype(np.float64, copy=True)
    for s, e in zip(starts, ends):
        sub = out[s:e]
        last_val = np.nan
        age = 0
        for i in range(len(sub)):
            v = sub[i]
            if np.isfinite(v):
                last_val = v
                age = 0
            elif np.isfinite(last_val) and age < max_hold_epochs:
                sub[i] = last_val
                age += 1
    return out


def compute_clean_bsr_from_map(
    sup_map: np.ndarray,
    invalid_mask: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    win_epochs: int = 126,
    exclude_invalid: bool = True,
) -> np.ndarray:
    """Recompute causal 63s (126 x 0.5s) BSR% excluding hard artifact / disconnect frames."""
    n = len(sup_map)
    out = np.zeros(n, dtype=np.float64)
    clean_sup = (sup_map & (~invalid_mask)) if exclude_invalid else sup_map
    valid_denom = (~invalid_mask) if exclude_invalid else np.ones(n, dtype=bool)

    for s, e in zip(starts, ends):
        m = e - s
        if m == 0:
            continue
        cs_sup = np.r_[0, np.cumsum(clean_sup[s:e].astype(np.int64))]
        cs_den = np.r_[0, np.cumsum(valid_denom[s:e].astype(np.int64))]
        idx = np.arange(m)
        lo = np.maximum(0, idx - (win_epochs - 1))
        num = cs_sup[idx + 1] - cs_sup[lo]
        den = cs_den[idx + 1] - cs_den[lo]
        # When >50% of trailing window is invalid, report unweighted valid fraction floored gently
        out[s:e] = np.where(den > 0, 100.0 * num / np.maximum(den, 1), 0.0)
    return out


def run_openbsr_state_machine(
    caseid: np.ndarray,
    seg: np.ndarray,
    openbsr_map: np.ndarray,
    openbsr_raw: np.ndarray,
    valid_psd_cnt: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    invalid_bsr_mask: np.ndarray | None = None,
    hold_isoelectric: bool = True,
    max_hold_epochs: int = 240,
) -> Dict[str, np.ndarray]:
    """Execute deterministic OpenBSR state machine returning cleaned BSR, states, and held C1/C2/C3."""
    starts, ends = compute_segment_boundaries(caseid, seg)
    if invalid_bsr_mask is None:
        invalid_bsr_mask = np.zeros(len(caseid), dtype=bool)

    bsr_clean = compute_clean_bsr_from_map(
        openbsr_map, invalid_bsr_mask, starts, ends, win_epochs=126, exclude_invalid=True
    )

    state = np.full(len(caseid), STATE_USABLE_NON_SUPPRESSED, dtype=np.int8)
    state[openbsr_map & (~invalid_bsr_mask)] = STATE_VALID_SUPPRESSION
    state[valid_psd_cnt == 0] = STATE_SUSTAINED_ISOELECTRIC
    state[invalid_bsr_mask] = STATE_INVALID_ARTIFACT

    if hold_isoelectric:
        c1_h = causal_hold_last_valid(c1, starts, ends, max_hold_epochs=max_hold_epochs)
        c2_h = causal_hold_last_valid(c2, starts, ends, max_hold_epochs=max_hold_epochs)
        c3_h = causal_hold_last_valid(c3, starts, ends, max_hold_epochs=max_hold_epochs)
    else:
        c1_h, c2_h, c3_h = c1.astype(np.float64), c2.astype(np.float64), c3.astype(np.float64)

    return {
        "state": state,
        "bsr_clean": bsr_clean,
        "bsr_raw": openbsr_raw.astype(np.float64),
        "C1_held": c1_h,
        "C2_held": c2_h,
        "C3_held": c3_h,
    }


@dataclass(frozen=True)
class OpenBSRE24Config:
    """Deterministic E24 OpenBSR onset & false-trigger suppression configuration."""

    hf_fp_c2_thresh_db: float = -13.5
    hf_fp_c3_max_db: float = 1.0
    unilateral_fp_bsr_max_pct: float = 2.5
    unilateral_fp_c2_thresh_db: float = -16.5
    unilateral_other_std_min_uv: float = 10.0
    fast_onset_tau_sec: float = 20.0
    fast_onset_blend_weight: float = 0.06
    fast_onset_bsr_cap_pct: float = 12.0


def filter_min_sup_run(
    sup_map: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    min_run_epochs: int = 2,
) -> np.ndarray:
    """Retain suppression runs of at least ``min_run_epochs`` consecutive 0.5s epochs."""
    if min_run_epochs <= 1:
        return sup_map.astype(bool, copy=True)
    out = np.zeros(len(sup_map), dtype=bool)
    k = int(min_run_epochs)
    for s, e in zip(starts, ends):
        sub = sup_map[s:e]
        if len(sub) < k or not np.any(sub):
            continue
        edges = np.diff(np.r_[False, sub, False].astype(np.int8))
        rs = np.flatnonzero(edges == 1)
        re = np.flatnonzero(edges == -1)
        for a, b in zip(rs, re):
            if (b - a) >= k:
                out[s + a : s + b] = True
    return out


def _causal_ema_segments(
    y: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    tau_sec: float,
    dt_sec: float = 0.5,
) -> np.ndarray:
    """Causal discrete EMA inside precomputed [starts, ends) segment bounds."""
    if tau_sec <= 0.0:
        return y.astype(np.float64, copy=True)
    alpha = 1.0 - float(np.exp(-dt_sec / tau_sec))
    b = np.array([alpha], dtype=np.float64)
    a = np.array([1.0, -(1.0 - alpha)], dtype=np.float64)
    out = np.zeros(len(y), dtype=np.float64)
    for s, e in zip(starts, ends):
        sub = np.asarray(y[s:e], dtype=np.float64)
        if len(sub) == 0:
            continue
        zi = np.array([sub[0] * (1.0 - alpha)], dtype=np.float64)
        out[s:e], _ = signal.lfilter(b, a, sub, zi=zi)
    return out


def refine_openbsr_e24(
    caseid: np.ndarray,
    seg: np.ndarray,
    ob1: np.ndarray,
    ob2: np.ndarray,
    bsr1_clean: np.ndarray,
    bsr2_clean: np.ndarray,
    c2_1_held: np.ndarray,
    c3_1_held: np.ndarray,
    c2_2_held: np.ndarray,
    c3_2_held: np.ndarray,
    std1: np.ndarray,
    std2: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    hb1: np.ndarray,
    hb2: np.ndarray,
    cfg: OpenBSRE24Config = OpenBSRE24Config(),
) -> Dict[str, np.ndarray]:
    """Compute E24 OpenBSR variants B1..B4 strictly from EEG features (no BIS/SR input).

    B1_Clean126: locked E13 63s trailing BSR excluding hard_bad.
    B2_MinRun2: requires >= 2 consecutive suppressed 0.5s epochs (diagnostic ablation).
    B3_FP_Gated: removes high-freq awake/sedation & unilateral contact-loss false triggers.
    B4_Hybrid_Onset_FPGated: B3 + dual-confirmed causal fast-onset EMA (tau=20s) blend.
    """
    starts, ends = compute_segment_boundaries(caseid, seg)

    # B2: >= 1.0s (2 consecutive 0.5s epochs) suppression map filter
    ob1_r2 = filter_min_sup_run(ob1, starts, ends, min_run_epochs=2)
    ob2_r2 = filter_min_sup_run(ob2, starts, ends, min_run_epochs=2)
    b1_min2 = compute_clean_bsr_from_map(ob1_r2, hb1, starts, ends, win_epochs=126, exclude_invalid=True)
    b2_min2 = compute_clean_bsr_from_map(ob2_r2, hb2, starts, ends, win_epochs=126, exclude_invalid=True)

    # B3: High-frequency awake/sedation epoch FP guard + unilateral micro-BSR attenuation
    hf_fp1 = ob1 & (c2_1_held > cfg.hf_fp_c2_thresh_db) & (c3_1_held < cfg.hf_fp_c3_max_db) & (std1 >= 8.0)
    hf_fp2 = ob2 & (c2_2_held > cfg.hf_fp_c2_thresh_db) & (c3_2_held < cfg.hf_fp_c3_max_db) & (std2 >= 8.0)
    map1_fp_clean = ob1 & (~hf_fp1)
    map2_fp_clean = ob2 & (~hf_fp2)

    b1_hf = compute_clean_bsr_from_map(map1_fp_clean, hb1, starts, ends, win_epochs=126, exclude_invalid=True)
    b2_hf = compute_clean_bsr_from_map(map2_fp_clean, hb2, starts, ends, win_epochs=126, exclude_invalid=True)

    uni_fp1 = (
        (b1_hf < cfg.unilateral_fp_bsr_max_pct)
        & v2
        & (b2_hf <= 0.0)
        & (c2_1_held > cfg.unilateral_fp_c2_thresh_db)
        & (std2 >= cfg.unilateral_other_std_min_uv)
    )
    uni_fp2 = (
        (b2_hf < (cfg.unilateral_fp_bsr_max_pct + 1.0))
        & v1
        & (b1_hf <= 0.0)
        & (c2_1_held > (cfg.unilateral_fp_c2_thresh_db - 0.5))
        & (std1 >= cfg.unilateral_other_std_min_uv)
    )
    b1_fp_gated = np.where(uni_fp1, 0.3 * b1_hf, b1_hf)
    b2_fp_gated = np.where(uni_fp2, 0.2 * b2_hf, b2_hf)

    # B4: Dual-channel confirmed low-BSR fast-onset EMA blend to cut onset FN/lag
    s1_sig = np.where(hb1, b1_fp_gated, (map1_fp_clean & (~hb1)).astype(np.float64) * 100.0)
    s2_sig = np.where(hb2, b2_fp_gated, (map2_fp_clean & (~hb2)).astype(np.float64) * 100.0)
    b1_fast = _causal_ema_segments(s1_sig, starts, ends, tau_sec=cfg.fast_onset_tau_sec)
    b2_fast = _causal_ema_segments(s2_sig, starts, ends, tau_sec=cfg.fast_onset_tau_sec)

    both_sup = (b1_fp_gated > 0.0) & (b2_fp_gated > 0.0) & (std1 < 6.0) & (std2 < 6.0)
    w_f = float(cfg.fast_onset_blend_weight)
    b1_b4 = np.where(
        both_sup & (b1_fp_gated < cfg.fast_onset_bsr_cap_pct),
        np.maximum(b1_fp_gated, (1.0 - w_f) * b1_fp_gated + w_f * b1_fast),
        b1_fp_gated,
    )
    b2_b4 = np.where(
        both_sup & (b2_fp_gated < cfg.fast_onset_bsr_cap_pct),
        np.maximum(b2_fp_gated, (1.0 - w_f) * b2_fp_gated + w_f * b2_fast),
        b2_fp_gated,
    )

    return {
        "b1_clean126": bsr1_clean,
        "b2_clean126": bsr2_clean,
        "b1_min2": b1_min2,
        "b2_min2": b2_min2,
        "b1_fp_gated": b1_fp_gated,
        "b2_fp_gated": b2_fp_gated,
        "b1_e24": b1_b4,
        "b2_e24": b2_b4,
        "hf_fp1": hf_fp1,
        "uni_fp1": uni_fp1,
    }


def compute_causal_step_collapse_bsr_map(
    sup_map: np.ndarray,
    invalid_mask: np.ndarray,
    std_2s: np.ndarray,
    lf_05_3_frac: np.ndarray,
    repeat_frac: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    win_epochs: int = 126,
    exclude_invalid: bool = True,
    min_fault_run_epochs: int = 4,
    pre_overlap_epochs: int = 4,
    pre_active_std_uv: float = 4.5,
    open_lead_lf_max: float = 0.18,
    prior_bsr_max_pct: float = 2.0,
) -> np.ndarray:
    """Recompute causal 63s BSR% removing 2s-window overlap leaks into sudden disconnect/freeze faults.

    When active EEG (max pre-onset std >= pre_active_std_uv and prior BSR < prior_bsr_max_pct)
    abruptly collapses into a sustained extreme low-amplitude/freeze fault (``ff_strict`` lasting
    >= ``min_fault_run_epochs``), the preceding ``pre_overlap_epochs`` boundary slots in the
    trailing 126-epoch ring buffer are invalidated strictly from the confirmation epoch onward
    (zero future lookahead; genuine gradual burst suppression is left untouched).
    """
    if not exclude_invalid:
        return compute_clean_bsr_from_map(
            sup_map, invalid_mask, starts, ends, win_epochs=win_epochs, exclude_invalid=False
        )

    n = len(sup_map)
    sup = np.asarray(sup_map, dtype=bool)
    hb = np.asarray(invalid_mask, dtype=bool)
    std = np.asarray(std_2s, dtype=np.float64)
    lf = np.asarray(lf_05_3_frac, dtype=np.float64)
    rep = np.asarray(repeat_frac, dtype=np.float64)

    ff_strict = hb & (
        (std < 0.25)
        | ((std < 0.90) & (lf < float(open_lead_lf_max)))
        | (rep > 0.75)
    )
    bsr_out = np.zeros(n, dtype=np.float64)
    w_len = max(1, int(win_epochs))
    min_run = max(2, int(min_fault_run_epochs))
    k_pre = max(1, int(pre_overlap_epochs))

    for s, e in zip(starts, ends):
        si = int(s)
        ei = int(e)
        m = ei - si
        if m == 0:
            continue
        # Local working copies hold causal historical ring-buffer masks up to step i
        win_sup = sup[si:ei] & (~hb[si:ei])
        win_val = ~hb[si:ei]
        ff_run = 0
        episode_guarded = False
        exit_cool = 0
        for i in range(m):
            g = si + i
            if ff_strict[g]:
                ff_run += 1
                exit_cool = 0
                if ff_run == min_run:
                    t0 = i - (min_run - 1)
                    pre_lo = max(0, t0 - k_pre)
                    if t0 > pre_lo:
                        pre_w_lo = max(0, pre_lo - w_len)
                        pre_den = int(np.sum(win_val[pre_w_lo:pre_lo]))
                        pre_num = int(np.sum(win_sup[pre_w_lo:pre_lo]))
                        pre_bsr = 100.0 * pre_num / max(pre_den, 1) if pre_den > 0 else 0.0
                        if np.nanmax(std[si + pre_lo : si + t0]) >= float(pre_active_std_uv) and pre_bsr < float(prior_bsr_max_pct):
                            win_sup[pre_lo:t0] = False
                            win_val[pre_lo:t0] = False
                            episode_guarded = True
            else:
                if episode_guarded:
                    exit_cool = 2  # causal 1.0s (2-epoch) 2s-window exit boundary guard
                    episode_guarded = False
                if exit_cool > 0:
                    win_sup[i] = False
                    win_val[i] = False
                    exit_cool -= 1
                ff_run = 0
            lo_w = max(0, i - (w_len - 1))
            den = int(np.sum(win_val[lo_w : i + 1]))
            num = int(np.sum(win_sup[lo_w : i + 1]))
            bsr_out[g] = 100.0 * num / den if den > 0 else 0.0
    return bsr_out
