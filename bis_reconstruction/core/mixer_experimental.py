"""Experimental Evidence Level C counterfactual & calibrated mixer implementations.

STRICT SEPARATION RULE:
    Every constant or modification in this module is Evidence Level C
    (empirical calibration on VitalDB training split). Never cite Level C
    functions as published commercial firmware internals.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .mixer_original import (
    CONNOR_CONSTANTS,
    analyze_c2_boundary_orig,
    bsr_score_orig,
    bsr_weight_orig,
    general_score_orig,
    general_weight_orig,
    piecewise,
    scurve,
    scurve_derivative,
    sedation_score_orig,
)


@dataclass(frozen=True)
class E63CalibConstants:
    """E6-3 fitted parameters on 658-case Train cohort (Evidence Level C)."""

    x50_sed: float = -12.56031261573585
    w_sed: float = 15.0
    x50_gen: float = -19.54405923802355
    w_gen: float = 5.383394305160548
    bsr_lo: float = 0.0
    e10_mL_k1: float = 1.5876332076562414


E63_CONSTANTS = E63CalibConstants()


def sedation_score_e6_3(c1: np.ndarray) -> np.ndarray:
    """E6-3 empirical SedationScore (Level C)."""
    k = CONNOR_CONSTANTS
    e = E63_CONSTANTS
    return scurve(c1, k.sed_eo, k.sed_emax, e.x50_sed, e.w_sed)


def general_score_e6_3(c2: np.ndarray) -> np.ndarray:
    """E6-3 empirical GeneralScore preserving original E6-3 step at C2=-30 (Level C)."""
    k = CONNOR_CONSTANTS
    e = E63_CONSTANTS
    c2_arr = np.asarray(c2, dtype=np.float64)
    base = piecewise(c2_arr, k.gen_left_xp, k.gen_left_yp)
    right = scurve(c2_arr, k.gen_right_eo, k.gen_right_emax, e.x50_gen, e.w_gen)
    active_right = np.where(c2_arr >= k.gen_split_c2, right, 0.0)
    return np.where(np.isnan(c2_arr), np.nan, base + active_right)


def general_score_e10_cont(c2: np.ndarray, m_L: float = E63_CONSTANTS.e10_mL_k1) -> np.ndarray:
    """E10 piecewise continuous GeneralScore removing C2=-30 step (Level C)."""
    k = CONNOR_CONSTANTS
    e = E63_CONSTANTS
    c2_arr = np.asarray(c2, dtype=np.float64)
    # E10 joins right S-curve smoothly at C2=-30 with controlled left linear slope m_L
    g_right_at_split = k.gen_left_yp[1] + float(
        scurve(k.gen_split_c2, k.gen_right_eo, k.gen_right_emax, e.x50_gen, e.w_gen)
    )
    left_y0 = g_right_at_split - m_L * (k.gen_split_c2 - k.gen_left_xp[0])
    left = piecewise(c2_arr, k.gen_left_xp, (left_y0, g_right_at_split))
    right = k.gen_left_yp[1] + scurve(c2_arr, k.gen_right_eo, k.gen_right_emax, e.x50_gen, e.w_gen)
    out = np.where(c2_arr < k.gen_split_c2, left, right)
    return np.where(np.isnan(c2_arr), np.nan, out)


def mixer_counterfactual(
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    paper_bsr: np.ndarray,
    open_bsr: np.ndarray,
    sed_mode: str,
    gen_mode: str,
    bsr_mode: str,
) -> Dict[str, np.ndarray]:
    """Counterfactual decomposition mixer dynamically recomputing Gen<Sed and weights.

    Args:
        sed_mode: ``'orig'`` | ``'calib_e6_3'``
        gen_mode: ``'orig'`` | ``'calib_e6_3'`` | ``'calib_e10_cont'``
        bsr_mode:
            - ``'paper_orig'``: Connor 2022 ``paper_bsr`` + orig ramp ``[10, 50]``
            - ``'openbsr_orig'``: Connor 2025 ``open_bsr`` + orig ramp ``[10, 50]``
            - ``'openbsr_e6_3'``: Connor 2025 ``open_bsr`` + E6-3 linear ``[0, 50]``
            - ``'openbsr_e9_k1'``: Connor 2025 ``open_bsr`` + E9 ``k=1`` monotone BSR fusion
    """
    k = CONNOR_CONSTANTS
    c1_arr = np.asarray(c1, dtype=np.float64)
    c2_arr = np.asarray(c2, dtype=np.float64)
    c3_arr = np.asarray(c3, dtype=np.float64)

    if sed_mode == "orig":
        sed = sedation_score_orig(c1_arr)
    elif sed_mode == "calib_e6_3":
        sed = sedation_score_e6_3(c1_arr)
    else:
        raise ValueError(f"Unknown sed_mode={sed_mode!r}")

    if gen_mode == "orig":
        gen = general_score_orig(c2_arr)
    elif gen_mode == "calib_e6_3":
        gen = general_score_e6_3(c2_arr)
    elif gen_mode == "calib_e10_cont":
        gen = general_score_e10_cont(c2_arr)
    else:
        raise ValueError(f"Unknown gen_mode={gen_mode!r}")

    branch_active = gen < sed
    gw = general_weight_orig(c3_arr, gen, sed)
    mixed_base = (sed * (1.0 - gw)) + (gen * gw)
    compressed_base = piecewise(mixed_base, k.out_xp, k.out_yp)

    if bsr_mode == "paper_orig":
        bsr = np.asarray(paper_bsr, dtype=np.float64)
        bsr_s = bsr_score_orig(bsr)
        bsr_w = bsr_weight_orig(bsr)
        final = compressed_base * (1.0 - bsr_w) + bsr_s * bsr_w
    elif bsr_mode == "openbsr_orig":
        bsr = np.asarray(open_bsr, dtype=np.float64)
        bsr_s = bsr_score_orig(bsr)
        bsr_w = bsr_weight_orig(bsr)
        final = compressed_base * (1.0 - bsr_w) + bsr_s * bsr_w
    elif bsr_mode == "openbsr_e6_3":
        bsr = np.asarray(open_bsr, dtype=np.float64)
        bsr_s = bsr_score_orig(bsr)
        bsr_w = piecewise(bsr, (0.0, 50.0), (0.0, 1.0))
        final = compressed_base * (1.0 - bsr_w) + bsr_s * bsr_w
    elif bsr_mode == "openbsr_e9_k1":
        # Exact E9 formula (Evidence Level C): exponential-decay attenuation from G down to 25 over BSR in [0, 50]
        bsr = np.asarray(open_bsr, dtype=np.float64)
        bsr_s = bsr_score_orig(bsr)
        bsr_w = piecewise(bsr, (0.0, 50.0), (0.0, 1.0))
        raw_lin = compressed_base * (1.0 - bsr_w) + bsr_s * bsr_w
        k_exp = 1.0
        frac = np.clip(bsr / 50.0, 0.0, 1.0)
        ek = np.exp(-k_exp)
        exp_decay = (np.exp(-k_exp * frac) - ek) / (1.0 - ek)
        e9_mid = 25.0 + (compressed_base - 25.0) * exp_decay
        final = np.where((bsr <= 50.0) & (compressed_base > 25.0), e9_mid, raw_lin)
        final = np.where(bsr > 50.0, bsr_s, final)
        final = np.where(np.isnan(compressed_base) | np.isnan(bsr), np.nan, final)
    elif bsr_mode == "openbsr_e9_k1_e10mono":
        # Exact E9-k1 + E10-A boundary monotonicity fix for G<=25 & BSR<=50 (Evidence Level C)
        bsr = np.asarray(open_bsr, dtype=np.float64)
        bsr_s = bsr_score_orig(bsr)
        bsr_w = piecewise(bsr, (0.0, 50.0), (0.0, 1.0))
        k_exp = 1.0
        frac = np.clip(bsr / 50.0, 0.0, 1.0)
        ek = np.exp(-k_exp)
        exp_decay = (np.exp(-k_exp * frac) - ek) / (1.0 - ek)
        e9_mid = 25.0 + (compressed_base - 25.0) * exp_decay
        g_low = np.minimum(compressed_base, bsr_s)
        final = np.where(bsr > 50.0, bsr_s, np.where(compressed_base > 25.0, e9_mid, g_low))
        final = np.where(np.isnan(compressed_base) | np.isnan(bsr), np.nan, final)
    else:
        raise ValueError(f"Unknown bsr_mode={bsr_mode!r}")

    return {
        "sedation": sed,
        "general": gen,
        "branch_gen_active": branch_active,
        "general_weight": gw,
        "mixed_base": mixed_base,
        "compressed_base": compressed_base,
        "bsr": bsr,
        "bsr_score": bsr_s,
        "bsr_weight": bsr_w,
        "final": final,
    }


def analyze_c2_boundary_comparison() -> Dict[str, Dict[str, float]]:
    """Compare Connor 2022 Original vs E6-3 vs E10 at C2 = -30."""
    k = CONNOR_CONSTANTS
    e = E63_CONSTANTS
    orig = analyze_c2_boundary_orig()

    # E6-3
    g_l_e63 = k.gen_left_yp[1]
    g_r_e63 = g_l_e63 + float(scurve(k.gen_split_c2, k.gen_right_eo, k.gen_right_emax, e.x50_gen, e.w_gen))
    slope_l_e63 = orig["slope_left"]
    slope_r_e63 = float(scurve_derivative(k.gen_split_c2, k.gen_right_emax, e.x50_gen, e.w_gen))

    # E10 continuous
    g_e10_split = g_r_e63
    slope_l_e10 = e.e10_mL_k1
    slope_r_e10 = slope_r_e63

    return {
        "connor_original_level_A": orig,
        "e6_3_calibrated_level_C": {
            "c2_split": k.gen_split_c2,
            "g_left_at_minus30": float(g_l_e63),
            "g_right_at_minus30": float(g_r_e63),
            "jump_at_minus30": float(g_r_e63 - g_l_e63),
            "slope_left": float(slope_l_e63),
            "slope_right": float(slope_r_e63),
            "slope_ratio_right_over_left": float(slope_r_e63 / slope_l_e63),
        },
        "e10_continuous_level_C": {
            "c2_split": k.gen_split_c2,
            "g_left_at_minus30": float(g_e10_split),
            "g_right_at_minus30": float(g_e10_split),
            "jump_at_minus30": 0.0,
            "slope_left": float(slope_l_e10),
            "slope_right": float(slope_r_e10),
            "slope_ratio_right_over_left": float(slope_r_e10 / slope_l_e10),
        },
    }
