"""Strict Connor 2022 Table 1 OpenIBIS Mixer implementation (Evidence Level A).

Source:
    Connor CW (2022). Open Reimplementation of the BIS Algorithms for Depth of
    Anesthesia. Anesthesia & Analgesia, 135(4), 855-864. Table 1 (PMC9481655).

This module contains ZERO E6/E9/E10 empirical calibration constants and must
reproduce MATLAB ``openibis_reference.m`` mixer() to machine precision.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class ConnorMixerConstants:
    """Immutable Connor 2022 Table 1 constants (Evidence Level A)."""

    sed_eo: float = 104.4
    sed_emax: float = 49.4
    sed_x50: float = -13.9
    sed_xwidth: float = 5.29

    gen_left_xp: tuple[float, float] = (-60.89, -30.0)
    gen_left_yp: tuple[float, float] = (-40.0, 43.1)
    gen_right_eo: float = 61.3
    gen_right_emax: float = 72.6
    gen_right_x50: float = -24.0
    gen_right_xwidth: float = 3.55
    gen_split_c2: float = -30.0

    gw_xp: tuple[float, float] = (0.0, 5.0)
    gw_yp: tuple[float, float] = (0.5, 1.0)

    bsr_score_xp: tuple[float, float] = (0.0, 100.0)
    bsr_score_yp: tuple[float, float] = (50.0, 0.0)

    bsr_weight_xp: tuple[float, float] = (10.0, 50.0)
    bsr_weight_yp: tuple[float, float] = (0.0, 1.0)

    out_xp: tuple[float, float, float, float] = (-40.0, 10.0, 97.0, 110.0)
    out_yp: tuple[float, float, float, float] = (0.0, 10.0, 97.0, 100.0)


CONNOR_CONSTANTS = ConnorMixerConstants()


def scurve(x: np.ndarray | float, eo: float, emax: float, x50: float, xwidth: float) -> np.ndarray:
    """Logistic S-curve: Eo - Emax / (1 + exp((x - x50) / xwidth))."""
    arr = np.asarray(x, dtype=np.float64)
    z = np.clip((arr - x50) / xwidth, -500.0, 500.0)
    return eo - emax / (1.0 + np.exp(z))


def scurve_derivative(x: np.ndarray | float, emax: float, x50: float, xwidth: float) -> np.ndarray:
    """Analytical first derivative d(scurve)/dx with respect to input x."""
    arr = np.asarray(x, dtype=np.float64)
    z = np.clip((arr - x50) / xwidth, -500.0, 500.0)
    ez = np.exp(z)
    denom = 1.0 + ez
    return (emax / xwidth) * (ez / (denom * denom))


def piecewise(x: np.ndarray | float, xp: tuple[float, ...] | np.ndarray, yp: tuple[float, ...] | np.ndarray) -> np.ndarray:
    """Clamped piecewise-linear interpolation matching MATLAB bound + interp1."""
    arr = np.asarray(x, dtype=np.float64)
    xp_arr = np.asarray(xp, dtype=np.float64)
    yp_arr = np.asarray(yp, dtype=np.float64)
    bounded = np.clip(arr, xp_arr[0], xp_arr[-1])
    out = np.interp(bounded, xp_arr, yp_arr)
    return np.where(np.isnan(arr), np.nan, out)


def sedation_score_orig(c1: np.ndarray) -> np.ndarray:
    """Original Connor 2022 SedationScore from C1."""
    k = CONNOR_CONSTANTS
    return scurve(c1, k.sed_eo, k.sed_emax, k.sed_x50, k.sed_xwidth)


def general_score_orig(c2: np.ndarray) -> np.ndarray:
    """Original Connor 2022 GeneralScore from C2."""
    k = CONNOR_CONSTANTS
    c2_arr = np.asarray(c2, dtype=np.float64)
    base = piecewise(c2_arr, k.gen_left_xp, k.gen_left_yp)
    right = scurve(c2_arr, k.gen_right_eo, k.gen_right_emax, k.gen_right_x50, k.gen_right_xwidth)
    # Match MATLAB semantics strictly: when c2 is NaN, propagate NaN
    active_right = np.where(c2_arr >= k.gen_split_c2, right, 0.0)
    return np.where(np.isnan(c2_arr), np.nan, base + active_right)


def bsr_score_orig(bsr: np.ndarray) -> np.ndarray:
    """Original Connor 2022 BSR score from BSR percentage [0, 100]."""
    k = CONNOR_CONSTANTS
    return piecewise(bsr, k.bsr_score_xp, k.bsr_score_yp)


def bsr_weight_orig(bsr: np.ndarray) -> np.ndarray:
    """Original Connor 2022 linear BSR weight ramp on [10, 50]."""
    k = CONNOR_CONSTANTS
    return piecewise(bsr, k.bsr_weight_xp, k.bsr_weight_yp)


def general_weight_orig(c3: np.ndarray, gen: np.ndarray, sed: np.ndarray) -> np.ndarray:
    """Original Connor 2022 dynamic branch gating and C3 interpolation weight."""
    k = CONNOR_CONSTANTS
    raw_w = piecewise(c3, k.gw_xp, k.gw_yp)
    active = np.asarray(gen < sed, dtype=np.float64)
    return np.where(np.isnan(c3) | np.isnan(gen) | np.isnan(sed), np.nan, raw_w * active)


def mixer_connor_original(c1: np.ndarray, c2: np.ndarray, c3: np.ndarray, bsr: np.ndarray) -> Dict[str, np.ndarray]:
    """Strict Connor 2022 Table 1 mixer returning all intermediate signals and final index.

    Returns:
        dict with keys: ``sedation``, ``general``, ``branch_gen_active``,
        ``general_weight``, ``mixed_base``, ``compressed_base``, ``bsr_score``,
        ``bsr_weight``, ``final``.
    """
    k = CONNOR_CONSTANTS
    c1_arr = np.asarray(c1, dtype=np.float64)
    c2_arr = np.asarray(c2, dtype=np.float64)
    c3_arr = np.asarray(c3, dtype=np.float64)
    bsr_arr = np.asarray(bsr, dtype=np.float64)

    sed = sedation_score_orig(c1_arr)
    gen = general_score_orig(c2_arr)
    branch_active = gen < sed
    gw = general_weight_orig(c3_arr, gen, sed)
    mixed_base = (sed * (1.0 - gw)) + (gen * gw)
    compressed_base = piecewise(mixed_base, k.out_xp, k.out_yp)
    bsr_s = bsr_score_orig(bsr_arr)
    bsr_w = bsr_weight_orig(bsr_arr)
    final = compressed_base * (1.0 - bsr_w) + bsr_s * bsr_w

    return {
        "sedation": sed,
        "general": gen,
        "branch_gen_active": branch_active,
        "general_weight": gw,
        "mixed_base": mixed_base,
        "compressed_base": compressed_base,
        "bsr_score": bsr_s,
        "bsr_weight": bsr_w,
        "final": final,
    }


def analyze_c2_boundary_orig(eps: float = 1e-6) -> Dict[str, float]:
    """Evaluate exact Connor 2022 GeneralScore left/right values & slopes at C2 = -30."""
    k = CONNOR_CONSTANTS
    c_left = k.gen_split_c2 - eps
    c_right = k.gen_split_c2 + eps
    g_left_anchor = k.gen_left_yp[1]
    g_right_limit = k.gen_left_yp[1] + float(
        scurve(k.gen_split_c2, k.gen_right_eo, k.gen_right_emax, k.gen_right_x50, k.gen_right_xwidth)
    )
    slope_left = (k.gen_left_yp[1] - k.gen_left_yp[0]) / (k.gen_left_xp[1] - k.gen_left_xp[0])
    slope_right = float(
        scurve_derivative(k.gen_split_c2, k.gen_right_emax, k.gen_right_x50, k.gen_right_xwidth)
    )
    return {
        "c2_split": k.gen_split_c2,
        "g_left_at_minus30": float(g_left_anchor),
        "g_right_at_minus30": float(g_right_limit),
        "jump_at_minus30": float(g_right_limit - g_left_anchor),
        "slope_left": float(slope_left),
        "slope_right": float(slope_right),
        "slope_ratio_right_over_left": float(slope_right / slope_left),
        "g_eps_left": float(general_score_orig(np.array([c_left]))[0]),
        "g_eps_right": float(general_score_orig(np.array([c_right]))[0]),
    }
