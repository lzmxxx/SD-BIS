"""Unit tests for E14 interpretable white-box mixer mathematical invariants."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.mixer_e14 import E14CalibConstants, e14_mixer
from bis_reconstruction.core.mixer_original import mixer_connor_original


def test_e14_exact_level_a_fallback():
    rng = np.random.default_rng(7)
    n = 500
    c1 = rng.uniform(-35, 0, n)
    c2 = rng.uniform(-45, -10, n)
    c3 = rng.uniform(-2, 12, n)
    bsr = rng.uniform(0, 80, n)

    orig = mixer_connor_original(c1, c2, c3, bsr)["final"]
    e14_off = e14_mixer(
        c1, c2, c3, bsr, None,
        use_emg_deconv=False, use_bsr_comp_nl=False,
        use_calibrated_curves=False, use_soft_gate=False,
    )["final"]
    assert np.allclose(orig, e14_off, equal_nan=True, atol=1e-12)


def test_e14_c0_continuity_and_monotonicity():
    cfg = E14CalibConstants()
    # Continuous across C2 = -30.0
    c2_grid = np.linspace(-45.0, -10.0, 400)
    res_c2 = e14_mixer(np.full_like(c2_grid, -20.0), c2_grid, np.full_like(c2_grid, 8.0), np.zeros_like(c2_grid), None, cfg)
    assert np.all(np.diff(res_c2["general"]) >= 0.0), "General(C2) must be monotonically non-decreasing"
    left_v = e14_mixer(np.array([-20.0]), np.array([-30.0 - 1e-6]), np.array([8.0]), np.array([0.0]), None, cfg)["general"][0]
    right_v = e14_mixer(np.array([-20.0]), np.array([-30.0 + 1e-6]), np.array([8.0]), np.array([0.0]), None, cfg)["general"][0]
    assert abs(left_v - right_v) < 1e-4, f"Discontinuity at C2=-30: {left_v} vs {right_v}"

    # Monotone Sedation(C1)
    c1_grid = np.linspace(-35.0, 2.0, 200)
    res_c1 = e14_mixer(c1_grid, np.full_like(c1_grid, -20.0), np.full_like(c1_grid, 2.0), np.zeros_like(c1_grid), None, cfg)
    assert np.all(np.diff(res_c1["sedation"]) >= 0.0), "Sedation(C1) must be monotonically non-decreasing"

    # Full-BSR isoelectric NaN immunity
    out = e14_mixer(np.array([np.nan]), np.array([np.nan]), np.array([np.nan]), np.array([75.0]), None, cfg)
    assert np.isfinite(out["final"][0]) and out["final"][0] < 15.0

    # EMG deconvolution reduces index only above tau_emg_db
    p47 = np.array([-20.0, -8.0, 2.0])
    out_emg = e14_mixer(np.full(3, -15.0), np.full(3, -24.0), np.full(3, 5.0), np.zeros(3), p47, cfg)
    assert np.isclose(out_emg["final"][0], out_emg["final"][1])
    assert out_emg["final"][2] < out_emg["final"][1]


if __name__ == "__main__":
    test_e14_exact_level_a_fallback()
    test_e14_c0_continuity_and_monotonicity()
    print("ALL E14 MIXER INVARIANT TESTS PASSED!")
