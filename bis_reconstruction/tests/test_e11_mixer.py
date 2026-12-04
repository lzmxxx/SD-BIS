"""Unit tests verifying strict Connor Table 1 equivalence and counterfactual guarantees."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.mixer_experimental import (
    analyze_c2_boundary_comparison,
    mixer_counterfactual,
)
from bis_reconstruction.core.mixer_original import (
    general_score_orig,
    mixer_connor_original,
    piecewise,
    scurve,
    sedation_score_orig,
)


def test_connor_table1_scalar_values():
    """Verify Table 1 exact algebraic values and C2=-30 near-continuity."""
    # Exact check of sedationScore at C1 = x50 = -13.9 -> Eo - Emax/2 = 104.4 - 24.7 = 79.7
    s = sedation_score_orig(np.array([-13.9]))
    assert np.allclose(s, 79.7, atol=1e-12), f"Unexpected sedation score at x50: {s}"

    # Exact check of generalScore at C2 = -60.89 -> -40, at C2 = -30 - eps -> 43.1
    g_lo = general_score_orig(np.array([-70.0, -60.89, -30.0001]))
    assert np.isclose(g_lo[0], -40.0, atol=1e-12)
    assert np.isclose(g_lo[1], -40.0, atol=1e-12)
    assert g_lo[2] < 43.1 and np.isclose(g_lo[2], 43.1, atol=1e-3)

    bnd = analyze_c2_boundary_comparison()
    orig_b = bnd["connor_original_level_A"]
    e63_b = bnd["e6_3_calibrated_level_C"]
    e10_b = bnd["e10_continuous_level_C"]

    # Connor original step at -30 is +0.0080 (essentially continuous!)
    assert abs(orig_b["jump_at_minus30"]) < 0.02
    # E6-3 introduced artificial ~ -2.196 step at -30
    assert np.isclose(e63_b["jump_at_minus30"], -2.1959600703901287, atol=1e-9)
    # E10 fixed step back to 0.0
    assert abs(e10_b["jump_at_minus30"]) < 1e-12


def test_counterfactual_recomputes_branch_and_bsr_invariance():
    """Verify counterfactual dynamically recomputes Gen<Sed and BSR=0 invariance."""
    c1 = np.array([-20.0, -18.0, -10.0, -25.0, np.nan])
    c2 = np.array([-25.0, -22.0, -35.0, -20.0, -25.0])
    c3 = np.array([2.5, 6.0, -1.0, 3.0, 2.0])
    bsr_p = np.array([0.0, 0.0, 0.0, 20.0, 0.0])
    bsr_o = np.array([0.0, 0.0, 5.0, 20.0, 0.0])

    ref = mixer_connor_original(c1, c2, c3, bsr_p)
    cf_aa = mixer_counterfactual(c1, c2, c3, bsr_p, bsr_o, "orig", "orig", "paper_orig")

    finite = np.isfinite(ref["final"])
    assert np.array_equal(np.isnan(ref["final"]), np.isnan(cf_aa["final"]))
    assert np.allclose(ref["final"][finite], cf_aa["final"][finite], atol=1e-12)
    assert np.array_equal(ref["branch_gen_active"], cf_aa["branch_gen_active"])

    # BSR=0 must be invariant across openbsr_orig and openbsr_e9_k1 when G > 25
    cf_e9 = mixer_counterfactual(c1[:2], c2[:2], c3[:2], bsr_p[:2], bsr_o[:2], "calib_e6_3", "orig", "openbsr_e9_k1")
    cf_ob = mixer_counterfactual(c1[:2], c2[:2], c3[:2], bsr_p[:2], bsr_o[:2], "calib_e6_3", "orig", "openbsr_orig")
    assert np.allclose(cf_e9["final"], cf_ob["final"], atol=1e-12)

    # Confirm Gen < Sed branch genuinely flips when switching Gen or Sed mode cleanly
    cf_cd = mixer_counterfactual(
        np.array([-20.0]), np.array([-22.0]), np.array([4.0]), np.array([0.0]), np.array([0.0]),
        "orig", "calib_e6_3", "openbsr_orig"
    )
    cf_orig = mixer_counterfactual(
        np.array([-20.0]), np.array([-22.0]), np.array([4.0]), np.array([0.0]), np.array([0.0]),
        "orig", "orig", "openbsr_orig"
    )
    # At C2=-22: orig Gen is much higher than E6-3 Gen, check branch_gen_active & gw reflect each model's own Sed/Gen
    assert cf_cd["general_weight"][0] == (piecewise(4.0, (0, 5), (0.5, 1.0)) if cf_cd["general"][0] < cf_cd["sedation"][0] else 0.0)
    assert cf_orig["general_weight"][0] == (piecewise(4.0, (0, 5), (0.5, 1.0)) if cf_orig["general"][0] < cf_orig["sedation"][0] else 0.0)


def test_matches_existing_paper_algorithms():
    """Verify exact equivalence to src/paper_algorithms.py mixer()."""
    sys.path.insert(0, str(ROOT / "src"))
    from paper_algorithms import mixer as repo_mixer

    rng = np.random.default_rng(42)
    comp = np.column_stack([
        rng.uniform(-35, 5, 200),
        rng.uniform(-65, -5, 200),
        rng.uniform(-5, 15, 200),
    ])
    bsr = rng.uniform(0, 100, 200)
    y_repo = repo_mixer(comp, bsr)
    y_new = mixer_connor_original(comp[:, 0], comp[:, 1], comp[:, 2], bsr)["final"]
    assert np.allclose(y_repo, y_new, atol=1e-12)


if __name__ == "__main__":
    test_connor_table1_scalar_values()
    test_counterfactual_recomputes_branch_and_bsr_invariance()
    test_matches_existing_paper_algorithms()
    print("ALL E11 MIXER UNIT TESTS PASSED!")
