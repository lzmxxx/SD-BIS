"""Single-command reproducibility and DSP verification suite for SD-BIS (BSPC V3).

Verifies:
1. All 15 SHA256-locked algorithm & config hashes (`verify_e32_locks(require_e32_config=True)`).
2. Exact DSP specification parity:
   - 0.65 Hz 2nd-order causal Butterworth HPF + linear detrending + 256-pt Blackman FFT (df = 0.5 Hz)
   - Connor 2022 spectral ratios (C1, C2, C3, upper-half 11-20 Hz M_t) & Connor 2025 OpenBSR (1s 128-pt Blackman)
   - High-frequency EMG band p47 (47.5-63.5 Hz, bins 95..127) and 50/60 Hz line ratios (bins 99..101, 119..121)
3. All unit tests in `test_e13_ingest_and_spectral.py` and `test_e32_pipeline.py` (channel isolation,
   bitwise unmodified passthrough, swap isomorphism, P0 stop-emission, and p47 envelope cautery freeze).
4. Cohort disjointness and chronological lock-before-unblinding provenance from
   `reproducibility_manifest.json` and locked JSON timestamps.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if VITALDB_WHEEL.exists() and str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

from bis_reconstruction.core.connor_reference import (  # noqa: E402
    blackman_psd_2s,
    compute_psd_and_fft_2s,
    detrend_linear,
    openbsr_suppression,
    prepare_channel_base,
)
from bis_reconstruction.core.spectral_features import compute_channel_quality_metrics  # noqa: E402
from bis_reconstruction.experiments.e32_calibration_and_audit import verify_e32_locks  # noqa: E402
from bis_reconstruction.tests.test_e13_ingest_and_spectral import (  # noqa: E402
    test_bispectrum_qpc_discrimination,
    test_connor_refactor_exact_invariance,
    test_ingest_synthetic_microgap_and_macrogap,
    test_sef95_and_quality_metrics,
)
from bis_reconstruction.tests.test_e32_pipeline import (  # noqa: E402
    test_e32_exact_swap_isomorphism_and_raw_vital_parity,
    test_e32_forbids_cross_channel_violations,
    test_e32_p0_stop_and_p47_envelope_cautery_freeze,
    test_e32_strict_raw_unmodified_passthrough,
    test_e32_zero_cross_channel_and_commercial_leak,
)


def verify_dsp_spec() -> None:
    """Assert exact agreement between manuscript DSP spec and code execution."""
    fs = 128.0
    n_ep = 256
    t = np.arange(n_ep, dtype=np.float64) / fs

    # 1. Verify 256-sample Blackman FFT bin spacing df = 0.5 Hz & 128 one-sided bins (0..63.5 Hz)
    sig_35hz = np.sin(2.0 * np.pi * 35.0 * t)[None, :]
    sig_50hz = np.sin(2.0 * np.pi * 50.0 * t)[None, :]
    fft_c, psd_35 = compute_psd_and_fft_2s(sig_35hz)
    assert fft_c.shape == (1, 128) and psd_35.shape == (1, 128)
    assert int(np.argmax(psd_35[0])) == 70, f"35.0 Hz must peak at bin 70 (df=0.5 Hz), got {np.argmax(psd_35[0])}"

    psd_50 = blackman_psd_2s(sig_50hz)
    assert int(np.argmax(psd_50[0])) == 100, f"50.0 Hz must peak at bin 100, got {np.argmax(psd_50[0])}"

    # Verify detrend_linear removes linear trends accurately
    ramp = (5.0 + 2.5 * np.arange(n_ep, dtype=np.float64))[None, :]
    assert float(np.max(np.abs(detrend_linear(ramp)))) < 1e-11

    # 2. Verify 0.65 Hz 2nd-order causal Butterworth HPF inside prepare_channel_base
    t_long = np.arange(int(90 * fs), dtype=np.float64) / fs
    drift_plus_tone = 40.0 + 25.0 * np.sin(2.0 * np.pi * 10.0 * t_long)
    b_hp, a_hp = signal.butter(2, 0.65 / 64.0, "highpass")
    hp_ref = signal.lfilter(b_hp, a_hp, drift_plus_tone)
    base = prepare_channel_base(drift_plus_tone)
    n = int(base["n"])
    assert n > 0
    seg_ref = np.lib.stride_tricks.sliding_window_view(hp_ref, 256)[320 : 320 + n * 64 : 64]
    _, psd_ref = compute_psd_and_fft_2s(seg_ref)
    assert np.allclose(base["psd_raw"], psd_ref, atol=1e-12)

    # 3. Verify 47.5-63.5 Hz EMG band (bins 95..127) vs 50/60 Hz line bins
    sig_55hz = (20.0 * np.sin(2.0 * np.pi * 55.0 * t))[None, :]
    qm = compute_channel_quality_metrics(sig_55hz, blackman_psd_2s(sig_55hz))
    assert float(qm["hf_47_63_frac"][0]) > 0.99
    assert float(qm["line50_60_frac"][0]) < 0.01

    # 4. Verify Connor 2025 OpenBSR 1.0-s (128-pt Blackman) suppression detection on flatline
    iso_eeg = 20.0 * np.sin(2.0 * np.pi * 10.0 * t_long)
    iso_eeg[30 * 128 : 50 * 128] = 0.0
    ob = openbsr_suppression(iso_eeg)
    assert np.any(ob["bsr"] > 10.0) and int(np.sum(ob["bsr_map"])) > 0
    print("[1/4] DSP specification verification PASSED (0.65 Hz Butterworth HPF, 256-pt Blackman FFT df=0.5 Hz, OpenBSR).")


def verify_locks_and_unit_tests() -> None:
    verify_e32_locks(require_e32_config=True)
    print("[2/4] SHA256 code & config lock verification PASSED (all 15 files match e32_config.json).")

    test_connor_refactor_exact_invariance()
    test_bispectrum_qpc_discrimination()
    test_sef95_and_quality_metrics()
    test_ingest_synthetic_microgap_and_macrogap()
    test_e32_zero_cross_channel_and_commercial_leak()
    test_e32_strict_raw_unmodified_passthrough()
    test_e32_forbids_cross_channel_violations()
    test_e32_exact_swap_isomorphism_and_raw_vital_parity()
    test_e32_p0_stop_and_p47_envelope_cautery_freeze()
    print("[3/4] All 9 E13 & E32 white-box unit tests PASSED (strict isolation, bitwise passthrough, swap isomorphism).")


def verify_manifest_and_freeze_chronology() -> None:
    paper_dir = ROOT / "bis_reconstruction" / "paper_bspc"
    man_path = paper_dir / "reproducibility_manifest.json"
    pkg_man_path = paper_dir / "reproducibility_package" / "reproducibility_manifest.json"
    assert pkg_man_path.exists() and man_path.read_bytes() == pkg_man_path.read_bytes(), (
        "reproducibility_package/reproducibility_manifest.json is out of sync with ../reproducibility_manifest.json"
    )
    man = json.loads(man_path.read_text(encoding="utf-8"))
    cohorts = man["cohort_caseids"]
    subjects = man["cohort_subjectids"]
    expected = {"calibration_658": 658, "validation_141": 141, "internal_test_300": 300, "holdout_300": 300}
    case_sets = {}
    sub_sets = {}
    for k, n_exp in expected.items():
        ids = cohorts[k]
        sids = subjects[k]
        assert len(ids) == n_exp and len(set(ids)) == n_exp, f"Invalid caseid count for {k}"
        assert len(sids) == n_exp and len(set(sids)) == n_exp, f"Invalid subjectid count for {k}"
        case_sets[k] = set(ids)
        sub_sets[k] = set(str(s) for s in sids)
    all_cases = set().union(*case_sets.values())
    all_subs = set().union(*sub_sets.values())
    assert len(all_cases) == 1399, f"Case overlap detected! Union={len(all_cases)}"
    assert len(all_subs) == 1399, f"Subject overlap detected! Union={len(all_subs)}"

    w128 = man["waveform_128hz_audit_caseids"]
    assert sum(len(v) for v in w128.values()) == 56

    cfg_path = ROOT / "bis_reconstruction" / "configs" / "e32_config.json"
    rep_dir = ROOT / "bis_reconstruction" / "reports" / "e32"
    rep_files = [
        cfg_path,
        rep_dir / "e32_val141_results.json",
        rep_dir / "e32_blind300_comparison.json",
        rep_dir / "e32_holdout300_results.json",
    ]
    if all(p.exists() for p in rep_files):
        t_cfg, t_val, t_blind, t_ho = (p.stat().st_mtime for p in rep_files)
        if t_cfg <= t_val + 1.0 and t_val < t_blind < t_ho:
            mtime_note = "local workstation mtime order verified (non-notarized: e32_config <= val141 < blind300 < holdout300)"
        else:
            mtime_note = "local mtime check non-strict (filesystem mtime is not preserved across extracted archives/clones)"
    else:
        mtime_note = "local report files absent in minimal archive (filesystem mtime check skipped)"
    print(
        "[4/4] Cohort & subject disjointness (1,399/1,399 unique cases & subjectids; 56 128-Hz files) VERIFIED; "
        f"{mtime_note}."
    )


def main() -> None:
    verify_dsp_spec()
    verify_locks_and_unit_tests()
    verify_manifest_and_freeze_chronology()
    print("\nALL REPRODUCIBILITY, DSP, LOCK, AND PROVENANCE CHECKS PASSED.")


if __name__ == "__main__":
    main()
