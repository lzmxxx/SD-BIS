"""Unit tests for E29-A2 blinded 128 Hz raw-waveform classifier & pulse diagnostics."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import FourStateSQIConfig, detect_periodic_pulse_train  # noqa: E402
from bis_reconstruction.experiments.e29a2_authenticity_audit import (  # noqa: E402
    classify_raw_eeg_segment_blind,
    compute_pulse_subdiagnostics,
    extract_raw_eeg_metrics_blind,
)


def _base_clean_128hz(sec: float = 40.0, seed: int = 123) -> tuple[np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(seed)
    n = int(sec * 128)
    t = np.arange(n) / 128.0
    common = 14.0 * np.sin(2.0 * np.pi * 10.5 * t) + 6.0 * np.sin(2.0 * np.pi * 18.0 * t)
    e1 = common + 2.5 * rng.standard_normal(n)
    e2 = 0.92 * common + 2.5 * rng.standard_normal(n)
    trig = int(15.0 * 128)
    return e1, e2, trig


def test_blinded_classifier_separates_fault_pulse_transient_and_normal() -> None:
    # 1. Zero flatline / open lead -> W1
    e1, e2, trig = _base_clean_128hz()
    e1[trig - 256 : trig + 1280] = 0.0
    r1 = classify_raw_eeg_segment_blind(extract_raw_eeg_metrics_blind(e1, e2, trig))
    assert r1["blind_class"] == "W1_True_Disconnect_Or_Rail", f"Expected W1 flatline, got {r1}"

    # 2. DC saturation rail -> W1
    e1, e2, trig = _base_clean_128hz()
    e1[trig - 256 : trig + 1280] += 1800.0
    r2 = classify_raw_eeg_segment_blind(extract_raw_eeg_metrics_blind(e1, e2, trig))
    assert r2["blind_class"] == "W1_True_Disconnect_Or_Rail", f"Expected W1 rail, got {r2}"

    # 3. Genuine 5s asymmetric narrow impedance pulses on Ch1 -> W2a
    e1, e2, trig = _base_clean_128hz()
    for t_p in np.arange(11.0, 34.0, 5.0):
        idx = int(t_p * 128)
        e1[idx : idx + 4] += np.array([150.0, -95.0, 35.0, -10.0])
    r3 = classify_raw_eeg_segment_blind(extract_raw_eeg_metrics_blind(e1, e2, trig))
    assert r3["blind_class"] == "W2a_Recurring_SingleCh_Pulse", f"Expected W2a pulse, got {r3}"

    # 4. Sustained heavy broadband / motion artifact -> W2b
    e1, e2, trig = _base_clean_128hz()
    rng = np.random.default_rng(77)
    e1[trig - 128 : trig + 1280] += 145.0 * rng.standard_normal(1280 + 128)
    r4 = classify_raw_eeg_segment_blind(extract_raw_eeg_metrics_blind(e1, e2, trig))
    assert r4["blind_class"] == "W2b_Sustained_Heavy_Artifact", f"Expected W2b heavy, got {r4}"

    # 5. Brief single transient near t=0, cleanly recovered throughout +3s..+20s -> W3
    e1, e2, trig = _base_clean_128hz()
    t_b = np.arange(80) / 128.0
    e1[trig - 60 : trig + 20] += 220.0 * np.sin(np.pi * t_b / t_b[-1])
    r5 = classify_raw_eeg_segment_blind(extract_raw_eeg_metrics_blind(e1, e2, trig))
    assert r5["blind_class"] == "W3_Transient_Only_Recovered", f"Expected W3 transient, got {r5}"

    # 6. Normal continuous light-sedation EEG throughout -> W4
    e1, e2, trig = _base_clean_128hz()
    r6 = classify_raw_eeg_segment_blind(extract_raw_eeg_metrics_blind(e1, e2, trig))
    assert r6["blind_class"] == "W4_Normal_Continuous_EEG", f"Expected W4 normal, got {r6}"

    # 7. Deep-anesthesia BSR bursts (quiet suppressed baseline + 2s bursts) must NOT trigger W2a pulse
    t = np.arange(40 * 128) / 128.0
    rng_bsr = np.random.default_rng(99)
    e1_bsr = 0.7 * np.sin(2.0 * np.pi * 1.2 * t) + 0.15 * rng_bsr.standard_normal(len(t))
    for bs in np.arange(4.0, 36.0, 10.0):
        m_b = (t >= bs) & (t <= bs + 2.2)
        e1_bsr[m_b] += 18.0 * np.sin(2.0 * np.pi * 11.0 * t[m_b]) + 7.0 * rng_bsr.standard_normal(int(np.sum(m_b)))
    e2_bsr = 12.0 * np.sin(2.0 * np.pi * 10.0 * t) + 4.0 * rng_bsr.standard_normal(len(t))
    r7 = classify_raw_eeg_segment_blind(extract_raw_eeg_metrics_blind(e1_bsr, e2_bsr, int(15.0 * 128)))
    assert r7["blind_class"] != "W2a_Recurring_SingleCh_Pulse", f"BSR burst falsely classified as W2a: {r7}"


def test_pulse_subdiagnostics_matches_core_detector() -> None:
    n = 120
    rng = np.random.default_rng(9)
    feats = {
        "caseid": np.full(n, 1001, dtype=np.int32),
        "seg": np.zeros(n, dtype=np.int32),
        "std_2s_ch1": np.full(n, 15.0),
        "ptp_2s_ch1": np.full(n, 70.0),
        "absdiff_p99_ch1": np.full(n, 10.0) + rng.uniform(0.0, 4.0, n),
        "kurtosis_ch1": np.full(n, 3.2),
        "hf_47_63_frac_ch1": np.full(n, 0.03),
        "line50_60_frac_ch1": np.full(n, 0.01),
    }
    # Inject two impulses spaced 10 epochs (5.0s) apart
    feats["absdiff_p99_ch1"][20] = 35.0
    feats["absdiff_p99_ch1"][30] = 36.0
    bsr = np.zeros(n, dtype=np.float64)
    cfg = FourStateSQIConfig()
    imp, pair, active = compute_pulse_subdiagnostics(feats, "ch1", bsr, cfg)
    core_active = detect_periodic_pulse_train(feats, "ch1", cfg, bsr_clean=bsr)
    assert np.array_equal(active, core_active)
    assert pair[30] and not pair[45] and active[45], "Expected 20s latch tail at epoch 45 without active impulse"


if __name__ == "__main__":
    test_blinded_classifier_separates_fault_pulse_transient_and_normal()
    print("[PASS] test_blinded_classifier_separates_fault_pulse_transient_and_normal")
    test_pulse_subdiagnostics_matches_core_detector()
    print("[PASS] test_pulse_subdiagnostics_matches_core_detector")
    print("ALL E29-A2 WAVEFORM AUDIT TESTS PASSED!")
