"""Unit tests for E22 4-State Rule-SQI FSM, independent flags, and E23 hysteretic fallback."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import (  # noqa: E402
    FourStateSQIConfig,
    SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS,
    SQI_STATE_TRANSIENT_ARTIFACT,
    SQI_STATE_UNKNOWN_HOLD,
    SQI_STATE_VALID_GOOD,
    apply_bounded_hold,
    compute_four_state_sqi,
    detect_periodic_pulse_train,
    select_dual_channel_strategy,
)


def _make_clean_synthetic_features(n: int = 240, caseid: int = 1, seg: int = 0) -> Dict[str, np.ndarray]:
    t = np.arange(n, dtype=np.float64) * 0.5
    d: Dict[str, np.ndarray] = {
        "caseid": np.full(n, caseid, dtype=np.int32),
        "seg": np.full(n, seg, dtype=np.int32),
        "seg_elapsed_s": t,
        "ch1_ch2_corr_2s": np.full(n, 0.85, dtype=np.float64),
    }
    for ch in ("ch1", "ch2"):
        d[f"openbsr_{ch}"] = np.zeros(n, dtype=np.float64)
        d[f"std_2s_{ch}"] = np.full(n, 16.0, dtype=np.float64)
        d[f"ptp_2s_{ch}"] = np.full(n, 75.0, dtype=np.float64)
        d[f"raw_dc_abs_{ch}"] = np.full(n, 15.0, dtype=np.float64)
        d[f"absdiff_p99_{ch}"] = np.full(n, 6.0, dtype=np.float64)
        d[f"repeat_frac_{ch}"] = np.zeros(n, dtype=np.float64)
        d[f"kurtosis_{ch}"] = np.full(n, 3.2, dtype=np.float64)
        d[f"hf_47_63_frac_{ch}"] = np.full(n, 0.02, dtype=np.float64)
        d[f"line50_60_frac_{ch}"] = np.full(n, 0.01, dtype=np.float64)
        d[f"lf_05_3_frac_{ch}"] = np.full(n, 0.55, dtype=np.float64)
        d[f"spec_ent_05_47_{ch}"] = np.full(n, 0.58, dtype=np.float64)
    return d


def test_physiological_suppression_is_valid_good() -> None:
    d = _make_clean_synthetic_features(200)
    # Late deep BSR / low-voltage 1/f isoelectric window (t >= 30s)
    sl = slice(60, 200)
    for ch in ("ch1", "ch2"):
        d[f"std_2s_{ch}"][sl] = 0.8
        d[f"ptp_2s_{ch}"][sl] = 4.5
        d[f"lf_05_3_frac_{ch}"][sl] = 0.45
        d[f"spec_ent_05_47_{ch}"][sl] = 0.60
        d[f"openbsr_{ch}"][sl] = 80.0
    d["ch1_ch2_corr_2s"][sl] = 0.05

    res = compute_four_state_sqi(d)
    assert np.all(res["physiological_suppression"][sl]), "Expected physiological_suppression=True in genuine BSR/iso"
    assert np.all(res["channel_valid_mask"][80:200] == 3), "Expected both channels preserved as valid (mask=3)"
    assert np.all(res["sqi_state"][80:200] == SQI_STATE_VALID_GOOD), "Isoelectric EEG must remain VALID_GOOD"


def test_open_lead_white_noise_is_electrode_off() -> None:
    d = _make_clean_synthetic_features(200)
    sl = slice(80, 200)
    for ch in ("ch1", "ch2"):
        d[f"std_2s_{ch}"][sl] = 0.4
        d[f"ptp_2s_{ch}"][sl] = 2.0
        d[f"lf_05_3_frac_{ch}"][sl] = 0.08
        d[f"spec_ent_05_47_{ch}"][sl] = 0.92
        d[f"openbsr_{ch}"][sl] = 0.0

    res = compute_four_state_sqi(d)
    assert not np.any(res["physiological_suppression"][sl]), "Open-lead flat white noise is not physiological suppression"
    assert np.all(res["channel_valid_mask"][sl] == 0), "Open-lead white noise must mark channel_valid_mask=0"
    assert np.all(res["sqi_state"][sl] == SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS), "Open-lead white noise must be ELECTRODE_OFF_OR_LINE_LOSS"


def test_periodic_5s_pulse_train_detected_and_rejected() -> None:
    d = _make_clean_synthetic_features(200)
    # Periodic 5-second (10-epoch) spike train across both channels from t=35s (idx 70)
    spike_idx = np.arange(70, 190, 10)
    for ch in ("ch1", "ch2"):
        d[f"absdiff_p99_{ch}"][spike_idx] = 60.0
        d[f"kurtosis_{ch}"][spike_idx] = 18.0
        d[f"ptp_2s_{ch}"][spike_idx] = 180.0

    p1 = detect_periodic_pulse_train(d, "ch1")
    assert np.all(p1[80:185]), "Periodic 5s spike train should latch continuously once periodicity is confirmed"

    res = compute_four_state_sqi(d)
    assert np.all(res["sqi_state"][85:185] != SQI_STATE_VALID_GOOD), "Periodic pulse train must be rejected from VALID_GOOD"


def test_single_channel_fallback_and_crossfade() -> None:
    d = _make_clean_synthetic_features(260)
    # Ch1 drops/corrupts cleanly from idx 90..160 while Ch2 remains normal active EEG
    bad = slice(90, 160)
    d["std_2s_ch1"][bad] = 0.35
    d["lf_05_3_frac_ch1"][bad] = 0.08
    d["spec_ent_05_47_ch1"][bad] = 0.90
    d["ch1_ch2_corr_2s"][bad] = 0.0

    cfg = FourStateSQIConfig()
    res = compute_four_state_sqi(d, cfg=cfg)
    assert np.all(res["channel_valid_mask"][bad] == 2), f"Expected mask=2 (Ch2 only), got {np.unique(res['channel_valid_mask'][bad])}"
    assert np.all(res["sqi_state"][bad] == SQI_STATE_VALID_GOOD), "Single-channel Ch2 survival must stay VALID_GOOD"

    sel = select_dual_channel_strategy(
        res["sqi_ch1"], res["sqi_ch2"], res["channel_valid_mask"], res["physiological_suppression"], d["caseid"], d["seg"], cfg
    )
    assert np.all(sel["active_channel"][bad] == 2), "Active channel must fall back to Ch2 during Ch1 outage"
    assert sel["w2_smooth"][95] > 0.4 and sel["w2_smooth"][140] > 0.95, "Crossfade weight should ramp smoothly toward 1.0"
    assert sel["w2_smooth"][90] < 0.5, "Crossfade must avoid instantaneous 0->1 step jump"
    assert sel["active_channel"][230] == 1, "Active channel must recover back to primary Ch1 after SQI EMA recovers"


def test_bounded_unknown_hold_and_expiry() -> None:
    # Part A: Short 4s (8-epoch) transient cautery burst -> UNKNOWN_HOLD, bis_rt=NaN, bis_hold=last_valid
    d_short = _make_clean_synthetic_features(200)
    burst = slice(90, 98)
    for ch in ("ch1", "ch2"):
        d_short[f"ptp_2s_{ch}"][burst] = 420.0
        d_short[f"absdiff_p99_{ch}"][burst] = 65.0
        d_short[f"hf_47_63_frac_{ch}"][burst] = 0.28

    cfg = FourStateSQIConfig(max_hold_sec=10.0, off_persist_sec=15.0)
    res_s = compute_four_state_sqi(d_short, cfg=cfg)
    assert np.all(res_s["sqi_state"][burst] == SQI_STATE_UNKNOWN_HOLD), "Short 4s burst after VALID_GOOD must enter UNKNOWN_HOLD"
    assert np.all(res_s["is_held_output"][burst]), "UNKNOWN_HOLD must set is_held_output=True"
    assert np.all(res_s["hold_age_s"][burst] <= 4.0 + 1e-9)

    bis_est = np.linspace(45.0, 55.0, 200)
    held_s = apply_bounded_hold(bis_est, res_s["sqi_state"], d_short["caseid"], d_short["seg"])
    assert np.all(np.isnan(held_s["bis_realtime"][burst])), "bis_realtime must be NaN during UNKNOWN_HOLD"
    assert np.allclose(held_s["bis_with_hold"][burst], bis_est[89]), "bis_with_hold must hold last valid BIS"

    # Part B: Long 20s (40-epoch) transient artifact -> UNKNOWN_HOLD (<=10s), TRANSIENT_ARTIFACT (10-15s), ELECTRODE_OFF (>15s)
    d_long = _make_clean_synthetic_features(220)
    long_art = slice(90, 140)
    for ch in ("ch1", "ch2"):
        d_long[f"ptp_2s_{ch}"][long_art] = 420.0
        d_long[f"absdiff_p99_{ch}"][long_art] = 65.0
        d_long[f"hf_47_63_frac_{ch}"][long_art] = 0.28

    res_l = compute_four_state_sqi(d_long, cfg=cfg)
    held_l = apply_bounded_hold(np.full(220, 52.0), res_l["sqi_state"], d_long["caseid"], d_long["seg"])
    assert np.all(res_l["sqi_state"][90:110] == SQI_STATE_UNKNOWN_HOLD), "First 10s (20 ep) must be UNKNOWN_HOLD"
    assert np.all(res_l["sqi_state"][110:120] == SQI_STATE_TRANSIENT_ARTIFACT), "10s..15s must become TRANSIENT_ARTIFACT"
    assert np.all(res_l["sqi_state"][120:140] == SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS), ">15s must become ELECTRODE_OFF_OR_LINE_LOSS"
    assert np.all(np.isnan(held_l["bis_with_hold"][110:140])), "Expired hold must emit NaN rather than stale values"


def main() -> None:
    test_physiological_suppression_is_valid_good()
    test_open_lead_white_noise_is_electrode_off()
    test_periodic_5s_pulse_train_detected_and_rejected()
    test_single_channel_fallback_and_crossfade()
    test_bounded_unknown_hold_and_expiry()
    print("ALL E22 & E23 4-STATE SQI AND FALLBACK UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
