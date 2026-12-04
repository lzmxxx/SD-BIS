"""Unit tests for E13 OpenBSR FSM, E15 causal timing, and E17/E18 deterministic quality."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import (
    QualityRuleConfig,
    compute_deterministic_sqi,
    select_dual_channel_with_hysteresis,
)
from bis_reconstruction.core.openbsr import (
    STATE_INVALID_ARTIFACT,
    STATE_SUSTAINED_ISOELECTRIC,
    STATE_USABLE_NON_SUPPRESSED,
    STATE_VALID_SUPPRESSION,
    run_openbsr_state_machine,
)
from bis_reconstruction.core.output_timing import causal_ema, causal_shift_epochs, causal_sma


def test_openbsr_fsm_and_isoelectric_hold():
    cid = np.array([1] * 8 + [2] * 4, dtype=np.int32)
    seg = np.zeros_like(cid)
    sup_map = np.array([False, False, True, True, True, True, False, False, False, True, True, False])
    invalid = np.array([False, False, False, False, False, True, False, False, False, False, True, False])
    valid_cnt = np.array([10, 10, 5, 0, 0, 0, 4, 8, 10, 10, 10, 10])
    c1 = np.array([-15.0, -16.0, -20.0, np.nan, np.nan, np.nan, -22.0, -18.0, -10.0, -12.0, -13.0, -14.0])
    c2 = np.array([-20.0, -21.0, -35.0, np.nan, np.nan, np.nan, -32.0, -25.0, -18.0, -19.0, -20.0, -21.0])
    c3 = np.full(12, 3.0)
    bsr_raw = np.linspace(0, 50, 12)

    res = run_openbsr_state_machine(cid, seg, sup_map, bsr_raw, valid_cnt, c1, c2, c3, invalid_bsr_mask=invalid)
    assert res["state"][0] == STATE_USABLE_NON_SUPPRESSED
    assert res["state"][2] == STATE_VALID_SUPPRESSION
    assert res["state"][3] == STATE_SUSTAINED_ISOELECTRIC
    assert res["state"][5] == STATE_INVALID_ARTIFACT
    # Check forward hold within case 1 at idx 3, 4 (holds idx 2 = -35.0)
    assert np.isclose(res["C2_held"][3], -35.0) and np.isclose(res["C2_held"][4], -35.0)
    # Check invalid artifact idx 5 excluded from clean BSR numerator & denominator
    # In case 1 idx 0..5: sup_map & ~invalid = [0,0,1,1,1,0] (sum=3), valid_denom = 5 -> 60%
    assert np.isclose(res["bsr_clean"][5], 60.0)


def test_causal_timing_segment_isolation():
    cid = np.array([1, 1, 1, 1, 1, 2, 2, 2], dtype=np.int32)
    seg = np.zeros_like(cid)
    y = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 100.0, 100.0, 100.0])

    s = causal_sma(y, cid, seg, win_epochs=3)
    assert np.allclose(s[:5], [10.0, 15.0, 20.0, 30.0, 40.0])
    assert np.allclose(s[5:], [100.0, 100.0, 100.0])

    e = causal_ema(y, cid, seg, tau_sec=1.0, dt_sec=0.5)
    assert np.isclose(e[0], 10.0)
    assert np.isclose(e[5], 100.0), "EMA must reset cleanly across caseid/segment boundaries!"

    sh = causal_shift_epochs(y, cid, seg, shift_epochs=2)
    assert np.isnan(sh[0]) and np.isnan(sh[1]) and np.isclose(sh[2], 10.0)
    assert np.isnan(sh[5]) and np.isnan(sh[6]) and np.isclose(sh[7], 100.0)


def test_deterministic_sqi_and_channel_selection():
    n = 40
    cid = np.ones(n, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)
    t_el = (np.arange(n) + 1) * 0.5 + 15.0  # past warmup

    def _base_feats(std_val=15.0, line_val=0.01):
        return {
            "caseid": cid,
            "seg": seg,
            "seg_elapsed_s": t_el,
            "std_2s_ch1": np.full(n, std_val),
            "ptp_2s_ch1": np.full(n, 4.0 * std_val),
            "raw_dc_abs_ch1": np.full(n, 10.0),
            "absdiff_p99_ch1": np.full(n, 5.0),
            "repeat_frac_ch1": np.zeros(n),
            "kurtosis_ch1": np.full(n, 3.0),
            "hf_47_63_frac_ch1": np.full(n, 0.02),
            "line50_60_frac_ch1": np.full(n, line_val),
            "lf_05_3_frac_ch1": np.full(n, 0.65),
            "spec_ent_05_47_ch1": np.full(n, 0.58),
        }

    # Case A: genuine low-voltage isoelectric EEG (std=0.4 uV, normal 1/f lf=0.65) should NOT trigger hard_bad!
    iso = _base_feats(std_val=0.4, line_val=0.01)
    r_iso = compute_deterministic_sqi(iso, "ch1", QualityRuleConfig(warmup_sec=10.0))
    assert not np.any(r_iso["hard_bad"]), "Isoelectric 0.4uV brain must stay valid!"
    assert np.all(r_iso["gate"]), "Clean signal past warmup must pass gate!"

    # Case B: digital zero dead wire, flat white noise (std<1.8 & lf<0.25), & 50Hz mains blowout must trigger hard_bad!
    bad = _base_feats()
    bad["std_2s_ch1"][10:15] = 0.0
    bad["std_2s_ch1"][15:25] = 1.1
    bad["lf_05_3_frac_ch1"][15:25] = 0.12
    bad["spec_ent_05_47_ch1"][15:25] = 0.89
    bad["line50_60_frac_ch1"][25:35] = 0.45
    r_bad = compute_deterministic_sqi(bad, "ch1", QualityRuleConfig(warmup_sec=10.0))
    assert np.all(r_bad["hard_bad"][10:35])
    assert not np.any(r_bad["gate"][10:35])

    # Dual-channel primary-preferring hysteresis selection:
    # 1-sample blip shouldn't switch; sustained bad switches immediately; returns cleanly to primary Ch1 when restored
    q1 = np.full(n, 90.0)
    q2 = np.full(n, 90.0)
    b1 = np.zeros(n, dtype=bool)
    b2 = np.zeros(n, dtype=bool)
    q2[5] = 100.0
    q1[5] = 70.0  # transient 1-epoch difference (< dwell=5)
    b1[20:25] = True  # Ch1 hard-bad -> immediate failover to Ch2!
    ch = select_dual_channel_with_hysteresis(q1, q2, b1, b2, cid, seg, margin=10.0, dwell_epochs=5)
    assert ch[5] == 1, "Single blip must not cause channel chattering"
    assert np.all(ch[20:25] == 2), "Hard-bad on Ch1 must fail over immediately to clean Ch2"
    assert ch[35] == 1, "Recovered healthy primary Ch1 must reclaim active channel cleanly"


if __name__ == "__main__":
    test_openbsr_fsm_and_isoelectric_hold()
    test_causal_timing_segment_isolation()
    test_deterministic_sqi_and_channel_selection()
    print("ALL CORE FSM / TIMING / DETERMINISTIC QUALITY TESTS PASSED!")
