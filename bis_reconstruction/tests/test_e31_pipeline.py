"""White-box unit & invariant tests for E31 independent dual-channel pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

from bis_reconstruction.core.e29b_decision import CH_STATE_FAILED, CH_STATE_NORMAL  # noqa: E402
from bis_reconstruction.core.e31_bsr_and_mixer import (  # noqa: E402
    E31BSRAndMixerConfig,
    apply_asymmetric_artifact_ema,
    compute_transient_artifact_weight,
    refine_single_channel_bsr_e31,
)
from bis_reconstruction.core.output_timing import causal_ema  # noqa: E402
from bis_reconstruction.core.e31_pipeline import (  # noqa: E402
    E31Config,
    E31SelectionConfig,
    infer_e31_from_eeg_dict,
    infer_e31_from_vital_file,
    run_single_channel_bis_and_sqi_e31,
    select_single_channel_bis_e31,
)
from bis_reconstruction.core.openbsr import compute_segment_boundaries  # noqa: E402
from bis_reconstruction.tests.test_e30_pipeline import _make_dual_feats  # noqa: E402


def _swap_feats(feats: dict) -> dict:
    sw = {}
    for k, v in feats.items():
        if k.endswith("_ch1"):
            sw[k[:-4] + "_ch2"] = v
        elif k.endswith("_ch2"):
            sw[k[:-4] + "_ch1"] = v
        elif k == "flags":
            f = np.asarray(v, dtype=np.uint32).copy()
            b1 = int(feats["flag_bits"]["openbsr_map_ch1"])
            b2 = int(feats["flag_bits"]["openbsr_map_ch2"])
            m1 = ((f >> b1) & 1) != 0
            m2 = ((f >> b2) & 1) != 0
            mask1 = np.uint32(1 << b1)
            mask2 = np.uint32(1 << b2)
            f = np.where(m2, f | mask1, f & (~mask1))
            f = np.where(m1, f | mask2, f & (~mask2))
            sw[k] = f
        else:
            sw[k] = v
    return sw


def test_e31_zero_cross_channel_and_commercial_leak() -> None:
    cfg = E31Config.from_baseline_configs()
    f_clean = _make_dual_feats()
    r_clean = infer_e31_from_eeg_dict(f_clean, cfg)

    f_poison = _make_dual_feats()
    for k, v in list(f_poison.items()):
        if k.endswith("_ch2") and isinstance(v, np.ndarray):
            f_poison[k] = np.full_like(v, np.nan)
    f_poison["ch1_ch2_corr_2s"] = np.full(len(f_clean["caseid"]), np.nan)
    f_poison["bis"] = np.zeros(len(f_clean["caseid"]))
    f_poison["dev_sqi"] = np.zeros(len(f_clean["caseid"]))

    r_poison = infer_e31_from_eeg_dict(f_poison, cfg)
    for key in ("bis_raw", "bsr_iso", "sqi", "q_inst", "valid", "channel_state", "psd_cache_ready"):
        assert np.array_equal(r_clean["ch1"][key], r_poison["ch1"][key], equal_nan=True), f"Cross-channel leak in {key}"


def test_e31_exact_swap_isomorphism_and_raw_vital_parity() -> None:
    cfg1 = E31Config.from_baseline_configs(selection=E31SelectionConfig(primary_channel=1))
    cfg2 = E31Config.from_baseline_configs(selection=E31SelectionConfig(primary_channel=2))

    feats = _make_dual_feats(n=320)
    # Inject transient & hard failure episodes on primary to trigger switches
    feats["hf_47_63_frac_ch1"][100:130] = 0.50
    feats["ptp_2s_ch1"][100:130] = 900.0
    feats_sw = _swap_feats(feats)

    o1 = infer_e31_from_eeg_dict(feats, cfg1)
    o2 = infer_e31_from_eeg_dict(feats_sw, cfg2)
    assert np.allclose(o1["bis_out"], o2["bis_out"], equal_nan=True, atol=1e-12), "Swap invariance violated on dict"
    exp_act = np.where(o1["active_channel"] == 1, 2, np.where(o1["active_channel"] == 2, 1, 0))
    assert np.array_equal(o2["active_channel"], exp_act)

    # Also test 128 Hz raw waveform VitalFile interface with macro gap + electrocautery
    class _MockTrk:
        def __init__(self, segs):
            self.recs = [{"dt": float(dt), "val": np.asarray(val, dtype=np.float64)} for dt, val in segs]

    class _MockVF:
        dtstart = 0.0

        def __init__(self, e1_segs, e2_segs):
            self._m = {"BIS/EEG1_WAV": _MockTrk(e1_segs), "BIS/EEG2_WAV": _MockTrk(e2_segs)}

        def find_track(self, name: str):
            return self._m[name]

    rng = np.random.default_rng(123)
    t0 = np.arange(150 * 128) / 128.0
    t1 = np.arange(50 * 128) / 128.0
    e1_a = 15.0 * np.sin(2 * np.pi * 10.0 * t0) + 4.0 * rng.normal(size=len(t0))
    e2_a = 14.0 * np.sin(2 * np.pi * 10.5 * t0) + 4.0 * rng.normal(size=len(t0))
    e1_a[60 * 128 : 85 * 128] += 260.0 * np.sin(2 * np.pi * 55.0 * t0[60 * 128 : 85 * 128])
    e1_b = 14.0 * np.sin(2 * np.pi * 9.5 * t1) + 4.0 * rng.normal(size=len(t1))
    e2_b = 14.0 * np.sin(2 * np.pi * 10.0 * t1) + 4.0 * rng.normal(size=len(t1))

    vf12 = _MockVF([(0.0, e1_a), (155.0, e1_b)], [(0.0, e2_a), (155.0, e2_b)])
    vf21 = _MockVF([(0.0, e2_a), (155.0, e2_b)], [(0.0, e1_a), (155.0, e1_b)])
    r12 = infer_e31_from_vital_file(vf12, cfg1, case_id=77)
    r21 = infer_e31_from_vital_file(vf21, cfg2, case_id=77)
    assert np.allclose(r12["bis_out"], r21["bis_out"], equal_nan=True, atol=1e-12), "Swap invariance violated on 128Hz"
    assert np.any(r12["active_channel"][(r12["features"]["t_pc"] >= 62.0) & (r12["features"]["t_pc"] <= 83.0)] == 2)


def test_e31_p0_unconditional_dual_unusable_stop() -> None:
    cfg = E31Config.from_baseline_configs()
    n = 160
    cid = np.ones(n, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)

    def _mk_ch(val_arr, cs_arr, y_arr, q_arr):
        return {
            "bis_raw": y_arr,
            "sqi": q_arr,
            "valid": val_arr,
            "channel_state": cs_arr,
            "sqi_state": np.where(val_arr, np.int8(3), np.int8(0)),
            "psd_cache_ready": np.ones(n, dtype=bool),
            "is_disconnected": ~val_arr,
            "std_2s": np.full(n, 10.0),
            "lf_05_3_frac": np.full(n, 0.5),
            "bsr_iso": np.zeros(n),
            "c1_held": np.full(n, -20.0),
            "c2_held": np.full(n, -28.0),
            "c3_held": np.full(n, 7.0),
            "p47": np.full(n, -15.0),
            "art_weight": np.zeros(n),
        }

    v1 = np.ones(n, dtype=bool); v2 = np.ones(n, dtype=bool)
    cs1 = np.zeros(n, dtype=np.int8); cs2 = np.zeros(n, dtype=np.int8)
    # Trigger fallback first then dual-unusable BOTH_UNUSABLE block
    v1[50:90] = False; cs1[50:90] = CH_STATE_FAILED
    v2[60:80] = False; cs2[60:80] = CH_STATE_FAILED
    ch1 = _mk_ch(v1, cs1, np.full(n, 45.0), np.where(v1, 95.0, 0.0))
    ch2 = _mk_ch(v2, cs2, np.full(n, 48.0), np.where(v2, 95.0, 0.0))
    out = select_single_channel_bis_e31(ch1, ch2, cid, seg, cfg)

    dual_bad = (~v1) & (~v2)
    assert np.all(out["active_channel"][dual_bad] == 0), "P0 violation: active != 0 on BOTH_UNUSABLE"
    assert np.all(~np.isfinite(out["bis_out"][dual_bad])), "P0 violation: residual BIS emitted on BOTH_UNUSABLE"


def test_e31_slew_rate_guard_switch_and_outage_reset() -> None:
    cfg = E31Config.from_baseline_configs(
        selection=E31SelectionConfig(
            confirm_fail_epochs=2,
            min_fallback_epochs=4,
            recover_dwell_epochs=4,
            enable_pair_offset_cal=False,
            enable_slew_rate_guard=True,
            slew_step_max=2.0,
            slew_recover_max=4.0,
            slew_gap_reset_epochs=5,
        )
    )
    n = 180
    cid = np.ones(n, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)
    v1 = np.ones(n, dtype=bool); cs1 = np.zeros(n, dtype=np.int8)
    v2 = np.ones(n, dtype=bool); cs2 = np.zeros(n, dtype=np.int8)
    y1 = np.full(n, 40.0); y2 = np.full(n, 62.0)  # Large 22-pt step difference
    # Fail CH1 briefly [40..60) -> triggers 1->2 switch with +22 jump, then 2->1 switch
    v1[40:60] = False; cs1[40:60] = CH_STATE_FAILED
    # Long bilateral outage [100..120) -> 20 epochs > gap_reset=5 while y1 shifts to 78.0!
    v1[100:120] = False; cs1[100:120] = CH_STATE_FAILED
    v2[100:120] = False; cs2[100:120] = CH_STATE_FAILED
    y1[120:] = 78.0

    def _mk(v, cs, y):
        return {
            "bis_raw": y, "sqi": np.where(v, 95.0, 0.0), "valid": v, "channel_state": cs,
            "sqi_state": np.where(v, np.int8(3), np.int8(0)), "psd_cache_ready": np.ones(n, dtype=bool),
            "is_disconnected": ~v, "std_2s": np.full(n, 10.0), "lf_05_3_frac": np.full(n, 0.5),
            "bsr_iso": np.zeros(n), "c1_held": np.full(n, -20.0), "c2_held": np.full(n, -28.0),
            "c3_held": np.full(n, 7.0), "p47": np.full(n, -15.0), "art_weight": np.zeros(n),
        }

    out = select_single_channel_bis_e31(_mk(v1, cs1, y1), _mk(v2, cs2, y2), cid, seg, cfg)
    act = out["active_channel"]; b = out["bis_out"]
    sw12 = int(np.flatnonzero((act[1:] == 2) & (act[:-1] == 1))[0] + 1)
    assert abs(b[sw12] - b[sw12 - 1]) <= 2.0 + 1e-9, f"Slew step exceeded on 1->2: {abs(b[sw12] - b[sw12 - 1])}"
    # Steady state after switch convergence matches exact target
    assert abs(b[58] - 62.0) < 1e-6, f"Did not converge to exact backup target: {b[58]}"
    # After 20-epoch bilateral outage [100..120), recovery at 120 snaps immediately to 78.0 with ZERO slew lag
    assert abs(b[120] - 78.0) < 1e-6, f"Post long outage recovery lagged unexpectedly: {b[120]}"


def test_e31_bsr_awake_clear_and_transient_art_no_hard_bad_lag() -> None:
    cfg = E31Config.from_baseline_configs()
    n = 140
    cid = np.ones(n, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)
    starts, ends = compute_segment_boundaries(cid, seg)
    ob = np.zeros(n, dtype=bool); ob[10:50] = True
    bsr_e30 = np.full(n, 45.0)
    hb = np.zeros(n, dtype=bool)
    std_v = np.full(n, 9.0)
    lf_v = np.full(n, 0.5)
    hf_v = np.full(n, 0.01)
    c1_v = np.full(n, -12.0)
    c2_v = np.full(n, -16.0)

    bsr_out, _, _ = refine_single_channel_bsr_e31(ob, bsr_e30, hb, std_v, lf_v, hf_v, c1_v, c2_v, starts, ends, cfg.bsr_mixer_cfg)
    assert bsr_out[-1] < 1.0, f"Awake BSR hangover did not clear cleanly: {bsr_out[-1]}"

    # Genuine continuous deep low-amp suppression must NOT be cleared
    ob_deep = np.ones(n, dtype=bool)
    bsr_deep, _, _ = refine_single_channel_bsr_e31(
        ob_deep, bsr_e30, hb, np.full(n, 2.0), np.full(n, 0.7), hf_v, np.full(n, -24.0), np.full(n, -30.0), starts, ends, cfg.bsr_mixer_cfg
    )
    assert np.all(bsr_deep == bsr_e30), "Genuine deep BSR modified unexpectedly"

    # Transient artifact weight MUST ignore hard_bad electrocautery frames
    qi = np.ones(n) * 100.0; hb_caut = np.zeros(n, dtype=bool); tr_caut = np.zeros(n, dtype=bool)
    qi[40:100] = 0.0; hb_caut[40:100] = True
    aw = compute_transient_artifact_weight(qi, hb_caut, tr_caut, np.full(n, -28.0), cid, seg, cfg.bsr_mixer_cfg)
    assert np.all(aw == 0.0), "hard_bad electrocautery leaked into transient artifact weight"


def test_e31_cache_aware_soft_delay_and_cortical_guard() -> None:
    cfg = E31Config.from_baseline_configs(
        selection=E31SelectionConfig(confirm_fail_epochs=2, confirm_soft_cache_ready_epochs=16, fallback_sqi_margin=14.0)
    )
    n = 120
    cid = np.ones(n, dtype=np.int32); seg = np.zeros(n, dtype=np.int32)
    v1 = np.ones(n, dtype=bool); v2 = np.ones(n, dtype=bool)
    cs1 = np.zeros(n, dtype=np.int8); cs2 = np.zeros(n, dtype=np.int8)
    # 10 epochs (5s < 8s) soft dip while cache ready & non-failed must NOT trigger fallback
    v1[30:40] = False; cs1[30:40] = 1  # TRANSIENT, not FAILED

    def _mk(v, cs, y, bsr, std_u):
        return {
            "bis_raw": y, "sqi": np.where(v, 95.0, 50.0), "valid": v, "channel_state": cs,
            "sqi_state": np.where(v, np.int8(3), np.int8(1)), "psd_cache_ready": np.ones(n, dtype=bool),
            "is_disconnected": np.zeros(n, dtype=bool), "std_2s": np.full(n, std_u), "lf_05_3_frac": np.full(n, 0.55),
            "bsr_iso": bsr, "c1_held": np.full(n, -19.0), "c2_held": np.full(n, -23.0),
            "c3_held": np.full(n, 6.0), "p47": np.full(n, -15.0), "art_weight": np.zeros(n),
        }

    out = select_single_channel_bis_e31(_mk(v1, cs1, np.full(n, 60.0), np.zeros(n), 9.0), _mk(v2, cs2, np.full(n, 40.0), np.full(n, 25.0), 3.5), cid, seg, cfg)
    assert np.all(out["active_channel"][30:40] == 1), "Premature soft fallback while primary cache ready"
    # Verify cortical guard lifted backup BIS from 40.0 (with false bsr=25%) up into non-suppressed >55 range
    assert np.all(out["backup_bis_guarded"][50:] > 55.0), "Cortical guard did not neutralize uncorroborated backup BSR"


def test_e31_asymmetric_ema_nan_parity_and_target_nan_p0_sync() -> None:
    n = 40
    cid = np.ones(n, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)
    x = np.linspace(30.0, 60.0, n)
    x[10:15] = np.nan
    aw = np.zeros(n, dtype=np.float64)
    aw[30:] = 0.8  # Non-zero elsewhere forces scalar loop path rather than causal_ema fast-path

    y_asym_zero = apply_asymmetric_artifact_ema(x, np.where(np.arange(n) >= 30, 0.0, 0.0), cid, seg, base_tau_sec=2.5, extra_up_tau_sec=20.0)
    y_asym = apply_asymmetric_artifact_ema(x, aw, cid, seg, base_tau_sec=2.5, extra_up_tau_sec=20.0)
    y_ref = causal_ema(x, cid, seg, tau_sec=2.5)
    assert np.array_equal(np.isfinite(y_asym), np.isfinite(y_ref)), "Asymmetric EMA must match causal_ema NaN mask"
    assert np.allclose(y_asym[:20], y_ref[:20], equal_nan=True, atol=1e-12), "Asymmetric EMA must reset identically across NaN gap"
    assert np.allclose(y_asym_zero, y_ref, equal_nan=True, atol=1e-12)

    # Verify active_channel == 0 whenever target evaluates to NaN during cortical-guard recompute
    cfg = E31Config.from_baseline_configs()
    m = 50
    cid_m = np.ones(m, dtype=np.int32)
    seg_m = np.zeros(m, dtype=np.int32)
    v1 = np.zeros(m, dtype=bool)
    cs1 = np.full(m, CH_STATE_FAILED, dtype=np.int8)
    v2 = np.ones(m, dtype=bool)
    cs2 = np.zeros(m, dtype=np.int8)
    c1_b = np.full(m, -19.0)
    c2_b = np.full(m, -23.0)
    c3_b = np.full(m, 6.0)
    c2_b[20:25] = np.nan  # Forces cortical-guarded backup target -> NaN while cb['bis_raw'] stays finite
    out_m = select_single_channel_bis_e31(
        {
            "bis_raw": np.full(m, 65.0), "sqi": np.zeros(m), "valid": v1, "channel_state": cs1,
            "sqi_state": np.zeros(m, dtype=np.int8), "psd_cache_ready": np.zeros(m, dtype=bool),
            "is_disconnected": np.zeros(m, dtype=bool), "std_2s": np.full(m, 9.0), "lf_05_3_frac": np.full(m, 0.55),
            "bsr_iso": np.zeros(m), "c1_held": np.full(m, -19.0), "c2_held": np.full(m, -23.0),
            "c3_held": np.full(m, 6.0), "p47": np.full(m, -15.0), "art_weight": np.zeros(m),
        },
        {
            "bis_raw": np.full(m, 21.0), "sqi": np.full(m, 95.0), "valid": v2, "channel_state": cs2,
            "sqi_state": np.full(m, np.int8(3), dtype=np.int8), "psd_cache_ready": np.ones(m, dtype=bool),
            "is_disconnected": np.zeros(m, dtype=bool), "std_2s": np.full(m, 3.5), "lf_05_3_frac": np.full(m, 0.55),
            "bsr_iso": np.full(m, 40.0), "c1_held": c1_b, "c2_held": c2_b,
            "c3_held": c3_b, "p47": np.full(m, -15.0), "art_weight": np.zeros(m),
        },
        cid_m,
        seg_m,
        cfg,
    )
    assert np.array_equal(np.isfinite(out_m["bis_out"]), out_m["active_channel"] != 0), "active_channel and bis_out finiteness desynchronized"


def main() -> None:
    test_e31_zero_cross_channel_and_commercial_leak()
    test_e31_exact_swap_isomorphism_and_raw_vital_parity()
    test_e31_p0_unconditional_dual_unusable_stop()
    test_e31_slew_rate_guard_switch_and_outage_reset()
    test_e31_bsr_awake_clear_and_transient_art_no_hard_bad_lag()
    test_e31_cache_aware_soft_delay_and_cortical_guard()
    test_e31_asymmetric_ema_nan_parity_and_target_nan_p0_sync()
    print("[test_e31_pipeline] ALL PASSED")


if __name__ == "__main__":
    main()
