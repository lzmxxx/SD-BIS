"""White-box unit & strict-independence invariant tests for E32 pipeline."""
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

from bis_reconstruction.core.e29b_decision import CH_STATE_FAILED  # noqa: E402
from bis_reconstruction.core.e31_bsr_and_mixer import E31BSRAndMixerConfig  # noqa: E402
from bis_reconstruction.core.e31_pipeline import E31SelectionConfig  # noqa: E402
from bis_reconstruction.core.e32_pipeline import (  # noqa: E402
    E32Config,
    compute_causal_hf_emg_envelope,
    default_e32_selection_config,
    infer_e32_from_eeg_dict,
    infer_e32_from_vital_file,
    select_single_channel_bis_e32,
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


def test_e32_zero_cross_channel_and_commercial_leak() -> None:
    cfg = E32Config.from_baseline_configs()
    f_clean = _make_dual_feats()
    r_clean = infer_e32_from_eeg_dict(f_clean, cfg)

    f_poison = _make_dual_feats()
    for k, v in list(f_poison.items()):
        if k.endswith("_ch2") and isinstance(v, np.ndarray):
            f_poison[k] = np.full_like(v, np.nan)
    f_poison["ch1_ch2_corr_2s"] = np.full(len(f_clean["caseid"]), np.nan)
    f_poison["bis"] = np.zeros(len(f_clean["caseid"]))
    f_poison["dev_sqi"] = np.zeros(len(f_clean["caseid"]))

    r_poison = infer_e32_from_eeg_dict(f_poison, cfg)
    for key in ("bis_raw", "bsr_iso", "sqi", "q_inst", "p47_eff", "valid", "channel_state", "psd_cache_ready"):
        assert np.array_equal(r_clean["ch1"][key], r_poison["ch1"][key], equal_nan=True), f"Cross-channel leak in {key}"


def test_e32_strict_raw_unmodified_passthrough() -> None:
    cfg = E32Config.from_baseline_configs()
    n = 180
    cid = np.ones(n, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)
    v1 = np.ones(n, dtype=bool); cs1 = np.zeros(n, dtype=np.int8)
    v2 = np.ones(n, dtype=bool); cs2 = np.zeros(n, dtype=np.int8)
    y1 = np.linspace(55.0, 72.0, n)
    y2 = np.linspace(38.0, 42.0, n)  # Intentional large offset (~20-30 BIS diff!)
    v1[50:90] = False; cs1[50:90] = CH_STATE_FAILED

    def _mk(v, cs, y):
        return {
            "bis_raw": y, "sqi": np.where(v, 95.0, 0.0), "valid": v, "channel_state": cs,
            "sqi_state": np.where(v, np.int8(3), np.int8(0)), "psd_cache_ready": np.ones(n, dtype=bool),
        }

    out = select_single_channel_bis_e32(_mk(v1, cs1, y1), _mk(v2, cs2, y2), cid, seg, cfg)
    act = out["active_channel"]
    b = out["bis_out"]
    assert np.any(act == 1) and np.any(act == 2), "Expected both CH1 and CH2 selections"
    assert np.array_equal(b[act == 1], y1[act == 1]), "CH1 output must equal ch1['bis_raw'] bitwise!"
    assert np.array_equal(b[act == 2], y2[act == 2]), "CH2 output must equal ch2['bis_raw'] bitwise!"
    assert np.all(np.isnan(b[act == 0]))


def test_e32_forbids_cross_channel_violations() -> None:
    for bad_kw in (
        dict(selection=E31SelectionConfig(enable_pair_offset_cal=True, enable_slew_rate_guard=False), bsr_mixer_cfg=E31BSRAndMixerConfig(cortical_fallback_bsr_guard_enabled=False)),
        dict(selection=E31SelectionConfig(enable_pair_offset_cal=False, enable_slew_rate_guard=True), bsr_mixer_cfg=E31BSRAndMixerConfig(cortical_fallback_bsr_guard_enabled=False)),
        dict(selection=default_e32_selection_config(), bsr_mixer_cfg=E31BSRAndMixerConfig(cortical_fallback_bsr_guard_enabled=True)),
    ):
        raised = False
        try:
            E32Config.from_baseline_configs(**bad_kw)
        except ValueError:
            raised = True
        assert raised, f"E32Config failed to reject forbidden cross-channel/slew config: {bad_kw}"


def test_e32_exact_swap_isomorphism_and_raw_vital_parity() -> None:
    cfg1 = E32Config.from_baseline_configs(selection=default_e32_selection_config(primary_channel=1))
    cfg2 = E32Config.from_baseline_configs(selection=default_e32_selection_config(primary_channel=2))

    feats = _make_dual_feats(n=320)
    feats["hf_47_63_frac_ch1"][100:130] = 0.50
    feats["ptp_2s_ch1"][100:130] = 900.0
    feats_sw = _swap_feats(feats)

    o1 = infer_e32_from_eeg_dict(feats, cfg1)
    o2 = infer_e32_from_eeg_dict(feats_sw, cfg2)
    assert np.allclose(o1["bis_out"], o2["bis_out"], equal_nan=True, atol=1e-12), "Swap invariance violated"
    exp_act = np.where(o1["active_channel"] == 1, 2, np.where(o1["active_channel"] == 2, 1, 0))
    assert np.array_equal(o2["active_channel"], exp_act)

    class _MockTrk:
        def __init__(self, segs):
            self.recs = [{"dt": float(dt), "val": np.asarray(val, dtype=np.float64)} for dt, val in segs]

    class _MockVF:
        dtstart = 0.0

        def __init__(self, e1_segs, e2_segs):
            self._m = {"BIS/EEG1_WAV": _MockTrk(e1_segs), "BIS/EEG2_WAV": _MockTrk(e2_segs)}

        def find_track(self, name):
            return self._m.get(name)

    rng = np.random.default_rng(7)
    s0 = 18.0 * np.sin(2.0 * np.pi * 2.5 * np.arange(160 * 128) / 128.0) + rng.normal(0.0, 2.0, 160 * 128)
    s1 = 16.0 * np.sin(2.0 * np.pi * 2.8 * np.arange(160 * 128) / 128.0) + rng.normal(0.0, 2.0, 160 * 128)
    s1[60 * 128 : 80 * 128] += 600.0 * rng.normal(0.0, 1.0, 20 * 128)
    vf1 = _MockVF([(0.0, s0)], [(0.0, s1)])
    vf2 = _MockVF([(0.0, s1)], [(0.0, s0)])
    vo1 = infer_e32_from_vital_file(vf1, cfg2, case_id=1)
    vo2 = infer_e32_from_vital_file(vf2, cfg1, case_id=1)
    assert np.allclose(vo1["bis_out"], vo2["bis_out"], equal_nan=True, atol=1e-12), "128Hz swap invariance violated"


def test_e32_p0_stop_and_p47_envelope_cautery_freeze() -> None:
    cfg = E32Config.from_baseline_configs()
    feats = _make_dual_feats(n=200)
    feats["ptp_2s_ch1"][80:110] = 950.0
    feats["hf_47_63_frac_ch1"][80:110] = 0.65
    feats["ptp_2s_ch2"][80:110] = 950.0
    feats["hf_47_63_frac_ch2"][80:110] = 0.65
    out = infer_e32_from_eeg_dict(feats, cfg)
    core = slice(86, 108)
    assert np.all(out["active_channel"][core] == 0)
    assert np.all(np.isnan(out["bis_out"][core]))
    assert np.array_equal(np.isfinite(out["bis_out"]), out["active_channel"] != 0)

    n = 120
    cid = np.ones(n, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)
    starts, ends = compute_segment_boundaries(cid, seg)
    p47 = np.full(n, -15.0)
    p47[40:70] = 25.0  # Electrocautery spike during psd_bad!
    psd_bad = np.zeros(n, dtype=bool)
    psd_bad[40:70] = True
    env = compute_causal_hf_emg_envelope(p47, psd_bad, starts, ends, tau_up_sec=1.5, tau_down_sec=30.0)
    assert np.allclose(env[70:], -15.0, atol=1e-12), f"p47 envelope leaked psd_bad electrocautery spike: {env[70:75]}"


def main() -> None:
    test_e32_zero_cross_channel_and_commercial_leak()
    test_e32_strict_raw_unmodified_passthrough()
    test_e32_forbids_cross_channel_violations()
    test_e32_exact_swap_isomorphism_and_raw_vital_parity()
    test_e32_p0_stop_and_p47_envelope_cautery_freeze()
    print("[test_e32_pipeline] ALL PASSED")


if __name__ == "__main__":
    main()
