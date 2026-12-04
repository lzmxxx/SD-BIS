"""Unit and Input-Independence Tests for E28 White-Box Pipeline & Directional Dual Fusion."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

import vitaldb  # noqa: E402

from bis_reconstruction.core.artifact_quality import QualityRuleConfig  # noqa: E402
from bis_reconstruction.core.e28_pipeline import (  # noqa: E402
    DEFAULT_E28_CONFIG_PATH,
    E28Config,
    E28DirectionalFusionConfig,
    E28SedZoneEmgConfig,
    apply_sed_zone_emg_compensation,
    infer_e28_from_eeg_dict,
    infer_e28_from_vital_file,
    run_e28_directional_fusion,
)

NAS_VITAL_DIR = Path(
    r"\\192.168.1.103\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0\vital_files"
)
LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"


def _make_clean_inputs(n: int = 80) -> dict:
    t = np.arange(n, dtype=np.float64) * 0.5
    feats = {
        "caseid": np.full(n, 7001, dtype=np.int32),
        "seg": np.zeros(n, dtype=np.int32),
        "t_pc": t,
        "seg_elapsed_s": t + 150.0,
        "std_2s_ch1": np.full(n, 16.0),
        "ptp_2s_ch1": np.full(n, 85.0),
        "raw_dc_abs_ch1": np.full(n, 15.0),
        "absdiff_p99_ch1": np.full(n, 9.0),
        "repeat_frac_ch1": np.zeros(n),
        "kurtosis_ch1": np.full(n, 3.0),
        "hf_47_63_frac_ch1": np.full(n, 0.02),
        "line50_60_frac_ch1": np.full(n, 0.01),
        "lf_05_3_frac_ch1": np.full(n, 0.55),
        "spec_ent_05_47_ch1": np.full(n, 0.65),
        "valid_psd_cnt_ob_ch1": np.full(n, 30.0),
        "pow_47_63_db_ch1": np.full(n, -14.0),
        "std_2s_ch2": np.full(n, 15.0),
        "ptp_2s_ch2": np.full(n, 80.0),
        "raw_dc_abs_ch2": np.full(n, 14.0),
        "absdiff_p99_ch2": np.full(n, 8.5),
        "repeat_frac_ch2": np.zeros(n),
        "kurtosis_ch2": np.full(n, 3.0),
        "hf_47_63_frac_ch2": np.full(n, 0.02),
        "line50_60_frac_ch2": np.full(n, 0.01),
        "lf_05_3_frac_ch2": np.full(n, 0.54),
        "spec_ent_05_47_ch2": np.full(n, 0.66),
        "valid_psd_cnt_ob_ch2": np.full(n, 30.0),
        "pow_47_63_db_ch2": np.full(n, -14.0),
        "ch1_ch2_corr_2s": np.full(n, 0.85),
    }

    def _sig_ok() -> dict:
        return {
            "valid": np.ones(n, dtype=bool),
            "hard_bad": np.zeros(n, dtype=bool),
            "warn_bad": np.zeros(n, dtype=bool),
            "phys_sup": np.zeros(n, dtype=bool),
            "lead_off_severe": np.zeros(n, dtype=bool),
            "drift_bad": np.zeros(n, dtype=bool),
            "pulse_train": np.zeros(n, dtype=bool),
            "dc_step": np.zeros(n),
            "crest": np.full(n, 4.0),
        }

    fsm4 = {
        "sqi_state": np.zeros(n, dtype=np.int32),
        "channel_valid_mask": np.full(n, 3, dtype=np.int32),
        "physiological_suppression": np.zeros(n, dtype=bool),
        "ch1_signals": _sig_ok(),
        "ch2_signals": _sig_ok(),
    }
    return {
        "feats": feats,
        "fsm4": fsm4,
        "qbase": QualityRuleConfig(),
        "m1_raw": np.full(n, 48.0),
        "m2_raw": np.full(n, 48.5),
        "gw1": np.full(n, 0.85),
        "c1_1": np.full(n, -20.0),
        "c2_1": np.full(n, -29.0),
        "c1_2": np.full(n, -20.2),
        "c2_2": np.full(n, -29.1),
    }


def test_e28_config_load_and_inheritance() -> None:
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    e28_cfg = E28Config.from_json(DEFAULT_E28_CONFIG_PATH)
    ec = e28_cfg.build_e14_constants(locked_v2)
    assert ec.sed_eo > locked_v2["e14_constants"]["sed_eo"]
    assert ec.gen_right_emax > locked_v2["e14_constants"]["gen_right_emax"]
    assert abs(ec.gen_y_m60 - (-27.71)) < 1e-6
    assert ec.k_c1_gen > 0.4
    assert e28_cfg.fusion.gw_light_thresh == 0.55
    assert e28_cfg.sed_zone_emg.kc1_sed == 0.35


def test_sed_zone_emg_bounds_gating_and_nan_safety() -> None:
    cfg = E28SedZoneEmgConfig()
    # [0]: Deep General (c2=-34); [1]: Suppression (bsr=25); [2]: Clean Sedation (p47=-14, c1=-16);
    # [3]: True SedZone EMG (c2=-16, c1=-19, p47=-4, bsr=0); [4]: NaN absent channel
    c1 = np.array([-22.0, -20.0, -16.0, -19.0, np.nan], dtype=np.float64)
    c2 = np.array([-34.0, -30.0, -16.0, -16.0, np.nan], dtype=np.float64)
    bsr = np.array([0.0, 25.0, 0.0, 0.0, 0.0], dtype=np.float64)
    p47 = np.array([-4.0, -4.0, -14.0, -4.0, -4.0], dtype=np.float64)

    c1_out, c2_out, emg_sed = apply_sed_zone_emg_compensation(c1, c2, bsr, p47, tau_emg_db=-8.0, emg_excess_cap_db=25.0, cfg=cfg)
    assert emg_sed[0] == 0.0 and c1_out[0] == c1[0]
    assert emg_sed[1] == 0.0 and c1_out[1] == c1[1]
    assert emg_sed[2] == 0.0 and c1_out[2] == c1[2]
    assert emg_sed[3] > 2.0 and c1_out[3] < c1[3] and c2_out[3] < c2[3]
    assert np.isnan(c1_out[4]) and np.isnan(c2_out[4])


def test_e28_directional_fusion_mechanics() -> None:
    inp = _make_clean_inputs(100)
    feats, fsm4 = inp["feats"], inp["fsm4"]
    cfg = E28DirectionalFusionConfig()

    # [0:20]: Clean light sedation (gw1=0.25) -> zero Ch2 drag!
    inp["gw1"][:20] = 0.25
    # [20:40]: Directed Ch1 HF/spectral inflation (dc2=+3.0, dc1=+2.0, dp47=+6.0) -> switch to clean Ch2
    inp["c2_1"][20:40] = -25.0
    inp["c2_2"][20:40] = -28.0
    inp["c1_1"][20:40] = -16.0
    inp["c1_2"][20:40] = -18.0
    feats["pow_47_63_db_ch1"][20:40] = -7.0
    feats["pow_47_63_db_ch2"][20:40] = -13.0
    # [40:60]: Directed Ch2 HF/spectral inflation (dc2=-3.0) -> clamp cleanly to Ch1
    inp["c2_1"][40:60] = -27.0
    inp["c2_2"][40:60] = -24.0
    # [60:80]: False cvm==2 pulse_train switch while waveforms concordant -> rescue back to Ch1
    fsm4["channel_valid_mask"][60:80] = 2
    fsm4["ch1_signals"]["lead_off_severe"][60:80] = True
    fsm4["ch1_signals"]["pulse_train"][60:80] = True
    # [80:100]: True hard physical Ch1 outage inside cvm==2 -> fast fallback to Ch2
    fsm4["channel_valid_mask"][80:100] = 2
    fsm4["ch1_signals"]["lead_off_severe"][80:100] = True
    fsm4["ch1_signals"]["pulse_train"][80:100] = False
    feats["absdiff_p99_ch1"][80:100] = 75.0

    out = run_e28_directional_fusion(
        feats, inp["m1_raw"], inp["m2_raw"], inp["gw1"],
        inp["c1_1"], inp["c2_1"], inp["c1_2"], inp["c2_2"],
        fsm4, inp["qbase"], cfg,
    )
    assert np.all(out["w2_target"][:20] == 0.0), f"Clean light sedation dragged by Ch2: {out['w2_target'][:20]}"
    assert np.all(out["pos_inflation_rescue"][20:40]) and np.all(out["w2_target"][20:40] >= 0.70)
    assert np.all(out["neg_ch2_clamp"][40:60]) and np.all(out["w2_target"][40:60] == 0.0)
    assert np.all(out["false_cvm2_rescue"][60:80]) and np.all(out["w2_target"][60:80] <= cfg.rescue_w2_deep + 1e-12)
    assert not np.any(out["false_cvm2_rescue"][80:100]) and np.all(out["w2_target"][80:100] == 1.0)


def test_e28_eeg_only_independence_synthetic_and_vitaldb() -> None:
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    e28_cfg = E28Config.from_json(DEFAULT_E28_CONFIG_PATH)

    n = 120
    rng = np.random.default_rng(123)
    d_eeg = {
        "caseid": np.full(n, 5096, dtype=np.int32),
        "seg": np.zeros(n, dtype=np.int32),
        "t_pc": np.arange(n, dtype=np.float64) * 0.5,
        "seg_elapsed_s": np.arange(n, dtype=np.float64) * 0.5,
        "flags": np.zeros(n, dtype=np.uint32),
        "flag_bits": {"openbsr_map_ch1": 0, "openbsr_map_ch2": 1},
        "c1_ob_ch1": np.full(n, -2.5) + rng.normal(0, 0.2, n),
        "c2_ob_ch1": np.full(n, -14.0) + rng.normal(0, 0.3, n),
        "c3_ob_ch1": np.full(n, 7.0) + rng.normal(0, 0.3, n),
        "openbsr_ch1": np.zeros(n),
        "valid_psd_cnt_ob_ch1": np.full(n, 30.0),
        "pow_47_63_db_ch1": np.full(n, -12.0),
        "c1_ob_ch2": np.full(n, -2.6),
        "c2_ob_ch2": np.full(n, -14.2),
        "c3_ob_ch2": np.full(n, 6.8),
        "openbsr_ch2": np.zeros(n),
        "valid_psd_cnt_ob_ch2": np.full(n, 30.0),
        "pow_47_63_db_ch2": np.full(n, -12.0),
        "std_2s_ch1": np.full(n, 15.0),
        "ptp_2s_ch1": np.full(n, 75.0),
        "raw_dc_abs_ch1": np.full(n, 10.0),
        "absdiff_p99_ch1": np.full(n, 8.0),
        "repeat_frac_ch1": np.zeros(n),
        "kurtosis_ch1": np.full(n, 3.0),
        "hf_47_63_frac_ch1": np.full(n, 0.02),
        "line50_60_frac_ch1": np.full(n, 0.01),
        "lf_05_3_frac_ch1": np.full(n, 0.55),
        "spec_ent_05_47_ch1": np.full(n, 0.65),
        "std_2s_ch2": np.full(n, 12.0),
        "ptp_2s_ch2": np.full(n, 60.0),
        "raw_dc_abs_ch2": np.full(n, 10.0),
        "absdiff_p99_ch2": np.full(n, 7.0),
        "repeat_frac_ch2": np.zeros(n),
        "kurtosis_ch2": np.full(n, 3.0),
        "hf_47_63_frac_ch2": np.full(n, 0.02),
        "line50_60_frac_ch2": np.full(n, 0.01),
        "lf_05_3_frac_ch2": np.full(n, 0.52),
        "spec_ent_05_47_ch2": np.full(n, 0.66),
        "ch1_ch2_corr_2s": np.full(n, 0.85),
    }
    d_poison = {
        **d_eeg,
        "bis": np.full(n, 99.9),
        "dev_sqi": np.zeros(n),
        "dev_sr": np.full(n, 100.0),
        "dev_emg": np.full(n, 99.0),
    }
    keys = (
        "bis_final", "bis_realtime", "bis_with_hold", "e28_ch1_only", "e28_ch2_only",
        "w1", "w2", "active_channel", "valid_state", "channel_regime", "switch_events", "Q1", "Q2",
    )
    oc = infer_e28_from_eeg_dict(d_eeg, locked_v2, e28_cfg)
    op = infer_e28_from_eeg_dict(d_poison, locked_v2, e28_cfg)
    for k in keys:
        assert np.array_equal(oc[k], op[k], equal_nan=True), f"Synthetic independence mismatch on {k}"

    vital_path = NAS_VITAL_DIR / "5096.vital"
    if vital_path.exists():
        with tempfile.TemporaryDirectory(prefix="bis_e28_indep_") as tmpdir:
            stripped_path = Path(tmpdir) / "5096_eeg_only.vital"
            vf_full = vitaldb.VitalFile(str(vital_path))
            vitaldb.VitalFile(str(vital_path), track_names=["BIS/EEG1_WAV", "BIS/EEG2_WAV"]).to_vital(str(stripped_path), packed=False)
            vf_strip = vitaldb.VitalFile(str(stripped_path))

            vf_bad = vitaldb.VitalFile(str(vital_path))
            for tname, val in (("BIS/BIS", 99.9), ("BIS/SQI", 0.0), ("BIS/SR", 100.0), ("BIS/EMG", 99.0)):
                trk = vf_bad.find_track(tname)
                if trk is not None and getattr(trk, "recs", None):
                    for rec in trk.recs:
                        rec["val"] = float(val)

            out_full = infer_e28_from_vital_file(vf_full, locked_v2, e28_cfg, case_id=5096)
            out_strip = infer_e28_from_vital_file(vf_strip, locked_v2, e28_cfg, case_id=5096)
            out_bad = infer_e28_from_vital_file(vf_bad, locked_v2, e28_cfg, case_id=5096)
            for k in keys:
                assert np.array_equal(out_full[k], out_strip[k], equal_nan=True), f"VitalDB stripped mismatch on {k}"
                assert np.array_equal(out_full[k], out_bad[k], equal_nan=True), f"VitalDB poisoned mismatch on {k}"


if __name__ == "__main__":
    test_e28_config_load_and_inheritance()
    print("[PASS] test_e28_config_load_and_inheritance", flush=True)
    test_sed_zone_emg_bounds_gating_and_nan_safety()
    print("[PASS] test_sed_zone_emg_bounds_gating_and_nan_safety", flush=True)
    test_e28_directional_fusion_mechanics()
    print("[PASS] test_e28_directional_fusion_mechanics", flush=True)
    test_e28_eeg_only_independence_synthetic_and_vitaldb()
    print("[PASS] test_e28_eeg_only_independence_synthetic_and_vitaldb", flush=True)
    print("ALL E28 PIPELINE TESTS PASSED!")
