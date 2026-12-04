"""Unit and EEG-Only Input-Independence Tests for E27 Dual-Channel Adaptive Fusion."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

import vitaldb  # noqa: E402

from bis_reconstruction.core.artifact_quality import (  # noqa: E402
    QualityRuleConfig,
    SQI_STATE_VALID_GOOD,
)
from bis_reconstruction.core.dual_channel_fusion import (  # noqa: E402
    DualChannelFusionConfig,
    compute_independent_channel_quality,
    infer_e27_from_eeg_dict,
    infer_e27_from_vital_file,
    run_e27_adaptive_fusion,
)

NAS_VITAL_DIR = Path(
    r"\\192.168.1.103\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0\vital_files"
)
LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"
E27_FUSION_CFG_PATH = ROOT / "bis_reconstruction" / "configs" / "e27_fusion_config.json"


def _make_clean_fusion_inputs(n: int = 120) -> dict:
    caseid = np.full(n, 7001, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)
    ch1_sigs = {
        "valid": np.ones(n, dtype=bool),
        "hard_bad": np.zeros(n, dtype=bool),
        "warn_bad": np.zeros(n, dtype=bool),
        "phys_sup": np.zeros(n, dtype=bool),
        "lead_off_severe": np.zeros(n, dtype=bool),
        "drift_bad": np.zeros(n, dtype=bool),
        "pulse_train": np.zeros(n, dtype=bool),
        "dc_step": np.zeros(n, dtype=np.float64),
        "crest": np.full(n, 4.2, dtype=np.float64),
    }
    ch2_sigs = {k: v.copy() for k, v in ch1_sigs.items()}
    feats = {
        "caseid": caseid,
        "seg": seg,
        "seg_elapsed_s": np.full(n, 120.0) + np.arange(n, dtype=np.float64) * 0.5,
        "std_2s_ch1": np.full(n, 16.0),
        "ptp_2s_ch1": np.full(n, 70.0),
        "raw_dc_abs_ch1": np.full(n, 10.0),
        "absdiff_p99_ch1": np.full(n, 7.0),
        "repeat_frac_ch1": np.zeros(n),
        "kurtosis_ch1": np.full(n, 3.0),
        "hf_47_63_frac_ch1": np.full(n, 0.018),
        "line50_60_frac_ch1": np.full(n, 0.012),
        "lf_05_3_frac_ch1": np.full(n, 0.52),
        "spec_ent_05_47_ch1": np.full(n, 0.62),
        "valid_psd_cnt_ob_ch1": np.full(n, 30.0),
        "std_2s_ch2": np.full(n, 16.0),
        "ptp_2s_ch2": np.full(n, 70.0),
        "raw_dc_abs_ch2": np.full(n, 10.0),
        "absdiff_p99_ch2": np.full(n, 7.0),
        "repeat_frac_ch2": np.zeros(n),
        "kurtosis_ch2": np.full(n, 3.0),
        "hf_47_63_frac_ch2": np.full(n, 0.018),
        "line50_60_frac_ch2": np.full(n, 0.012),
        "lf_05_3_frac_ch2": np.full(n, 0.52),
        "spec_ent_05_47_ch2": np.full(n, 0.62),
        "valid_psd_cnt_ob_ch2": np.full(n, 30.0),
        "ch1_ch2_corr_2s": np.full(n, 0.88),
    }
    fsm4 = {
        "sqi_state": np.full(n, SQI_STATE_VALID_GOOD, dtype=np.uint8),
        "channel_valid_mask": np.full(n, 3, dtype=np.uint8),
        "physiological_suppression": np.zeros(n, dtype=bool),
        "ch1_signals": ch1_sigs,
        "ch2_signals": ch2_sigs,
    }
    return {
        "feats": feats,
        "fsm4": fsm4,
        "qbase": QualityRuleConfig(),
        "m1_raw": np.full(n, 45.0),
        "m2_raw": np.full(n, 45.0),
        "gw1": np.full(n, 0.85),
        "gw2": np.full(n, 0.85),
        "c1_1": np.full(n, -2.5),
        "c2_1": np.full(n, -14.0),
        "c3_1": np.full(n, 7.5),
        "c1_2": np.full(n, -2.5),
        "c2_2": np.full(n, -14.0),
        "c3_2": np.full(n, 7.5),
    }


def test_independent_channel_quality_zero_cross_contamination() -> None:
    base = _make_clean_fusion_inputs(80)
    cfg = DualChannelFusionConfig()
    ps = base["fsm4"]["physiological_suppression"]

    q1_a = compute_independent_channel_quality(base["feats"], "ch1", base["fsm4"]["ch1_signals"], ps, base["qbase"], cfg)
    q2_a = compute_independent_channel_quality(base["feats"], "ch2", base["fsm4"]["ch2_signals"], ps, base["qbase"], cfg)

    # Poison ch2 severely and scramble cross-channel correlation corr12
    poison_ch2_feats = {
        **base["feats"],
        "std_2s_ch2": np.full(80, 0.1),
        "ptp_2s_ch2": np.full(80, 220.0),
        "raw_dc_abs_ch2": np.full(80, 900.0),
        "absdiff_p99_ch2": np.full(80, 95.0),
        "repeat_frac_ch2": np.full(80, 0.8),
        "kurtosis_ch2": np.full(80, 25.0),
        "hf_47_63_frac_ch2": np.full(80, 0.65),
        "line50_60_frac_ch2": np.full(80, 0.50),
        "lf_05_3_frac_ch2": np.full(80, 0.99),
        "spec_ent_05_47_ch2": np.full(80, 0.98),
        "valid_psd_cnt_ob_ch2": np.zeros(80),
        "ch1_ch2_corr_2s": np.linspace(-0.95, 0.95, 80),
    }
    ch2_bad_sigs = {
        "valid": np.zeros(80, dtype=bool),
        "hard_bad": np.ones(80, dtype=bool),
        "warn_bad": np.ones(80, dtype=bool),
        "phys_sup": np.zeros(80, dtype=bool),
        "lead_off_severe": np.ones(80, dtype=bool),
        "drift_bad": np.ones(80, dtype=bool),
        "pulse_train": np.ones(80, dtype=bool),
        "dc_step": np.full(80, 120.0),
        "crest": np.full(80, 18.0),
    }
    q1_b = compute_independent_channel_quality(poison_ch2_feats, "ch1", base["fsm4"]["ch1_signals"], ps, base["qbase"], cfg)
    assert np.array_equal(q1_a["q"], q1_b["q"], equal_nan=True), "Q1 must be completely decoupled from ch2 and corr12"
    for sk in q1_a["subscores"]:
        assert np.array_equal(q1_a["subscores"][sk], q1_b["subscores"][sk], equal_nan=True), f"Q1 subscore {sk} leaked ch2"

    # Symmetric check: poison ch1 and verify Q2 stays bit-for-bit identical
    poison_ch1_feats = {
        **base["feats"],
        "hf_47_63_frac_ch1": np.full(80, 0.50),
        "line50_60_frac_ch1": np.full(80, 0.45),
        "std_2s_ch1": np.full(80, 150.0),
        "ch1_ch2_corr_2s": np.full(80, -0.8),
    }
    q2_b = compute_independent_channel_quality(poison_ch1_feats, "ch2", base["fsm4"]["ch2_signals"], ps, base["qbase"], cfg)
    assert np.array_equal(q2_a["q"], q2_b["q"], equal_nan=True), "Q2 must be completely decoupled from ch1 and corr12"

    # Also verify full fusion Q1 invariant when ch2 + corr12 change
    f1 = run_e27_adaptive_fusion(
        base["feats"], base["m1_raw"], base["m2_raw"], base["gw1"], base["gw2"],
        base["c1_1"], base["c2_1"], base["c3_1"], base["c1_2"], base["c2_2"], base["c3_2"],
        base["fsm4"], base["qbase"], cfg, mode="c3_quality_compat",
    )
    fsm4_p2 = {**base["fsm4"], "ch2_signals": ch2_bad_sigs}
    f2 = run_e27_adaptive_fusion(
        poison_ch2_feats, base["m1_raw"], base["m2_raw"], base["gw1"], base["gw2"],
        base["c1_1"], base["c2_1"], base["c3_1"], base["c1_2"], base["c2_2"], base["c3_2"],
        fsm4_p2, base["qbase"], cfg, mode="c3_quality_compat",
    )
    assert np.array_equal(f1["Q1"], f2["Q1"], equal_nan=True), "Fusion Q1 changed when ch2 poisoned"


def test_genuine_suppression_vs_artifact_q_fidelity() -> None:
    inp = _make_clean_fusion_inputs(80)
    feats = inp["feats"]
    sigs = inp["fsm4"]["ch1_signals"]
    ps = inp["fsm4"]["physiological_suppression"]

    # Epochs 0..39: genuine low-amp 1/f burst suppression
    feats["std_2s_ch1"][:40] = 3.2
    feats["ptp_2s_ch1"][:40] = 14.0
    feats["absdiff_p99_ch1"][:40] = 2.0
    feats["lf_05_3_frac_ch1"][:40] = 0.65
    feats["hf_47_63_frac_ch1"][:40] = 0.015
    feats["line50_60_frac_ch1"][:40] = 0.010
    feats["spec_ent_05_47_ch1"][:40] = 0.58
    sigs["phys_sup"][:40] = True
    ps[:40] = True

    # Epochs 40..79: mixed HF/line/artifact contamination
    feats["std_2s_ch1"][40:] = 95.0
    feats["absdiff_p99_ch1"][40:] = 65.0
    feats["hf_47_63_frac_ch1"][40:] = 0.35
    feats["line50_60_frac_ch1"][40:] = 0.28
    feats["spec_ent_05_47_ch1"][40:] = 0.94
    sigs["warn_bad"][40:] = True

    q_res = compute_independent_channel_quality(feats, "ch1", sigs, ps, inp["qbase"], DualChannelFusionConfig())
    assert np.all(q_res["q"][:40] >= 75.0), f"Genuine suppression Q1 dropped too low: {q_res['q'][:40].min()}"
    assert np.all(q_res["q_inst"][40:] < 10.0), f"Instantaneous artifact Q1 stayed too high: {q_res['q_inst'][40:].max()}"
    assert np.all(q_res["q"][65:] < 50.0), f"Settled artifact Q1 stayed too high: {q_res['q'][65:].max()}"


def test_symmetric_branch_conflict_and_spectral_compat() -> None:
    n = 100
    base = _make_clean_fusion_inputs(n)
    cfg = DualChannelFusionConfig(w2_clean_prior=0.18, w2_clean_cap=0.35)

    out_a = run_e27_adaptive_fusion(
        base["feats"], base["m1_raw"], base["m2_raw"],
        np.full(n, 0.70), np.full(n, 0.70),
        base["c1_1"], base["c2_1"], base["c3_1"], base["c1_2"], base["c2_2"], base["c3_2"],
        base["fsm4"], base["qbase"], cfg, mode="c3_quality_compat",
    )
    out_b = run_e27_adaptive_fusion(
        base["feats"], base["m1_raw"], base["m2_raw"],
        np.full(n, 0.35), np.full(n, 0.75),
        base["c1_1"], base["c2_1"], base["c3_1"], base["c1_2"], base["c2_2"], base["c3_2"],
        base["fsm4"], base["qbase"], cfg, mode="c3_quality_compat",
    )
    out_c = run_e27_adaptive_fusion(
        base["feats"], base["m1_raw"], base["m2_raw"],
        np.full(n, 0.75), np.full(n, 0.35),
        base["c1_1"], base["c2_1"], base["c3_1"], base["c1_2"], base["c2_2"], base["c3_2"],
        base["fsm4"], base["qbase"], cfg, mode="c3_quality_compat",
    )
    assert np.allclose(out_b["compat_score"], out_c["compat_score"], atol=1e-12), "Branch conflict score must be symmetric"
    assert np.allclose(out_b["w2_both_good"], out_c["w2_both_good"], atol=1e-12), "w2_both_good must damp +/- conflict identically"
    assert np.all(out_b["compat_score"] < out_a["compat_score"] - 0.15)
    assert np.all(out_b["w2_both_good"] < out_a["w2_both_good"] - 0.05)

    out_d = run_e27_adaptive_fusion(
        base["feats"], base["m1_raw"], np.full(n, 51.0),
        np.full(n, 0.70), np.full(n, 0.70),
        base["c1_1"], base["c2_1"], base["c3_1"],
        base["c1_2"] + 3.0, base["c2_2"] + 3.0, base["c3_2"] + 2.5,
        base["fsm4"], base["qbase"], cfg, mode="c3_quality_compat",
    )
    assert out_d["compat_score"][-1] < out_a["compat_score"][-1] - 0.30
    assert out_d["w2_both_good"][-1] < out_a["w2_both_good"][-1] * 0.5


def test_cvm_outage_no_leakage_and_hysteretic_fallback() -> None:
    n = 280
    inp = _make_clean_fusion_inputs(n)
    feats = inp["feats"]
    fsm4 = inp["fsm4"]
    cvm = fsm4["channel_valid_mask"]
    cfg = DualChannelFusionConfig(
        w2_clean_prior=0.18,
        q_ema_tau_sec=2.0,
        enable_soft_fallback=True,
        fallback_q1_enter=68.0,
        fallback_q1_exit=78.0,
        fallback_margin=12.0,
        fallback_dwell_enter=8,
        fallback_dwell_exit=16,
    )

    # 0..39: cvm==1 (Ch2Outage) -> zero leakage w2_target == 0.0
    cvm[0:40] = 1
    fsm4["ch2_signals"]["valid"][0:40] = False
    fsm4["ch2_signals"]["hard_bad"][0:40] = True
    feats["std_2s_ch2"][0:40] = 0.05

    # 40..99: cvm==2 (Ch1Outage) -> full handover to Ch2 (w2_target == 1.0)
    cvm[40:100] = 2
    fsm4["ch1_signals"]["valid"][40:100] = False
    fsm4["ch1_signals"]["hard_bad"][40:100] = True
    feats["std_2s_ch1"][40:100] = 0.05
    inp["m1_raw"][40:100] = np.nan

    # 100..129: both clean -> recover cleanly to Ch1
    # 130..133: brief 4-epoch dip (< 8 enter epochs) -> must NOT trigger premature chatter to Ch2
    feats["hf_47_63_frac_ch1"][130:134] = 0.45
    feats["line50_60_frac_ch1"][130:134] = 0.35
    # 134..155: mild noise above fallback_q1_enter=68 -> stay on Ch1
    feats["hf_47_63_frac_ch1"][134:156] = 0.14
    # 156..205: sustained strong Ch1 degradation (Q1 drops < 68, Q2-Q1 >= 12) -> switch to Ch2
    feats["hf_47_63_frac_ch1"][156:206] = 0.32
    feats["line50_60_frac_ch1"][156:206] = 0.28
    feats["spec_ent_05_47_ch1"][156:206] = 0.90
    # 206..225: partial improvement (stays inside [68, 78) hysteresis band -> keep Ch2!)
    feats["hf_47_63_frac_ch1"][206:226] = 0.14
    # 226..279: full recovery -> return cleanly to Ch1

    out = run_e27_adaptive_fusion(
        feats, inp["m1_raw"], inp["m2_raw"], inp["gw1"], inp["gw2"],
        inp["c1_1"], inp["c2_1"], inp["c3_1"], inp["c1_2"], inp["c2_2"], inp["c3_2"],
        fsm4, inp["qbase"], cfg, mode="c3_quality_compat",
    )

    required_keys = (
        "bis_final", "bis_realtime", "bis_with_hold",
        "w1", "w2", "w2_target", "active_channel",
        "valid_state", "channel_regime", "switch_events",
        "Q1", "Q2", "compat_score",
    )
    for k in required_keys:
        assert k in out, f"Missing output key: {k}"
        assert len(out[k]) == n

    assert np.all(out["w2_target"][0:40] == 0.0), "Ch2Outage (cvm=1) leaked non-zero Ch2 target weight!"
    assert np.all(out["active_channel"][0:40] == 1)
    assert np.all(out["w2_target"][40:100] == 1.0), "Ch1Outage (cvm=2) failed to assign w2_target=1.0"
    assert np.all(out["active_channel"][40:100] == 2)
    assert out["w2"][99] > 0.85

    assert np.all(out["active_channel"][125:156] == 1), f"Brief/mild dip triggered switch chatter: Q1={out['Q1'][125:156].min():.1f}"
    assert out["active_channel"][205] == 2, f"Sustained Q1 degradation failed Ch2 fallback: Q1={out['Q1'][205]:.1f}, Q2={out['Q2'][205]:.1f}"
    assert out["active_channel"][225] == 2, f"Dropped Ch2 inside hysteresis band: Q1={out['Q1'][225]:.1f}"
    assert out["active_channel"][-1] == 1, f"Failed to recover to Ch1: Q1={out['Q1'][-1]:.1f}"
    assert int(np.sum(out["switch_events"])) <= 6


def test_e27_eeg_only_independence_synthetic_and_vitaldb() -> None:
    assert LOCKED_V2_PATH.exists(), f"Missing {LOCKED_V2_PATH}"
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))

    if E27_FUSION_CFG_PATH.exists():
        e27_cfg = json.loads(E27_FUSION_CFG_PATH.read_text(encoding="utf-8"))
        cfgs = {
            "c1_fallback": DualChannelFusionConfig.from_dict(e27_cfg["M3_c1_fallback"]),
            "c2_quality_weighted": DualChannelFusionConfig.from_dict(e27_cfg["M4_c2_quality_weighted"]),
            "c3_quality_compat": DualChannelFusionConfig.from_dict(e27_cfg["M5_c3_quality_compat"]),
        }
    else:
        cfgs = {
            "c1_fallback": DualChannelFusionConfig(enable_soft_fallback=False),
            "c2_quality_weighted": DualChannelFusionConfig(enable_soft_fallback=True),
            "c3_quality_compat": DualChannelFusionConfig(enable_soft_fallback=False, q1_need_boost=0.85),
        }

    # 1. Synthetic EEG-only independence check across M3/M4/M5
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
    check_keys = ("bis_final", "bis_realtime", "bis_with_hold", "w1", "w2", "active_channel", "valid_state", "channel_regime", "switch_events", "Q1", "Q2", "compat_score")
    for mode_name, fcfg in cfgs.items():
        oc = infer_e27_from_eeg_dict(d_eeg, locked_v2, fcfg, mode=mode_name)
        op = infer_e27_from_eeg_dict(d_poison, locked_v2, fcfg, mode=mode_name)
        for k in check_keys:
            assert np.array_equal(oc[k], op[k], equal_nan=True), f"Synthetic {mode_name} independence mismatch on {k}"

    # 2. Genuine NAS VitalDB file test on validation case 5096: full vs stripped EEG1/EEG2 vs poisoned commercial tracks
    vital_path = NAS_VITAL_DIR / "5096.vital"
    if vital_path.exists():
        with tempfile.TemporaryDirectory(prefix="bis_e27_indep_") as tmpdir:
            tmp_path = Path(tmpdir)
            vf_full = vitaldb.VitalFile(str(vital_path))
            stripped_path = tmp_path / "5096_eeg_only.vital"
            vitaldb.VitalFile(str(vital_path), track_names=["BIS/EEG1_WAV", "BIS/EEG2_WAV"]).to_vital(str(stripped_path), packed=False)
            vf_strip = vitaldb.VitalFile(str(stripped_path))

            vf_bad = vitaldb.VitalFile(str(vital_path))
            for tname, val in (("BIS/BIS", 99.9), ("BIS/SQI", 0.0), ("BIS/SR", 100.0), ("BIS/EMG", 99.0)):
                trk = vf_bad.find_track(tname)
                if trk is not None and getattr(trk, "recs", None):
                    for rec in trk.recs:
                        rec["val"] = float(val)

            for mode_name, fcfg in cfgs.items():
                out_full = infer_e27_from_vital_file(vf_full, locked_v2, fcfg, mode=mode_name, case_id=5096)
                out_strip = infer_e27_from_vital_file(vf_strip, locked_v2, fcfg, mode=mode_name, case_id=5096)
                out_bad = infer_e27_from_vital_file(vf_bad, locked_v2, fcfg, mode=mode_name, case_id=5096)
                for k in check_keys:
                    assert np.array_equal(out_full[k], out_strip[k], equal_nan=True), f"VitalDB stripped {mode_name} mismatch on {k}"
                    assert np.array_equal(out_full[k], out_bad[k], equal_nan=True), f"VitalDB poisoned {mode_name} mismatch on {k}"


if __name__ == "__main__":
    test_independent_channel_quality_zero_cross_contamination()
    print("[PASS] test_independent_channel_quality_zero_cross_contamination", flush=True)
    test_genuine_suppression_vs_artifact_q_fidelity()
    print("[PASS] test_genuine_suppression_vs_artifact_q_fidelity", flush=True)
    test_symmetric_branch_conflict_and_spectral_compat()
    print("[PASS] test_symmetric_branch_conflict_and_spectral_compat", flush=True)
    test_cvm_outage_no_leakage_and_hysteretic_fallback()
    print("[PASS] test_cvm_outage_no_leakage_and_hysteretic_fallback", flush=True)
    test_e27_eeg_only_independence_synthetic_and_vitaldb()
    print("[PASS] test_e27_eeg_only_independence_synthetic_and_vitaldb (bit-for-bit 0.0 diff)", flush=True)
    print("ALL E27 DUAL-CHANNEL FUSION TESTS PASSED!")
