"""White-box unit tests for E29-B independent dual-channel quality, 3-state FSM, and decision."""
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

from bis_reconstruction.core.artifact_quality import SQI_STATE_VALID_GOOD  # noqa: E402
from bis_reconstruction.core.e28_pipeline import E28Config  # noqa: E402
from bis_reconstruction.core.e29b_decision import (  # noqa: E402
    CH_STATE_FAILED,
    CH_STATE_NORMAL,
    CH_STATE_TRANSIENT,
    E29BConfig,
    E29BDecisionConfig,
    E29BQualityConfig,
    compute_e29b_sqi_system,
    detect_pulse_train_b2,
    infer_e29b_from_eeg_dict,
    infer_e29b_from_vital_file,
    run_e29b_decision,
)
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict  # noqa: E402


LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"
DEFAULT_E28_CONFIG_PATH = ROOT / "bis_reconstruction" / "configs" / "e28_config.json"
NAS_VITAL_DIR = Path(
    r"\\192.168.1.103\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0\vital_files"
)


def _make_clean_feats(n: int = 200, *, caseid: int = 9001) -> dict:
    return {
        "caseid": np.full(n, caseid, dtype=np.int32),
        "seg": np.zeros(n, dtype=np.int32),
        "t_pc": np.arange(n, dtype=np.float64) * 0.5,
        "seg_elapsed_s": np.arange(n, dtype=np.float64) * 0.5,
        "flags": np.zeros(n, dtype=np.uint32),
        "flag_bits": {"openbsr_map_ch1": 0, "openbsr_map_ch2": 1},
        "c1_ob_ch1": np.full(n, -2.5, dtype=np.float64),
        "c2_ob_ch1": np.full(n, -14.0, dtype=np.float64),
        "c3_ob_ch1": np.full(n, 7.0, dtype=np.float64),
        "openbsr_ch1": np.zeros(n, dtype=np.float64),
        "valid_psd_cnt_ob_ch1": np.full(n, 30.0, dtype=np.float64),
        "pow_47_63_db_ch1": np.full(n, -12.0, dtype=np.float64),
        "c1_ob_ch2": np.full(n, -2.6, dtype=np.float64),
        "c2_ob_ch2": np.full(n, -14.2, dtype=np.float64),
        "c3_ob_ch2": np.full(n, 6.8, dtype=np.float64),
        "openbsr_ch2": np.zeros(n, dtype=np.float64),
        "valid_psd_cnt_ob_ch2": np.full(n, 30.0, dtype=np.float64),
        "pow_47_63_db_ch2": np.full(n, -12.0, dtype=np.float64),
        "std_2s_ch1": np.full(n, 15.0, dtype=np.float64),
        "ptp_2s_ch1": np.full(n, 75.0, dtype=np.float64),
        "raw_dc_abs_ch1": np.full(n, 10.0, dtype=np.float64),
        "absdiff_p99_ch1": np.full(n, 8.0, dtype=np.float64),
        "repeat_frac_ch1": np.zeros(n, dtype=np.float64),
        "kurtosis_ch1": np.full(n, 3.0, dtype=np.float64),
        "hf_47_63_frac_ch1": np.full(n, 0.02, dtype=np.float64),
        "line50_60_frac_ch1": np.full(n, 0.01, dtype=np.float64),
        "lf_05_3_frac_ch1": np.full(n, 0.55, dtype=np.float64),
        "spec_ent_05_47_ch1": np.full(n, 0.65, dtype=np.float64),
        "std_2s_ch2": np.full(n, 14.0, dtype=np.float64),
        "ptp_2s_ch2": np.full(n, 70.0, dtype=np.float64),
        "raw_dc_abs_ch2": np.full(n, 10.0, dtype=np.float64),
        "absdiff_p99_ch2": np.full(n, 7.5, dtype=np.float64),
        "repeat_frac_ch2": np.zeros(n, dtype=np.float64),
        "kurtosis_ch2": np.full(n, 3.0, dtype=np.float64),
        "hf_47_63_frac_ch2": np.full(n, 0.02, dtype=np.float64),
        "line50_60_frac_ch2": np.full(n, 0.01, dtype=np.float64),
        "lf_05_3_frac_ch2": np.full(n, 0.54, dtype=np.float64),
        "spec_ent_05_47_ch2": np.full(n, 0.66, dtype=np.float64),
        "ch1_ch2_corr_2s": np.full(n, 0.90, dtype=np.float64),
    }


def test_b1_cross_channel_independence() -> None:
    cfg = E29BQualityConfig()
    f_clean = _make_clean_feats(160)
    res_clean = compute_e29b_sqi_system(f_clean, cfg=cfg)

    # Corrupt Ch2 completely + invert/break inter-channel correlation
    f_corrupt_ch2 = _make_clean_feats(160)
    f_corrupt_ch2["std_2s_ch2"][:] = 0.0
    f_corrupt_ch2["ptp_2s_ch2"][:] = 0.0
    f_corrupt_ch2["repeat_frac_ch2"][:] = 1.0
    f_corrupt_ch2["raw_dc_abs_ch2"][:] = 2500.0
    f_corrupt_ch2["hf_47_63_frac_ch2"][:] = 0.60
    f_corrupt_ch2["absdiff_p99_ch2"][:] = 150.0
    f_corrupt_ch2["ch1_ch2_corr_2s"][:] = -0.35
    res_bad2 = compute_e29b_sqi_system(f_corrupt_ch2, cfg=cfg)

    for k in ("sqi_ch1", "q_inst_ch1", "ch1_valid", "ch1_state"):
        assert np.array_equal(res_clean[k], res_bad2[k], equal_nan=True), f"Ch2 corrupted Ch1 field {k}"
    assert np.all(res_bad2["sqi_ch1"] == 100.0)
    assert np.all(res_bad2["ch1_valid"][35:])
    assert np.all(res_bad2["ch1_state"][35:] == CH_STATE_NORMAL)
    assert not np.any(res_bad2["ch2_valid"][35:])
    assert np.all(res_bad2["ch2_state"][35:] == CH_STATE_FAILED)

    # Symmetric check: corrupting Ch1 + breaking corr12 leaves Ch2 identical
    f_corrupt_ch1 = _make_clean_feats(160)
    f_corrupt_ch1["std_2s_ch1"][:] = 0.0
    f_corrupt_ch1["repeat_frac_ch1"][:] = 1.0
    f_corrupt_ch1["ch1_ch2_corr_2s"][:] = 0.05
    res_bad1 = compute_e29b_sqi_system(f_corrupt_ch1, cfg=cfg)
    for k in ("sqi_ch2", "q_inst_ch2", "ch2_valid", "ch2_state"):
        assert np.array_equal(res_clean[k], res_bad1[k], equal_nan=True), f"Ch1 corrupted Ch2 field {k}"
    assert not np.any(res_bad1["ch1_valid"][35:])
    assert np.all(res_bad1["ch1_state"][35:] == CH_STATE_FAILED)


def test_b1_benign_awake_spectral_morphology_and_phys_sup() -> None:
    cfg = E29BQualityConfig()
    # Clean awake / light-anesthesia morphology that historical E20 penalized heavily (Case 2136 / 5043)
    f_awake = _make_clean_feats(120)
    f_awake["lf_05_3_frac_ch1"][:] = 0.08
    f_awake["spec_ent_05_47_ch1"][:] = 0.90
    f_awake["kurtosis_ch1"][:] = 3.2
    f_awake["ch1_ch2_corr_2s"][:] = 0.15
    res_awake = compute_e29b_sqi_system(f_awake, cfg=cfg)
    assert np.all(res_awake["q_inst_ch1"] == 100.0), f"Awake EEG penalized: min={res_awake['q_inst_ch1'].min()}"
    assert np.all(res_awake["ch1_valid"][30:])
    assert np.all(res_awake["ch1_state"][30:] == CH_STATE_NORMAL)

    # Genuine deep physiological burst-suppression: low std but dominant low-freq EEG + BSR >= 5
    f_bsr = _make_clean_feats(120)
    f_bsr["openbsr_ch1"][40:] = 45.0
    f_bsr["std_2s_ch1"][40:] = 1.1
    f_bsr["ptp_2s_ch1"][40:] = 14.0
    f_bsr["absdiff_p99_ch1"][40:] = 3.0
    f_bsr["lf_05_3_frac_ch1"][40:] = 0.48
    f_bsr["spec_ent_05_47_ch1"][40:] = 0.58
    res_bsr = compute_e29b_sqi_system(f_bsr, cfg=cfg)
    assert np.all(res_bsr["physiological_suppression"][40:])
    assert np.all(res_bsr["ch1_valid"][40:])
    assert np.all(res_bsr["sqi_state"][40:] == SQI_STATE_VALID_GOOD)

    # Open-lead white noise, flatline, ADC repeat freeze, DC saturation -> FAILED
    f_faults = _make_clean_feats(200)
    # [40:70] flatline
    f_faults["std_2s_ch1"][40:70] = 1e-4
    # [80:110] open-lead white noise (low std & low LF & bsr=0)
    f_faults["std_2s_ch1"][80:110] = 0.9
    f_faults["lf_05_3_frac_ch1"][80:110] = 0.10
    # [120:150] ADC repeat freeze
    f_faults["repeat_frac_ch1"][120:150] = 0.95
    # [160:190] DC saturation
    f_faults["raw_dc_abs_ch1"][160:190] = 2000.0
    res_f = compute_e29b_sqi_system(f_faults, cfg=cfg)
    for lo, hi, lbl in [(40, 70, "flatline"), (80, 110, "open_lead"), (120, 150, "repeat"), (160, 190, "dc_sat")]:
        assert not np.any(res_f["ch1_valid"][lo:hi]), f"{lbl} remained valid"
        assert np.all(res_f["ch1_state"][lo:hi] == CH_STATE_FAILED), f"{lbl} not FAILED"
        assert np.all(res_f["ch1_signals"]["is_disconnected"][lo:hi]), f"{lbl} not disconnected"


def test_b2_pulse_recovery_modes_and_hangover_fix() -> None:
    # Real 5s periodic pulse train (impulses at epochs 40, 50, ..., 120) followed by quiet 121..219
    def _pulse_feats() -> dict:
        f = _make_clean_feats(220)
        pulse_idx = list(range(40, 121, 10))
        for idx in pulse_idx:
            f["absdiff_p99_ch1"][idx] = 35.0
            f["ptp_2s_ch1"][idx] = 120.0
            f["kurtosis_ch1"][idx] = 12.0
        return f

    f_p = _pulse_feats()
    cfg_fixed = E29BQualityConfig(pulse_recovery_mode="fixed_20s", transient_switches_outage=True)
    cfg_short = E29BQualityConfig(pulse_recovery_mode="short_hold", transient_switches_outage=True)
    cfg_early = E29BQualityConfig(pulse_recovery_mode="early_exit", transient_switches_outage=True)

    p_fixed = detect_pulse_train_b2(f_p, "ch1", None, cfg_fixed)["pulse_train"]
    p_short = detect_pulse_train_b2(f_p, "ch1", None, cfg_short)["pulse_train"]
    p_early = detect_pulse_train_b2(f_p, "ch1", None, cfg_early)["pulse_train"]

    # Zero chattering inside active 5s pulse train (first pair hit at 50, steady active through 120)
    assert np.all(p_early[50:121]), f"Early exit chattered inside active pulse train: {p_early[50:121]}"
    assert np.all(p_fixed[50:121])
    # Post-stop latency after last pulse at 120
    last_on_fixed = int(np.flatnonzero(p_fixed)[-1])
    last_on_short = int(np.flatnonzero(p_short)[-1])
    last_on_early = int(np.flatnonzero(p_early)[-1])
    assert last_on_early - 120 == cfg_early.pulse_early_exit_clean_epochs - 1  # 13 epochs = 6.5s hold after last pulse
    assert last_on_short - 120 == cfg_short.pulse_short_hold_epochs - 1
    assert last_on_fixed - 120 == cfg_fixed.pulse_max_hold_epochs - 1
    assert last_on_early < last_on_fixed

    # End-to-end SQI recovery speed after pulse train stops
    sys_early = compute_e29b_sqi_system(f_p, cfg=cfg_early)
    sys_fixed = compute_e29b_sqi_system(f_p, cfg=cfg_fixed)
    rec_early = int(121 + np.flatnonzero(sys_early["ch1_valid"][121:])[0])
    rec_fixed = int(121 + np.flatnonzero(sys_fixed["ch1_valid"][121:])[0])
    assert rec_early < rec_fixed, f"early_exit ({rec_early}) not faster than fixed_20s ({rec_fixed})"

    # Post-severe-blowout fast clean-streak recovery removes 15s EMA hangover
    f_blow = _make_clean_feats(120)
    f_blow["ptp_2s_ch1"][40:46] = 600.0
    sys_fast = compute_e29b_sqi_system(f_blow, cfg=E29BQualityConfig(clean_recover_epochs=4))
    assert not np.any(sys_fast["ch1_valid"][40:46])
    # Should recover around epoch 46 + 4 - 1 = 49 (within 3.0s = 6 epochs), not >10s!
    rec_blow = int(np.flatnonzero(sys_fast["ch1_valid"][46:])[0])
    assert rec_blow <= 5, f"EMA hangover not resolved fast: recovered in {rec_blow} epochs"


def test_b3_selection_and_conditional_fusion_behaviors() -> None:
    n = 160
    feats = _make_clean_feats(n)
    q_cfg = E29BQualityConfig()

    # Create raw channel predictions, c1/c2, gw1
    m1_raw = np.full(n, 66.0, dtype=np.float64)
    m2_raw = np.full(n, 58.0, dtype=np.float64)  # discordant cooler Ch2 in light sedation
    gw1 = np.full(n, 0.25, dtype=np.float64)     # light anesthesia ramp
    c1_1 = np.full(n, -19.0, dtype=np.float64)
    c2_1 = np.full(n, -27.0, dtype=np.float64)
    c1_2 = np.full(n, -21.0, dtype=np.float64)
    c2_2 = np.full(n, -30.0, dtype=np.float64)

    # [40:70]: Deep concordant anesthesia (Y1=35, gw1=0.95, close metrics)
    m1_raw[40:70] = 35.0
    m2_raw[40:70] = 35.5
    gw1[40:70] = 0.95
    c1_1[40:70] = -21.0
    c1_2[40:70] = -21.2
    c2_1[40:70] = -31.0
    c2_2[40:70] = -30.8

    # [80:110]: Verified Ch1 HF inflation (Ch2 calm & clean, weak/moderate HF on Ch1)
    m1_raw[80:110] = 72.0
    m2_raw[80:110] = 44.0
    gw1[80:110] = 0.85
    c2_1[80:110] = -24.0
    c2_2[80:110] = -28.0
    c1_1[80:110] = -16.0
    c1_2[80:110] = -19.0
    feats["pow_47_63_db_ch1"][80:110] = -5.0
    feats["pow_47_63_db_ch2"][80:110] = -14.0
    feats["hf_47_63_frac_ch1"][80:110] = 0.18

    # [120:155]: Ch1 disconnected -> Ch2 must take over cleanly
    feats["std_2s_ch1"][120:155] = 0.0
    feats["repeat_frac_ch1"][120:155] = 1.0

    sqi_sys = compute_e29b_sqi_system(feats, cfg=q_cfg)

    # M2_SelectOnly: zero forced blending anywhere valid, switches cleanly only on outage
    out_m2 = run_e29b_decision(
        feats, m1_raw, m2_raw, gw1, c1_1, c2_1, c1_2, c2_2, sqi_sys,
        cfg=E29BDecisionConfig(mode="M2_SelectOnly"),
    )
    assert np.all(out_m2["w2_target"][30:40] == 0.0), "M2 dragged light sedation"
    assert np.all(out_m2["w2_target"][40:70] == 0.0), "M2 forced blend in valid dual-channel segment"
    assert np.all(out_m2["w2_target"][120:155] == 1.0), "M2 failed to take over on Ch1 disconnect"

    # M3_CondFusion: zero drag in calm light sedation [30:40], mild concordant blend [45:65], HF rescue [85:110], Ch2 outage [120:155]
    out_m3 = run_e29b_decision(
        feats, m1_raw, m2_raw, gw1, c1_1, c2_1, c1_2, c2_2, sqi_sys,
        cfg=E29BDecisionConfig(mode="M3_CondFusion"),
    )
    assert np.all(out_m3["w2_target"][30:40] == 0.0), f"M3 dragged light sedation: {out_m3['w2_target'][30:40]}"
    assert np.all(np.isclose(out_m3["w2_target"][50:70], 0.10)), f"M3 deep concordant w2={out_m3['w2_target'][50:70]}"
    assert np.all(out_m3["pos_rescue_mask"][90:110]) and np.all(out_m3["w2_target"][90:110] >= 0.40)
    assert np.all(out_m3["w2_target"][120:155] == 1.0)


def test_b4_light_and_magnitude_rescue() -> None:
    n = 160
    feats = _make_clean_feats(n)
    q_cfg = E29BQualityConfig(pulse_recovery_mode="short_hold", q_ema_tau_sec=8.0, clean_recover_epochs=2, transient_switches_outage=False, drift_switches_outage=False)
    b4_cfg = E29BDecisionConfig(
        mode="M3_CondFusion",
        enable_soft_switch=False,
        clean_blend_w2=0.38,
        clean_require_pair_close=False,
        enable_neg_ch2_clamp=True,
        qual_asym_max_w2=0.75,
        qual_asym_y1_cap=58.0,
        light_y1_ramp_lo=48.0,
        light_y1_ramp_hi=56.0,
        enable_mag_hf_scale=True,
        hf_rescue_awake_cap=72.0,
        hf_rescue_light_extra_ev=1,
        hf_rescue_max_weight=0.88,
    )

    m1_raw = np.full(n, 42.0, dtype=np.float64)
    m2_raw = np.full(n, 42.5, dtype=np.float64)
    gw1 = np.full(n, 0.90, dtype=np.float64)
    c1_1 = np.full(n, -21.0, dtype=np.float64)
    c2_1 = np.full(n, -30.0, dtype=np.float64)
    c1_2 = np.full(n, -21.2, dtype=np.float64)
    c2_2 = np.full(n, -30.1, dtype=np.float64)

    # [20:50]: Deep maintenance (<48), neg_clamp when Ch2 HF-inflated at [35:50]
    c2_2[35:50] = -26.0
    c1_2[35:50] = -18.5
    # [60:90]: Awake (>75) high HF EMG -> hf_rescue_awake_cap blocks false switch to lower Ch2!
    m1_raw[60:90] = 84.0
    m2_raw[60:90] = 65.0
    gw1[60:90] = 0.05
    c2_1[60:90] = -20.0
    c2_2[60:90] = -25.0
    c1_1[60:90] = -15.0
    c1_2[60:90] = -18.0
    feats["pow_47_63_db_ch1"][60:90] = -3.0
    feats["pow_47_63_db_ch2"][60:90] = -12.0
    # [100:130]: Strong Ch1 HF corruption in maintenance [45] even with p47_1 = -11 dB -> magnitude scale engages strongly (>= 0.70)!
    m1_raw[100:130] = 45.0
    m2_raw[100:130] = 38.0
    gw1[100:130] = 0.85
    c2_1[100:130] = -23.0
    c2_2[100:130] = -28.0
    c1_1[100:130] = -16.0
    c1_2[100:130] = -19.0
    feats["pow_47_63_db_ch1"][100:130] = -11.0
    feats["pow_47_63_db_ch2"][100:130] = -18.0
    feats["hf_47_63_frac_ch1"][100:130] = 0.20

    # Brief single-epoch drift blink [140] with drift_switches_outage=False -> TRANSIENT, NOT invalid outage
    feats["lf_05_3_frac_ch1"][140] = 0.92
    feats["ptp_2s_ch1"][140] = 175.0

    sqi_sys = compute_e29b_sqi_system(feats, cfg=q_cfg)
    assert sqi_sys["ch1_valid"][140] and sqi_sys["ch1_state"][140] == CH_STATE_TRANSIENT

    out = run_e29b_decision(feats, m1_raw, m2_raw, gw1, c1_1, c2_1, c1_2, c2_2, sqi_sys, cfg=b4_cfg)
    assert np.all(np.isclose(out["w2_target"][30:35], 0.38, atol=0.02)), f"Deep consensus w2={out['w2_target'][30:35]}"
    assert np.all(out["w2_target"][40:50] == 0.0), f"Neg Ch2 clamp failed: {out['w2_target'][40:50]}"
    assert not np.any(out["pos_rescue_mask"][70:90]) and np.all(out["w2_target"][70:90] == 0.0), "Awake HF falsely switched"
    assert np.all(out["pos_rescue_mask"][110:130]) and np.all(out["w2_target"][110:130] >= 0.70), f"Magnitude HF rescue too weak: {out['w2_target'][110:130]}"

    # Bilateral awake guard: Ch1>=74 with Ch2>=65 blocks rescue; Ch1>=74 with Ch2<65 rescues corrupted Ch1!
    feats_bi = _make_clean_feats(120)
    m1_bi = np.full(120, 82.0, dtype=np.float64)
    m2_bi = np.full(120, 80.0, dtype=np.float64)
    gw_bi = np.full(120, 0.10, dtype=np.float64)
    c2_1_bi = np.full(120, -21.0, dtype=np.float64)
    c2_2_bi = np.full(120, -26.0, dtype=np.float64)
    c1_1_bi = np.full(120, -15.0, dtype=np.float64)
    c1_2_bi = np.full(120, -19.0, dtype=np.float64)
    feats_bi["pow_47_63_db_ch1"][:] = -5.0
    feats_bi["pow_47_63_db_ch2"][:] = -14.0
    # Unilateral Ch1 inflation at [70:115] while Ch2 genuinely in maintenance (~45)
    m2_bi[65:120] = 44.0
    gw_bi[65:120] = 0.70
    sqi_bi = compute_e29b_sqi_system(feats_bi, cfg=q_cfg)
    bi_cfg = E29BDecisionConfig(
        mode="M3_CondFusion",
        enable_mag_hf_scale=True,
        hf_rescue_awake_cap=74.0,
        hf_rescue_awake_y2_min=65.0,
        hf_rescue_max_weight=0.88,
    )
    out_bi = run_e29b_decision(feats_bi, m1_bi, m2_bi, gw_bi, c1_1_bi, c2_1_bi, c1_2_bi, c2_2_bi, sqi_bi, cfg=bi_cfg)
    assert not np.any(out_bi["pos_rescue_mask"][20:60]), "Genuine bilateral awake triggered HF rescue"
    assert np.all(out_bi["pos_rescue_mask"][90:115]), "Unilateral Ch1 inflation (>=74 while Ch2<65) failed bilateral rescue"

    # E29BConfig JSON round-trip preserves tuple & scalar types bit-for-bit
    bundle = E29BConfig(quality=q_cfg, decision=bi_cfg, metadata={"stage": "unit"})
    reloaded = E29BConfig.from_dict(bundle.to_dict())
    assert reloaded == bundle and isinstance(reloaded.quality.hf_ramp, tuple)


def test_e29b_eeg_only_independence_synthetic_and_vitaldb() -> None:
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    e28_cfg = E28Config.from_json(DEFAULT_E28_CONFIG_PATH)
    q_cfg = E29BQualityConfig()

    d_eeg = _make_clean_feats(120, caseid=5096)
    d_poison = {
        **d_eeg,
        "bis": np.full(120, 99.9),
        "dev_sqi": np.zeros(120),
        "dev_sr": np.full(120, 100.0),
        "dev_emg": np.full(120, 99.0),
    }
    check_keys = (
        "bis_final", "bis_realtime", "bis_with_hold",
        "w2", "w2_target", "active_channel", "switch_events",
        "sqi_state", "channel_valid_mask", "ch1_valid", "ch2_valid",
        "ch1_state", "ch2_state", "sqi_ch1", "sqi_ch2",
    )
    for mode in ("M2_SelectOnly", "M3_CondFusion"):
        d_cfg = E29BDecisionConfig(mode=mode)
        oc = infer_e29b_from_eeg_dict(d_eeg, locked_v2, e28_cfg, q_cfg, d_cfg)
        op = infer_e29b_from_eeg_dict(d_poison, locked_v2, e28_cfg, q_cfg, d_cfg)
        for k in check_keys:
            assert np.array_equal(oc[k], op[k], equal_nan=True), f"Synthetic independence mismatch ({mode}) on {k}"

    vital_path = NAS_VITAL_DIR / "5096.vital"
    if vital_path.exists():
        macro_gap_s = float(locked_v2["ingest"]["macro_gap_s"])
        with tempfile.TemporaryDirectory(prefix="bis_e29b_indep_") as tmpdir:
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

            d_full = extract_eeg_only_feature_dict(vf_full.find_track("BIS/EEG1_WAV"), vf_full.find_track("BIS/EEG2_WAV"), float(vf_full.dtstart), case_id=5096, macro_gap_s=macro_gap_s)
            d_strip = extract_eeg_only_feature_dict(vf_strip.find_track("BIS/EEG1_WAV"), vf_strip.find_track("BIS/EEG2_WAV"), float(vf_strip.dtstart), case_id=5096, macro_gap_s=macro_gap_s)
            d_bad = extract_eeg_only_feature_dict(vf_bad.find_track("BIS/EEG1_WAV"), vf_bad.find_track("BIS/EEG2_WAV"), float(vf_bad.dtstart), case_id=5096, macro_gap_s=macro_gap_s)

            d_cfg = E29BDecisionConfig(mode="M3_CondFusion")
            out_full = infer_e29b_from_eeg_dict(d_full, locked_v2, e28_cfg, q_cfg, d_cfg)
            out_strip = infer_e29b_from_eeg_dict(d_strip, locked_v2, e28_cfg, q_cfg, d_cfg)
            out_bad = infer_e29b_from_eeg_dict(d_bad, locked_v2, e28_cfg, q_cfg, d_cfg)
            out_vf = infer_e29b_from_vital_file(vf_strip, locked_v2, e28_cfg, E29BConfig(quality=q_cfg, decision=d_cfg), case_id=5096)
            for k in check_keys:
                assert np.array_equal(out_full[k], out_strip[k], equal_nan=True), f"VitalDB stripped mismatch on {k}"
                assert np.array_equal(out_full[k], out_bad[k], equal_nan=True), f"VitalDB poisoned mismatch on {k}"
                assert np.array_equal(out_full[k], out_vf[k], equal_nan=True), f"VitalFile wrapper mismatch on {k}"


if __name__ == "__main__":
    test_b1_cross_channel_independence()
    print("[PASS] test_b1_cross_channel_independence", flush=True)
    test_b1_benign_awake_spectral_morphology_and_phys_sup()
    print("[PASS] test_b1_benign_awake_spectral_morphology_and_phys_sup", flush=True)
    test_b2_pulse_recovery_modes_and_hangover_fix()
    print("[PASS] test_b2_pulse_recovery_modes_and_hangover_fix", flush=True)
    test_b3_selection_and_conditional_fusion_behaviors()
    print("[PASS] test_b3_selection_and_conditional_fusion_behaviors", flush=True)
    test_b4_light_and_magnitude_rescue()
    print("[PASS] test_b4_light_and_magnitude_rescue", flush=True)
    test_e29b_eeg_only_independence_synthetic_and_vitaldb()
    print("[PASS] test_e29b_eeg_only_independence_synthetic_and_vitaldb", flush=True)
    print("ALL E29-B DECISION UNIT TESTS PASSED!")
