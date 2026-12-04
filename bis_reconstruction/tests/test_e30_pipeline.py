"""White-box unit tests for E30 isomorphic independent dual-channel pipeline."""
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

from bis_reconstruction.core.e30_pipeline import (  # noqa: E402
    E30Config,
    E30SelectionConfig,
    _select_primary_fallback,
    infer_e30_from_eeg_dict,
    infer_e30_from_vital_file,
    select_single_channel_bis_e30,
)
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict  # noqa: E402

def _resolve_nas_vital_dir() -> Path:
    for cand in (
        Path(r"\\172.21.133.95\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0\vital_files"),
        Path(r"\\192.168.1.103\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0\vital_files"),
    ):
        try:
            if cand.exists():
                return cand
        except OSError:
            continue
    return Path(r"\\172.21.133.95\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0\vital_files")


NAS_VITAL_DIR = _resolve_nas_vital_dir()

_CH1_OUT_KEYS = (
    "bis_raw",
    "bis_realtime",
    "bis_with_hold",
    "mixer_final",
    "general_weight",
    "emg_sed_reduction",
    "bsr_iso",
    "bsr_clean",
    "c1_held",
    "c2_held",
    "c3_held",
    "sqi",
    "q_inst",
    "valid",
    "channel_state",
    "sqi_state",
    "is_held",
    "is_disconnected",
    "is_transient",
    "phys_sup",
    "hard_bad",
    "pulse_train",
)


def _make_dual_feats(n: int = 240, *, caseid: int = 9101) -> dict:
    seg = np.zeros(n, dtype=np.int32)
    seg[n // 2 :] = 1
    seg_t = np.concatenate(
        [np.arange(n // 2, dtype=np.float64) * 0.5, np.arange(n - n // 2, dtype=np.float64) * 0.5]
    )
    t_idx = np.arange(n, dtype=np.float64)
    flags = np.zeros(n, dtype=np.uint32)
    # Burst-suppression episodes on Ch1 (bit 0) and differently timed on Ch2 (bit 1)
    flags[70:95] |= 1 << 0
    flags[150:168] |= 1 << 1

    return {
        "caseid": np.full(n, caseid, dtype=np.int32),
        "seg": seg,
        "t_pc": t_idx * 0.5,
        "seg_elapsed_s": seg_t,
        "flags": flags,
        "flag_bits": {"openbsr_map_ch1": 0, "openbsr_map_ch2": 1},
        "c1_ob_ch1": -2.4 + 0.3 * np.sin(t_idx / 12.0),
        "c2_ob_ch1": -14.5 + 1.2 * np.cos(t_idx / 15.0),
        "c3_ob_ch1": 7.2 + 0.8 * np.sin(t_idx / 20.0),
        "openbsr_ch1": np.where((t_idx >= 70) & (t_idx < 95), 18.0, 0.0),
        "valid_psd_cnt_ob_ch1": np.full(n, 30.0, dtype=np.float64),
        "pow_47_63_db_ch1": np.full(n, -11.5, dtype=np.float64),
        "c1_ob_ch2": -3.1 + 0.4 * np.cos(t_idx / 10.0),
        "c2_ob_ch2": -16.0 + 1.5 * np.sin(t_idx / 14.0),
        "c3_ob_ch2": 5.8 + 0.9 * np.cos(t_idx / 18.0),
        "openbsr_ch2": np.where((t_idx >= 150) & (t_idx < 168), 14.0, 0.0),
        "valid_psd_cnt_ob_ch2": np.full(n, 29.0, dtype=np.float64),
        "pow_47_63_db_ch2": np.full(n, -9.8, dtype=np.float64),
        "std_2s_ch1": np.full(n, 14.0, dtype=np.float64),
        "ptp_2s_ch1": np.full(n, 72.0, dtype=np.float64),
        "raw_dc_abs_ch1": np.full(n, 12.0, dtype=np.float64),
        "absdiff_p99_ch1": np.full(n, 8.0, dtype=np.float64),
        "repeat_frac_ch1": np.zeros(n, dtype=np.float64),
        "kurtosis_ch1": np.full(n, 3.1, dtype=np.float64),
        "hf_47_63_frac_ch1": np.full(n, 0.02, dtype=np.float64),
        "line50_60_frac_ch1": np.full(n, 0.01, dtype=np.float64),
        "lf_05_3_frac_ch1": np.full(n, 0.56, dtype=np.float64),
        "spec_ent_05_47_ch1": np.full(n, 0.64, dtype=np.float64),
        "std_2s_ch2": np.full(n, 16.5, dtype=np.float64),
        "ptp_2s_ch2": np.full(n, 82.0, dtype=np.float64),
        "raw_dc_abs_ch2": np.full(n, 18.0, dtype=np.float64),
        "absdiff_p99_ch2": np.full(n, 9.2, dtype=np.float64),
        "repeat_frac_ch2": np.full(n, 0.005, dtype=np.float64),
        "kurtosis_ch2": np.full(n, 3.4, dtype=np.float64),
        "hf_47_63_frac_ch2": np.full(n, 0.03, dtype=np.float64),
        "line50_60_frac_ch2": np.full(n, 0.015, dtype=np.float64),
        "lf_05_3_frac_ch2": np.full(n, 0.50, dtype=np.float64),
        "spec_ent_05_47_ch2": np.full(n, 0.68, dtype=np.float64),
        "ch1_ch2_corr_2s": np.full(n, 0.85, dtype=np.float64),
    }


def _assert_dict_arrays_equal(a: dict, b: dict, label: str) -> None:
    for key in _CH1_OUT_KEYS:
        assert np.array_equal(a[key], b[key], equal_nan=True), f"Mismatch in {label}.{key}"


def test_e30_zero_cross_channel_and_commercial_leak() -> None:
    cfg = E30Config.from_baseline_configs(bsr_fast_onset_mode="single_ch")
    f_clean = _make_dual_feats()
    r_clean = infer_e30_from_eeg_dict(f_clean, cfg)

    # Corrupt Ch2 completely, destroy cross-channel corr, inject poisoned commercial fields
    f_bad2 = _make_dual_feats()
    for k, v in list(f_bad2.items()):
        if k.endswith("_ch2") and isinstance(v, np.ndarray):
            f_bad2[k] = np.full_like(v, np.nan)
    f_bad2["std_2s_ch2"][:] = 0.0
    f_bad2["raw_dc_abs_ch2"][:] = 5000.0
    f_bad2["flags"] = f_bad2["flags"] | (1 << 1)
    f_bad2["ch1_ch2_corr_2s"][:] = -0.99
    f_bad2["bis"] = np.full(len(f_bad2["caseid"]), 5.0)
    f_bad2["dev_sqi"] = np.zeros(len(f_bad2["caseid"]))
    f_bad2["dev_sr"] = np.full(len(f_bad2["caseid"]), 100.0)
    r_bad2 = infer_e30_from_eeg_dict(f_bad2, cfg)
    _assert_dict_arrays_equal(r_clean["ch1"], r_bad2["ch1"], "ch1_under_corrupt_ch2")

    # Symmetric check: corrupt Ch1 completely -> Ch2 outputs must be bit-for-bit identical
    f_bad1 = _make_dual_feats()
    for k, v in list(f_bad1.items()):
        if k.endswith("_ch1") and isinstance(v, np.ndarray):
            f_bad1[k] = np.full_like(v, np.nan)
    f_bad1["std_2s_ch1"][:] = 0.0
    f_bad1["raw_dc_abs_ch1"][:] = 5000.0
    f_bad1["flags"] = f_bad1["flags"] | (1 << 0)
    f_bad1["ch1_ch2_corr_2s"][:] = np.nan
    r_bad1 = infer_e30_from_eeg_dict(f_bad1, cfg)
    _assert_dict_arrays_equal(r_clean["ch2"], r_bad1["ch2"], "ch2_under_corrupt_ch1")


def test_e30_exact_swap_isomorphism() -> None:
    for mode in ("none", "single_ch"):
        cfg = E30Config.from_baseline_configs(bsr_fast_onset_mode=mode)
        f_orig = _make_dual_feats()
        # Add asymmetric transient spike burst on Ch1 and lead loss on Ch2
        f_orig["absdiff_p99_ch1"][40:46] = 45.0
        f_orig["ptp_2s_ch1"][40:46] = 280.0
        f_orig["std_2s_ch2"][180:200] = 0.2
        f_orig["raw_dc_abs_ch2"][180:200] = 2000.0

        f_swap = dict(f_orig)
        for k in list(f_orig.keys()):
            if k.endswith("_ch1"):
                stem = k[:-4]
                f_swap[f"{stem}_ch1"] = f_orig[f"{stem}_ch2"].copy()
                f_swap[f"{stem}_ch2"] = f_orig[f"{stem}_ch1"].copy()
        # Swap openbsr_map bits 0 and 1
        fl = f_orig["flags"].copy()
        b0 = (fl >> 0) & 1
        b1 = (fl >> 1) & 1
        f_swap["flags"] = (fl & ~np.uint32(3)) | (b1 << 0) | (b0 << 1)

        r_orig = infer_e30_from_eeg_dict(f_orig, cfg)
        r_swap = infer_e30_from_eeg_dict(f_swap, cfg)

        _assert_dict_arrays_equal(r_orig["ch1"], r_swap["ch2"], f"swap_{mode}_1_to_2")
        _assert_dict_arrays_equal(r_orig["ch2"], r_swap["ch1"], f"swap_{mode}_2_to_1")


def test_e30_strict_single_channel_output_without_blending() -> None:
    cfg = E30Config.from_baseline_configs(
        selection=E30SelectionConfig(
            mode="best_valid_sqi",
            output_basis="with_hold",
            sqi_switch_margin=5.0,
            dwell_enter_epochs=2,
            dwell_exit_epochs=2,
        )
    )
    f = _make_dual_feats(260)
    # Make Ch1 slightly noisy in epochs 70..110 so Q2 > Q1 + 5
    f["hf_47_63_frac_ch1"][70:110] = 0.16
    # Make Ch1 disconnected in epochs 160..190 (Ch2 fallback)
    f["raw_dc_abs_ch1"][160:190] = 2000.0
    # Make BOTH disconnected in epochs 210..240
    f["raw_dc_abs_ch1"][210:240] = 2000.0
    f["raw_dc_abs_ch2"][210:240] = 2000.0

    res = infer_e30_from_eeg_dict(f, cfg)
    act = res["active_channel"]
    y = res["bis_out"]
    y1 = res["ch1"]["bis_with_hold"]
    y2 = res["ch2"]["bis_with_hold"]

    assert np.any(act == 1), "Expected epochs selecting Ch1"
    assert np.any(act == 2), "Expected epochs selecting Ch2"
    assert np.any(act == 0), "Expected epochs with no valid channel"

    m1 = act == 1
    m2 = act == 2
    m0 = act == 0
    assert np.array_equal(y[m1], y1[m1], equal_nan=True), "Ch1 active must equal BIS1 bit-for-bit"
    assert np.array_equal(y[m2], y2[m2], equal_nan=True), "Ch2 active must equal BIS2 bit-for-bit"
    assert np.all(np.isnan(y[m0])), "Both off outside hold must be NaN"


def test_e30_real_vital_stripping_and_swap_invariance() -> None:
    try:
        vp = NAS_VITAL_DIR / "5096.vital"
        if not vp.exists():
            return
    except OSError:
        return
    cfg = E30Config.from_baseline_configs(
        selection=E30SelectionConfig(mode="best_valid_sqi", sqi_switch_margin=5.0)
    )
    vf_full = vitaldb.VitalFile(str(vp))
    out_full = infer_e30_from_vital_file(vf_full, cfg, case_id=5096)

    with tempfile.TemporaryDirectory() as tmpdir:
        stripped = Path(tmpdir) / "5096_eeg_only.vital"
        vf_eeg = vitaldb.VitalFile(str(vp), track_names=["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
        vf_eeg.to_vital(str(stripped), packed=False)
        vf_reload = vitaldb.VitalFile(str(stripped))
        out_strip = infer_e30_from_vital_file(vf_reload, cfg, case_id=5096)

    _assert_dict_arrays_equal(out_full["ch1"], out_strip["ch1"], "5096_strip_ch1")
    _assert_dict_arrays_equal(out_full["ch2"], out_strip["ch2"], "5096_strip_ch2")
    assert np.array_equal(out_full["bis_out"], out_strip["bis_out"], equal_nan=True)
    assert np.array_equal(out_full["active_channel"], out_strip["active_channel"])

    # Also verify exact swap isomorphism on real 5096 features
    feats = extract_eeg_only_feature_dict(
        vf_full.find_track("BIS/EEG1_WAV"),
        vf_full.find_track("BIS/EEG2_WAV"),
        float(vf_full.dtstart),
        case_id=5096,
        macro_gap_s=cfg.macro_gap_s,
    )
    feats_sw = dict(feats)
    for k in list(feats.keys()):
        if k.endswith("_ch1"):
            stem = k[:-4]
            feats_sw[f"{stem}_ch1"] = feats[f"{stem}_ch2"].copy()
            feats_sw[f"{stem}_ch2"] = feats[f"{stem}_ch1"].copy()
    fb = feats["flag_bits"]
    b1_pos = int(fb["openbsr_map_ch1"])
    b2_pos = int(fb["openbsr_map_ch2"])
    fl = feats["flags"].copy()
    v1 = (fl >> b1_pos) & 1
    v2 = (fl >> b2_pos) & 1
    fl = (fl & ~(np.uint32(1 << b1_pos) | np.uint32(1 << b2_pos))) | (v2 << b1_pos) | (v1 << b2_pos)
    feats_sw["flags"] = fl

    out_orig = infer_e30_from_eeg_dict(feats, cfg)
    out_sw = infer_e30_from_eeg_dict(feats_sw, cfg)
    _assert_dict_arrays_equal(out_orig["ch1"], out_sw["ch2"], "5096_swap_1_to_2")
    _assert_dict_arrays_equal(out_orig["ch2"], out_sw["ch1"], "5096_swap_2_to_1")


def _make_e30b_feats(n: int = 240) -> Dict[str, np.ndarray]:
    f = _make_dual_feats(n)
    f["caseid"] = np.full(n, 9001, dtype=np.int32)
    f["seg"] = np.zeros(n, dtype=np.int32)
    f["seg_elapsed_s"] = np.arange(n, dtype=np.float64) * 0.5
    f["flags"] = np.zeros(n, dtype=np.uint32)
    for ch in ("ch1", "ch2"):
        f[f"repeat_frac_{ch}"] = np.zeros(n, dtype=np.float64)
        f[f"kurtosis_{ch}"] = np.full(n, 3.1, dtype=np.float64)
        f[f"lf_05_3_frac_{ch}"] = np.full(n, 0.35, dtype=np.float64)
        f[f"line50_60_frac_{ch}"] = np.full(n, 0.005, dtype=np.float64)
        f[f"hf_47_63_frac_{ch}"] = np.full(n, 0.015, dtype=np.float64)
        f[f"spec_ent_05_47_{ch}"] = np.full(n, 0.65, dtype=np.float64)
        f[f"absdiff_p99_{ch}"] = np.full(n, 8.0, dtype=np.float64)
        f[f"raw_dc_abs_{ch}"] = np.full(n, 20.0, dtype=np.float64)
        f[f"std_2s_{ch}"] = np.full(n, 16.0, dtype=np.float64)
        f[f"ptp_2s_{ch}"] = np.full(n, 75.0, dtype=np.float64)
    return f


def test_e30b_b5_strict_isolation_and_swap_isomorphism() -> None:
    from bis_reconstruction.core.e30b_sqi import E30BSQIConfig, evaluate_sqi_variant

    f = _make_e30b_feats(240)
    bsr1 = np.zeros(240, dtype=np.float64)
    bsr2 = np.zeros(240, dtype=np.float64)
    # Asymmetric events
    f["absdiff_p99_ch1"][60:66] = 48.0
    f["ptp_2s_ch1"][60:66] = 240.0
    f["raw_dc_abs_ch2"][120:140] = 4000.0
    bsr1[150:190] = 30.0
    f["std_2s_ch1"][150:190] = 1.6
    f["lf_05_3_frac_ch1"][150:190] = 0.50
    f["spec_ent_05_47_ch1"][150:190] = 0.55

    cfg = E30BSQIConfig()
    r1 = evaluate_sqi_variant(f, "ch1", bsr1, "B5_Proposed_E30B", b5_cfg=cfg)
    r2 = evaluate_sqi_variant(f, "ch2", bsr2, "B5_Proposed_E30B", b5_cfg=cfg)

    # Corrupt sibling Ch2 and commercial tracks heavily; Ch1 SQI must remain bitwise identical
    f_cor = dict(f)
    for k, v in list(f_cor.items()):
        if k.endswith("_ch2") and isinstance(v, np.ndarray):
            f_cor[k] = np.full_like(v, np.nan)
    f_cor["ch1_ch2_corr_2s"] = np.full(240, -0.99, dtype=np.float64)
    f_cor["bis"] = np.full(240, 3.0, dtype=np.float64)
    f_cor["dev_sqi"] = np.zeros(240, dtype=np.float64)
    f_cor["dev_sr"] = np.full(240, 99.0, dtype=np.float64)
    r1_cor = evaluate_sqi_variant(f_cor, "ch1", bsr1, "B5_Proposed_E30B", b5_cfg=cfg)
    for key in ("sqi", "q_inst", "valid", "channel_state", "sqi_state", "is_disconnected", "is_transient", "phys_sup", "hard_bad"):
        assert np.array_equal(r1[key], r1_cor[key], equal_nan=True), f"Cross-channel/commercial leak in B5 {key}"

    # Swap Ch1 <-> Ch2 inputs
    f_sw = dict(f)
    for k in list(f.keys()):
        if k.endswith("_ch1"):
            stem = k[:-4]
            f_sw[f"{stem}_ch1"] = f[f"{stem}_ch2"].copy()
            f_sw[f"{stem}_ch2"] = f[f"{stem}_ch1"].copy()
    r1_sw = evaluate_sqi_variant(f_sw, "ch1", bsr2, "B5_Proposed_E30B", b5_cfg=cfg)
    r2_sw = evaluate_sqi_variant(f_sw, "ch2", bsr1, "B5_Proposed_E30B", b5_cfg=cfg)
    for key in ("sqi", "q_inst", "valid", "channel_state", "sqi_state", "hard_bad"):
        assert np.array_equal(r1_sw[key], r2[key], equal_nan=True), f"Swap asymmetry Ch2->Ch1 on {key}"
        assert np.array_equal(r2_sw[key], r1[key], equal_nan=True), f"Swap asymmetry Ch1->Ch2 on {key}"


def test_e30b_b5_bsr_vs_openlead_white_noise() -> None:
    from bis_reconstruction.core.e29b_decision import CH_STATE_FAILED, CH_STATE_NORMAL
    from bis_reconstruction.core.e30b_sqi import E30BSQIConfig, evaluate_sqi_variant

    n = 160
    f = _make_e30b_feats(n)
    bsr = np.zeros(n, dtype=np.float64)
    # 40..90: Genuine deep cortical BSR (1/f low-freq dominated, low amplitude 1.4 uV)
    bsr[40:140] = 35.0
    f["std_2s_ch1"][40:90] = 1.4
    f["ptp_2s_ch1"][40:90] = 8.0
    f["lf_05_3_frac_ch1"][40:90] = 0.52
    f["spec_ent_05_47_ch1"][40:90] = 0.58
    f["hf_47_63_frac_ch1"][40:90] = 0.01

    # 90..140: Sudden Open-Lead White Noise (0.8 uV, flat spectrum) EVEN THOUGH bsr_clean lingers at 35%
    f["std_2s_ch1"][90:140] = 0.8
    f["ptp_2s_ch1"][90:140] = 5.5
    f["lf_05_3_frac_ch1"][90:140] = 0.08
    f["spec_ent_05_47_ch1"][90:140] = 0.90
    f["hf_47_63_frac_ch1"][90:140] = 0.34
    f["line50_60_frac_ch1"][90:140] = 0.04

    res = evaluate_sqi_variant(f, "ch1", bsr, "B5_Proposed_E30B", b5_cfg=E30BSQIConfig())
    # Genuine BSR stays valid NORMAL
    assert np.all(res["phys_sup"][45:88]), "Genuine cortical BSR must maintain phys_sup=True"
    assert np.all(res["channel_state"][45:88] == CH_STATE_NORMAL), "Genuine BSR must remain CH_STATE_NORMAL"
    assert np.all(res["valid"][45:88]), "Genuine BSR must remain valid=True"

    # Open-lead white noise under lingering BSR MUST fail into CH_STATE_FAILED immediately
    assert np.all(~res["phys_sup"][92:138]), "Open-lead white noise must NOT receive phys_sup immunity"
    assert np.all(res["hard_bad"][92:138]), "Open-lead white noise must assert hard_bad=True"
    assert np.all(res["channel_state"][92:138] == CH_STATE_FAILED), "Open-lead white noise must enter CH_STATE_FAILED"
    assert np.all(~res["valid"][92:138]), "Open-lead white noise must become invalid"
    assert np.all(res["sqi"][92:138] < 10.0), "Open-lead white noise SQI must decay rapidly near 0"


def test_e30b_b5_transient_vs_failed_and_fast_recovery() -> None:
    from bis_reconstruction.core.e29b_decision import CH_STATE_FAILED, CH_STATE_NORMAL, CH_STATE_TRANSIENT
    from bis_reconstruction.core.e30b_sqi import E30BSQIConfig, evaluate_sqi_variant

    n = 220
    f = _make_e30b_feats(n)
    bsr = np.zeros(n, dtype=np.float64)

    # 50..80: Reversible slow drift + DC step (must enter TRANSIENT, NEVER CH_STATE_FAILED)
    f["lf_05_3_frac_ch1"][50:80] = 0.94
    f["ptp_2s_ch1"][50:80] = 195.0
    f["raw_dc_abs_ch1"][50:80] = 100.0
    f["raw_dc_abs_ch1"][50] = 105.0
    f["raw_dc_abs_ch1"][51] = 20.0

    # 120..150: Extreme rail saturation burst (hard_bad + high rolling_std), then abrupt clean EEG at 150
    f["std_2s_ch1"][120:150] = 140.0
    f["ptp_2s_ch1"][120:150] = 620.0

    res = evaluate_sqi_variant(f, "ch1", bsr, "B5_Proposed_E30B", b5_cfg=E30BSQIConfig())
    # Drift segment stays TRANSIENT (never FAILED)
    assert np.all(res["channel_state"][51:79] != CH_STATE_FAILED), "Drift/motion must NEVER enter CH_STATE_FAILED"
    assert np.any(res["channel_state"][50:80] == CH_STATE_TRANSIENT), "Drift/motion must trigger CH_STATE_TRANSIENT"

    # Saturation enters FAILED
    assert np.all(res["channel_state"][122:149] == CH_STATE_FAILED), "Extreme saturation must enter CH_STATE_FAILED"
    # Fast recovery: within 5 epochs (2.5s) after clean EEG resumes at epoch 150, must return to NORMAL (no 9s stale tail lag!)
    assert res["channel_state"][155] == CH_STATE_NORMAL, f"Expected NORMAL by 2.5s post-saturation, got {res['channel_state'][155]}"
    assert bool(res["valid"][155]), "Expected valid=True by 2.5s post-saturation"
    assert float(res["sqi"][155]) >= 75.0, f"Expected SQI>=75 by 2.5s, got {res['sqi'][155]}"


def test_e30b_splits_and_config_audit() -> None:
    import csv
    import json
    from bis_reconstruction.core.e30b_sqi import E30BSQIConfig, export_b5_config_dict
    from bis_reconstruction.core.io_loader import load_subject_map

    root = Path(__file__).resolve().parents[2]
    key_csv = root / "bis_reconstruction" / "reports" / "e30" / "e30b_blinded_pack" / "unblinded_source_key.csv"
    splits_path = root / "LOCAL_CACHE" / "vista_reconstruct_v1" / "splits.json"
    if key_csv.exists() and splits_path.exists():
        subj_map = load_subject_map(splits_path)
        train_ids = set(int(c) for c in subj_map.get("train", {}))
        forbidden = set(int(c) for c in subj_map.get("val", {})) | set(int(c) for c in subj_map.get("test", {}))
        with open(key_csv, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                cid = int(row["caseid"])
                assert cid in train_ids, f"Blinded benchmark case {cid} not in train_658"
                assert cid not in forbidden, f"Blinded benchmark case {cid} leaked from val/blind"

    cfg_path = root / "bis_reconstruction" / "configs" / "e30b_config.json"
    if cfg_path.exists():
        cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
        expected_b5 = json.loads(json.dumps(export_b5_config_dict(E30BSQIConfig())))
        assert cfg_json.get("b5_sqi") == expected_b5, "e30b_config.json out of sync with E30BSQIConfig()"


def test_e30c_primary_fallback_isolation_and_symmetric_swap() -> None:
    cfg1 = E30Config.from_baseline_configs(
        sqi_variant="B5_Proposed_E30B",
        selection=E30SelectionConfig(
            mode="primary_fallback",
            output_basis="raw",
            primary_channel=1,
            confirm_fail_epochs=2,
            confirm_soft_epochs=6,
            recover_dwell_epochs=10,
            min_fallback_epochs=8,
        ),
    )
    cfg2 = E30Config.from_baseline_configs(
        sqi_variant="B5_Proposed_E30B",
        selection=E30SelectionConfig(
            mode="primary_fallback",
            output_basis="raw",
            primary_channel=2,
            confirm_fail_epochs=2,
            confirm_soft_epochs=6,
            recover_dwell_epochs=10,
            min_fallback_epochs=8,
        ),
    )
    f = _make_e30b_feats(260)
    # Asymmetric fault on Ch1 at [80:120], healthy Ch2 throughout
    f["raw_dc_abs_ch1"][80:120] = 3500.0
    # Slight difference on Ch2 spectral level so bis2 != bis1
    f["c2_ob_ch2"][:] = f["c2_ob_ch2"] + 4.0

    # Inject commercial corruption & cross-channel junk -> must have ZERO effect
    f_cor = dict(f)
    f_cor["ch1_ch2_corr_2s"] = np.full(260, -0.95, dtype=np.float64)
    f_cor["bis"] = np.full(260, 12.0, dtype=np.float64)
    f_cor["dev_sqi"] = np.zeros(260, dtype=np.float64)
    f_cor["dev_sr"] = np.full(260, 100.0, dtype=np.float64)

    r1 = infer_e30_from_eeg_dict(f, cfg1)
    r1_cor = infer_e30_from_eeg_dict(f_cor, cfg1)
    _assert_dict_arrays_equal(r1["ch1"], r1_cor["ch1"], "e30c_ch1_comm_isolation")
    _assert_dict_arrays_equal(r1["ch2"], r1_cor["ch2"], "e30c_ch2_comm_isolation")
    assert np.array_equal(r1["active_channel"], r1_cor["active_channel"])
    assert np.array_equal(r1["bis_out"], r1_cor["bis_out"], equal_nan=True)

    # Swap Ch1 <-> Ch2 inputs AND flip primary_channel 1 -> 2: bis_out must match bit-for-bit
    f_sw = dict(f)
    for k in list(f.keys()):
        if k.endswith("_ch1"):
            stem = k[:-4]
            f_sw[f"{stem}_ch1"] = f[f"{stem}_ch2"].copy()
            f_sw[f"{stem}_ch2"] = f[f"{stem}_ch1"].copy()
    r2_sw = infer_e30_from_eeg_dict(f_sw, cfg2)
    _assert_dict_arrays_equal(r1["ch1"], r2_sw["ch2"], "e30c_swap_ch1_to_ch2")
    _assert_dict_arrays_equal(r1["ch2"], r2_sw["ch1"], "e30c_swap_ch2_to_ch1")
    assert np.array_equal(r1["bis_out"], r2_sw["bis_out"], equal_nan=True), "Swapped primary_fallback bis_out must be bitwise identical"


def test_e30c_confirm_recovery_dwell_and_double_outage() -> None:
    cfg = E30Config.from_baseline_configs(
        sqi_variant="B5_Proposed_E30B",
        selection=E30SelectionConfig(
            mode="primary_fallback",
            output_basis="raw",
            primary_channel=1,
            confirm_fail_epochs=2,
            confirm_soft_epochs=6,
            recover_dwell_epochs=10,
            min_fallback_epochs=8,
        ),
    )
    n = 320
    f = _make_e30b_feats(n)
    f["c2_ob_ch2"][:] = f["c2_ob_ch2"] + 3.0  # distinguishable bis2 vs bis1

    # 1. Pre-fault clean healthy period [30..70]: MUST stay on EEG1 with 0 switches (even if Ch2 is cleaner)
    f["hf_47_63_frac_ch1"][40:60] = 0.04  # mild diff keeping Ch1 valid & Q2 > Q1
    # 2. Brief 1.0s (2-epoch) transient dip on Ch1 [75:77] -> soft confirm (<6) must NOT switch to Ch2!
    f["lf_05_3_frac_ch1"][75:77] = 0.94
    f["ptp_2s_ch1"][75:77] = 195.0
    # 3. Real Ch1 FAILED disconnect [110:150] -> must switch to Ch2 quickly and match bis2 bit-for-bit
    f["raw_dc_abs_ch1"][110:150] = 3500.0
    # 4. Double outage BOTH FAILED [190:215] -> must report active=0 & NaN!
    f["raw_dc_abs_ch1"][190:215] = 3500.0
    f["raw_dc_abs_ch2"][190:215] = 3500.0

    res = infer_e30_from_eeg_dict(f, cfg)
    act = res["active_channel"]
    bis_out = res["bis_out"]
    y1 = res["ch1"]["bis_raw"]
    y2 = res["ch2"]["bis_raw"]

    # Default healthy [35:95] strictly EEG1 (no unnecessary switches to Ch2!)
    assert np.all(act[35:95] == 1), f"Healthy/brief-transient period must remain on Ch1, got {np.unique(act[35:95])}"
    # Ch1 hard outage [113:148]: strictly Ch2 takeover
    assert np.all(act[113:148] == 2), f"Expected Ch2 takeover during Ch1 failure, got {np.unique(act[113:148])}"
    # Recovery dwell [150..158]: even after Ch1 signal clears, dwell holds Ch2 cleanly briefly before returning to Ch1
    assert np.all(act[150:158] == 2), f"Expected dwell hold on Ch2 before recovery at 150..157, got {act[150:158]}"
    assert np.all(act[172:188] == 1), f"Expected smooth recovery back to Ch1 by 172..188, got {act[172:188]}"
    # Double outage [191:215]: must report invalid state (active=0, NaN)
    assert np.all(act[191:215] == 0), f"Double outage must enter invalid state 0, got {act[191:215]}"
    assert np.all(np.isnan(bis_out[191:215])), "Double outage bis_out must be NaN"
    # Post-double outage recovery -> Ch1
    assert np.all(act[235:315] == 1), f"Expected clean return to Ch1 after recovery, got {np.unique(act[235:315])}"

    # Bit-for-bit zero numerical blending across ALL 320 epochs
    m1 = act == 1
    m2 = act == 2
    m0 = act == 0
    assert np.array_equal(bis_out[m1], y1[m1], equal_nan=True), "E30-C Ch1 active output must match BIS1 bit-for-bit"
    assert np.array_equal(bis_out[m2], y2[m2], equal_nan=True), "E30-C Ch2 active output must match BIS2 bit-for-bit"
    assert np.all(np.isnan(bis_out[m0])), "E30-C invalid active==0 must be strictly NaN"


def test_e30c_locked_config_matches_defaults() -> None:
    """Verify bis_reconstruction/configs/e30c_config.json matches E30SelectionConfig defaults & invariants."""
    cfg_path = ROOT / "bis_reconstruction" / "configs" / "e30c_config.json"
    assert cfg_path.exists(), f"Missing E30-C candidate config: {cfg_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    assert cfg["stage"] == "E30-C"
    assert cfg["policy_name"] == "E30C_B5_D2_Balanced"
    assert cfg["sqi_variant"] == "B5_Proposed_E30B"

    inv = cfg["invariants"]
    assert inv["single_channel_isolation"] is True
    assert inv["bitwise_channel_swap_symmetry"] is True
    assert inv["hard_gating_zero_numerical_blending"] is True
    assert inv["bis_core_modified"] is False
    assert inv["val_and_blind_touched"] is False
    assert inv["calibration_split"] == "train_658_only"

    sel_cfg = E30SelectionConfig(**cfg["selection"])
    expected_d2 = E30SelectionConfig(mode="primary_fallback", output_basis="raw")
    assert sel_cfg == expected_d2, f"Locked D2 selection mismatch: {sel_cfg} != {expected_d2}"

    e30_cfg = E30Config.from_baseline_configs(
        sqi_variant=cfg["sqi_variant"],
        selection=sel_cfg,
    )
    assert e30_cfg.sqi_variant == "B5_Proposed_E30B"
    assert e30_cfg.selection == expected_d2


def test_e30d_p0_dual_unusable_zero_residual() -> None:
    """Verify P0 invariant: dual-unusable ALWAYS yields active=0 and NaN (zero residual output)."""
    sel_cfg = E30SelectionConfig(
        mode="primary_fallback",
        output_basis="raw",
        primary_channel=1,
        confirm_fail_epochs=2,
        confirm_soft_epochs=6,
        recover_dwell_epochs=10,
        min_fallback_epochs=8,
    )
    n = 60
    caseid = np.full(n, 7701, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)

    u1 = np.ones(n, dtype=bool)
    u2 = np.ones(n, dtype=bool)
    fail1 = np.zeros(n, dtype=bool)
    fail2 = np.zeros(n, dtype=bool)
    norm1 = np.ones(n, dtype=bool)
    norm2 = np.ones(n, dtype=bool)

    # Scenario A [5..9]: cur==1, Ch2 already soft-unusable, Ch1 drops soft (no hard fault, <6 epochs).
    u2[3:12] = False
    norm2[3:12] = False
    u1[5:9] = False
    norm1[5:9] = False

    # Scenario B [15..32]: Ch1 hard-fails -> switches to Ch2; while in Ch2 (<8 min_fallback),
    # Ch2 blips soft-unusable at [20..23] -> MUST emit 0/NaN during [20..23], then resume Ch2.
    u1[15:32] = False
    fail1[15:28] = True
    norm1[15:32] = False
    u2[20:23] = False
    norm2[20:23] = False

    # Scenario C [40..48]: Both soft-unusable inside hold window -> zero output on raw basis.
    u1[40:48] = False
    u2[40:48] = False
    norm1[40:48] = False
    norm2[40:48] = False

    act = _select_primary_fallback(u1, u2, fail1, fail2, norm1, norm2, caseid, seg, sel_cfg)
    both_bad = (~u1) & (~u2)
    assert np.all(act[both_bad] == 0), f"Dual-unusable residual emission in _select_primary_fallback: {act[both_bad]}"
    assert np.all(act[0:5] == 1), f"Expected healthy Ch1 before [5..9], got {act[0:5]}"
    assert np.all(act[9:12] == 1), f"Expected immediate Ch1 resume after soft recovery, got {act[9:12]}"
    assert np.all(act[17:20] == 2), f"Expected Ch2 backup before dual-unusable [20..23], got {act[17:20]}"
    assert np.all(act[20:23] == 0), f"Expected 0 during [20..23] dual-unusable, got {act[20:23]}"
    assert np.all(act[23:32] == 2), f"Expected Ch2 resume after Ch2 recovery while Ch1 still bad, got {act[23:32]}"

    # Frame-by-frame verify through select_single_channel_bis_e30 (including hold flag decoy)
    y1 = np.linspace(40.0, 55.0, n)
    y2 = np.linspace(60.0, 75.0, n)
    ch1 = {
        "bis_raw": y1,
        "bis_with_hold": y1,
        "valid": u1,
        "hard_bad": fail1,
        "is_held": ~u1,  # decoy: held must NOT leak into raw-basis gating
        "channel_state": np.where(u1, 0, 2),
        "sqi_state": np.zeros(n, dtype=np.int8),
        "sqi": np.where(u1, 90.0, 20.0),
    }
    ch2 = {
        "bis_raw": y2,
        "bis_with_hold": y2,
        "valid": u2,
        "hard_bad": fail2,
        "is_held": ~u2,
        "channel_state": np.where(u2, 0, 2),
        "sqi_state": np.zeros(n, dtype=np.int8),
        "sqi": np.where(u2, 90.0, 20.0),
    }
    out = select_single_channel_bis_e30(ch1, ch2, caseid, seg, sel_cfg)
    assert np.array_equal(out["active_channel"], act)
    assert np.all(np.isnan(out["bis_out"][both_bad])), "P0 failed: non-NaN BIS emitted when both unusable"
    assert np.all(out["active_channel"][both_bad] == 0)

    # End-to-end soft-unusable BOTH_UNUSABLE via infer_e30_from_eeg_dict (hard_bad=False, sqi < valid_thresh)
    cfg_e2e = E30Config.from_baseline_configs(sqi_variant="B5_Proposed_E30B", selection=sel_cfg)
    f_soft = _make_e30b_feats(180)
    # Softly degrade Ch2 over [50:110] (below hard limits so hard_bad stays False, but SQI drops below threshold)
    f_soft["hf_47_63_frac_ch2"][50:110] = 0.24
    f_soft["line50_60_frac_ch2"][50:110] = 0.18
    f_soft["spec_ent_05_47_ch2"][50:110] = 0.85
    # Inside [65:80], softly degrade Ch1 as well while confirm_soft_epochs=6 would previously hold cur=1
    f_soft["hf_47_63_frac_ch1"][65:80] = 0.24
    f_soft["line50_60_frac_ch1"][65:80] = 0.18
    f_soft["spec_ent_05_47_ch1"][65:80] = 0.85

    r_soft = infer_e30_from_eeg_dict(f_soft, cfg_e2e)
    u1_e2e = np.asarray(r_soft["ch1"]["valid"], dtype=bool) & (~np.asarray(r_soft["ch1"]["hard_bad"], dtype=bool))
    u2_e2e = np.asarray(r_soft["ch2"]["valid"], dtype=bool) & (~np.asarray(r_soft["ch2"]["hard_bad"], dtype=bool))
    both_bad_e2e = (~u1_e2e) & (~u2_e2e)
    assert np.any(both_bad_e2e[68:80]), "Expected soft-unusable dual outage epochs in end-to-end scenario"
    assert np.all(~r_soft["ch1"]["hard_bad"][65:80]), "Expected hard_bad=False in soft-SQI degradation test"
    assert np.all(r_soft["active_channel"][both_bad_e2e] == 0), "P0 soft dual-unusable emitted active != 0"
    assert np.all(np.isnan(r_soft["bis_out"][both_bad_e2e])), "P0 soft dual-unusable emitted non-NaN BIS"

    # Swap symmetry check with primary_channel=2
    sel_cfg_2 = E30SelectionConfig(
        mode="primary_fallback",
        output_basis="raw",
        primary_channel=2,
        confirm_fail_epochs=2,
        confirm_soft_epochs=6,
        recover_dwell_epochs=10,
        min_fallback_epochs=8,
    )
    out_sw = select_single_channel_bis_e30(ch2, ch1, caseid, seg, sel_cfg_2)
    assert np.array_equal(out["bis_out"], out_sw["bis_out"], equal_nan=True), "P0 swap symmetry violation"
    assert np.all(out_sw["active_channel"][both_bad] == 0)


def test_e30d_p1_clean_fifo_parity_and_causality() -> None:
    from bis_reconstruction.core.connor_reference import prepare_channel_base, spectral_components_from_mask
    from bis_reconstruction.core.e30d_cache import compute_spectral_components_clean_fifo
    from bis_reconstruction.core.openbsr import compute_segment_boundaries

    rng = np.random.default_rng(12345)
    t_s = np.arange(180 * 128) / 128.0
    eeg_s0 = 15.0 * np.sin(2 * np.pi * 10.0 * t_s) + 4.0 * rng.normal(size=len(t_s))
    eeg_s1 = 14.0 * np.sin(2 * np.pi * 9.0 * t_s[: 60 * 128]) + 4.0 * rng.normal(size=60 * 128)

    b0 = prepare_channel_base(eeg_s0)
    b1 = prepare_channel_base(eeg_s1)
    sp0_ref = spectral_components_from_mask(b0["psd_raw"], b0["saw_hit_all"], b0["sup_open"]["bsr_map"], b0["saw_filt"])
    sp1_ref = spectral_components_from_mask(b1["psd_raw"], b1["saw_hit_all"], b1["sup_open"]["bsr_map"], b1["saw_filt"])

    n0, n1 = int(b0["n"]), int(b1["n"])
    psd_cat = np.vstack([b0["psd_raw"], b1["psd_raw"]])
    saw_cat = np.concatenate([b0["saw_hit_all"], b1["saw_hit_all"]])
    map_cat = np.concatenate([b0["sup_open"]["bsr_map"], b1["sup_open"]["bsr_map"]])
    caseid = np.full(n0 + n1, 7, dtype=np.int32)
    seg = np.r_[np.zeros(n0, dtype=np.int32), np.ones(n1, dtype=np.int32)]
    starts, ends = compute_segment_boundaries(caseid, seg)

    # Zero-fault exact parity against Connor spectral reference across multiple segments
    zero_bad = np.zeros(n0 + n1, dtype=bool)
    sp_clean = compute_spectral_components_clean_fifo(
        psd_cat, saw_cat, map_cat, b0["saw_filt"], zero_bad, starts, ends, win=60, hold_during_bad=True
    )
    ref_c1 = np.concatenate([sp0_ref["C1"], sp1_ref["C1"]])
    ref_c2 = np.concatenate([sp0_ref["C2"], sp1_ref["C2"]])
    ref_c3 = np.concatenate([sp0_ref["C3"], sp1_ref["C3"]])
    assert np.nanmax(np.abs(sp_clean["C1"] - ref_c1)) < 1e-11
    assert np.nanmax(np.abs(sp_clean["C2"] - ref_c2)) < 1e-11
    assert np.nanmax(np.abs(sp_clean["C3"] - ref_c3)) < 1e-11

    # Strict causality + isolation check under HF contamination on seg 0 epochs [140:180]
    psd_flt = psd_cat.copy()
    psd_flt[140:180, 60:95] *= 1e5
    bad_mask = np.zeros(n0 + n1, dtype=bool)
    bad_mask[140:180] = True
    sp_flt_full = compute_spectral_components_clean_fifo(
        psd_flt, saw_cat, map_cat, b0["saw_filt"], bad_mask, starts, ends, win=60, hold_during_bad=True
    )
    # Prefix truncation at k=160 & k=200 must match full run bitwise on [0:k]
    for k in (160, 200):
        sp_pref = compute_spectral_components_clean_fifo(
            psd_flt[:k], saw_cat[:k], map_cat[:k], b0["saw_filt"], bad_mask[:k], np.array([0]), np.array([k]), win=60, hold_during_bad=True
        )
        assert np.allclose(sp_pref["C1"], sp_flt_full["C1"][:k], equal_nan=True, atol=1e-12)
        assert np.allclose(sp_pref["C2"], sp_flt_full["C2"][:k], equal_nan=True, atol=1e-12)
    # Post-fault recovery epochs [180:200] must match clean baseline within small EEG natural variance (not +40 dB)
    assert np.max(np.abs(sp_flt_full["C1"][180:220] - ref_c1[180:220])) < 3.0
    # Fresh streak resets at segment boundary
    assert int(sp_flt_full["fresh_clean_streak"][n0]) == 1

    # Check-1 invariant: prolonged >= 30s fault (e.g. 60s = 120 epochs) during drastic depth shift
    # MUST NOT preserve stale pre-fault spectra into recovery!
    t_long = np.arange(200 * 128) / 128.0
    eeg_awake = 20.0 * np.sin(2 * np.pi * 22.0 * t_long) + 5.0 * rng.normal(size=len(t_long))
    eeg_deep = 15.0 * np.sin(2 * np.pi * 2.0 * t_long) + 2.0 * rng.normal(size=len(t_long))
    # First 70s awake, then 60s fault while EEG becomes deep delta (at t=130..200s)
    w_shift = np.where(t_long < 100.0, eeg_awake, eeg_deep)
    b_sh = prepare_channel_base(w_shift)
    n_sh = int(b_sh["n"])
    bad_long = np.zeros(n_sh, dtype=bool)
    bad_long[140:260] = True  # 60.0s (120 epochs) fault
    sp_long = compute_spectral_components_clean_fifo(
        b_sh["psd_raw"],
        b_sh["saw_hit_all"],
        b_sh["sup_open"]["bsr_map"],
        b_sh["saw_filt"],
        bad_long,
        np.array([0]),
        np.array([n_sh]),
        win=60,
        hold_during_bad=True,
    )
    # Compare at epoch 262 (1.0s post-fault exit) against pure deep delta reference!
    b_deep = prepare_channel_base(eeg_deep)
    sp_deep = spectral_components_from_mask(b_deep["psd_raw"], b_deep["saw_hit_all"], b_deep["sup_open"]["bsr_map"], b_deep["saw_filt"])
    assert int(sp_long["clean_fifo_len"][260]) == 1, f"Expected real-time FIFO expiry to leave only 1 fresh epoch, got {sp_long['clean_fifo_len'][260]}"
    assert abs(float(sp_long["C1"][262] - sp_deep["C1"][262])) < 3.0, "Stale >30s pre-fault awake cache leaked into deep recovery!"


def test_e30d_bsr_step_collapse_causality_and_genuine_bsr_preservation() -> None:
    from bis_reconstruction.core.openbsr import (
        compute_causal_step_collapse_bsr_map,
        compute_clean_bsr_from_map,
        compute_segment_boundaries,
    )

    n = 300
    caseid = np.full(n, 1, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)
    starts, ends = compute_segment_boundaries(caseid, seg)

    # Case A: abrupt flatline collapse at epoch 120 after active EEG (overlap boundary sup_map at [118, 119])
    sup = np.zeros(n, dtype=bool)
    sup[118:161] = True
    hb = np.zeros(n, dtype=bool)
    hb[120:160] = True
    std = np.full(n, 12.0)
    std[120:160] = 0.0
    lf = np.full(n, 0.35)
    lf[120:160] = 0.05
    rep = np.zeros(n)

    b_guard = compute_causal_step_collapse_bsr_map(sup, hb, std, lf, rep, starts, ends)
    # Must match truncated prefixes bitwise (strict causality, no future lookahead at k=119, 122, 125)
    for k in (119, 122, 125, 180):
        s_k, e_k = compute_segment_boundaries(caseid[:k], seg[:k])
        b_k = compute_causal_step_collapse_bsr_map(sup[:k], hb[:k], std[:k], lf[:k], rep[:k], s_k, e_k)
        assert np.allclose(b_k, b_guard[:k], atol=1e-12), f"Causality violation at k={k}"
    # Recovery window after fault turn-off (epoch >= 161) must NOT carry [118, 119] leaked BSR%
    assert np.max(b_guard[161:]) == 0.0, f"Leaked boundary BSR persisted into recovery: {np.max(b_guard[161:])}"

    # Case B: genuine burst suppression (gradual, slow-wave dominated, prior BSR > 2%) -> 0.00 diff
    sup_g = np.zeros(n, dtype=bool)
    sup_g[50:180] = True
    hb_g = np.zeros(n, dtype=bool)
    std_g = np.where((np.arange(n) >= 50) & (np.arange(n) < 180), 2.5, 12.0)
    lf_g = np.full(n, 0.45)
    b_g_ref = compute_clean_bsr_from_map(sup_g, hb_g, starts, ends, win_epochs=126, exclude_invalid=True)
    b_g_new = compute_causal_step_collapse_bsr_map(sup_g, hb_g, std_g, lf_g, rep, starts, ends)
    assert np.max(np.abs(b_g_new - b_g_ref)) == 0.0


def test_e30d_d3_psd_cache_ready_return_gate_without_single_ch_blocking() -> None:
    from bis_reconstruction.core.e30_pipeline import CH_STATE_NORMAL, CH_STATE_FAILED

    n = 80
    caseid = np.full(n, 5, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)
    sel_cfg = E30SelectionConfig(
        mode="primary_fallback",
        output_basis="raw",
        primary_channel=1,
        confirm_fail_epochs=2,
        confirm_soft_epochs=4,
        recover_dwell_epochs=4,
        min_fallback_epochs=4,
        recover_require_normal_state=True,
    )
    u1 = np.ones(n, dtype=bool)
    u1[10:22] = False  # Ch1 down for [10..21], signal valid again from [22..]
    u2 = np.ones(n, dtype=bool)
    u2[55:70] = False  # Later Ch2 drops on [55..69]

    ready1 = np.ones(n, dtype=bool)
    ready1[10:34] = False  # Spectral cache still warming up [22..33], ready at 34

    ch1 = {
        "bis_raw": np.full(n, 45.0),
        "bis_with_hold": np.full(n, 45.0),
        "valid": u1,
        "channel_state": np.where(u1, CH_STATE_NORMAL, CH_STATE_FAILED).astype(np.int8),
        "sqi_state": np.zeros(n, dtype=np.int8),
        "sqi": np.where(u1, 90.0, 10.0),
        "psd_cache_ready": ready1,
    }
    ch2 = {
        "bis_raw": np.full(n, 48.0),
        "bis_with_hold": np.full(n, 48.0),
        "valid": u2,
        "channel_state": np.where(u2, CH_STATE_NORMAL, CH_STATE_FAILED).astype(np.int8),
        "sqi_state": np.zeros(n, dtype=np.int8),
        "sqi": np.where(u2, 90.0, 10.0),
        "psd_cache_ready": np.ones(n, dtype=bool),
    }
    out = select_single_channel_bis_e30(ch1, ch2, caseid, seg, sel_cfg)
    act = out["active_channel"]
    # While Ch2 is healthy, Ch1 return waits until psd_cache_ready=True (at 34) + recover_dwell_epochs(4) -> 37
    assert np.all(act[11:37] == 2), f"Expected backup held while Ch1 cache warming, got {act[11:38]}"
    assert np.all(act[37:55] == 1), f"Expected clean return once cache ready + dwell elapsed, got {act[37:55]}"

    # Contrast: if Ch2 drops WHILE Ch1 is signal-valid even though cache not ready, 1-ch Ch1 STILL survives!
    u1_b = np.ones(n, dtype=bool)
    u1_b[10:22] = False
    u2_b = np.ones(n, dtype=bool)
    u2_b[24:40] = False  # Ch2 dies right at [24..39] while ready1=False!
    ch2_b = dict(ch2, valid=u2_b, channel_state=np.where(u2_b, CH_STATE_NORMAL, CH_STATE_FAILED).astype(np.int8))
    out_b = select_single_channel_bis_e30(ch1, ch2_b, caseid, seg, sel_cfg)
    assert np.all(out_b["active_channel"][24:34] == 1), "Emergency 1ch CH1 survival must NOT be blocked by psd_cache_ready"


def test_e30d_raw_eeg_vital_parity_and_swap_isomorphism() -> None:
    from bis_reconstruction.core.e30_pipeline import infer_e30_from_vital_file
    from bis_reconstruction.core.e30d_cache import E30DCacheConfig

    class _MockTrk:
        def __init__(self, segs) -> None:
            self.recs = [{"dt": float(dt), "val": np.asarray(val, dtype=np.float64)} for dt, val in segs]

    class _MockVF:
        def __init__(self, e1_segs, e2_segs, dt0: float = 0.0) -> None:
            self.dtstart = dt0
            self._m = {"BIS/EEG1_WAV": _MockTrk(e1_segs), "BIS/EEG2_WAV": _MockTrk(e2_segs)}

        def find_track(self, name: str):
            return self._m[name]

    rng = np.random.default_rng(77)
    t0 = np.arange(160 * 128) / 128.0
    t1 = np.arange(40 * 128) / 128.0
    e1_a = 16.0 * np.sin(2 * np.pi * 11.0 * t0) + 4.5 * rng.normal(size=len(t0))
    e2_a = 15.0 * np.sin(2 * np.pi * 10.5 * t0) + 4.5 * rng.normal(size=len(t0))
    # Inject 55 Hz electrocautery burst into e1_a[60..85s]
    i0, i1 = int(60 * 128), int(85 * 128)
    e1_a[i0:i1] += 250.0 * np.sin(2 * np.pi * 55.0 * t0[i0:i1])
    e1_b = 14.0 * np.sin(2 * np.pi * 10.0 * t1) + 4.0 * rng.normal(size=len(t1))
    e2_b = 14.0 * np.sin(2 * np.pi * 9.5 * t1) + 4.0 * rng.normal(size=len(t1))

    # Multi-segment tracks separated by a 5s macro gap
    vf12 = _MockVF([(0.0, e1_a), (165.0, e1_b)], [(0.0, e2_a), (165.0, e2_b)])
    vf21 = _MockVF([(0.0, e2_a), (165.0, e2_b)], [(0.0, e1_a), (165.0, e1_b)])

    d_cache = E30DCacheConfig(psd_cache_mode="clean_fifo", psd_bad_source="b5_failed", psd_ready_min_fresh_epochs=8, psd_ready_min_fifo_epochs=12)
    cfg1 = E30Config.from_baseline_configs(
        sqi_variant="B5_Proposed_E30B",
        selection=E30SelectionConfig(mode="primary_fallback", output_basis="raw", primary_channel=1, recover_dwell_epochs=12, min_fallback_epochs=12),
        cache_cfg=d_cache,
    )
    cfg2 = E30Config.from_baseline_configs(
        sqi_variant="B5_Proposed_E30B",
        selection=E30SelectionConfig(mode="primary_fallback", output_basis="raw", primary_channel=2, recover_dwell_epochs=12, min_fallback_epochs=12),
        cache_cfg=d_cache,
    )

    out12 = infer_e30_from_vital_file(vf12, cfg1, case_id=99)
    out21 = infer_e30_from_vital_file(vf21, cfg2, case_id=99)

    assert np.allclose(out12["bis_out"], out21["bis_out"], equal_nan=True, atol=1e-12), "E30-D swap bis_out invariance violation"
    act_exp = np.where(out12["active_channel"] == 1, 2, np.where(out12["active_channel"] == 2, 1, 0))
    assert np.array_equal(out21["active_channel"], act_exp), "E30-D swap active_channel mismatch"
    assert np.array_equal(out12["ch1"]["psd_cache_ready"], out21["ch2"]["psd_cache_ready"])
    assert np.array_equal(out12["ch2"]["psd_cache_ready"], out21["ch1"]["psd_cache_ready"])
    # Verify fallback occurred during [60..85s] electrocautery
    assert np.any(out12["active_channel"][(out12["features"]["t_pc"] >= 62.0) & (out12["features"]["t_pc"] <= 83.0)] == 2)


def test_e30d_locked_config_matches_defaults() -> None:
    """Verify bis_reconstruction/configs/e30d_config.json aligns with E30Config + E30DCacheConfig."""
    from bis_reconstruction.core.e30d_cache import E30DCacheConfig

    cfg_path = ROOT / "bis_reconstruction" / "configs" / "e30d_config.json"
    assert cfg_path.exists(), f"Missing E30-D candidate config: {cfg_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    assert cfg["stage"] == "E30-D"
    assert cfg["policy_name"] == "E30D_B5_D2_CacheIsolated"
    assert cfg["sqi_variant"] == "B5_Proposed_E30B"

    inv = cfg["invariants"]
    assert inv["single_channel_isolation"] is True
    assert inv["bitwise_channel_swap_symmetry"] is True
    assert inv["hard_gating_zero_numerical_blending"] is True
    assert inv["bis_core_modified"] is False
    assert inv["val_and_blind_touched"] is False
    assert inv["calibration_split"] == "train_658_only"

    sel_cfg = E30SelectionConfig(**cfg["selection"])
    expected_sel = E30SelectionConfig(mode="primary_fallback", output_basis="raw")
    assert sel_cfg == expected_sel, f"Locked D selection mismatch: {sel_cfg} != {expected_sel}"

    cache_cfg = E30DCacheConfig(**cfg["cache_isolation"])
    assert cache_cfg.psd_cache_mode == "clean_fifo"
    assert cache_cfg.psd_bad_source == "b5_failed"
    assert cache_cfg.psd_fifo_win_epochs == 60
    assert cache_cfg.psd_ready_min_fresh_epochs == 8
    assert cache_cfg.psd_ready_min_fifo_epochs == 12
    assert cache_cfg.enable_bsr_step_guard is True

    e30d_cfg = E30Config.from_baseline_configs(
        sqi_variant=cfg["sqi_variant"],
        selection=sel_cfg,
        cache_cfg=cache_cfg,
    )
    assert e30d_cfg.selection == expected_sel
    assert e30d_cfg.cache_cfg == cache_cfg

    import hashlib

    locked_hashes = cfg.get("locked_code_sha256", {})
    assert len(locked_hashes) >= 12, "Missing E30-D locked_code_sha256 entries"
    for rel, exp_sha in locked_hashes.items():
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert actual == exp_sha, f"Locked file drift on {rel}: {actual} != {exp_sha}"


def main() -> None:
    test_e30_zero_cross_channel_and_commercial_leak()
    test_e30_exact_swap_isomorphism()
    test_e30_strict_single_channel_output_without_blending()
    test_e30_real_vital_stripping_and_swap_invariance()
    test_e30b_b5_strict_isolation_and_swap_isomorphism()
    test_e30b_b5_bsr_vs_openlead_white_noise()
    test_e30b_b5_transient_vs_failed_and_fast_recovery()
    test_e30b_splits_and_config_audit()
    test_e30c_primary_fallback_isolation_and_symmetric_swap()
    test_e30c_confirm_recovery_dwell_and_double_outage()
    test_e30c_locked_config_matches_defaults()
    test_e30d_p0_dual_unusable_zero_residual()
    test_e30d_p1_clean_fifo_parity_and_causality()
    test_e30d_bsr_step_collapse_causality_and_genuine_bsr_preservation()
    test_e30d_d3_psd_cache_ready_return_gate_without_single_ch_blocking()
    test_e30d_raw_eeg_vital_parity_and_swap_isomorphism()
    test_e30d_locked_config_matches_defaults()
    print("[test_e30_pipeline] ALL PASSED")


if __name__ == "__main__":
    main()
