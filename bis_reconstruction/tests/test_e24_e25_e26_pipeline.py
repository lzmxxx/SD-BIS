"""Unit and Input-Independence Tests for Phase P2 White-Box Upgrades (E23-B, E24, E25, E26)."""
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
    compute_adaptive_regime_dual_weights,
)
from bis_reconstruction.core.inference_pipeline import (  # noqa: E402
    infer_v2_from_eeg_dict,
    infer_v2_from_vital_file,
)
from bis_reconstruction.core.mixer_e14 import E14CalibConstants, e14_mixer  # noqa: E402
from bis_reconstruction.core.openbsr import OpenBSRE24Config, refine_openbsr_e24  # noqa: E402

NAS_VITAL_DIR = Path(
    r"\\192.168.1.103\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0\vital_files"
)
LOCKED_V1_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline.json"
LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"
CACHE_DIR = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1"


def test_e23b_adaptive_regime_weights_and_outage_fallback() -> None:
    n = 40
    caseid = np.ones(n, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)
    q1_s = np.full(n, 92.0)
    q2_s = np.full(n, 90.0)
    hb1 = np.zeros(n, dtype=bool)
    hb2 = np.zeros(n, dtype=bool)
    cvm = np.full(n, 3, dtype=np.uint8)

    # Regime A (0..14): BIS 20-60 deep/general consensus (c3_1=8.0, gw1=gw2=0.95)
    # Regime B (15..27): Light anesthesia / branch conflict (c3_1=3.0, gw1=0.20, gw2=0.85, r1=70, r2=60)
    # Regime C (28..39): Ch1Outage (cvm=2, hb1=True, r1=nan)
    c3_1 = np.concatenate([np.full(15, 8.0), np.full(13, 3.0), np.full(12, 8.0)])
    gw1 = np.concatenate([np.full(15, 0.95), np.full(13, 0.20), np.full(12, 0.50)])
    gw2 = np.concatenate([np.full(15, 0.95), np.full(13, 0.85), np.full(12, 0.90)])
    r1 = np.concatenate([np.full(15, 42.0), np.full(13, 70.0), np.full(12, np.nan)])
    r2 = np.concatenate([np.full(15, 43.0), np.full(13, 58.0), np.full(12, 46.0)])
    hb1[28:] = True
    cvm[28:] = 2

    out = compute_adaptive_regime_dual_weights(
        r1, r2, gw1, gw2, c3_1, q1_s, q2_s, hb1, hb2, cvm, caseid, seg,
        boost=1.15, k_conflict=6.0, crossfade_tau_sec=3.0,
    )
    assert np.all(out["mod_ch2"][:15] > 0.99), "Deep consensus regime must preserve Ch2 blending"
    assert np.all(out["mod_ch2"][15:28] < 0.05), "Light/branch-conflict drop on Ch2 must strongly attenuate Ch2"
    assert np.all(out["w2_target"][28:] == 1.0), "Ch1Outage (mask=2) must set w2_target=1.0"
    assert out["w2_smooth"][-1] > 0.80, "Causal crossfade must smoothly take over to Ch2"


def test_e24_openbsr_fp_gate_and_dual_onset_blend() -> None:
    n = 450
    caseid = np.ones(n, dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)

    ob1 = np.zeros(n, dtype=bool)
    ob2 = np.zeros(n, dtype=bool)
    hb1 = np.zeros(n, dtype=bool)
    hb2 = np.zeros(n, dtype=bool)
    v1 = np.ones(n, dtype=bool)
    v2 = np.ones(n, dtype=bool)
    std1 = np.full(n, 22.0)
    std2 = np.full(n, 22.0)
    c2_1 = np.full(n, -18.0)
    c3_1 = np.full(n, 8.0)
    c2_2 = np.full(n, -18.0)
    c3_2 = np.full(n, 8.0)

    # 1. Isolated 1-epoch unilateral burst spike at epoch 130 (full 126-epoch trailing window -> 0.79% < 2.5%, C2 > -16.5)
    ob1[130] = True
    c2_1[125:135] = -15.0

    # 2. Awake false-positive burst (epochs 280..290): high C2 > -21.5 & low C3 < 2
    ob1[280:290] = True
    c2_1[280:290] = -4.0
    c3_1[280:290] = 0.0

    # 3. Dual-channel true deep suppression onset starting at epoch 330
    ob1[330:] = True
    ob2[330:] = True
    std1[330:] = 2.0
    std2[330:] = 2.0

    b1_clean = np.zeros(n, dtype=np.float64)
    b2_clean = np.zeros(n, dtype=np.float64)
    # Emulate trailing 63s rolling BSR ramp after epoch 330
    for i in range(330, n):
        val = min(100.0, 100.0 * (i - 329) / 126.0)
        b1_clean[i] = val
        b2_clean[i] = val

    ref = refine_openbsr_e24(
        caseid, seg, ob1, ob2,
        b1_clean, b2_clean,
        c2_1, c3_1, c2_2, c3_2,
        std1, std2, v1, v2, hb1, hb2,
        cfg=OpenBSRE24Config(),
    )
    assert np.all(ref["b1_min2"][:275] == 0.0), "B2 min_run=2 must suppress isolated single-epoch spike"
    assert ref["uni_fp1"][130] and ref["b1_fp_gated"][130] < 0.35 * (100.0 / 126.0), (
        "Unilateral micro-BSR gate must attenuate isolated single-channel burst"
    )
    assert np.all(ref["hf_fp1"][280:290]), "Awake HF false triggers must be flagged"
    assert np.all(ref["b1_fp_gated"][260:325] == 0.0), "Awake HF false triggers must leave BSR at 0 once earlier spike ages out"
    assert ref["b1_e24"][334] > b1_clean[334], "Dual-confirmed onset must boost early low-BSR tracking"


def test_e25_mixer_v2_coupling_and_non_suppressed_gating() -> None:
    locked_v1 = json.loads(LOCKED_V1_PATH.read_text(encoding="utf-8"))
    base_cfg = E14CalibConstants(**locked_v1["e14_constants"])
    c1 = np.array([-3.0, -3.0, -3.0, -3.0])
    c2 = np.array([-16.0, -16.0, -16.0, -16.0])
    c3 = np.array([2.0, 8.0, 2.0, 8.0])
    bsr = np.array([0.0, 0.0, 10.0, 10.0])  # first 2 BSR=0, last 2 BSR=10%
    p47 = np.array([-10.0, -10.0, -10.0, -10.0])

    # Exact backward compatibility when k_c3_gen == 0 (for both defaults and E14-5 locked base)
    for bcfg in (E14CalibConstants(), base_cfg):
        v2_zero = E14CalibConstants(**{**bcfg.to_dict(), "k_c3_gen": 0.0})
        assert np.array_equal(
            e14_mixer(c1, c2, c3, bsr, p47, bcfg)["final"],
            e14_mixer(c1, c2, c3, bsr, p47, v2_zero)["final"],
        ), "k_c3_gen=0 must reproduce v1 mixer bit-for-bit"

    m_base = e14_mixer(c1, c2, c3, bsr, p47, base_cfg)

    # 1) Slow-wave & C1 coupling direction with fixed curve geometry on BSR=0, invariant on BSR>=2%
    v2_pos = E14CalibConstants(**{**base_cfg.to_dict(), "k_c3_gen": 0.45, "c3_gen_ref": 6.0})
    m_pos = e14_mixer(c1, c2, c3, bsr, p47, v2_pos)
    assert m_pos["final"][0] > m_base["final"][0], "Lower C3 (<6 dB) with k_c3_gen>0 must shift non-suppressed General up"
    assert m_pos["final"][1] < m_base["final"][1], "Higher C3 (>6 dB) with k_c3_gen>0 must pull General down toward deep BIS"
    assert np.allclose(m_pos["final"][2:], m_base["final"][2:], atol=1e-12), "BSR>=2% must remain invariant to k_c3_gen"

    v2_c1 = E14CalibConstants(**{**base_cfg.to_dict(), "k_c1_gen": 0.50, "c1_gen_ref": -21.0})
    m_c1 = e14_mixer(np.array([-25.0, -17.0, -25.0, -17.0]), c2, c3, bsr, p47, v2_c1)
    assert m_c1["general"][0] > m_c1["general"][1], "Higher C1 (>-21 dB) with k_c1_gen>0 must pull excess high-freq down in General"
    assert np.allclose(m_c1["general"][2:], m_base["general"][2:], atol=1e-12), "BSR>=2% General must remain invariant to k_c1_gen"

    # 2) Full General & gw_gate_temp decoupling: recalibrating non-suppressed curve leaves BSR>=2% invariant
    v2_recal = E14CalibConstants(
        **{
            **base_cfg.to_dict(),
            "k_c3_gen": -0.15,
            "c3_gen_ref": 7.5,
            "k_c1_gen": 0.50,
            "c1_gen_ref": -21.5,
            "gw_gate_temp": 6.5,
            "gen_y_m60": -29.0,
            "gen_y_m30": 41.0,
            "gen_right_emax": 49.0,
        }
    )
    m_recal = e14_mixer(c1, c2, c3, bsr, p47, v2_recal)
    assert not np.allclose(m_recal["general"][:2], m_base["general"][:2]), "BSR=0 must reflect recalibrated non-suppressed General"
    assert np.allclose(m_recal["general"][2:], m_base["general"][2:], atol=1e-12), (
        "BSR>=2% General curve must remain anchored at E14-5 invariants"
    )
    assert np.allclose(m_recal["final"][2:], m_base["final"][2:], atol=1e-12), (
        "BSR>=2% final output must remain invariant under non-suppressed General recalibration"
    )

    # Vector serialization roundtrip (23-param v2 vector)
    vec = v2_recal.to_v2_vector()
    assert len(vec) == 23
    restored = E14CalibConstants.from_v2_vector(vec, base=v2_recal)
    assert restored == v2_recal


def test_e26_v2_inference_eeg_only_independence() -> None:
    assert LOCKED_V2_PATH.exists(), f"Missing frozen v2 config: {LOCKED_V2_PATH}"
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))

    # Quick synthetic check: verify infer_v2_from_eeg_dict failsafe with strictly EEG-only keys
    n = 120
    rng = np.random.default_rng(42)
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
    out_clean = infer_v2_from_eeg_dict(d_eeg, locked_v2)
    out_poison = infer_v2_from_eeg_dict(d_poison, locked_v2)
    for k in ("v2_ch1_only", "v2_locked_raw", "v2_locked_realtime", "v2_locked_held", "sqi_state", "channel_valid_mask", "w2_smooth", "bsr_e24_ch1"):
        assert np.array_equal(out_clean[k], out_poison[k], equal_nan=True), f"Synthetic v2 independence mismatch on {k}"

    # Genuine NAS VitalDB file test on validation case 5096: full vs stripped EEG1/EEG2-only vs poisoned commercial tracks
    vital_path = NAS_VITAL_DIR / "5096.vital"
    if vital_path.exists():
        with tempfile.TemporaryDirectory(prefix="bis_v2_indep_") as tmpdir:
            tmp_path = Path(tmpdir)
            vf_full = vitaldb.VitalFile(str(vital_path))
            out_full = infer_v2_from_vital_file(vf_full, locked_v2, case_id=5096)

            stripped_path = tmp_path / "5096_eeg_only.vital"
            vitaldb.VitalFile(str(vital_path), track_names=["BIS/EEG1_WAV", "BIS/EEG2_WAV"]).to_vital(str(stripped_path), packed=False)
            out_strip = infer_v2_from_vital_file(vitaldb.VitalFile(str(stripped_path)), locked_v2, case_id=5096)

            vf_bad = vitaldb.VitalFile(str(vital_path))
            for tname, val in (("BIS/BIS", 99.9), ("BIS/SQI", 0.0), ("BIS/SR", 100.0), ("BIS/EMG", 99.0)):
                trk = vf_bad.find_track(tname)
                if trk is not None and getattr(trk, "recs", None):
                    for rec in trk.recs:
                        rec["val"] = float(val)
            out_bad = infer_v2_from_vital_file(vf_bad, locked_v2, case_id=5096)

            for k in ("v2_ch1_only", "v2_locked_raw", "v2_locked_realtime", "v2_locked_held", "sqi_state", "channel_valid_mask", "w2_smooth", "bsr_e24_ch1"):
                assert np.array_equal(out_full[k], out_strip[k], equal_nan=True), f"VitalDB stripped mismatch on {k}"
                assert np.array_equal(out_full[k], out_bad[k], equal_nan=True), f"VitalDB poisoned mismatch on {k}"


if __name__ == "__main__":
    test_e23b_adaptive_regime_weights_and_outage_fallback()
    print("[PASS] test_e23b_adaptive_regime_weights_and_outage_fallback", flush=True)
    test_e24_openbsr_fp_gate_and_dual_onset_blend()
    print("[PASS] test_e24_openbsr_fp_gate_and_dual_onset_blend", flush=True)
    test_e25_mixer_v2_coupling_and_non_suppressed_gating()
    print("[PASS] test_e25_mixer_v2_coupling_and_non_suppressed_gating", flush=True)
    test_e26_v2_inference_eeg_only_independence()
    print("[PASS] test_e26_v2_inference_eeg_only_independence (bit-for-bit 0.0 diff)", flush=True)
    print("ALL E24/E25/E26 WHITE-BOX TESTS PASSED!")
