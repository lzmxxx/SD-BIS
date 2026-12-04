"""Inference Input Independence Audit (Zero Hidden Commercial Monitor Paths).

Verifies on genuine NAS VitalDB surgical recordings that running the locked E20
pipeline on:
  (A) Original complete .vital file (all commercial BIS/SQI/SR/EMG/SEF/TOTPOW tracks present)
  (B) Physically stripped .vital file serialized to disk with ONLY EEG1_WAV & EEG2_WAV
  (C) Adversarially poisoned .vital file (BIS=99.9, SQI=0, SR=100, EMG=99)
  (D) Local pre-extracted feature cache (EEG-only columns only)
yields BIT-FOR-BIT IDENTICAL predictions, OpenBSR FSM states, quality masks,
channel selections, and deterministic Rule-SQI outputs.
"""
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

from bis_reconstruction.core.inference_pipeline import (  # noqa: E402
    EEG_ONLY_INFERENCE_COLS,
    infer_locked_from_eeg_dict,
    infer_locked_from_vital_file,
)
from bis_reconstruction.core.spectral_features import COL_IDX, FLAG_BITS  # noqa: E402

NAS_VITAL_DIR = Path(
    r"\\192.168.1.103\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0\vital_files"
)
LOCKED_CFG_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline.json"
CACHE_DIR = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1"

# Representative Validation cohort recordings (strictly NOT E20 blind cases):
# 5096 = clean surgery (~13k epochs), 5518 = heavy deep BSR (~12k epochs), 0865 = heavy BIS==0/artifact (~27k epochs)
TEST_VAL_CASE_IDS = [5096, 5518, 865]


def _assert_exact_array_match(name: str, a: np.ndarray, b: np.ndarray) -> None:
    assert a.shape == b.shape, f"{name}: shape mismatch {a.shape} vs {b.shape}"
    assert np.array_equal(a, b, equal_nan=True), f"{name}: values differ (max abs={np.nanmax(np.abs(a.astype(float) - b.astype(float)))})"


def _assert_outputs_identical(label_a: str, out_a: dict, label_b: str, out_b: dict) -> None:
    keys = [
        "orig_ch1",
        "e14_5_ch1",
        "e14_5_locked",
        "iq1_hard_bad",
        "iq2_hard_bad",
        "iq1_q_inst",
        "iq2_q_inst",
        "q1_s",
        "q2_s",
    ]
    for k in keys:
        _assert_exact_array_match(f"{label_a} vs {label_b} [{k}]", out_a[k], out_b[k])
    for fsm_k in ("bsr_clean", "C1_held", "C2_held", "C3_held"):
        _assert_exact_array_match(f"{label_a} vs {label_b} [f1.{fsm_k}]", out_a["f1"][fsm_k], out_b["f1"][fsm_k])
        _assert_exact_array_match(f"{label_a} vs {label_b} [f2.{fsm_k}]", out_a["f2"][fsm_k], out_b["f2"][fsm_k])
    assert set(out_a["operating_points"].keys()) == set(out_b["operating_points"].keys())
    for op_name in out_a["operating_points"]:
        for ok in out_a["operating_points"][op_name]:
            _assert_exact_array_match(
                f"{label_a} vs {label_b} [{op_name}.{ok}]",
                out_a["operating_points"][op_name][ok],
                out_b["operating_points"][op_name][ok],
            )


def _poison_commercial_tracks(vf: vitaldb.VitalFile) -> None:
    poison_vals = {
        "BIS/BIS": 99.9,
        "BIS/SQI": 0.0,
        "BIS/SR": 100.0,
        "BIS/EMG": 99.0,
        "BIS/SEF": 0.0,
        "BIS/TOTPOW": 0.0,
    }
    for tname, val in poison_vals.items():
        trk = vf.find_track(tname)
        if trk is not None and getattr(trk, "recs", None):
            for rec in trk.recs:
                rec["val"] = float(val)


def run_independence_audit() -> None:
    locked_cfg = json.loads(LOCKED_CFG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads((CACHE_DIR / "manifest.json").read_text(encoding="utf-8"))
    val_set = set(int(c) for c in manifest["splits"]["validation"])
    for cid in TEST_VAL_CASE_IDS:
        assert cid in val_set, f"Case {cid} must belong to Validation split cleanly."

    with tempfile.TemporaryDirectory(prefix="bis_indep_audit_") as tmpdir:
        tmp_path = Path(tmpdir)
        for cid in TEST_VAL_CASE_IDS:
            vital_path = NAS_VITAL_DIR / f"{cid:04d}.vital"
            assert vital_path.exists(), f"Missing NAS vital file {vital_path}"

            # 1. Full original VitalFile containing commercial BIS/SQI/SR/EMG/SEF/TOTPOW
            vf_full = vitaldb.VitalFile(str(vital_path))
            full_tracks = set(vf_full.get_track_names())
            assert "BIS/BIS" in full_tracks and "BIS/SQI" in full_tracks, f"{cid}: expected commercial tracks in full .vital"
            out_full = infer_locked_from_vital_file(vf_full, locked_cfg, case_id=cid)

            # 2. Physically serialize a stripped .vital file with ONLY EEG1_WAV and EEG2_WAV
            # Use packed=False so genuine packet timestamps & macro gaps match original raw VitalDB packets
            stripped_path = tmp_path / f"{cid:04d}_eeg_only.vital"
            vf_strip_writer = vitaldb.VitalFile(str(vital_path), track_names=["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
            vf_strip_writer.to_vital(str(stripped_path), packed=False)
            vf_stripped = vitaldb.VitalFile(str(stripped_path))
            stripped_tracks = set(vf_stripped.get_track_names())
            assert stripped_tracks == {"BIS/EEG1_WAV", "BIS/EEG2_WAV"}, f"Unexpected tracks in stripped .vital: {stripped_tracks}"
            for forbidden in ("BIS/BIS", "BIS/SQI", "BIS/SR", "BIS/EMG", "BIS/SEF", "BIS/TOTPOW"):
                assert vf_stripped.find_track(forbidden) is None, f"Forbidden commercial track {forbidden} still present!"
            out_stripped = infer_locked_from_vital_file(vf_stripped, locked_cfg, case_id=cid)

            # 3. Adversarially poison all commercial monitor tracks in memory
            vf_poisoned = vitaldb.VitalFile(str(vital_path))
            _poison_commercial_tracks(vf_poisoned)
            out_poisoned = infer_locked_from_vital_file(vf_poisoned, locked_cfg, case_id=cid)

            # Assert BIT-FOR-BIT equality across all 3 runs
            _assert_outputs_identical(f"case_{cid}_full", out_full, f"case_{cid}_eeg_only_vital", out_stripped)
            _assert_outputs_identical(f"case_{cid}_full", out_full, f"case_{cid}_poisoned", out_poisoned)

            # 4. Also cross-check against cached .npz EEG-only columns
            with np.load(CACHE_DIR / "features" / f"{cid:04d}.npz", allow_pickle=False) as z:
                x = z["x"]
                d_cache = {
                    "caseid": np.full(len(x), int(cid), dtype=np.int32),
                    "seg": z["seg_id"].astype(np.int32),
                    "t_pc": z["time"][:, 0].astype(np.float64),
                    "seg_elapsed_s": z["time"][:, 1].astype(np.float64),
                    "flags": z["flags"],
                    "flag_bits": dict(FLAG_BITS),
                }
                for col in EEG_ONLY_INFERENCE_COLS:
                    d_cache[col] = x[:, COL_IDX[col]].astype(np.float64)
            out_cache = infer_locked_from_eeg_dict(d_cache, locked_cfg)
            _assert_outputs_identical(f"case_{cid}_eeg_only_vital", out_stripped, f"case_{cid}_cache_npz", out_cache)

            n_epochs = len(out_full["e14_5_locked"])
            r2_cov = float(np.mean(out_full["operating_points"]["Rule2ch_Bal(70/60)"]["gate"]))
            print(
                f"[PASS] Case {cid:04d} (n_epochs={n_epochs}, Rule2ch_Bal cov={100*r2_cov:.2f}%): "
                "full .vital == EEG1/EEG2-only .vital == poisoned .vital == cached .npz (0.0 diff across all outputs/masks/states)",
                flush=True,
            )

    print("ALL INFERENCE INPUT INDEPENDENCE AUDIT CHECKS PASSED (BIT-FOR-BIT 0.0 DIFF)!")


if __name__ == "__main__":
    run_independence_audit()
