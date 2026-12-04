"""Unified local single-pass feature & timebase extractor -> LOCAL_CACHE/vista_reconstruct_v1.

Reads strictly from read-only NAS original VitalDB files (with SHA256 verification
against official SHA256SUMS.txt) and extracts ONLY Train (658) & Validation (141).
Test / future blind cohorts remain untouched until E20.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _blas_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

import numpy as np

REQUIRED_VITAL_TRACKS = [
    "BIS/EEG1_WAV",
    "BIS/EEG2_WAV",
    "BIS/BIS",
    "BIS/SQI",
    "BIS/SR",
    "BIS/EMG",
    "BIS/SEF",
    "BIS/TOTPOW",
]

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

import vitaldb  # noqa: E402

from bis_reconstruction.core.connor_reference import openibis_full_trace  # noqa: E402
from bis_reconstruction.core.ingest_timebase import (  # noqa: E402
    align_numeric_asof_and_nearest,
    extract_numeric_series,
    load_sha256_map,
    stitch_dual_eeg_segments,
    verify_sha256,
)
from bis_reconstruction.core.io_loader import load_subject_map  # noqa: E402
from bis_reconstruction.core.spectral_features import (  # noqa: E402
    FEATURE_COLS,
    FLAG_BITS,
    SCHEMA_VERSION,
    extract_segment_features,
)

NAS_ROOT_DEFAULT = Path(
    r"\\192.168.1.103\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0"
)
LEGACY_MANIFEST_DEFAULT = ROOT / "LOCAL_CACHE" / "research_bis_v2" / "manifest.json"
OUT_ROOT_DEFAULT = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1"


def process_one_case(args_tuple: Tuple[int, str, str, str, str, bool]) -> Dict[str, Any]:
    """Process one VitalDB case purely locally, returning audit metadata."""
    cid, split_name, vital_path_str, expected_sha, out_path_str, overwrite = args_tuple
    vital_path = Path(vital_path_str)
    out_path = Path(out_path_str)
    t0 = time.perf_counter()
    try:
        actual_sha = verify_sha256(vital_path, expected_sha)
        if out_path.exists() and not overwrite:
            with np.load(out_path, allow_pickle=False) as d:
                n_rows = int(len(d["x"]))
            return {
                "caseid": int(cid),
                "split": split_name,
                "status": "cached",
                "sha256_verified": True,
                "sha256": actual_sha,
                "n_epochs": n_rows,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

        try:
            vf = vitaldb.VitalFile(str(vital_path), REQUIRED_VITAL_TRACKS)
            if any(vf.find_track(t) is None for t in REQUIRED_VITAL_TRACKS):
                vf = vitaldb.VitalFile(str(vital_path))
        except Exception:
            vf = vitaldb.VitalFile(str(vital_path))
        trk_e1 = vf.find_track("BIS/EEG1_WAV")
        trk_e2 = vf.find_track("BIS/EEG2_WAV")
        trk_bis = vf.find_track("BIS/BIS")
        if trk_e1 is None or trk_e2 is None or trk_bis is None:
            return {"caseid": int(cid), "split": split_name, "status": "missing_tracks", "sha256_verified": True}
        if abs(float(trk_e1.srate) - 128.0) > 1e-6 or abs(float(trk_e2.srate) - 128.0) > 1e-6:
            return {"caseid": int(cid), "split": split_name, "status": "bad_srate", "sha256_verified": True}

        segments, stitch_meta = stitch_dual_eeg_segments(trk_e1, trk_e2, dtstart=float(vf.dtstart), fs=128.0, macro_gap_s=0.25)
        if not segments:
            return {"caseid": int(cid), "split": split_name, "status": "no_valid_segments", "sha256_verified": True}

        num_series = {
            "bis": extract_numeric_series(vf.find_track("BIS/BIS"), float(vf.dtstart)),
            "dev_sqi": extract_numeric_series(vf.find_track("BIS/SQI"), float(vf.dtstart)),
            "dev_sr": extract_numeric_series(vf.find_track("BIS/SR"), float(vf.dtstart)),
            "dev_emg": extract_numeric_series(vf.find_track("BIS/EMG"), float(vf.dtstart)),
            "dev_sef": extract_numeric_series(vf.find_track("BIS/SEF"), float(vf.dtstart)),
            "dev_totpow": extract_numeric_series(vf.find_track("BIS/TOTPOW"), float(vf.dtstart)),
        }

        dt0_eeg1 = float(trk_e1.recs[0]["dt"] - vf.dtstart) if trk_e1.recs else float("nan")
        dt0_bis = float(num_series["bis"][0][0]) if len(num_series["bis"][0]) else float("nan")

        x_list: List[np.ndarray] = []
        flag_list: List[np.ndarray] = []
        time_list: List[np.ndarray] = []
        seg_list: List[np.ndarray] = []

        for seg in segments:
            t_q = seg.t_pc
            bis_a, dt_bis_a, bis_n, _ = align_numeric_asof_and_nearest(t_q, *num_series["bis"])
            sqi_a, _, _, _ = align_numeric_asof_and_nearest(t_q, *num_series["dev_sqi"])
            sr_a, _, sr_n, _ = align_numeric_asof_and_nearest(t_q, *num_series["dev_sr"])
            emg_a, _, _, _ = align_numeric_series_fast(t_q, num_series["dev_emg"])
            sef_a, _, _, _ = align_numeric_series_fast(t_q, num_series["dev_sef"])
            tp_a, _, _, _ = align_numeric_series_fast(t_q, num_series["dev_totpow"])

            targets = {
                "bis": bis_a,
                "bis_nearest": bis_n,
                "dt_bis_asof": dt_bis_a,
                "dev_sqi": sqi_a,
                "dev_sr": sr_a,
                "dev_sr_nearest": sr_n,
                "dev_emg": emg_a,
                "dev_sef": sef_a,
                "dev_totpow": tp_a,
            }
            x_seg, f_seg = extract_segment_features(seg, targets)
            x_list.append(x_seg)
            flag_list.append(f_seg)
            time_list.append(np.column_stack([seg.t_pc, seg.seg_elapsed_s]).astype(np.float64))
            seg_list.append(np.full(seg.n_epochs, int(seg.seg_id), dtype=np.int32))

        x_all = np.vstack(x_list)
        flags_all = np.concatenate(flag_list)
        time_all = np.vstack(time_list)
        seg_all = np.concatenate(seg_list)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            x=x_all,
            flags=flags_all,
            time=time_all,
            seg_id=seg_all,
        )
        return {
            "caseid": int(cid),
            "split": split_name,
            "status": "ok",
            "sha256_verified": True,
            "sha256": actual_sha,
            "n_epochs": int(len(x_all)),
            "dt0_eeg1_s": round(dt0_eeg1, 4),
            "dt0_bis_s": round(dt0_bis, 4),
            **stitch_meta,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:
        return {"caseid": int(cid), "split": split_name, "status": "error", "error": repr(exc)}


def align_numeric_series_fast(t_query: np.ndarray, pair: Tuple[np.ndarray, np.ndarray]):
    return align_numeric_asof_and_nearest(t_query, pair[0], pair[1])


def verify_single_case_vs_connor_reference(case_id: int, cache_dir: Path, nas_root: Path) -> Dict[str, Any]:
    """Cross-verify cached Ch1 Paper-BSR C1/C2/C3/SimpleBSR/OpenBSR against connor_reference on seg 0."""
    vf = vitaldb.VitalFile(str(nas_root / "vital_files" / f"{case_id:04d}.vital"))
    segs, _ = stitch_dual_eeg_segments(vf.find_track("BIS/EEG1_WAV"), vf.find_track("BIS/EEG2_WAV"), float(vf.dtstart))
    ref = openibis_full_trace(segs[0].eeg1, suppression_source="paper_simple", strict_matlab_trim=False)
    with np.load(cache_dir / "features" / f"{case_id:04d}.npz", allow_pickle=False) as d:
        m = d["seg_id"] == 0
        x = d["x"][m]
    from bis_reconstruction.core.spectral_features import COL_IDX

    c1_diff = float(np.nanmax(np.abs(x[:, COL_IDX["c1_p_ch1"]] - ref["C1"])))
    c2_diff = float(np.nanmax(np.abs(x[:, COL_IDX["c2_p_ch1"]] - ref["C2"])))
    c3_diff = float(np.nanmax(np.abs(x[:, COL_IDX["c3_p_ch1"]] - ref["C3"])))
    bsr_diff = float(np.nanmax(np.abs(x[:, COL_IDX["openbsr_ch1"]] - ref["openbsr"])))
    return {"max_abs_c1": c1_diff, "max_abs_c2": c2_diff, "max_abs_c3": c3_diff, "max_abs_openbsr": bsr_diff}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified local Train+Val extraction to vista_reconstruct_v1.")
    parser.add_argument("--nas-root", type=Path, default=NAS_ROOT_DEFAULT)
    parser.add_argument("--legacy-manifest", type=Path, default=LEGACY_MANIFEST_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT_DEFAULT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Extract only first N cases (for benchmark/smoke test).")
    parser.add_argument("--only-cases", type=int, nargs="*", default=None, help="Explicit case IDs to extract.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    feat_dir = out_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    sha_map = load_sha256_map(args.nas_root)
    clinical_csv = args.nas_root / "clinical_data.csv"
    verify_sha256(clinical_csv, sha_map["clinical_data.csv"])
    subject_map = load_subject_map(clinical_csv)

    legacy_manifest = json.loads(args.legacy_manifest.read_text(encoding="utf-8"))
    legacy_feat_dir = args.legacy_manifest.parent / "features"

    # Extract exact 658 Train + 141 Val cohorts that have BIS tracks cleanly; NEVER load test!
    split_cases: Dict[str, List[int]] = {}
    for sp in ("train", "validation"):
        cids = [int(c) for c in legacy_manifest["splits"][sp] if (legacy_feat_dir / f"{int(c):04d}.npz").exists()]
        split_cases[sp] = cids

    # Strict subject-disjoint assertion across Train and Val BEFORE any work
    tr_subs = {subject_map[c] for c in split_cases["train"]}
    va_subs = {subject_map[c] for c in split_cases["validation"]}
    assert len(tr_subs & va_subs) == 0, "Subject overlap detected between Train and Validation!"

    tasks: List[Tuple[int, str, str, str, str, bool]] = []
    for sp in ("train", "validation"):
        for cid in split_cases[sp]:
            if args.only_cases and cid not in args.only_cases:
                continue
            rel = f"vital_files/{cid:04d}.vital"
            vpath = args.nas_root / "vital_files" / f"{cid:04d}.vital"
            expected = sha_map[rel]
            opath = feat_dir / f"{cid:04d}.npz"
            tasks.append((cid, sp, str(vpath), expected, str(opath), bool(args.overwrite)))

    if args.limit > 0:
        tasks = tasks[: args.limit]

    print(
        f"[unified_extract] schema={SCHEMA_VERSION} nas_ro=True tasks={len(tasks)} "
        f"workers={args.workers} out={out_dir}",
        flush=True,
    )
    t_start = time.perf_counter()
    audit_path = out_dir / "extract_audit.jsonl"
    results: List[Dict[str, Any]] = []

    if args.workers <= 1 or len(tasks) <= 2:
        for item in tasks:
            r = process_one_case(item)
            results.append(r)
            print(json.dumps(r), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool, audit_path.open("w", encoding="utf-8") as logf:
            futures = [pool.submit(process_one_case, t) for t in tasks]
            done_n = 0
            for fut in as_completed(futures):
                r = fut.result()
                results.append(r)
                logf.write(json.dumps(r) + "\n")
                done_n += 1
                if r.get("status") not in ("ok", "cached") or done_n % 40 == 0 or done_n == len(tasks):
                    elapsed = time.perf_counter() - t_start
                    rate = done_n / max(elapsed, 1e-6)
                    eta = (len(tasks) - done_n) / max(rate, 1e-6)
                    print(
                        f"[{done_n}/{len(tasks)}] elapsed={elapsed:.1f}s eta={eta:.1f}s last={r['caseid']:04d}:{r['status']}({r.get('n_epochs', 0)})",
                        flush=True,
                    )

    if len(tasks) > 0 and args.limit == 0 and not args.only_cases:
        ok_rows = [r for r in results if r.get("status") in ("ok", "cached")]
        err_rows = [r for r in results if r.get("status") not in ("ok", "cached")]
        assert len(err_rows) == 0, f"Extraction errors detected: {err_rows[:5]}"
        assert all(r.get("sha256_verified") for r in ok_rows), "SHA256 verification missing!"

        total_elapsed = time.perf_counter() - t_start
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "nas_read_only": True,
            "sha256_verified_all": True,
            "splits": split_cases,
            "subject_counts": {"train": len(tr_subs), "validation": len(va_subs)},
            "subject_disjoint_train_val": True,
            "feature_cols": list(FEATURE_COLS),
            "flag_bits": FLAG_BITS,
            "total_epochs": int(sum(r["n_epochs"] for r in ok_rows)),
            "summary_stats": {
                "n_cases_ok": len(ok_rows),
                "total_micro_gaps_stitched": int(sum(r.get("n_micro_gaps", 0) for r in ok_rows)),
                "total_macro_gaps_split": int(sum(r.get("n_macro_gaps", 0) for r in ok_rows)),
                "cases_exact_e1_e2_recs": int(sum(1 for r in ok_rows if r.get("e1_e2_exact_recs"))),
                "extract_elapsed_s": round(total_elapsed, 2),
            },
            "code_hash": hashlib.sha256(
                (ROOT / "bis_reconstruction" / "core" / "spectral_features.py").read_bytes()
            ).hexdigest(),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (out_dir / "READY.json").write_text(
            json.dumps({"ready": True, "schema_version": SCHEMA_VERSION, "n_cases": len(ok_rows)}, indent=2),
            encoding="utf-8",
        )
        print(f"EXTRACTION COMPLETE: {len(ok_rows)} cases, {manifest['total_epochs']:,} epochs in {total_elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
