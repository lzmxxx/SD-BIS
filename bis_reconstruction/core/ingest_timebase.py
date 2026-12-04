"""Packet-accurate VitalDB ingestion, SHA256 verification, and timebase alignment.

Avoids vitaldb.get_track_samples() ``np.ceil()`` spurious micro-gaps at RS232
crystal-drift resync ticks while faithfully preserving true >0.25s dropouts as
clean segment boundaries.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ContiguousDualSegment:
    """One uninterrupted dual-channel 128 Hz EEG segment and exact epoch clocks."""

    seg_id: int
    eeg1: np.ndarray
    eeg2: np.ndarray
    n_epochs: int
    t_pc: np.ndarray            # PC wall-clock timestamp (sec rel to dtstart) at epoch end
    seg_elapsed_s: np.ndarray   # Uniform sample time since segment start (4.75, 5.25, ...)
    micro_gap_in_30s: np.ndarray
    n_micro_gaps: int


def load_sha256_map(nas_root: Path) -> Dict[str, str]:
    """Parse VitalDB official SHA256SUMS.txt into ``{relative_posix_path: hex_digest}``."""
    sha_file = Path(nas_root) / "SHA256SUMS.txt"
    if not sha_file.exists():
        raise FileNotFoundError(f"Missing official SHA256SUMS.txt at {sha_file}")
    out: Dict[str, str] = {}
    with sha_file.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                digest, rel = parts[0].lower(), parts[1].lstrip("*./\\").replace("\\", "/")
                out[rel] = digest
    return out


def verify_sha256(file_path: Path, expected_hex: str) -> str:
    """Compute streaming SHA256 digest of ``file_path`` and assert exact match."""
    h = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        while True:
            buf = f.read(1048576)
            if not buf:
                break
            h.update(buf)
    actual = h.hexdigest().lower()
    if actual != expected_hex.lower():
        raise ValueError(
            f"SHA256 mismatch for {file_path}: expected {expected_hex}, got {actual}"
        )
    return actual


def _extract_single_channel_runs(
    trk,
    dtstart: float,
    fs: float = 128.0,
    macro_gap_s: float = 0.25,
) -> Tuple[List[Dict[str, object]], int, int]:
    """Group single-channel WAV packets into contiguous runs splitting only on >macro_gap_s or NaN."""
    if trk is None or not getattr(trk, "recs", None):
        return [], 0, 0
    recs = trk.recs
    runs: List[Dict[str, object]] = []
    cur_vals: List[np.ndarray] = []
    anchor_idx: List[int] = []
    anchor_t: List[float] = []
    micro_offsets: List[int] = []
    cur_len = 0
    prev_end_dt: Optional[float] = None
    n_micro_total = 0
    n_macro_total = 0

    def _flush():
        nonlocal cur_vals, anchor_idx, anchor_t, micro_offsets, cur_len
        if cur_vals:
            runs.append({
                "vals": np.concatenate(cur_vals).astype(np.float64),
                "anchor_idx": np.asarray(anchor_idx, dtype=np.int64),
                "anchor_t": np.asarray(anchor_t, dtype=np.float64),
                "micro_offsets": np.asarray(micro_offsets, dtype=np.int64),
            })
        cur_vals = []
        anchor_idx = []
        anchor_t = []
        micro_offsets = []
        cur_len = 0

    for rec in recs:
        arr = np.asarray(rec["val"], dtype=np.float64)
        if arr.size == 0:
            continue
        dt_r = float(rec["dt"])
        if not np.all(np.isfinite(arr)):
            _flush()
            n_macro_total += 1
            prev_end_dt = None
            continue
        if prev_end_dt is not None:
            gap = dt_r - prev_end_dt
            if abs(gap) > macro_gap_s:
                _flush()
                n_macro_total += 1
            elif abs(gap) > 0.02:
                micro_offsets.append(cur_len)
                n_micro_total += 1
        anchor_idx.append(cur_len)
        anchor_t.append(dt_r - dtstart)
        cur_vals.append(arr)
        cur_len += len(arr)
        prev_end_dt = dt_r + len(arr) / fs

    _flush()
    return runs, n_micro_total, n_macro_total


def _epoch_clocks_from_run(
    n_samples: int,
    anchor_idx: np.ndarray,
    anchor_t: np.ndarray,
    micro_offsets: np.ndarray,
    fs: float = 128.0,
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact epoch end wall-clock timestamps and 30s micro-gap flags."""
    n = n_samples // 64 - 12
    if n <= 0:
        empty_f = np.empty(0, dtype=np.float64)
        return 0, empty_f, empty_f, np.empty(0, dtype=bool)
    sample_end = 607 + np.arange(n, dtype=np.int64) * 64
    p = np.searchsorted(anchor_idx, sample_end, side="right") - 1
    t_pc = anchor_t[p] + ((sample_end + 1) - anchor_idx[p]) / fs
    seg_elapsed_s = (sample_end + 1) / fs
    mg_30s = np.zeros(n, dtype=bool)
    if len(micro_offsets):
        win_samples = int(30.0 * fs)
        # Mark every epoch whose trailing 30s overlaps any micro crystal resync tick
        lo_s = np.searchsorted(micro_offsets, sample_end - win_samples, side="left")
        hi_s = np.searchsorted(micro_offsets, sample_end, side="right")
        mg_30s = hi_s > lo_s
    return n, t_pc, seg_elapsed_s, mg_30s


def stitch_dual_eeg_segments(
    trk_e1,
    trk_e2,
    dtstart: float,
    fs: float = 128.0,
    macro_gap_s: float = 0.25,
) -> Tuple[List[ContiguousDualSegment], Dict[str, object]]:
    """Reconstruct aligned contiguous 128 Hz dual-channel EEG segments from VitalDB recs.

    Uses zero-interpolation packet stitching when EEG1 and EEG2 share synchronized
    packets (standard VitalDB BIS records) and safely falls back to timestamp-grid
    resampling if packet cadences ever diverge.
    """
    if trk_e1 is None or trk_e2 is None or not trk_e1.recs or not trk_e2.recs:
        return [], {"e1_e2_exact_recs": False, "n_segments": 0, "n_micro_gaps": 0, "n_macro_gaps": 0}

    recs1 = trk_e1.recs
    recs2 = trk_e2.recs
    exact_recs = len(recs1) == len(recs2)
    if exact_recs:
        for r1, r2 in zip(recs1, recs2):
            if len(r1["val"]) != len(r2["val"]) or abs(float(r1["dt"]) - float(r2["dt"])) > 0.015:
                exact_recs = False
                break

    segments: List[ContiguousDualSegment] = []
    if exact_recs:
        cur1: List[np.ndarray] = []
        cur2: List[np.ndarray] = []
        anchor_idx: List[int] = []
        anchor_t: List[float] = []
        micro_offsets: List[int] = []
        cur_len = 0
        prev_end_dt: Optional[float] = None
        n_micro = 0
        n_macro = 0
        seg_counter = 0

        def _flush_dual():
            nonlocal cur1, cur2, anchor_idx, anchor_t, micro_offsets, cur_len, seg_counter
            if not cur1:
                cur1, cur2, anchor_idx, anchor_t, micro_offsets, cur_len = [], [], [], [], [], 0
                return
            v1 = np.concatenate(cur1).astype(np.float64)
            v2 = np.concatenate(cur2).astype(np.float64)
            a_i = np.asarray(anchor_idx, dtype=np.int64)
            a_t = np.asarray(anchor_t, dtype=np.float64)
            m_o = np.asarray(micro_offsets, dtype=np.int64)
            n, t_pc, seg_el, mg_30s = _epoch_clocks_from_run(len(v1), a_i, a_t, m_o, fs=fs)
            if n > 0:
                segments.append(
                    ContiguousDualSegment(
                        seg_id=seg_counter,
                        eeg1=v1,
                        eeg2=v2,
                        n_epochs=n,
                        t_pc=t_pc,
                        seg_elapsed_s=seg_el,
                        micro_gap_in_30s=mg_30s,
                        n_micro_gaps=len(m_o),
                    )
                )
                seg_counter += 1
            cur1, cur2, anchor_idx, anchor_t, micro_offsets, cur_len = [], [], [], [], [], 0

        for r1, r2 in zip(recs1, recs2):
            a1 = np.asarray(r1["val"], dtype=np.float64)
            a2 = np.asarray(r2["val"], dtype=np.float64)
            if a1.size == 0:
                continue
            if not (np.all(np.isfinite(a1)) and np.all(np.isfinite(a2))):
                _flush_dual()
                n_macro += 1
                prev_end_dt = None
                continue
            dt_r = float(r1["dt"])
            if prev_end_dt is not None:
                gap = dt_r - prev_end_dt
                if abs(gap) > macro_gap_s:
                    _flush_dual()
                    n_macro += 1
                elif abs(gap) > 0.02:
                    micro_offsets.append(cur_len)
                    n_micro += 1
            anchor_idx.append(cur_len)
            anchor_t.append(dt_r - dtstart)
            cur1.append(a1)
            cur2.append(a2)
            cur_len += len(a1)
            prev_end_dt = dt_r + len(a1) / fs
        _flush_dual()
        meta = {
            "e1_e2_exact_recs": True,
            "n_segments": len(segments),
            "n_micro_gaps": n_micro,
            "n_macro_gaps": n_macro,
        }
        return segments, meta

    # Fallback path when EEG1 & EEG2 packets differ in alignment/count
    runs1, n_micro, n_macro = _extract_single_channel_runs(trk_e1, dtstart, fs=fs, macro_gap_s=macro_gap_s)
    runs2, _, _ = _extract_single_channel_runs(trk_e2, dtstart, fs=fs, macro_gap_s=macro_gap_s)
    seg_counter = 0
    for r1 in runs1:
        v1 = r1["vals"]
        a_i1 = r1["anchor_idx"]
        a_t1 = r1["anchor_t"]
        idx_all = np.arange(len(v1), dtype=np.int64)
        p1 = np.searchsorted(a_i1, idx_all, side="right") - 1
        t1 = a_t1[p1] + (idx_all - a_i1[p1]) / fs

        v2 = np.full(len(v1), np.nan, dtype=np.float64)
        for r2 in runs2:
            vals2 = r2["vals"]
            a_i2 = r2["anchor_idx"]
            a_t2 = r2["anchor_t"]
            idx2 = np.arange(len(vals2), dtype=np.int64)
            p2 = np.searchsorted(a_i2, idx2, side="right") - 1
            t2 = a_t2[p2] + (idx2 - a_i2[p2]) / fs
            in_span = (t1 >= t2[0] - 1.0 / fs) & (t1 <= t2[-1] + 1.0 / fs)
            if np.any(in_span):
                v2[in_span] = np.interp(t1[in_span], t2, vals2)

        good = np.isfinite(v1) & np.isfinite(v2)
        edges = np.diff(np.r_[False, good, False].astype(int))
        for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if (e - s) // 64 - 12 <= 0:
                continue
            # Anchor start cleanly at t1[s]
            keep_m = (a_i1 >= s) & (a_i1 < e)
            sub_ai = a_i1[keep_m] - s
            sub_at = a_t1[keep_m]
            if len(sub_ai) == 0 or sub_ai[0] != 0:
                sub_ai = np.r_[0, sub_ai]
                sub_at = np.r_[t1[s], sub_at]
            mo = r1["micro_offsets"]
            sub_mo = mo[(mo >= s) & (mo < e)] - s
            n, t_pc, seg_el, mg_30s = _epoch_clocks_from_run(e - s, sub_ai, sub_at, sub_mo, fs=fs)
            if n > 0:
                segments.append(
                    ContiguousDualSegment(
                        seg_id=seg_counter,
                        eeg1=v1[s:e],
                        eeg2=v2[s:e],
                        n_epochs=n,
                        t_pc=t_pc,
                        seg_elapsed_s=seg_el,
                        micro_gap_in_30s=mg_30s,
                        n_micro_gaps=len(sub_mo),
                    )
                )
                seg_counter += 1

    meta = {
        "e1_e2_exact_recs": False,
        "n_segments": len(segments),
        "n_micro_gaps": n_micro,
        "n_macro_gaps": n_macro,
    }
    return segments, meta


def extract_numeric_series(trk, dtstart: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return sorted finite relative timestamps ``t_rel`` and ``vals`` from a numeric Vital track."""
    if trk is None or not getattr(trk, "recs", None):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    ts: List[float] = []
    vs: List[float] = []
    for rec in trk.recs:
        v = float(rec["val"])
        if np.isfinite(v):
            ts.append(float(rec["dt"]) - dtstart)
            vs.append(v)
    if not ts:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    t_arr = np.asarray(ts, dtype=np.float64)
    v_arr = np.asarray(vs, dtype=np.float64)
    order = np.argsort(t_arr, kind="mergesort")
    return t_arr[order], v_arr[order]


def align_numeric_asof_and_nearest(
    t_query: np.ndarray,
    trk_t: np.ndarray,
    trk_v: np.ndarray,
    max_age_s: float = 1.5,
    max_near_s: float = 0.6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align numeric monitor track onto EEG epoch clocks via causal as-of AND nearest lookup."""
    n = len(t_query)
    nan_arr = np.full(n, np.nan, dtype=np.float64)
    if len(trk_t) == 0 or n == 0:
        return nan_arr.copy(), nan_arr.copy(), nan_arr.copy(), nan_arr.copy()

    # Causal backward as-of (most recent t <= t_query within max_age_s)
    idx = np.searchsorted(trk_t, t_query, side="right") - 1
    valid_a = idx >= 0
    idx_safe = np.maximum(idx, 0)
    age = t_query - trk_t[idx_safe]
    valid_a &= (age >= -1e-6) & (age <= max_age_s)
    val_asof = np.where(valid_a, trk_v[idx_safe], np.nan)
    dt_asof = np.where(valid_a, age, np.nan)

    # Nearest neighbor (signed delta t_near - t_query within max_near_s)
    pos = np.searchsorted(trk_t, t_query, side="left")
    i_prev = np.clip(pos - 1, 0, len(trk_t) - 1)
    i_next = np.clip(pos, 0, len(trk_t) - 1)
    d_prev = np.abs(t_query - trk_t[i_prev])
    d_next = np.abs(trk_t[i_next] - t_query)
    choose_next = d_next < d_prev
    i_best = np.where(choose_next, i_next, i_prev)
    best_dist = np.where(choose_next, d_next, d_prev)
    valid_n = best_dist <= max_near_s
    val_near = np.where(valid_n, trk_v[i_best], np.nan)
    dt_near = np.where(valid_n, trk_t[i_best] - t_query, np.nan)
    return val_asof, dt_asof, val_near, dt_near
