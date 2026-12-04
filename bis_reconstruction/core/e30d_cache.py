"""E30-D Strictly Single-Channel PSD History Cache Isolation & Readiness Helpers.

Solves the ~20-30s post-electrocautery / post-saturation BIS elevation identified in E30-C
without altering core BIS formulas or cross-channel independence:
  - ``clean_fifo`` blocks contaminated epochs (``psd_bad``) from entering the 30s (60-epoch)
    Connor spectral FIFO while holding the last clean spectral estimate continuously during
    short-to-medium faults (preserving exact 0.00e+00 parity on clean & genuine BSR segments).
  - ``psd_cache_ready`` tracks fresh uncontaminated recovery epochs (``fresh_clean_streak``)
    and clean history depth (``clean_fifo_len``) independently per channel so backup->primary
    return waits for a healthy primary spectral buffer without blocking 1-channel survival.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from bis_reconstruction.core.connor_reference import _rolling_mean_2d, prepare_channel_base
from bis_reconstruction.core.ingest_timebase import ContiguousDualSegment, stitch_dual_eeg_segments


@dataclass(frozen=True)
class E30DCacheConfig:
    """Strictly isolated per-channel spectral history protection configuration."""

    psd_cache_mode: str = "original"  # "original" (E30-C D0) or "clean_fifo" (E30-D D1/D3)
    psd_bad_source: str = "b5_failed"  # "hard_bad", "hard_bad_dil1", or "b5_failed"
    psd_fifo_win_epochs: int = 60
    psd_ready_min_fresh_epochs: int = 8  # 4.0s consecutive clean post-fault recovery epochs
    psd_ready_min_fifo_epochs: int = 12  # 6.0s minimum clean FIFO occupancy
    enable_bsr_step_guard: bool = True
    bsr_step_min_fault_run_epochs: int = 4
    bsr_step_pre_overlap_epochs: int = 4
    bsr_step_pre_active_std_uv: float = 4.5
    bsr_step_open_lead_lf_max: float = 0.18
    bsr_step_prior_bsr_max_pct: float = 2.0


def compute_clean_fifo_streak(
    psd_bad: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    win: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute segment-wise causal consecutive clean streak and real-time 30s clean occupancy."""
    n = len(psd_bad)
    bad = np.asarray(psd_bad, dtype=bool)
    fresh_streak = np.zeros(n, dtype=np.int32)
    clean_fifo_len = np.zeros(n, dtype=np.int32)
    w = max(1, int(win))

    for s, e in zip(starts, ends):
        si, ei = int(s), int(e)
        m = ei - si
        if m == 0:
            continue
        bad_local = bad[si:ei]
        clean_ep = (~bad_local).astype(np.int32)
        cs_c = np.r_[0, np.cumsum(clean_ep)]
        idx_r = np.arange(m)
        clean_fifo_len[si:ei] = (cs_c[idx_r + 1] - cs_c[np.maximum(0, idx_r - (w - 1))]).astype(np.int32)

        streak = 0
        for rel in range(m):
            if bad_local[rel]:
                streak = 0
            else:
                streak += 1
            fresh_streak[si + rel] = streak
    return fresh_streak, clean_fifo_len


def _eval_connor_spectral_block(
    db_sub: np.ndarray,
    rat_sub: np.ndarray,
    win: int = 60,
    strict_matlab_trim: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact vectorized Connor C1/C2/C3 and 30s count over compacted clean epochs."""
    m = len(db_sub)
    if m == 0:
        emp = np.empty(0, dtype=np.float64)
        return emp, emp, emp, emp

    w = max(1, int(win))
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        rm = _rolling_mean_2d(db_sub, win=w)
        mid_mat = rm[:, 22:41]
        median = np.nanmedian(mid_mat, axis=1)
        upper = np.where(mid_mat >= median[:, None], mid_mat, np.nan)
        mid = np.nanmean(upper, axis=1)

        pad_r = np.r_[np.full(w - 1, np.nan, dtype=np.float64), rat_sub]
        windows = np.lib.stride_tricks.sliding_window_view(pad_r, w)
        if strict_matlab_trim:
            c2 = np.empty(m, dtype=np.float64)
            for i in range(m):
                fin = windows[i][np.isfinite(windows[i])]
                cnt = len(fin)
                if cnt == 0:
                    c2[i] = np.nan
                else:
                    ordered = np.sort(fin)
                    trim = max(0, int(np.ceil(cnt * 0.25 - 0.5)))
                    kept = ordered[trim : cnt - trim]
                    c2[i] = float(np.mean(kept)) if len(kept) > 0 else np.nan
        else:
            ordered = np.sort(windows, axis=1)
            counts = np.isfinite(ordered).sum(axis=1)
            trim = np.maximum(0, np.ceil(counts * 0.25 - 0.5)).astype(int)
            j = np.arange(w)[None, :]
            keep = (j >= trim[:, None]) & (j < (counts - trim)[:, None])
            c2 = np.where(keep & np.isfinite(ordered), ordered, 0.0).sum(axis=1) / np.maximum(counts - 2 * trim, 1)
            c2[counts == 0] = np.nan

        c1 = np.nanmean(rm[:, 60:95], axis=1) - mid
        c3 = np.nanmean(rm[:, 1:9], axis=1) - mid
        fin_r = np.isfinite(rat_sub).astype(np.int64)
        cs_r = np.r_[0, np.cumsum(fin_r)]
        idx_r = np.arange(m)
        cnt = (cs_r[idx_r + 1] - cs_r[np.maximum(0, idx_r - (w - 1))]).astype(np.float64)
    return c1, c2, c3, cnt


def compute_spectral_components_clean_fifo(
    psd_raw: np.ndarray,
    saw_hit_all: np.ndarray,
    active_map: np.ndarray,
    filt: np.ndarray,
    psd_bad: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    win: int = 60,
    hold_during_bad: bool = True,
    strict_matlab_trim: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute segment-wise causal Connor C1/C2/C3 with real-time 30s horizon exclusion of ``psd_bad``.

    Blocks ``psd_bad`` frames as missing (``NaN``) within Connor's exact 30s real-time window
    (60 epochs) so recent pre-fault context (<30s) is preserved across brief artifacts while
    frames older than 30s naturally expire during prolonged 60s/120s faults. Matches
    ``spectral_components_from_mask`` to machine precision on clean and genuine BSR segments.
    """
    n = len(psd_raw)
    c1 = np.full(n, np.nan, dtype=np.float64)
    c2 = np.full(n, np.nan, dtype=np.float64)
    c3 = np.full(n, np.nan, dtype=np.float64)
    valid_cnt = np.zeros(n, dtype=np.float64)

    bad_arr = np.asarray(psd_bad, dtype=bool)
    fresh_streak, clean_fifo_len = compute_clean_fifo_streak(bad_arr, starts, ends, win=win)

    psd_all = np.asarray(psd_raw, dtype=np.float64)
    saw_all = np.asarray(saw_hit_all, dtype=bool)
    map_all = np.asarray(active_map, dtype=bool)
    filt_v = np.asarray(filt, dtype=np.float64)
    w = max(1, int(win))

    for s, e in zip(starts, ends):
        si = int(s)
        ei = int(e)
        m = ei - si
        if m == 0:
            continue

        # Segment-exact Connor BSR masking + artifact masking inside the real-time 30s window
        psd_seg = psd_all[si:ei].copy()
        bad_local = bad_arr[si:ei]
        bad_bsr = np.convolve(map_all[si:ei].astype(int), np.ones(4, dtype=int), "full")[:m] > 0
        bad_bsr[: min(3, m)] = True
        psd_seg[bad_bsr | bad_local] = np.nan
        apply_saw = saw_all[si:ei] & (~bad_bsr) & (~bad_local)
        psd_seg[apply_saw] *= filt_v

        with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            db_seg = 10.0 * np.log10(psd_seg)
            vhigh = np.sqrt(np.mean(psd_seg[:, 79:94] * psd_seg[:, 80:95], axis=1))
            whole = np.sqrt(np.mean(psd_seg[:, 1:94] * psd_seg[:, 2:95], axis=1))
            ratio_seg = 10.0 * np.log10(vhigh / whole)
            ratio_seg[~np.isfinite(ratio_seg)] = np.nan

        b_c1, b_c2, b_c3, b_cnt = _eval_connor_spectral_block(
            db_seg, ratio_seg, win=w, strict_matlab_trim=strict_matlab_trim
        )
        c1[si:ei] = b_c1
        c2[si:ei] = b_c2
        c3[si:ei] = b_c3
        valid_cnt[si:ei] = b_cnt

        if hold_during_bad and np.any(~bad_local):
            last_c1 = last_c2 = last_c3 = float("nan")
            last_cnt = 0.0
            for i in range(si, ei):
                if bad_arr[i]:
                    c1[i] = last_c1
                    c2[i] = last_c2
                    c3[i] = last_c3
                    valid_cnt[i] = last_cnt
                else:
                    if np.isfinite(c1[i]):
                        last_c1 = float(c1[i])
                    if np.isfinite(c2[i]):
                        last_c2 = float(c2[i])
                    if np.isfinite(c3[i]):
                        last_c3 = float(c3[i])
                    last_cnt = float(valid_cnt[i])

    return {
        "C1": c1,
        "C2": c2,
        "C3": c3,
        "valid_psd_cnt_30s": valid_cnt,
        "clean_fifo_len": clean_fifo_len,
        "fresh_clean_streak": fresh_streak,
    }


def build_dual_raw_psd_fields(
    trk_e1: Any,
    trk_e2: Any,
    dtstart: float,
    macro_gap_s: float = 0.25,
) -> Dict[str, Any]:
    """Compute segment-aligned isolated raw PSD arrays for CH1 and CH2 from EEG tracks."""
    segments: list[ContiguousDualSegment]
    segments, _ = stitch_dual_eeg_segments(
        trk_e1,
        trk_e2,
        dtstart=float(dtstart),
        fs=128.0,
        macro_gap_s=float(macro_gap_s),
    )
    if not segments:
        raise ValueError("No valid contiguous dual-channel EEG segments found.")

    p1_list, s1_list = [], []
    p2_list, s2_list = [], []
    filt1 = filt2 = None
    for seg in segments:
        b1 = prepare_channel_base(seg.eeg1)
        b2 = prepare_channel_base(seg.eeg2)
        p1_list.append(np.asarray(b1["psd_raw"], dtype=np.float64))
        s1_list.append(np.asarray(b1["saw_hit_all"], dtype=bool))
        p2_list.append(np.asarray(b2["psd_raw"], dtype=np.float64))
        s2_list.append(np.asarray(b2["saw_hit_all"], dtype=bool))
        filt1 = np.asarray(b1["saw_filt"], dtype=np.float64)
        filt2 = np.asarray(b2["saw_filt"], dtype=np.float64)

    return {
        "psd_raw_ch1": np.vstack(p1_list),
        "saw_hit_all_ch1": np.concatenate(s1_list),
        "saw_filt_ch1": filt1,
        "psd_raw_ch2": np.vstack(p2_list),
        "saw_hit_all_ch2": np.concatenate(s2_list),
        "saw_filt_ch2": filt2,
    }
