"""Strict Connor 2022 (OpenIBIS) & Connor 2025 (OpenBSR) node-traceable DSP engine.

Evidence Level A throughout:
- OpenIBIS: Connor CW (2022), Anesth Analg 135(4):855-864, Table 1
- OpenBSR:  Connor CW (2025), Anesth Analg 140(1):220-223, Table 1

Produces BOTH exact MATLAB-compatible intermediate node tensors (for E12 parity)
and fast causal outputs, plus an explicit switch to test Paper BSRmap vs OpenBSR BSRmap
inside logPowerRatios() in E13/E14.
"""
from __future__ import annotations

import warnings
from typing import Dict

import numpy as np
import pandas as pd
from scipy import signal

from .mixer_original import mixer_connor_original

_DETREND_BASIS: Dict[int, np.ndarray] = {}


def detrend_linear(x: np.ndarray) -> np.ndarray:
    """Exact column/row linear baseline removal matching MATLAB baseline(x): v*(v\\x)."""
    arr = np.asarray(x, dtype=np.float64)
    m = arr.shape[-1]
    if m <= 1:
        return np.zeros_like(arr)
    tc = _DETREND_BASIS.get(m)
    if tc is None:
        v = np.arange(m, dtype=np.float64) - 0.5 * (m - 1)
        tc = v / np.sqrt(float(np.sum(v * v)))
        _DETREND_BASIS[m] = tc
    xm = np.mean(arr, axis=-1, keepdims=True)
    proj = arr @ tc
    return arr - xm - proj[..., None] * tc


def compute_psd_and_fft_2s(x_2s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Blackman-windowed one-sided complex FFT (bins 0..127) and PSD power."""
    x_2s = np.ascontiguousarray(x_2s, dtype=np.float64)
    n = x_2s.shape[-1]  # 256 for 2s @ 128Hz
    w = np.blackman(n)
    xw = detrend_linear(x_2s) * w
    f = np.fft.rfft(xw, axis=-1)[..., : n // 2]  # bins 0 .. 127 (0 .. 63.5 Hz @ 0.5 Hz)
    denom = n * float(np.sum(w * w))
    psd = 2.0 * (f.real * f.real + f.imag * f.imag) / denom
    return f, psd


def blackman_psd_2s(x_2s: np.ndarray) -> np.ndarray:
    """Blackman-windowed one-sided power normalized matching powerSpectralDensity()."""
    _, psd = compute_psd_and_fft_2s(x_2s)
    return psd


def _rolling_mean_2d(x: np.ndarray, win: int = 60) -> np.ndarray:
    finite = np.isfinite(x)
    nan = np.isnan(x)

    def _sums(v: np.ndarray) -> np.ndarray:
        cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(v, axis=0, dtype=np.float64)])
        i = np.arange(len(x))
        return cs[i + 1] - cs[np.maximum(0, i - win + 1)]

    count = _sums(~nan)
    out = _sums(np.where(finite, x, 0.0)) / np.maximum(count, 1.0)
    out[count == 0] = np.nan
    neg = _sums(np.isneginf(x))
    pos = _sums(np.isposinf(x))
    out[(neg > 0) & (pos == 0)] = -np.inf
    out[(pos > 0) & (neg == 0)] = np.inf
    out[(pos > 0) & (neg > 0)] = np.nan
    return out


def _matlab_trimmean50_row(vals: np.ndarray) -> float:
    v = np.sort(vals[np.isfinite(vals)])
    n = len(v)
    if n == 0:
        return float("nan")
    # MATLAB trimmean(x, 50): k = ceil(n * (50/2)/100 - 0.5) matching vectorized parity (2.7e-10)
    trim = max(0, int(np.ceil(n * 0.25 - 0.5)))
    if 2 * trim >= n:
        return float(np.mean(v))
    return float(np.mean(v[trim : n - trim]))


def _matlab_prctmean50_100(vals: np.ndarray) -> float:
    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        return float("nan")
    # MATLAB prctile uses midpoint linear interpolation on sorted ranks (0.5/N .. (N-0.5)/N -> method='midpoint' / 'linear' Hazen)
    p50 = np.percentile(finite, 50.0, method="hazen")
    p100 = np.percentile(finite, 100.0, method="hazen")
    sel = finite[(finite >= p50) & (finite <= p100)]
    return float(np.mean(sel)) if len(sel) else float("nan")


def openibis_suppression_simple(eeg: np.ndarray) -> Dict[str, np.ndarray]:
    """Connor 2022 Table 1 simple voltage-threshold suppression (Evidence Level A)."""
    eeg = np.asarray(eeg, dtype=np.float64).reshape(-1)
    n = len(eeg) // 64 - 12
    if n <= 0:
        return {"bsr_map": np.empty(0, dtype=bool), "bsr": np.empty(0, dtype=np.float64)}
    sw = np.lib.stride_tricks.sliding_window_view(eeg, 128)[480 : 480 + n * 64 : 64]
    bsr_map = np.all(np.abs(detrend_linear(sw)) <= 5.0, axis=1)
    cs = np.r_[0, np.cumsum(bsr_map.astype(np.int64))]
    idx = np.arange(n)
    bsr = 100.0 * (cs[idx + 1] - cs[np.maximum(0, idx - 125)]) / np.minimum(idx + 1, 126)
    return {"bsr_map": bsr_map, "bsr": bsr}


def openbsr_suppression(eeg: np.ndarray) -> Dict[str, np.ndarray]:
    """Connor 2025 Table 1 OpenBSR suppression & adaptive 20-min reference (Evidence Level A)."""
    eeg = np.asarray(eeg, dtype=np.float64).reshape(-1)
    n = len(eeg) // 64 - 12
    if n <= 0:
        empty_f = np.empty(0, dtype=np.float64)
        return {
            "bsr_map": np.empty(0, dtype=bool),
            "bsr": empty_f,
            "lo": empty_f,
            "hi": empty_f,
            "hi_clamped": empty_f,
            "ref": empty_f,
            "trend": empty_f,
            "threshold": empty_f,
        }

    x = np.lib.stride_tricks.sliding_window_view(eeg, 128)[480 : 480 + n * 64 : 64].copy()
    for _ in range(3):
        base = x - detrend_linear(x)
        limit = 7.0 * x.std(axis=1, keepdims=True)
        z = np.divide(x - base, limit, out=np.zeros_like(x), where=limit > 0)
        x = base + (1.0 - np.clip(z, -1.0, 1.0) ** 2) ** 2 * (x - base)

    w = np.blackman(128)
    f = np.fft.rfft(detrend_linear(x) * w, axis=1)[:, :64]
    p = 2.0 * (np.abs(f) ** 2) / (128.0 * float(np.sum(w * w)))

    with np.errstate(divide="ignore", invalid="ignore"):
        hi = 10.0 * np.log10(p[:, 31:48].sum(axis=1))
        lo = 10.0 * np.log10(p[:, 1:31].sum(axis=1))
        ref = np.where((lo - hi) > 15.0, np.clip(10.0 * np.log10(p[:, 1:21].sum(axis=1)), 19.0, 23.0), 19.0)

    if n >= 2400:
        # Exact Hazen 95th percentile on 2400-sample window = midpoint of sorted indices 2279 & 2280
        trend = (
            pd.Series(ref)
            .rolling(2400, min_periods=2400)
            .quantile(2279.5 / 2399.0, interpolation="linear")
            .to_numpy(dtype=np.float64)
        )
    else:
        trend = np.empty(n, dtype=np.float64)
    for i in range(min(n, 2399)):
        trend[i] = np.percentile(ref[: i + 1], 95.0, method="hazen")

    hi_clamped = np.maximum(hi, np.interp(trend, [19.0, 23.0], [-16.0, -14.0]))
    threshold = 20.0 * np.log10(5.0) * np.interp(trend, [19.0, 23.0], [-0.3, -0.1])
    bsr_map = (lo + hi_clamped) / 2.0 < threshold
    cs = np.r_[0, np.cumsum(bsr_map.astype(np.int64))]
    idx = np.arange(n)
    bsr = 100.0 * (cs[idx + 1] - cs[np.maximum(0, idx - 125)]) / np.minimum(idx + 1, 126)
    return {
        "bsr_map": bsr_map,
        "bsr": bsr,
        "lo": lo,
        "hi": hi,
        "hi_clamped": hi_clamped,
        "ref": ref,
        "trend": trend,
        "threshold": threshold,
    }


def prepare_channel_base(eeg: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute once-per-channel HP-EEG, FFT, PSD, raw 2s frames, sawtooth, and both BSR engines."""
    eeg = np.asarray(eeg, dtype=np.float64).reshape(-1)
    n = len(eeg) // 64 - 12
    if n <= 0:
        return {"n": np.array(0, dtype=np.int64)}

    sup_simple = openibis_suppression_simple(eeg)
    sup_open = openbsr_suppression(eeg)

    b_hp, a_hp = signal.butter(2, 0.65 / 64.0, "highpass")
    hp = signal.lfilter(b_hp, a_hp, eeg)

    seg = np.lib.stride_tricks.sliding_window_view(hp, 256)[320 : 320 + n * 64 : 64]
    fft_hp, psd_raw = compute_psd_and_fft_2s(seg)

    raw = np.lib.stride_tricks.sliding_window_view(eeg, 256)[320 : 320 + n * 64 : 64]
    saw = np.r_[np.zeros(59), np.arange(1, 6, dtype=np.float64)]
    saw = (saw - saw.mean()) / saw.std(ddof=0)
    filt = np.interp(np.arange(128) * 0.5, [0.0, 3.0, 6.0], [0.0, 0.25, 1.0]) ** 2

    saw_hit = np.zeros(n, dtype=bool)
    eeg_span = eeg[320 : 320 + (n - 1) * 64 + 255]
    n_starts = (n - 1) * 64 + 192
    hit_sample = np.zeros(n_starts, dtype=bool)
    blk = 65536
    for s0 in range(0, n_starts, blk):
        s1 = min(n_starts, s0 + blk)
        sub = eeg_span[s0 : s1 + 63]
        cs1 = np.r_[0.0, np.cumsum(sub)]
        cs2 = np.r_[0.0, np.cumsum(sub * sub)]
        m64 = (cs1[64:] - cs1[:-64]) / 64.0
        v64 = np.maximum((cs2[64:] - cs2[:-64]) / 64.0 - m64 * m64, 0.0)
        aa = (np.correlate(sub, saw, mode="valid") / 64.0) ** 2
        zz = (np.correlate(sub, saw[::-1], mode="valid") / 64.0) ** 2
        hit_sample[s0:s1] = (v64 > 10.0) & (np.maximum(aa, zz) / np.maximum(v64, 1e-30) > 0.63)

    cs_h = np.r_[0, np.cumsum(hit_sample.astype(np.int32))]
    ep_starts = np.arange(n, dtype=np.int64) * 64
    saw_hit = (cs_h[ep_starts + 192] - cs_h[ep_starts]) > 0

    return {
        "n": np.array(n, dtype=np.int64),
        "hp_eeg": hp,
        "seg_hp": seg,
        "raw": raw,
        "fft_hp": fft_hp,
        "psd_raw": psd_raw,
        "saw_hit_all": saw_hit,
        "saw_filt": filt,
        "sup_simple": sup_simple,
        "sup_open": sup_open,
    }


def spectral_components_from_mask(
    psd_raw: np.ndarray,
    saw_hit_all: np.ndarray,
    active_map: np.ndarray,
    filt: np.ndarray,
    strict_matlab_trim: bool = False,
) -> Dict[str, np.ndarray]:
    """Apply BSR exclusion mask + sawtooth attenuation and extract C1, C2, C3 (Level A)."""
    n = len(psd_raw)
    bad = np.convolve(active_map.astype(int), np.ones(4, dtype=int), "full")[:n] > 0
    bad[:3] = True

    psd_pre_saw = psd_raw.copy()
    psd_pre_saw[bad] = np.nan

    psd = psd_pre_saw.copy()
    apply_saw = saw_hit_all & (~bad)
    psd[apply_saw] *= filt

    valid_1d = (~bad).astype(np.int64)
    cs_v = np.r_[0, np.cumsum(valid_1d)]
    idx_v = np.arange(n)
    valid_cnt_30s = cs_v[idx_v + 1] - cs_v[np.maximum(0, idx_v - 59)]

    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        db = 10.0 * np.log10(psd)
        rm = _rolling_mean_2d(db, win=60)

        mid_mat = rm[:, 22:41]
        if strict_matlab_trim:
            mid = np.array([_matlab_prctmean50_100(row) for row in mid_mat], dtype=np.float64)
        else:
            median = np.nanmedian(mid_mat, axis=1)
            upper = np.where(mid_mat >= median[:, None], mid_mat, np.nan)
            mid = np.nanmean(upper, axis=1)

        vhigh = np.sqrt(np.mean(psd[:, 79:94] * psd[:, 80:95], axis=1))
        whole = np.sqrt(np.mean(psd[:, 1:94] * psd[:, 2:95], axis=1))
        ratio = 10.0 * np.log10(vhigh / whole)
        ratio[~np.isfinite(ratio)] = np.nan

        windows = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(59, np.nan), ratio], 60)
        if strict_matlab_trim:
            c2 = np.array([_matlab_trimmean50_row(row) for row in windows], dtype=np.float64)
        else:
            ordered = np.sort(windows, axis=1)
            counts = np.isfinite(ordered).sum(axis=1)
            trim = np.maximum(0, np.ceil(counts * 0.25 - 0.5)).astype(int)
            j = np.arange(60)[None, :]
            keep = (j >= trim[:, None]) & (j < (counts - trim)[:, None])
            c2 = np.where(keep & np.isfinite(ordered), ordered, 0.0).sum(axis=1) / np.maximum(counts - 2 * trim, 1)
            c2[counts == 0] = np.nan

        c1 = np.nanmean(rm[:, 60:95], axis=1) - mid
        c3 = np.nanmean(rm[:, 1:9], axis=1) - mid

    return {
        "bad_mask": bad,
        "apply_saw": apply_saw,
        "valid_psd_cnt_30s": valid_cnt_30s,
        "psd_pre_saw": psd_pre_saw,
        "psd": psd,
        "vhigh_conc": vhigh,
        "whole_conc": whole,
        "mid_band_power": mid,
        "C1": c1,
        "C2": c2,
        "C3": c3,
    }


def openibis_full_trace(
    eeg: np.ndarray,
    suppression_source: str = "paper_simple",
    strict_matlab_trim: bool = True,
) -> Dict[str, np.ndarray]:
    """Run complete OpenIBIS / OpenBSR trace returning every intermediate node for E12 parity."""
    base = prepare_channel_base(eeg)
    n = int(base["n"])
    if n <= 0:
        return {"time": np.empty(0)}

    sup_simple = base["sup_simple"]
    sup_open = base["sup_open"]
    if suppression_source == "paper_simple":
        active_map = sup_simple["bsr_map"]
        active_bsr = sup_simple["bsr"]
    elif suppression_source == "openbsr":
        active_map = sup_open["bsr_map"]
        active_bsr = sup_open["bsr"]
    else:
        raise ValueError(f"Unknown suppression_source={suppression_source!r}")

    spec = spectral_components_from_mask(
        base["psd_raw"],
        base["saw_hit_all"],
        active_map,
        base["saw_filt"],
        strict_matlab_trim=strict_matlab_trim,
    )
    mix = mixer_connor_original(spec["C1"], spec["C2"], spec["C3"], active_bsr)
    epoch_time = (np.arange(n) + 9.5) * 0.5
    return {
        "time": epoch_time,
        "hp_eeg": base["hp_eeg"],
        "simple_bsr_map": sup_simple["bsr_map"],
        "simple_bsr": sup_simple["bsr"],
        "openbsr_map": sup_open["bsr_map"],
        "openbsr": sup_open["bsr"],
        "bad_mask": spec["bad_mask"],
        "saw_hit": spec["apply_saw"],
        "saw_hit_all": base["saw_hit_all"],
        "psd_pre_saw": spec["psd_pre_saw"],
        "psd": spec["psd"],
        "vhigh_conc": spec["vhigh_conc"],
        "whole_conc": spec["whole_conc"],
        "mid_band_power": spec["mid_band_power"],
        "C1": spec["C1"],
        "C2": spec["C2"],
        "C3": spec["C3"],
        **mix,
    }


def blackman_psd_2d_safe(seg: np.ndarray) -> np.ndarray:
    """Wrapper ensuring C-contiguous float64 array before FFT."""
    return blackman_psd_2s(np.ascontiguousarray(seg, dtype=np.float64))
