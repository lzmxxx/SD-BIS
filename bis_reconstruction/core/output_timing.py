"""E15 Causal Output Smoothing & Display Timing Alignment Utilities.

All temporal filters operate strictly inside contiguous (caseid, seg) boundaries
and use purely causal history (unless explicitly running diagnostic lag sweep).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import signal

from .openbsr import compute_segment_boundaries


def causal_sma(
    y: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    win_epochs: int,
    min_periods: int = 1,
) -> np.ndarray:
    """Strictly causal trailing simple moving average over finite samples inside each segment."""
    if win_epochs <= 1:
        return y.astype(np.float64, copy=True)
    starts, ends = compute_segment_boundaries(caseid, seg)
    out = np.full(len(y), np.nan, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    for s, e in zip(starts, ends):
        sub = y64[s:e]
        fin = np.isfinite(sub)
        vals = np.where(fin, sub, 0.0)
        cs_v = np.r_[0.0, np.cumsum(vals, dtype=np.float64)]
        cs_c = np.r_[0, np.cumsum(fin.astype(np.int64))]
        idx = np.arange(e - s)
        lo = np.maximum(0, idx - (win_epochs - 1))
        cnt = cs_c[idx + 1] - cs_c[lo]
        tot = cs_v[idx + 1] - cs_v[lo]
        res = np.full(e - s, np.nan, dtype=np.float64)
        ok = cnt >= min_periods
        res[ok] = tot[ok] / cnt[ok]
        # Preserve NaN when current sample itself is invalid if strict causal output
        res[~fin] = np.nan
        out[s:e] = res
    return out


def causal_ema(
    y: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    tau_sec: float,
    dt_sec: float = 0.5,
) -> np.ndarray:
    """Strictly causal discrete exponential filter: alpha = 1 - exp(-dt / tau)."""
    if tau_sec <= 0.0:
        return y.astype(np.float64, copy=True)
    alpha = 1.0 - float(np.exp(-dt_sec / tau_sec))
    b = np.array([alpha], dtype=np.float64)
    a = np.array([1.0, -(1.0 - alpha)], dtype=np.float64)

    starts, ends = compute_segment_boundaries(caseid, seg)
    y64 = np.asarray(y, dtype=np.float64)
    out = np.full(len(y64), np.nan, dtype=np.float64)

    for s, e in zip(starts, ends):
        sub = y64[s:e]
        fin = np.isfinite(sub)
        if np.all(fin):
            zi = np.array([sub[0] * (1.0 - alpha)], dtype=np.float64)
            out[s:e], _ = signal.lfilter(b, a, sub, zi=zi)
        else:
            edges = np.diff(np.r_[False, fin, False].astype(int))
            for fs, fe in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                run = sub[fs:fe]
                zi = np.array([run[0] * (1.0 - alpha)], dtype=np.float64)
                out[s + fs : s + fe], _ = signal.lfilter(b, a, run, zi=zi)
    return out


def causal_shift_epochs(
    y: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    shift_epochs: int,
    allow_noncausal_diagnostic: bool = False,
) -> np.ndarray:
    """Shift signal inside each segment boundary.

    ``shift_epochs >= 0`` delays signal causally (out[t] = y[t - shift]).
    Negative shifts require explicit ``allow_noncausal_diagnostic=True`` for lag audits only.
    """
    if shift_epochs < 0 and not allow_noncausal_diagnostic:
        raise ValueError("Negative shift_epochs is non-causal and forbidden in prediction pipelines.")
    if shift_epochs == 0:
        return y.astype(np.float64, copy=True)

    starts, ends = compute_segment_boundaries(caseid, seg)
    y64 = np.asarray(y, dtype=np.float64)
    out = np.full(len(y64), np.nan, dtype=np.float64)
    for s, e in zip(starts, ends):
        m = e - s
        if shift_epochs > 0:
            if m > shift_epochs:
                out[s + shift_epochs : e] = y64[s : e - shift_epochs]
        else:
            k = -shift_epochs
            if m > k:
                out[s : e - k] = y64[s + k : e]
    return out


def causal_rate_limited(
    y: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    max_step_per_epoch: float,
) -> np.ndarray:
    """Apply bounded causal slew-rate limiter (units/epoch) inside each contiguous segment."""
    if max_step_per_epoch <= 0 or not np.isfinite(max_step_per_epoch):
        return y.astype(np.float64, copy=True)
    starts, ends = compute_segment_boundaries(caseid, seg)
    out = np.asarray(y, dtype=np.float64).copy()
    step = float(max_step_per_epoch)
    for s, e in zip(starts, ends):
        sub = out[s:e]
        prev = np.nan
        for i in range(len(sub)):
            v = sub[i]
            if not np.isfinite(v):
                prev = np.nan
                continue
            if not np.isfinite(prev):
                prev = v
            else:
                dv = v - prev
                if dv > step:
                    v = prev + step
                elif dv < -step:
                    v = prev - step
                sub[i] = v
                prev = v
    return out
