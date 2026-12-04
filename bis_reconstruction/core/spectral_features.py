"""Dual-channel DSP feature extraction for E13-E18 reconstruction and audits.

Extracts:
- Connor 2022 Paper-BSRmap AND Connor 2025 OpenBSRmap C1/C2/C3 on both EEG1 and EEG2
- OpenBSR internal states (lo, hi, hi_clamped, ref, trend, threshold, valid_psd_cnt_30s)
- Shadow Lee 2019 / Rampil 1998 subparameters (SEF95 0.5-30/47 Hz, RBR, TOTPOW,
  direct complex Bispectrum SynchFastSlow vs phase-discarded magnitude control)
- Pure-DSP deterministic physical signal quality metrics and dual-channel consistency
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np

from .connor_reference import (
    _rolling_mean_2d,
    detrend_linear,
    prepare_channel_base,
    spectral_components_from_mask,
)
from .ingest_timebase import ContiguousDualSegment

SCHEMA_VERSION = "vista_reconstruct_v1_cols74"

FEATURE_COLS: Tuple[str, ...] = (
    # Group A: Monitor ground truth & exact timebase offsets (0..8)
    "bis",
    "bis_nearest",
    "dt_bis_asof",
    "dev_sqi",
    "dev_sr",
    "dev_sr_nearest",
    "dev_emg",
    "dev_sef",
    "dev_totpow",
    # Group B: Ch1 Connor dual-mask + OpenBSR internals (9..23)
    "c1_p_ch1",
    "c2_p_ch1",
    "c3_p_ch1",
    "c1_ob_ch1",
    "c2_ob_ch1",
    "c3_ob_ch1",
    "simple_bsr_ch1",
    "openbsr_ch1",
    "ob_lo_ch1",
    "ob_hi_ch1",
    "ob_hi_clamped_ch1",
    "ob_ref_ch1",
    "ob_trend_ch1",
    "ob_threshold_ch1",
    "valid_psd_cnt_ob_ch1",
    # Group C: Ch2 Connor dual-mask + OpenBSR summary (24..33)
    "c1_p_ch2",
    "c2_p_ch2",
    "c3_p_ch2",
    "c1_ob_ch2",
    "c2_ob_ch2",
    "c3_ob_ch2",
    "simple_bsr_ch2",
    "openbsr_ch2",
    "ob_trend_ch2",
    "valid_psd_cnt_ob_ch2",
    # Group D: E16 Shadow Lee 2019 / Rampil subparameters (34..43)
    "sef95_30_inst_ch1",
    "sef95_30_30s_ch1",
    "sef95_47_30s_ch1",
    "rbr_30s_ch1",
    "sfs_c_f1_ch1",
    "sfs_abs_f1_ch1",
    "sfs_c_sum_ch1",
    "sfs_abs_sum_ch1",
    "totpow_05_47_db_ch1",
    "sef95_30_30s_ch2",
    # Group E1: Ch1 physical signal quality metrics (44..55)
    "std_2s_ch1",
    "ptp_2s_ch1",
    "raw_dc_abs_ch1",
    "absdiff_p99_ch1",
    "repeat_frac_ch1",
    "kurtosis_ch1",
    "hf_47_63_frac_ch1",
    "line50_60_frac_ch1",
    "lf_05_3_frac_ch1",
    "spec_ent_05_47_ch1",
    "pow_30_47_db_ch1",
    "pow_47_63_db_ch1",
    # Group E2: Ch2 physical signal quality metrics (56..67)
    "std_2s_ch2",
    "ptp_2s_ch2",
    "raw_dc_abs_ch2",
    "absdiff_p99_ch2",
    "repeat_frac_ch2",
    "kurtosis_ch2",
    "hf_47_63_frac_ch2",
    "line50_60_frac_ch2",
    "lf_05_3_frac_ch2",
    "spec_ent_05_47_ch2",
    "pow_30_47_db_ch2",
    "pow_47_63_db_ch2",
    # Group E3: Dual-channel consistency & Ch1 classical EEG bands (68..73)
    "ch1_ch2_corr_2s",
    "ch1_ch2_totpow_diff_db",
    "band_05_4_db_ch1",
    "band_4_8_db_ch1",
    "band_8_13_db_ch1",
    "band_13_30_db_ch1",
)

COL_IDX: Dict[str, int] = {name: i for i, name in enumerate(FEATURE_COLS)}

FLAG_BITS: Dict[str, int] = {
    "bad_p_ch1": 0,
    "bad_ob_ch1": 1,
    "bad_p_ch2": 2,
    "bad_ob_ch2": 3,
    "simple_bsr_map_ch1": 4,
    "openbsr_map_ch1": 5,
    "simple_bsr_map_ch2": 6,
    "openbsr_map_ch2": 7,
    "saw_hit_ch1": 8,
    "saw_hit_ch2": 9,
    "micro_gap_in_30s": 10,
    "psd_zero_ob_ch1": 11,
    "psd_zero_ob_ch2": 12,
}


def _build_bispectrum_domain() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build non-redundant principal-domain bifrequency pairs (0.5<=f2<=f1, f1+f2<=47 Hz)."""
    k1_list: List[int] = []
    k2_list: List[int] = []
    for k1 in range(1, 95):
        max_k2 = min(k1, 94 - k1)
        for k2 in range(1, max_k2 + 1):
            k1_list.append(k1)
            k2_list.append(k2)
    k1_arr = np.asarray(k1_list, dtype=np.int64)
    k2_arr = np.asarray(k2_list, dtype=np.int64)
    k3_arr = k1_arr + k2_arr
    # Two published definitions of fast numerator in 40-47 Hz inside principal domain:
    mask_f1 = k1_arr >= 80       # f1 in [40, 47], f2 in [0.5, 47-f1]
    mask_sum = k3_arr >= 80      # f1 + f2 in [40, 47]
    return k1_arr, k2_arr, k3_arr, mask_f1, mask_sum


_BISP_K1, _BISP_K2, _BISP_K3, _BISP_MASK_F1, _BISP_MASK_SUM = _build_bispectrum_domain()


def compute_rolling_psd_linear(psd_masked: np.ndarray, win: int = 60) -> np.ndarray:
    """Trailing ``win``-epoch arithmetic mean of linear PSD, ignoring suppressed NaN rows."""
    return _rolling_mean_2d(psd_masked, win=win)


def compute_sef95(psd: np.ndarray, k_lo: int, k_hi: int, df: float = 0.5) -> np.ndarray:
    """Compute 95% Spectral Edge Frequency in Hz via sub-bin cumulative power interpolation."""
    sub = psd[:, k_lo : k_hi + 1]
    n, m = sub.shape
    out = np.full(n, np.nan, dtype=np.float64)
    if m == 0 or n == 0:
        return out
    cs = np.cumsum(sub, axis=1)
    tot = cs[:, -1]
    valid = np.isfinite(tot) & (tot > 1e-20)
    if not np.any(valid):
        return out
    cs_v = cs[valid]
    thresh = 0.95 * tot[valid]
    j = np.argmax(cs_v >= thresh[:, None], axis=1)
    rows = np.arange(len(j))
    hi_c = cs_v[rows, j]
    lo_c = np.where(j > 0, cs_v[rows, np.maximum(j - 1, 0)], 0.0)
    denom = np.maximum(hi_c - lo_c, 1e-30)
    frac = np.clip((thresh - lo_c) / denom, 0.0, 1.0)
    f_prev = np.where(j > 0, (k_lo + j - 1) * df, (k_lo - 1) * df)
    out[valid] = np.maximum(k_lo * df, f_prev + frac * df)
    return out


def compute_direct_bispectrum_sfs(
    fft_hp: np.ndarray,
    bad_mask: np.ndarray,
    apply_saw: np.ndarray,
    saw_filt: np.ndarray,
    win: int = 60,
    chunk_size: int = 128,
) -> Dict[str, np.ndarray]:
    """Compute rolling 30s complex Bispectrum SynchFastSlow and exact |X| control."""
    n = len(fft_hp)
    nan_out = lambda: np.full(n, np.nan, dtype=np.float64)
    out = {
        "sfs_c_f1": nan_out(),
        "sfs_abs_f1": nan_out(),
        "sfs_c_sum": nan_out(),
        "sfs_abs_sum": nan_out(),
    }
    if n == 0:
        return out

    f_eff = fft_hp[:, :95].astype(np.complex64, copy=True)
    if np.any(apply_saw):
        f_eff[apply_saw] *= np.sqrt(saw_filt[:95]).astype(np.float32)
    f_eff[bad_mask] = 0.0
    fa = np.abs(f_eff)

    k1, k2, k3 = _BISP_K1, _BISP_K2, _BISP_K3
    m_f1, m_sum = _BISP_MASK_F1, _BISP_MASK_SUM
    n_pairs = len(k1)

    valid_1d = (~bad_mask).astype(np.int64)
    cs_v = np.r_[0, np.cumsum(valid_1d)]
    idx_v = np.arange(n)
    valid_cnt = cs_v[idx_v + 1] - cs_v[np.maximum(0, idx_v - (win - 1))]

    den_c = np.zeros(n, dtype=np.float64)
    num_c_f1 = np.zeros(n, dtype=np.float64)
    num_c_sum = np.zeros(n, dtype=np.float64)
    den_a = np.zeros(n, dtype=np.float64)
    num_a_f1 = np.zeros(n, dtype=np.float64)
    num_a_sum = np.zeros(n, dtype=np.float64)

    # Accumulate by bifrequency-pair blocks cleanly (zero temporal chunk stitching needed)
    for p0 in range(0, n_pairs, chunk_size):
        p1 = min(n_pairs, p0 + chunk_size)
        kk1, kk2, kk3 = k1[p0:p1], k2[p0:p1], k3[p0:p1]
        tc = f_eff[:, kk1] * f_eff[:, kk2] * np.conj(f_eff[:, kk3])
        ta = fa[:, kk1] * fa[:, kk2] * fa[:, kk3]

        cs_c = np.cumsum(tc, axis=0, dtype=np.complex128)
        win_c = cs_c.copy()
        if n > win:
            win_c[win:] -= cs_c[:-win]

        cs_a = np.cumsum(ta, axis=0, dtype=np.float64)
        win_a = cs_a.copy()
        if n > win:
            win_a[win:] -= cs_a[:-win]

        mag_c = np.abs(win_c)
        den_c += mag_c.sum(axis=1)
        den_a += win_a.sum(axis=1)
        mf1_b = m_f1[p0:p1]
        ms_b = m_sum[p0:p1]
        if np.any(mf1_b):
            num_c_f1 += mag_c[:, mf1_b].sum(axis=1)
            num_a_f1 += win_a[:, mf1_b].sum(axis=1)
        if np.any(ms_b):
            num_c_sum += mag_c[:, ms_b].sum(axis=1)
            num_a_sum += win_a[:, ms_b].sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        v_ok = (valid_cnt > 0) & (den_c > 1e-30) & (den_a > 1e-30)
        out["sfs_c_f1"] = np.where(v_ok, np.log10(np.maximum(num_c_f1, 1e-30) / np.maximum(den_c, 1e-30)), np.nan)
        out["sfs_abs_f1"] = np.where(v_ok, np.log10(np.maximum(num_a_f1, 1e-30) / np.maximum(den_a, 1e-30)), np.nan)
        out["sfs_c_sum"] = np.where(v_ok, np.log10(np.maximum(num_c_sum, 1e-30) / np.maximum(den_c, 1e-30)), np.nan)
        out["sfs_abs_sum"] = np.where(v_ok, np.log10(np.maximum(num_a_sum, 1e-30) / np.maximum(den_a, 1e-30)), np.nan)
    return out


def compute_channel_quality_metrics(raw_2s: np.ndarray, psd_hp_raw: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute pure-DSP physical signal quality indicators per 2s frame for one EEG channel."""
    n = len(raw_2s)
    w = np.blackman(256)
    raw_det = detrend_linear(np.ascontiguousarray(raw_2s, dtype=np.float64))
    f_raw = np.fft.rfft(raw_det * w, axis=1)[:, :128]
    denom_w = 256.0 * float(np.sum(w * w))
    psd_unhp = 2.0 * (f_raw.real * f_raw.real + f_raw.imag * f_raw.imag) / denom_w

    diffs = np.diff(raw_2s, axis=1)
    m2 = np.mean(raw_det * raw_det, axis=1)
    m4 = np.mean((raw_det * raw_det) ** 2, axis=1)
    kurt = np.where(m2 > 1e-18, np.clip(m4 / np.maximum(m2 * m2, 1e-36), 0.0, 100.0), 0.0)

    tot_128 = np.maximum(psd_hp_raw[:, 1:128].sum(axis=1), 1e-30)
    tot_95 = np.maximum(psd_hp_raw[:, 1:95].sum(axis=1), 1e-30)
    tot_unhp_95 = np.maximum(psd_unhp[:, 1:95].sum(axis=1), 1e-30)

    p50 = psd_hp_raw[:, 99:102].sum(axis=1)
    p60 = psd_hp_raw[:, 119:122].sum(axis=1)

    q = psd_hp_raw[:, 1:95] / tot_95[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        spec_ent = -np.nansum(np.where(q > 1e-30, q * np.log(q), 0.0), axis=1) / np.log(94.0)
        pow_30_47 = 10.0 * np.log10(np.maximum(psd_hp_raw[:, 60:95].sum(axis=1), 1e-18))
        pow_47_63 = 10.0 * np.log10(np.maximum(psd_hp_raw[:, 95:128].sum(axis=1), 1e-18))

    return {
        "std_2s": np.sqrt(m2),
        "ptp_2s": np.ptp(raw_2s, axis=1),
        "raw_dc_abs": np.abs(np.mean(raw_2s, axis=1)),
        "absdiff_p99": np.percentile(np.abs(diffs), 99.0, axis=1),
        "repeat_frac": np.mean(diffs == 0.0, axis=1),
        "kurtosis": kurt,
        "hf_47_63_frac": psd_hp_raw[:, 95:128].sum(axis=1) / tot_128,
        "line50_60_frac": np.maximum(p50, p60) / tot_128,
        "lf_05_3_frac": psd_unhp[:, 1:7].sum(axis=1) / tot_unhp_95,
        "spec_ent_05_47": np.clip(spec_ent, 0.0, 1.0),
        "pow_30_47_db": pow_30_47,
        "pow_47_63_db": pow_47_63,
    }


def compute_dual_channel_cross_metrics(
    seg_hp_1: np.ndarray,
    seg_hp_2: np.ndarray,
    psd_raw_1: np.ndarray,
    psd_raw_2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute instantaneous 2s HP-EEG Pearson correlation and |log10 totpow diff| in dB."""
    x1 = seg_hp_1 - np.mean(seg_hp_1, axis=1, keepdims=True)
    x2 = seg_hp_2 - np.mean(seg_hp_2, axis=1, keepdims=True)
    v1 = np.sum(x1 * x1, axis=1)
    v2 = np.sum(x2 * x2, axis=1)
    denom = np.sqrt(np.maximum(v1 * v2, 0.0))
    corr = np.where(denom > 1e-18, np.sum(x1 * x2, axis=1) / np.maximum(denom, 1e-30), 0.0)
    corr = np.clip(corr, -1.0, 1.0)
    p1 = 10.0 * np.log10(np.maximum(psd_raw_1[:, 1:95].sum(axis=1), 1e-18))
    p2 = 10.0 * np.log10(np.maximum(psd_raw_2[:, 1:95].sum(axis=1), 1e-18))
    return corr, np.abs(p1 - p2)


def extract_segment_features(
    seg: ContiguousDualSegment,
    targets: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract full 74-column float32 matrix and uint32 flags for one dual-EEG segment."""
    base1 = prepare_channel_base(seg.eeg1)
    base2 = prepare_channel_base(seg.eeg2)
    n = int(base1["n"])
    assert n == seg.n_epochs and int(base2["n"]) == n, "Dual segment length mismatch"

    spec1_p = spectral_components_from_mask(
        base1["psd_raw"], base1["saw_hit_all"], base1["sup_simple"]["bsr_map"], base1["saw_filt"], strict_matlab_trim=False
    )
    spec1_ob = spectral_components_from_mask(
        base1["psd_raw"], base1["saw_hit_all"], base1["sup_open"]["bsr_map"], base1["saw_filt"], strict_matlab_trim=False
    )
    spec2_p = spectral_components_from_mask(
        base2["psd_raw"], base2["saw_hit_all"], base2["sup_simple"]["bsr_map"], base2["saw_filt"], strict_matlab_trim=False
    )
    spec2_ob = spectral_components_from_mask(
        base2["psd_raw"], base2["saw_hit_all"], base2["sup_open"]["bsr_map"], base2["saw_filt"], strict_matlab_trim=False
    )

    psd1_30s = compute_rolling_psd_linear(spec1_ob["psd"], win=60)
    psd2_30s = compute_rolling_psd_linear(spec2_ob["psd"], win=60)

    bisp1 = compute_direct_bispectrum_sfs(
        base1["fft_hp"], spec1_ob["bad_mask"], spec1_ob["apply_saw"], base1["saw_filt"], win=60
    )
    q1 = compute_channel_quality_metrics(base1["raw"], base1["psd_raw"])
    q2 = compute_channel_quality_metrics(base2["raw"], base2["psd_raw"])
    ch_corr, ch_pow_diff = compute_dual_channel_cross_metrics(
        base1["seg_hp"], base2["seg_hp"], base1["psd_raw"], base2["psd_raw"]
    )

    x = np.full((n, len(FEATURE_COLS)), np.nan, dtype=np.float32)

    def _put(name: str, val: np.ndarray) -> None:
        x[:, COL_IDX[name]] = np.asarray(val, dtype=np.float32)

    # Group A
    for k in ("bis", "bis_nearest", "dt_bis_asof", "dev_sqi", "dev_sr", "dev_sr_nearest", "dev_emg", "dev_sef", "dev_totpow"):
        _put(k, targets[k])

    # Group B: Ch1
    _put("c1_p_ch1", spec1_p["C1"])
    _put("c2_p_ch1", spec1_p["C2"])
    _put("c3_p_ch1", spec1_p["C3"])
    _put("c1_ob_ch1", spec1_ob["C1"])
    _put("c2_ob_ch1", spec1_ob["C2"])
    _put("c3_ob_ch1", spec1_ob["C3"])
    _put("simple_bsr_ch1", base1["sup_simple"]["bsr"])
    _put("openbsr_ch1", base1["sup_open"]["bsr"])
    _put("ob_lo_ch1", base1["sup_open"]["lo"])
    _put("ob_hi_ch1", base1["sup_open"]["hi"])
    _put("ob_hi_clamped_ch1", base1["sup_open"]["hi_clamped"])
    _put("ob_ref_ch1", base1["sup_open"]["ref"])
    _put("ob_trend_ch1", base1["sup_open"]["trend"])
    _put("ob_threshold_ch1", base1["sup_open"]["threshold"])
    _put("valid_psd_cnt_ob_ch1", spec1_ob["valid_psd_cnt_30s"])

    # Group C: Ch2
    _put("c1_p_ch2", spec2_p["C1"])
    _put("c2_p_ch2", spec2_p["C2"])
    _put("c3_p_ch2", spec2_p["C3"])
    _put("c1_ob_ch2", spec2_ob["C1"])
    _put("c2_ob_ch2", spec2_ob["C2"])
    _put("c3_ob_ch2", spec2_ob["C3"])
    _put("simple_bsr_ch2", base2["sup_simple"]["bsr"])
    _put("openbsr_ch2", base2["sup_open"]["bsr"])
    _put("ob_trend_ch2", base2["sup_open"]["trend"])
    _put("valid_psd_cnt_ob_ch2", spec2_ob["valid_psd_cnt_30s"])

    # Group D: E16 shadow Lee / Rampil features
    _put("sef95_30_inst_ch1", compute_sef95(spec1_ob["psd"], 1, 60))
    _put("sef95_30_30s_ch1", compute_sef95(psd1_30s, 1, 60))
    _put("sef95_47_30s_ch1", compute_sef95(psd1_30s, 1, 94))
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        rbr = np.log10(np.nanmean(psd1_30s[:, 60:95], axis=1) / np.nanmean(psd1_30s[:, 22:41], axis=1))
        rbr[~np.isfinite(rbr)] = np.nan
        _put("rbr_30s_ch1", rbr)
        _put("totpow_05_47_db_ch1", 10.0 * np.log10(psd1_30s[:, 1:95].sum(axis=1)))
        _put("band_05_4_db_ch1", 10.0 * np.log10(psd1_30s[:, 1:9].sum(axis=1)))
        _put("band_4_8_db_ch1", 10.0 * np.log10(psd1_30s[:, 9:17].sum(axis=1)))
        _put("band_8_13_db_ch1", 10.0 * np.log10(psd1_30s[:, 17:27].sum(axis=1)))
        _put("band_13_30_db_ch1", 10.0 * np.log10(psd1_30s[:, 27:61].sum(axis=1)))
    _put("sfs_c_f1_ch1", bisp1["sfs_c_f1"])
    _put("sfs_abs_f1_ch1", bisp1["sfs_abs_f1"])
    _put("sfs_c_sum_ch1", bisp1["sfs_c_sum"])
    _put("sfs_abs_sum_ch1", bisp1["sfs_abs_sum"])
    _put("sef95_30_30s_ch2", compute_sef95(psd2_30s, 1, 60))

    # Group E: Quality features
    for k, v in q1.items():
        _put(f"{k}_ch1", v)
    for k, v in q2.items():
        _put(f"{k}_ch2", v)
    _put("ch1_ch2_corr_2s", ch_corr)
    _put("ch1_ch2_totpow_diff_db", ch_pow_diff)

    # Bit-packed boolean flags
    flags = np.zeros(n, dtype=np.uint32)
    flag_map = {
        "bad_p_ch1": spec1_p["bad_mask"],
        "bad_ob_ch1": spec1_ob["bad_mask"],
        "bad_p_ch2": spec2_p["bad_mask"],
        "bad_ob_ch2": spec2_ob["bad_mask"],
        "simple_bsr_map_ch1": base1["sup_simple"]["bsr_map"],
        "openbsr_map_ch1": base1["sup_open"]["bsr_map"],
        "simple_bsr_map_ch2": base2["sup_simple"]["bsr_map"],
        "openbsr_map_ch2": base2["sup_open"]["bsr_map"],
        "saw_hit_ch1": base1["saw_hit_all"],
        "saw_hit_ch2": base2["saw_hit_all"],
        "micro_gap_in_30s": seg.micro_gap_in_30s,
        "psd_zero_ob_ch1": spec1_ob["valid_psd_cnt_30s"] == 0,
        "psd_zero_ob_ch2": spec2_ob["valid_psd_cnt_30s"] == 0,
    }
    for name, mask in flag_map.items():
        flags |= (mask.astype(np.uint32) << FLAG_BITS[name])

    return x, flags
