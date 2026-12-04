"""Unified evaluation metrics, stratification, coverage audit, and subject Bootstrap."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def compute_basic_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    """Pooled regression & agreement metrics on already-masked finite vectors."""
    n = len(y_pred)
    if n == 0:
        return {
            "n": 0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "bias": float("nan"),
            "pearson": float("nan"),
            "ccc": float("nan"),
            "within5": float("nan"),
            "within10": float("nan"),
            "pred_mean": float("nan"),
            "true_mean": float("nan"),
        }
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    bias = float(np.mean(err))
    within5 = float(np.mean(np.abs(err) <= 5.0))
    within10 = float(np.mean(np.abs(err) <= 10.0))

    if n < 2:
        r = float("nan")
        ccc = float("nan")
    else:
        mp = float(np.mean(y_pred))
        mt = float(np.mean(y_true))
        dp = y_pred - mp
        dt = y_true - mt
        vp = float(np.mean(dp * dp))
        vt = float(np.mean(dt * dt))
        cov = float(np.mean(dp * dt))
        denom_r = np.sqrt(vp * vt)
        r = float(cov / denom_r) if denom_r > 1e-12 else float("nan")
        denom_c = vp + vt + (mp - mt) ** 2
        ccc = float(2.0 * cov / denom_c) if denom_c > 1e-12 else float("nan")

    return {
        "n": int(n),
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "pearson": r,
        "ccc": ccc,
        "within5": within5,
        "within10": within10,
        "pred_mean": float(np.mean(y_pred)),
        "true_mean": float(np.mean(y_true)),
    }


def compute_coverage_and_max_gap(
    mask_eval: np.ndarray,
    mask_universe: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    step_sec: float = 0.5,
) -> Dict[str, float]:
    """Compute overall mask coverage and longest continuous invalid stretch in seconds."""
    n_u = int(np.sum(mask_universe))
    n_e = int(np.sum(mask_eval))
    cov = float(n_e / n_u) if n_u > 0 else float("nan")

    # Longest run of invalid points within any contiguous segment inside universe
    idx_u = np.flatnonzero(mask_universe)
    if len(idx_u) == 0:
        return {"coverage": cov, "max_invalid_gap_s": float("nan"), "p95_case_max_gap_s": float("nan")}

    invalid = ~mask_eval[idx_u]
    c_u = caseid[idx_u]
    s_u = seg[idx_u]
    same_seg = np.r_[False, (c_u[1:] == c_u[:-1]) & (s_u[1:] == s_u[:-1])]

    if not np.any(invalid):
        return {"coverage": cov, "max_invalid_gap_s": 0.0, "median_case_max_gap_s": 0.0, "p95_case_max_gap_s": 0.0}

    starts = invalid & (~same_seg | np.r_[True, ~invalid[:-1]])
    run_id = np.cumsum(starts) - 1
    counts = np.bincount(run_id[invalid])
    run_case = c_u[np.flatnonzero(starts)]

    max_run = int(counts.max()) if len(counts) else 0
    uniq_c = np.unique(c_u)
    case_max = np.zeros(len(uniq_c), dtype=np.float64)
    np.maximum.at(case_max, np.searchsorted(uniq_c, run_case), counts)
    vals = case_max * step_sec
    return {
        "coverage": cov,
        "max_invalid_gap_s": float(max_run * step_sec),
        "median_case_max_gap_s": float(np.median(vals)) if len(vals) else float("nan"),
        "p95_case_max_gap_s": float(np.percentile(vals, 95)) if len(vals) else float("nan"),
    }


def compute_per_case_summary(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    subject_idx: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, object]:
    """Vectorized per-subject MAE, RMSE, Bias, Pearson r, CCC distribution summaries."""
    yp = y_pred[mask]
    yt = y_true[mask]
    s_raw = subject_idx[mask]
    uniq, inv = np.unique(s_raw, return_inverse=True)
    n_sub = len(uniq)
    if n_sub == 0:
        return {"n_subjects": 0}

    n_i = np.bincount(inv, minlength=n_sub).astype(np.float64)
    err = yp - yt
    sum_ae = np.bincount(inv, weights=np.abs(err), minlength=n_sub)
    sum_se = np.bincount(inv, weights=err * err, minlength=n_sub)
    sum_e = np.bincount(inv, weights=err, minlength=n_sub)
    sum_p = np.bincount(inv, weights=yp, minlength=n_sub)
    sum_t = np.bincount(inv, weights=yt, minlength=n_sub)
    sum_p2 = np.bincount(inv, weights=yp * yp, minlength=n_sub)
    sum_t2 = np.bincount(inv, weights=yt * yt, minlength=n_sub)
    sum_pt = np.bincount(inv, weights=yp * yt, minlength=n_sub)

    maes = sum_ae / n_i
    rmses = np.sqrt(sum_se / n_i)
    biases = sum_e / n_i
    mp = sum_p / n_i
    mt = sum_t / n_i
    vp = np.maximum(sum_p2 / n_i - mp * mp, 0.0)
    vt = np.maximum(sum_t2 / n_i - mt * mt, 0.0)
    cov = sum_pt / n_i - mp * mt
    denom_r = np.sqrt(vp * vt)
    rs = np.where((n_i >= 2) & (denom_r > 1e-12), cov / np.maximum(denom_r, 1e-18), np.nan)
    denom_c = vp + vt + (mp - mt) ** 2
    cccs = np.where((n_i >= 2) & (denom_c > 1e-12), 2.0 * cov / np.maximum(denom_c, 1e-18), np.nan)

    return {
        "n_subjects": int(n_sub),
        "mae_case_mean": float(np.nanmean(maes)),
        "mae_case_median": float(np.nanmedian(maes)),
        "mae_case_iqr": [float(np.nanpercentile(maes, 25)), float(np.nanpercentile(maes, 75))],
        "rmse_case_mean": float(np.nanmean(rmses)),
        "bias_case_mean": float(np.nanmean(biases)),
        "bias_case_median": float(np.nanmedian(biases)),
        "r_case_median": float(np.nanmedian(rs)),
        "r_case_mean": float(np.nanmean(rs)),
        "ccc_case_median": float(np.nanmedian(cccs)),
        "per_subject_arrays": {
            "subject_idx": uniq,
            "n": n_i.astype(np.int64),
            "mae": maes,
            "rmse": rmses,
            "bias": biases,
            "r": rs,
            "ccc": cccs,
        },
    }


def subject_bootstrap_delta(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    y_true: np.ndarray,
    subjectid: np.ndarray,
    mask: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261113,
) -> Dict[str, object]:
    """Paired 2000-resample subject-clustered Bootstrap comparing B minus A.

    Also computes cluster-weighted pooled ΔMAE, ΔRMSE, and Δr on every resample,
    plus patient-level improvement fraction.
    """
    ypa = pred_a[mask]
    ypb = pred_b[mask]
    yt = y_true[mask]
    sids = subjectid[mask]

    uniq, inv = np.unique(sids, return_inverse=True)
    n_sub = len(uniq)
    if n_sub == 0:
        return {"n_subjects": 0}

    ea = np.abs(ypa - yt)
    eb = np.abs(ypb - yt)
    sqa = (ypa - yt) ** 2
    sqb = (ypb - yt) ** 2

    # Sufficient statistics per subject for exact fast O(n_boot * n_sub) pooled metrics!
    n_i = np.bincount(inv).astype(np.float64)
    sum_ea = np.bincount(inv, weights=ea)
    sum_eb = np.bincount(inv, weights=eb)
    sum_sqa = np.bincount(inv, weights=sqa)
    sum_sqb = np.bincount(inv, weights=sqb)
    sum_pa = np.bincount(inv, weights=ypa)
    sum_pb = np.bincount(inv, weights=ypb)
    sum_t = np.bincount(inv, weights=yt)
    sum_pa2 = np.bincount(inv, weights=ypa * ypa)
    sum_pb2 = np.bincount(inv, weights=ypb * ypb)
    sum_t2 = np.bincount(inv, weights=yt * yt)
    sum_pat = np.bincount(inv, weights=ypa * yt)
    sum_pbt = np.bincount(inv, weights=ypb * yt)

    mae_sub_a = sum_ea / n_i
    mae_sub_b = sum_eb / n_i
    d_sub_mae = mae_sub_b - mae_sub_a
    pct_improved = float(np.mean(d_sub_mae < 0.0) * 100.0)

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_sub, size=(n_boot, n_sub))

    N = n_i[idx_mat].sum(axis=1)
    boot_d_mae = (sum_eb[idx_mat].sum(axis=1) - sum_ea[idx_mat].sum(axis=1)) / N
    rmse_b = np.sqrt(sum_sqb[idx_mat].sum(axis=1) / N)
    rmse_a = np.sqrt(sum_sqa[idx_mat].sum(axis=1) / N)
    boot_d_rmse = rmse_b - rmse_a

    # Pooled Pearson r helper passing explicit sample denominator
    def _pool_r(s_p, s_p2, s_pt, s_t, s_t2, n_denom):
        mp = s_p / n_denom
        mt = s_t / n_denom
        vp = np.maximum(s_p2 / n_denom - mp * mp, 1e-18)
        vt = np.maximum(s_t2 / n_denom - mt * mt, 1e-18)
        cov = s_pt / n_denom - mp * mt
        return cov / np.sqrt(vp * vt)

    r_b = _pool_r(
        sum_pb[idx_mat].sum(axis=1),
        sum_pb2[idx_mat].sum(axis=1),
        sum_pbt[idx_mat].sum(axis=1),
        sum_t[idx_mat].sum(axis=1),
        sum_t2[idx_mat].sum(axis=1),
        N,
    )
    r_a = _pool_r(
        sum_pa[idx_mat].sum(axis=1),
        sum_pa2[idx_mat].sum(axis=1),
        sum_pat[idx_mat].sum(axis=1),
        sum_t[idx_mat].sum(axis=1),
        sum_t2[idx_mat].sum(axis=1),
        N,
    )
    boot_d_r = r_b - r_a

    # Also case-equal-weight mean ΔMAE across subjects
    boot_case_d_mae = np.mean(d_sub_mae[idx_mat], axis=1)
    n_tot = float(n_i.sum())

    return {
        "n_subjects": int(n_sub),
        "pct_subjects_mae_improved": pct_improved,
        "median_subject_delta_mae": float(np.median(d_sub_mae)),
        "mean_subject_delta_mae": float(np.mean(d_sub_mae)),
        "case_weighted_delta_mae_ci95": [float(np.percentile(boot_case_d_mae, 2.5)), float(np.percentile(boot_case_d_mae, 97.5))],
        "pooled_delta_mae": float((sum_eb.sum() - sum_ea.sum()) / n_tot),
        "pooled_delta_mae_ci95": [float(np.percentile(boot_d_mae, 2.5)), float(np.percentile(boot_d_mae, 97.5))],
        "pooled_delta_rmse": float(np.sqrt(sum_sqb.sum() / n_tot) - np.sqrt(sum_sqa.sum() / n_tot)),
        "pooled_delta_rmse_ci95": [float(np.percentile(boot_d_rmse, 2.5)), float(np.percentile(boot_d_rmse, 97.5))],
        "pooled_delta_r": float(
            _pool_r(sum_pb.sum(), sum_pb2.sum(), sum_pbt.sum(), sum_t.sum(), sum_t2.sum(), n_tot)
            - _pool_r(sum_pa.sum(), sum_pa2.sum(), sum_pat.sum(), sum_t.sum(), sum_t2.sum(), n_tot)
        ),
        "pooled_delta_r_ci95": [float(np.percentile(boot_d_r, 2.5)), float(np.percentile(boot_d_r, 97.5))],
    }


def build_strata_masks(bis: np.ndarray, bsr: np.ndarray, base_mask: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """Build exact evaluation strata required by Section 4 & E11 Section 6."""
    strata = [("ALL", base_mask)]
    strata.extend([
        ("BIS_0_20", base_mask & (bis >= 0.0) & (bis < 20.0)),
        ("BIS_20_40_ALL", base_mask & (bis >= 20.0) & (bis < 40.0)),
        ("BIS_20_40_BSR0", base_mask & (bis >= 20.0) & (bis < 40.0) & (bsr == 0.0)),
        ("BIS_20_40_BSRgt0", base_mask & (bis >= 20.0) & (bis < 40.0) & (bsr > 0.0)),
        ("BIS_40_60", base_mask & (bis >= 40.0) & (bis < 60.0)),
        ("BIS_60_80", base_mask & (bis >= 60.0) & (bis < 80.0)),
        ("BIS_60_65", base_mask & (bis >= 60.0) & (bis < 65.0)),
        ("BIS_65_70", base_mask & (bis >= 65.0) & (bis < 70.0)),
        ("BIS_70_75", base_mask & (bis >= 70.0) & (bis < 75.0)),
        ("BIS_75_80", base_mask & (bis >= 75.0) & (bis < 80.0)),
        ("BIS_80_100", base_mask & (bis >= 80.0) & (bis <= 100.0)),
        ("BSR_0", base_mask & (bsr == 0.0)),
        ("BSR_0_2", base_mask & (bsr > 0.0) & (bsr <= 2.0)),
        ("BSR_2_5", base_mask & (bsr > 2.0) & (bsr <= 5.0)),
        ("BSR_5_15", base_mask & (bsr > 5.0) & (bsr <= 15.0)),
        ("BSR_15_50", base_mask & (bsr > 15.0) & (bsr <= 50.0)),
        ("BSR_gt50", base_mask & (bsr > 50.0)),
    ])
    return strata
