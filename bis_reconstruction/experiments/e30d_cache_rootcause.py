"""E30-D P1 Root-Cause Attribution & PSD Cache Isolation Ablation (D0..D3).

Runs strictly on Train-split cached 128 Hz dual-channel EEG segments
(LOCAL_CACHE/e30b_injection_clean_38.npz; Validation 141 and Blind 300 untouched).

Experiments performed:
  1. Parity check: verify modular clean causal spectral+OpenBSR+B5+E28 pipeline matches
     extract_eeg_only_feature_dict + infer_e30_from_eeg_dict bit-for-bit on D0.
  2. Component root-cause attribution on F5_Electrocautery_HF (90..120s fault):
       - Attr0_D0_Baseline        : E30-C D0 (no PSD cache isolation, continuous EMA)
       - Attr1_EMA_Reset_Only     : Original D0 PSD cache, NaN/reset causal_ema on fault_bad
       - Attr2_PSD_CleanFifo_Only : Clean-only 60-epoch PSD FIFO (no hard-fault frames pushed),
                                    continuous causal_ema
       - Attr3_PSD_CleanFifo_EMA  : Clean-only 60-epoch PSD FIFO + isolate pow_47_63 & reset causal_ema
  3. Cache strategy ablation across CLEAN and F1..F8 (symmetric Ch1 & Ch2 injections where valid,
     plus fair identical-sample denominators):
       - D0                  : Original 30s rolling PSD window (P0 safety fix only)
       - D1_CleanFifo        : Forbid contaminated frames from entering 60-epoch PSD FIFO (hold C1..C3)
       - D2_FlushOnExit      : Flush PSD FIFO on hard-fault exit & re-accumulate (min_clean=1 vs 6)
       - D3_D1_CacheReady    : D1_CleanFifo + independent CH1 PSD-cache readiness gate before CH2->CH1 return
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import compute_instant_channel_quality
from bis_reconstruction.core.connor_reference import _rolling_mean_2d, prepare_channel_base, spectral_components_from_mask
from bis_reconstruction.core.e28_pipeline import compute_e28_mixer
from bis_reconstruction.core.e29b_decision import CH_STATE_FAILED, CH_STATE_NORMAL
from bis_reconstruction.core.e30_pipeline import (
    E30Config,
    E30SelectionConfig,
    _compute_single_channel_bsr,
    extract_single_channel_features,
    run_single_channel_bis_and_sqi,
    select_single_channel_bis_e30,
)
from bis_reconstruction.core.e30b_sqi import E30BSQIConfig, evaluate_sqi_variant
from bis_reconstruction.core.eval_helpers import save_json_clean
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict
from bis_reconstruction.core.openbsr import compute_segment_boundaries, run_openbsr_state_machine
from bis_reconstruction.core.output_timing import causal_ema
from bis_reconstruction.core.spectral_features import (
    FLAG_BITS,
    compute_channel_quality_metrics,
    detrend_linear,
)
from bis_reconstruction.experiments.e30b_sqi_audit import (
    FAULT_TYPES,
    FS_HZ,
    INJ_CACHE_DEFAULT,
    _SimpleTrack,
    _inject_fault_waveform,
)

OUT_DIR_DEFAULT = ROOT / "bis_reconstruction" / "reports" / "e30"
T1_S = 90.0
T2_S = 120.0


def _build_single_channel_raw_dict(eeg: np.ndarray, cid: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Build single-channel '_ch' feature dict identically to extract_segment_features -> extract_single_channel_features."""
    base = prepare_channel_base(eeg)
    n = int(base["n"])
    # Match extract_eeg_only_feature_dict(dtstart=0.0) exact 0.5s grid: 4.75s, 5.25s, ...
    t_pc = 4.75 + np.arange(n, dtype=np.float64) * 0.5
    seg_el = t_pc.copy()
    caseid = np.full(n, int(cid), dtype=np.int32)
    seg = np.zeros(n, dtype=np.int32)

    raw_2s = base["raw"]
    raw_det = detrend_linear(np.ascontiguousarray(raw_2s, dtype=np.float64))
    w = np.blackman(256)
    f_raw = np.fft.rfft(raw_det * w, axis=1)[:, :128]
    denom_w = 256.0 * float(np.sum(w * w))
    psd_unhp = 2.0 * (f_raw.real * f_raw.real + f_raw.imag * f_raw.imag) / denom_w
    q = compute_channel_quality_metrics(raw_2s, base["psd_raw"])
    _ = psd_unhp  # parity note: q already computes exact psd_unhp internally

    sp_ob = spectral_components_from_mask(
        base["psd_raw"],
        base["saw_hit_all"],
        base["sup_open"]["bsr_map"],
        base["saw_filt"],
        strict_matlab_trim=False,
    )

    cf = {
        "caseid": caseid,
        "seg": seg,
        "t_pc": t_pc,
        "seg_elapsed_s": seg_el,
        "openbsr_map_ch": np.asarray(base["sup_open"]["bsr_map"], dtype=bool),
        "openbsr_ch": np.asarray(base["sup_open"]["bsr"], dtype=np.float64),
        "valid_psd_cnt_ob_ch": np.asarray(sp_ob["valid_psd_cnt_30s"], dtype=np.float64),
        "c1_ob_ch": np.asarray(sp_ob["C1"], dtype=np.float64),
        "c2_ob_ch": np.asarray(sp_ob["C2"], dtype=np.float64),
        "c3_ob_ch": np.asarray(sp_ob["C3"], dtype=np.float64),
        "pow_47_63_db_ch": np.asarray(q["pow_47_63_db"], dtype=np.float64),
        "std_2s_ch": np.asarray(q["std_2s"], dtype=np.float64),
        "ptp_2s_ch": np.asarray(q["ptp_2s"], dtype=np.float64),
        "raw_dc_abs_ch": np.asarray(q["raw_dc_abs"], dtype=np.float64),
        "absdiff_p99_ch": np.asarray(q["absdiff_p99"], dtype=np.float64),
        "repeat_frac_ch": np.asarray(q["repeat_frac"], dtype=np.float64),
        "kurtosis_ch": np.asarray(q["kurtosis"], dtype=np.float64),
        "hf_47_63_frac_ch": np.asarray(q["hf_47_63_frac"], dtype=np.float64),
        "line50_60_frac_ch": np.asarray(q["line50_60_frac"], dtype=np.float64),
        "lf_05_3_frac_ch": np.asarray(q["lf_05_3_frac"], dtype=np.float64),
        "spec_ent_05_47_ch": np.asarray(q["spec_ent_05_47"], dtype=np.float64),
    }
    return cf, base


def _trimmean50_1d(vals: np.ndarray) -> float:
    fin = vals[np.isfinite(vals)]
    cnt = len(fin)
    if cnt == 0:
        return float("nan")
    ordered = np.sort(fin)
    trim = max(0, int(np.ceil(cnt * 0.25 - 0.5)))
    kept = ordered[trim : cnt - trim]
    return float(np.mean(kept)) if len(kept) > 0 else float("nan")


def _eval_spectral_block(db_sub: np.ndarray, rat_sub: np.ndarray, win: int = 60) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Connor C1/C2/C3 evaluation on a contiguous clean-frame block."""
    m = len(db_sub)
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        rm = _rolling_mean_2d(db_sub, win=win)
        mid_mat = rm[:, 22:41]
        median = np.nanmedian(mid_mat, axis=1)
        upper = np.where(mid_mat >= median[:, None], mid_mat, np.nan)
        mid = np.nanmean(upper, axis=1)

        windows = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(win - 1, np.nan), rat_sub], win)
        ordered = np.sort(windows, axis=1)
        counts = np.isfinite(ordered).sum(axis=1)
        trim = np.maximum(0, np.ceil(counts * 0.25 - 0.5)).astype(int)
        j = np.arange(win)[None, :]
        keep = (j >= trim[:, None]) & (j < (counts - trim)[:, None])
        c2 = np.where(keep & np.isfinite(ordered), ordered, 0.0).sum(axis=1) / np.maximum(counts - 2 * trim, 1)
        c2[counts == 0] = np.nan

        c1 = np.nanmean(rm[:, 60:95], axis=1) - mid
        c3 = np.nanmean(rm[:, 1:9], axis=1) - mid
        fin_r = np.isfinite(rat_sub).astype(np.int64)
        cs_r = np.r_[0, np.cumsum(fin_r)]
        idx_r = np.arange(m)
        cnt = (cs_r[idx_r + 1] - cs_r[np.maximum(0, idx_r - (win - 1))]).astype(np.float64)
    return c1, c2, c3, cnt


def _compute_causal_isolated_spectral(
    base: Dict[str, np.ndarray],
    psd_bad_mask: np.ndarray,
    *,
    mode: str,  # "clean_fifo" or "flush_on_exit"
    win: int = 60,
    min_clean_after_flush: int = 1,
    flush_min_fault_epochs: int = 4,
    hold_during_bad: bool = True,
) -> Dict[str, np.ndarray]:
    """Vectorized causal isolated spectral calculator preserving exact Connor math on clean & genuine BSR."""
    psd_raw = base["psd_raw"]
    saw_hit_all = base["saw_hit_all"]
    filt = base["saw_filt"]
    bsr_map = np.asarray(base["sup_open"]["bsr_map"], dtype=bool)
    n = len(psd_raw)

    # Connor BSR masking only (preserved bitwise on genuine BSR when psd_bad_mask is False)
    bad_bsr = np.convolve(bsr_map.astype(int), np.ones(4, dtype=int), "full")[:n] > 0
    bad_bsr[:3] = True

    psd = psd_raw.copy()
    psd[bad_bsr] = np.nan
    apply_saw = saw_hit_all & (~bad_bsr)
    psd[apply_saw] *= filt

    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        db_all = 10.0 * np.log10(psd)
        vhigh = np.sqrt(np.mean(psd[:, 79:94] * psd[:, 80:95], axis=1))
        whole = np.sqrt(np.mean(psd[:, 1:94] * psd[:, 2:95], axis=1))
        ratio_all = 10.0 * np.log10(vhigh / whole)
        ratio_all[~np.isfinite(ratio_all)] = np.nan

    c1 = np.full(n, np.nan, dtype=np.float64)
    c2 = np.full(n, np.nan, dtype=np.float64)
    c3 = np.full(n, np.nan, dtype=np.float64)
    valid_cnt = np.zeros(n, dtype=np.float64)
    clean_fifo_len = np.zeros(n, dtype=np.int32)
    fresh_clean_streak = np.zeros(n, dtype=np.int32)

    bad = np.asarray(psd_bad_mask, dtype=bool)
    keep = ~bad
    idx_clean = np.flatnonzero(keep)

    # Compute streak and split clean epochs into flush blocks if needed
    blocks: List[Tuple[np.ndarray, bool]] = []
    cur_blk: List[int] = []
    fault_run = 0
    streak = 0
    cur_flushed = False
    for i in range(n):
        if bad[i]:
            fault_run += 1
            streak = 0
        else:
            if mode == "flush_on_exit" and fault_run >= flush_min_fault_epochs:
                if cur_blk:
                    blocks.append((np.asarray(cur_blk, dtype=np.int64), cur_flushed))
                    cur_blk = []
                cur_flushed = True
            fault_run = 0
            streak += 1
            fresh_clean_streak[i] = streak
            cur_blk.append(i)
    if cur_blk:
        blocks.append((np.asarray(cur_blk, dtype=np.int64), cur_flushed))

    for blk_idx, is_post_flush in blocks:
        b_c1, b_c2, b_c3, b_cnt = _eval_spectral_block(db_all[blk_idx], ratio_all[blk_idx], win=win)
        blk_len = np.minimum(np.arange(1, len(blk_idx) + 1, dtype=np.int32), win)
        clean_fifo_len[blk_idx] = blk_len
        if is_post_flush and min_clean_after_flush > 1:
            ready = blk_len >= min_clean_after_flush
            c1[blk_idx[ready]] = b_c1[ready]
            c2[blk_idx[ready]] = b_c2[ready]
            c3[blk_idx[ready]] = b_c3[ready]
            valid_cnt[blk_idx] = b_cnt
        else:
            c1[blk_idx] = b_c1
            c2[blk_idx] = b_c2
            c3[blk_idx] = b_c3
            valid_cnt[blk_idx] = b_cnt

    if hold_during_bad and len(idx_clean) > 0:
        last_c1 = last_c2 = last_c3 = float("nan")
        last_cnt = 0.0
        last_flen = 0
        for i in range(n):
            if bad[i]:
                c1[i] = last_c1
                c2[i] = last_c2
                c3[i] = last_c3
                valid_cnt[i] = last_cnt
                clean_fifo_len[i] = last_flen
            else:
                if np.isfinite(c1[i]):
                    last_c1 = float(c1[i])
                if np.isfinite(c2[i]):
                    last_c2 = float(c2[i])
                if np.isfinite(c3[i]):
                    last_c3 = float(c3[i])
                last_cnt = float(valid_cnt[i])
                last_flen = int(clean_fifo_len[i])

    return {
        "C1": c1,
        "C2": c2,
        "C3": c3,
        "valid_psd_cnt_30s": valid_cnt,
        "clean_fifo_len": clean_fifo_len,
        "fresh_clean_streak": fresh_clean_streak,
    }


def _compute_causal_step_collapse_bsr_map(
    openbsr_map: np.ndarray,
    hard_bad: np.ndarray,
    std_2s: np.ndarray,
    lf_05_3_frac: np.ndarray,
    repeat_frac: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    *,
    win_epochs: int = 126,
    min_fault_run_epochs: int = 4,
    pre_overlap_epochs: int = 4,
    pre_active_std_uv: float = 4.5,
) -> np.ndarray:
    """Strictly causal 63s BSR% removing 2s window-overlap boundary leaks into sudden flat/open/freeze faults.

    When active EEG (pre-onset max std >= pre_active_std_uv) collapses abruptly into a sustained
    extreme disconnect / open-lead / digital-freeze fault (flat_freeze_strict for >= 4 consecutive epochs),
    the past 1..4 boundary epochs (2s window overlap right before onset) are cleared inside the rolling
    63s BSR ring buffer strictly for time steps >= fault-confirmation epoch (zero future lookahead).
    """
    n = len(openbsr_map)
    sup = np.asarray(openbsr_map, dtype=bool)
    hb = np.asarray(hard_bad, dtype=bool)
    std = np.asarray(std_2s, dtype=np.float64)
    lf = np.asarray(lf_05_3_frac, dtype=np.float64)
    rep = np.asarray(repeat_frac, dtype=np.float64)

    # Very tight flat/open/freeze signature so genuine burst suppression is left untouched
    ff_strict = hb & ((std < 0.25) | ((std < 0.90) & (lf < 0.18)) | (rep > 0.75))
    bsr_out = np.zeros(n, dtype=np.float64)
    k_pre = max(1, int(pre_overlap_epochs))
    min_run = max(2, int(min_fault_run_epochs))
    w_len = max(1, int(win_epochs))

    for s, e in zip(starts, ends):
        m = int(e - s)
        if m == 0:
            continue
        win_sup = sup[s:e] & (~hb[s:e])
        win_val = ~hb[s:e]
        ff_run = 0
        for i in range(m):
            g = s + i
            if ff_strict[g]:
                ff_run += 1
                if ff_run == min_run:
                    t0 = i - (min_run - 1)
                    pre_lo = max(0, t0 - k_pre)
                    # Only clear entry boundary if active EEG collapsed AND prior BSR wasn't already elevated
                    pre_bsr = 100.0 * int(np.sum(win_sup[max(0, pre_lo - w_len) : pre_lo])) / max(
                        int(np.sum(win_val[max(0, pre_lo - w_len) : pre_lo])), 1
                    )
                    if t0 > pre_lo and np.nanmax(std[s + pre_lo : s + t0]) >= pre_active_std_uv and pre_bsr < 2.0:
                        win_sup[pre_lo:t0] = False
                        win_val[pre_lo:t0] = False
            else:
                ff_run = 0
            lo_w = max(0, i - (w_len - 1))
            den = int(np.sum(win_val[lo_w : i + 1]))
            num = int(np.sum(win_sup[lo_w : i + 1]))
            bsr_out[g] = 100.0 * num / den if den > 0 else 0.0
    return bsr_out


def _forward_hold_finite(arr: np.ndarray, mask_invalid: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).copy()
    last = float("nan")
    for i in range(len(out)):
        if (not bool(mask_invalid[i])) and np.isfinite(out[i]):
            last = float(out[i])
        elif bool(mask_invalid[i]):
            out[i] = last
    return out


def _eval_single_channel_custom(
    cf: Dict[str, Any],
    base: Dict[str, np.ndarray],
    cfg: E30Config,
    *,
    psd_mode: str = "d0",  # "d0", "clean_fifo", "flush_on_exit"
    psd_bad_source: str = "hard_bad",  # "hard_bad", "hard_bad_dil1", "b5_failed", "b5_nonnormal"
    isolate_ema_on_bad: bool = False,
    isolate_p47_on_bad: bool = False,
    min_clean_after_flush: int = 1,
    bsr_boundary_guard: bool = False,
) -> Dict[str, Any]:
    """Evaluate single channel with controllable PSD cache isolation and EMA/p47 isolation."""
    if psd_mode == "d0" and (not isolate_ema_on_bad) and (not isolate_p47_on_bad):
        out = run_single_channel_bis_and_sqi(cf, cfg)
        n = len(cf["caseid"])
        out["psd_bad"] = np.asarray(out["hard_bad"], dtype=bool)
        out["fresh_clean_streak"] = np.arange(1, n + 1, dtype=np.int32)
        out["clean_fifo_len"] = np.minimum(np.arange(1, n + 1, dtype=np.int32), 60)
        return out

    caseid = np.asarray(cf["caseid"], dtype=np.int32)
    seg = np.asarray(cf["seg"], dtype=np.int32)
    starts, ends = compute_segment_boundaries(caseid, seg)
    n = len(caseid)

    iq = compute_instant_channel_quality(cf, "ch", cfg.base_rule_cfg)
    hard_bad = np.asarray(iq["hard_bad"], dtype=bool)

    # First run baseline OpenBSR + B5 on raw cf (recall B5 SQI relies only on raw physical quality + bsr_clean)
    bsr_d0 = run_openbsr_state_machine(
        caseid, seg, cf["openbsr_map_ch"], cf["openbsr_ch"], cf["valid_psd_cnt_ob_ch"],
        cf["c1_ob_ch"], cf["c2_ob_ch"], cf["c3_ob_ch"],
        invalid_bsr_mask=hard_bad, hold_isoelectric=cfg.hold_isoelectric, max_hold_epochs=cfg.max_hold_epochs,
    )
    b5_cfg = cfg.b5_sqi_cfg if cfg.b5_sqi_cfg is not None else E30BSQIConfig()
    sqi_res = evaluate_sqi_variant(
        cf, "ch", bsr_d0["bsr_clean"], cfg.sqi_variant, b0_cfg=cfg.quality_cfg, b5_cfg=b5_cfg
    )
    ch_st = np.asarray(sqi_res["channel_state"], dtype=np.int8)
    b5_hb = np.asarray(sqi_res["hard_bad"], dtype=bool)

    if psd_bad_source == "hard_bad":
        psd_bad = hard_bad.copy()
    elif psd_bad_source == "hard_bad_dil1":
        # Purely causal 1-epoch cooldown after hard_bad (0 future lookahead)
        psd_bad = hard_bad | np.r_[False, hard_bad[:-1]]
    elif psd_bad_source == "b5_failed":
        psd_bad = hard_bad | b5_hb | (ch_st == CH_STATE_FAILED)
    elif psd_bad_source == "b5_nonnormal":
        psd_bad = hard_bad | b5_hb | (ch_st != CH_STATE_NORMAL)
    else:
        raise ValueError(psd_bad_source)

    cf_mod = dict(cf)
    if psd_mode == "d0":
        fresh_streak = np.ones(n, dtype=np.int32) * 60
        cnt = 0
        for i in range(n):
            cnt = 0 if psd_bad[i] else (cnt + 1)
            fresh_streak[i] = cnt
        fifo_len = np.minimum(np.arange(1, n + 1, dtype=np.int32), 60)
    else:
        sp = _compute_causal_isolated_spectral(
            base,
            psd_bad,
            mode=psd_mode,
            win=60,
            min_clean_after_flush=min_clean_after_flush,
            hold_during_bad=True,
        )
        cf_mod["c1_ob_ch"] = sp["C1"]
        cf_mod["c2_ob_ch"] = sp["C2"]
        cf_mod["c3_ob_ch"] = sp["C3"]
        cf_mod["valid_psd_cnt_ob_ch"] = sp["valid_psd_cnt_30s"]
        fresh_streak = sp["fresh_clean_streak"]
        fifo_len = sp["clean_fifo_len"]

    bsr_fsm = run_openbsr_state_machine(
        caseid, seg, cf_mod["openbsr_map_ch"], cf_mod["openbsr_ch"], cf_mod["valid_psd_cnt_ob_ch"],
        cf_mod["c1_ob_ch"], cf_mod["c2_ob_ch"], cf_mod["c3_ob_ch"],
        invalid_bsr_mask=hard_bad, hold_isoelectric=cfg.hold_isoelectric, max_hold_epochs=cfg.max_hold_epochs,
    )
    if bsr_boundary_guard:
        from bis_reconstruction.core.openbsr import _causal_ema_segments, filter_min_sup_run

        bsr_cfg = cfg.openbsr_e24_cfg
        ob_map = np.asarray(cf_mod["openbsr_map_ch"], dtype=bool)
        c2_h = np.asarray(bsr_fsm["C2_held"], dtype=np.float64)
        c3_h = np.asarray(bsr_fsm["C3_held"], dtype=np.float64)
        std_v = np.asarray(cf_mod["std_2s_ch"], dtype=np.float64)
        hf_fp = (
            ob_map
            & (c2_h > bsr_cfg.hf_fp_c2_thresh_db)
            & (c3_h < bsr_cfg.hf_fp_c3_max_db)
            & (std_v >= 8.0)
        )
        map_fp_clean = ob_map & (~hf_fp)
        b_hf = _compute_causal_step_collapse_bsr_map(
            map_fp_clean, hard_bad, std_v, cf_mod["lf_05_3_frac_ch"], cf_mod["repeat_frac_ch"], starts, ends
        )
        bsr_fsm = dict(bsr_fsm)
        bsr_fsm["bsr_clean"] = _compute_causal_step_collapse_bsr_map(
            ob_map, hard_bad, std_v, cf_mod["lf_05_3_frac_ch"], cf_mod["repeat_frac_ch"], starts, ends
        )
        if cfg.bsr_fast_onset_mode == "single_ch":
            map_g = filter_min_sup_run(map_fp_clean, starts, ends, min_run_epochs=2)
            fast = _causal_ema_segments(
                np.where(hard_bad, np.nan, map_g.astype(np.float64) * 100.0),
                starts,
                ends,
                tau_sec=bsr_cfg.fast_onset_tau_sec,
            )
            own_sup = (
                np.isfinite(b_hf)
                & (b_hf > 0.0)
                & (b_hf < bsr_cfg.fast_onset_bsr_cap_pct)
                & np.isfinite(std_v)
                & (std_v < 6.0)
                & np.isfinite(fast)
            )
            w = float(bsr_cfg.fast_onset_blend_weight)
            bsr_iso = np.where(own_sup, (1.0 - w) * b_hf + w * fast, b_hf)
        else:
            bsr_iso = b_hf
    else:
        bsr_iso = _compute_single_channel_bsr(cf_mod, bsr_fsm, hard_bad, starts, ends, cfg)

    ec = cfg.e28_cfg.build_e14_constants(cfg.locked_v2_cfg)
    p47 = np.asarray(cf_mod["pow_47_63_db_ch"], dtype=np.float64)
    if isolate_p47_on_bad:
        p47 = _forward_hold_finite(p47, psd_bad)

    mixer = compute_e28_mixer(
        bsr_fsm["C1_held"],
        bsr_fsm["C2_held"],
        bsr_fsm["C3_held"],
        bsr_iso,
        p47,
        ec,
        cfg.e28_cfg.sed_zone_emg,
        enable_sed_zone_emg=True,
    )
    mixer_in = np.asarray(mixer["final"], dtype=np.float64)
    if isolate_ema_on_bad:
        # Exclude psd_bad frames from updating causal_ema state (so recovery restarts/converges cleanly)
        mixer_in_clean = np.where(psd_bad, np.nan, mixer_in)
        bis_raw = causal_ema(mixer_in_clean, caseid, seg, tau_sec=cfg.output_ema_tau_sec)
    else:
        bis_raw = causal_ema(mixer_in, caseid, seg, tau_sec=cfg.output_ema_tau_sec)

    from bis_reconstruction.core.artifact_quality import apply_bounded_hold

    held = apply_bounded_hold(bis_raw, np.asarray(sqi_res["sqi_state"], dtype=np.int8), caseid, seg)
    return {
        "bis_raw": bis_raw,
        "bis_realtime": held["bis_realtime"],
        "bis_with_hold": held["bis_with_hold"],
        "mixer_final": mixer_in,
        "general_weight": mixer["general_weight"],
        "emg_sed_reduction": mixer["emg_sed_reduction"],
        "bsr_iso": bsr_iso,
        "bsr_clean": np.asarray(bsr_fsm["bsr_clean"], dtype=np.float64),
        "c1_held": np.asarray(bsr_fsm["C1_held"], dtype=np.float64),
        "c2_held": np.asarray(bsr_fsm["C2_held"], dtype=np.float64),
        "c3_held": np.asarray(bsr_fsm["C3_held"], dtype=np.float64),
        "sqi": np.asarray(sqi_res["sqi"], dtype=np.float64),
        "q_inst": np.asarray(sqi_res["q_inst"], dtype=np.float64),
        "valid": np.asarray(sqi_res["valid"], dtype=bool),
        "channel_state": ch_st,
        "sqi_state": np.asarray(sqi_res["sqi_state"], dtype=np.int8),
        "is_held": np.asarray(sqi_res["is_held"], dtype=bool),
        "is_disconnected": np.asarray(sqi_res["is_disconnected"], dtype=bool),
        "is_transient": np.asarray(sqi_res["is_transient"], dtype=bool),
        "phys_sup": np.asarray(sqi_res["phys_sup"], dtype=bool),
        "hard_bad": hard_bad,
        "pulse_train": np.asarray(sqi_res["pulse_train"], dtype=bool),
        "psd_bad": psd_bad,
        "fresh_clean_streak": fresh_streak,
        "clean_fifo_len": fifo_len,
    }


def _select_d3_cache_aware(
    ch1: Dict[str, Any],
    ch2: Dict[str, Any],
    caseid: np.ndarray,
    seg: np.ndarray,
    sel_cfg: E30SelectionConfig,
    *,
    min_fresh_clean_streak: int = 8,
    min_fifo_len: int = 12,
    use_cache_ready_for_return: bool = True,
) -> Dict[str, Any]:
    """Use exact production E30 primary-fallback FSM, adding D3 psd_cache_ready ONLY to return normalization."""
    if not use_cache_ready_for_return:
        return select_single_channel_bis_e30(ch1, ch2, caseid, seg, sel_cfg)

    from bis_reconstruction.core.e29b_decision import CH_STATE_TRANSIENT
    from bis_reconstruction.core.e30_pipeline import OUTPUT_BASIS_WITH_HOLD

    cache_ok1 = (np.asarray(ch1["fresh_clean_streak"]) >= min_fresh_clean_streak) & (
        np.asarray(ch1["clean_fifo_len"]) >= min_fifo_len
    )
    cache_ok2 = (np.asarray(ch2["fresh_clean_streak"]) >= min_fresh_clean_streak) & (
        np.asarray(ch2["clean_fifo_len"]) >= min_fifo_len
    )
    # Note: In production E30-D `_select_active_channel` will consume `psd_cache_ready` directly on `norm1/norm2`.
    # Here (without altering production code yet), when `valid` is True and `channel_state == NORMAL`,
    # setting `channel_state` to `CH_STATE_TRANSIENT` when `not cache_ok` affects ONLY `norm1/norm2`
    # while leaving `fail1/2` (`CH_STATE_FAILED`) and `u1/u2` (`valid & ~fail`) 100% unchanged!
    ch1_m = dict(ch1)
    ch2_m = dict(ch2)
    st1 = np.asarray(ch1["channel_state"], dtype=np.int8).copy()
    st2 = np.asarray(ch2["channel_state"], dtype=np.int8).copy()
    st1[(st1 == CH_STATE_NORMAL) & (~cache_ok1)] = CH_STATE_TRANSIENT
    st2[(st2 == CH_STATE_NORMAL) & (~cache_ok2)] = CH_STATE_TRANSIENT
    ch1_m["channel_state"] = st1
    ch2_m["channel_state"] = st2
    _ = OUTPUT_BASIS_WITH_HOLD
    return select_single_channel_bis_e30(ch1_m, ch2_m, caseid, seg, sel_cfg)


def _compute_recovery_metrics(
    bis_out: np.ndarray,
    active: np.ndarray,
    bis_clean_ref: np.ndarray,
    t_ep: np.ndarray,
    t1_s: float = T1_S,
    t2_s: float = T2_S,
) -> Dict[str, Any]:
    """Compute fair identical-denominator recovery metrics without dropping NaN failure frames unfairly."""
    # Evaluate on windows after t2_s: 5s, 10s, 20s, 30s
    fin_ref = np.isfinite(bis_clean_ref)
    out: Dict[str, Any] = {}

    def _mae_win(a_s: float, b_s: float) -> Tuple[float, float, int]:
        m = (t_ep >= a_s) & (t_ep < b_s) & fin_ref
        n_m = int(np.sum(m))
        if n_m == 0:
            return float("nan"), 0.0, 0
        mv = m & np.isfinite(bis_out)
        cov = float(np.sum(mv) / n_m * 100.0)
        mae = float(np.mean(np.abs(bis_out[mv] - bis_clean_ref[mv]))) if np.any(mv) else float("nan")
        return mae, cov, n_m

    for w_s in (5.0, 10.0, 20.0, 30.0):
        mae, cov, _ = _mae_win(t2_s, t2_s + w_s)
        out[f"rec{int(w_s)}_mae"] = mae
        out[f"rec{int(w_s)}_cov_pct"] = cov

    # Fault core [t1+2.5, t2] coverage & MAE
    m_fc = (t_ep >= t1_s + 2.5) & (t_ep <= t2_s) & fin_ref
    mv_fc = m_fc & np.isfinite(bis_out)
    out["flt_cov_pct"] = float(np.sum(mv_fc) / max(int(np.sum(m_fc)), 1) * 100.0)
    out["flt_mae"] = float(np.mean(np.abs(bis_out[mv_fc] - bis_clean_ref[mv_fc]))) if np.any(mv_fc) else float("nan")

    # Max spike error in recovery [t2, t2+30]
    m_r30 = (t_ep >= t2_s) & (t_ep < t2_s + 30.0) & fin_ref
    mv_r30 = m_r30 & np.isfinite(bis_out)
    out["rec30_max_abs_err"] = float(np.max(np.abs(bis_out[mv_r30] - bis_clean_ref[mv_r30]))) if np.any(mv_r30) else float("nan")

    # Return-to-normal latency: first t >= t2 where |bis_out - ref| <= 5 for >= 6 consecutive epochs (3s)
    w_r = np.flatnonzero((t_ep >= t2_s) & (t_ep <= t2_s + 60.0))
    lat_norm = None
    if len(w_r) >= 6:
        ok = np.isfinite(bis_out[w_r]) & fin_ref[w_r] & (np.abs(bis_out[w_r] - bis_clean_ref[w_r]) <= 5.0)
        streak = 0
        for j, f in enumerate(ok):
            streak = (streak + 1) if f else 0
            if streak >= 6:
                lat_norm = float(t_ep[w_r[j - 5]] - t2_s)
                break
    out["lat_to_normal_s"] = lat_norm

    # Switchback latency (2 -> 1 after t2) & jump magnitude at CH1->CH2 / CH2->CH1 transitions
    prev = np.r_[active[0], active[:-1]]
    sw12 = np.flatnonzero((t_ep >= t1_s) & (t_ep <= t2_s + 45.0) & (prev == 1) & (active == 2) & np.isfinite(bis_out) & np.isfinite(np.r_[np.nan, bis_out[:-1]]))
    sw21 = np.flatnonzero((t_ep >= t2_s) & (t_ep <= t2_s + 45.0) & (prev == 2) & (active == 1) & np.isfinite(bis_out) & np.isfinite(np.r_[np.nan, bis_out[:-1]]))
    j12 = [float(abs(bis_out[k] - bis_out[k - 1])) for k in sw12]
    j21 = [float(abs(bis_out[k] - bis_out[k - 1])) for k in sw21]
    out["jump_1to2_max"] = max(j12) if j12 else None
    out["jump_2to1_max"] = max(j21) if j21 else None
    ret_idx = np.flatnonzero((t_ep >= t2_s) & (active == 1))
    out["return_ch1_lat_s"] = float(t_ep[ret_idx[0]] - t2_s) if len(ret_idx) else None
    out["took_over_ch2"] = bool(np.any((t_ep >= t1_s) & (t_ep <= t2_s + 2.0) & (active == 2)))
    out["returned_to_ch1"] = bool(len(ret_idx) > 0)
    return out


def run_ablation(out_dir: Path) -> Dict[str, Any]:
    z = np.load(INJ_CACHE_DEFAULT)
    caseids = [int(x) for x in z["caseid"]]
    groups = [str(x) for x in z["group"]]
    eeg1_all = z["eeg1"].astype(np.float64)
    eeg2_all = z["eeg2"].astype(np.float64)
    n_cases = len(caseids)

    cfg = E30Config.from_baseline_configs(
        sqi_variant="B5_Proposed_E30B",
        selection=E30SelectionConfig(mode="primary_fallback", output_basis="raw"),
    )

    # 1. Exact D0 parity check on Case 0 clean
    feats_ext = extract_eeg_only_feature_dict(_SimpleTrack(eeg1_all[0], 0.0), _SimpleTrack(eeg2_all[0], 0.0), dtstart=0.0, case_id=caseids[0])
    cf1_ext = extract_single_channel_features(feats_ext, "ch1")
    cf1_loc, b1_loc = _build_single_channel_raw_dict(eeg1_all[0], caseids[0])
    r_ext = run_single_channel_bis_and_sqi(cf1_ext, cfg)
    r_loc = run_single_channel_bis_and_sqi(cf1_loc, cfg)
    sp_iso_none = _compute_causal_isolated_spectral(b1_loc, np.zeros(len(b1_loc["psd_raw"]), dtype=bool), mode="clean_fifo", hold_during_bad=True)
    max_bis_diff = float(np.nanmax(np.abs(r_ext["bis_raw"] - r_loc["bis_raw"])))
    max_t_diff = float(np.nanmax(np.abs(feats_ext["t_pc"] - cf1_loc["t_pc"])))
    max_c1_diff = float(np.nanmax(np.abs(cf1_loc["c1_ob_ch"] - sp_iso_none["C1"])))
    max_c2_diff = float(np.nanmax(np.abs(cf1_loc["c2_ob_ch"] - sp_iso_none["C2"])))
    max_c3_diff = float(np.nanmax(np.abs(cf1_loc["c3_ob_ch"] - sp_iso_none["C3"])))
    print(f"[Parity] t_pc diff={max_t_diff:.2e}, bis_raw max diff={max_bis_diff:.2e}, C1/C2/C3 FIFO clean diff=({max_c1_diff:.2e}, {max_c2_diff:.2e}, {max_c3_diff:.2e})")
    assert max_t_diff < 1e-12 and max_bis_diff < 1e-4 and max(max_c1_diff, max_c2_diff, max_c3_diff) < 1e-11

    # Precompute clean CH1 & CH2 reference runs for all 38 cases
    clean_ch1: List[Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, Any]]] = []
    clean_ch2: List[Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, Any]]] = []
    for idx in range(n_cases):
        cf1, b1 = _build_single_channel_raw_dict(eeg1_all[idx], caseids[idx])
        cf2, b2 = _build_single_channel_raw_dict(eeg2_all[idx], caseids[idx])
        r1 = run_single_channel_bis_and_sqi(cf1, cfg)
        r2 = run_single_channel_bis_and_sqi(cf2, cfg)
        clean_ch1.append((cf1, b1, r1))
        clean_ch2.append((cf2, b2, r2))

    # 2. Component Root-Cause Attribution on F5_Electrocautery_HF across all 38 cases
    attr_arms = {
        "Attr0_D0_Baseline": {"psd_mode": "d0", "psd_bad_source": "hard_bad", "isolate_ema_on_bad": False, "isolate_p47_on_bad": False},
        "Attr1_EMA_Reset_Only": {"psd_mode": "d0", "psd_bad_source": "hard_bad_dil1", "isolate_ema_on_bad": True, "isolate_p47_on_bad": True},
        "Attr2_PSD_CleanFifo_Only": {"psd_mode": "clean_fifo", "psd_bad_source": "hard_bad_dil1", "isolate_ema_on_bad": False, "isolate_p47_on_bad": False},
        "Attr3_Both_PSD_EMA_p47": {"psd_mode": "clean_fifo", "psd_bad_source": "hard_bad_dil1", "isolate_ema_on_bad": True, "isolate_p47_on_bad": True},
    }

    attr_records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in attr_arms}
    case0_f5_timeline: List[Dict[str, Any]] = []

    for idx in range(n_cases):
        w1_f5 = _inject_fault_waveform(eeg1_all[idx], "F5_Electrocautery_HF", T1_S, T2_S, seed=10000 + caseids[idx] * 10 + 4)
        cf1_f5, b1_f5 = _build_single_channel_raw_dict(w1_f5, caseids[idx])
        t_ep = cf1_f5["seg_elapsed_s"]
        ref_clean_1 = clean_ch1[idx][2]["bis_raw"]
        r2_clean = clean_ch2[idx][2]

        c0_res = {}
        for aname, akw in attr_arms.items():
            r1_a = _eval_single_channel_custom(cf1_f5, b1_f5, cfg, **akw)
            # Evaluate BOTH single-channel CH1 and dual-channel D2_Balanced against clean BIS1 counterfactual
            sel_dual = select_single_channel_bis_e30(r1_a, r2_clean, cf1_f5["caseid"], cf1_f5["seg"], cfg.selection)
            m_1ch = _compute_recovery_metrics(r1_a["bis_raw"], np.where(np.isfinite(r1_a["bis_raw"]), 1, 0), ref_clean_1, t_ep)
            m_dual = _compute_recovery_metrics(sel_dual["bis_out"], sel_dual["active_channel"], ref_clean_1, t_ep)
            rec = {"caseid": caseids[idx], "group": groups[idx], "1ch": m_1ch, "dual": m_dual}
            attr_records[aname].append(rec)
            if idx == 0:
                c0_res[aname] = (r1_a, sel_dual)

        if idx == 0:
            t_idx = np.flatnonzero((t_ep >= 88.0) & (t_ep <= 152.0))
            for i in t_idx:
                r0 = c0_res["Attr0_D0_Baseline"][0]
                r2a = c0_res["Attr2_PSD_CleanFifo_Only"][0]
                d0_dual = c0_res["Attr0_D0_Baseline"][1]
                d2a_dual = c0_res["Attr2_PSD_CleanFifo_Only"][1]
                case0_f5_timeline.append(
                    {
                        "t_s": float(t_ep[i]),
                        "ref_clean": float(ref_clean_1[i]),
                        "d0_ch1": float(r0["bis_raw"][i]),
                        "d0_dual": float(d0_dual["bis_out"][i]) if np.isfinite(d0_dual["bis_out"][i]) else None,
                        "d0_act": int(d0_dual["active_channel"][i]),
                        "d1_ch1": float(r2a["bis_raw"][i]) if np.isfinite(r2a["bis_raw"][i]) else None,
                        "d1_dual": float(d2a_dual["bis_out"][i]) if np.isfinite(d2a_dual["bis_out"][i]) else None,
                        "d1_act": int(d2a_dual["active_channel"][i]),
                        "hb": bool(r0["hard_bad"][i]),
                        "b5_valid": bool(r0["valid"][i]),
                        "ch1_c1_d0": float(r0["c1_held"][i]),
                        "ch1_c1_d1": float(r2a["c1_held"][i]),
                    }
                )

    attr_summary: Dict[str, Any] = {}
    for aname, recs in attr_records.items():
        attr_summary[aname] = {}
        for scope in ("1ch", "dual"):
            lats = [r[scope]["lat_to_normal_s"] for r in recs if r[scope]["lat_to_normal_s"] is not None]
            attr_summary[aname][scope] = {
                "rec5_mae": float(np.nanmean([r[scope]["rec5_mae"] for r in recs])),
                "rec10_mae": float(np.nanmean([r[scope]["rec10_mae"] for r in recs])),
                "rec20_mae": float(np.nanmean([r[scope]["rec20_mae"] for r in recs])),
                "rec30_mae": float(np.nanmean([r[scope]["rec30_mae"] for r in recs])),
                "rec30_cov_pct": float(np.mean([r[scope]["rec30_cov_pct"] for r in recs])),
                "rec30_max_err": float(np.nanmean([r[scope]["rec30_max_abs_err"] for r in recs])),
                "lat_norm_med_s": float(np.median(lats)) if lats else None,
                "lat_norm_pct": float(len(lats) / len(recs) * 100.0),
            }

    print("\n=== F5 Root-Cause Attribution (38 cases) ===")
    for aname, vals in attr_summary.items():
        s1, sd = vals["1ch"], vals["dual"]
        print(
            f"{aname:24s} | 1ch: rec5={s1['rec5_mae']:.2f} rec10={s1['rec10_mae']:.2f} rec30={s1['rec30_mae']:.2f} cov={s1['rec30_cov_pct']:.1f}% lat={s1['lat_norm_med_s']} "
            f"| dual: rec5={sd['rec5_mae']:.2f} rec10={sd['rec10_mae']:.2f} rec30={sd['rec30_mae']:.2f} lat={sd['lat_norm_med_s']}"
        )

    # 3. Benchmark Strategy Matrix (D0, D1, D2, D3) across ALL 8 faults + CLEAN (continuous EMA matching frozen core)
    strategies = [
        ("D0_Original_30sWin", {"psd_mode": "d0", "psd_bad_source": "hard_bad", "isolate_ema_on_bad": False, "isolate_p47_on_bad": False, "bsr_guard": False, "d3_gate": False}),
        ("D1a_CleanFifo_HB", {"psd_mode": "clean_fifo", "psd_bad_source": "hard_bad_dil1", "isolate_ema_on_bad": False, "isolate_p47_on_bad": False, "bsr_guard": False, "d3_gate": False}),
        ("D1b_CleanFifo_B5Fail", {"psd_mode": "clean_fifo", "psd_bad_source": "b5_failed", "isolate_ema_on_bad": False, "isolate_p47_on_bad": False, "bsr_guard": False, "d3_gate": False}),
        ("D1c_CleanFifo_B5Fail_BSRGuard", {"psd_mode": "clean_fifo", "psd_bad_source": "b5_failed", "isolate_ema_on_bad": False, "isolate_p47_on_bad": False, "bsr_guard": True, "d3_gate": False}),
        ("D2a_FlushMin1", {"psd_mode": "flush_on_exit", "psd_bad_source": "b5_failed", "isolate_ema_on_bad": False, "isolate_p47_on_bad": False, "min_clean_after_flush": 1, "bsr_guard": False, "d3_gate": False}),
        ("D2b_FlushMin6", {"psd_mode": "flush_on_exit", "psd_bad_source": "b5_failed", "isolate_ema_on_bad": False, "isolate_p47_on_bad": False, "min_clean_after_flush": 6, "bsr_guard": False, "d3_gate": False}),
        ("D3a_D1_Plus_CacheReady_4ep", {"psd_mode": "clean_fifo", "psd_bad_source": "b5_failed", "isolate_ema_on_bad": False, "isolate_p47_on_bad": False, "bsr_guard": False, "d3_gate": True, "min_fresh": 4}),
        ("D3b_D1_Plus_CacheReady_8ep", {"psd_mode": "clean_fifo", "psd_bad_source": "b5_failed", "isolate_ema_on_bad": False, "isolate_p47_on_bad": False, "bsr_guard": False, "d3_gate": True, "min_fresh": 8}),
        ("D3c_D1_BSRGuard_CacheReady_8ep", {"psd_mode": "clean_fifo", "psd_bad_source": "b5_failed", "isolate_ema_on_bad": False, "isolate_p47_on_bad": False, "bsr_guard": True, "d3_gate": True, "min_fresh": 8}),
    ]

    strat_summary: Dict[str, Dict[str, Any]] = {f: {} for f in ("CLEAN", *FAULT_TYPES)}
    all_fault_recs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {f: {s[0]: [] for s in strategies} for f in ("CLEAN", *FAULT_TYPES)}

    t0 = time.time()
    for idx in range(n_cases):
        cf2_c, b2_c, r2_c = clean_ch2[idx]
        ref_clean_1 = clean_ch1[idx][2]["bis_raw"]

        # CLEAN baseline parity check across strategies
        cf1_c, b1_c, _ = clean_ch1[idx]
        t_ep = cf1_c["seg_elapsed_s"]
        r2_by_strat = {}
        for sname, sparam in strategies:
            r1_s = _eval_single_channel_custom(
                cf1_c, b1_c, cfg,
                psd_mode=sparam["psd_mode"],
                psd_bad_source=sparam["psd_bad_source"],
                isolate_ema_on_bad=sparam["isolate_ema_on_bad"],
                isolate_p47_on_bad=sparam["isolate_p47_on_bad"],
                min_clean_after_flush=sparam.get("min_clean_after_flush", 1),
                bsr_boundary_guard=sparam["bsr_guard"],
            )
            r2_s = _eval_single_channel_custom(
                cf2_c, b2_c, cfg,
                psd_mode=sparam["psd_mode"],
                psd_bad_source=sparam["psd_bad_source"],
                isolate_ema_on_bad=sparam["isolate_ema_on_bad"],
                isolate_p47_on_bad=sparam["isolate_p47_on_bad"],
                min_clean_after_flush=sparam.get("min_clean_after_flush", 1),
                bsr_boundary_guard=sparam["bsr_guard"],
            )
            r2_by_strat[sname] = r2_s
            sel = _select_d3_cache_aware(
                r1_s, r2_s, cf1_c["caseid"], cf1_c["seg"], cfg.selection,
                min_fresh_clean_streak=sparam.get("min_fresh", 8),
                use_cache_ready_for_return=sparam["d3_gate"],
            )
            m_warm = (t_ep >= 15.0) & np.isfinite(ref_clean_1)
            mv = m_warm & np.isfinite(sel["bis_out"])
            all_fault_recs["CLEAN"][sname].append(
                {
                    "group": groups[idx],
                    "mae_vs_d0_clean": float(np.mean(np.abs(sel["bis_out"][mv] - ref_clean_1[mv]))) if np.any(mv) else float("nan"),
                    "cov_pct": float(np.sum(mv) / max(int(np.sum(m_warm)), 1) * 100.0),
                    "ch2_pct": float(np.mean(sel["active_channel"][m_warm] == 2) * 100.0),
                }
            )

        for f_i, ftype in enumerate(FAULT_TYPES):
            w1_f = _inject_fault_waveform(eeg1_all[idx], ftype, T1_S, T2_S, seed=10000 + caseids[idx] * 10 + f_i)
            cf1_f, b1_f = _build_single_channel_raw_dict(w1_f, caseids[idx])
            for sname, sparam in strategies:
                r1_s = _eval_single_channel_custom(
                    cf1_f, b1_f, cfg,
                    psd_mode=sparam["psd_mode"],
                    psd_bad_source=sparam["psd_bad_source"],
                    isolate_ema_on_bad=sparam["isolate_ema_on_bad"],
                    isolate_p47_on_bad=sparam["isolate_p47_on_bad"],
                    min_clean_after_flush=sparam.get("min_clean_after_flush", 1),
                    bsr_boundary_guard=sparam["bsr_guard"],
                )
                r2_s = r2_by_strat[sname]
                sel = _select_d3_cache_aware(
                    r1_s, r2_s, cf1_f["caseid"], cf1_f["seg"], cfg.selection,
                    min_fresh_clean_streak=sparam.get("min_fresh", 8),
                    use_cache_ready_for_return=sparam["d3_gate"],
                )
                m_dual = _compute_recovery_metrics(sel["bis_out"], sel["active_channel"], ref_clean_1, t_ep)
                m_1ch = _compute_recovery_metrics(
                    r1_s["bis_raw"], np.where(np.isfinite(r1_s["bis_raw"]) & r1_s["valid"], 1, 0), ref_clean_1, t_ep
                )
                all_fault_recs[ftype][sname].append({"dual": m_dual, "1ch": m_1ch})

        if (idx + 1) % 10 == 0 or (idx + 1) == n_cases:
            print(f"[Ablation] Processed {idx + 1}/{n_cases} cases ({time.time() - t0:.1f}s)")

    for sname, _ in strategies:
        c_recs = all_fault_recs["CLEAN"][sname]
        bsr_c_recs = [r for r in c_recs if r["group"] == "bsr_eeg"]
        strat_summary["CLEAN"][sname] = {
            "mae_vs_d0_clean": float(np.mean([r["mae_vs_d0_clean"] for r in c_recs])),
            "bsr6_mae_vs_d0": float(np.mean([r["mae_vs_d0_clean"] for r in bsr_c_recs])) if bsr_c_recs else 0.0,
            "cov_pct": float(np.mean([r["cov_pct"] for r in c_recs])),
            "ch2_pct": float(np.mean([r["ch2_pct"] for r in c_recs])),
        }
        for ftype in FAULT_TYPES:
            recs = all_fault_recs[ftype][sname]
            lats = [r["dual"]["lat_to_normal_s"] for r in recs if r["dual"]["lat_to_normal_s"] is not None]
            rets = [r["dual"]["return_ch1_lat_s"] for r in recs if r["dual"]["return_ch1_lat_s"] is not None]
            j21 = [r["dual"]["jump_2to1_max"] for r in recs if r["dual"]["jump_2to1_max"] is not None]
            j12 = [r["dual"]["jump_1to2_max"] for r in recs if r["dual"]["jump_1to2_max"] is not None]
            strat_summary[ftype][sname] = {
                "dual_flt_cov_pct": float(np.mean([r["dual"]["flt_cov_pct"] for r in recs])),
                "dual_rec5_mae": float(np.nanmean([r["dual"]["rec5_mae"] for r in recs])),
                "dual_rec10_mae": float(np.nanmean([r["dual"]["rec10_mae"] for r in recs])),
                "dual_rec20_mae": float(np.nanmean([r["dual"]["rec20_mae"] for r in recs])),
                "dual_rec30_mae": float(np.nanmean([r["dual"]["rec30_mae"] for r in recs])),
                "dual_rec30_cov_pct": float(np.mean([r["dual"]["rec30_cov_pct"] for r in recs])),
                "dual_rec30_max_err": float(np.nanmean([r["dual"]["rec30_max_abs_err"] for r in recs])),
                "dual_lat_norm_med_s": float(np.median(lats)) if lats else None,
                "dual_ret_ch1_med_s": float(np.median(rets)) if rets else None,
                "dual_jump_1to2_p95": float(np.percentile(j12, 95)) if j12 else None,
                "dual_jump_2to1_p95": float(np.percentile(j21, 95)) if j21 else None,
                "1ch_rec5_mae": float(np.nanmean([r["1ch"]["rec5_mae"] for r in recs])),
                "1ch_rec30_mae": float(np.nanmean([r["1ch"]["rec30_mae"] for r in recs])),
                "1ch_rec30_cov_pct": float(np.mean([r["1ch"]["rec30_cov_pct"] for r in recs])),
                "takeover_rate_pct": float(np.mean([100.0 if r["dual"]["took_over_ch2"] else 0.0 for r in recs])),
                "return_ch1_rate_pct": float(np.mean([100.0 if r["dual"]["returned_to_ch1"] else 0.0 for r in recs])),
            }

    print("\n=== Strategy Summary Across CLEAN & Key Faults (dual_rec30_mae | 1ch_rec30_mae [cov%]) ===")
    for ftype in ("CLEAN", *FAULT_TYPES):
        print(f"\n[{ftype}]")
        for sname, _ in strategies:
            v = strat_summary[ftype][sname]
            if ftype == "CLEAN":
                print(f"  {sname:32s}: mae_vs_d0={v['mae_vs_d0_clean']:.4f} bsr6={v['bsr6_mae_vs_d0']:.4f} cov={v['cov_pct']:.2f}% ch2={v['ch2_pct']:.3f}%")
            else:
                print(
                    f"  {sname:32s}: dual rec5={v['dual_rec5_mae']:.2f} rec10={v['dual_rec10_mae']:.2f} "
                    f"rec20={v['dual_rec20_mae']:.2f} rec30={v['dual_rec30_mae']:.2f} (cov={v['dual_rec30_cov_pct']:.1f}%) "
                    f"ret={v['dual_ret_ch1_med_s']}s norm_lat={v['dual_lat_norm_med_s']}s j21_p95={v['dual_jump_2to1_p95']} | "
                    f"1ch rec30={v['1ch_rec30_mae']:.2f} ({v['1ch_rec30_cov_pct']:.1f}%)"
                )

    # 4. Extended 60s Long-Fault Sensitivity Check [60..120s] on F1, F4, F5 (D0 vs D3b vs D3c)
    long60_summary: Dict[str, Any] = {}
    for ftype in ("F1_Flatline_Disconnect", "F4_ADC_Saturation", "F5_Electrocautery_HF"):
        long60_summary[ftype] = {}
        for arm_name, bsr_g, d3_g in (
            ("D0_Original", False, False),
            ("D3b_CleanFifo_CacheReady8", False, True),
            ("D3c_CleanFifo_BSRGuard_CacheReady8", True, True),
        ):
            recs60 = []
            for idx in range(n_cases):
                w1_l = _inject_fault_waveform(eeg1_all[idx], ftype, 60.0, 120.0, seed=20000 + caseids[idx] * 10)
                cf1_l, b1_l = _build_single_channel_raw_dict(w1_l, caseids[idx])
                cf2_c, b2_c, _ = clean_ch2[idx]
                ref_c = clean_ch1[idx][2]["bis_raw"]
                mode = "d0" if arm_name == "D0_Original" else "clean_fifo"
                src = "hard_bad" if arm_name == "D0_Original" else "b5_failed"
                r1_l = _eval_single_channel_custom(cf1_l, b1_l, cfg, psd_mode=mode, psd_bad_source=src, bsr_boundary_guard=bsr_g)
                r2_l = _eval_single_channel_custom(cf2_c, b2_c, cfg, psd_mode=mode, psd_bad_source=src, bsr_boundary_guard=bsr_g)
                sel_l = _select_d3_cache_aware(r1_l, r2_l, cf1_l["caseid"], cf1_l["seg"], cfg.selection, min_fresh_clean_streak=8, use_cache_ready_for_return=d3_g)
                recs60.append(_compute_recovery_metrics(sel_l["bis_out"], sel_l["active_channel"], ref_c, cf1_l["t_pc"], t1_s=60.0, t2_s=120.0))
            long60_summary[ftype][arm_name] = {
                "dual_rec5_mae": float(np.nanmean([r["rec5_mae"] for r in recs60])),
                "dual_rec10_mae": float(np.nanmean([r["rec10_mae"] for r in recs60])),
                "dual_rec20_mae": float(np.nanmean([r["rec20_mae"] for r in recs60])),
                "dual_rec30_mae": float(np.nanmean([r["rec30_mae"] for r in recs60])),
                "dual_rec30_cov_pct": float(np.mean([r["rec30_cov_pct"] for r in recs60])),
            }
    print("\n=== Extended 60s Long-Fault [60..120s] Recovery Check (38 cases) ===")
    for ftype, d_arm in long60_summary.items():
        print(f"[{ftype}]")
        for aname, v in d_arm.items():
            print(f"  {aname:35s}: rec5={v['dual_rec5_mae']:.2f} rec10={v['dual_rec10_mae']:.2f} rec20={v['dual_rec20_mae']:.2f} rec30={v['dual_rec30_mae']:.2f} (cov={v['dual_rec30_cov_pct']:.1f}%)")

    out_path = out_dir / "e30d_cache_rootcause_results.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json_clean(
        out_path,
        {
            "experiment": "E30-D_P1_RootCause_and_Cache_Ablation",
            "n_cases": n_cases,
            "parity": {"bis_raw_max_diff": max_bis_diff, "c1_diff": max_c1_diff, "c2_diff": max_c2_diff, "c3_diff": max_c3_diff},
            "f5_attribution": attr_summary,
            "case0_f5_timeline": case0_f5_timeline,
            "strategy_summary": strat_summary,
            "long60_summary": long60_summary,
        },
    )
    print(f"\nSaved: {out_path}")
    return strat_summary


if __name__ == "__main__":
    run_ablation(OUT_DIR_DEFAULT)
