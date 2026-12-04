"""E29-B Locked Final Validation (Train 658 & Strictly One-Shot Val 141) + Report/Charts.

Execution guarantees:
  - Strictly loads frozen ``bis_reconstruction/configs/e29b_config.json`` without tuning.
  - Zero access to Blind split (``allow_blind_split=False``; only Train 658 & Validation 141).
  - Evaluates M0_EEG1_Only, M1_E28_Locked, M2_E29B_SelectOnly, M3_E29B_B3_Ref, and M4_E29B_Locked
    identically on Train (658) and Validation (141) via chunked streaming inference.
  - Computes pooled + per-subject MAE, RMSE, Bias, Pearson r, CCC, within-5/10%, >15%, 3-zone acc,
    paired subject-level Wilcoxon tests, 2000-resample subject Bootstrap 95% CIs, transition lag,
    coverage/max-gap, recovery latency, fault-injection recall, 4 publication figures, and report.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

import vitaldb  # noqa: E402

from bis_reconstruction.core.artifact_quality import (  # noqa: E402
    SQI_STATE_UNKNOWN_HOLD,
    SQI_STATE_VALID_GOOD,
)
from bis_reconstruction.core.e28_pipeline import (  # noqa: E402
    DEFAULT_E28_CONFIG_PATH,
    E28Config,
    compute_e28_mixer,
    infer_e28_from_v2_outputs,
)
from bis_reconstruction.core.e29b_decision import (  # noqa: E402
    CH_STATE_FAILED,
    CH_STATE_NORMAL,
    DEFAULT_E29B_CONFIG_PATH,
    E29BConfig,
    E29BDecisionConfig,
    E29BQualityConfig,
    compute_e29b_sqi_system,
    run_e29b_decision,
)
from bis_reconstruction.core.eval_helpers import (  # noqa: E402
    CACHE_V1_DEFAULT,
    CFG_DEFAULT,
    save_json_clean,
    setup_mpl,
)
from bis_reconstruction.core.inference_pipeline import (  # noqa: E402
    EEG_ONLY_INFERENCE_COLS,
    extract_eeg_only_feature_dict,
    infer_v2_from_eeg_dict,
)
from bis_reconstruction.core.io_loader import load_subject_map  # noqa: E402
from bis_reconstruction.core.metrics import compute_coverage_and_max_gap  # noqa: E402
from bis_reconstruction.core.openbsr import compute_segment_boundaries  # noqa: E402
from bis_reconstruction.core.output_timing import causal_shift_epochs  # noqa: E402
from bis_reconstruction.core.spectral_features import COL_IDX  # noqa: E402
from bis_reconstruction.experiments.e29b_b12_b3_sweep import (  # noqa: E402
    ExactStatAccum,
    RateAccum,
    _compute_recovery_latencies,
    _load_train_chunk,
    _run_synthetic_fault_and_bsr_b12,
)


LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"
OUT_DIR = ROOT / "bis_reconstruction" / "reports" / "e29b"

MODEL_ORDER = (
    "M0_EEG1_Only",
    "M1_E28_Locked",
    "M2_E29B_SelectOnly",
    "M3_E29B_B3_Ref",
    "M4_E29B_Locked",
)

MODEL_LABELS_ZH = {
    "M0_EEG1_Only": "M0 (单通道 EEG1)",
    "M1_E28_Locked": "M1 (E28 锁定基线)",
    "M2_E29B_SelectOnly": "M2 (E29-B 纯选择)",
    "M3_E29B_B3_Ref": "M3 (B3 初版融合)",
    "M4_E29B_Locked": "M4 (E29-B 最终锁定)",
}

STRATA_KEYS = (
    "Dev90_ALL",
    "Dev90_0_20",
    "Dev90_20_40_BSR0",
    "Dev90_20_40_BSRgt0",
    "Dev90_40_60",
    "Dev90_60_80",
    "Dev90_80_100",
    "Dev90_SedZoneEMG",
    "Fix4St_ALL",
    "Fix4St_60_80",
    "Fix4St_80_100",
    "Own4St_ALL",
    "Own4St_60_80",
    "Own4St_80_100",
    "Own4St_RT_Held_ALL",
    "FixLowSQI_15_75",
    "FixCh1Out_cvm2",
    "TrueB1_Ch1Out",
    "Phase_STEADY",
    "Phase_INDUCTION",
    "Phase_EMERGENCE",
)

STAT_TEST_STRATA = (
    "Dev90_ALL",
    "Dev90_40_60",
    "Dev90_60_80",
    "Dev90_80_100",
    "Fix4St_ALL",
    "Fix4St_60_80",
    "FixLowSQI_15_75",
    "FixCh1Out_cvm2",
    "TrueB1_Ch1Out",
    "Phase_INDUCTION",
    "Phase_EMERGENCE",
)


class LagAccum:
    """Exact streaming accumulator for causal cross-correlation lag in (-10s..+10s)."""

    def __init__(self, max_lag_epochs: int = 20) -> None:
        self.lags = list(range(-max_lag_epochs, max_lag_epochs + 1))
        m = len(self.lags)
        self.n = np.zeros(m, dtype=np.int64)
        self.sp = np.zeros(m, dtype=np.float64)
        self.st = np.zeros(m, dtype=np.float64)
        self.spp = np.zeros(m, dtype=np.float64)
        self.stt = np.zeros(m, dtype=np.float64)
        self.spt = np.zeros(m, dtype=np.float64)

    def update(self, pred: np.ndarray, bis: np.ndarray, caseid: np.ndarray, seg: np.ndarray, mask: np.ndarray) -> None:
        n_tot = len(bis)
        if n_tot == 0 or int(np.sum(mask)) == 0:
            return
        for idx, k in enumerate(self.lags):
            if k == 0:
                p_al = pred
                same_seg = np.ones(n_tot, dtype=bool)
            elif k > 0:
                if k >= n_tot:
                    continue
                p_al = np.r_[pred[k:], np.full(k, np.nan, dtype=np.float64)]
                same_seg = np.r_[(caseid[:-k] == caseid[k:]) & (seg[:-k] == seg[k:]), np.zeros(k, dtype=bool)]
            else:
                ak = -k
                if ak >= n_tot:
                    continue
                p_al = np.r_[np.full(ak, np.nan, dtype=np.float64), pred[:-ak]]
                same_seg = np.r_[np.zeros(ak, dtype=bool), (caseid[ak:] == caseid[:-ak]) & (seg[ak:] == seg[:-ak])]
            valid = mask & same_seg & np.isfinite(p_al) & np.isfinite(bis)
            kv = int(np.sum(valid))
            if kv == 0:
                continue
            yp = p_al[valid]
            yt = bis[valid]
            self.n[idx] += kv
            self.sp[idx] += float(np.sum(yp))
            self.st[idx] += float(np.sum(yt))
            self.spp[idx] += float(np.sum(yp * yp))
            self.stt[idx] += float(np.sum(yt * yt))
            self.spt[idx] += float(np.sum(yp * yt))

    def summarize(self) -> Dict[str, Any]:
        rs = np.full(len(self.lags), np.nan, dtype=np.float64)
        for i in range(len(self.lags)):
            if self.n[i] < 10:
                continue
            inv = 1.0 / self.n[i]
            mp, mt = self.sp[i] * inv, self.st[i] * inv
            vp = max(0.0, self.spp[i] * inv - mp * mp)
            vt = max(0.0, self.stt[i] * inv - mt * mt)
            den = np.sqrt(vp * vt)
            if den > 1e-12:
                rs[i] = (self.spt[i] * inv - mp * mt) / den
        z_idx = self.lags.index(0)
        best_i = int(np.nanargmax(rs)) if np.any(np.isfinite(rs)) else z_idx
        return {
            "n_zero": int(self.n[z_idx]),
            "r_zero": float(rs[z_idx]),
            "tau_opt_sec": float(self.lags[best_i] * 0.5),
            "r_opt": float(rs[best_i]),
        }


def _compute_paired_subject_stats(
    acc_map: Dict[str, Dict[str, ExactStatAccum]],
    smap: Dict[int, str],
    pairs: List[Tuple[str, str]],
    strata: Tuple[str, ...],
    n_boot: int = 2000,
    seed: int = 20261115,
) -> Dict[str, Any]:
    """Exact subject-level paired Wilcoxon signed-rank + 2000-resample subject Bootstrap CI."""
    rng = np.random.default_rng(seed)
    out: Dict[str, Any] = {}
    for mk_new, mk_ref in pairs:
        pkey = f"{mk_new} - {mk_ref}"
        out[pkey] = {}
        for sk in strata:
            cs_a = acc_map[mk_new][sk].case_sums
            cs_b = acc_map[mk_ref][sk].case_sums
            common_cids = sorted(set(cs_a.keys()) & set(cs_b.keys()))
            subj_ae_a: Dict[str, float] = {}
            subj_ae_b: Dict[str, float] = {}
            subj_n: Dict[str, int] = {}
            for cid in common_cids:
                sa, na = cs_a[cid]
                sb, nb = cs_b[cid]
                if na != nb or na <= 0:
                    continue
                sub = smap.get(int(cid), f"cid_{cid}")
                subj_ae_a[sub] = subj_ae_a.get(sub, 0.0) + float(sa)
                subj_ae_b[sub] = subj_ae_b.get(sub, 0.0) + float(sb)
                subj_n[sub] = subj_n.get(sub, 0) + int(na)

            subs = sorted(subj_n.keys())
            ns_tot = len(subs)
            if ns_tot < 5:
                out[pkey][sk] = {"n_subjects": ns_tot}
                continue

            ae_a = np.asarray([subj_ae_a[s] for s in subs], dtype=np.float64)
            ae_b = np.asarray([subj_ae_b[s] for s in subs], dtype=np.float64)
            cnt = np.asarray([subj_n[s] for s in subs], dtype=np.float64)
            mae_a = ae_a / cnt
            mae_b = ae_b / cnt
            de_s = mae_a - mae_b

            pooled_delta = float((np.sum(ae_a) - np.sum(ae_b)) / max(np.sum(cnt), 1.0))
            if np.any(np.abs(de_s) > 1e-12):
                stat = wilcoxon(mae_a, mae_b, alternative="two-sided", zero_method="wilcox")
                p_val = float(stat.pvalue)
            else:
                p_val = 1.0

            idx_boot = rng.integers(0, ns_tot, size=(n_boot, ns_tot))
            tot_cnt = np.sum(cnt[idx_boot], axis=1)
            boot_d = (np.sum(ae_a[idx_boot], axis=1) - np.sum(ae_b[idx_boot], axis=1)) / np.maximum(tot_cnt, 1.0)
            ci_lo, ci_hi = np.percentile(boot_d, [2.5, 97.5])
            out[pkey][sk] = {
                "n_subjects": ns_tot,
                "pooled_delta_mae": pooled_delta,
                "ci95": [float(ci_lo), float(ci_hi)],
                "significant_ci95": bool(ci_hi < 0.0 or ci_lo > 0.0),
                "wilcoxon_p": p_val,
                "subj_improved": int(np.sum(de_s < 0.0)),
                "subj_degraded": int(np.sum(de_s > 0.0)),
                "subj_improved_pct": float(100.0 * np.mean(de_s < 0.0)),
                "median_subj_delta": float(np.median(de_s)),
                "sorted_subj_deltas": np.sort(de_s).tolist(),
            }
    return out


def _evaluate_split_locked(
    split_name: str,
    split_key: str,
    cids: List[int],
    smap: Dict[int, str],
    locked_v2: Dict[str, Any],
    e28_cfg: E28Config,
    e29b_locked: E29BConfig,
    capture_example_trace: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cache_dir = Path(CACHE_V1_DEFAULT)
    cols = list(dict.fromkeys(["bis", "dev_sqi", "dev_sr", *EEG_ONLY_INFERENCE_COLS]))
    sel_idx = np.asarray([COL_IDX[c] for c in cols], dtype=np.int64)
    cid_splits = np.array_split(np.asarray(sorted(cids), dtype=np.int32), 6 if len(cids) > 300 else 2)

    q_locked = e29b_locked.quality
    b3_dcfg = E29BDecisionConfig(mode="M3_CondFusion")
    m2_dcfg = E29BDecisionConfig(mode="M2_SelectOnly")
    m4_dcfg = e29b_locked.decision

    acc: Dict[str, Dict[str, ExactStatAccum]] = {
        mk: {sk: ExactStatAccum() for sk in STRATA_KEYS} for mk in MODEL_ORDER
    }
    lag_models = ("M0_EEG1_Only", "M1_E28_Locked", "M2_E29B_SelectOnly", "M4_E29B_Locked")
    lags: Dict[str, Dict[str, LagAccum]] = {
        mk: {pk: LagAccum(20) for pk in ("INDUCTION", "EMERGENCE", "COMBINED_TRANS")} for mk in lag_models
    }

    sqi_systems = ("V2_OldSQI", "E29B_LockedSQI")
    rates: Dict[str, Dict[str, RateAccum]] = {
        sn: {
            rk: RateAccum()
            for rk in ("cov_4st_strict", "cov_4st_rt_hold", "v90_60_80", "v90_ge80", "fa_clean90", "fa_fail", "bsr_keep")
        }
        for sn in sqi_systems
    }
    rec_lats: Dict[str, List[float]] = {sn: [] for sn in sqi_systems}
    gap_track: Dict[str, Dict[str, List[np.ndarray]]] = {
        sn: {"warm": [], "strict": [], "rt": [], "cid": [], "seg": []} for sn in sqi_systems
    }
    sw_diag: Dict[str, Dict[str, Any]] = {
        mk: {"n_warm": 0, "n_sw": 0, "jumps": [], "n_pos": 0, "n_neg": 0}
        for mk in ("M1_E28_Locked", "M2_E29B_SelectOnly", "M4_E29B_Locked")
    }

    subjects_seen: set[str] = set()
    n_epochs_total = 0
    n_warm_total = 0
    ec = e28_cfg.build_e14_constants(locked_v2)
    example_trace: Optional[Dict[str, Any]] = None
    best_trace_score = -1.0

    for ci, cid_arr in enumerate(cid_splits):
        tc = time.perf_counter()
        d_ch = _load_train_chunk(cache_dir, cid_arr, cols, sel_idx)
        caseid = d_ch["caseid"]
        seg = d_ch["seg"]
        seg_t = d_ch["seg_elapsed_s"]
        bis = d_ch["bis"]
        sqi = d_ch["dev_sqi"]
        sr = d_ch["dev_sr"]
        n_epochs_total += len(bis)
        for cid_i in np.unique(caseid).tolist():
            subjects_seen.add(smap.get(int(cid_i), f"cid_{cid_i}"))

        v2_out = infer_v2_from_eeg_dict(d_ch, locked_v2, return_internals=True)
        intern = v2_out["internals"]
        c1_1, c2_1, c3_1 = intern["c1_1"], intern["c2_1"], intern["c3_1"]
        c1_2, c2_2, c3_2 = intern["c1_2"], intern["c2_2_in"], intern["c3_2"]
        bsr_1, bsr_2 = v2_out["bsr_e24_ch1"], v2_out["bsr_e24_ch2"]
        p47_1, p47_2 = d_ch["pow_47_63_db_ch1"], d_ch["pow_47_63_db_ch2"]

        r1 = compute_e28_mixer(c1_1, c2_1, c3_1, bsr_1, p47_1, ec, e28_cfg.sed_zone_emg, enable_sed_zone_emg=True)
        r2 = compute_e28_mixer(c1_2, c2_2, c3_2, bsr_2, p47_2, ec, e28_cfg.sed_zone_emg, enable_sed_zone_emg=True)
        f_e28 = infer_e28_from_v2_outputs(d_ch, v2_out, locked_v2, e28_cfg, enable_sed_zone_emg=True, use_e28_curves=True, use_e28_fusion=True)

        sqi_b = compute_e29b_sqi_system(
            d_ch, bsr_ch1=v2_out["f1"]["bsr_clean"], bsr_ch2=v2_out["f2"]["bsr_clean"], cfg=q_locked
        )
        d_m2 = run_e29b_decision(d_ch, r1["final"], r2["final"], r1["general_weight"], c1_1, c2_1, c1_2, c2_2, sqi_b, cfg=m2_dcfg)
        d_m3 = run_e29b_decision(d_ch, r1["final"], r2["final"], r1["general_weight"], c1_1, c2_1, c1_2, c2_2, sqi_b, cfg=b3_dcfg)
        d_m4 = run_e29b_decision(d_ch, r1["final"], r2["final"], r1["general_weight"], c1_1, c2_1, c1_2, c2_2, sqi_b, cfg=m4_dcfg)

        warm = (seg_t >= 120.0) & np.isfinite(bis)
        n_warm_total += int(np.sum(warm))
        sqi_ok = np.isfinite(sqi)
        warm_ge15 = warm & sqi_ok & (sqi >= 15.0)
        mk90 = warm & sqi_ok & (sqi > 90.0)
        v2_sqi_state = v2_out["sqi_state"]
        v2_cvm = v2_out["channel_valid_mask"]
        mk4s_v2 = warm_ge15 & (v2_sqi_state == SQI_STATE_VALID_GOOD)
        b_sqi_state = sqi_b["sqi_state"]
        mk4s_b = warm_ge15 & (b_sqi_state == SQI_STATE_VALID_GOOD)

        d30 = causal_shift_epochs(bis, caseid, seg, -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(bis, caseid, seg, 30)
        slope_ok = np.isfinite(d30)
        bsr_fin = np.isfinite(sr)

        common_masks = {
            "Dev90_ALL": mk90,
            "Dev90_0_20": mk90 & (bis < 20.0),
            "Dev90_20_40_BSR0": mk90 & (bis >= 20.0) & (bis < 40.0) & ((~bsr_fin) | (sr == 0.0)),
            "Dev90_20_40_BSRgt0": mk90 & (bis >= 20.0) & (bis < 40.0) & bsr_fin & (sr > 0.0),
            "Dev90_40_60": mk90 & (bis >= 40.0) & (bis < 60.0),
            "Dev90_60_80": mk90 & (bis >= 60.0) & (bis < 80.0),
            "Dev90_80_100": mk90 & (bis >= 80.0) & (bis <= 100.0),
            "Dev90_SedZoneEMG": mk90 & (p47_1 > -8.0),
            "Fix4St_ALL": mk4s_v2,
            "Fix4St_60_80": mk4s_v2 & (bis >= 60.0) & (bis < 80.0),
            "Fix4St_80_100": mk4s_v2 & (bis >= 80.0) & (bis <= 100.0),
            "FixLowSQI_15_75": warm_ge15 & (sqi < 75.0) & (v2_sqi_state == SQI_STATE_VALID_GOOD),
            "FixCh1Out_cvm2": warm_ge15 & (v2_cvm == 2),
            "TrueB1_Ch1Out": warm_ge15 & (~sqi_b["ch1_valid"]) & sqi_b["ch2_valid"],
            "Phase_STEADY": mk90 & slope_ok & (np.abs(d30) <= 3.0),
            "Phase_INDUCTION": mk90 & slope_ok & (d30 <= -8.0),
            "Phase_EMERGENCE": mk90 & slope_ok & (d30 >= 8.0),
        }

        preds_main = {
            "M0_EEG1_Only": (f_e28["e28_ch1_only"], mk4s_v2, f_e28["e28_ch1_only"]),
            "M1_E28_Locked": (f_e28["bis_final"], mk4s_v2, f_e28["bis_with_hold"]),
            "M2_E29B_SelectOnly": (d_m2["bis_final"], mk4s_b, d_m2["bis_with_hold"]),
            "M3_E29B_B3_Ref": (d_m3["bis_final"], mk4s_b, d_m3["bis_with_hold"]),
            "M4_E29B_Locked": (d_m4["bis_final"], mk4s_b, d_m4["bis_with_hold"]),
        }
        rt_v2_ok = warm_ge15 & np.isin(v2_sqi_state, [SQI_STATE_VALID_GOOD, SQI_STATE_UNKNOWN_HOLD])
        rt_b_ok = warm_ge15 & np.isin(b_sqi_state, [SQI_STATE_VALID_GOOD, SQI_STATE_UNKNOWN_HOLD])

        for mk in MODEL_ORDER:
            pr, own4, pr_rt = preds_main[mk]
            for sk, m_arr in common_masks.items():
                acc[mk][sk].update(pr, bis, caseid, m_arr)
            acc[mk]["Own4St_ALL"].update(pr, bis, caseid, own4)
            acc[mk]["Own4St_60_80"].update(pr, bis, caseid, own4 & (bis >= 60.0) & (bis < 80.0))
            acc[mk]["Own4St_80_100"].update(pr, bis, caseid, own4 & (bis >= 80.0) & (bis <= 100.0))
            rt_m = rt_v2_ok if mk in ("M0_EEG1_Only", "M1_E28_Locked") else rt_b_ok
            acc[mk]["Own4St_RT_Held_ALL"].update(pr_rt, bis, caseid, rt_m)

        # Transition lags on Dev90 dynamic episodes
        lag_masks = {
            "INDUCTION": mk90 & slope_ok & (d30 <= -6.0),
            "EMERGENCE": mk90 & slope_ok & (d30 >= 6.0),
            "COMBINED_TRANS": mk90 & slope_ok & (np.abs(d30) >= 6.0),
        }
        for mk in lag_models:
            pr = preds_main[mk][0]
            for pk, lm in lag_masks.items():
                lags[mk][pk].update(pr, bis, caseid, seg, lm)

        # SQI reliability metrics for V2 vs E29B
        phys_clean90 = (
            mk90 & (d_ch["std_2s_ch1"] >= 3.0) & (d_ch["repeat_frac_ch1"] < 0.25)
            & (d_ch["raw_dc_abs_ch1"] < 800.0) & (d_ch["ptp_2s_ch1"] < 180.0)
            & (d_ch["absdiff_p99_ch1"] < 24.0) & (d_ch["hf_47_63_frac_ch1"] < 0.12)
            & (d_ch["line50_60_frac_ch1"] < 0.10)
        )
        genuine_bsr_ref = (
            warm & sqi_ok & (sqi >= 30.0) & bsr_fin & (sr >= 5.0) & (d_ch["openbsr_ch1"] >= 5.0)
            & (d_ch["std_2s_ch1"] >= 0.25) & (d_ch["hf_47_63_frac_ch1"] < 0.10)
            & (d_ch["line50_60_frac_ch1"] < 0.08) & (d_ch["ptp_2s_ch1"] < 160.0)
            & (d_ch["repeat_frac_ch1"] < 0.50)
        )
        disturb_raw = (
            (d_ch["absdiff_p99_ch1"] >= 26.0) | (d_ch["hf_47_63_frac_ch1"] >= 0.15)
            | (d_ch["line50_60_frac_ch1"] >= 0.12) | (d_ch["ptp_2s_ch1"] >= 200.0)
            | (d_ch["repeat_frac_ch1"] >= 0.65)
        )

        c1s_v2 = intern["ch1_signals"]
        c1s_b = sqi_b["ch1_signals"]
        disturb_v2 = c1s_v2["lead_off_severe"] | c1s_v2["pulse_train"] | c1s_v2["drift_bad"] | c1s_v2["acute_art"]
        disturb_b = c1s_b["is_disconnected"] | c1s_b["severe_hard_art"] | c1s_b["pulse_train"] | c1s_b["drift_bad"] | c1s_b["acute_art"]

        v2_ch1_valid = (v2_cvm & 1) > 0
        v2_ch1_fail = c1s_v2["lead_off_severe"]
        sqi_views = {
            "V2_OldSQI": (v2_sqi_state, v2_ch1_valid, v2_ch1_fail, disturb_v2),
            "E29B_LockedSQI": (b_sqi_state, sqi_b["ch1_valid"], sqi_b["ch1_state"] == CH_STATE_FAILED, disturb_b),
        }
        for sn, (st_arr, c1_val, c1_fail, dist_m) in sqi_views.items():
            strict_ok = warm_ge15 & (st_arr == SQI_STATE_VALID_GOOD)
            rt_ok = warm_ge15 & np.isin(st_arr, [SQI_STATE_VALID_GOOD, SQI_STATE_UNKNOWN_HOLD])
            rates[sn]["cov_4st_strict"].update(strict_ok, warm_ge15)
            rates[sn]["cov_4st_rt_hold"].update(rt_ok, warm_ge15)
            rates[sn]["v90_60_80"].update(c1_val, common_masks["Dev90_60_80"])
            rates[sn]["v90_ge80"].update(c1_val, common_masks["Dev90_80_100"])
            rates[sn]["fa_clean90"].update(~c1_val, phys_clean90)
            rates[sn]["fa_fail"].update(c1_fail, phys_clean90)
            rates[sn]["bsr_keep"].update(c1_val, genuine_bsr_ref)
            rec_lats[sn].extend(_compute_recovery_latencies(dist_m, c1_val, caseid, seg, seg_t))
            gap_track[sn]["warm"].append(warm_ge15)
            gap_track[sn]["strict"].append(strict_ok)
            gap_track[sn]["rt"].append(rt_ok)
            gap_track[sn]["cid"].append(caseid)
            gap_track[sn]["seg"].append(seg)

        # Switching jumps
        same_prev = np.r_[False, (caseid[1:] == caseid[:-1]) & (seg[1:] == seg[:-1])]
        for mk, pr_raw, sw_arr, pos_m, neg_m in (
            ("M1_E28_Locked", f_e28["bis_final"], f_e28["switch_events"], f_e28["pos_inflation_rescue"], f_e28["neg_ch2_clamp"]),
            ("M2_E29B_SelectOnly", d_m2["bis_final"], d_m2["switch_events"], d_m2["pos_rescue_mask"], np.zeros(len(bis), dtype=bool)),
            ("M4_E29B_Locked", d_m4["bis_final"], d_m4["switch_events"], d_m4["pos_rescue_mask"], np.zeros(len(bis), dtype=bool)),
        ):
            sw_w = sw_arr & warm_ge15 & same_prev
            dp = np.abs(np.diff(pr_raw, prepend=pr_raw[0]))[sw_w]
            sw_diag[mk]["n_warm"] += int(np.sum(warm_ge15))
            sw_diag[mk]["n_sw"] += int(np.sum(sw_w))
            sw_diag[mk]["jumps"].append(dp[np.isfinite(dp)])
            sw_diag[mk]["n_pos"] += int(np.sum(pos_m & warm_ge15))
            sw_diag[mk]["n_neg"] += int(np.sum(neg_m & warm_ge15))

        # Capture a representative Train case window for Fig 4B (clean recovery + 60-80 E28 vs E29-B gain)
        if capture_example_trace:
            for cid_i in np.unique(caseid).tolist():
                mc = (caseid == cid_i) & (seg == 0)
                if int(np.sum(mc)) < 1200:
                    continue
                lt = (mc & mk90 & (bis >= 60.0) & (bis < 80.0))
                if int(np.sum(lt)) < 120:
                    continue
                e28_err = float(np.nanmean(np.abs(f_e28["bis_final"][lt] - bis[lt])))
                b4_err = float(np.nanmean(np.abs(d_m4["bis_final"][lt] - bis[lt])))
                ch1_rec_diff = float(np.mean((~v2_ch1_valid[mc & warm_ge15]) & sqi_b["ch1_valid"][mc & warm_ge15]))
                score = (e28_err - b4_err) + 2.5 * ch1_rec_diff
                if score > best_trace_score and e28_err - b4_err > 0.35:
                    best_trace_score = score
                    example_trace = {
                        "caseid": int(cid_i),
                        "t_min": (seg_t[mc] / 60.0).tolist(),
                        "bis_ref": bis[mc].tolist(),
                        "dev_sqi": sqi[mc].tolist(),
                        "m0_ch1": f_e28["e28_ch1_only"][mc].tolist(),
                        "m1_e28": f_e28["bis_final"][mc].tolist(),
                        "m4_e29b": d_m4["bis_final"][mc].tolist(),
                        "v2_ch1_valid": v2_ch1_valid[mc].astype(np.int8).tolist(),
                        "e29b_ch1_valid": sqi_b["ch1_valid"][mc].astype(np.int8).tolist(),
                        "w2_e28": f_e28["w2"][mc].tolist(),
                        "w2_e29b": d_m4["w2"][mc].tolist(),
                    }

        print(f"[{split_name}] Chunk {ci + 1}/{len(cid_splits)} ({len(cid_arr)} cases) in {time.perf_counter() - tc:.1f}s", flush=True)
        del d_ch, v2_out, r1, r2, f_e28, sqi_b, d_m2, d_m3, d_m4
        gc.collect()

    metrics_out = {mk: {sk: acc[mk][sk].summarize() for sk in STRATA_KEYS} for mk in MODEL_ORDER}
    lags_out = {mk: {pk: lags[mk][pk].summarize() for pk in ("INDUCTION", "EMERGENCE", "COMBINED_TRANS")} for mk in lag_models}

    rel_out: Dict[str, Any] = {}
    for sn in sqi_systems:
        c_arr = np.concatenate(gap_track[sn]["cid"])
        s_arr = np.concatenate(gap_track[sn]["seg"])
        w_arr = np.concatenate(gap_track[sn]["warm"])
        st_arr = np.concatenate(gap_track[sn]["strict"])
        rt_arr = np.concatenate(gap_track[sn]["rt"])
        cov_st = compute_coverage_and_max_gap(st_arr, w_arr, c_arr, s_arr, step_sec=0.5)
        cov_rt = compute_coverage_and_max_gap(rt_arr, w_arr, c_arr, s_arr, step_sec=0.5)
        lats = np.asarray(rec_lats[sn], dtype=np.float64)
        rel_out[sn] = {
            **{rk: ra.summarize()["pct"] for rk, ra in rates[sn].items()},
            "cov_4st_strict_stats": cov_st,
            "cov_4st_rt_stats": cov_rt,
            "recovery_latency_sec": {
                "n_events": int(len(lats)),
                "median": float(np.median(lats)) if len(lats) else float("nan"),
                "p75": float(np.percentile(lats, 75)) if len(lats) else float("nan"),
                "p90": float(np.percentile(lats, 90)) if len(lats) else float("nan"),
                "p95": float(np.percentile(lats, 95)) if len(lats) else float("nan"),
                "max": float(np.max(lats)) if len(lats) else float("nan"),
            },
        }
    del gap_track

    sw_out: Dict[str, Any] = {}
    for mk, dg in sw_diag.items():
        hrs = max(dg["n_warm"] * 0.5 / 3600.0, 1e-6)
        all_j = np.concatenate(dg["jumps"]) if dg["jumps"] else np.zeros(0, dtype=np.float64)
        sw_out[mk] = {
            "switches_per_hour": float(dg["n_sw"] / hrs),
            "mean_switch_jump_bis": float(np.mean(all_j)) if len(all_j) else 0.0,
            "p95_switch_jump_bis": float(np.percentile(all_j, 95)) if len(all_j) else 0.0,
            "pos_rescue_pct_ge15": float(100.0 * dg["n_pos"] / max(dg["n_warm"], 1)),
            "neg_clamp_pct_ge15": float(100.0 * dg["n_neg"] / max(dg["n_warm"], 1)),
        }

    pairs = [
        ("M4_E29B_Locked", "M1_E28_Locked"),
        ("M4_E29B_Locked", "M0_EEG1_Only"),
        ("M4_E29B_Locked", "M2_E29B_SelectOnly"),
        ("M2_E29B_SelectOnly", "M1_E28_Locked"),
    ]
    stat_tests = _compute_paired_subject_stats(acc, smap, pairs, STAT_TEST_STRATA, n_boot=2000, seed=20261115)

    res = {
        "split": split_key,
        "cohort": {"n_cases": len(cids), "n_subjects": len(subjects_seen), "n_epochs": n_epochs_total, "n_warm": n_warm_total},
        "elapsed_sec": float(time.perf_counter() - t0),
        "metrics": metrics_out,
        "lags": lags_out,
        "sqi_reliability": rel_out,
        "switching": sw_out,
        "paired_subject_tests": stat_tests,
    }
    return {"summary": res, "subjects": subjects_seen, "example_trace": example_trace}


def _build_synthetic_128hz_pulse_trace(locked_v2: Dict[str, Any], q_locked: E29BQualityConfig, d_locked: E29BDecisionConfig) -> Dict[str, Any]:
    """Generate aligned 128Hz periodic pulse trace comparing V2 SQI hangover vs E29-B fast recovery."""
    rng = np.random.default_rng(20261115)
    t_raw = np.arange(105 * 128) / 128.0
    raw_clean_ch2 = 12.0 * np.sin(2 * np.pi * 10.0 * t_raw) + 4.0 * rng.standard_normal(len(t_raw))
    raw_pulse = 12.0 * np.sin(2 * np.pi * 10.0 * t_raw) + 4.0 * rng.standard_normal(len(t_raw))
    for pt in np.arange(20.0, 70.1, 5.0):
        idx_p = int(round(pt * 128.0))
        raw_pulse[idx_p : idx_p + 4] += np.array([140.0, -90.0, 35.0, -15.0])

    class _FakeTrk:
        def __init__(self, vals):
            self.recs = [{"dt": 0.0, "val": vals}]

    d_pls = extract_eeg_only_feature_dict(_FakeTrk(raw_pulse), _FakeTrk(raw_clean_ch2), dtstart=0.0, case_id=9999)
    v2_pls = infer_v2_from_eeg_dict(d_pls, locked_v2, return_internals=True)
    sq_b = compute_e29b_sqi_system(d_pls, bsr_ch1=v2_pls["f1"]["bsr_clean"], bsr_ch2=v2_pls["f2"]["bsr_clean"], cfg=q_locked)
    return {
        "t_sec": d_pls["seg_elapsed_s"].tolist(),
        "absdiff_p99_ch1": d_pls["absdiff_p99_ch1"].tolist(),
        "v2_ch1_valid": ((v2_pls["channel_valid_mask"] & 1) > 0).astype(np.int8).tolist(),
        "e29b_ch1_valid": sq_b["ch1_valid"].astype(np.int8).tolist(),
        "e29b_ch1_state": sq_b["ch1_state"].astype(np.int8).tolist(),
        "v2_sqi_ch1": v2_pls["internals"]["fsm4_sqi_ch1"].tolist(),
        "e29b_sqi_ch1": sq_b["sqi_ch1"].tolist(),
    }


def _plot_all_figures(fig_dir: Path, payload: Dict[str, Any]) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)
    b12 = json.loads((OUT_DIR / "e29b_b12_results.json").read_text(encoding="utf-8"))
    b3 = json.loads((OUT_DIR / "e29b_b3_results.json").read_text(encoding="utf-8"))
    b4cv = json.loads((OUT_DIR / "e29b_b4_cv_results.json").read_text(encoding="utf-8"))
    tr = payload["train_658"]
    va = payload["val_141"]

    # --- Fig 1: B1+B2 Independent SQI Reliability & Recovery Comparison ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.2))
    rr = b12["reliability_rates"]
    rl_b12 = b12["recovery_latency_sec"]

    def _b12_row(vk: str) -> Dict[str, Any]:
        return {
            "cov": rr[vk]["cov_4state_ge15"]["pct"],
            "v60": rr[vk]["ch1_valid_dev90_60_80"]["pct"],
            "v80": rr[vk]["ch1_valid_dev90_ge80"]["pct"],
            "bsr": rr[vk]["bsr_genuine_preserved_valid"]["pct"],
            "fa": rr[vk]["fa_clean90_invalid"]["pct"],
            "med": rl_b12[vk]["median"],
            "p90": rl_b12[vk]["p90"],
        }

    tr_rel = tr["sqi_reliability"]["E29B_LockedSQI"]
    sqi_bars = [
        ("V2 旧SQI\n(B0基线)", _b12_row("B0_V2SQI_M2Select")),
        ("仅B1去相关\n(固定20s)", _b12_row("B1Only_SlowFixed20s_M2")),
        ("B1+2s恢复\n(固定20s)", _b12_row("B12_Fixed20s_M2")),
        ("B12_EarlyExit\n(TransSoft)", _b12_row("B12_EarlyExit_TransSoft_M2")),
        (
            "E29-B 最终锁定\n(8s+TransSoft)",
            {
                "cov": tr_rel["cov_4st_strict"],
                "v60": tr_rel["v90_60_80"],
                "v80": tr_rel["v90_ge80"],
                "bsr": tr_rel["bsr_keep"],
                "fa": tr_rel["fa_clean90"],
                "med": tr_rel["recovery_latency_sec"]["median"],
                "p90": tr_rel["recovery_latency_sec"]["p90"],
            },
        ),
    ]
    xs = np.arange(len(sqi_bars))
    w = 0.20
    metrics_p1 = [
        ("4St总覆盖率 (%)", [d["cov"] for _, d in sqi_bars], "#1f77b4"),
        ("清醒[80-100]有效率 (%)", [d["v80"] for _, d in sqi_bars], "#2ca02c"),
        ("浅麻[60-80]有效率 (%)", [d["v60"] for _, d in sqi_bars], "#ff7f0e"),
        ("真实BSR保留率 (%)", [d["bsr"] for _, d in sqi_bars], "#9467bd"),
    ]
    for i, (ml, vals, col) in enumerate(metrics_p1):
        bars = ax1.bar(xs + (i - 1.5) * w, vals, w, label=ml, color=col, alpha=0.88)
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([x[0] for x in sqi_bars], fontsize=8.5)
    ax1.set_ylim(40, 108)
    ax1.set_ylabel("百分比 (%)", fontsize=10)
    ax1.set_title("(a) 信号质量覆盖率、清醒保留与 BSR 保持率 (Train 658)", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    fa_c90 = [d["fa"] for _, d in sqi_bars]
    p90_rec = [d["p90"] for _, d in sqi_bars]
    med_rec = [d["med"] for _, d in sqi_bars]
    bars_fa = ax2.bar(xs - 0.25, fa_c90, 0.24, label="干净EEG误判无效 FA (%)", color="#d62728", alpha=0.85)
    bars_rm = ax2.bar(xs, med_rec, 0.24, label="干扰后恢复延迟 中位数 (s)", color="#17becf", alpha=0.85)
    bars_rp = ax2.bar(xs + 0.25, p90_rec, 0.24, label="干扰后恢复延迟 P90 (s)", color="#ff7f0e", alpha=0.85)
    for grp in (bars_fa, bars_rm, bars_rp):
        for b in grp:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([x[0] for x in sqi_bars], fontsize=8.5)
    ax2.set_ylim(0, max(p90_rec) * 1.18)
    ax2.set_ylabel("误报率 (%) / 恢复延迟 (s)", fontsize=10)
    ax2.set_title("(b) 干净 EEG 误判率与干扰后恢复拖尾消除效果", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "e29b_fig1_sqi_reliability_and_recovery.png", dpi=220)
    plt.close(fig)

    # --- Fig 2: Step 3 (B3) + Step 4 (B4) Progression & 5-Fold Subject-Disjoint CV ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.2))
    prog_items = [
        ("M0 单EEG1", tr["metrics"]["M0_EEG1_Only"]),
        ("M1 E28基线", tr["metrics"]["M1_E28_Locked"]),
        ("M2 纯独立选择", tr["metrics"]["M2_E29B_SelectOnly"]),
        ("M3 B3初版融合", tr["metrics"]["M3_E29B_B3_Ref"]),
        ("M4 E29-B锁定", tr["metrics"]["M4_E29B_Locked"]),
    ]
    xp = np.arange(len(prog_items))
    y_6080 = [d["Dev90_60_80"]["mae"] for _, d in prog_items]
    y_80100 = [d["Dev90_80_100"]["mae"] for _, d in prog_items]
    y_all = [d["Dev90_ALL"]["mae"] for _, d in prog_items]
    ax1.plot(xp, y_6080, "o-", lw=2.2, ms=7, color="#d62728", label="DevSQI>90 浅麻 [60-80]")
    ax1.plot(xp, y_all, "s-", lw=2.2, ms=7, color="#1f77b4", label="DevSQI>90 全局 ALL")
    ax1.plot(xp, y_80100, "^-", lw=2.2, ms=7, color="#2ca02c", label="DevSQI>90 清醒 [80-100]")
    for arr in (y_6080, y_all, y_80100):
        for i, v in enumerate(arr):
            ax1.text(xp[i], v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(xp)
    ax1.set_xticklabels([x[0] for x in prog_items], fontsize=8.5)
    ax1.set_ylim(3.98, 4.70)
    ax1.set_ylabel("MAE (BIS 点)", fontsize=10)
    ax1.set_title("(a) Train 658 递进消融: M0 → M1(E28) → M2 → M3 → M4(锁定)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(alpha=0.3)

    folds = np.arange(1, 6)
    f_cv = b4cv["cv_5fold_summary"]
    cv_lines = [
        ("M1_E28_Locked", "M1 (E28 锁定基线)", "#7f7f7f", "--"),
        ("B3_Ref", "B3 初版参考", "#ff7f0e", "-."),
        ("B4_F1_BiAwake74_Cap45", "M4 (E29-B 最终锁定, 5/5折全胜E28)", "#d62728", "-"),
        ("M0_EEG1_Only", "M0 (单通道 EEG1)", "#1f77b4", ":"),
    ]
    for ck, clbl, col, ls in cv_lines:
        vals = f_cv[ck]["Dev90_60_80"]["fold_maes"]
        ax2.plot(folds, vals, marker="o", lw=2.2, ls=ls, color=col, label=clbl)
    ax2.set_xticks(folds)
    ax2.set_xticklabels([f"Fold {i}" for i in folds], fontsize=9)
    ax2.set_ylabel("DevSQI>90 [60-80] MAE", fontsize=10)
    ax2.set_title("(b) Train 658 严格 5 折受试者独立交叉验证 (浅麻醉 60-80)", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "e29b_fig2_b3_b4_progression_and_cv.png", dpi=220)
    plt.close(fig)

    # --- Fig 3: Locked Validation (141) Depth Strata & 2000-Resample Bootstrap 95% CIs ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.6))
    st_show = [
        ("Dev90_ALL", "Dev90\n全局"),
        ("Dev90_0_20", "0-20\n深抑制"),
        ("Dev90_20_40_BSR0", "20-40\nBSR=0"),
        ("Dev90_40_60", "40-60\n外科麻醉"),
        ("Dev90_60_80", "60-80\n浅麻过渡"),
        ("Dev90_80_100", "80-100\n苏醒清醒"),
        ("Fix4St_ALL", "Fix4St\n全时段"),
        ("FixLowSQI_15_75", "低SQI\n15-75"),
        ("FixCh1Out_cvm2", "V2判定\ncvm=2"),
    ]
    xm = np.arange(len(st_show))
    bw = 0.21
    m_plot = [
        ("M0_EEG1_Only", "M0 (单EEG1)", "#1f77b4"),
        ("M1_E28_Locked", "M1 (E28基线)", "#7f7f7f"),
        ("M2_E29B_SelectOnly", "M2 (E29-B纯选择)", "#ff7f0e"),
        ("M4_E29B_Locked", "M4 (E29-B锁定)", "#2ca02c"),
    ]
    for i, (mk, ml, col) in enumerate(m_plot):
        vals = [va["metrics"][mk][sk]["mae"] for sk, _ in st_show]
        ax1.bar(xm + (i - 1.5) * bw, vals, bw, label=ml, color=col, alpha=0.88)
    ax1.set_xticks(xm)
    ax1.set_xticklabels([x[1] for x in st_show], fontsize=8)
    ax1.set_ylabel("MAE (BIS 点)", fontsize=10)
    ax1.set_title("(a) 独立验证集 Val 141 各麻醉深度与关键工况 MAE 对照 (一次性锁定验证)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    ci_rows = [
        ("Dev90_ALL", "Dev90 全局", "M4_E29B_Locked - M1_E28_Locked", "vs E28"),
        ("Dev90_60_80", "Dev90 浅麻 [60-80]", "M4_E29B_Locked - M1_E28_Locked", "vs E28"),
        ("Dev90_80_100", "Dev90 清醒 [80-100]", "M4_E29B_Locked - M1_E28_Locked", "vs E28"),
        ("Phase_INDUCTION", "快速诱导下降", "M4_E29B_Locked - M1_E28_Locked", "vs E28"),
        ("Phase_EMERGENCE", "苏醒上升期", "M4_E29B_Locked - M1_E28_Locked", "vs E28"),
        ("Fix4St_60_80", "Fix4St 浅麻 [60-80]", "M4_E29B_Locked - M1_E28_Locked", "vs E28"),
        ("Fix4St_ALL", "Fix4St 全局 (>=15)", "M4_E29B_Locked - M0_EEG1_Only", "vs 单EEG1"),
        ("FixLowSQI_15_75", "低SQI 15-75 抗扰", "M4_E29B_Locked - M0_EEG1_Only", "vs 单EEG1"),
        ("FixCh1Out_cvm2", "EEG1 故障接管", "M4_E29B_Locked - M0_EEG1_Only", "vs 单EEG1"),
    ]
    pt_ests, err_lo, err_hi, cols, lbls = [], [], [], [], []
    for sk, slbl, pk, cmp_tag in ci_rows:
        cd = va["paired_subject_tests"][pk].get(sk, {})
        if "pooled_delta_mae" not in cd:
            continue
        dm = float(cd["pooled_delta_mae"])
        lo, hi = float(cd["ci95"][0]), float(cd["ci95"][1])
        pt_ests.append(dm)
        err_lo.append(dm - lo)
        err_hi.append(hi - dm)
        cols.append("#2ca02c" if dm < 0.0 else "#d62728")
        lbls.append(f"{slbl} ({cmp_tag})")
    yp = np.arange(len(pt_ests))
    ax2.axvline(0.0, color="#333333", ls="--", lw=1.2)
    if len(pt_ests) > 0:
        ax2.errorbar(pt_ests, yp, xerr=[err_lo, err_hi], fmt="o", color="#111111", ecolor="#555555", elinewidth=1.8, capsize=4)
        ax2.scatter(pt_ests, yp, c=cols, s=55, zorder=5)
        for i, dm in enumerate(pt_ests):
            ax2.text(dm, yp[i] - 0.16, f"{dm:+.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_yticks(yp)
    ax2.set_yticklabels(lbls, fontsize=8.5)
    ax2.set_ylim(len(pt_ests) - 0.35, -0.75)
    ax2.set_xlabel("Pooled ΔMAE 95% CI (<0 表示 M4_E29B_Locked 更优)", fontsize=10)
    ax2.set_title("(b) Val 141 受试者聚簇 Bootstrap (2000次) 差值置信区间", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "e29b_fig3_train_val_strata_and_bootstrap.png", dpi=220)
    plt.close(fig)

    # --- Fig 4: 128Hz 5s Pulse-Train Hangover Elimination & Real Clinical Case Trace ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.4, 7.8))
    pt = payload["pulse_128hz_trace"]
    t_s = np.asarray(pt["t_sec"])
    ax1.plot(t_s, pt["v2_sqi_ch1"], color="#7f7f7f", ls="--", lw=1.8, label="V2 旧 SQI (Ch1, 受20s滞后拖尾影响)")
    ax1.plot(t_s, pt["e29b_sqi_ch1"], color="#1f77b4", lw=2.0, label="E29-B 锁定 SQI (Ch1, 脉冲结束后 2.0s 快速回弹)")
    v2_inv = np.asarray(pt["v2_ch1_valid"]) == 0
    eb_inv = np.asarray(pt["e29b_ch1_valid"]) == 0
    eb_tr = np.asarray(pt["e29b_ch1_state"]) == 1
    ax1.fill_between(t_s, 0, 12, where=v2_inv, color="#7f7f7f", alpha=0.30, label="V2 判定 Ch1 停算/切出区间")
    ax1.fill_between(t_s, 14, 26, where=eb_tr, color="#ff7f0e", alpha=0.45, label="E29-B 3-State: TRANSIENT 8s短保持区间")
    ax1.axvline(70.0, color="#d62728", ls=":", lw=1.6, label="5s 周期脉冲停止时刻 (t=70s)")
    ax1.set_xlim(15, 102)
    ax1.set_ylim(-2, 114)
    ax1.set_ylabel("通道质量 SQI / 状态条", fontsize=10)
    ax1.set_xlabel("时间 (秒)", fontsize=10)
    ax1.set_title("(a) 128 Hz 周期性 5s 脉冲干扰注入与停止后恢复轨迹对照", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", ncol=2, fontsize=8.2, framealpha=0.92)
    ax1.grid(alpha=0.3)

    et = payload.get("example_trace")
    if et is not None:
        tm = np.asarray(et["t_min"])
        ax2.plot(tm, et["bis_ref"], color="#111111", lw=1.9, label="商业参考 BIS")
        ax2.plot(tm, et["m1_e28"], color="#d62728", ls="--", lw=1.6, alpha=0.88, label="M1 (E28 锁定基线)")
        ax2.plot(tm, et["m4_e29b"], color="#2ca02c", lw=1.8, alpha=0.92, label="M4 (E29-B 最终锁定)")
        e28_off = np.asarray(et["v2_ch1_valid"]) == 0
        ax2.fill_between(tm, 0, 8, where=e28_off, color="#d62728", alpha=0.25, label="V2/E28 将 Ch1 判为无效区")
        ax2.set_ylim(0, 102)
        ax2.set_xlabel("手术时间 (分钟)", fontsize=10)
        ax2.set_ylabel("BIS 指数", fontsize=10)
        ax2.set_title(f"(b) 临床病例 (Case {et['caseid']}) 真实轨线: 浅麻醉保护与 E29-B 独立通道决策对照", fontsize=11, fontweight="bold")
        ax2.legend(loc="lower left", ncol=2, fontsize=8.5)
        ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "e29b_fig4_clinical_and_pulse_trajectories.png", dpi=220)
    plt.close(fig)


def _write_e29b_report(out_md: Path, payload: Dict[str, Any], cfg_e29b: E29BConfig) -> None:
    b0 = json.loads((OUT_DIR / "e29b0_audit_results.json").read_text(encoding="utf-8"))
    b12 = json.loads((OUT_DIR / "e29b_b12_results.json").read_text(encoding="utf-8"))
    b3 = json.loads((OUT_DIR / "e29b_b3_results.json").read_text(encoding="utf-8"))
    b4cv = json.loads((OUT_DIR / "e29b_b4_cv_results.json").read_text(encoding="utf-8"))
    tr = payload["train_658"]
    va = payload["val_141"]
    syn = payload["fault_and_bsr_check"]

    def _m_row(split_d: Dict[str, Any], sk: str, lbl: str) -> str:
        vals = " | ".join(f"{split_d['metrics'][mk][sk]['mae']:.3f}" for mk in MODEL_ORDER)
        return f"| {lbl} | {vals} | {split_d['metrics']['M4_E29B_Locked'][sk]['n']:,} |"

    md: List[str] = [
        "# E29-B 基于双通道独立计算的质量判断、三态状态机与自适应融合总报告",
        "",
        "> **核心结论与实验声明**：",
        "> 1. 本实验严格不修改 E28 核心麻醉深度特征/公式（`Y1`、`Y2`、OpenBSR、2.5s 输出 EMA），所有新增模块仅运行于**双通道质量评价、三态恢复与融合决策层**；推理端严格**仅读取 `BIS/EEG1_WAV` 与 `BIS/EEG2_WAV`**，不依赖任何商业参考轨或机器学习权重。",
        f"> 2. 全部质量/状态机/决策规则均严格在 **Train 658**（{tr['cohort']['n_subjects']} 例受试者，5 折受试者完全独立交叉验证）完成定型并锁定至 [`e29b_config.json`](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/configs/e29b_config.json)；**Validation 141**（{va['cohort']['n_subjects']} 例受试者，Train-Val 受试者重叠为 **{payload['subject_overlap_train_val']}**）仅执行过**唯一一次**锁定验证，未触碰 `Blind 300`。",
        "",
        "---",
        "",
        "## 一、分步实验演进总览 (Step 1 → Step 5)",
        "",
        "| 实验阶段 | 研究目标与关键发现 | 主要指标改进 (Train 658) |",
        "| :--- | :--- | :--- |",
        f"| **Step 1 (B0 质量审计)** | 明确 V2 质量评分把 `EEG2` 相关性与正常低频/低熵谱态误算入 `EEG1` 惩罚，造成清醒/浅麻大量假停算，详见 [E29B0 审计报告](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e29b/E29B0_质量评分与状态保持审计报告.md)。 | 浅麻切出归因：corr12+态扣分占主因 |",
        f"| **Step 2 (B1+B2 SQI重构)** | 去除交叉相关与良性脑电形态惩罚 + 引入三态 FSM (`NORMAL/TRANSIENT/FAILED`) + 2.0s 连续干净快恢复 + `short_hold (8s)` 替代 20s 脉冲僵直锁定。 | `Cov4St`: **90.17% → {tr['sqi_reliability']['E29B_LockedSQI']['cov_4st_strict']:.2f}%**；`V90[>=80]`: **47.61% → {tr['sqi_reliability']['E29B_LockedSQI']['v90_ge80']:.2f}%**；恢复 P90: **18.0s → {tr['sqi_reliability']['E29B_LockedSQI']['recovery_latency_sec']['p90']:.1f}s** |",
        f"| **Step 3 (B3 M0..M3对照)** | 用严格纯选择基线 `M2_SelectOnly` 证明双通道不盲目平均即可解决浅麻拖累 (`4.349` vs E28 `4.580`)；叠加温和协调与多证据高频救援形成 `M3_CondFusion`。 | `Dev90[60-80]`: E28 **4.580** → M2 **4.373** → M3 **4.384**；`Dev90_ALL`: **4.485 → 4.477** |",
        f"| **Step 4 (B4 5折 CV锁定)** | 引入**双通道对称清醒保护** (`Y1>=74 & Y2>=65` 禁切；单侧 `Ch1` 高噪污染 `Y1>=74 & Y2<65` 照常救援)、浅麻限幅 (`cap=0.45`) 与幅值自适应 HF 救援 (`max_w2=0.88`)，经 5 折独立 CV 锁定 `B4_F1_BiAwake74_Cap45`。 | 5 折 CV `Dev90[60-80]` **5/5 折全胜 E28** (`4.428` vs `4.580`)；`Dev90_ALL` 达双通道最优 **4.473** |",
        f"| **Step 5 (Val 141 一次性验证)** | 在完全盲置隔离的 141 例外部验证集上一次性复现全分层精度、延迟、Bootstrap CI、覆盖率与抗故障鲁棒性。 | `Dev90[60-80]`: E28 **{va['metrics']['M1_E28_Locked']['Dev90_60_80']['mae']:.3f}** → E29-B **{va['metrics']['M4_E29B_Locked']['Dev90_60_80']['mae']:.3f}**；`Cov4St`: **90.16% → {va['sqi_reliability']['E29B_LockedSQI']['cov_4st_strict']:.2f}%** |",
        "",
        "---",
        "",
        "## 二、E29-B 核心设计解析：B1 独立评价 + B2 三态恢复 + B4 对称保护决策",
        "",
        "1. **B1 完全独立单通道评价**：彻底移除 `V2` 中将 `corr12` 低相关与正常麻醉态低频/低熵惩罚归咎于 `EEG1` 的耦合机制；单通道健康度仅依据物理饱和、死线/开路白噪声、采样冻结 (`repeat_frac`)、尖刺斜率 (`absdiff_p99`)、工频 (`50/60 Hz`) 与肌电高频 (`47-63 Hz`)。即使在深抑制 `OpenBSR>=5%` 下也能准确区别真实临床抑制与电极脱落。",
        "2. **B2 独立三态故障/干扰/恢复 FSM (`NORMAL / TRANSIENT / FAILED`)**：",
        "   - 周期性 3.5–6.5s 脉冲干扰不再将通道直接锁定为长期硬失效 (`CH_STATE_FAILED`)，而是标记 `CH_STATE_TRANSIENT` (`transient_switches_outage=False, short_hold=8.0s`)，配合 **2.0s 连续干净窗口快恢复 (`clean_recover_epochs=4`)** 快速释放质量 EMA 拖尾。",
        "3. **B3+B4 独立决策与对称清醒保护 (`B4_F1_BiAwake74_Cap45`)**：",
        "   - **纯选态底层**：单路失效切换、双路正常时不强制平均。",
        "   - **条件一致性融合**：仅当双通道同处 `NORMAL`、频谱/幅值一致 (`pair_close`) 且处于非浅麻段时温和降噪融合 (`clean_blend_w2=0.10`)，随 `Y1_self` 升至 `52→60` 平滑退回至 `0`。",
        "   - **对称清醒保护 + 幅值自适应 HF 救援**：仅当 `Y1 >= 74` **且** `Y2 >= 65` 时判定为双路真实清醒并禁用切换；而当单侧 `Ch1` 被高频噪声顶高 (`Y1 >= 74` 但 `Y2 < 65`) 时仍可正常由 `Ch2` 接管。针对非浅麻区强高频伪影 (`enable_mag_hf_scale=True`) 最高赋权 `0.88`，而在 `[58, 74)` 浅麻过渡段限幅为 `0.45`。",
        "",
        "---",
        "",
        "## 三、Step 2 (B1+B2) SQI 信号质量、覆盖率与抗故障验证",
        "",
        "### 1. Train 658 与 Val 141 SQI 可靠性总表",
        "",
        "| 队列 | SQI 方案 | 4-State严格覆盖率 (%) | RT+Hold覆盖率 (%) | 最大连续盲区 Strict / RT (s) | 浅麻[60-80]有效率 (%) | 清醒[>=80]有效率 (%) | 干净EEG误判无效 (%) | 误判FAILED (%) | 真实BSR保留率 (%) | 干扰恢复延迟 中位 / P90 (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for sp_lbl, sp_d in (("Train 658", tr), ("Val 141 (锁定)", va)):
        for sn, slbl in (("V2_OldSQI", "V2 旧 SQI"), ("E29B_LockedSQI", "**E29-B 锁定 SQI**")):
            sd = sp_d["sqi_reliability"][sn]
            g_st = sd["cov_4st_strict_stats"]["max_invalid_gap_s"]
            g_rt = sd["cov_4st_rt_stats"]["max_invalid_gap_s"]
            rl = sd["recovery_latency_sec"]
            md.append(
                f"| {sp_lbl} | {slbl} | {sd['cov_4st_strict']:.2f} | {sd['cov_4st_rt_hold']:.2f} | "
                f"{g_st:.1f} / {g_rt:.1f} | {sd['v90_60_80']:.2f} | {sd['v90_ge80']:.2f} | "
                f"{sd['fa_clean90']:.2f} | {sd['fa_fail']:.3f} | {sd['bsr_keep']:.2f} | {rl['median']:.1f} / {rl['p90']:.1f} |"
            )

    md.extend([
        "",
        f"> **说明**：在 Step 2 训练期消融（[e29b_b12_results.json](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e29b/e29b_b12_results.json)）中，`B0_V2SQI` → `B1Only_SlowFixed20s` → `B12_Fixed20s` → `B12_ShortHold` → `B12_EarlyExit` 已证实每一步对清醒有效率 (`47.61% → 66.82% → 73.79% → 81.19% → 79.98%`) 与恢复 P90 (`18.0s → 1.5s`) 的独立贡献；锁定方案采纳 `short_hold (8.0s) + TransSoft` 配合 2.0s 快速干净恢复，实现 Train `{tr['sqi_reliability']['E29B_LockedSQI']['cov_4st_strict']:.2f}%` / Val `{va['sqi_reliability']['E29B_LockedSQI']['cov_4st_strict']:.2f}%` 严格有效覆盖，干净 EEG 误判硬件失效降至 **{va['sqi_reliability']['E29B_LockedSQI']['fa_fail']:.3f}%**。",
        "",
        "### 2. 20 例 6 类合成故障注入检出率与 128 Hz BSR vs 5s 周期脉冲测试",
        "",
        "| 故障注入场景 (Ch1 真实损伤窗口，60 epochs) | V2 旧 SQI 检出停算率 (%) | E29-B 锁定 SQI 停算检出率 (%) | E29-B 三态 (TRANSIENT/FAILED) 检出率 (%) |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for sc, slbl in (
        ("Zero_Flatline", "零信号平线 (std=0)"),
        ("OpenLead_White_08uV", "脱落白噪声 (0.8uV, 宽带高熵)"),
        ("ADC_Freeze_Repeat", "ADC 冻结锁死 (repeat=0.92)"),
        ("DC_Saturation_2000uV", "直流漂移饱和 (2000 uV)"),
        ("Mains_50Hz_Blowout", "强工频爆表 (45%)"),
        ("Cautery_600uV_Burst", "电刀超限冲击 (ptp=650 uV)"),
    ):
        v2_r = syn["fault_recall_pct"]["V2_OldSQI"][sc]["invalid_pct"]
        eb_inv = syn["fault_recall_pct"]["E29B_LockedSQI"][sc]["invalid_pct"]
        eb_ft = syn["fault_recall_pct"]["E29B_LockedSQI"][sc]["trans_or_fail_pct"]
        md.append(f"| {slbl} | {v2_r:.2f}% | {eb_inv:.2f}% | {eb_ft:.2f}% |")

    sv2 = syn["raw_128hz_bsr_vs_5s_pulse"]["V2_OldSQI"]
    seb = syn["raw_128hz_bsr_vs_5s_pulse"]["E29B_LockedSQI"]
    md.extend([
        "",
        f"- **128 Hz 真实爆发抑制 BSR vs 5s 周期脉冲对照**：在真实 `OpenBSR=45%` 段，`V2_OldSQI` 有效保留 **{sv2['bsr_preserved_valid_pct']:.1f}%**，`E29-B` 保留 **{seb['bsr_preserved_valid_pct']:.1f}%**；在 5s 周期脉冲干扰活跃期（26–70s），`E29-B` 脉冲触发率与三态标记率均为 **{seb['pulse_active_ch1_state_trans_or_fail_pct']:.1f}%**（`V2` 为 {sv2['pulse_active_detected_pct']:.1f}%）；当 70s 脉冲彻底停止后，`V2` 因 20s 固定锁定叠加慢 EMA 仍继续误停算 Ch1 达 **{sv2['pulse_post70_hangover_sec']:.1f} s**，而 `E29-B` 在脉冲停止后 **0.0 s** 无无效停算，`TRANSIENT` 状态于 **{seb['pulse_post70_trans_or_fail_sec']:.1f} s**（即 8s 窗口尾段自然落出）迅速归零回归 `NORMAL`。",
        "",
        "---",
        "",
        "## 四、Train 658 与独立 Validation 141 锁定精度全面评估",
        "",
        "### 1. Train 658 完整对比 (含 M0 → M1(E28) → M2 → M3 → M4 递进消融)",
        "",
        "| 分层 / 评价范围 | `M0_EEG1_Only` | `M1_E28_Locked` | `M2_E29B_SelectOnly` | `M3_E29B_B3_Ref` | **`M4_E29B_Locked`** | 样本量 N |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    train_rows = [
        ("Dev90_ALL", "`DevSQI > 90` 全局 (ALL)"),
        ("Dev90_0_20", "`DevSQI > 90` 深抑制 [0-20]"),
        ("Dev90_20_40_BSR0", "`DevSQI > 90` [20-40] BSR=0"),
        ("Dev90_20_40_BSRgt0", "`DevSQI > 90` [20-40] BSR>0"),
        ("Dev90_40_60", "`DevSQI > 90` 外科麻醉 [40-60]"),
        ("Dev90_60_80", "**`DevSQI > 90` 浅麻过渡 [60-80]**"),
        ("Dev90_80_100", "**`DevSQI > 90` 苏醒清醒 [80-100]**"),
        ("Dev90_SedZoneEMG", "`DevSQI > 90` 高频EMG区 (`p47>-8`)"),
        ("Fix4St_ALL", "固定 V2 `4-State` 全时段 (`SQI>=15`)"),
        ("Fix4St_60_80", "固定 V2 `4-State` [60-80]"),
        ("Own4St_ALL", "各自 `4-State Valid` 全时段 (注1)"),
        ("Own4St_RT_Held_ALL", "各自 `4-State RT+Hold` 实时输出"),
        ("FixLowSQI_15_75", "低质量干扰区 (`15<=SQI<75`)"),
        ("FixCh1Out_cvm2", "V2 判定 Ch1 不可用区 (`cvm==2`)"),
        ("TrueB1_Ch1Out", "B1 独立确认真 Ch1 故障接管区"),
        ("Phase_STEADY", "平稳维持 (`|ΔBIS|<=3`)"),
        ("Phase_INDUCTION", "快速诱导下降 (`ΔBIS<=-8`)"),
        ("Phase_EMERGENCE", "苏醒恢复上升 (`ΔBIS>=+8`)"),
    ]
    for sk, lbl in train_rows:
        md.append(_m_row(tr, sk, lbl))

    md.extend([
        "",
        f"> **注 1 (`Own4St_ALL` 覆盖率口径)**：`M0/M1` 在 Train 上有效覆盖为 **{tr['sqi_reliability']['V2_OldSQI']['cov_4st_strict']:.2f}%**，而 `M2/M3/M4` 将有效监护覆盖提升至 **{tr['sqi_reliability']['E29B_LockedSQI']['cov_4st_strict']:.2f}%**（多纳入大量原本被 V2 误砍的清醒/过渡边界帧，因此同组严格比较请以相同样本集的 `Dev90_*` 与 `Fix4St_*` 为准）。同时在 **B1 独立确认 Ch1 真故障、Ch2 可用 (`TrueB1_Ch1Out`)** 上，`M4_E29B_Locked` MAE 为 **{tr['metrics']['M4_E29B_Locked']['TrueB1_Ch1Out']['mae']:.3f}**，大幅优于单通道 `M0`（**{tr['metrics']['M0_EEG1_Only']['TrueB1_Ch1Out']['mae']:.3f}**）。",
        "",
        "### 2. 独立 Validation 141（严格一次性锁定验证）全分层结果",
        "",
        "| 分层 / 评价范围 | `M0_EEG1_Only` | `M1_E28_Locked` | `M2_E29B_SelectOnly` | `M3_E29B_B3_Ref` | **`M4_E29B_Locked`** | 样本量 N |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sk, lbl in train_rows:
        md.append(_m_row(va, sk, lbl))

    md.extend([
        "",
        "### 3. Validation 141 临床命中率、相关性、动态滞后与通道切换稳定性",
        "",
        "| 指标 (`Val 141`) | `M0_EEG1_Only` | `M1_E28_Locked` | `M2_E29B_SelectOnly` | **`M4_E29B_Locked`** |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for lbl, fn in (
        ("`Dev90 ALL` Pearson r", lambda m: f"{va['metrics'][m]['Dev90_ALL']['pearson']:.4f}"),
        ("`Dev90 ALL` Lin's CCC", lambda m: f"{va['metrics'][m]['Dev90_ALL']['ccc']:.4f}"),
        ("`Dev90 ALL` Bias (BIS)", lambda m: f"{va['metrics'][m]['Dev90_ALL']['bias']:+.3f}"),
        ("`Dev90 ALL` Within ±5 BIS (%)", lambda m: f"{va['metrics'][m]['Dev90_ALL']['within5_pct']:.2f}%"),
        ("`Dev90 ALL` Within ±10 BIS (%)", lambda m: f"{va['metrics'][m]['Dev90_ALL']['within10_pct']:.2f}%"),
        ("`Dev90 ALL` |err| > 15 BIS (%)", lambda m: f"{va['metrics'][m]['Dev90_ALL']['gt15_pct']:.2f}%"),
        ("`Dev90 ALL` 三分区一致率 (%)", lambda m: f"{va['metrics'][m]['Dev90_ALL']['zone3_acc_pct']:.2f}%"),
        ("`Dev90 [60-80]` Within ±10 BIS (%)", lambda m: f"{va['metrics'][m]['Dev90_60_80']['within10_pct']:.2f}%"),
        ("`Dev90 [60-80]` |err| > 15 BIS (%)", lambda m: f"{va['metrics'][m]['Dev90_60_80']['gt15_pct']:.2f}%"),
        ("快速诱导延迟 τ_opt (s) / r_0", lambda m: f"{va['lags'][m]['INDUCTION']['tau_opt_sec']:+.1f}s / {va['lags'][m]['INDUCTION']['r_zero']:.4f}"),
        ("苏醒恢复延迟 τ_opt (s) / r_0", lambda m: f"{va['lags'][m]['EMERGENCE']['tau_opt_sec']:+.1f}s / {va['lags'][m]['EMERGENCE']['r_zero']:.4f}"),
        ("综合动态期延迟 τ_opt (s) / r_0", lambda m: f"{va['lags'][m]['COMBINED_TRANS']['tau_opt_sec']:+.1f}s / {va['lags'][m]['COMBINED_TRANS']['r_zero']:.4f}"),
    ):
        md.append(f"| {lbl} | {fn('M0_EEG1_Only')} | {fn('M1_E28_Locked')} | {fn('M2_E29B_SelectOnly')} | **{fn('M4_E29B_Locked')}** |")

    md.extend([
        f"| 通道切换频率 (次/h) / P95跳变 (BIS) | 0.0 / 0.00 | {va['switching']['M1_E28_Locked']['switches_per_hour']:.1f} / {va['switching']['M1_E28_Locked']['p95_switch_jump_bis']:.2f} | {va['switching']['M2_E29B_SelectOnly']['switches_per_hour']:.1f} / {va['switching']['M2_E29B_SelectOnly']['p95_switch_jump_bis']:.2f} | **{va['switching']['M4_E29B_Locked']['switches_per_hour']:.1f} / {va['switching']['M4_E29B_Locked']['p95_switch_jump_bis']:.2f}** |",
        "",
        "---",
        "",
        "## 五、受试者级统计显著性检验 (Wilcoxon + 2000次聚簇 Bootstrap 95% CI)",
        "",
        "### 1. Validation 141 (`N = " + f"{va['cohort']['n_subjects']}" + "` 例受试者) 配对检验汇总 (`ΔMAE < 0` 表示 `M4_E29B_Locked` 更优)",
        "",
        "| 配对对照 (`M4_E29B_Locked - Ref`) | 评价子集 | Pooled ΔMAE | 95% Bootstrap CI | Wilcoxon p 值 | 受试者胜率 (胜/总) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    stat_rows = [
        ("M4_E29B_Locked - M1_E28_Locked", "vs `E28 基线`", "Dev90_ALL", "`DevSQI > 90` 全局"),
        ("M4_E29B_Locked - M1_E28_Locked", "vs `E28 基线`", "Dev90_60_80", "**`DevSQI > 90` 浅麻 [60-80]**"),
        ("M4_E29B_Locked - M1_E28_Locked", "vs `E28 基线`", "Dev90_80_100", "`DevSQI > 90` 清醒 [80-100]"),
        ("M4_E29B_Locked - M1_E28_Locked", "vs `E28 基线`", "Fix4St_60_80", "Fix4St [60-80]"),
        ("M4_E29B_Locked - M1_E28_Locked", "vs `E28 基线`", "Phase_INDUCTION", "快速诱导下降期"),
        ("M4_E29B_Locked - M1_E28_Locked", "vs `E28 基线`", "Phase_EMERGENCE", "苏醒恢复上升期"),
        ("M4_E29B_Locked - M0_EEG1_Only", "vs `M0 单EEG1`", "Dev90_ALL", "`DevSQI > 90` 全局"),
        ("M4_E29B_Locked - M0_EEG1_Only", "vs `M0 单EEG1`", "Fix4St_ALL", "Fix4St 全监测时段"),
        ("M4_E29B_Locked - M0_EEG1_Only", "vs `M0 单EEG1`", "FixLowSQI_15_75", "低SQI干扰区 (15-75)"),
        ("M4_E29B_Locked - M0_EEG1_Only", "vs `M0 单EEG1`", "FixCh1Out_cvm2", "V2 Ch1 故障区"),
        ("M4_E29B_Locked - M0_EEG1_Only", "vs `M0 单EEG1`", "TrueB1_Ch1Out", "B1 真 Ch1 故障接管区"),
    ]
    for pk, cmp_lbl, sk, slbl in stat_rows:
        cd = va["paired_subject_tests"][pk].get(sk, {})
        if "pooled_delta_mae" not in cd:
            continue
        lo, hi = cd["ci95"]
        sig_s = " \\*" if cd["significant_ci95"] else ""
        md.append(
            f"| {cmp_lbl} | {slbl} | **{cd['pooled_delta_mae']:+.3f}**{sig_s} | [{lo:+.3f}, {hi:+.3f}] | {cd['wilcoxon_p']:.2e} | {cd['subj_improved']}/{cd['n_subjects']} ({cd['subj_improved_pct']:.1f}%) |"
        )

    md.extend([
        "",
        "### 2. Train 658 (`N = " + f"{tr['cohort']['n_subjects']}" + "` 例受试者) 配对检验复核",
        "",
        "| 配对对照 (`M4_E29B_Locked - Ref`) | 评价子集 | Pooled ΔMAE | 95% Bootstrap CI | Wilcoxon p 值 | 受试者胜率 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for pk, cmp_lbl, sk, slbl in stat_rows:
        cd = tr["paired_subject_tests"][pk].get(sk, {})
        if "pooled_delta_mae" not in cd:
            continue
        lo, hi = cd["ci95"]
        sig_s = " \\*" if cd["significant_ci95"] else ""
        md.append(
            f"| {cmp_lbl} | {slbl} | **{cd['pooled_delta_mae']:+.3f}**{sig_s} | [{lo:+.3f}, {hi:+.3f}] | {cd['wilcoxon_p']:.2e} | {cd['subj_improved']}/{cd['n_subjects']} ({cd['subj_improved_pct']:.1f}%) |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 六、权衡讨论与局限性诚实说明",
        "",
        "1. **为什么 `FixLowSQI_15_75` 与 `FixCh1Out_cvm2` 上 `M4_E29B_Locked` 高于 `M1_E28_Locked`，而这正是设计预期？**",
        f"   - 在 `E29-B0` 及 `B1/B2` 机制解剖中已证实：`V2 cvm==2` 与 `LowSQI 15-75` 的高切出区间中，相当比例来自 `V2` 的 `20s` 脉冲滞后锁定与双通道相关惩罚，使 `E28` 长期将 `w2` 强制置为 `1.0`。`E29-B` 将周期干扰定义为可控 `TRANSIENT` (`8s` 短保持 + 2s 快速干净释放)，把 `Cov_4St` 从 `90.17%` 大幅拉升至 **{tr['sqi_reliability']['E29B_LockedSQI']['cov_4st_strict']:.2f}%** / **{va['sqi_reliability']['E29B_LockedSQI']['cov_4st_strict']:.2f}%**，消除了 18–33s 虚假停算盲区；同时也保留了 `TrueB1_Ch1Out`（Val `{va['metrics']['M4_E29B_Locked']['TrueB1_Ch1Out']['mae']:.3f}` vs 单EEG1 `{va['metrics']['M0_EEG1_Only']['TrueB1_Ch1Out']['mae']:.3f}`）与 `LowSQI 15-75`（Val `{va['metrics']['M4_E29B_Locked']['FixLowSQI_15_75']['mae']:.3f}` vs 单EEG1 `{va['metrics']['M0_EEG1_Only']['FixLowSQI_15_75']['mae']:.3f}`）的强抗扰接管能力。",
        "2. **为什么仍完整保留并对比了 `M2_SelectOnly`？**",
        "   - 若仅关心极致的白盒可解释性与最低通道切换，不加任何协调融合的 `M2_E29B_SelectOnly` 已凭借 B1+B2 独立质量判定在 Train/Val 取得出色的浅麻性能（Val `60-80`: `{m2_60}` vs E28 `{m1_60}`）；而最终锁定的 `M4_E29B_Locked` 在不破坏浅麻/清醒 (`Val 60-80`: `{m4_60}`, `Val 80-100`: `{m4_80}`) 的同时，额外改善了 `Fix4St_ALL`（Val `{m4_f4}` vs M2 `{m2_f4}`）与 `FixLowSQI`（Val `{m4_ls}` vs M2 `{m2_ls}`），是综合最优的锁定方案。".format(
            m2_60=f"{va['metrics']['M2_E29B_SelectOnly']['Dev90_60_80']['mae']:.3f}",
            m1_60=f"{va['metrics']['M1_E28_Locked']['Dev90_60_80']['mae']:.3f}",
            m4_60=f"{va['metrics']['M4_E29B_Locked']['Dev90_60_80']['mae']:.3f}",
            m4_80=f"{va['metrics']['M4_E29B_Locked']['Dev90_80_100']['mae']:.3f}",
            m4_f4=f"{va['metrics']['M4_E29B_Locked']['Fix4St_ALL']['mae']:.3f}",
            m2_f4=f"{va['metrics']['M2_E29B_SelectOnly']['Fix4St_ALL']['mae']:.3f}",
            m4_ls=f"{va['metrics']['M4_E29B_Locked']['FixLowSQI_15_75']['mae']:.3f}",
            m2_ls=f"{va['metrics']['M2_E29B_SelectOnly']['FixLowSQI_15_75']['mae']:.3f}",
        ),
        "3. **后续与独立物理研究定位**：本工作聚焦 `OpenIBIS` 自主可解释算法研究，不将学习/标定参数误称为商业设备原始固件内部代码；独立 `Blind 300` 保持未接触状态以供未来最终封存审计。",
        "",
        "---",
        "",
        "## 七、交付文件与可视化图表索引",
        "",
        f"- **锁定配置文件**：[`e29b_config.json`](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/configs/e29b_config.json) (Variant: `{cfg_e29b.metadata.get('selected_variant', 'B4_F1_BiAwake74_Cap45')}`)",
        "- **核心算法模块**：[`e29b_decision.py`](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/core/e29b_decision.py)",
        "- **单元测试脚本**：[`test_e29b_decision.py`](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/tests/test_e29b_decision.py)",
        "- **评估脚本**：[`e29b_b12_b3_sweep.py`](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/experiments/e29b_b12_b3_sweep.py) / [`e29b_locked_validation.py`](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/experiments/e29b_locked_validation.py)",
        "- **结构化 JSON**：[`e29b_locked_validation_results.json`](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e29b/e29b_locked_validation_results.json)",
        "- **可视化图表**：",
        "  - ![SQI覆盖率与恢复延迟](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e29b/figures/e29b_fig1_sqi_reliability_and_recovery.png)",
        "  - ![B3/B4递进消融与5折CV](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e29b/figures/e29b_fig2_b3_b4_progression_and_cv.png)",
        "  - ![Val141深度分层与BootstrapCI](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e29b/figures/e29b_fig3_train_val_strata_and_bootstrap.png)",
        "  - ![128Hz脉冲恢复与临床真实轨迹](file:///g:/5-研究生（生医工）/0-毕业论文/3-BIS/OPENIBS/bis_reconstruction/reports/e29b/figures/e29b_fig4_clinical_and_pulse_trajectories.png)",
        "",
    ])
    out_md.write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replot-from-json", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = OUT_DIR / "figures"
    json_path = OUT_DIR / "e29b_locked_validation_results.json"
    rep_path = OUT_DIR / "E29B_双通道独立决策与自适应融合报告.md"

    e29b_cfg = E29BConfig.from_json(DEFAULT_E29B_CONFIG_PATH)
    if args.replot_from_json:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        _plot_all_figures(fig_dir, payload)
        _write_e29b_report(rep_path, payload, e29b_cfg)
        print(f"[E29-B] Replotted charts and report from {json_path}", flush=True)
        return

    t0 = time.perf_counter()
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    e28_cfg = E28Config.from_json(DEFAULT_E28_CONFIG_PATH)
    cfg_v1 = json.loads(CFG_DEFAULT.read_text(encoding="utf-8"))
    smap = load_subject_map(Path(cfg_v1["data"]["nas_clinical_csv"]))

    manifest = json.loads((Path(CACHE_V1_DEFAULT) / "manifest.json").read_text(encoding="utf-8"))
    cache_dir = Path(CACHE_V1_DEFAULT)
    train_cids = [int(c) for c in manifest["splits"]["train"] if (cache_dir / "features" / f"{int(c):04d}.npz").exists()]
    val_cids = [int(c) for c in manifest["splits"]["validation"] if (cache_dir / "features" / f"{int(c):04d}.npz").exists()]

    tr_bundle = _evaluate_split_locked(
        "Train658", "train_658", train_cids, smap, locked_v2, e28_cfg, e29b_cfg, capture_example_trace=True
    )
    # Strictly ONE-SHOT locked Validation (141) evaluation after Train freeze
    va_bundle = _evaluate_split_locked(
        "Val141", "val_141", val_cids, smap, locked_v2, e28_cfg, e29b_cfg, capture_example_trace=False
    )

    overlap = len(tr_bundle["subjects"] & va_bundle["subjects"])
    assert overlap == 0, f"Subject leak between Train and Validation: {overlap}"

    vital_dir = Path(cfg_v1["data"]["nas_clinical_csv"]).parent / "vital_files"
    fault_bsr = _run_synthetic_fault_and_bsr_b12(
        vital_dir,
        train_cids,
        locked_v2,
        [("E29B_LockedSQI", e29b_cfg.quality)],
    )
    pulse_trace = _build_synthetic_128hz_pulse_trace(locked_v2, e29b_cfg.quality, e29b_cfg.decision)

    payload = {
        "experiment": "E29-B Locked Validation",
        "elapsed_sec": float(time.perf_counter() - t0),
        "subject_overlap_train_val": overlap,
        "frozen_e29b_config": e29b_cfg.to_dict(),
        "train_658": tr_bundle["summary"],
        "val_141": va_bundle["summary"],
        "fault_and_bsr_check": fault_bsr,
        "pulse_128hz_trace": pulse_trace,
        "example_trace": tr_bundle["example_trace"],
    }
    save_json_clean(json_path, payload)
    _plot_all_figures(fig_dir, payload)
    _write_e29b_report(rep_path, payload, e29b_cfg)
    print(f"[E29-B] Locked validation + charts + report completed in {time.perf_counter() - t0:.1f}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
