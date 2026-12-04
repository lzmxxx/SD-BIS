"""E29-B0: Exact Deterministic Quality Score & State-Hold Audit (Zero Algorithm Changes).

Strictly Train 658 ONLY (allow_blind_split=False).
Audits WHY `G5` (cvm==2 & ch2_valid & ~G1 & ~G2 & ~G3 & ~G4) frames were excluded despite
mean instantaneous penalty = 16.9:
  1. Exact verification of every penalty term, q_inst_ch1, sqi_ch1 (causal EMA tau=15s),
     warmup guard (seg_elapsed_s < 15s), and Schmitt trigger hysteresis state (enter=70, exit=60).
  2. Mutual-exclusive 100%-accounted-for classification of every single `G5` frame.
  3. Replay & verification against `hysteresis_sqi_gate` to prove 0-epoch unexplained discrepancies.
  4. Epoch-by-epoch detailed trace logs of typical G5 cases (showing exact cause at onset & tail).
  5. Audit of normal EEG spectral features (lf, spec_ent, kurt, corr12) across BIS strata
     to check whether normal physiological EEG regimes are mis-penalized as noise.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import (  # noqa: E402
    FourStateSQIConfig,
    QualityRuleConfig,
    _downward_penalty,
    _linear_penalty,
)
from bis_reconstruction.core.eval_helpers import CACHE_V1_DEFAULT, save_json_clean  # noqa: E402
from bis_reconstruction.core.inference_pipeline import (  # noqa: E402
    EEG_ONLY_INFERENCE_COLS,
    infer_v2_from_eeg_dict,
)
from bis_reconstruction.core.openbsr import compute_segment_boundaries  # noqa: E402
from bis_reconstruction.core.spectral_features import COL_IDX, FLAG_BITS  # noqa: E402


LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"
OUT_DIR = ROOT / "bis_reconstruction" / "reports" / "e29b"


def _compute_penalty_terms(
    d_ch: Dict[str, Any],
    ps: np.ndarray,
    hb1: np.ndarray,
    hb2: np.ndarray,
    dc_step: np.ndarray,
    cfg: FourStateSQIConfig,
) -> Dict[str, np.ndarray]:
    """Exact 9-term penalty decomposition inside compute_four_state_sqi."""
    base = cfg.base_rule
    lf_v = d_ch["lf_05_3_frac_ch1"]
    se_v = d_ch["spec_ent_05_47_ch1"]
    kurt_v = d_ch["kurtosis_ch1"]
    hf_v = d_ch["hf_47_63_frac_ch1"]
    line_v = d_ch["line50_60_frac_ch1"]
    ad_v = d_ch["absdiff_p99_ch1"]
    ptp_v = d_ch["ptp_2s_ch1"]

    lf_pen = np.where(ps, 0.0, _downward_penalty(lf_v, *base.lf_low_ramp))
    se_pen = np.where(ps, 0.0, _linear_penalty(se_v, *base.spec_ent_ramp))
    kurt_pen = np.where(ps, 0.0, _linear_penalty(kurt_v, *base.kurt_ramp))
    hf_pen = _linear_penalty(hf_v, *base.hf_ramp)
    line_pen = _linear_penalty(line_v, *base.line_ramp)
    spike_pen = _linear_penalty(ad_v, *base.spike_ramp)
    ptp_pen = _linear_penalty(ptp_v, *base.ptp_ramp)
    dc_step_pen = _linear_penalty(dc_step, 30.0, cfg.dc_step_max_uv, 25.0)

    corr12 = np.nan_to_num(d_ch["ch1_ch2_corr_2s"], nan=0.0)
    both_pl = (~ps) & (~hb1) & (~hb2) & (d_ch["std_2s_ch1"] >= base.corr_min_std_uv) & (d_ch["std_2s_ch2"] >= base.corr_min_std_uv)
    corr_pen = np.where(both_pl & base.use_dual_corr, _downward_penalty(corr12, *base.corr_ramp), 0.0)

    tot = lf_pen + se_pen + kurt_pen + hf_pen + line_pen + spike_pen + ptp_pen + dc_step_pen + corr_pen
    return {
        "lf_pen": lf_pen,
        "se_pen": se_pen,
        "kurt_pen": kurt_pen,
        "hf_pen": hf_pen,
        "line_pen": line_pen,
        "spike_pen": spike_pen,
        "ptp_pen": ptp_pen,
        "dc_step_pen": dc_step_pen,
        "corr_pen": corr_pen,
        "total_pen": tot,
    }


def _replay_hysteresis_with_trace(
    sqi: np.ndarray,
    hb: np.ndarray,
    qi: np.ndarray,
    pt: np.ndarray,
    lo: np.ndarray,
    dr: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    seg_t: np.ndarray,
    base: QualityRuleConfig,
) -> Dict[str, np.ndarray]:
    """Deterministic step-by-step replay assigning an exact reason code to every invalid epoch."""
    # Reason codes when valid == False:
    #   0: VALID (ch1_valid == True)
    #   1: WARMUP (seg_elapsed_s < 15.0)
    #   2: HARD_BAD_NOW (hard_bad == True or non-finite sqi)
    #   3: POST_HARDBAD_EMA_HANGOVER_LT60 (on_prev was False due to prior hard_bad, sqi < 60, q_inst >= 70)
    #   4: POST_HARDBAD_HYST_BAND_60_70 (on_prev was False due to prior hard_bad, 60 <= sqi < 70, q_inst >= 70)
    #   5: HYST_BAND_FROM_SOFT_DROP (on_prev was False from soft sqi < 60 drop, 60 <= sqi < 70 waiting for 70)
    #   6: SOFT_EMA_DROP_NOW (sqi < 60 from accumulated soft penalty without prior hard_bad reset)
    #   7: MILD_INST_LAG (sqi < 70 while 60 <= q_inst < 70)
    n = len(sqi)
    reason = np.zeros(n, dtype=np.int8)
    last_hb_age = np.full(n, 9999, dtype=np.int32)
    last_drop_src = np.zeros(n, dtype=np.int8)  # 1=prior_hardbad, 2=soft_dip<60, 0=warmup_init
    valid_check = np.zeros(n, dtype=bool)
    hi = float(base.gate_enter)  # 70.0
    lo_t = float(base.gate_exit)  # 60.0
    warm = float(base.warmup_sec)  # 15.0

    starts, ends = compute_segment_boundaries(caseid, seg)
    for s, e in zip(starts, ends):
        on = False
        hb_idx = -99999
        drop_src = 0
        for i in range(s, e):
            if hb[i]:
                hb_idx = i
            last_hb_age[i] = min(9999, i - hb_idx)
            val = float(sqi[i])
            if seg_t[i] < warm:
                on = False
                drop_src = 0
                reason[i] = 1
                valid_check[i] = False
                last_drop_src[i] = drop_src
                continue
            if (not np.isfinite(val)) or hb[i]:
                on = False
                drop_src = 1
                reason[i] = 2
                valid_check[i] = False
                last_drop_src[i] = drop_src
                continue

            if on:
                if val < lo_t:
                    on = False
                    drop_src = 2
            else:
                if val >= hi:
                    on = True
            valid_check[i] = on
            last_drop_src[i] = drop_src
            if on:
                reason[i] = 0
            else:
                qii = float(qi[i])
                if drop_src == 1 and val < lo_t and qii >= hi:
                    reason[i] = 3
                elif drop_src == 1 and (lo_t <= val < hi) and qii >= hi:
                    reason[i] = 4
                elif drop_src != 1 and (lo_t <= val < hi) and qii >= hi:
                    reason[i] = 5
                elif val < lo_t:
                    reason[i] = 6
                else:
                    reason[i] = 7
    return {
        "reason": reason,
        "valid_check": valid_check,
        "last_hb_age": last_hb_age,
        "last_drop_src": last_drop_src,
    }


def main() -> None:
    t0 = time.perf_counter()
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    qbase = QualityRuleConfig(**locked_v2["quality_rule_base"])
    sqi4_fields = {k: v for k, v in dict(locked_v2.get("four_state_sqi", {})).items() if k in FourStateSQIConfig.__dataclass_fields__}
    fsm4_cfg = FourStateSQIConfig(**sqi4_fields)

    cache_dir = Path(CACHE_V1_DEFAULT)
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    train_cids = [int(cid) for cid in manifest["splits"]["train"] if (cache_dir / "features" / f"{int(cid):04d}.npz").exists()]
    cols = list(dict.fromkeys(["bis", "dev_sqi", "dev_sr", *EEG_ONLY_INFERENCE_COLS]))
    sel_idx = np.asarray([COL_IDX[c] for c in cols], dtype=np.int64)
    cid_splits = np.array_split(np.asarray(train_cids, dtype=np.int32), 6)

    # Accumulators
    reason_names = {
        0: "VALID",
        1: "WARMUP_lt15s",
        2: "HARD_BAD_NOW",
        3: "POST_HARDBAD_EMA_HANGOVER_qiGE70_sqiLT60",
        4: "POST_HARDBAD_HYST_BAND_qiGE70_sqi60to70",
        5: "SOFT_DROP_HYST_BAND_qiGE70_sqi60to70",
        6: "ACTIVE_SQI_LT60_qiLT70_OR_SOFT_DROP",
        7: "MILD_INST_qi60to70_sqiLT70",
    }
    term_keys = ("lf_pen", "se_pen", "corr_pen", "hf_pen", "line_pen", "spike_pen", "ptp_pen", "kurt_pen", "dc_step_pen", "total_pen")
    g5_stats: Dict[str, Dict[str, Any]] = {
        sk: {
            "n": 0,
            "mismatch": 0,
            "qi_vals": [],
            "sqi_vals": [],
            "reason_counts": {k: 0 for k in reason_names},
            "reason_lt60_source": {"prior_hardbad": 0, "soft_dip": 0, "warmup_init": 0},
            "reason_6_morph_vs_real": {"corr_morph_dominated": 0, "real_noise_ge15": 0},
            "term_sums": {tk: 0.0 for tk in term_keys},
            "post_pulse_15s": 0,
            "post_pulse_30s": 0,
            "post_g123_30s": 0,
        }
        for sk in ("G5_60_80_DevGE15", "G5_ALL_DevGE15", "G5_60_80_DevGT90")
    }

    # Normal-EEG spectral feature distributions across BIS depth strata (DevSQI > 90 & ~hard_bad)
    strata_spec = ("Clean_BIS_lt40", "Clean_BIS_40_60", "Clean_BIS_60_80", "Clean_BIS_ge80", "G5_60_80_DevGE15")
    feat_cols_check = ("lf_05_3_frac_ch1", "spec_ent_05_47_ch1", "kurtosis_ch1", "hf_47_63_frac_ch1", "line50_60_frac_ch1", "absdiff_p99_ch1", "ch1_ch2_corr_2s")
    spec_stats: Dict[str, Dict[str, List[np.ndarray]]] = {s: {fc: [] for fc in feat_cols_check + ("qi1", "sqi1", "total_pen")} for s in strata_spec}

    # Typical G5 case trace logs (up to 6 rich cases covering different mechanisms)
    case_logs: List[Dict[str, Any]] = []
    target_types_wanted = {"post_pulse_hangover": 2, "hyst_band_soft_drop": 2, "pure_morph_corr_drop": 2}
    found_types: Dict[str, int] = {k: 0 for k in target_types_wanted}

    for ci, cid_arr in enumerate(cid_splits):
        xs, flgs, times, segs, cids = [], [], [], [], []
        for cid_i in cid_arr.tolist():
            npz_path = cache_dir / "features" / f"{cid_i:04d}.npz"
            with np.load(npz_path, allow_pickle=False) as d_npz:
                xc = d_npz["x"][:, sel_idx]
                if len(xc) == 0:
                    continue
                xs.append(xc)
                flgs.append(d_npz["flags"])
                times.append(d_npz["time"])
                segs.append(d_npz["seg_id"])
                cids.append(np.full(len(xc), cid_i, dtype=np.int32))
        x_mat = np.vstack(xs)
        t_mat = np.vstack(times)
        d_ch: Dict[str, Any] = {
            "caseid": np.concatenate(cids),
            "seg": np.concatenate(segs),
            "t_pc": t_mat[:, 0].astype(np.float64, copy=False),
            "seg_elapsed_s": t_mat[:, 1].astype(np.float64, copy=False),
            "flags": np.concatenate(flgs),
            "flag_bits": FLAG_BITS,
        }
        for j, cname in enumerate(cols):
            d_ch[cname] = x_mat[:, j].astype(np.float64, copy=False)
        del xs, flgs, times, segs, cids, x_mat, t_mat

        v2_ch = infer_v2_from_eeg_dict(d_ch, locked_v2, return_internals=True)
        intern = v2_ch["internals"]
        sig1 = intern["ch1_signals"]
        sig2 = intern["ch2_signals"]
        ps = np.asarray(intern["phys_sup"], dtype=bool)
        hb1 = np.asarray(sig1["hard_bad"], dtype=bool)
        hb2 = np.asarray(sig2["hard_bad"], dtype=bool)
        lo1 = np.asarray(sig1["lead_off_severe"], dtype=bool)
        dr1 = np.asarray(sig1["drift_bad"], dtype=bool)
        pt1 = np.asarray(sig1["pulse_train"], dtype=bool)
        dc_step = np.asarray(sig1["dc_step"], dtype=np.float64)
        qi1 = np.asarray(intern["fsm4_q_inst_ch1"], dtype=np.float64)
        sq1 = np.asarray(intern["fsm4_sqi_ch1"], dtype=np.float64)
        cvm = np.asarray(v2_ch["channel_valid_mask"], dtype=np.int32)
        ch1_valid = np.asarray(v2_ch["sqi4_ch1_valid"], dtype=bool)

        pterms = _compute_penalty_terms(d_ch, ps, hb1, hb2, dc_step, fsm4_cfg)
        # Verify q_inst parity
        q_recomp = np.where(hb1, 0.0, np.clip(100.0 - pterms["total_pen"], 0.0, 100.0))
        assert float(np.max(np.abs(q_recomp - qi1))) < 1e-9, "Penalty sum mismatch with fsm4_q_inst_ch1!"

        rep = _replay_hysteresis_with_trace(
            sq1, hb1, qi1, pt1, lo1, dr1, d_ch["caseid"], d_ch["seg"], d_ch["seg_elapsed_s"], fsm4_cfg.base_rule
        )
        assert np.array_equal(rep["valid_check"], ch1_valid), "Replay gate mismatch with ch1_valid!"

        g1 = lo1 & (~pt1)
        g2 = (
            (~np.isfinite(d_ch["std_2s_ch1"])) | (d_ch["ptp_2s_ch1"] >= qbase.ptp_max_uv)
            | (d_ch["absdiff_p99_ch1"] >= qbase.absdiff_p99_max_uv) | (d_ch["hf_47_63_frac_ch1"] >= qbase.hf_47_63_hard_max)
            | (d_ch["line50_60_frac_ch1"] >= qbase.line50_60_hard_max)
        ) & (~g1)
        g3 = dr1 & (~g1) & (~g2)
        g4 = pt1 & (~g1) & (~g2) & (~g3)
        g5 = (cvm == 2) & ((cvm & 2) != 0) & (~g1) & (~g2) & (~g3) & (~g4)

        starts, ends = compute_segment_boundaries(d_ch["caseid"], d_ch["seg"])
        age_pulse = np.full(len(hb1), 9999, dtype=np.int32)
        age_g123 = np.full(len(hb1), 9999, dtype=np.int32)
        for s, e in zip(starts, ends):
            lp, lg = -99999, -99999
            for i in range(s, e):
                if pt1[i]:
                    lp = i
                if g1[i] or g2[i] or g3[i]:
                    lg = i
                age_pulse[i] = min(9999, i - lp)
                age_g123[i] = min(9999, i - lg)

        bis = d_ch["bis"]
        sqi = d_ch["dev_sqi"]
        warm = d_ch["seg_elapsed_s"] >= 120.0
        g5_scopes = {
            "G5_60_80_DevGE15": g5 & warm & np.isfinite(sqi) & (sqi >= 15.0) & np.isfinite(bis) & (bis >= 60.0) & (bis < 80.0),
            "G5_ALL_DevGE15": g5 & warm & np.isfinite(sqi) & (sqi >= 15.0),
            "G5_60_80_DevGT90": g5 & warm & np.isfinite(sqi) & (sqi > 90.0) & np.isfinite(bis) & (bis >= 60.0) & (bis < 80.0),
        }
        real_noise = pterms["hf_pen"] + pterms["line_pen"] + pterms["spike_pen"] + pterms["ptp_pen"] + pterms["dc_step_pen"]

        for sk, sm in g5_scopes.items():
            cnt = int(np.sum(sm))
            gs = g5_stats[sk]
            gs["n"] += cnt
            if cnt == 0:
                continue
            gs["mismatch"] += int(np.sum(ch1_valid[sm]))
            gs["qi_vals"].append(qi1[sm].astype(np.float32))
            gs["sqi_vals"].append(sq1[sm].astype(np.float32))
            rc = rep["reason"][sm]
            ds = rep["last_drop_src"][sm]
            for k in reason_names:
                gs["reason_counts"][k] += int(np.sum(rc == k))
            m6 = rc == 6
            if np.any(m6):
                gs["reason_lt60_source"]["prior_hardbad"] += int(np.sum(ds[m6] == 1))
                gs["reason_lt60_source"]["soft_dip"] += int(np.sum(ds[m6] == 2))
                gs["reason_lt60_source"]["warmup_init"] += int(np.sum(ds[m6] == 0))
                rn6 = real_noise[sm][m6]
                gs["reason_6_morph_vs_real"]["real_noise_ge15"] += int(np.sum(rn6 >= 15.0))
                gs["reason_6_morph_vs_real"]["corr_morph_dominated"] += int(np.sum(rn6 < 15.0))
            for tk in term_keys:
                gs["term_sums"][tk] += float(np.sum(pterms[tk][sm]))
            gs["post_pulse_15s"] += int(np.sum(age_pulse[sm] <= 30))
            gs["post_pulse_30s"] += int(np.sum(age_pulse[sm] <= 60))
            gs["post_g123_30s"] += int(np.sum(age_g123[sm] <= 60))

        # Collect spectral distributions across BIS regimes (subsampled 1/4 for clean percentile speed)
        clean_base = warm & np.isfinite(sqi) & (sqi > 90.0) & (~hb1)
        spec_masks = {
            "Clean_BIS_lt40": clean_base & np.isfinite(bis) & (bis < 40.0),
            "Clean_BIS_40_60": clean_base & np.isfinite(bis) & (bis >= 40.0) & (bis < 60.0),
            "Clean_BIS_60_80": clean_base & np.isfinite(bis) & (bis >= 60.0) & (bis < 80.0),
            "Clean_BIS_ge80": clean_base & np.isfinite(bis) & (bis >= 80.0),
            "G5_60_80_DevGE15": g5_scopes["G5_60_80_DevGE15"],
        }
        for sm_name, sm_mask in spec_masks.items():
            idx = np.flatnonzero(sm_mask)[::4]
            if len(idx) == 0:
                continue
            for fc in feat_cols_check:
                spec_stats[sm_name][fc].append(d_ch[fc][idx].astype(np.float32))
            spec_stats[sm_name]["qi1"].append(qi1[idx].astype(np.float32))
            spec_stats[sm_name]["sqi1"].append(sq1[idx].astype(np.float32))
            spec_stats[sm_name]["total_pen"].append(pterms["total_pen"][idx].astype(np.float32))

        # Extract typical epoch-by-epoch G5 case traces (first 2 per archetype)
        if sum(found_types.values()) < sum(target_types_wanted.values()):
            m60_80 = g5_scopes["G5_60_80_DevGE15"]
            if np.any(m60_80):
                for s, e in zip(starts, ends):
                    if not np.any(m60_80[s:e]):
                        continue
                    cid_here = int(d_ch["caseid"][s])
                    if any(cl["caseid"] == cid_here for cl in case_logs):
                        continue
                    g5_rel = np.flatnonzero(m60_80[s:e])
                    first_g5 = s + int(g5_rel[0])
                    r_here = int(rep["reason"][first_g5])
                    # Determine archetype
                    if r_here in (3, 4) and pt1[max(s, first_g5 - 1)] and found_types["post_pulse_hangover"] < 2:
                        arch = "post_pulse_hangover"
                    elif r_here in (4, 5) and rep["last_drop_src"][first_g5] == 2 and found_types["hyst_band_soft_drop"] < 2:
                        arch = "hyst_band_soft_drop"
                    elif r_here == 6 and real_noise[first_g5] < 15.0 and found_types["pure_morph_corr_drop"] < 2:
                        arch = "pure_morph_corr_drop"
                    else:
                        continue

                    found_types[arch] += 1
                    lo_w = max(s, first_g5 - 12)  # -6s before onset
                    hi_w = min(e, first_g5 + 36)  # +18s after onset
                    rows = []
                    for ii in range(lo_w, hi_w):
                        if hb1[ii]:
                            if g1[ii]:
                                hb_cause = "G1_Disconnect"
                            elif g4[ii]:
                                hb_cause = "G4_PulseTrain"
                            elif g3[ii]:
                                hb_cause = "G3_Drift"
                            else:
                                hb_cause = "G2_HardArt"
                        else:
                            hb_cause = "NONE"
                        rows.append({
                            "dt_s": round(0.5 * (ii - first_g5), 1),
                            "bis": None if not np.isfinite(bis[ii]) else round(float(bis[ii]), 1),
                            "dev_sqi": None if not np.isfinite(sqi[ii]) else round(float(sqi[ii]), 1),
                            "hb_cause": hb_cause,
                            "corr12": round(float(d_ch["ch1_ch2_corr_2s"][ii]), 3),
                            "lf1": round(float(d_ch["lf_05_3_frac_ch1"][ii]), 3),
                            "se1": round(float(d_ch["spec_ent_05_47_ch1"][ii]), 3),
                            "hf1": round(float(d_ch["hf_47_63_frac_ch1"][ii]), 3),
                            "lf_pen": round(float(pterms["lf_pen"][ii]), 1),
                            "se_pen": round(float(pterms["se_pen"][ii]), 1),
                            "corr_pen": round(float(pterms["corr_pen"][ii]), 1),
                            "noise_pen": round(float(real_noise[ii]), 1),
                            "tot_pen": round(float(pterms["total_pen"][ii]), 1),
                            "q_inst1": round(float(qi1[ii]), 1),
                            "sqi1_ema": round(float(sq1[ii]), 1),
                            "ch1_valid": bool(ch1_valid[ii]),
                            "cvm": int(cvm[ii]),
                            "reason": reason_names[int(rep["reason"][ii])],
                        })
                    case_logs.append({"archetype": arch, "caseid": cid_here, "seg": int(d_ch["seg"][s]), "rows": rows})

        del d_ch, v2_ch, pterms, rep
        gc.collect()

    # Finalize G5 audit JSON & report
    g5_out: Dict[str, Any] = {}
    for sk, gs in g5_stats.items():
        nn = max(gs["n"], 1)
        qi_all = np.concatenate(gs["qi_vals"]) if gs["qi_vals"] else np.zeros(1)
        sqi_all = np.concatenate(gs["sqi_vals"]) if gs["sqi_vals"] else np.zeros(1)
        g5_out[sk] = {
            "n": gs["n"],
            "q_inst_summary": {
                "mean": float(np.mean(qi_all)),
                "p10": float(np.percentile(qi_all, 10.0)),
                "median": float(np.median(qi_all)),
                "p90": float(np.percentile(qi_all, 90.0)),
                "pct_ge70": float(100.0 * np.mean(qi_all >= 70.0)),
                "pct_60_70": float(100.0 * np.mean((qi_all >= 60.0) & (qi_all < 70.0))),
                "pct_lt60": float(100.0 * np.mean(qi_all < 60.0)),
            },
            "sqi_ema_summary": {
                "mean": float(np.mean(sqi_all)),
                "p10": float(np.percentile(sqi_all, 10.0)),
                "median": float(np.median(sqi_all)),
                "p90": float(np.percentile(sqi_all, 90.0)),
                "pct_lt60": float(100.0 * np.mean(sqi_all < 60.0)),
                "pct_60_70": float(100.0 * np.mean((sqi_all >= 60.0) & (sqi_all < 70.0))),
                "pct_ge70": float(100.0 * np.mean(sqi_all >= 70.0)),
            },
            "penalty_means": {tk: gs["term_sums"][tk] / nn for tk in term_keys},
            "exact_root_cause_shares_pct": {reason_names[k]: 100.0 * gs["reason_counts"][k] / nn for k in reason_names},
            "reason_lt60_source_counts": gs["reason_lt60_source"],
            "reason_lt60_qi_gt_vs_lt_breakdown": gs["reason_6_morph_vs_real"],
            "pct_post_pulse_15s": 100.0 * gs["post_pulse_15s"] / nn,
            "pct_post_pulse_30s": 100.0 * gs["post_pulse_30s"] / nn,
            "pct_post_g123_30s": 100.0 * gs["post_g123_30s"] / nn,
        }

    spec_out: Dict[str, Any] = {}
    for sn in strata_spec:
        spec_out[sn] = {}
        for col_n, arrs in spec_stats[sn].items():
            vv = np.concatenate(arrs) if arrs else np.zeros(0)
            spec_out[sn][col_n] = {
                "p10": float(np.percentile(vv, 10.0)) if len(vv) else float("nan"),
                "median": float(np.median(vv)) if len(vv) else float("nan"),
                "p90": float(np.percentile(vv, 90.0)) if len(vv) else float("nan"),
                "mean": float(np.mean(vv)) if len(vv) else float("nan"),
            }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json_clean(
        OUT_DIR / "e29b0_audit_results.json",
        {
            "g5_exact_audit": g5_out,
            "normal_eeg_spectral_by_bis_depth": spec_out,
            "typical_case_epoch_logs": case_logs,
            "runtime_sec": time.perf_counter() - t0,
        },
    )

    # Write concise human-readable B0 report with typical case epoch-by-epoch logs
    md_lines = [
        "# E29-B0：G5 质量评分、滞回状态保持与脑电频谱特征审计报告（Train 658，零算法修改）",
        "",
        "## 1. 核心疑点回答：为什么 `G5` 平均总扣分只有 ~16.9 分，却被 `ch1_valid` 排除？",
        "",
    ]
    g60 = g5_out["G5_60_80_DevGE15"]
    md_lines.extend([
        f"- **严格全量复算一致**：对 `Train 658` 全部 {g60['n']:,} 个 `G5 (60–80, DevSQI>=15)` 帧逐帧重算 9 项惩罚求和与 `hysteresis_sqi_gate`，**与 `channel_valid_mask` 不一致帧数 = 0**。",
        f"- **原始瞬时分 `q_inst_1` vs 平滑后 `sqi_1`**：",
        f"  - `G5` 瞬时总扣分均值 = **{g60['penalty_means']['total_pen']:.1f}**，因此瞬时质量分 `q_inst_1` 均值 = **{g60['q_inst_summary']['mean']:.1f}**（中位数 **{g60['q_inst_summary']['median']:.1f}**），且其中 **`{g60['q_inst_summary']['pct_ge70']:.1f}%` 的帧在当前时刻瞬时质量分其实 >= 70**！",
        f"  - 但经过 `tau = 15s` 因果 EMA（其间前序 `hard_bad=True` 强制把 `q_inst_1` 置为 `0`！）与施密特滞回触发器（掉出 `< 60` 或遇到 `hard_bad` 复位 `on=False` 后必须等 EMA 重新爬回 `>= 70` 才能开启），最终 `sqi_1` EMA 均值跌到 **{g60['sqi_ema_summary']['mean']:.1f}**（`<60` 占 `{g60['sqi_ema_summary']['pct_lt60']:.1f}%`，卡在 `60–70` 滞回带占 `{g60['sqi_ema_summary']['pct_60_70']:.1f}%`）。",
        "",
        "### `G5` 失效判定的 100% 精确归因账本",
        "",
        f"| 精确失效原因（互斥，总和 100%） | `60–80 Dev>=15` (N={g60['n']:,}) | `ALL Dev>=15` (N={g5_out['G5_ALL_DevGE15']['n']:,}) | `60–80 Dev>90` (N={g5_out['G5_60_80_DevGT90']['n']:,}) |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for rn in reason_names.values():
        if rn == "VALID":
            continue
        md_lines.append(
            f"| `{rn}` | {g5_out['G5_60_80_DevGE15']['exact_root_cause_shares_pct'][rn]:.1f}% | "
            f"{g5_out['G5_ALL_DevGE15']['exact_root_cause_shares_pct'][rn]:.1f}% | "
            f"{g5_out['G5_60_80_DevGT90']['exact_root_cause_shares_pct'][rn]:.1f}% |"
        )
    md_lines.extend([
        "",
        f"- **历史脉冲锁存与 `hard_bad` 遗留证据**：在 `G5 (60–80 Dev>=15)` 中，**`{g60['pct_post_pulse_15s']:.1f}%`** 在过去 15 秒内刚经历过 `pulse_train` 锁存、**`{g60['pct_post_pulse_30s']:.1f}%`** 在过去 30 秒内经历过 `pulse_train`、**`{g60['pct_post_g123_30s']:.1f}%`** 在过去 30 秒内经历过 `G1/G2/G3`。也就是说，**不是计算 bug，而是“前置 `hard_bad` 把 `q_inst` 清零 + 15s 慢 EMA 尾巴 + `[60, 70]` 滞回带 + `corr12 / lf / spec_ent` 软扣分”共同把原本健康的当前波形长期困在 `ch1_valid=False`**。",
        "",
        "## 2. 正常脑电在不同麻醉深度下的频谱指标分布（`DevSQI>90 & ~hard_bad`）",
        "",
        "| 子群 | `lf_05_3` (均值/P10) | `spec_ent` (均值/P90) | `corr12` (均值/P10) | `hf_47_63` (均值) | `total_pen` (均值) | `q_inst1` (均值) | `sqi1_ema` (均值) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sn in strata_spec:
        sp = spec_out[sn]
        md_lines.append(
            f"| `{sn}` | {sp['lf_05_3_frac_ch1']['mean']:.3f} / {sp['lf_05_3_frac_ch1']['p10']:.3f} | "
            f"{sp['spec_ent_05_47_ch1']['mean']:.3f} / {sp['spec_ent_05_47_ch1']['p90']:.3f} | "
            f"{sp['ch1_ch2_corr_2s']['mean']:.3f} / {sp['ch1_ch2_corr_2s']['p10']:.3f} | "
            f"{sp['hf_47_63_frac_ch1']['mean']:.4f} | {sp['total_pen']['mean']:.1f} | "
            f"{sp['qi1']['mean']:.1f} | {sp['sqi1']['mean']:.1f} |"
        )
    md_lines.extend(["", "## 3. G5 典型病例逐时刻追溯日志", ""])
    for cl in case_logs:
        md_lines.extend([
            f"### Case `{cl['caseid']}` (Seg {cl['seg']}, 类型: `{cl['archetype']}`)",
            "",
            "| `dt(s)` | `BIS` | `SQI` | `hard_bad` | `corr12` | `lf1` | `se1` | `hf1` | `lf_pen` | `se_pen` | `corr_pen` | `noise_pen` | `tot_pen` | `q_inst1` | `sqi1_ema` | `valid` | `reason` |",
            "| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for r in cl["rows"]:
            md_lines.append(
                f"| {r['dt_s']:+.1f} | {r['bis']} | {r['dev_sqi']} | {r['hb_cause']} | {r['corr12']:.2f} | "
                f"{r['lf1']:.2f} | {r['se1']:.2f} | {r['hf1']:.3f} | {r['lf_pen']:.1f} | {r['se_pen']:.1f} | "
                f"{r['corr_pen']:.1f} | {r['noise_pen']:.1f} | {r['tot_pen']:.1f} | {r['q_inst1']:.1f} | "
                f"{r['sqi1_ema']:.1f} | {int(r['ch1_valid'])} | `{r['reason']}` |"
            )
        md_lines.append("")

    (OUT_DIR / "E29B0_质量评分与状态保持审计报告.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[E29-B0] Done in {time.perf_counter() - t0:.1f}s! Summary -> {OUT_DIR / 'E29B0_质量评分与状态保持审计报告.md'}")
    print(json.dumps(g5_out, indent=2))


if __name__ == "__main__":
    main()
