"""E29-B Sequential Train (658) Experiments: Step 2 (B1+B2) -> Step 3 (B3: M0..M3) -> Step 4 (B4 CV).

Strictly uses Train (658 cases / 658 subjects) ONLY (allow_blind_split=False; zero Validation/Blind access).
Runs chunked streaming inference over LOCAL_CACHE so peak RAM stays ~1 GB.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

import vitaldb  # noqa: E402

from bis_reconstruction.core.artifact_quality import (  # noqa: E402
    SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS,
    SQI_STATE_TRANSIENT_ARTIFACT,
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
    CH_STATE_TRANSIENT,
    E29BConfig,
    E29BDecisionConfig,
    E29BQualityConfig,
    compute_e29b_sqi_system,
    run_e29b_decision,
)
from bis_reconstruction.core.eval_helpers import CACHE_V1_DEFAULT, CFG_DEFAULT, save_json_clean  # noqa: E402
from bis_reconstruction.core.inference_pipeline import (  # noqa: E402
    EEG_ONLY_INFERENCE_COLS,
    extract_eeg_only_feature_dict,
    infer_v2_from_eeg_dict,
)
from bis_reconstruction.core.io_loader import load_subject_map  # noqa: E402
from bis_reconstruction.core.openbsr import compute_segment_boundaries  # noqa: E402
from bis_reconstruction.core.output_timing import causal_shift_epochs  # noqa: E402
from bis_reconstruction.core.spectral_features import COL_IDX, FLAG_BITS  # noqa: E402


LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"
OUT_DIR = ROOT / "bis_reconstruction" / "reports" / "e29b"


class ExactStatAccum:
    """Exact chunk-streaming accumulator for pooled regression, clinical zone, and per-case MAE."""

    def __init__(self) -> None:
        self.n = 0
        self.s_ae = 0.0
        self.s_se = 0.0
        self.s_e = 0.0
        self.s_p = 0.0
        self.s_t = 0.0
        self.s_pp = 0.0
        self.s_tt = 0.0
        self.s_pt = 0.0
        self.n_w3 = 0
        self.n_w5 = 0
        self.n_w10 = 0
        self.n_gt15 = 0
        self.n_z = 0
        self.case_sums: Dict[int, List[float]] = {}

    def update(self, pred: np.ndarray, y_true: np.ndarray, caseid: np.ndarray, mask: np.ndarray) -> None:
        m = mask & np.isfinite(pred) & np.isfinite(y_true)
        k = int(np.sum(m))
        if k == 0:
            return
        yp = np.asarray(pred[m], dtype=np.float64)
        yt = np.asarray(y_true[m], dtype=np.float64)
        cid_m = np.asarray(caseid[m], dtype=np.int32)
        err = yp - yt
        ae = np.abs(err)

        self.n += k
        self.s_ae += float(np.sum(ae))
        self.s_se += float(np.sum(err * err))
        self.s_e += float(np.sum(err))
        self.s_p += float(np.sum(yp))
        self.s_t += float(np.sum(yt))
        self.s_pp += float(np.sum(yp * yp))
        self.s_tt += float(np.sum(yt * yt))
        self.s_pt += float(np.sum(yp * yt))
        self.n_w3 += int(np.sum(ae <= 3.0))
        self.n_w5 += int(np.sum(ae <= 5.0))
        self.n_w10 += int(np.sum(ae <= 10.0))
        self.n_gt15 += int(np.sum(ae > 15.0))
        zp = np.where(yp < 40.0, 0, np.where(yp <= 60.0, 1, 2))
        zt = np.where(yt < 40.0, 0, np.where(yt <= 60.0, 1, 2))
        self.n_z += int(np.sum(zp == zt))

        uniq_c, inv = np.unique(cid_m, return_inverse=True)
        cs = np.bincount(inv, weights=ae)
        cn = np.bincount(inv)
        for ci, s_v, c_v in zip(uniq_c.tolist(), cs.tolist(), cn.tolist()):
            rec = self.case_sums.get(int(ci))
            if rec is None:
                self.case_sums[int(ci)] = [float(s_v), int(c_v)]
            else:
                rec[0] += float(s_v)
                rec[1] += int(c_v)

    def summarize(self) -> Dict[str, Any]:
        if self.n == 0:
            return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "bias": float("nan"), "pearson": float("nan"), "within10_pct": float("nan"), "gt15_pct": float("nan"), "zone3_acc_pct": float("nan")}
        inv_n = 1.0 / self.n
        mp = self.s_p * inv_n
        mt = self.s_t * inv_n
        vp = max(0.0, self.s_pp * inv_n - mp * mp)
        vt = max(0.0, self.s_tt * inv_n - mt * mt)
        cov = self.s_pt * inv_n - mp * mt
        denom_r = np.sqrt(vp * vt)
        r = float(cov / denom_r) if denom_r > 1e-12 else float("nan")
        ccc = float(2.0 * cov / (vp + vt + (mp - mt) ** 2)) if (vp + vt + (mp - mt) ** 2) > 1e-12 else float("nan")
        case_maes = [v[0] / v[1] for v in self.case_sums.values() if v[1] > 0]
        return {
            "n": self.n,
            "n_cases": len(case_maes),
            "mae": float(self.s_ae * inv_n),
            "rmse": float(np.sqrt(self.s_se * inv_n)),
            "bias": float(self.s_e * inv_n),
            "pearson": r,
            "ccc": ccc,
            "within3_pct": float(100.0 * self.n_w3 * inv_n),
            "within5_pct": float(100.0 * self.n_w5 * inv_n),
            "within10_pct": float(100.0 * self.n_w10 * inv_n),
            "gt15_pct": float(100.0 * self.n_gt15 * inv_n),
            "zone3_acc_pct": float(100.0 * self.n_z * inv_n),
            "case_mean_mae": float(np.mean(case_maes)) if case_maes else float("nan"),
            "case_median_mae": float(np.median(case_maes)) if case_maes else float("nan"),
        }


class RateAccum:
    """Exact streaming accumulator for boolean fractions & counts."""

    def __init__(self) -> None:
        self.num = 0
        self.den = 0

    def update(self, num_mask: np.ndarray, den_mask: np.ndarray) -> None:
        self.num += int(np.sum(num_mask & den_mask))
        self.den += int(np.sum(den_mask))

    def summarize(self) -> Dict[str, Any]:
        return {
            "num": self.num,
            "den": self.den,
            "pct": float(100.0 * self.num / self.den) if self.den > 0 else float("nan"),
        }


def _compute_recovery_latencies(
    disturb_active: np.ndarray,
    ch1_valid: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    seg_t: np.ndarray,
) -> List[float]:
    """Measure recovery latency (seconds) after disturbance events end until ch1_valid recovers cleanly."""
    starts, ends = compute_segment_boundaries(caseid, seg)
    lats: List[float] = []
    d_l = disturb_active.tolist()
    v_l = ch1_valid.tolist()
    t_l = seg_t.tolist()
    for s, e in zip(starts, ends):
        i = s + 1
        while i < e:
            # End of an invalid disturbance episode where ch1_valid became False
            if (not d_l[i]) and d_l[i - 1] and (t_l[i] >= 25.0) and (not v_l[i]):
                # Wait up to 90 epochs (45s) for ch1_valid=True, only count clean recoveries without immediate re-disturbance before recovery
                j = i
                lim = min(e, i + 90)
                while j < lim and (not d_l[j]):
                    if v_l[j]:
                        lats.append(float((j - i) * 0.5))
                        break
                    j += 1
                i = max(j, i + 1)
            else:
                i += 1
    return lats


def _load_train_chunk(
    cache_dir: Path,
    cids_batch: np.ndarray,
    cols: List[str],
    sel_idx: np.ndarray,
) -> Dict[str, Any]:
    xs, flgs, times, segs, cids = [], [], [], [], []
    for cid_i in cids_batch.tolist():
        npz_path = cache_dir / "features" / f"{int(cid_i):04d}.npz"
        with np.load(npz_path, allow_pickle=False) as d_npz:
            xc = d_npz["x"][:, sel_idx]
            if len(xc) == 0:
                continue
            xs.append(xc)
            flgs.append(d_npz["flags"])
            times.append(d_npz["time"])
            segs.append(d_npz["seg_id"])
            cids.append(np.full(len(xc), int(cid_i), dtype=np.int32))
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
    return d_ch


def _build_b12_variants(locked_v2: Dict[str, Any]) -> List[Tuple[str, Optional[E29BQualityConfig], E29BDecisionConfig, str]]:
    """Return list of (name, q_cfg, d_cfg, special_kind) covering Step 2 ablations."""
    return [
        ("M0_EEG1_Only", None, E29BDecisionConfig(mode="M2_SelectOnly"), "m0_ch1"),
        ("M1_E28_Locked", None, E29BDecisionConfig(mode="M2_SelectOnly"), "m1_e28"),
        ("B0_V2SQI_M2Select", None, E29BDecisionConfig(mode="M2_SelectOnly", enable_soft_switch=False), "v2_m2"),
        (
            "B1Only_SlowFixed20s_M2",
            E29BQualityConfig(
                pulse_recovery_mode="fixed_20s",
                q_ema_tau_sec=15.0,
                clean_recover_epochs=999999,
                transient_switches_outage=True,
            ),
            E29BDecisionConfig(mode="M2_SelectOnly"),
            "e29b",
        ),
        (
            "B12_Fixed20s_M2",
            E29BQualityConfig(
                pulse_recovery_mode="fixed_20s",
                q_ema_tau_sec=10.0,
                clean_recover_epochs=4,
                transient_switches_outage=True,
            ),
            E29BDecisionConfig(mode="M2_SelectOnly"),
            "e29b",
        ),
        (
            "B12_ShortHold_M2",
            E29BQualityConfig(
                pulse_recovery_mode="short_hold",
                q_ema_tau_sec=10.0,
                clean_recover_epochs=4,
                transient_switches_outage=True,
            ),
            E29BDecisionConfig(mode="M2_SelectOnly"),
            "e29b",
        ),
        (
            "B12_EarlyExit_TransOut_M2",
            E29BQualityConfig(
                pulse_recovery_mode="early_exit",
                q_ema_tau_sec=10.0,
                clean_recover_epochs=4,
                transient_switches_outage=True,
            ),
            E29BDecisionConfig(mode="M2_SelectOnly"),
            "e29b",
        ),
        (
            "B12_EarlyExit_TransSoft_M2",
            E29BQualityConfig(
                pulse_recovery_mode="early_exit",
                q_ema_tau_sec=10.0,
                clean_recover_epochs=4,
                transient_switches_outage=False,
            ),
            E29BDecisionConfig(mode="M2_SelectOnly"),
            "e29b",
        ),
    ]


def _run_v2_sqi_into_e29b_decision(
    d_ch: Dict[str, Any],
    v2_out: Dict[str, Any],
    m1_raw: np.ndarray,
    m2_raw: np.ndarray,
    gw1: np.ndarray,
    d_cfg: E29BDecisionConfig,
) -> Dict[str, Any]:
    """Build B0 control using V2's old SQI state mapped into identical E29-B decision function."""
    intern = v2_out["internals"]
    s1 = intern["ch1_signals"]
    s2 = intern["ch2_signals"]
    cvm = v2_out["channel_valid_mask"]
    v1 = (cvm & 1) > 0
    v2 = (cvm & 2) > 0
    st1 = np.where(s1["lead_off_severe"], CH_STATE_FAILED, np.where(s1["pulse_train"] | s1["acute_art"], CH_STATE_TRANSIENT, CH_STATE_NORMAL)).astype(np.int8)
    st2 = np.where(s2["lead_off_severe"], CH_STATE_FAILED, np.where(s2["pulse_train"] | s2["acute_art"], CH_STATE_TRANSIENT, CH_STATE_NORMAL)).astype(np.int8)
    sqi_wrap = {
        "sqi_state": v2_out["sqi_state"],
        "channel_valid_mask": cvm,
        "ch1_valid": v1,
        "ch2_valid": v2,
        "ch1_state": st1,
        "ch2_state": st2,
        "physiological_suppression": intern["phys_sup"],
        "sqi_ch1": intern["fsm4_sqi_ch1"],
        "sqi_ch2": intern["fsm4_sqi_ch2"],
        "q_inst_ch1": intern["fsm4_q_inst_ch1"],
        "q_inst_ch2": intern["fsm4_q_inst_ch2"],
        "ch1_signals": {"is_transient": s1["pulse_train"] | s1["acute_art"]},
        "ch2_signals": {"is_transient": s2["pulse_train"] | s2["acute_art"]},
    }
    dec = run_e29b_decision(
        feats=d_ch,
        m1_raw=m1_raw,
        m2_raw=m2_raw,
        gw1=gw1,
        c1_1=intern["c1_1"],
        c2_1=intern["c2_1"],
        c1_2=intern["c1_2"],
        c2_2=intern["c2_2_in"],
        sqi_sys=sqi_wrap,
        cfg=d_cfg,
    )
    return {**dec, **sqi_wrap}


def _run_synthetic_fault_and_bsr_b12(
    vital_dir: Path,
    train_cids: List[int],
    locked_v2: Dict[str, Any],
    q_variants: List[Tuple[str, E29BQualityConfig]],
) -> Dict[str, Any]:
    """20-case 6-scenario synthetic fault recall + 128 Hz BSR vs 5s pulse check comparing V2 vs B1/B2 configs."""
    fault_scenarios = (
        "Zero_Flatline",
        "OpenLead_White_08uV",
        "ADC_Freeze_Repeat",
        "DC_Saturation_2000uV",
        "Mains_50Hz_Blowout",
        "Cautery_600uV_Burst",
    )
    recalls_valid: Dict[str, Dict[str, List[float]]] = {qn: {sc: [] for sc in fault_scenarios} for qn, _ in [("V2_OldSQI", None), *q_variants]}
    recalls_fail_or_trans: Dict[str, Dict[str, List[float]]] = {qn: {sc: [] for sc in fault_scenarios} for qn, _ in q_variants}
    n_ok = 0

    for cid in train_cids:
        vp = vital_dir / f"{int(cid):04d}.vital"
        if not vp.exists():
            continue
        try:
            vf = vitaldb.VitalFile(str(vp), track_names=["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
            d_base = extract_eeg_only_feature_dict(vf.find_track("BIS/EEG1_WAV"), vf.find_track("BIS/EEG2_WAV"), float(vf.dtstart), case_id=int(cid))
            del vf
        except Exception:
            continue
        if len(d_base["std_2s_ch1"]) < 400:
            del d_base
            continue

        n_ok += 1
        for scen in fault_scenarios:
            dc = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d_base.items()}
            n = len(dc["std_2s_ch1"])
            sl = slice(max(240, n // 2), min(n, max(240, n // 2) + 60))
            if scen == "Zero_Flatline":
                dc["std_2s_ch1"][sl] = 0.0
                dc["ptp_2s_ch1"][sl] = 0.0
                dc["repeat_frac_ch1"][sl] = 1.0
                dc["absdiff_p99_ch1"][sl] = 0.0
            elif scen == "OpenLead_White_08uV":
                dc["std_2s_ch1"][sl] = 0.8
                dc["ptp_2s_ch1"][sl] = 4.5
                dc["lf_05_3_frac_ch1"][sl] = 0.08
                dc["spec_ent_05_47_ch1"][sl] = 0.95
                dc["absdiff_p99_ch1"][sl] = 1.5
            elif scen == "ADC_Freeze_Repeat":
                dc["repeat_frac_ch1"][sl] = 0.92
                dc["std_2s_ch1"][sl] = 15.0
            elif scen == "DC_Saturation_2000uV":
                dc["raw_dc_abs_ch1"][sl] = 2000.0
            elif scen == "Mains_50Hz_Blowout":
                dc["line50_60_frac_ch1"][sl] = 0.45
                dc["hf_47_63_frac_ch1"][sl] = 0.45
                dc["absdiff_p99_ch1"][sl] = 55.0
            elif scen == "Cautery_600uV_Burst":
                dc["ptp_2s_ch1"][sl] = 650.0
                dc["absdiff_p99_ch1"][sl] = 95.0
                dc["std_2s_ch1"][sl] = 140.0

            v2c = infer_v2_from_eeg_dict(dc, locked_v2, return_internals=True)
            recalls_valid["V2_OldSQI"][scen].append(float(np.mean((v2c["channel_valid_mask"][sl] & 1) == 0)))
            b1 = v2c["f1"]["bsr_clean"]
            b2 = v2c["f2"]["bsr_clean"]
            for qn, qcfg in q_variants:
                sq = compute_e29b_sqi_system(dc, bsr_ch1=b1, bsr_ch2=b2, cfg=qcfg)
                recalls_valid[qn][scen].append(float(np.mean(~sq["ch1_valid"][sl])))
                recalls_fail_or_trans[qn][scen].append(float(np.mean(sq["ch1_state"][sl] != CH_STATE_NORMAL)))
            del dc, v2c
        del d_base
        gc.collect()
        if n_ok >= 20:
            break

    # 128 Hz synthetic genuine BSR vs 5s periodic pulse train (with 25s clean post-pulse recovery)
    rng = np.random.default_rng(20261115)
    t_raw = np.arange(105 * 128) / 128.0
    raw_bsr = 0.7 * np.sin(2 * np.pi * 1.2 * t_raw) + 0.15 * rng.standard_normal(len(t_raw))
    for bs in range(8, 95, 12):
        idx_b = (t_raw >= bs) & (t_raw <= bs + 2.2)
        raw_bsr[idx_b] += 18.0 * np.sin(2 * np.pi * 11.0 * t_raw[idx_b]) + 7.0 * rng.standard_normal(int(np.sum(idx_b)))
    raw_clean_ch2 = 12.0 * np.sin(2 * np.pi * 10.0 * t_raw) + 4.0 * rng.standard_normal(len(t_raw))

    raw_pulse = 12.0 * np.sin(2 * np.pi * 10.0 * t_raw) + 4.0 * rng.standard_normal(len(t_raw))
    for pt in np.arange(20.0, 70.1, 5.0):
        idx_p = int(round(pt * 128.0))
        raw_pulse[idx_p : idx_p + 4] += np.array([140.0, -90.0, 35.0, -15.0])

    class _FakeTrk:
        def __init__(self, vals):
            self.recs = [{"dt": 0.0, "val": vals}]

    d_bsr = extract_eeg_only_feature_dict(_FakeTrk(raw_bsr), _FakeTrk(raw_clean_ch2), dtstart=0.0, case_id=9998)
    d_bsr["openbsr_ch1"][:] = 45.0
    v2_bsr = infer_v2_from_eeg_dict(d_bsr, locked_v2, return_internals=True)

    d_pls = extract_eeg_only_feature_dict(_FakeTrk(raw_pulse), _FakeTrk(raw_clean_ch2), dtstart=0.0, case_id=9999)
    v2_pls = infer_v2_from_eeg_dict(d_pls, locked_v2, return_internals=True)

    m_warm_bsr = d_bsr["seg_elapsed_s"] >= 20.0
    m_active_p = (d_pls["seg_elapsed_s"] >= 26.0) & (d_pls["seg_elapsed_s"] <= 70.0)
    m_post_p = d_pls["seg_elapsed_s"] > 70.5

    raw_syn: Dict[str, Any] = {
        "V2_OldSQI": {
            "bsr_preserved_valid_pct": float(100.0 * np.mean((v2_bsr["channel_valid_mask"][m_warm_bsr] & 1) > 0)),
            "pulse_active_detected_pct": float(100.0 * np.mean(v2_pls["internals"]["ch1_signals"]["pulse_train"][m_active_p])),
            "pulse_post70_hangover_sec": float(np.sum((v2_pls["channel_valid_mask"][m_post_p] & 1) == 0) * 0.5),
            "pulse_post70_flag_sec": float(np.sum(v2_pls["internals"]["ch1_signals"]["pulse_train"][m_post_p]) * 0.5),
        }
    }
    for qn, qcfg in q_variants:
        sq_b = compute_e29b_sqi_system(d_bsr, bsr_ch1=v2_bsr["f1"]["bsr_clean"], bsr_ch2=v2_bsr["f2"]["bsr_clean"], cfg=qcfg)
        sq_p = compute_e29b_sqi_system(d_pls, bsr_ch1=v2_pls["f1"]["bsr_clean"], bsr_ch2=v2_pls["f2"]["bsr_clean"], cfg=qcfg)
        raw_syn[qn] = {
            "bsr_preserved_valid_pct": float(100.0 * np.mean(sq_b["ch1_valid"][m_warm_bsr])),
            "pulse_active_detected_pct": float(100.0 * np.mean(sq_p["ch1_signals"]["pulse_train"][m_active_p])),
            "pulse_active_ch1_state_trans_or_fail_pct": float(100.0 * np.mean(sq_p["ch1_state"][m_active_p] != CH_STATE_NORMAL)),
            "pulse_post70_flag_sec": float(np.sum(sq_p["ch1_signals"]["pulse_train"][m_post_p]) * 0.5),
            "pulse_post70_invalid_sec": float(np.sum(~sq_p["ch1_valid"][m_post_p]) * 0.5),
            "pulse_post70_trans_or_fail_sec": float(np.sum(sq_p["ch1_state"][m_post_p] != CH_STATE_NORMAL) * 0.5),
        }

    return {
        "n_cases": n_ok,
        "fault_recall_pct": {
            qn: {
                sc: {
                    "invalid_pct": float(100.0 * np.mean(recalls_valid[qn][sc])),
                    "trans_or_fail_pct": float(100.0 * np.mean(recalls_fail_or_trans[qn][sc])) if qn in recalls_fail_or_trans else None,
                }
                for sc in fault_scenarios
            }
            for qn in recalls_valid
        },
        "raw_128hz_bsr_vs_5s_pulse": raw_syn,
    }


def run_stage_b12(locked_v2: Dict[str, Any], e28_cfg: E28Config, cfg_v1: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cache_dir = Path(CACHE_V1_DEFAULT)
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    train_cids = [int(cid) for cid in manifest["splits"]["train"] if (cache_dir / "features" / f"{int(cid):04d}.npz").exists()]
    cols = list(dict.fromkeys(["bis", "dev_sqi", "dev_sr", *EEG_ONLY_INFERENCE_COLS]))
    sel_idx = np.asarray([COL_IDX[c] for c in cols], dtype=np.int64)
    cid_splits = np.array_split(np.asarray(train_cids, dtype=np.int32), 6)

    variants = _build_b12_variants(locked_v2)
    fixed_mask_names = (
        "DevSQI_gt90_60_80",
        "DevSQI_gt90_ALL",
        "FixedE28_4State_ge15_ALL",
        "FixedE28_4State_ge15_60_80",
        "FixedE28_LowSQI_15_75",
        "FixedE28_Ch1Outage_cvm2_ge15",
    )
    mae_acc: Dict[str, Dict[str, ExactStatAccum]] = {
        vn: {mn: ExactStatAccum() for mn in fixed_mask_names} for vn, _, _, _ in variants
    }
    own_mask_acc: Dict[str, ExactStatAccum] = {vn: ExactStatAccum() for vn, _, _, _ in variants}
    own_60_acc: Dict[str, ExactStatAccum] = {vn: ExactStatAccum() for vn, _, _, _ in variants}

    rate_keys = (
        "cov_4state_ge15",
        "cov_4state_allwarm",
        "ch1_valid_dev90_all",
        "ch1_valid_dev90_60_80",
        "ch1_valid_dev90_ge80",
        "ch1_valid_dev15_all",
        "fa_clean90_invalid",
        "fa_clean90_fail",
        "fa_clean90_trans",
        "fa_clean90_pulse",
        "bsr_genuine_preserved_valid",
        "bsr_genuine_false_fail",
        "bsr_genuine_false_pulse",
    )
    rel_rates: Dict[str, Dict[str, RateAccum]] = {
        vn: {rk: RateAccum() for rk in rate_keys} for vn, _, _, _ in variants if vn not in ("M0_EEG1_Only", "M1_E28_Locked")
    }
    rec_latencies: Dict[str, List[float]] = {
        vn: [] for vn, _, _, _ in variants if vn not in ("M0_EEG1_Only", "M1_E28_Locked")
    }
    ec = e28_cfg.build_e14_constants(locked_v2)

    for ci, cid_arr in enumerate(cid_splits):
        tc = time.perf_counter()
        d_ch = _load_train_chunk(cache_dir, cid_arr, cols, sel_idx)
        caseid = d_ch["caseid"]
        seg = d_ch["seg"]
        seg_t = d_ch["seg_elapsed_s"]
        bis = d_ch["bis"]
        sqi = d_ch["dev_sqi"]
        sr = d_ch["dev_sr"]

        v2_out = infer_v2_from_eeg_dict(d_ch, locked_v2, return_internals=True)
        intern = v2_out["internals"]
        c1_1, c2_1, c3_1 = intern["c1_1"], intern["c2_1"], intern["c3_1"]
        c1_2, c2_2, c3_2 = intern["c1_2"], intern["c2_2_in"], intern["c3_2"]
        bsr_1, bsr_2 = v2_out["bsr_e24_ch1"], v2_out["bsr_e24_ch2"]
        p47_1, p47_2 = d_ch["pow_47_63_db_ch1"], d_ch["pow_47_63_db_ch2"]

        r1 = compute_e28_mixer(c1_1, c2_1, c3_1, bsr_1, p47_1, ec, e28_cfg.sed_zone_emg, enable_sed_zone_emg=True)
        r2 = compute_e28_mixer(c1_2, c2_2, c3_2, bsr_2, p47_2, ec, e28_cfg.sed_zone_emg, enable_sed_zone_emg=True)
        f_e28 = infer_e28_from_v2_outputs(d_ch, v2_out, locked_v2, e28_cfg, enable_sed_zone_emg=True, use_e28_curves=True, use_e28_fusion=True)

        warm = (seg_t >= 120.0) & np.isfinite(bis)
        sqi_ok = np.isfinite(sqi)
        v2_sqi_state = v2_out["sqi_state"]
        v2_cvm = v2_out["channel_valid_mask"]
        fixed_masks = {
            "DevSQI_gt90_60_80": warm & sqi_ok & (sqi > 90.0) & (bis >= 60.0) & (bis <= 80.0),
            "DevSQI_gt90_ALL": warm & sqi_ok & (sqi > 90.0),
            "FixedE28_4State_ge15_ALL": warm & sqi_ok & (sqi >= 15.0) & (v2_sqi_state == SQI_STATE_VALID_GOOD),
            "FixedE28_4State_ge15_60_80": warm & sqi_ok & (sqi >= 15.0) & (v2_sqi_state == SQI_STATE_VALID_GOOD) & (bis >= 60.0) & (bis <= 80.0),
            "FixedE28_LowSQI_15_75": warm & sqi_ok & (sqi >= 15.0) & (sqi < 75.0) & (v2_sqi_state == SQI_STATE_VALID_GOOD),
            "FixedE28_Ch1Outage_cvm2_ge15": warm & sqi_ok & (sqi >= 15.0) & (v2_cvm == 2),
        }

        # Clean physiological EEG denominators (non-hardware-corrupted clean reference EEG & genuine deep BSR)
        phys_clean90 = (
            warm & sqi_ok & (sqi > 90.0)
            & (d_ch["std_2s_ch1"] >= 3.0) & (d_ch["repeat_frac_ch1"] < 0.25)
            & (d_ch["raw_dc_abs_ch1"] < 800.0) & (d_ch["ptp_2s_ch1"] < 180.0)
            & (d_ch["absdiff_p99_ch1"] < 24.0) & (d_ch["hf_47_63_frac_ch1"] < 0.12)
            & (d_ch["line50_60_frac_ch1"] < 0.10)
        )
        genuine_bsr_ref = (
            warm & sqi_ok & (sqi >= 30.0) & np.isfinite(sr) & (sr >= 5.0) & (d_ch["openbsr_ch1"] >= 5.0)
            & (d_ch["std_2s_ch1"] >= 0.25) & (d_ch["hf_47_63_frac_ch1"] < 0.10)
            & (d_ch["line50_60_frac_ch1"] < 0.08) & (d_ch["ptp_2s_ch1"] < 160.0)
            & (d_ch["repeat_frac_ch1"] < 0.50)
        )
        m_dev90_all = fixed_masks["DevSQI_gt90_ALL"]
        m_dev90_60 = fixed_masks["DevSQI_gt90_60_80"]
        m_dev90_ge80 = m_dev90_all & (bis >= 80.0)
        m_dev15_all = warm & sqi_ok & (sqi >= 15.0)

        for vn, qcfg, dcfg, kind in variants:
            if kind == "m0_ch1":
                pred = f_e28["e28_ch1_only"]
                own_4st = fixed_masks["FixedE28_4State_ge15_ALL"]
            elif kind == "m1_e28":
                pred = f_e28["bis_final"]
                own_4st = fixed_masks["FixedE28_4State_ge15_ALL"]
            else:
                if kind == "v2_m2":
                    out = _run_v2_sqi_into_e29b_decision(d_ch, v2_out, r1["final"], r2["final"], r1["general_weight"], dcfg)
                    disturb_act = (
                        intern["ch1_signals"]["lead_off_severe"]
                        | intern["ch1_signals"]["pulse_train"]
                        | intern["ch1_signals"]["drift_bad"]
                        | intern["ch1_signals"]["acute_art"]
                    )
                    pulse_ch1 = intern["ch1_signals"]["pulse_train"]
                else:
                    sq_sys = compute_e29b_sqi_system(d_ch, bsr_ch1=v2_out["f1"]["bsr_clean"], bsr_ch2=v2_out["f2"]["bsr_clean"], cfg=qcfg)
                    dec = run_e29b_decision(
                        d_ch, r1["final"], r2["final"], r1["general_weight"],
                        c1_1, c2_1, c1_2, c2_2, sq_sys, cfg=dcfg,
                    )
                    out = {**dec, **sq_sys}
                    c1s = sq_sys["ch1_signals"]
                    disturb_act = c1s["is_disconnected"] | c1s["severe_hard_art"] | c1s["pulse_train"] | c1s["drift_bad"] | c1s["acute_art"]
                    pulse_ch1 = c1s["pulse_train"]

                pred = out["bis_final"]
                own_4st = warm & sqi_ok & (sqi >= 15.0) & (out["sqi_state"] == SQI_STATE_VALID_GOOD)

                rr = rel_rates[vn]
                rr["cov_4state_ge15"].update(out["sqi_state"] == SQI_STATE_VALID_GOOD, m_dev15_all)
                rr["cov_4state_allwarm"].update(out["sqi_state"] == SQI_STATE_VALID_GOOD, seg_t >= 120.0)
                rr["ch1_valid_dev90_all"].update(out["ch1_valid"], m_dev90_all)
                rr["ch1_valid_dev90_60_80"].update(out["ch1_valid"], m_dev90_60)
                rr["ch1_valid_dev90_ge80"].update(out["ch1_valid"], m_dev90_ge80)
                rr["ch1_valid_dev15_all"].update(out["ch1_valid"], m_dev15_all)
                rr["fa_clean90_invalid"].update(~out["ch1_valid"], phys_clean90)
                rr["fa_clean90_fail"].update(out["ch1_state"] == CH_STATE_FAILED, phys_clean90)
                rr["fa_clean90_trans"].update(out["ch1_state"] == CH_STATE_TRANSIENT, phys_clean90)
                rr["fa_clean90_pulse"].update(pulse_ch1, phys_clean90)
                rr["bsr_genuine_preserved_valid"].update(out["ch1_valid"], genuine_bsr_ref)
                rr["bsr_genuine_false_fail"].update(out["ch1_state"] == CH_STATE_FAILED, genuine_bsr_ref)
                rr["bsr_genuine_false_pulse"].update(pulse_ch1, genuine_bsr_ref)
                rec_latencies[vn].extend(_compute_recovery_latencies(disturb_act, out["ch1_valid"], caseid, seg, seg_t))

            for mn, mk in fixed_masks.items():
                mae_acc[vn][mn].update(pred, bis, caseid, mk)
            own_mask_acc[vn].update(pred, bis, caseid, own_4st)
            own_60_acc[vn].update(pred, bis, caseid, own_4st & (bis >= 60.0) & (bis <= 80.0))

        print(f"[B1+B2] Chunk {ci + 1}/6 ({len(cid_arr)} cases) finished in {time.perf_counter() - tc:.1f}s", flush=True)
        del d_ch, v2_out, r1, r2, f_e28
        gc.collect()

    # 20-case synthetic fault recall + 128 Hz synthetic BSR vs 5s pulse train check
    vital_dir = Path(cfg_v1["data"]["nas_clinical_csv"]).parent / "vital_files"
    q_var_syn = [(vn, qcfg) for vn, qcfg, _, kind in variants if kind == "e29b" and qcfg is not None]
    syn_res = _run_synthetic_fault_and_bsr_b12(vital_dir, train_cids, locked_v2, q_var_syn)

    res = {
        "split": "train_658",
        "elapsed_sec": float(time.perf_counter() - t0),
        "fixed_mask_metrics": {
            vn: {mn: mae_acc[vn][mn].summarize() for mn in fixed_mask_names} for vn, _, _, _ in variants
        },
        "own_4state_metrics": {
            vn: {"ALL": own_mask_acc[vn].summarize(), "BIS_60_80": own_60_acc[vn].summarize()} for vn, _, _, _ in variants
        },
        "reliability_rates": {
            vn: {rk: ra.summarize() for rk, ra in rdict.items()} for vn, rdict in rel_rates.items()
        },
        "recovery_latency_sec": {
            vn: {
                "n_events": len(lats),
                "mean": float(np.mean(lats)) if lats else float("nan"),
                "median": float(np.median(lats)) if lats else float("nan"),
                "p90": float(np.percentile(lats, 90)) if lats else float("nan"),
            }
            for vn, lats in rec_latencies.items()
        },
        "synthetic_fault_and_128hz": syn_res,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json_clean(OUT_DIR / "e29b_b12_results.json", res)

    print("\n=== B1+B2 FIXED-MASK MAE SUMMARY (Train 658) ===")
    hdr = f"{'Model':30s} | {'Dev90[60-80]':>12s} | {'Dev90 ALL':>9s} | {'Fix4St ALL':>10s} | {'LowSQI15-75':>11s} | {'FixCh1Out':>9s} | {'Own4St ALL':>10s}"
    print(hdr)
    for vn, _, _, _ in variants:
        fm = res["fixed_mask_metrics"][vn]
        om = res["own_4state_metrics"][vn]["ALL"]
        print(
            f"{vn:30s} | {fm['DevSQI_gt90_60_80']['mae']:12.3f} | {fm['DevSQI_gt90_ALL']['mae']:9.3f} | "
            f"{fm['FixedE28_4State_ge15_ALL']['mae']:10.3f} | {fm['FixedE28_LowSQI_15_75']['mae']:11.3f} | "
            f"{fm['FixedE28_Ch1Outage_cvm2_ge15']['mae']:9.3f} | {om['mae']:10.3f}"
        )

    print("\n=== B1+B2 RELIABILITY, COVERAGE, FALSE ALARMS & RECOVERY (Train 658) ===")
    hdr2 = f"{'Variant':28s} | {'Cov>=15%':>8s} | {'V90[60-80]%':>11s} | {'V90[>=80]%':>10s} | {'FA_Inv%':>7s} | {'BSR_Keep%':>9s} | {'RecMed/P90s':>11s}"
    print(hdr2)
    for vn, rdict in res["reliability_rates"].items():
        lat = res["recovery_latency_sec"][vn]
        print(
            f"{vn:28s} | {rdict['cov_4state_ge15']['pct']:8.2f} | {rdict['ch1_valid_dev90_60_80']['pct']:11.2f} | "
            f"{rdict['ch1_valid_dev90_ge80']['pct']:10.2f} | {rdict['fa_clean90_invalid']['pct']:7.2f} | "
            f"{rdict['bsr_genuine_preserved_valid']['pct']:9.2f} | {lat['median']:4.1f}/{lat['p90']:4.1f}s"
        )
    return res


def _build_b3_variants() -> List[Tuple[str, Optional[E29BQualityConfig], Optional[E29BDecisionConfig], str]]:
    q_soft_short = E29BQualityConfig(pulse_recovery_mode="short_hold", q_ema_tau_sec=10.0, clean_recover_epochs=4, transient_switches_outage=False)
    q_out_short = E29BQualityConfig(pulse_recovery_mode="short_hold", q_ema_tau_sec=10.0, clean_recover_epochs=4, transient_switches_outage=True)
    q_soft_early = E29BQualityConfig(pulse_recovery_mode="early_exit", q_ema_tau_sec=10.0, clean_recover_epochs=4, transient_switches_outage=False)
    return [
        ("M0_EEG1_Only", None, None, "m0_ch1"),
        ("M1_E28_Locked", None, None, "m1_e28"),
        ("M2_SelectOnly_ShortOut", q_out_short, E29BDecisionConfig(mode="M2_SelectOnly"), "e29b"),
        ("M2_SelectOnly_ShortSoft", q_soft_short, E29BDecisionConfig(mode="M2_SelectOnly"), "e29b"),
        ("M3a_Soft_CleanDeepOnly", q_soft_short, E29BDecisionConfig(mode="M3_CondFusion", transient_w2_weight=0.0, enable_hf_rescue=False), "e29b"),
        ("M3b_Soft_CleanPlusTrans", q_soft_short, E29BDecisionConfig(mode="M3_CondFusion", transient_w2_weight=0.50, enable_hf_rescue=False), "e29b"),
        ("M3c_Soft_Full_B3", q_soft_short, E29BDecisionConfig(mode="M3_CondFusion", transient_w2_weight=0.50, enable_hf_rescue=True), "e29b"),
        ("M3d_Soft_RescueOnly_NoClean", q_soft_short, E29BDecisionConfig(mode="M3_CondFusion", clean_blend_w2=0.0, transient_w2_weight=0.50, enable_hf_rescue=True), "e29b"),
        ("M3e_Out_Full_B3", q_out_short, E29BDecisionConfig(mode="M3_CondFusion", transient_w2_weight=0.50, enable_hf_rescue=True), "e29b"),
        ("M3f_Early_Soft_Full_B3", q_soft_early, E29BDecisionConfig(mode="M3_CondFusion", transient_w2_weight=0.50, enable_hf_rescue=True), "e29b"),
    ]


def run_stage_b3(locked_v2: Dict[str, Any], e28_cfg: E28Config) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cache_dir = Path(CACHE_V1_DEFAULT)
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    train_cids = [int(cid) for cid in manifest["splits"]["train"] if (cache_dir / "features" / f"{int(cid):04d}.npz").exists()]
    cols = list(dict.fromkeys(["bis", "dev_sqi", "dev_sr", *EEG_ONLY_INFERENCE_COLS]))
    sel_idx = np.asarray([COL_IDX[c] for c in cols], dtype=np.int64)
    cid_splits = np.array_split(np.asarray(train_cids, dtype=np.int32), 6)

    variants = _build_b3_variants()
    metric_keys = (
        "Dev90_60_80", "Dev90_ALL", "Dev90_0_20", "Dev90_20_40_BSR0", "Dev90_20_40_BSRgt0",
        "Dev90_40_60", "Dev90_80_100",
        "Fix4St_ALL", "Fix4St_60_80", "Fix4St_0_20", "Fix4St_20_40_BSRgt0", "Fix4St_40_60", "Fix4St_80_100",
        "FixLowSQI_15_75", "FixCh1Out_cvm2", "FixCh2Out_cvm1",
        "Phase_STEADY", "Phase_INDUCTION", "Phase_EMERGENCE",
        "Own4St_ALL", "Own4St_60_80", "OwnCh1Out_ALL",
    )
    acc: Dict[str, Dict[str, ExactStatAccum]] = {
        vn: {mk: ExactStatAccum() for mk in metric_keys} for vn, _, _, _ in variants
    }
    diag: Dict[str, Dict[str, Any]] = {
        vn: {"w2_sum": 0.0, "n_warm": 0, "n_w2_gt05": 0, "n_w2_ge80": 0, "n_pos_rescue": 0, "n_switches": 0, "n_own_valid": 0}
        for vn, _, _, _ in variants
    }
    ec = e28_cfg.build_e14_constants(locked_v2)

    for ci, cid_arr in enumerate(cid_splits):
        tc = time.perf_counter()
        d_ch = _load_train_chunk(cache_dir, cid_arr, cols, sel_idx)
        caseid = d_ch["caseid"]
        seg = d_ch["seg"]
        seg_t = d_ch["seg_elapsed_s"]
        bis = d_ch["bis"]
        sqi = d_ch["dev_sqi"]
        sr = d_ch["dev_sr"]

        v2_out = infer_v2_from_eeg_dict(d_ch, locked_v2, return_internals=True)
        intern = v2_out["internals"]
        c1_1, c2_1, c3_1 = intern["c1_1"], intern["c2_1"], intern["c3_1"]
        c1_2, c2_2, c3_2 = intern["c1_2"], intern["c2_2_in"], intern["c3_2"]
        bsr_1, bsr_2 = v2_out["bsr_e24_ch1"], v2_out["bsr_e24_ch2"]
        p47_1, p47_2 = d_ch["pow_47_63_db_ch1"], d_ch["pow_47_63_db_ch2"]

        r1 = compute_e28_mixer(c1_1, c2_1, c3_1, bsr_1, p47_1, ec, e28_cfg.sed_zone_emg, enable_sed_zone_emg=True)
        r2 = compute_e28_mixer(c1_2, c2_2, c3_2, bsr_2, p47_2, ec, e28_cfg.sed_zone_emg, enable_sed_zone_emg=True)
        f_e28 = infer_e28_from_v2_outputs(d_ch, v2_out, locked_v2, e28_cfg, enable_sed_zone_emg=True, use_e28_curves=True, use_e28_fusion=True)

        # Deduplicate SQI runs per chunk (only 3 distinct E29BQualityConfigs)
        sqi_cache: Dict[str, Dict[str, Any]] = {}
        for _, qcfg, _, kind in variants:
            if kind != "e29b" or qcfg is None:
                continue
            qkey = f"{qcfg.pulse_recovery_mode}_{int(qcfg.transient_switches_outage)}"
            if qkey not in sqi_cache:
                sqi_cache[qkey] = compute_e29b_sqi_system(
                    d_ch, bsr_ch1=v2_out["f1"]["bsr_clean"], bsr_ch2=v2_out["f2"]["bsr_clean"], cfg=qcfg
                )

        warm = (seg_t >= 120.0) & np.isfinite(bis)
        sqi_ok = np.isfinite(sqi)
        bsr_ref = np.where(np.isfinite(sr), sr, bsr_1)
        v2_sqi_state = v2_out["sqi_state"]
        v2_cvm = v2_out["channel_valid_mask"]
        d30 = causal_shift_epochs(bis, caseid, seg, -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(bis, caseid, seg, 30)
        slope_ok = np.isfinite(d30)

        mk90 = warm & sqi_ok & (sqi > 90.0)
        mk4s = warm & sqi_ok & (sqi >= 15.0) & (v2_sqi_state == SQI_STATE_VALID_GOOD)
        masks = {
            "Dev90_60_80": mk90 & (bis >= 60.0) & (bis < 80.0),
            "Dev90_ALL": mk90,
            "Dev90_0_20": mk90 & (bis >= 0.0) & (bis < 20.0),
            "Dev90_20_40_BSR0": mk90 & (bis >= 20.0) & (bis < 40.0) & (bsr_ref == 0.0),
            "Dev90_20_40_BSRgt0": mk90 & (bis >= 20.0) & (bis < 40.0) & (bsr_ref > 0.0),
            "Dev90_40_60": mk90 & (bis >= 40.0) & (bis < 60.0),
            "Dev90_80_100": mk90 & (bis >= 80.0) & (bis <= 100.0),
            "Fix4St_ALL": mk4s,
            "Fix4St_60_80": mk4s & (bis >= 60.0) & (bis < 80.0),
            "Fix4St_0_20": mk4s & (bis >= 0.0) & (bis < 20.0),
            "Fix4St_20_40_BSRgt0": mk4s & (bis >= 20.0) & (bis < 40.0) & (bsr_ref > 0.0),
            "Fix4St_40_60": mk4s & (bis >= 40.0) & (bis < 60.0),
            "Fix4St_80_100": mk4s & (bis >= 80.0) & (bis <= 100.0),
            "FixLowSQI_15_75": warm & sqi_ok & (sqi >= 15.0) & (sqi < 75.0) & (v2_sqi_state == SQI_STATE_VALID_GOOD),
            "FixCh1Out_cvm2": warm & sqi_ok & (sqi >= 15.0) & (v2_cvm == 2),
            "FixCh2Out_cvm1": warm & sqi_ok & (sqi >= 15.0) & (v2_cvm == 1),
            "Phase_STEADY": mk90 & slope_ok & (np.abs(d30) <= 3.0),
            "Phase_INDUCTION": mk90 & slope_ok & (d30 <= -8.0),
            "Phase_EMERGENCE": mk90 & slope_ok & (d30 >= 8.0),
        }

        warm_ge15 = warm & sqi_ok & (sqi >= 15.0)
        for vn, qcfg, dcfg, kind in variants:
            if kind == "m0_ch1":
                pred = f_e28["e28_ch1_only"]
                w2_v = np.zeros_like(pred)
                sw_v = np.zeros(len(pred), dtype=bool)
                pos_r = np.zeros(len(pred), dtype=bool)
                own4 = mk4s
                own_c1o = masks["FixCh1Out_cvm2"]
            elif kind == "m1_e28":
                pred = f_e28["bis_final"]
                w2_v = f_e28["w2"]
                sw_v = f_e28["switch_events"]
                pos_r = f_e28["pos_inflation_rescue"]
                own4 = mk4s
                own_c1o = masks["FixCh1Out_cvm2"]
            else:
                qkey = f"{qcfg.pulse_recovery_mode}_{int(qcfg.transient_switches_outage)}"
                sq_sys = sqi_cache[qkey]
                dec = run_e29b_decision(
                    d_ch, r1["final"], r2["final"], r1["general_weight"],
                    c1_1, c2_1, c1_2, c2_2, sq_sys, cfg=dcfg,
                )
                pred = dec["bis_final"]
                w2_v = dec["w2"]
                sw_v = dec["switch_events"]
                pos_r = dec["pos_rescue_mask"]
                own4 = warm_ge15 & (sq_sys["sqi_state"] == SQI_STATE_VALID_GOOD)
                own_c1o = warm_ge15 & (sq_sys["channel_valid_mask"] == 2)

            for mk, mv in masks.items():
                acc[vn][mk].update(pred, bis, caseid, mv)
            acc[vn]["Own4St_ALL"].update(pred, bis, caseid, own4)
            acc[vn]["Own4St_60_80"].update(pred, bis, caseid, own4 & (bis >= 60.0) & (bis < 80.0))
            acc[vn]["OwnCh1Out_ALL"].update(pred, bis, caseid, own_c1o)

            dg = diag[vn]
            dg["w2_sum"] += float(np.sum(np.nan_to_num(w2_v[warm_ge15], nan=0.0)))
            dg["n_warm"] += int(np.sum(warm_ge15))
            dg["n_w2_gt05"] += int(np.sum(w2_v[warm_ge15] > 0.05))
            dg["n_w2_ge80"] += int(np.sum(w2_v[warm_ge15] >= 0.80))
            dg["n_pos_rescue"] += int(np.sum(pos_r & warm_ge15))
            dg["n_switches"] += int(np.sum(sw_v & warm_ge15))
            dg["n_own_valid"] += int(np.sum(own4))

        print(f"[B3] Chunk {ci + 1}/6 ({len(cid_arr)} cases) finished in {time.perf_counter() - tc:.1f}s", flush=True)
        del d_ch, v2_out, r1, r2, f_e28, sqi_cache
        gc.collect()

    summary_diag = {}
    for vn, dg in diag.items():
        nw = max(1, dg["n_warm"])
        hrs = dg["n_warm"] * 0.5 / 3600.0
        summary_diag[vn] = {
            "n_warm_ge15": dg["n_warm"],
            "own_4st_cov_pct": float(100.0 * dg["n_own_valid"] / nw),
            "mean_w2": float(dg["w2_sum"] / nw),
            "pct_w2_gt05": float(100.0 * dg["n_w2_gt05"] / nw),
            "pct_w2_ge80": float(100.0 * dg["n_w2_ge80"] / nw),
            "pct_pos_rescue": float(100.0 * dg["n_pos_rescue"] / nw),
            "switches_per_hour": float(dg["n_switches"] / hrs),
        }

    res = {
        "split": "train_658",
        "elapsed_sec": float(time.perf_counter() - t0),
        "metrics": {vn: {mk: acc[vn][mk].summarize() for mk in metric_keys} for vn, _, _, _ in variants},
        "diagnostics": summary_diag,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json_clean(OUT_DIR / "e29b_b3_results.json", res)

    print("\n=== STEP 3 (B3) HEAD-TO-HEAD: M0 vs M1_E28 vs M2_SelectOnly vs M3_CondFusion (Train 658) ===")
    print(f"{'Model':28s} | {'Dev90[60-80]':>12s} | {'Dev90 ALL':>9s} | {'Fix4St ALL':>10s} | {'LowSQI15-75':>11s} | {'FixCh1Out':>9s} | {'INDUCT':>6s} | {'EMERG':>6s} | {'Sw/hr':>5s}")
    for vn, _, _, _ in variants:
        m = res["metrics"][vn]
        dg = summary_diag[vn]
        print(
            f"{vn:28s} | {m['Dev90_60_80']['mae']:12.3f} | {m['Dev90_ALL']['mae']:9.3f} | "
            f"{m['Fix4St_ALL']['mae']:10.3f} | {m['FixLowSQI_15_75']['mae']:11.3f} | "
            f"{m['FixCh1Out_cvm2']['mae']:9.3f} | {m['Phase_INDUCTION']['mae']:6.3f} | "
            f"{m['Phase_EMERGENCE']['mae']:6.3f} | {dg['switches_per_hour']:5.2f}"
        )
    return res


def _build_b4_cv_variants() -> List[Tuple[str, Optional[E29BQualityConfig], Optional[E29BDecisionConfig], str]]:
    q_soft_s4 = E29BQualityConfig(
        pulse_recovery_mode="short_hold", q_ema_tau_sec=10.0, clean_recover_epochs=4,
        transient_switches_outage=False, drift_switches_outage=True,
    )
    q_out_s4 = E29BQualityConfig(
        pulse_recovery_mode="short_hold", q_ema_tau_sec=10.0, clean_recover_epochs=4,
        transient_switches_outage=True, drift_switches_outage=True,
    )
    q_early_s4 = E29BQualityConfig(
        pulse_recovery_mode="early_exit", pulse_early_exit_clean_epochs=14,
        q_ema_tau_sec=10.0, clean_recover_epochs=4,
        transient_switches_outage=False, drift_switches_outage=True,
    )
    f2_kwargs = dict(
        mode="M3_CondFusion",
        clean_blend_w2=0.20,
        clean_require_pair_close=True,
        transient_w2_weight=0.65,
        soft_switch_q1_max=64.0,
        soft_switch_y1_cap=74.0,
        enable_mag_hf_scale=True,
        hf_rescue_max_weight=0.88,
        hf_rescue_light_thresh=58.0,
        hf_rescue_light_w2_cap=0.45,
        hf_rescue_awake_cap=74.0,
        hf_rescue_awake_y2_min=65.0,
    )
    return [
        ("M0_EEG1_Only", None, None, "m0_ch1"),
        ("M1_E28_Locked", None, None, "m1_e28"),
        ("B3_Ref", q_soft_s4, E29BDecisionConfig(mode="M3_CondFusion"), "e29b"),
        (
            "B4_F1_BiAwake74_Cap45",
            q_soft_s4,
            E29BDecisionConfig(**{**f2_kwargs, "clean_blend_w2": 0.10, "transient_w2_weight": 0.50}),
            "e29b",
        ),
        (
            "B4_F2_BiAwake74_Cap45_Conc20",
            q_soft_s4,
            E29BDecisionConfig(**f2_kwargs),
            "e29b",
        ),
        (
            "B4_F3_BiAwake74_ExtraEvLight",
            q_soft_s4,
            E29BDecisionConfig(
                **{
                    **f2_kwargs,
                    "hf_rescue_light_extra_ev": 1,
                    "hf_rescue_dc2_min": 1.6,
                    "hf_rescue_dc1_min": 0.9,
                    "hf_rescue_dp47_min": 2.8,
                }
            ),
            "e29b",
        ),
        (
            "B4_F4_ShortOut_BiAwake74",
            q_out_s4,
            E29BDecisionConfig(**f2_kwargs),
            "e29b",
        ),
        (
            "B4_F5_EarlySoft_BiAwake74",
            q_early_s4,
            E29BDecisionConfig(**f2_kwargs),
            "e29b",
        ),
        (
            "B4_F6_F2_QAsym50",
            q_soft_s4,
            E29BDecisionConfig(**{**f2_kwargs, "qual_asym_max_w2": 0.50, "qual_asym_y1_cap": 58.0}),
            "e29b",
        ),
    ]


def run_stage_b4_cv(locked_v2: Dict[str, Any], e28_cfg: E28Config, cfg_v1: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cache_dir = Path(CACHE_V1_DEFAULT)
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    train_cids = [int(cid) for cid in manifest["splits"]["train"] if (cache_dir / "features" / f"{int(cid):04d}.npz").exists()]
    smap = load_subject_map(Path(cfg_v1["data"]["nas_clinical_csv"]))

    # Strict 5-fold subject-disjoint assignment on Train 658
    subj_groups: Dict[str, List[int]] = {}
    for cid in sorted(train_cids):
        sub = smap.get(int(cid), f"cid_{cid}")
        subj_groups.setdefault(sub, []).append(int(cid))
    uniq_subs = sorted(subj_groups.keys())
    case_to_fold: Dict[int, int] = {}
    fold_subjs: List[set[str]] = [set() for _ in range(5)]
    for s_idx, sub in enumerate(uniq_subs):
        fid = s_idx % 5
        fold_subjs[fid].add(sub)
        for cid in subj_groups[sub]:
            case_to_fold[int(cid)] = fid
    for fi in range(5):
        for fj in range(fi + 1, 5):
            assert len(fold_subjs[fi] & fold_subjs[fj]) == 0, "CV subject leak!"

    cols = list(dict.fromkeys(["bis", "dev_sqi", "dev_sr", *EEG_ONLY_INFERENCE_COLS]))
    sel_idx = np.asarray([COL_IDX[c] for c in cols], dtype=np.int64)
    cid_splits = np.array_split(np.asarray(train_cids, dtype=np.int32), 6)

    variants = _build_b4_cv_variants()
    cv_metrics = ("Dev90_60_80", "Dev90_ALL", "Dev90_80_100", "Fix4St_ALL", "Fix4St_60_80", "FixLowSQI_15_75", "FixCh1Out_cvm2", "Phase_INDUCTION", "Phase_EMERGENCE", "Own4St_ALL")
    full_acc: Dict[str, Dict[str, ExactStatAccum]] = {vn: {mk: ExactStatAccum() for mk in cv_metrics} for vn, _, _, _ in variants}
    fold_acc: List[Dict[str, Dict[str, ExactStatAccum]]] = [
        {vn: {mk: ExactStatAccum() for mk in cv_metrics} for vn, _, _, _ in variants} for _ in range(5)
    ]
    cov_rates: Dict[str, Dict[str, RateAccum]] = {
        vn: {rk: RateAccum() for rk in ("cov_4st_ge15", "v90_60_80", "v90_ge80", "fa_clean90", "bsr_keep", "pos_rescue", "switches")}
        for vn, _, _, _ in variants if vn not in ("M0_EEG1_Only", "M1_E28_Locked")
    }
    ec = e28_cfg.build_e14_constants(locked_v2)

    for ci, cid_arr in enumerate(cid_splits):
        tc = time.perf_counter()
        d_ch = _load_train_chunk(cache_dir, cid_arr, cols, sel_idx)
        caseid = d_ch["caseid"]
        seg = d_ch["seg"]
        seg_t = d_ch["seg_elapsed_s"]
        bis = d_ch["bis"]
        sqi = d_ch["dev_sqi"]
        sr = d_ch["dev_sr"]

        v2_out = infer_v2_from_eeg_dict(d_ch, locked_v2, return_internals=True)
        intern = v2_out["internals"]
        c1_1, c2_1, c3_1 = intern["c1_1"], intern["c2_1"], intern["c3_1"]
        c1_2, c2_2, c3_2 = intern["c1_2"], intern["c2_2_in"], intern["c3_2"]
        bsr_1, bsr_2 = v2_out["bsr_e24_ch1"], v2_out["bsr_e24_ch2"]
        p47_1, p47_2 = d_ch["pow_47_63_db_ch1"], d_ch["pow_47_63_db_ch2"]

        r1 = compute_e28_mixer(c1_1, c2_1, c3_1, bsr_1, p47_1, ec, e28_cfg.sed_zone_emg, enable_sed_zone_emg=True)
        r2 = compute_e28_mixer(c1_2, c2_2, c3_2, bsr_2, p47_2, ec, e28_cfg.sed_zone_emg, enable_sed_zone_emg=True)
        f_e28 = infer_e28_from_v2_outputs(d_ch, v2_out, locked_v2, e28_cfg, enable_sed_zone_emg=True, use_e28_curves=True, use_e28_fusion=True)

        sqi_cache: Dict[tuple, Dict[str, Any]] = {}
        for _, qcfg, _, kind in variants:
            if kind != "e29b" or qcfg is None:
                continue
            qkey = (qcfg.pulse_recovery_mode, qcfg.q_ema_tau_sec, qcfg.clean_recover_epochs, qcfg.transient_switches_outage, qcfg.drift_switches_outage)
            if qkey not in sqi_cache:
                sqi_cache[qkey] = compute_e29b_sqi_system(
                    d_ch, bsr_ch1=v2_out["f1"]["bsr_clean"], bsr_ch2=v2_out["f2"]["bsr_clean"], cfg=qcfg
                )

        warm = (seg_t >= 120.0) & np.isfinite(bis)
        sqi_ok = np.isfinite(sqi)
        v2_sqi_state = v2_out["sqi_state"]
        v2_cvm = v2_out["channel_valid_mask"]
        d30 = causal_shift_epochs(bis, caseid, seg, -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(bis, caseid, seg, 30)
        slope_ok = np.isfinite(d30)
        mk90 = warm & sqi_ok & (sqi > 90.0)
        mk4s = warm & sqi_ok & (sqi >= 15.0) & (v2_sqi_state == SQI_STATE_VALID_GOOD)
        warm_ge15 = warm & sqi_ok & (sqi >= 15.0)

        phys_clean90 = (
            mk90 & (d_ch["std_2s_ch1"] >= 3.0) & (d_ch["repeat_frac_ch1"] < 0.25)
            & (d_ch["raw_dc_abs_ch1"] < 800.0) & (d_ch["ptp_2s_ch1"] < 180.0)
            & (d_ch["absdiff_p99_ch1"] < 24.0) & (d_ch["hf_47_63_frac_ch1"] < 0.12)
            & (d_ch["line50_60_frac_ch1"] < 0.10)
        )
        genuine_bsr_ref = (
            warm & sqi_ok & (sqi >= 30.0) & np.isfinite(sr) & (sr >= 5.0) & (d_ch["openbsr_ch1"] >= 5.0)
            & (d_ch["std_2s_ch1"] >= 0.25) & (d_ch["hf_47_63_frac_ch1"] < 0.10)
            & (d_ch["line50_60_frac_ch1"] < 0.08) & (d_ch["ptp_2s_ch1"] < 160.0)
            & (d_ch["repeat_frac_ch1"] < 0.50)
        )

        # Precompute fold masks for this chunk
        fold_of_epoch = np.array([case_to_fold[int(c)] for c in caseid.tolist()], dtype=np.int8)
        fold_masks = [fold_of_epoch == fi for fi in range(5)]

        masks = {
            "Dev90_60_80": mk90 & (bis >= 60.0) & (bis < 80.0),
            "Dev90_ALL": mk90,
            "Dev90_80_100": mk90 & (bis >= 80.0) & (bis <= 100.0),
            "Fix4St_ALL": mk4s,
            "Fix4St_60_80": mk4s & (bis >= 60.0) & (bis < 80.0),
            "FixLowSQI_15_75": warm & sqi_ok & (sqi >= 15.0) & (sqi < 75.0) & (v2_sqi_state == SQI_STATE_VALID_GOOD),
            "FixCh1Out_cvm2": warm & sqi_ok & (sqi >= 15.0) & (v2_cvm == 2),
            "Phase_INDUCTION": mk90 & slope_ok & (d30 <= -8.0),
            "Phase_EMERGENCE": mk90 & slope_ok & (d30 >= 8.0),
        }

        for vn, qcfg, dcfg, kind in variants:
            if kind == "m0_ch1":
                pred = f_e28["e28_ch1_only"]
                own4 = mk4s
            elif kind == "m1_e28":
                pred = f_e28["bis_final"]
                own4 = mk4s
            else:
                qkey = (qcfg.pulse_recovery_mode, qcfg.q_ema_tau_sec, qcfg.clean_recover_epochs, qcfg.transient_switches_outage, qcfg.drift_switches_outage)
                sq_sys = sqi_cache[qkey]
                dec = run_e29b_decision(
                    d_ch, r1["final"], r2["final"], r1["general_weight"],
                    c1_1, c2_1, c1_2, c2_2, sq_sys, cfg=dcfg,
                )
                pred = dec["bis_final"]
                own4 = warm_ge15 & (sq_sys["sqi_state"] == SQI_STATE_VALID_GOOD)

                cr = cov_rates[vn]
                cr["cov_4st_ge15"].update(sq_sys["sqi_state"] == SQI_STATE_VALID_GOOD, warm_ge15)
                cr["v90_60_80"].update(sq_sys["ch1_valid"], masks["Dev90_60_80"])
                cr["v90_ge80"].update(sq_sys["ch1_valid"], masks["Dev90_80_100"])
                cr["fa_clean90"].update(~sq_sys["ch1_valid"], phys_clean90)
                cr["bsr_keep"].update(sq_sys["ch1_valid"], genuine_bsr_ref)
                cr["pos_rescue"].update(dec["pos_rescue_mask"], warm_ge15)
                cr["switches"].update(dec["switch_events"], warm_ge15)

            for mk, mv in masks.items():
                full_acc[vn][mk].update(pred, bis, caseid, mv)
                for fi in range(5):
                    fold_acc[fi][vn][mk].update(pred, bis, caseid, mv & fold_masks[fi])
            full_acc[vn]["Own4St_ALL"].update(pred, bis, caseid, own4)
            for fi in range(5):
                fold_acc[fi][vn]["Own4St_ALL"].update(pred, bis, caseid, own4 & fold_masks[fi])

        print(f"[B4_CV] Chunk {ci + 1}/6 ({len(cid_arr)} cases) finished in {time.perf_counter() - tc:.1f}s", flush=True)
        del d_ch, v2_out, r1, r2, f_e28, sqi_cache
        gc.collect()

    full_sum = {vn: {mk: full_acc[vn][mk].summarize() for mk in cv_metrics} for vn, _, _, _ in variants}
    fold_sum = {
        vn: {
            mk: {
                "fold_maes": [float(fold_acc[fi][vn][mk].summarize()["mae"]) for fi in range(5)],
                "mean_fold_mae": float(np.mean([fold_acc[fi][vn][mk].summarize()["mae"] for fi in range(5)])),
                "max_fold_mae": float(np.max([fold_acc[fi][vn][mk].summarize()["mae"] for fi in range(5)])),
                "wins_vs_e28": int(sum(
                    1 for fi in range(5)
                    if fold_acc[fi][vn][mk].summarize()["mae"] < fold_acc[fi]["M1_E28_Locked"][mk].summarize()["mae"]
                )),
            }
            for mk in cv_metrics
        }
        for vn, _, _, _ in variants
    }
    cov_sum = {
        vn: {
            rk: (float(ra.num / (ra.den * 0.5 / 3600.0)) if rk == "switches" else ra.summarize()["pct"])
            for rk, ra in rdict.items()
        }
        for vn, rdict in cov_rates.items()
    }
    cand_cfgs = {
        vn: E29BConfig(quality=qcfg, decision=dcfg, metadata={"candidate": vn}).to_dict()
        for vn, qcfg, dcfg, kind in variants
        if kind == "e29b" and qcfg is not None and dcfg is not None
    }
    res = {
        "split": "train_658_5fold_subject_disjoint_cv",
        "fold_subject_counts": [len(s) for s in fold_subjs],
        "elapsed_sec": float(time.perf_counter() - t0),
        "full_train_metrics": full_sum,
        "cv_5fold_summary": fold_sum,
        "reliability_and_switches": cov_sum,
        "candidate_configs": cand_cfgs,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json_clean(OUT_DIR / "e29b_b4_cv_results.json", res)

    print("\n=== STEP 4 (B4) 5-FOLD SUBJECT-DISJOINT CV ON TRAIN 658 ===")
    print(f"{'Candidate':29s} | {'D90[60-80]':>10s} | {'D90_ALL':>7s} | {'80-100':>6s} | {'Fix4St':>6s} | {'Own4St':>6s} | {'LowSQI':>6s} | {'Ch1Out':>6s} | {'IND':>5s} | {'EMG':>5s} | {'Cov%':>5s} | {'Sw/h':>5s} | {'W60/W4S':>7s}")
    for vn, _, _, _ in variants:
        fm = full_sum[vn]
        fs = fold_sum[vn]
        cov = cov_sum[vn]["cov_4st_ge15"] if vn in cov_sum else 90.17
        sw_hr = cov_sum[vn]["switches"] if vn in cov_sum else 0.0
        w60 = fs["Dev90_60_80"]["wins_vs_e28"]
        w4s = fs["Fix4St_ALL"]["wins_vs_e28"]
        print(
            f"{vn:29s} | {fm['Dev90_60_80']['mae']:10.3f} | {fm['Dev90_ALL']['mae']:7.3f} | "
            f"{fm['Dev90_80_100']['mae']:6.3f} | {fm['Fix4St_ALL']['mae']:6.3f} | "
            f"{fm['Own4St_ALL']['mae']:6.3f} | {fm['FixLowSQI_15_75']['mae']:6.3f} | "
            f"{fm['FixCh1Out_cvm2']['mae']:6.3f} | {fm['Phase_INDUCTION']['mae']:5.3f} | "
            f"{fm['Phase_EMERGENCE']['mae']:5.3f} | {cov:5.2f} | {sw_hr:5.1f} |   {w60}/5,{w4s}/5"
        )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["b12", "b3", "b4_cv"], default="b4_cv")
    args = ap.parse_args()
    locked_v2 = json.loads(LOCKED_V2_PATH.read_text(encoding="utf-8"))
    e28_cfg = E28Config.from_json(DEFAULT_E28_CONFIG_PATH)
    cfg_v1 = json.loads(CFG_DEFAULT.read_text(encoding="utf-8"))

    if args.stage == "b12":
        run_stage_b12(locked_v2, e28_cfg, cfg_v1)
    elif args.stage == "b3":
        run_stage_b3(locked_v2, e28_cfg)
    elif args.stage == "b4_cv":
        run_stage_b4_cv(locked_v2, e28_cfg, cfg_v1)


if __name__ == "__main__":
    main()
