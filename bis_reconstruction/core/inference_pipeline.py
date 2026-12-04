"""Pure EEG-only locked inference pipeline for clinical edge execution & independence auditing.

This module computes BIS Vista-reconstructed depth estimates, OpenBSR states, and
deterministic Rule-SQI masks solely from 128 Hz dual-channel EEG tracks
(``BIS/EEG1_WAV`` and ``BIS/EEG2_WAV``) without accepting or accessing any
commercial monitor outputs (``BIS/BIS``, ``BIS/SQI``, ``BIS/SR``, ``BIS/EMG``,
``BIS/SEF``, or ``BIS/TOTPOW``).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from bis_reconstruction.core.artifact_quality import (
    FourStateSQIConfig,
    QualityRuleConfig,
    apply_bounded_hold,
    compute_adaptive_regime_dual_weights,
    compute_deterministic_sqi,
    compute_four_state_sqi,
    compute_instant_channel_quality,
    select_dual_channel_with_hysteresis,
)
from bis_reconstruction.core.ingest_timebase import ContiguousDualSegment, stitch_dual_eeg_segments
from bis_reconstruction.core.mixer_e14 import E14CalibConstants, e14_mixer
from bis_reconstruction.core.openbsr import OpenBSRE24Config, refine_openbsr_e24, run_openbsr_state_machine
from bis_reconstruction.core.output_timing import causal_ema
from bis_reconstruction.core.spectral_features import COL_IDX, FEATURE_COLS, FLAG_BITS, extract_segment_features

_COMMERCIAL_DUMMY_KEYS = (
    "bis",
    "bis_nearest",
    "dt_bis_asof",
    "dev_sqi",
    "dev_sr",
    "dev_sr_nearest",
    "dev_emg",
    "dev_sef",
    "dev_totpow",
)

EEG_ONLY_INFERENCE_COLS: List[str] = [
    "c1_ob_ch1",
    "c2_ob_ch1",
    "c3_ob_ch1",
    "openbsr_ch1",
    "valid_psd_cnt_ob_ch1",
    "pow_47_63_db_ch1",
    "c1_ob_ch2",
    "c2_ob_ch2",
    "c3_ob_ch2",
    "openbsr_ch2",
    "valid_psd_cnt_ob_ch2",
    "pow_47_63_db_ch2",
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
    "ch1_ch2_corr_2s",
]


def _unpack_flag_array(flags: np.ndarray, bit: int) -> np.ndarray:
    return ((flags >> int(bit)) & 1) != 0


def extract_eeg_only_feature_dict(
    trk_e1,
    trk_e2,
    dtstart: float,
    case_id: int = 0,
    macro_gap_s: float = 0.25,
) -> Dict[str, Any]:
    """Extract EEG-only feature dictionary directly from raw EEG1/EEG2 tracks."""
    segments: List[ContiguousDualSegment]
    segments, stitch_meta = stitch_dual_eeg_segments(
        trk_e1,
        trk_e2,
        dtstart=float(dtstart),
        fs=128.0,
        macro_gap_s=float(macro_gap_s),
    )
    if not segments:
        raise ValueError("No valid contiguous dual-channel EEG segments found.")

    x_list: List[np.ndarray] = []
    f_list: List[np.ndarray] = []
    t_list: List[np.ndarray] = []
    seg_list: List[np.ndarray] = []

    for seg in segments:
        nan_vec = np.full(seg.n_epochs, np.nan, dtype=np.float64)
        targets = {k: nan_vec for k in _COMMERCIAL_DUMMY_KEYS}
        x_seg, f_seg = extract_segment_features(seg, targets)
        x_list.append(x_seg)
        f_list.append(f_seg)
        t_list.append(np.column_stack([seg.t_pc, seg.seg_elapsed_s]).astype(np.float64))
        seg_list.append(np.full(seg.n_epochs, int(seg.seg_id), dtype=np.int32))

    x_all = np.vstack(x_list)
    flags_all = np.concatenate(f_list)
    time_all = np.vstack(t_list)
    seg_all = np.concatenate(seg_list)
    n = int(len(x_all))

    d: Dict[str, Any] = {
        "caseid": np.full(n, int(case_id), dtype=np.int32),
        "seg": seg_all,
        "t_pc": time_all[:, 0],
        "seg_elapsed_s": time_all[:, 1],
        "flags": flags_all,
        "flag_bits": dict(FLAG_BITS),
        "stitch_meta": stitch_meta,
    }
    for col in EEG_ONLY_INFERENCE_COLS:
        d[col] = x_all[:, COL_IDX[col]].astype(np.float64)
    return d


def infer_locked_from_eeg_dict(d: Dict[str, Any], locked_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run the locked E20 white-box estimation and Rule-SQI gating strictly from EEG features."""
    e14_cfg = E14CalibConstants(**locked_cfg["e14_constants"])
    qbase = QualityRuleConfig(**locked_cfg["quality_rule_base"])
    hyst_cfg = locked_cfg["dual_channel_hysteresis"]
    fsm_cfg = locked_cfg["openbsr_fsm"]

    ob1 = _unpack_flag_array(d["flags"], d["flag_bits"]["openbsr_map_ch1"])
    ob2 = _unpack_flag_array(d["flags"], d["flag_bits"]["openbsr_map_ch2"])

    iq1 = compute_instant_channel_quality(d, "ch1", qbase)
    iq2 = compute_instant_channel_quality(d, "ch2", qbase)
    q1_s = causal_ema(iq1["q_inst"], d["caseid"], d["seg"], tau_sec=10.0)
    q2_s = causal_ema(iq2["q_inst"], d["caseid"], d["seg"], tau_sec=10.0)

    f1 = run_openbsr_state_machine(
        d["caseid"],
        d["seg"],
        ob1,
        d["openbsr_ch1"],
        d["valid_psd_cnt_ob_ch1"],
        d["c1_ob_ch1"],
        d["c2_ob_ch1"],
        d["c3_ob_ch1"],
        invalid_bsr_mask=iq1["hard_bad"],
        hold_isoelectric=bool(fsm_cfg["hold_isoelectric"]),
        max_hold_epochs=int(fsm_cfg["max_hold_epochs"]),
    )
    f2 = run_openbsr_state_machine(
        d["caseid"],
        d["seg"],
        ob2,
        d["openbsr_ch2"],
        d["valid_psd_cnt_ob_ch2"],
        d["c1_ob_ch2"],
        d["c2_ob_ch2"],
        d["c3_ob_ch2"],
        invalid_bsr_mask=iq2["hard_bad"],
        hold_isoelectric=bool(fsm_cfg["hold_isoelectric"]),
        max_hold_epochs=int(fsm_cfg["max_hold_epochs"]),
    )

    c1_1, c2_1, c3_1, bsr_1 = f1["C1_held"], f1["C2_held"], f1["C3_held"], f1["bsr_clean"]
    c1_2 = f2["C1_held"] - e14_cfg.ch2_dc1
    c2_2 = f2["C2_held"] - e14_cfg.ch2_dc2
    c3_2 = f2["C3_held"] - e14_cfg.ch2_dc3
    bsr_2 = f2["bsr_clean"]

    orig_ch1 = e14_mixer(
        c1_1, c2_1, c3_1, bsr_1, d["pow_47_63_db_ch1"], e14_cfg,
        use_emg_deconv=False, use_bsr_comp_nl=False, use_calibrated_curves=False, use_soft_gate=False,
    )["final"]

    e14_ch1_raw = e14_mixer(c1_1, c2_1, c3_1, bsr_1, d["pow_47_63_db_ch1"], e14_cfg)["final"]
    e14_ch2_raw = e14_mixer(c1_2, c2_2, c3_2, bsr_2, d["pow_47_63_db_ch2"], e14_cfg)["final"]

    boost = float(hyst_cfg["ch1_consensus_weight_boost"])
    w1 = np.where(iq1["hard_bad"] | (~np.isfinite(e14_ch1_raw)), 0.0, (boost * np.maximum(q1_s, 1.0)) ** 2)
    w2 = np.where(iq2["hard_bad"] | (~np.isfinite(e14_ch2_raw)), 0.0, np.maximum(q2_s, 1.0) ** 2)
    w_sum = w1 + w2
    e14_dual = np.where(
        w_sum > 0,
        (w1 * np.nan_to_num(e14_ch1_raw) + w2 * np.nan_to_num(e14_ch2_raw)) / np.maximum(w_sum, 1e-12),
        e14_ch1_raw,
    )

    e14_5_ch1 = causal_ema(e14_ch1_raw, d["caseid"], d["seg"], tau_sec=e14_cfg.ema_tau_sec)
    e14_5_locked = causal_ema(e14_dual, d["caseid"], d["seg"], tau_sec=e14_cfg.ema_tau_sec)

    operating_points: Dict[str, Dict[str, np.ndarray]] = {}
    for op_name, op_p in locked_cfg["quality_operating_points"].items():
        qop = QualityRuleConfig(**{**locked_cfg["quality_rule_base"], **op_p})
        r1 = compute_deterministic_sqi(d, "ch1", qop)
        if op_p["use_dual_corr"]:
            r2 = compute_deterministic_sqi(d, "ch2", qop)
            ch = select_dual_channel_with_hysteresis(
                r1["sqi"],
                r2["sqi"],
                r1["hard_bad"],
                r2["hard_bad"],
                d["caseid"],
                d["seg"],
                margin=float(hyst_cfg["margin"]),
                dwell_epochs=int(hyst_cfg["dwell_epochs"]),
                primary_preferring=bool(hyst_cfg["primary_preferring"]),
                ch1_ok_floor=float(hyst_cfg["ch1_ok_floor"]),
                return_margin=float(hyst_cfg["return_margin"]),
            )
            gate = np.where(ch == 2, r2["gate"], r1["gate"])
            sqi_sel = np.where(ch == 2, r2["sqi"], r1["sqi"])
            operating_points[op_name] = {
                "sqi_ch1": r1["sqi"],
                "sqi_ch2": r2["sqi"],
                "sqi_selected": sqi_sel,
                "selected_channel": ch,
                "gate": gate,
            }
        else:
            operating_points[op_name] = {
                "sqi_ch1": r1["sqi"],
                "sqi_selected": r1["sqi"],
                "selected_channel": np.ones(len(r1["sqi"]), dtype=np.int8),
                "gate": r1["gate"],
            }

    return {
        "orig_ch1": orig_ch1,
        "e14_5_ch1": e14_5_ch1,
        "e14_5_locked": e14_5_locked,
        "iq1_hard_bad": iq1["hard_bad"],
        "iq2_hard_bad": iq2["hard_bad"],
        "iq1_q_inst": iq1["q_inst"],
        "iq2_q_inst": iq2["q_inst"],
        "q1_s": q1_s,
        "q2_s": q2_s,
        "f1": f1,
        "f2": f2,
        "operating_points": operating_points,
    }


def infer_locked_from_vital_file(
    vf,
    locked_cfg: Dict[str, Any],
    case_id: int = 0,
) -> Dict[str, Any]:
    """Run locked EEG-only inference from an opened VitalFile (reads ONLY EEG1/EEG2)."""
    trk_e1 = vf.find_track("BIS/EEG1_WAV")
    trk_e2 = vf.find_track("BIS/EEG2_WAV")
    macro_gap_s = float(locked_cfg["ingest"]["macro_gap_s"])
    d = extract_eeg_only_feature_dict(trk_e1, trk_e2, float(vf.dtstart), case_id=case_id, macro_gap_s=macro_gap_s)
    out = infer_locked_from_eeg_dict(d, locked_cfg)
    out["features"] = d
    return out


def _nan_safe_blend(raw1: np.ndarray, raw2: np.ndarray, w2: np.ndarray) -> np.ndarray:
    f1 = np.isfinite(raw1)
    f2 = np.isfinite(raw2)
    r1 = np.where(f1, raw1, 0.0)
    r2 = np.where(f2, raw2, 0.0)
    return np.where(f1 & f2, (1.0 - w2) * r1 + w2 * r2, np.where(f1, r1, np.where(f2, r2, np.nan)))


def infer_v2_from_eeg_dict(
    d: Dict[str, Any],
    locked_v2_cfg: Dict[str, Any],
    return_internals: bool = False,
) -> Dict[str, Any]:
    """Run locked v2 (E23-B + E24 + E25 + 4-state Rule-SQI) white-box inference strictly from EEG features."""
    e14_cfg = E14CalibConstants(**locked_v2_cfg["e14_constants"])
    qbase = QualityRuleConfig(**locked_v2_cfg["quality_rule_base"])
    hyst_cfg = locked_v2_cfg["dual_channel_hysteresis"]
    fsm_openbsr_cfg = locked_v2_cfg["openbsr_fsm"]

    sqi4_raw = dict(locked_v2_cfg.get("four_state_sqi", {}))
    sqi4_fields = {k: v for k, v in sqi4_raw.items() if k in FourStateSQIConfig.__dataclass_fields__}
    fsm4_cfg = FourStateSQIConfig(**sqi4_fields)

    bsr_raw = dict(locked_v2_cfg.get("openbsr_e24", {}))
    bsr_fields = {k: v for k, v in bsr_raw.items() if k in OpenBSRE24Config.__dataclass_fields__}
    bsr_cfg = OpenBSRE24Config(**bsr_fields)

    caseid = d["caseid"]
    seg = d["seg"]
    ob1 = _unpack_flag_array(d["flags"], d["flag_bits"]["openbsr_map_ch1"])
    ob2 = _unpack_flag_array(d["flags"], d["flag_bits"]["openbsr_map_ch2"])

    iq1 = compute_instant_channel_quality(d, "ch1", qbase)
    iq2 = compute_instant_channel_quality(d, "ch2", qbase)
    q1_s = causal_ema(iq1["q_inst"], caseid, seg, tau_sec=10.0)
    q2_s = causal_ema(iq2["q_inst"], caseid, seg, tau_sec=10.0)

    f1 = run_openbsr_state_machine(
        caseid,
        seg,
        ob1,
        d["openbsr_ch1"],
        d["valid_psd_cnt_ob_ch1"],
        d["c1_ob_ch1"],
        d["c2_ob_ch1"],
        d["c3_ob_ch1"],
        invalid_bsr_mask=iq1["hard_bad"],
        hold_isoelectric=bool(fsm_openbsr_cfg["hold_isoelectric"]),
        max_hold_epochs=int(fsm_openbsr_cfg["max_hold_epochs"]),
    )
    f2 = run_openbsr_state_machine(
        caseid,
        seg,
        ob2,
        d["openbsr_ch2"],
        d["valid_psd_cnt_ob_ch2"],
        d["c1_ob_ch2"],
        d["c2_ob_ch2"],
        d["c3_ob_ch2"],
        invalid_bsr_mask=iq2["hard_bad"],
        hold_isoelectric=bool(fsm_openbsr_cfg["hold_isoelectric"]),
        max_hold_epochs=int(fsm_openbsr_cfg["max_hold_epochs"]),
    )

    fsm4 = compute_four_state_sqi(d, bsr_ch1=f1["bsr_clean"], bsr_ch2=f2["bsr_clean"], cfg=fsm4_cfg)
    cvm = fsm4["channel_valid_mask"]
    v1 = (cvm & 1) != 0
    v2 = (cvm & 2) != 0

    c1_1, c2_1, c3_1 = f1["C1_held"], f1["C2_held"], f1["C3_held"]
    c1_2 = f2["C1_held"] - e14_cfg.ch2_dc1
    c2_2_base = f2["C2_held"] - e14_cfg.ch2_dc2
    c3_2 = f2["C3_held"] - e14_cfg.ch2_dc3

    ref = refine_openbsr_e24(
        caseid,
        seg,
        ob1,
        ob2,
        f1["bsr_clean"],
        f2["bsr_clean"],
        c2_1,
        c3_1,
        c2_2_base,
        c3_2,
        d["std_2s_ch1"],
        d["std_2s_ch2"],
        v1,
        v2,
        iq1["hard_bad"],
        iq2["hard_bad"],
        cfg=bsr_cfg,
    )
    bsr_1 = ref["b1_e24"]
    bsr_2 = ref["b2_e24"]

    c3_light_thresh = float(sqi4_raw.get("c3_light_thresh", hyst_cfg.get("c3_light_thresh", 6.0)))
    c3_light_span = float(sqi4_raw.get("c3_light_span", hyst_cfg.get("c3_light_span", 3.0)))
    c3_1_safe = np.clip(np.where(np.isfinite(c3_1), c3_1, 5.0), -15.0, 25.0)
    light_ind = np.clip((c3_light_thresh - c3_1_safe) / max(c3_light_span, 1e-6), 0.0, 1.0)
    c2_2_in = c2_2_base + float(e14_cfg.ch2_c2_light) * light_ind

    m1 = e14_mixer(c1_1, c2_1, c3_1, bsr_1, d["pow_47_63_db_ch1"], e14_cfg)
    m2 = e14_mixer(c1_2, c2_2_in, c3_2, bsr_2, d["pow_47_63_db_ch2"], e14_cfg)

    boost = float(hyst_cfg.get("ch1_consensus_weight_boost", 1.15))
    k_conf = float(hyst_cfg.get("k_gw_conflict", e14_cfg.k_gw_conflict))
    if k_conf <= 0.0:
        k_conf = 6.0
    crossfade_tau_sec = float(sqi4_raw.get("crossfade_tau_sec", fsm4_cfg.crossfade_tau_sec))

    sel = compute_adaptive_regime_dual_weights(
        m1["final"],
        m2["final"],
        m1["general_weight"],
        m2["general_weight"],
        c3_1,
        q1_s,
        q2_s,
        iq1["hard_bad"],
        iq2["hard_bad"],
        cvm,
        caseid,
        seg,
        boost=boost,
        k_conflict=k_conf,
        crossfade_tau_sec=crossfade_tau_sec,
        c3_light_thresh=c3_light_thresh,
        c3_light_span=c3_light_span,
    )
    raw_dual = _nan_safe_blend(m1["final"], m2["final"], sel["w2_smooth"])

    v2_ch1_only = causal_ema(m1["final"], caseid, seg, tau_sec=e14_cfg.ema_tau_sec)
    v2_ch2_only = causal_ema(m2["final"], caseid, seg, tau_sec=e14_cfg.ema_tau_sec)
    v2_locked_raw = causal_ema(raw_dual, caseid, seg, tau_sec=e14_cfg.ema_tau_sec)
    held = apply_bounded_hold(v2_locked_raw, fsm4["sqi_state"], caseid, seg)

    out: Dict[str, Any] = {
        "v2_ch1_only": v2_ch1_only,
        "v2_ch2_only": v2_ch2_only,
        "v2_locked_raw": v2_locked_raw,
        "v2_locked_realtime": held["bis_realtime"],
        "v2_locked_held": held["bis_with_hold"],
        "sqi_state": fsm4["sqi_state"],
        "channel_valid_mask": cvm,
        "sqi4_ch1_valid": fsm4["ch1_valid"],
        "w2_smooth": sel["w2_smooth"],
        "active_channel": sel["active_channel"],
        "iq1_hard_bad": iq1["hard_bad"],
        "iq2_hard_bad": iq2["hard_bad"],
        "q1_s": q1_s,
        "q2_s": q2_s,
        "f1": f1,
        "f2": f2,
        "bsr_e24_ch1": bsr_1,
        "bsr_e24_ch2": bsr_2,
    }
    if return_internals:
        out["internals"] = {
            "m1_final": m1["final"],
            "m2_final": m2["final"],
            "gw1": m1["general_weight"],
            "gw2": m2["general_weight"],
            "c1_1": c1_1,
            "c2_1": c2_1,
            "c3_1": c3_1,
            "c1_2": c1_2,
            "c2_2_base": c2_2_base,
            "c2_2_in": c2_2_in,
            "c3_2": c3_2,
            "fsm4_sqi_ch1": fsm4["sqi_ch1"],
            "fsm4_sqi_ch2": fsm4["sqi_ch2"],
            "fsm4_q_inst_ch1": fsm4["q_inst_ch1"],
            "fsm4_q_inst_ch2": fsm4["q_inst_ch2"],
            "phys_sup": fsm4["physiological_suppression"],
            "ch1_signals": fsm4["ch1_signals"],
            "ch2_signals": fsm4["ch2_signals"],
            "sel": sel,
            "m1": m1,
            "m2": m2,
        }
    return out


def infer_v2_from_vital_file(
    vf,
    locked_v2_cfg: Dict[str, Any],
    case_id: int = 0,
) -> Dict[str, Any]:
    """Run locked v2 EEG-only inference from an opened VitalFile (reads ONLY EEG1/EEG2)."""
    trk_e1 = vf.find_track("BIS/EEG1_WAV")
    trk_e2 = vf.find_track("BIS/EEG2_WAV")
    macro_gap_s = float(locked_v2_cfg["ingest"]["macro_gap_s"])
    d = extract_eeg_only_feature_dict(trk_e1, trk_e2, float(vf.dtstart), case_id=case_id, macro_gap_s=macro_gap_s)
    out = infer_v2_from_eeg_dict(d, locked_v2_cfg)
    out["features"] = d
    return out
