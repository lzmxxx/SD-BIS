"""E30-C Dual-Channel Independent Hard Gating & Arbitration Audit (STRICTLY Train 658 ONLY).

Enforced constraints (from E30 architectural lock & AGENTS.md):
  1. Strict Train-658-only scope: Validation (141) and Blind (300) cases/subjects NEVER loaded or touched.
  2. Strict dual-channel independence: EEG1 and EEG2 compute identical frozen BIS formulas
     (OpenBSR + compute_e28_mixer + causal_ema) and independent single-channel SQI (B5_Proposed_E30B
     primary, B4_ShallowProtect and B0_Baseline_E29B controls) with zero sibling reads.
  3. Hard gating output ONLY: output is exact ch1 BIS, exact ch2 BIS, or NaN (active_channel == 0);
     zero numerical blending or cross-channel parameter mixing.
  4. Causal primary-fallback arbitration with confirmation & recovery dwell hysteresis to prevent
     unnecessary switching and ping-pong chatter while preserving fast fault takeover.
  5. Complete paired comparison against fixed EEG1/EEG2 controls, E28/E29B dual references,
     naive BestSQI_B0, 2000x subject-clustered bootstrap 95% CIs, and real 128 Hz fault/double-outage trials.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    compute_e29b_sqi_system,
    run_e29b_decision,
)
from bis_reconstruction.core.e30_pipeline import (  # noqa: E402
    E30Config,
    E30SelectionConfig,
    OUTPUT_BASIS_RAW,
    SINGLE_CHANNEL_FEATURE_STEMS,
    extract_single_channel_features,
    infer_e30_from_eeg_dict,
    select_single_channel_bis_e30,
)
from bis_reconstruction.core.e30b_sqi import (  # noqa: E402
    E30BSQIConfig,
    evaluate_sqi_variant,
)
from bis_reconstruction.core.eval_helpers import (  # noqa: E402
    CACHE_V1_DEFAULT,
    save_json_clean,
    setup_mpl,
)
from bis_reconstruction.core.inference_pipeline import (  # noqa: E402
    EEG_ONLY_INFERENCE_COLS,
    extract_eeg_only_feature_dict,
    infer_v2_from_eeg_dict,
)
from bis_reconstruction.core.io_loader import load_subject_map  # noqa: E402
from bis_reconstruction.core.openbsr import compute_segment_boundaries  # noqa: E402
from bis_reconstruction.core.output_timing import causal_shift_epochs  # noqa: E402
from bis_reconstruction.core.spectral_features import COL_IDX, FLAG_BITS  # noqa: E402
from bis_reconstruction.experiments.e29b_b12_b3_sweep import ExactStatAccum  # noqa: E402
from bis_reconstruction.experiments.e30b_sqi_audit import (  # noqa: E402
    FAULT_TYPES,
    INJ_CACHE_DEFAULT,
    NAS_CLINICAL_DEFAULT,
    NAS_VITAL_DEFAULT,
    _SimpleTrack,
    _inject_fault_waveform,
    _select_injection_cases,
)


OUT_DIR_DEFAULT = ROOT / "bis_reconstruction" / "reports" / "e30"
LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"
FS_HZ = 128.0
WARMUP_SEC = 15.0

COLS_UNION = list(
    dict.fromkeys(
        [
            "bis",
            "dev_sqi",
            "dev_sr",
            *EEG_ONLY_INFERENCE_COLS,
            *[f"{s}_ch1" for s in SINGLE_CHANNEL_FEATURE_STEMS],
            *[f"{s}_ch2" for s in SINGLE_CHANNEL_FEATURE_STEMS],
        ]
    )
)
SEL_IDX = np.asarray([COL_IDX[c] for c in COLS_UNION], dtype=np.int64)

STRATA_ORDER = (
    "WARM_ALL",
    "D90_ALL",
    "D90_WARM",
    "DSQI15_ALL",
    "DS15_20_60",
    "D90_60_80",
    "DS15_60_80",
    "DS15_80_100",
    "BSR_GENUINE",
    "LOW_DEV_SQI_15_75",
    "INDUCTION_D90",
    "EMERGENCE_D90",
    "BOTH_HEALTHY_B5",
    "CH1_UNUSABLE_CH2_OK_B5",
    "CH1_UNUSABLE_CH2_OK_DS15",
    "CH1_UNUSABLE_CH2_OK_DS15_49",
    "BOTH_UNUSABLE_B5",
)

DYN_STRATA = (
    "WARM_ALL",
    "D90_ALL",
    "D90_WARM",
    "DSQI15_ALL",
    "DS15_60_80",
    "DS15_80_100",
    "BSR_GENUINE",
    "BOTH_HEALTHY_B5",
    "CH1_UNUSABLE_CH2_OK_B5",
    "CH1_UNUSABLE_CH2_OK_DS15",
    "CH1_UNUSABLE_CH2_OK_DS15_49",
    "BOTH_UNUSABLE_B5",
    "LOW_DEV_SQI_15_75",
)

# Policy definitions evaluated side-by-side on identical Train 658 BIS trajectories
# Tuple: (policy_name, sqi_variant, kind, sel_cfg_kwargs)
POLICY_SPECS: List[Tuple[str, str, str, Dict[str, Any]]] = [
    # Fixed single-channel controls (never switch)
    ("EEG1_Raw_Fixed", "B5_Proposed_E30B", "raw_ch1", {}),
    ("EEG2_Raw_Fixed", "B5_Proposed_E30B", "raw_ch2", {}),
    (
        "EEG1_Gated_B5",
        "B5_Proposed_E30B",
        "select",
        {"mode": "ch1_only", "output_basis": OUTPUT_BASIS_RAW},
    ),
    (
        "EEG2_Gated_B5",
        "B5_Proposed_E30B",
        "select",
        {"mode": "ch2_only", "output_basis": OUTPUT_BASIS_RAW},
    ),
    # Primary E30-C dwell schedule ablation on B5_Proposed_E30B (hard primary-fallback)
    (
        "E30C_B5_D0_Instant",
        "B5_Proposed_E30B",
        "select",
        {
            "mode": "primary_fallback",
            "output_basis": OUTPUT_BASIS_RAW,
            "primary_channel": 1,
            "confirm_fail_epochs": 1,
            "confirm_soft_epochs": 1,
            "recover_dwell_epochs": 1,
            "min_fallback_epochs": 1,
            "recover_require_normal_state": False,
        },
    ),
    (
        "E30C_B5_D1_Fast",
        "B5_Proposed_E30B",
        "select",
        {
            "mode": "primary_fallback",
            "output_basis": OUTPUT_BASIS_RAW,
            "primary_channel": 1,
            "confirm_fail_epochs": 2,
            "confirm_soft_epochs": 4,
            "recover_dwell_epochs": 6,
            "min_fallback_epochs": 6,
            "recover_require_normal_state": True,
        },
    ),
    (
        "E30C_B5_D2_Balanced",
        "B5_Proposed_E30B",
        "select",
        {
            "mode": "primary_fallback",
            "output_basis": OUTPUT_BASIS_RAW,
            "primary_channel": 1,
            "confirm_fail_epochs": 2,
            "confirm_soft_epochs": 6,
            "recover_dwell_epochs": 10,
            "min_fallback_epochs": 8,
            "recover_require_normal_state": True,
        },
    ),
    (
        "E30C_B5_D3_Calm",
        "B5_Proposed_E30B",
        "select",
        {
            "mode": "primary_fallback",
            "output_basis": OUTPUT_BASIS_RAW,
            "primary_channel": 1,
            "confirm_fail_epochs": 3,
            "confirm_soft_epochs": 8,
            "recover_dwell_epochs": 16,
            "min_fallback_epochs": 12,
            "recover_require_normal_state": True,
        },
    ),
    (
        "E30C_B5_D4_Strict",
        "B5_Proposed_E30B",
        "select",
        {
            "mode": "primary_fallback",
            "output_basis": OUTPUT_BASIS_RAW,
            "primary_channel": 1,
            "confirm_fail_epochs": 4,
            "confirm_soft_epochs": 12,
            "recover_dwell_epochs": 20,
            "min_fallback_epochs": 16,
            "recover_require_normal_state": True,
        },
    ),
    # SQI variant controls under D0 & D2
    (
        "E30C_B4_D0",
        "B4_ShallowProtect",
        "select",
        {
            "mode": "primary_fallback",
            "output_basis": OUTPUT_BASIS_RAW,
            "primary_channel": 1,
            "confirm_fail_epochs": 1,
            "confirm_soft_epochs": 1,
            "recover_dwell_epochs": 1,
            "min_fallback_epochs": 1,
            "recover_require_normal_state": False,
        },
    ),
    (
        "E30C_B4_D2",
        "B4_ShallowProtect",
        "select",
        {
            "mode": "primary_fallback",
            "output_basis": OUTPUT_BASIS_RAW,
            "primary_channel": 1,
            "confirm_fail_epochs": 2,
            "confirm_soft_epochs": 6,
            "recover_dwell_epochs": 10,
            "min_fallback_epochs": 8,
            "recover_require_normal_state": True,
        },
    ),
    (
        "E30C_B0_D0",
        "B0_Baseline_E29B",
        "select",
        {
            "mode": "primary_fallback",
            "output_basis": OUTPUT_BASIS_RAW,
            "primary_channel": 1,
            "confirm_fail_epochs": 1,
            "confirm_soft_epochs": 1,
            "recover_dwell_epochs": 1,
            "min_fallback_epochs": 1,
            "recover_require_normal_state": False,
        },
    ),
    (
        "E30C_B0_D2",
        "B0_Baseline_E29B",
        "select",
        {
            "mode": "primary_fallback",
            "output_basis": OUTPUT_BASIS_RAW,
            "primary_channel": 1,
            "confirm_fail_epochs": 2,
            "confirm_soft_epochs": 6,
            "recover_dwell_epochs": 10,
            "min_fallback_epochs": 8,
            "recover_require_normal_state": True,
        },
    ),
    # Naive BestSQI & historical dual-fusion baselines
    (
        "Naive_BestSQI_B0",
        "B0_Baseline_E29B",
        "select",
        {"mode": "best_valid_sqi", "output_basis": OUTPUT_BASIS_RAW, "sqi_switch_margin": 0.0},
    ),
    ("Ref_E28_Dual", "Historical", "ref_e28", {}),
    ("Ref_E29B_Dual", "Historical", "ref_e29b", {}),
]

POLICY_NAMES = [p[0] for p in POLICY_SPECS]


def _load_case_dict(feat_dir: Path, cid: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    npz_path = feat_dir / f"{int(cid):04d}.npz"
    with np.load(npz_path, allow_pickle=False) as z:
        x_sel = z["x"][:, SEL_IDX]
        flags = np.asarray(z["flags"], dtype=np.uint32)
        t_mat = np.asarray(z["time"], dtype=np.float64)
        seg = np.asarray(z["seg_id"], dtype=np.int32)
    n = len(seg)
    feats: Dict[str, Any] = {
        "caseid": np.full(n, int(cid), dtype=np.int32),
        "seg": seg,
        "t_pc": t_mat[:, 0].astype(np.float64, copy=False),
        "seg_elapsed_s": t_mat[:, 1].astype(np.float64, copy=False),
        "flags": flags,
        "flag_bits": dict(FLAG_BITS),
    }
    for j, cname in enumerate(COLS_UNION):
        feats[cname] = x_sel[:, j].astype(np.float64, copy=False)
    ev = {
        "bis": feats["bis"],
        "dev_sqi": feats["dev_sqi"],
        "dev_sr": feats["dev_sr"],
    }
    return feats, ev


def _count_ch2_episodes_and_switches(
    active: np.ndarray,
    seg: np.ndarray,
    mask: np.ndarray,
    collect_ep_lens: bool = True,
) -> Dict[str, Any]:
    """Measure channel occupancy, switches, fallback entries, and Ch2 episode durations inside mask."""
    n_mask = int(np.sum(mask))
    if n_mask == 0:
        return {
            "n_mask": 0,
            "n_valid": 0,
            "n_ch1": 0,
            "n_ch2": 0,
            "n_inv": 0,
            "n_sw": 0,
            "n_to_ch2": 0,
            "n_to_ch1_from_ch2": 0,
            "n_drop_inv": 0,
            "ch2_ep_lens_ep": [],
        }

    act = np.asarray(active, dtype=np.int8)
    m_ch1 = mask & (act == 1)
    m_ch2 = mask & (act == 2)
    m_inv = mask & (act == 0)

    same_prev = np.r_[False, (seg[1:] == seg[:-1]) & mask[1:] & mask[:-1]]
    prev_act = np.r_[act[0], act[:-1]]
    n_sw = int(np.sum(same_prev & (act != prev_act)))
    n_to_ch2 = int(np.sum(same_prev & (act == 2) & (prev_act != 2)))
    n_to_ch1_from_ch2 = int(np.sum(same_prev & (act == 1) & (prev_act == 2)))
    n_drop_inv = int(np.sum(same_prev & (act == 0) & (prev_act != 0)))

    ch2_ep_lens: List[int] = []
    if collect_ep_lens:
        in_m_ch2 = (mask & (act == 2)).tolist()
        seg_l = seg.tolist()
        run_len = 0
        prev_seg = None
        for f, sg in zip(in_m_ch2, seg_l):
            if f and (prev_seg is None or sg == prev_seg):
                run_len += 1
            elif f:
                if run_len > 0:
                    ch2_ep_lens.append(run_len)
                run_len = 1
            else:
                if run_len > 0:
                    ch2_ep_lens.append(run_len)
                    run_len = 0
            prev_seg = sg
        if run_len > 0:
            ch2_ep_lens.append(run_len)

    return {
        "n_mask": n_mask,
        "n_valid": int(np.sum(mask & (act != 0))),
        "n_ch1": int(np.sum(m_ch1)),
        "n_ch2": int(np.sum(m_ch2)),
        "n_inv": int(np.sum(m_inv)),
        "n_sw": n_sw,
        "n_to_ch2": n_to_ch2,
        "n_to_ch1_from_ch2": n_to_ch1_from_ch2,
        "n_drop_inv": n_drop_inv,
        "ch2_ep_lens_ep": ch2_ep_lens,
    }


def _evaluate_policy_outputs(
    feats: Dict[str, Any],
    cfg_b5: E30Config,
    locked_v2: Dict[str, Any],
    e28_cfg: E28Config,
    e29b_cfg: E29BConfig,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Dict[str, Any]]]:
    """Compute frozen single-channel BIS plus all gating/control policies identically on one case/dict."""
    out_b5 = infer_e30_from_eeg_dict(feats, cfg_b5)
    ch1_b5 = out_b5["ch1"]
    ch2_b5 = out_b5["ch2"]
    bsr1_clean = ch1_b5["bsr_clean"]
    bsr2_clean = ch2_b5["bsr_clean"]

    bis1_raw = ch1_b5["bis_raw"]
    bis2_raw = ch2_b5["bis_raw"]
    cid_arr = feats["caseid"]
    seg = feats["seg"]

    # Strict single-channel isolation: B4 and B0 evaluate on isolated single-channel feature dicts
    cf1 = extract_single_channel_features(feats, "ch1")
    cf2 = extract_single_channel_features(feats, "ch2")
    sqi_by_var: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {
        "B5_Proposed_E30B": (ch1_b5, ch2_b5)
    }
    for vname in ("B4_ShallowProtect", "B0_Baseline_E29B"):
        s1 = evaluate_sqi_variant(cf1, "ch", bsr1_clean, vname, b0_cfg=e29b_cfg.quality)
        s2 = evaluate_sqi_variant(cf2, "ch", bsr2_clean, vname, b0_cfg=e29b_cfg.quality)
        ch1_v = dict(ch1_b5)
        ch2_v = dict(ch2_b5)
        for k_s in ("sqi", "valid", "channel_state", "sqi_state", "q_inst", "phys_sup", "pulse_train", "is_disconnected"):
            ch1_v[k_s] = s1[k_s]
            ch2_v[k_s] = s2[k_s]
        sqi_by_var[vname] = (ch1_v, ch2_v)

    # Historical E28 / E29-B reference baselines
    v2_out = infer_v2_from_eeg_dict(feats, locked_v2, return_internals=True)
    intern = v2_out["internals"]
    ec = e28_cfg.build_e14_constants(locked_v2)
    r1 = compute_e28_mixer(
        intern["c1_1"],
        intern["c2_1"],
        intern["c3_1"],
        v2_out["bsr_e24_ch1"],
        feats["pow_47_63_db_ch1"],
        ec,
        e28_cfg.sed_zone_emg,
        enable_sed_zone_emg=True,
    )
    r2 = compute_e28_mixer(
        intern["c1_2"],
        intern["c2_2_in"],
        intern["c3_2"],
        v2_out["bsr_e24_ch2"],
        feats["pow_47_63_db_ch2"],
        ec,
        e28_cfg.sed_zone_emg,
        enable_sed_zone_emg=True,
    )
    f_e28 = infer_e28_from_v2_outputs(
        feats, v2_out, locked_v2, e28_cfg, enable_sed_zone_emg=True, use_e28_curves=True, use_e28_fusion=True
    )
    sqi_e29 = compute_e29b_sqi_system(
        feats, bsr_ch1=v2_out["f1"]["bsr_clean"], bsr_ch2=v2_out["f2"]["bsr_clean"], cfg=e29b_cfg.quality
    )
    f_e29 = run_e29b_decision(
        feats,
        r1["final"],
        r2["final"],
        r1["general_weight"],
        intern["c1_1"],
        intern["c2_1"],
        intern["c1_2"],
        intern["c2_2_in"],
        sqi_e29,
        cfg=e29b_cfg.decision,
    )

    policy_outputs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for pname, sqi_var, kind, sel_kwargs in POLICY_SPECS:
        if kind == "raw_ch1":
            act1 = np.where(np.isfinite(bis1_raw), np.int8(1), np.int8(0))
            policy_outputs[pname] = (bis1_raw, act1)
        elif kind == "raw_ch2":
            act2 = np.where(np.isfinite(bis2_raw), np.int8(2), np.int8(0))
            policy_outputs[pname] = (bis2_raw, act2)
        elif kind == "ref_e28":
            y_e28 = np.asarray(f_e28["bis_final"], dtype=np.float64)
            a_e28 = np.asarray(f_e28["active_channel"], dtype=np.int8)
            policy_outputs[pname] = (y_e28, a_e28)
        elif kind == "ref_e29b":
            y_e29 = np.asarray(f_e29["bis_final"], dtype=np.float64)
            a_e29 = np.asarray(f_e29["active_channel"], dtype=np.int8)
            policy_outputs[pname] = (y_e29, a_e29)
        else:
            c1, c2 = sqi_by_var[sqi_var]
            sel_res = select_single_channel_bis_e30(c1, c2, cid_arr, seg, E30SelectionConfig(**sel_kwargs))
            policy_outputs[pname] = (sel_res["bis_out"], sel_res["active_channel"])

    return policy_outputs, {k: {"ch1": v[0], "ch2": v[1]} for k, v in sqi_by_var.items()}


def _worker_process_train_chunk(args: Tuple[List[int], Path]) -> Dict[str, Any]:
    """Process a shard of Train 658 cases safely inside worker process."""
    cids_chunk, feat_dir = args
    with open(LOCKED_V2_PATH, "r", encoding="utf-8") as f:
        locked_v2 = json.load(f)
    e28_cfg = E28Config.from_json(DEFAULT_E28_CONFIG_PATH)
    e29b_cfg = E29BConfig.from_json(DEFAULT_E29B_CONFIG_PATH)
    cfg_b5 = E30Config.from_baseline_configs(
        sqi_variant="B5_Proposed_E30B",
        selection=E30SelectionConfig(mode="primary_fallback", output_basis=OUTPUT_BASIS_RAW),
    )

    acc_shard: Dict[str, Dict[str, ExactStatAccum]] = {
        p: {s: ExactStatAccum() for s in STRATA_ORDER} for p in POLICY_NAMES
    }
    case_dyn: Dict[int, Dict[str, Dict[str, Any]]] = {}
    case_mae_strata: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]] = {}
    paired_outage: Dict[int, Dict[str, Tuple[float, int]]] = {}

    for cid in cids_chunk:
        feats, ev = _load_case_dict(feat_dir, cid)
        policy_outputs, sqi_maps = _evaluate_policy_outputs(feats, cfg_b5, locked_v2, e28_cfg, e29b_cfg)

        bis = ev["bis"]
        dsqi = ev["dev_sqi"]
        dsr = ev["dev_sr"]
        cid_arr = feats["caseid"]
        seg = feats["seg"]
        seg_t = feats["seg_elapsed_s"]

        fin_bis = np.isfinite(bis)
        warm = (seg_t >= WARMUP_SEC) & fin_bis
        d90_all = fin_bis & np.isfinite(dsqi) & (dsqi > 90.0)
        d90_warm = warm & np.isfinite(dsqi) & (dsqi > 90.0)
        ds15_all = fin_bis & np.isfinite(dsqi) & (dsqi >= 15.0)
        sr_fin = np.isfinite(dsr)

        d30 = causal_shift_epochs(bis, cid_arr, seg, -30, allow_noncausal_diagnostic=True) - causal_shift_epochs(
            bis, cid_arr, seg, 30
        )
        slope_ok = np.isfinite(d30)

        ch1_b5 = sqi_maps["B5_Proposed_E30B"]["ch1"]
        ch2_b5 = sqi_maps["B5_Proposed_E30B"]["ch2"]
        u1_b5 = (
            np.asarray(ch1_b5["valid"], dtype=bool)
            & (np.asarray(ch1_b5["channel_state"], dtype=np.int8) != CH_STATE_FAILED)
            & np.isfinite(ch1_b5["bis_raw"])
        )
        u2_b5 = (
            np.asarray(ch2_b5["valid"], dtype=bool)
            & (np.asarray(ch2_b5["channel_state"], dtype=np.int8) != CH_STATE_FAILED)
            & np.isfinite(ch2_b5["bis_raw"])
        )
        n1_b5 = np.asarray(ch1_b5["channel_state"], dtype=np.int8) == CH_STATE_NORMAL
        n2_b5 = np.asarray(ch2_b5["channel_state"], dtype=np.int8) == CH_STATE_NORMAL

        strata_masks: Dict[str, np.ndarray] = {
            "WARM_ALL": warm,
            "D90_ALL": d90_all,
            "D90_WARM": d90_warm,
            "DSQI15_ALL": ds15_all,
            "DS15_20_60": ds15_all & (bis >= 20.0) & (bis < 60.0),
            "D90_60_80": d90_all & (bis >= 60.0) & (bis < 80.0),
            "DS15_60_80": ds15_all & (bis >= 60.0) & (bis < 80.0),
            "DS15_80_100": ds15_all & (bis >= 80.0) & (bis <= 100.0),
            "BSR_GENUINE": ds15_all & sr_fin & (dsr >= 5.0),
            "LOW_DEV_SQI_15_75": ds15_all & (dsqi < 75.0),
            "INDUCTION_D90": d90_warm & slope_ok & (d30 <= -8.0),
            "EMERGENCE_D90": d90_warm & slope_ok & (d30 >= 8.0),
            "BOTH_HEALTHY_B5": warm & u1_b5 & n1_b5 & u2_b5 & n2_b5,
            "CH1_UNUSABLE_CH2_OK_B5": warm & (~u1_b5) & u2_b5,
            "CH1_UNUSABLE_CH2_OK_DS15": warm & ds15_all & (~u1_b5) & u2_b5,
            "CH1_UNUSABLE_CH2_OK_DS15_49": warm & ds15_all & (dsqi < 50.0) & (~u1_b5) & u2_b5,
            "BOTH_UNUSABLE_B5": warm & (~u1_b5) & (~u2_b5),
        }

        c_dyn: Dict[str, Dict[str, Any]] = {}
        c_mae: Dict[str, Dict[str, Tuple[float, int]]] = {}
        for pname in POLICY_NAMES:
            pred, act = policy_outputs[pname]
            p_dyn: Dict[str, Any] = {}
            p_mae: Dict[str, Tuple[float, int]] = {}
            for sname, smask in strata_masks.items():
                acc_shard[pname][sname].update(pred, bis, cid_arr, smask)
                v_mask = smask & np.isfinite(pred) & fin_bis
                k_v = int(np.sum(v_mask))
                s_ae = float(np.sum(np.abs(pred[v_mask] - bis[v_mask]))) if k_v > 0 else 0.0
                p_mae[sname] = (s_ae, k_v)
                if sname in DYN_STRATA:
                    p_dyn[sname] = _count_ch2_episodes_and_switches(
                        act, seg, smask, collect_ep_lens=(sname == "WARM_ALL")
                    )
            c_dyn[pname] = p_dyn
            c_mae[pname] = p_mae

        # Also record exact paired MAE on epochs where BOTH policy & EEG1_Raw_Fixed are valid under CH1 outages
        raw1_pred = policy_outputs["EEG1_Raw_Fixed"][0]
        m_res = strata_masks["CH1_UNUSABLE_CH2_OK_B5"] & np.isfinite(raw1_pred)
        m_res_ds15 = strata_masks["CH1_UNUSABLE_CH2_OK_DS15"] & np.isfinite(raw1_pred)
        po_c: Dict[str, Tuple[float, int, float, int]] = {}
        for pname in POLICY_NAMES:
            pred_p = policy_outputs[pname][0]
            mv = m_res & np.isfinite(pred_p)
            kv = int(np.sum(mv))
            ae_raw1 = float(np.sum(np.abs(raw1_pred[mv] - bis[mv]))) if kv > 0 else 0.0
            mv15 = m_res_ds15 & np.isfinite(pred_p)
            kv15 = int(np.sum(mv15))
            ae_raw1_15 = float(np.sum(np.abs(raw1_pred[mv15] - bis[mv15]))) if kv15 > 0 else 0.0
            po_c[pname] = (ae_raw1, kv, ae_raw1_15, kv15)
        paired_outage[int(cid)] = po_c
        case_dyn[int(cid)] = c_dyn
        case_mae_strata[int(cid)] = c_mae
        del feats, ev, policy_outputs, sqi_maps, strata_masks
        if len(case_dyn) % 25 == 0:
            gc.collect()

    return {
        "acc_shard": acc_shard,
        "case_dyn": case_dyn,
        "case_mae_strata": case_mae_strata,
        "paired_outage": paired_outage,
    }


def _merge_accums(shards: List[Dict[str, Dict[str, ExactStatAccum]]]) -> Dict[str, Dict[str, ExactStatAccum]]:
    merged: Dict[str, Dict[str, ExactStatAccum]] = {
        p: {s: ExactStatAccum() for s in STRATA_ORDER} for p in POLICY_NAMES
    }
    keys_sum = ("n", "s_ae", "s_se", "s_e", "s_p", "s_t", "s_pp", "s_tt", "s_pt", "n_w3", "n_w5", "n_w10", "n_gt15", "n_z")
    for sh in shards:
        for p in POLICY_NAMES:
            for s in STRATA_ORDER:
                src = sh[p][s]
                dst = merged[p][s]
                for k in keys_sum:
                    setattr(dst, k, getattr(dst, k) + getattr(src, k))
                for cid, pair in src.case_sums.items():
                    if cid in dst.case_sums:
                        dst.case_sums[cid][0] += pair[0]
                        dst.case_sums[cid][1] += pair[1]
                    else:
                        dst.case_sums[cid] = [pair[0], pair[1]]
    return merged


def _bootstrap_ratio_ci(num_s: np.ndarray, den_s: np.ndarray, boot_idx: np.ndarray, scale: float = 1.0) -> Tuple[float, float, float]:
    tot_d = float(np.sum(den_s))
    if tot_d <= 0.0:
        return float("nan"), float("nan"), float("nan")
    est = float(np.sum(num_s)) / tot_d * scale
    b_n = np.sum(num_s[boot_idx], axis=1)
    b_d = np.sum(den_s[boot_idx], axis=1)
    ok = b_d > 0.0
    if not np.any(ok):
        return est, float("nan"), float("nan")
    vals = b_n[ok] / b_d[ok] * scale
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)


def _compute_train_summary_with_bootstrap(
    train_ids: List[int],
    subj_map: Dict[int, str],
    acc: Dict[str, Dict[str, ExactStatAccum]],
    case_dyn: Dict[int, Dict[str, Dict[str, Any]]],
    case_mae_strata: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]],
    paired_outage: Dict[int, Dict[str, Tuple[float, int]]],
    n_boot: int,
) -> Dict[str, Any]:
    subj_to_cids: Dict[str, List[int]] = {}
    for cid in sorted(train_ids):
        sid = subj_map.get(int(cid), f"cid_{cid}")
        subj_to_cids.setdefault(sid, []).append(int(cid))
    subjs = sorted(subj_to_cids.keys())
    n_s = len(subjs)
    rng = np.random.default_rng(20261115)
    boot_idx = rng.integers(0, n_s, size=(n_boot, n_s))

    # Build subject-clustered arrays for switching, coverage & paired MAE deltas
    pooled_stats: Dict[str, Dict[str, Any]] = {p: {} for p in POLICY_NAMES}
    dyn_summary: Dict[str, Dict[str, Any]] = {p: {} for p in POLICY_NAMES}
    paired_delta_summary: Dict[str, Dict[str, Any]] = {p: {} for p in POLICY_NAMES}

    dyn_strata = DYN_STRATA

    for pname in POLICY_NAMES:
        for sname in STRATA_ORDER:
            st = acc[pname][sname].summarize()
            # Attach exact coverage denominator using WARM_ALL / stratum mask count if available
            if sname in dyn_strata:
                tot_mask = sum(case_dyn[c][pname][sname]["n_mask"] for c in train_ids)
                tot_val = sum(case_dyn[c][pname][sname]["n_valid"] for c in train_ids)
                st["mask_epochs"] = int(tot_mask)
                st["coverage_pct"] = float(100.0 * tot_val / tot_mask) if tot_mask > 0 else float("nan")
            pooled_stats[pname][sname] = st

        for sname in dyn_strata:
            n_mask = np.zeros(n_s, dtype=np.float64)
            n_val = np.zeros(n_s, dtype=np.float64)
            n_ch1 = np.zeros(n_s, dtype=np.float64)
            n_ch2 = np.zeros(n_s, dtype=np.float64)
            n_inv = np.zeros(n_s, dtype=np.float64)
            n_sw = np.zeros(n_s, dtype=np.float64)
            n_to_ch2 = np.zeros(n_s, dtype=np.float64)
            n_ret1 = np.zeros(n_s, dtype=np.float64)
            n_drop_inv = np.zeros(n_s, dtype=np.float64)
            ep_lens_sec: List[float] = []
            for si, sid in enumerate(subjs):
                for cid in subj_to_cids[sid]:
                    d = case_dyn[cid][pname][sname]
                    n_mask[si] += float(d["n_mask"])
                    n_val[si] += float(d["n_valid"])
                    n_ch1[si] += float(d["n_ch1"])
                    n_ch2[si] += float(d["n_ch2"])
                    n_inv[si] += float(d["n_inv"])
                    n_sw[si] += float(d["n_sw"])
                    n_to_ch2[si] += float(d["n_to_ch2"])
                    n_ret1[si] += float(d["n_to_ch1_from_ch2"])
                    n_drop_inv[si] += float(d["n_drop_inv"])
                    ep_lens_sec.extend([ep * 0.5 for ep in d["ch2_ep_lens_ep"]])

            hrs = n_mask / 7200.0
            cov_est, cov_lo, cov_hi = _bootstrap_ratio_ci(n_val, n_mask, boot_idx, scale=100.0)
            ch1_est, ch1_lo, ch1_hi = _bootstrap_ratio_ci(n_ch1, n_mask, boot_idx, scale=100.0)
            ch2_est, ch2_lo, ch2_hi = _bootstrap_ratio_ci(n_ch2, n_mask, boot_idx, scale=100.0)
            inv_est, inv_lo, inv_hi = _bootstrap_ratio_ci(n_inv, n_mask, boot_idx, scale=100.0)
            sw_est, sw_lo, sw_hi = _bootstrap_ratio_ci(n_sw, hrs, boot_idx, scale=1.0)
            to2_est, to2_lo, to2_hi = _bootstrap_ratio_ci(n_to_ch2, hrs, boot_idx, scale=1.0)
            ret1_est, ret1_lo, ret1_hi = _bootstrap_ratio_ci(n_ret1, hrs, boot_idx, scale=1.0)
            drop_est, drop_lo, drop_hi = _bootstrap_ratio_ci(n_drop_inv, hrs, boot_idx, scale=1.0)

            n_ep = len(ep_lens_sec)
            ep_arr = np.asarray(ep_lens_sec, dtype=np.float64) if n_ep > 0 else np.zeros(0, dtype=np.float64)
            dyn_summary[pname][sname] = {
                "n_mask": int(np.sum(n_mask)),
                "coverage_pct": {"est": cov_est, "ci95": [cov_lo, cov_hi]},
                "ch1_pct": {"est": ch1_est, "ci95": [ch1_lo, ch1_hi]},
                "ch2_pct": {"est": ch2_est, "ci95": [ch2_lo, ch2_hi]},
                "invalid_pct": {"est": inv_est, "ci95": [inv_lo, inv_hi]},
                "total_switches_per_hr": {"est": sw_est, "ci95": [sw_lo, sw_hi]},
                "fallback_to_ch2_per_hr": {"est": to2_est, "ci95": [to2_lo, to2_hi]},
                "return_ch2_to_ch1_per_hr": {"est": ret1_est, "ci95": [ret1_lo, ret1_hi]},
                "drop_invalid_per_hr": {"est": drop_est, "ci95": [drop_lo, drop_hi]},
                "ch2_episode_count": int(n_ep),
                "ch2_ep_median_s": float(np.median(ep_arr)) if n_ep > 0 else 0.0,
                "ch2_ep_short_le5s_pct": float(100.0 * np.mean(ep_arr <= 5.0)) if n_ep > 0 else 0.0,
                "ch2_ep_short_le10s_pct": float(100.0 * np.mean(ep_arr <= 10.0)) if n_ep > 0 else 0.0,
                "ch2_ep_short_le15s_pct": float(100.0 * np.mean(ep_arr <= 15.0)) if n_ep > 0 else 0.0,
            }

        # Paired Subject-Clustered Bootstrap MAE & Delta vs EEG1_Raw_Fixed across key clinical strata
        for sname in ("D90_ALL", "D90_WARM", "DSQI15_ALL", "DS15_20_60", "D90_60_80", "DS15_60_80", "DS15_80_100", "BSR_GENUINE", "LOW_DEV_SQI_15_75"):
            ae_p = np.zeros(n_s, dtype=np.float64)
            cnt_p = np.zeros(n_s, dtype=np.float64)
            ae_r = np.zeros(n_s, dtype=np.float64)
            cnt_r = np.zeros(n_s, dtype=np.float64)
            for si, sid in enumerate(subjs):
                for cid in subj_to_cids[sid]:
                    sp = case_mae_strata[cid][pname][sname]
                    sr = case_mae_strata[cid]["EEG1_Raw_Fixed"][sname]
                    ae_p[si] += sp[0]
                    cnt_p[si] += float(sp[1])
                    ae_r[si] += sr[0]
                    cnt_r[si] += float(sr[1])

            m_est, m_lo, m_hi = _bootstrap_ratio_ci(ae_p, cnt_p, boot_idx, scale=1.0)
            r_est = float(np.sum(ae_r) / np.sum(cnt_r)) if np.sum(cnt_r) > 0 else float("nan")
            delta_est = m_est - r_est if np.isfinite(m_est) and np.isfinite(r_est) else float("nan")
            b_m = np.sum(ae_p[boot_idx], axis=1) / np.maximum(np.sum(cnt_p[boot_idx], axis=1), 1.0)
            b_r = np.sum(ae_r[boot_idx], axis=1) / np.maximum(np.sum(cnt_r[boot_idx], axis=1), 1.0)
            d_lo, d_hi = np.percentile(b_m - b_r, [2.5, 97.5])
            ok_s = (cnt_p > 0) & (cnt_r > 0)
            if int(np.sum(ok_s)) >= 10:
                sp_arr = ae_p[ok_s] / cnt_p[ok_s]
                sr_arr = ae_r[ok_s] / cnt_r[ok_s]
                if np.any(np.abs(sp_arr - sr_arr) > 1e-12):
                    w_p = float(wilcoxon(sp_arr, sr_arr, alternative="two-sided", zero_method="wilcox").pvalue)
                else:
                    w_p = 1.0
                imp_pct = float(100.0 * np.mean(sp_arr < sr_arr))
            else:
                w_p = 1.0
                imp_pct = float("nan")

            paired_delta_summary[pname][sname] = {
                "mae_est": m_est,
                "mae_ci95": [m_lo, m_hi],
                "delta_vs_eeg1_raw": delta_est,
                "delta_ci95": [float(d_lo), float(d_hi)],
                "wilcoxon_p_vs_eeg1_raw": w_p,
                "subj_improved_pct": imp_pct,
            }

        # Paired identical-epoch comparison during natural CH1 outages (all-warm vs valid DevSQI>=15)
        for out_key, out_stratum, idx_ae, idx_cnt in (
            ("PAIRED_CH1_OUTAGE_RESCUED", "CH1_UNUSABLE_CH2_OK_B5", 0, 1),
            ("PAIRED_CH1_OUTAGE_RESCUED_DS15", "CH1_UNUSABLE_CH2_OK_DS15", 2, 3),
        ):
            ae_p_out = np.zeros(n_s, dtype=np.float64)
            ae_raw_out = np.zeros(n_s, dtype=np.float64)
            cnt_out = np.zeros(n_s, dtype=np.float64)
            for si, sid in enumerate(subjs):
                for cid in subj_to_cids[sid]:
                    ae_p_out[si] += case_mae_strata[cid][pname][out_stratum][0]
                    ae_raw_out[si] += paired_outage[cid][pname][idx_ae]
                    cnt_out[si] += float(paired_outage[cid][pname][idx_cnt])
            est_p_o, lo_p_o, hi_p_o = _bootstrap_ratio_ci(ae_p_out, cnt_out, boot_idx, scale=1.0)
            est_r_o = float(np.sum(ae_raw_out) / np.sum(cnt_out)) if np.sum(cnt_out) > 0 else float("nan")
            b_d_o = (np.sum(ae_p_out[boot_idx], axis=1) - np.sum(ae_raw_out[boot_idx], axis=1)) / np.maximum(
                np.sum(cnt_out[boot_idx], axis=1), 1.0
            )
            d_lo_o, d_hi_o = np.percentile(b_d_o, [2.5, 97.5])
            paired_delta_summary[pname][out_key] = {
                "n_matched_epochs": int(np.sum(cnt_out)),
                "policy_mae": est_p_o,
                "policy_mae_ci95": [lo_p_o, hi_p_o],
                "blinded_eeg1_raw_mae_on_same_epochs": est_r_o,
                "delta_vs_eeg1_raw": (est_p_o - est_r_o) if np.isfinite(est_p_o) and np.isfinite(est_r_o) else float("nan"),
                "delta_ci95": [float(d_lo_o), float(d_hi_o)],
            }

    return {
        "n_cases": len(train_ids),
        "n_subjects": n_s,
        "n_boot": n_boot,
        "pooled_stats": pooled_stats,
        "dynamics": dyn_summary,
        "paired_vs_eeg1_raw": paired_delta_summary,
    }


def _first_sustained_state(
    t_ep: np.ndarray,
    cond: np.ndarray,
    t_lo: float,
    t_hi: float,
    req_ep: int,
) -> Optional[float]:
    idx = np.flatnonzero((t_ep >= t_lo) & (t_ep <= t_hi))
    if len(idx) < req_ep:
        return None
    streak = 0
    arr = cond[idx].tolist()
    for j, ok in enumerate(arr):
        if ok:
            streak += 1
            if streak >= req_ep:
                return float(t_ep[idx[j - req_ep + 1]])
        else:
            streak = 0
    return None


def _run_case_features_from_128hz(eeg1: np.ndarray, eeg2: np.ndarray, cid: int) -> Dict[str, Any]:
    return extract_eeg_only_feature_dict(_SimpleTrack(eeg1, 0.0), _SimpleTrack(eeg2, 0.0), dtstart=0.0, case_id=int(cid))


def _worker_injection_chunk(args: Tuple[List[Dict[str, Any]], int]) -> Dict[str, Any]:
    """Run S1 (EEG1 fault, EEG2 healthy) & S2 (both failed) across real 128 Hz cases."""
    items_chunk, chunk_idx = args
    with open(LOCKED_V2_PATH, "r", encoding="utf-8") as f:
        locked_v2 = json.load(f)
    e28_cfg = E28Config.from_json(DEFAULT_E28_CONFIG_PATH)
    e29b_cfg = E29BConfig.from_json(DEFAULT_E29B_CONFIG_PATH)
    cfg_b5 = E30Config.from_baseline_configs(
        sqi_variant="B5_Proposed_E30B",
        selection=E30SelectionConfig(mode="primary_fallback", output_basis=OUTPUT_BASIS_RAW),
    )

    T1, T2 = 90.0, 120.0
    eval_policies = [
        "EEG1_Raw_Fixed",
        "EEG1_Gated_B5",
        "E30C_B5_D0_Instant",
        "E30C_B5_D1_Fast",
        "E30C_B5_D2_Balanced",
        "E30C_B5_D3_Calm",
        "E30C_B5_D4_Strict",
        "E30C_B4_D2",
        "E30C_B0_D2",
    ]
    s1_records: List[Dict[str, Any]] = []
    s2_records: List[Dict[str, Any]] = []
    traces: Dict[str, Any] = {}

    for loc_i, item in enumerate(items_chunk):
        cid = int(item["caseid"])
        grp = str(item["group"])
        eeg1 = item["eeg1"]
        eeg2 = item["eeg2"]

        feats_clean = _run_case_features_from_128hz(eeg1, eeg2, cid)
        clean_out = infer_e30_from_eeg_dict(feats_clean, cfg_b5)
        bis1_clean = clean_out["ch1"]["bis_raw"]

        # Scenario S1: Fault on EEG1 [90, 120]s, EEG2 remains real undisturbed EEG
        t_clean = feats_clean["t_pc"]
        for fi, ftype in enumerate(FAULT_TYPES):
            inj1 = _inject_fault_waveform(eeg1, ftype, t1_s=T1, t2_s=T2, seed=cid * 97 + fi * 13 + 1)
            feats_s1 = _run_case_features_from_128hz(inj1, eeg2, cid)
            pol_s1, _ = _evaluate_policy_outputs(feats_s1, cfg_b5, locked_v2, e28_cfg, e29b_cfg)
            t_ep = feats_s1["t_pc"]
            ref_clean = bis1_clean if (len(t_ep) == len(t_clean) and np.allclose(t_ep, t_clean)) else np.interp(t_ep, t_clean, bis1_clean)

            m_pre = (t_ep >= 40.0) & (t_ep < T1)
            m_flt = (t_ep >= T1) & (t_ep <= T2)
            m_rec = (t_ep > T2) & (t_ep <= 175.0)
            m_win = (t_ep >= 85.0) & (t_ep <= 175.0)

            for pname in eval_policies:
                yp, act = pol_s1[pname]
                v_flt = np.isfinite(yp[m_flt]) & (act[m_flt] != 0)
                v_pre = np.isfinite(yp[m_pre]) & (act[m_pre] != 0)
                ae_flt = np.abs(yp[m_flt] - ref_clean[m_flt])
                ae_flt_valid = ae_flt[v_flt & np.isfinite(ref_clean[m_flt])]
                m_post30 = (t_ep > T2) & (t_ep <= T2 + 30.0)
                v_post30 = np.isfinite(yp[m_post30]) & (act[m_post30] != 0)
                ae_rec30 = np.abs(yp[m_post30] - ref_clean[m_post30])[v_post30 & np.isfinite(ref_clean[m_post30])]

                # Takeover timing after 90.0s -> first Ch2 epoch in [90.0, 123.0]
                idx_ch2 = np.flatnonzero((t_ep >= T1) & (t_ep <= T2 + 3.0) & (act == 2))
                takeover_lat = float(t_ep[idx_ch2[0]] - T1) if len(idx_ch2) > 0 else None

                # Return to sustained Ch1 (>= 5s continuous Ch1) in [120.0, 175.0]
                t_ret1 = _first_sustained_state(t_ep, act == 1, T2, 175.0, req_ep=10)
                ret1_lat = float(t_ret1 - T2) if t_ret1 is not None else None

                # Transition count in [85s, 175s] and post-fault chatter in (120s, 175s]
                aw = act[m_win]
                ar = act[m_rec]
                sw_win = int(np.sum(aw[1:] != aw[:-1])) if len(aw) > 1 else 0
                sw_rec = int(np.sum(ar[1:] != ar[:-1])) if len(ar) > 1 else 0

                s1_records.append(
                    {
                        "caseid": cid,
                        "group": grp,
                        "fault": ftype,
                        "policy": pname,
                        "pre_ch1_pct": float(np.mean(act[m_pre] == 1) * 100.0),
                        "pre_ch2_pct": float(np.mean(act[m_pre] == 2) * 100.0),
                        "pre_valid_pct": float(np.mean(v_pre) * 100.0),
                        "flt_valid_pct": float(np.mean(v_flt) * 100.0),
                        "flt_ch1_leak_pct": float(np.mean(act[m_flt] == 1) * 100.0),
                        "flt_ch2_pct": float(np.mean(act[m_flt] == 2) * 100.0),
                        "flt_mae_vs_clean": float(np.mean(ae_flt_valid)) if len(ae_flt_valid) > 0 else float("nan"),
                        "rec30_mae_vs_clean": float(np.mean(ae_rec30)) if len(ae_rec30) > 0 else float("nan"),
                        "takeover_ok": takeover_lat is not None,
                        "takeover_lat_s": takeover_lat,
                        "return_ch1_ok": ret1_lat is not None,
                        "return_lat_s": ret1_lat,
                        "sw_win_count": sw_win,
                        "sw_rec_count": sw_rec,
                    }
                )

            # Save representative clinical trajectories (clean case in chunk 0 for F7 & F1 + BSR F2)
            if (chunk_idx == 0 and loc_i == 0 and ftype in ("F7_Periodic_Pulse", "F5_Electrocautery_HF")) or (
                grp == "bsr_eeg" and ftype == "F2_OpenLead_White_08uV" and f"{ftype}_{grp}" not in traces
            ):
                key = f"{ftype}_{grp}"
                if key not in traces:
                    traces[key] = {
                        "caseid": cid,
                        "fault": ftype,
                        "group": grp,
                        "t_ep": t_ep.tolist(),
                        "bis1_clean": ref_clean.tolist(),
                        "eeg1_raw_bis": pol_s1["EEG1_Raw_Fixed"][0].tolist(),
                        "d0_bis": pol_s1["E30C_B5_D0_Instant"][0].tolist(),
                        "d0_act": pol_s1["E30C_B5_D0_Instant"][1].tolist(),
                        "d2_bis": pol_s1["E30C_B5_D2_Balanced"][0].tolist(),
                        "d2_act": pol_s1["E30C_B5_D2_Balanced"][1].tolist(),
                    }

        # Scenario S2: Simultaneous Double-Outage (F1 Flatline & F5 Electrocautery on BOTH EEG1 & EEG2)
        for fi, ftype in enumerate(("F1_Flatline_Disconnect", "F5_Electrocautery_HF")):
            inj1 = _inject_fault_waveform(eeg1, ftype, t1_s=T1, t2_s=T2, seed=cid * 131 + fi * 17 + 3)
            inj2 = _inject_fault_waveform(eeg2, ftype, t1_s=T1, t2_s=T2, seed=cid * 131 + fi * 17 + 9)
            feats_s2 = _run_case_features_from_128hz(inj1, inj2, cid)
            pol_s2, _ = _evaluate_policy_outputs(feats_s2, cfg_b5, locked_v2, e28_cfg, e29b_cfg)
            t_ep = feats_s2["t_pc"]
            m_core = (t_ep >= T1 + 3.0) & (t_ep <= T2)
            m_rec = (t_ep > T2) & (t_ep <= 175.0)
            for pname in ("EEG1_Raw_Fixed", "E30C_B5_D0_Instant", "E30C_B5_D2_Balanced", "E30C_B0_D2"):
                yp, act = pol_s2[pname]
                t_ret1 = _first_sustained_state(t_ep, act == 1, T2, 175.0, req_ep=10)
                s2_records.append(
                    {
                        "caseid": cid,
                        "group": grp,
                        "fault": ftype,
                        "policy": pname,
                        "core_invalid_pct": float(np.mean(act[m_core] == 0) * 100.0),
                        "core_output_pct": float(np.mean(act[m_core] != 0) * 100.0),
                        "return_ch1_ok": t_ret1 is not None,
                        "return_lat_s": float(t_ret1 - T2) if t_ret1 is not None else None,
                    }
                )

    return {"s1": s1_records, "s2": s2_records, "traces": traces}


def _summarize_injection_results(s1_recs: List[Dict[str, Any]], s2_recs: List[Dict[str, Any]], traces: Dict[str, Any]) -> Dict[str, Any]:
    by_pol_s1: Dict[str, Any] = {}
    policies_s1 = sorted({r["policy"] for r in s1_recs})
    for p in policies_s1:
        sub = [r for r in s1_recs if r["policy"] == p]
        maes = [r["flt_mae_vs_clean"] for r in sub if np.isfinite(r["flt_mae_vs_clean"])]
        rec_maes = [r["rec30_mae_vs_clean"] for r in sub if np.isfinite(r["rec30_mae_vs_clean"])]
        tk_lats = [r["takeover_lat_s"] for r in sub if r["takeover_lat_s"] is not None]
        rt_lats = [r["return_lat_s"] for r in sub if r["return_lat_s"] is not None]
        by_pol_s1[p] = {
            "n_trials": len(sub),
            "pre_ch1_pct": float(np.mean([r["pre_ch1_pct"] for r in sub])),
            "pre_false_ch2_pct": float(np.mean([r["pre_ch2_pct"] for r in sub])),
            "flt_valid_coverage_pct": float(np.mean([r["flt_valid_pct"] for r in sub])),
            "flt_ch1_leak_pct": float(np.mean([r["flt_ch1_leak_pct"] for r in sub])),
            "flt_ch2_takeover_pct": float(np.mean([r["flt_ch2_pct"] for r in sub])),
            "flt_mae_vs_clean_mean": float(np.mean(maes)) if maes else float("nan"),
            "flt_mae_vs_clean_median": float(np.median(maes)) if maes else float("nan"),
            "rec30_mae_vs_clean_mean": float(np.mean(rec_maes)) if rec_maes else float("nan"),
            "takeover_rate_pct": float(np.mean([r["takeover_ok"] for r in sub]) * 100.0),
            "takeover_lat_med_s": float(np.median(tk_lats)) if tk_lats else None,
            "return_ch1_rate_pct": float(np.mean([r["return_ch1_ok"] for r in sub]) * 100.0),
            "return_lat_med_s": float(np.median(rt_lats)) if rt_lats else None,
            "sw_win_mean": float(np.mean([r["sw_win_count"] for r in sub])),
            "sw_rec_mean": float(np.mean([r["sw_rec_count"] for r in sub])),
            "sw_rec_gt0_pct": float(np.mean([r["sw_rec_count"] > 1 for r in sub]) * 100.0),
        }

    by_fault_s1: Dict[str, Any] = {}
    for ft in FAULT_TYPES:
        by_fault_s1[ft] = {}
        for p in ("EEG1_Raw_Fixed", "EEG1_Gated_B5", "E30C_B5_D0_Instant", "E30C_B5_D2_Balanced", "E30C_B0_D2"):
            sub = [r for r in s1_recs if r["fault"] == ft and r["policy"] == p]
            if not sub:
                continue
            maes = [r["flt_mae_vs_clean"] for r in sub if np.isfinite(r["flt_mae_vs_clean"])]
            rec_maes = [r["rec30_mae_vs_clean"] for r in sub if np.isfinite(r["rec30_mae_vs_clean"])]
            tk_lats = [r["takeover_lat_s"] for r in sub if r["takeover_lat_s"] is not None]
            rt_lats = [r["return_lat_s"] for r in sub if r["return_lat_s"] is not None]
            by_fault_s1[ft][p] = {
                "flt_valid_coverage_pct": float(np.mean([r["flt_valid_pct"] for r in sub])),
                "flt_ch1_leak_pct": float(np.mean([r["flt_ch1_leak_pct"] for r in sub])),
                "flt_mae_mean": float(np.mean(maes)) if maes else float("nan"),
                "rec30_mae_mean": float(np.mean(rec_maes)) if rec_maes else float("nan"),
                "takeover_rate_pct": float(np.mean([r["takeover_ok"] for r in sub]) * 100.0),
                "takeover_lat_med_s": float(np.median(tk_lats)) if tk_lats else None,
                "return_ch1_rate_pct": float(np.mean([r["return_ch1_ok"] for r in sub]) * 100.0),
                "return_lat_med_s": float(np.median(rt_lats)) if rt_lats else None,
                "sw_win_mean": float(np.mean([r["sw_win_count"] for r in sub])),
            }

    by_pol_s2: Dict[str, Any] = {}
    for p in ("EEG1_Raw_Fixed", "E30C_B5_D0_Instant", "E30C_B5_D2_Balanced", "E30C_B0_D2"):
        sub = [r for r in s2_recs if r["policy"] == p]
        rt_lats = [r["return_lat_s"] for r in sub if r["return_lat_s"] is not None]
        by_pol_s2[p] = {
            "n_trials": len(sub),
            "core_invalid_pct": float(np.mean([r["core_invalid_pct"] for r in sub])),
            "core_hallucinated_output_pct": float(np.mean([r["core_output_pct"] for r in sub])),
            "return_ch1_rate_pct": float(np.mean([r["return_ch1_ok"] for r in sub]) * 100.0),
            "return_lat_med_s": float(np.median(rt_lats)) if rt_lats else None,
        }

    return {"s1_by_policy": by_pol_s1, "s1_by_fault": by_fault_s1, "s2_double_outage": by_pol_s2, "traces": traces}


def _plot_fig1(fig_dir: Path, ps: Dict[str, Any], dyn: Dict[str, Any], inj_sum: Dict[str, Any]) -> None:
    """Render Figure 1: Train 658 MAE comparison & B5 dwell ablation trade-off."""
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    strata_plot = [
        ("D90_ALL", "高质量脑电\n(DevSQI>90)"),
        ("D90_60_80", "浅麻醉清洁\n(60-80)"),
        ("DS15_60_80", "浅麻醉全量\n(60-80)"),
        ("DS15_80_100", "苏醒/清醒\n(80-100)"),
        ("LOW_DEV_SQI_15_75", "低SQI干扰\n(15-75)"),
        ("BSR_GENUINE", "深度抑制\n(BSR>=5%)"),
    ]
    models_plot = [
        ("EEG1_Raw_Fixed", "EEG1 单路固定", "#1f77b4"),
        ("EEG2_Raw_Fixed", "EEG2 单路固定", "#94a3b8"),
        ("Naive_BestSQI_B0", "朴素高SQI选通", "#f97316"),
        ("Ref_E28_Dual", "E28 数值融合参考", "#8b5cf6"),
        ("E30C_B5_D2_Balanced", "E30-C (B5+D2均衡)", "#dc2626"),
    ]
    x = np.arange(len(strata_plot))
    w = 0.16
    for mi, (mkey, mlabel, mcol) in enumerate(models_plot):
        vals = [ps[mkey][sk]["mae"] for sk, _ in strata_plot]
        offs = (mi - (len(models_plot) - 1) * 0.5) * w
        bars = axes[0].bar(x + offs, vals, width=w, color=mcol, label=mlabel, alpha=0.92)
        if mkey in ("EEG1_Raw_Fixed", "E30C_B5_D2_Balanced"):
            for b, v in zip(bars, vals):
                axes[0].text(b.get_x() + b.get_width() / 2.0, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axes[0].axhline(4.47, color="#1f77b4", ls=":", lw=1.1, label="EEG1 D90 基线 (4.47)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in strata_plot], fontsize=9)
    axes[0].set_ylabel("MAE (BIS units)", fontsize=10)
    axes[0].set_title("Train 658 各临床工况 MAE 对比：硬选通 vs 融合与朴素切换", fontsize=11, fontweight="bold")
    axes[0].set_ylim(0, 14.2)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left", ncol=2, framealpha=0.92)

    # Right: Dwell Schedule Ablation (B5 D0..D4)
    dwell_b5 = ["E30C_B5_D0_Instant", "E30C_B5_D1_Fast", "E30C_B5_D2_Balanced", "E30C_B5_D3_Calm", "E30C_B5_D4_Strict"]
    short_d = ["D0\n即时", "D1\n快速", "D2\n均衡", "D3\n稳健", "D4\n严格"]
    fb_rates = [dyn[k]["WARM_ALL"]["fallback_to_ch2_per_hr"]["est"] for k in dwell_b5]
    short10 = [dyn[k]["WARM_ALL"]["ch2_ep_short_le10s_pct"] for k in dwell_b5]
    flt_cov = [inj_sum["s1_by_policy"][k]["flt_valid_coverage_pct"] for k in dwell_b5]
    d90_mae = [ps[k]["D90_ALL"]["mae"] for k in dwell_b5]

    xd = np.arange(len(dwell_b5))
    ax_r = axes[1].twinx()
    axes[1].plot(xd, fb_rates, "o-", lw=2.2, color="#2563eb", label="切入备用 EEG2 频次 (/小时)")
    axes[1].plot(xd, [s / 10.0 for s in short10], "s--", lw=1.7, color="#f59e0b", label="<=10s 短片段切换比例 (/10%)")
    ax_r.plot(xd, flt_cov, "D-", lw=2.2, color="#dc2626", label="38例故障接管有效覆盖率 (%) [右轴]")
    for i, (m_v, c_v, f_v) in enumerate(zip(d90_mae, flt_cov, fb_rates)):
        ax_r.annotate(f"{c_v:.1f}% (D90 {m_v:.3f})", (xd[i], c_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.2, color="#991b1b")
        axes[1].annotate(f"{f_v:.1f}/h", (xd[i], f_v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.5, color="#1d4ed8")
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels(short_d, fontsize=9)
    axes[1].set_ylim(2, 26.5)
    axes[1].set_xlim(-0.45, len(dwell_b5) - 0.55)
    axes[1].set_ylabel("Fallback Rate (/hr) & Short-Ep Metric", fontsize=10)
    ax_r.set_ylabel("Fault Valid Coverage (%)", fontsize=10, color="#dc2626")
    ax_r.set_ylim(85, 104.5)
    axes[1].set_title("B5 确认/驻留消融权衡：不必要切换抑制 vs 故障期有效覆盖率", fontsize=11, fontweight="bold")
    axes[1].grid(alpha=0.3)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "e30c_fig1_train658_mae_coverage_tradeoff.png", dpi=150)
    plt.close(fig)


def _plot_e30c_figures(fig_dir: Path, train_sum: Dict[str, Any], inj_sum: Dict[str, Any]) -> None:
    setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)
    ps = train_sum["pooled_stats"]
    dyn = train_sum["dynamics"]
    _plot_fig1(fig_dir, ps, dyn, inj_sum)

    # Figure 2: Unnecessary Switching Suppression & Natural Outage Rescue (Train 658)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    sw_models = [
        ("Naive_BestSQI_B0", "Naive BestSQI\n(B0)"),
        ("E30C_B0_D0", "B0 + D0\n即时"),
        ("E30C_B0_D2", "B0 + D2\n均衡"),
        ("E30C_B4_D2", "B4 + D2\n均衡"),
        ("E30C_B5_D0_Instant", "B5 + D0\n即时"),
        ("E30C_B5_D2_Balanced", "B5 + D2\n锁定候选"),
    ]
    xs = np.arange(len(sw_models))
    sw_d90 = [dyn[k]["D90_WARM"]["fallback_to_ch2_per_hr"]["est"] for k, _ in sw_models]
    sw_both_ok = [dyn[k]["BOTH_HEALTHY_B5"]["fallback_to_ch2_per_hr"]["est"] for k, _ in sw_models]
    ch1_both_ok = [dyn[k]["BOTH_HEALTHY_B5"]["ch1_pct"]["est"] for k, _ in sw_models]

    axes[0].bar(xs - 0.18, sw_d90, width=0.35, color="#f97316", alpha=0.88, label="高质量段 (DevSQI>90) 切入 EEG2 频次 (/h)")
    axes[0].bar(xs + 0.18, sw_both_ok, width=0.35, color="#2563eb", alpha=0.88, label="双路均健康时 切入 EEG2 频次 (/h)")
    axes[0].set_yscale("symlog", linthresh=2.0)
    axes[0].set_ylim(0, 1600)
    for i, (vd, vb, c1) in enumerate(zip(sw_d90, sw_both_ok, ch1_both_ok)):
        axes[0].text(xs[i], max(vd, vb) * 1.15 + 0.5, f"{vd:.1f} / {vb:.2f}\nCh1:{c1:.1f}%", ha="center", va="bottom", fontsize=7.2)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([lbl for _, lbl in sw_models], fontsize=8.5)
    axes[0].set_ylabel("Unnecessary Fallback Rate (entries / hr, symlog)", fontsize=9.5)
    axes[0].set_title("双路正常与高质量期间不必要切换抑制 (B0/B4/B5 x D0/D2)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right", framealpha=0.92)

    # Right: Natural CH1_UNUSABLE_CH2_OK_B5 Outage Rescue (Coverage vs Paired MAE)
    out_models = [
        ("EEG1_Raw_Fixed", "盲用失效EEG1\n(Raw Fixed)", "#6c757d"),
        ("EEG1_Gated_B5", "仅单路门控\n(无备用回退)", "#94a3b8"),
        ("E30C_B5_D0_Instant", "E30-C D0\n(即时切换)", "#f59e0b"),
        ("E30C_B5_D2_Balanced", "E30-C D2\n(均衡接管)", "#dc2626"),
        ("E30C_B5_D4_Strict", "E30-C D4\n(严格接管)", "#991b1b"),
    ]
    xo = np.arange(len(out_models))
    cov_out = [dyn[k]["CH1_UNUSABLE_CH2_OK_DS15"]["coverage_pct"]["est"] for k, _, _ in out_models]
    mae_out = [ps[k]["CH1_UNUSABLE_CH2_OK_DS15"]["mae"] for k, _, _ in out_models]
    ax2_r = axes[1].twinx()
    b_cov = axes[1].bar(xo - 0.18, cov_out, width=0.35, color="#059669", alpha=0.85, label="EEG1故障且EEG2可用期 有效覆盖率 (%) [左轴]")
    b_mae = ax2_r.bar(xo + 0.18, [0.0 if not np.isfinite(m) else m for m in mae_out], width=0.35, color="#dc2626", alpha=0.85, label="该故障期有效输出 MAE (DevSQI>=15) [右轴]")
    for b, c in zip(b_cov, cov_out):
        axes[1].text(b.get_x() + b.get_width() / 2.0, c + 1.8, f"{c:.1f}%", ha="center", va="bottom", fontsize=8, color="#065f46", fontweight="bold")
    for b, m in zip(b_mae, mae_out):
        txt = "无输出" if not np.isfinite(m) else f"{m:.2f}"
        y_t = 0.35 if not np.isfinite(m) else m + 0.35
        ax2_r.text(b.get_x() + b.get_width() / 2.0, y_t, txt, ha="center", va="bottom", fontsize=8, color="#991b1b", fontweight="bold")
    axes[1].set_xticks(xo)
    axes[1].set_xticklabels([lbl for _, lbl, _ in out_models], fontsize=8.5)
    axes[1].set_ylim(0, 128)
    ax2_r.set_ylim(0, 15.0)
    axes[1].set_ylabel("Valid Coverage (%)", fontsize=10, color="#065f46")
    ax2_r.set_ylabel("MAE during EEG1 Outage (DevSQI>=15)", fontsize=10, color="#991b1b")
    axes[1].set_title("Train 658 真实 EEG1 故障期 (DevSQI>=15)：EEG2 接管覆盖率与误差挽救", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "e30c_fig2_unnecessary_switching_and_rescue.png", dpi=150)
    plt.close(fig)

    # Figure 3: 38-Case Real 128 Hz Fault Takeover MAE/Coverage & Dynamic Arbitration Trace
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    f_labels = [
        ("F1_Flatline_Disconnect", "断线平线"),
        ("F2_OpenLead_White_08uV", "开路白噪"),
        ("F3_DigitalFreeze", "数字冻结"),
        ("F4_ADC_Saturation", "ADC饱和"),
        ("F5_Electrocautery_HF", "高频电刀"),
        ("F6_Powerline_60Hz", "60Hz工频"),
        ("F7_Periodic_Pulse", "周期脉冲"),
        ("F8_Drift_Motion_Step", "漂移运动"),
    ]
    xf = np.arange(len(f_labels))
    bf_d = inj_sum["s1_by_fault"]
    raw_maes = [bf_d[f[0]]["EEG1_Raw_Fixed"]["flt_mae_mean"] for f in f_labels]
    d2_maes = [bf_d[f[0]]["E30C_B5_D2_Balanced"]["flt_mae_mean"] for f in f_labels]
    d2_covs = [bf_d[f[0]]["E30C_B5_D2_Balanced"]["flt_valid_coverage_pct"] for f in f_labels]
    g1_covs = [bf_d[f[0]]["EEG1_Gated_B5"]["flt_valid_coverage_pct"] for f in f_labels]

    axes[0].bar(xf - 0.18, raw_maes, width=0.35, color="#6c757d", alpha=0.85, label="EEG1 盲用故障期误差 (MAE vs 洁净参考)")
    axes[0].bar(xf + 0.18, d2_maes, width=0.35, color="#dc2626", alpha=0.90, label="E30-C (B5+D2) 接管期误差 (MAE)")
    for i, (m_r, m_d2, c_d2, c_g1) in enumerate(zip(raw_maes, d2_maes, d2_covs, g1_covs)):
        y_lbl = max(m_d2, m_r) + 0.35 if i == 5 else m_d2 + 0.35
        axes[0].text(xf[i] + 0.18, y_lbl, f"{c_d2:.0f}%\n(单{c_g1:.0f}%)", ha="center", va="bottom", fontsize=6.8, color="#991b1b")
    axes[0].set_ylim(0, max(raw_maes) * 1.18)
    axes[0].set_xticks(xf)
    axes[0].set_xticklabels([f[1] for f in f_labels], rotation=18, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Fault Window [90-120s] MAE", fontsize=10)
    axes[0].set_title("38例真实128Hz 8类故障接管：故障期误差崩塌抑制与覆盖挽救", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left", framealpha=0.92)

    tr_key = next((k for k in ("F5_Electrocautery_HF_clean_eeg", "F7_Periodic_Pulse_clean_eeg", "F2_OpenLead_White_08uV_bsr_eeg") if k in inj_sum["traces"]), None)
    if tr_key is not None:
        tr = inj_sum["traces"][tr_key]
        t_ep = np.asarray(tr["t_ep"])
        mw = (t_ep >= 65.0) & (t_ep <= 165.0)
        axes[1].axvspan(90.0, 120.0, color="#fee2e2", alpha=0.6, label=f"注入故障 [90-120s]: {tr['fault']}")
        axes[1].plot(t_ep[mw], np.asarray(tr["bis1_clean"])[mw], lw=2.0, color="#111827", label="无故障真实 EEG1 BIS")
        axes[1].plot(t_ep[mw], np.asarray(tr["eeg1_raw_bis"])[mw], lw=1.4, color="#6c757d", ls="--", label="EEG1 盲用曲线 (故障失真)")
        axes[1].plot(t_ep[mw], np.asarray(tr["d2_bis"])[mw], lw=2.3, color="#dc2626", label="E30-C (B5+D2) 硬选通输出")
        ax_s = axes[1].twinx()
        ax_s.step(t_ep[mw], np.asarray(tr["d0_act"])[mw], where="post", lw=1.1, ls=":", color="#f59e0b", label="D0 即时激活通道 (0/1/2) [右]")
        ax_s.step(t_ep[mw], np.asarray(tr["d2_act"])[mw], where="post", lw=1.6, color="#2563eb", alpha=0.8, label="D2 均衡激活通道 (0/1/2) [右]")
        ax_s.set_yticks([0, 1, 2])
        ax_s.set_yticklabels(["0:无效", "1:EEG1", "2:EEG2"], fontsize=8.5)
        ax_s.set_ylim(-0.3, 2.7)
        axes[1].set_ylim(10, 102)
        axes[1].set_xlabel("Time in Segment (s)", fontsize=10)
        axes[1].set_ylabel("BIS Value", fontsize=10)
        axes[1].set_title(f"实时动态仲裁示例 (Case {tr['caseid']}): 1->(0)->2->1 切换与滞后对比", fontsize=10.5, fontweight="bold")
        axes[1].grid(alpha=0.3)
        h1, l1 = axes[1].get_legend_handles_labels()
        h2, l2 = ax_s.get_legend_handles_labels()
        axes[1].legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(fig_dir / "e30c_fig3_128hz_fault_takeover_and_trajectories.png", dpi=150)
    plt.close(fig)
    print(f"[Plot] Saved 3 E30-C figures to {fig_dir}")


def run_e30c_audit(
    cache_dir: Path,
    inj_cache: Path,
    nas_clinical: Path,
    nas_vital: Path,
    out_dir: Path,
    workers: int = 6,
    n_boot: int = 2000,
) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_dir / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    train_ids = [int(x) for x in manifest["splits"]["train"]]
    val_ids = set(int(x) for x in manifest["splits"].get("validation", []))
    blind_ids = set(int(x) for x in manifest["splits"].get("blind", []))
    assert len(train_ids) == 658, f"Expected 658 Train cases, got {len(train_ids)}"
    assert not (set(train_ids) & val_ids) and not (set(train_ids) & blind_ids), "Train/Val/Blind case leak detected!"

    subj_map = load_subject_map(nas_clinical) if nas_clinical.exists() else {}
    if subj_map:
        tr_subjs = {subj_map[c] for c in train_ids if c in subj_map}
        va_subjs = {subj_map[c] for c in val_ids if c in subj_map}
        bl_subjs = {subj_map[c] for c in blind_ids if c in subj_map}
        assert not (tr_subjs & va_subjs) and not (tr_subjs & bl_subjs), "Subject-level split leakage detected!"

    # 1. Parallel audit on Train 658 ONLY
    feat_dir = cache_dir / "features"
    chunks = [train_ids[i::workers] for i in range(workers)]
    shards: List[Dict[str, Dict[str, ExactStatAccum]]] = []
    case_dyn: Dict[int, Dict[str, Dict[str, Any]]] = {}
    case_mae_strata: Dict[int, Dict[str, Dict[str, Tuple[float, int]]]] = {}
    paired_outage: Dict[int, Dict[str, Tuple[float, int]]] = {}

    print(f"[Train658] Launching {workers} workers over {len(train_ids)} Train cases x {len(POLICY_NAMES)} policies...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker_process_train_chunk, (ch, feat_dir)) for ch in chunks if ch]
        for fut in as_completed(futs):
            res = fut.result()
            shards.append(res["acc_shard"])
            case_dyn.update(res["case_dyn"])
            case_mae_strata.update(res["case_mae_strata"])
            paired_outage.update(res["paired_outage"])
    acc = _merge_accums(shards)
    gc.collect()
    print(f"[Train658] Completed {len(case_dyn)}/658 cases in {time.time() - t0:.1f}s")

    print(f"[Bootstrap] Computing {n_boot}x subject-clustered bootstrap 95% CIs...")
    train_summary = _compute_train_summary_with_bootstrap(
        train_ids, subj_map, acc, case_dyn, case_mae_strata, paired_outage, n_boot=n_boot
    )

    # 2. Real 128 Hz Dynamic Fault Takeover, Recovery & Double-Outage Audit (38 cached Train cases)
    inj_items = _select_injection_cases(cache_dir, nas_vital, inj_cache, train_ids)
    for item in inj_items:
        assert int(item["caseid"]) in set(train_ids), f"Injection case {item['caseid']} outside Train 658!"
    t_inj0 = time.time()
    inj_chunks = [inj_items[i::workers] for i in range(workers)]
    s1_all: List[Dict[str, Any]] = []
    s2_all: List[Dict[str, Any]] = []
    traces: Dict[str, Any] = {}
    print(f"[Inject] Launching {workers} workers over {len(inj_items)} real 128 Hz cases (S1 x 8 faults + S2 double-outage)...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker_injection_chunk, (ch, ci)) for ci, ch in enumerate(inj_chunks) if ch]
        for fut in as_completed(futs):
            res = fut.result()
            s1_all.extend(res["s1"])
            s2_all.extend(res["s2"])
            traces.update(res["traces"])
    inj_summary = _summarize_injection_results(s1_all, s2_all, traces)
    print(f"[Inject] Completed {len(s1_all)} S1 trials + {len(s2_all)} S2 trials in {time.time() - t_inj0:.1f}s")

    # 3. Figures & clean JSON persistence
    _plot_e30c_figures(out_dir / "figures", train_summary, inj_summary)
    inj_clean = {k: v for k, v in inj_summary.items() if k != "traces"}
    payload = {
        "experiment": "E30-C_DualChannel_Independent_Hard_Gating_Audit",
        "scope": "Train_658_ONLY",
        "train_n_cases": len(train_ids),
        "train_n_subjects": train_summary["n_subjects"],
        "policy_specs": [
            {"name": n, "sqi_variant": sv, "kind": kd, "selection_kwargs": kw}
            for n, sv, kd, kw in POLICY_SPECS
        ],
        "train658_audit": train_summary,
        "real_128hz_injection_audit": inj_clean,
    }
    json_path = out_dir / "e30c_gating_audit_results.json"
    save_json_clean(json_path, payload)
    print(f"[Done] Saved E30-C audit JSON to {json_path} in {time.time() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="E30-C independent dual-channel hard gating audit (Train 658 ONLY).")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_V1_DEFAULT)
    parser.add_argument("--inj-cache", type=Path, default=INJ_CACHE_DEFAULT)
    parser.add_argument("--nas-clinical", type=Path, default=NAS_CLINICAL_DEFAULT)
    parser.add_argument("--nas-vital", type=Path, default=NAS_VITAL_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    run_e30c_audit(
        cache_dir=args.cache_dir,
        inj_cache=args.inj_cache,
        nas_clinical=args.nas_clinical,
        nas_vital=args.nas_vital,
        out_dir=args.out_dir,
        workers=args.workers,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
