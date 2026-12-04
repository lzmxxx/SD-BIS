"""E30 Isomorphic Dual-Channel Independent BIS & Quality Gating Pipeline.

Implements E30's seven core architectural principles by construction:
1. Isomorphic algorithm: both EEG1 and EEG2 execute the identical single-channel
   function with identical constants and zero channel-specific offsets.
2. Independent computation: separate sliding windows, BSR FSM, mixer curves,
   causal EMA states, and bounded history holds per channel.
3. Independent SQI: each channel evaluates its own pulse trains, physiological
   suppression mask, continuous quality score Q, and 3-state health FSM without
   reading the sibling channel or cross-channel correlation.
4. Zero numerical fusion: no BIS weighted averaging, no cross-channel feature
   blending, and no crossfade smoothing.
5. Single-channel output: at every epoch t, runtime output is strictly BIS1[t]
   or BIS2[t] (or NaN when both channels are unusable/out of hold).
6. Quality-governed arbitration: selection uses only independent SQI, fault
   states, and causal hysteresis.
7. Real-time EEG-only independence: commercial monitor tracks (BIS/SQI/SR/EMG)
   are never accessed by inference functions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from bis_reconstruction.core.artifact_quality import (
    FourStateSQIConfig,
    QualityRuleConfig,
    SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS,
    SQI_STATE_TRANSIENT_ARTIFACT,
    SQI_STATE_UNKNOWN_HOLD,
    SQI_STATE_VALID_GOOD,
    _compute_channel_suppression_mask,
    apply_bounded_hold,
    compute_instant_channel_quality,
)
from bis_reconstruction.core.e28_pipeline import E28Config, compute_e28_mixer
from bis_reconstruction.core.e29b_decision import (
    CH_STATE_FAILED,
    CH_STATE_NORMAL,
    CH_STATE_TRANSIENT,
    E29BQualityConfig,
    _to_four_state_equiv,
    compute_e29b_independent_channel_quality,
    detect_pulse_train_b2,
)
from bis_reconstruction.core.e30d_cache import (
    E30DCacheConfig,
    build_dual_raw_psd_fields,
    compute_clean_fifo_streak,
    compute_spectral_components_clean_fifo,
)
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict
from bis_reconstruction.core.openbsr import (
    OpenBSRE24Config,
    _causal_ema_segments,
    compute_causal_step_collapse_bsr_map,
    compute_clean_bsr_from_map,
    compute_segment_boundaries,
    filter_min_sup_run,
    run_openbsr_state_machine,
)
from bis_reconstruction.core.output_timing import causal_ema

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCKED_V2_PATH = ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json"
DEFAULT_E28_CONFIG_PATH = ROOT / "bis_reconstruction" / "configs" / "e28_config.json"
DEFAULT_E29B_CONFIG_PATH = ROOT / "bis_reconstruction" / "configs" / "e29b_config.json"

SINGLE_CHANNEL_FEATURE_STEMS: Tuple[str, ...] = (
    "c1_ob",
    "c2_ob",
    "c3_ob",
    "openbsr",
    "valid_psd_cnt_ob",
    "pow_47_63_db",
    "std_2s",
    "ptp_2s",
    "raw_dc_abs",
    "absdiff_p99",
    "repeat_frac",
    "kurtosis",
    "hf_47_63_frac",
    "line50_60_frac",
    "lf_05_3_frac",
    "spec_ent_05_47",
)

# Output series alignment modes for single-channel arbitration
OUTPUT_BASIS_WITH_HOLD = "with_hold"
OUTPUT_BASIS_RAW = "raw"


@dataclass(frozen=True)
class E30SelectionConfig:
    """Hard single-channel arbitration parameters (strictly non-blending)."""

    mode: str = "ch1_only"  # "ch1_only", "ch2_only", "best_valid_sqi", "primary_fallback", "ch1_primary_fallback"
    output_basis: str = OUTPUT_BASIS_WITH_HOLD  # "with_hold" or "raw"
    sqi_switch_margin: float = 0.0
    dwell_enter_epochs: int = 1
    dwell_exit_epochs: int = 1
    # E30-C causal primary-backup hard gating parameters (each epoch = 0.5s)
    primary_channel: int = 1
    confirm_fail_epochs: int = 2     # 1.0s hard fault confirmation before switching away
    confirm_soft_epochs: int = 6     # 3.0s soft unusable confirmation (transient/low-SQI)
    recover_dwell_epochs: int = 10   # 5.0s clean primary stability before returning from backup
    min_fallback_epochs: int = 8     # 4.0s minimum dwell on healthy backup channel
    recover_require_normal_state: bool = True


@dataclass(frozen=True)
class E30Config:
    """Complete isomorphic E30 configuration derived from frozen baseline modules."""

    locked_v2_cfg: Dict[str, Any]
    e28_cfg: E28Config
    quality_cfg: E29BQualityConfig
    openbsr_e24_cfg: OpenBSRE24Config
    base_rule_cfg: QualityRuleConfig
    hold_isoelectric: bool = True
    max_hold_epochs: int = 240
    bsr_fast_onset_mode: str = "none"  # "none" (pure b_hf) or "single_ch"
    output_ema_tau_sec: float = 2.5
    macro_gap_s: float = 0.25
    sqi_variant: str = "B0_Baseline_E29B"  # "B0_Baseline_E29B", "B4_ShallowProtect", "B5_Proposed_E30B"
    b5_sqi_cfg: Optional[Any] = None
    selection: E30SelectionConfig = field(default_factory=E30SelectionConfig)
    cache_cfg: Optional[E30DCacheConfig] = None

    @classmethod
    def from_baseline_configs(
        cls,
        locked_v2_path: Path = DEFAULT_LOCKED_V2_PATH,
        e28_path: Path = DEFAULT_E28_CONFIG_PATH,
        e29b_path: Path = DEFAULT_E29B_CONFIG_PATH,
        *,
        bsr_fast_onset_mode: str = "none",
        sqi_variant: str = "B0_Baseline_E29B",
        b5_sqi_cfg: Optional[Any] = None,
        selection: Optional[E30SelectionConfig] = None,
        cache_cfg: Optional[E30DCacheConfig] = None,
    ) -> "E30Config":
        """Construct E30Config inheriting frozen V2, E28 mixer, and E29-B/E30-B/E30-D defaults."""
        locked_v2 = json.loads(Path(locked_v2_path).read_text(encoding="utf-8"))
        e28_cfg = E28Config.from_json(e28_path)
        e29b_raw = json.loads(Path(e29b_path).read_text(encoding="utf-8"))
        q_raw = dict(e29b_raw["quality"])
        for k in ("hf_ramp", "line_ramp", "spike_ramp", "ptp_ramp", "dc_step_ramp", "repeat_ramp", "dc_abs_ramp"):
            if k in q_raw:
                q_raw[k] = tuple(float(v) for v in q_raw[k])
        q_cfg = E29BQualityConfig(**q_raw)
        bsr_e24 = OpenBSRE24Config(**locked_v2["openbsr_e24"])
        qbase = QualityRuleConfig(**locked_v2["quality_rule_base"])
        fsm_raw = locked_v2.get("openbsr_fsm", {})
        return cls(
            locked_v2_cfg=locked_v2,
            e28_cfg=e28_cfg,
            quality_cfg=q_cfg,
            openbsr_e24_cfg=bsr_e24,
            base_rule_cfg=qbase,
            hold_isoelectric=bool(fsm_raw.get("hold_isoelectric", True)),
            max_hold_epochs=int(fsm_raw.get("max_hold_epochs", 240)),
            bsr_fast_onset_mode=bsr_fast_onset_mode,
            output_ema_tau_sec=float(e28_cfg.fusion.output_ema_tau_sec),
            macro_gap_s=float(locked_v2.get("ingest", {}).get("macro_gap_s", 0.25)),
            sqi_variant=sqi_variant,
            b5_sqi_cfg=b5_sqi_cfg,
            selection=selection if selection is not None else E30SelectionConfig(),
            cache_cfg=cache_cfg,
        )


def extract_single_channel_features(feats: Dict[str, Any], ch_suffix: str) -> Dict[str, Any]:
    """Isolate ONE channel's arrays under generic '_ch' keys so no cross-channel leak is possible.

    Sibling features, cross-channel correlation, and commercial tracks are omitted.
    """
    if ch_suffix not in ("ch1", "ch2"):
        raise ValueError(f"Unsupported ch_suffix={ch_suffix!r}; expected 'ch1' or 'ch2'")

    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    n = len(caseid)
    out: Dict[str, Any] = {
        "caseid": caseid,
        "seg": np.asarray(feats["seg"], dtype=np.int32),
        "seg_elapsed_s": np.asarray(feats["seg_elapsed_s"], dtype=np.float64),
    }
    if "t_pc" in feats:
        out["t_pc"] = np.asarray(feats["t_pc"], dtype=np.float64)

    flags = np.asarray(feats["flags"], dtype=np.uint32)
    flag_bits = feats["flag_bits"]
    bit_pos = int(flag_bits[f"openbsr_map_{ch_suffix}"])
    out["openbsr_map_ch"] = ((flags >> bit_pos) & 1).astype(bool)

    for stem in SINGLE_CHANNEL_FEATURE_STEMS:
        src_key = f"{stem}_{ch_suffix}"
        if src_key not in feats:
            raise KeyError(f"Missing required single-channel feature key: {src_key}")
        arr = np.asarray(feats[src_key], dtype=np.float64)
        if len(arr) != n:
            raise ValueError(f"Length mismatch on {src_key}: {len(arr)} != {n}")
        out[f"{stem}_ch"] = arr

    for opt_stem, opt_dtype in (
        ("psd_raw", np.float64),
        ("saw_hit_all", bool),
    ):
        opt_key = f"{opt_stem}_{ch_suffix}"
        if opt_key in feats:
            opt_arr = np.asarray(feats[opt_key], dtype=opt_dtype)
            if len(opt_arr) != n:
                raise ValueError(f"Length mismatch on {opt_key}: {len(opt_arr)} != {n}")
            out[f"{opt_stem}_ch"] = opt_arr
    filt_key = f"saw_filt_{ch_suffix}"
    if filt_key in feats:
        out["saw_filt_ch"] = np.asarray(feats[filt_key], dtype=np.float64)

    return out


def _compute_single_channel_bsr(
    ch_feats: Dict[str, Any],
    bsr_fsm: Dict[str, np.ndarray],
    hard_bad: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    cfg: E30Config,
) -> np.ndarray:
    """Compute strictly single-channel E24-style BSR with HF FP guard."""
    ob_map = np.asarray(ch_feats["openbsr_map_ch"], dtype=bool)
    c2_held = np.asarray(bsr_fsm["C2_held"], dtype=np.float64)
    c3_held = np.asarray(bsr_fsm["C3_held"], dtype=np.float64)
    std_v = np.asarray(ch_feats["std_2s_ch"], dtype=np.float64)
    bsr_cfg = cfg.openbsr_e24_cfg

    hf_fp = (
        ob_map
        & (c2_held > bsr_cfg.hf_fp_c2_thresh_db)
        & (c3_held < bsr_cfg.hf_fp_c3_max_db)
        & (std_v >= 8.0)
    )
    map_fp_clean = ob_map & (~hf_fp)
    c_cfg = cfg.cache_cfg
    if c_cfg is not None and c_cfg.psd_cache_mode == "clean_fifo" and c_cfg.enable_bsr_step_guard:
        b_hf = compute_causal_step_collapse_bsr_map(
            map_fp_clean,
            hard_bad,
            std_v,
            np.asarray(ch_feats["lf_05_3_frac_ch"], dtype=np.float64),
            np.asarray(ch_feats["repeat_frac_ch"], dtype=np.float64),
            starts,
            ends,
            win_epochs=126,
            exclude_invalid=True,
            min_fault_run_epochs=c_cfg.bsr_step_min_fault_run_epochs,
            pre_overlap_epochs=c_cfg.bsr_step_pre_overlap_epochs,
            pre_active_std_uv=c_cfg.bsr_step_pre_active_std_uv,
            open_lead_lf_max=c_cfg.bsr_step_open_lead_lf_max,
            prior_bsr_max_pct=c_cfg.bsr_step_prior_bsr_max_pct,
        )
    else:
        b_hf = compute_clean_bsr_from_map(
            map_fp_clean,
            hard_bad,
            starts,
            ends,
            win_epochs=126,
            exclude_invalid=True,
        )
    if cfg.bsr_fast_onset_mode == "none":
        return b_hf
    if cfg.bsr_fast_onset_mode != "single_ch":
        raise ValueError(f"Unknown bsr_fast_onset_mode={cfg.bsr_fast_onset_mode!r}")

    # Single-channel fast-onset branch (never touches sibling channel)
    map_gated = filter_min_sup_run(map_fp_clean, starts, ends, min_run_epochs=2)
    fast = _causal_ema_segments(
        np.where(hard_bad, np.nan, map_gated.astype(np.float64) * 100.0),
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
    return np.where(own_sup, (1.0 - w) * b_hf + w * fast, b_hf)


def _compute_single_channel_sqi_state(
    valid: np.ndarray,
    is_disconnected: np.ndarray,
    is_transient: np.ndarray,
    seg_elapsed_s: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    q_cfg: E29BQualityConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map single-channel validity/fault flags to causal 4-state SQI and hold mask."""
    n = len(valid)
    sqi_state = np.full(n, SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS, dtype=np.int8)
    is_held = np.zeros(n, dtype=bool)
    max_hold_ep = max(0, int(round(q_cfg.max_hold_sec * 2.0)))
    off_persist_ep = max(max_hold_ep, int(round(q_cfg.off_persist_sec * 2.0)))
    warm_ok = seg_elapsed_s >= float(q_cfg.warmup_sec)

    v_l = valid.tolist()
    d_l = is_disconnected.tolist()
    t_l = is_transient.tolist()
    w_l = warm_ok.tolist()

    for s, e in zip(starts, ends):
        ever_valid = False
        outage_ep = 0
        for i in range(s, e):
            if v_l[i]:
                ever_valid = True
                outage_ep = 0
                sqi_state[i] = SQI_STATE_VALID_GOOD
            elif not w_l[i]:
                outage_ep = 0
                sqi_state[i] = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS
            else:
                outage_ep += 1
                if d_l[i]:
                    sqi_state[i] = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS
                elif ever_valid and (outage_ep <= max_hold_ep):
                    sqi_state[i] = SQI_STATE_UNKNOWN_HOLD
                    is_held[i] = True
                elif (t_l[i] or ever_valid) and (outage_ep <= off_persist_ep):
                    sqi_state[i] = SQI_STATE_TRANSIENT_ARTIFACT
                else:
                    sqi_state[i] = SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS

    return sqi_state, is_held


def run_single_channel_bis_and_sqi(ch_feats: Dict[str, Any], cfg: E30Config) -> Dict[str, Any]:
    """Execute strictly isolated single-channel BIS reconstruction and Rule-SQI.

    Accepts ONLY generic '_ch' keys produced by ``extract_single_channel_features``.
    """
    caseid = np.asarray(ch_feats["caseid"], dtype=np.int32)
    seg = np.asarray(ch_feats["seg"], dtype=np.int32)
    seg_t = np.asarray(ch_feats["seg_elapsed_s"], dtype=np.float64)
    starts, ends = compute_segment_boundaries(caseid, seg)
    n = len(caseid)

    # 1. Single-channel instantaneous hard guard & BSR map for SQI (causal step-collapse guarded if E30-D enabled)
    iq = compute_instant_channel_quality(ch_feats, "ch", cfg.base_rule_cfg)
    hard_bad = np.asarray(iq["hard_bad"], dtype=bool)
    c_cfg = cfg.cache_cfg
    ob_map = np.asarray(ch_feats["openbsr_map_ch"], dtype=bool)
    use_step_guard = (
        c_cfg is not None
        and c_cfg.psd_cache_mode == "clean_fifo"
        and c_cfg.enable_bsr_step_guard
    )
    if use_step_guard:
        bsr_clean_for_sqi = compute_causal_step_collapse_bsr_map(
            ob_map,
            hard_bad,
            np.asarray(ch_feats["std_2s_ch"], dtype=np.float64),
            np.asarray(ch_feats["lf_05_3_frac_ch"], dtype=np.float64),
            np.asarray(ch_feats["repeat_frac_ch"], dtype=np.float64),
            starts,
            ends,
            win_epochs=126,
            exclude_invalid=True,
            min_fault_run_epochs=c_cfg.bsr_step_min_fault_run_epochs,
            pre_overlap_epochs=c_cfg.bsr_step_pre_overlap_epochs,
            pre_active_std_uv=c_cfg.bsr_step_pre_active_std_uv,
            open_lead_lf_max=c_cfg.bsr_step_open_lead_lf_max,
            prior_bsr_max_pct=c_cfg.bsr_step_prior_bsr_max_pct,
        )
    else:
        bsr_clean_for_sqi = compute_clean_bsr_from_map(
            ob_map,
            hard_bad,
            starts,
            ends,
            win_epochs=126,
            exclude_invalid=True,
        )

    # 2. Single-channel independent SQI (strictly isolated '_ch' inputs)
    if cfg.sqi_variant == "B0_Baseline_E29B":
        pulse_info = detect_pulse_train_b2(ch_feats, "ch", bsr_clean_for_sqi, cfg.quality_cfg)
        ps_cfg: FourStateSQIConfig = _to_four_state_equiv(cfg.quality_cfg)
        phys_sup = _compute_channel_suppression_mask(
            ch_feats,
            "ch",
            bsr_clean_for_sqi,
            pulse_info["pulse_train"],
            ps_cfg,
        )
        sqi_res = compute_e29b_independent_channel_quality(
            ch_feats,
            "ch",
            bsr_clean_for_sqi,
            phys_sup,
            cfg.quality_cfg,
            pulse_info=pulse_info,
        )
        sqi_state, is_held = _compute_single_channel_sqi_state(
            sqi_res["valid"],
            sqi_res["is_disconnected"],
            sqi_res["is_transient"],
            seg_t,
            starts,
            ends,
            cfg.quality_cfg,
        )
        sqi_q = np.asarray(sqi_res["q"], dtype=np.float64)
        q_inst_arr = np.asarray(sqi_res["q_inst"], dtype=np.float64)
        valid_arr = np.asarray(sqi_res["valid"], dtype=bool)
        ch_state_arr = np.asarray(sqi_res["channel_state"], dtype=np.int8)
        is_disc_arr = np.asarray(sqi_res["is_disconnected"], dtype=bool)
        is_trans_arr = np.asarray(sqi_res["is_transient"], dtype=bool)
        phys_sup_arr = np.asarray(phys_sup, dtype=bool)
        pulse_arr = np.asarray(pulse_info["pulse_train"], dtype=bool)
        sqi_hb = hard_bad
    else:
        from bis_reconstruction.core.e30b_sqi import E30BSQIConfig, evaluate_sqi_variant

        b5_cfg = cfg.b5_sqi_cfg if cfg.b5_sqi_cfg is not None else E30BSQIConfig()
        sqi_res = evaluate_sqi_variant(
            ch_feats,
            "ch",
            bsr_clean_for_sqi,
            cfg.sqi_variant,
            b0_cfg=cfg.quality_cfg,
            b5_cfg=b5_cfg,
        )
        sqi_q = np.asarray(sqi_res["sqi"], dtype=np.float64)
        q_inst_arr = np.asarray(sqi_res["q_inst"], dtype=np.float64)
        valid_arr = np.asarray(sqi_res["valid"], dtype=bool)
        ch_state_arr = np.asarray(sqi_res["channel_state"], dtype=np.int8)
        sqi_state = np.asarray(sqi_res["sqi_state"], dtype=np.int8)
        is_held = np.asarray(sqi_res["is_held"], dtype=bool)
        is_disc_arr = np.asarray(sqi_res["is_disconnected"], dtype=bool)
        is_trans_arr = np.asarray(sqi_res["is_transient"], dtype=bool)
        phys_sup_arr = np.asarray(sqi_res["phys_sup"], dtype=bool)
        pulse_arr = np.asarray(sqi_res["pulse_train"], dtype=bool)
        sqi_hb = np.asarray(sqi_res["hard_bad"], dtype=bool)

    # 3. Single-channel E30-D PSD history cache isolation & readiness (no sibling access)
    c1_in = ch_feats["c1_ob_ch"]
    c2_in = ch_feats["c2_ob_ch"]
    c3_in = ch_feats["c3_ob_ch"]
    cnt_in = ch_feats["valid_psd_cnt_ob_ch"]
    if c_cfg is not None and c_cfg.psd_cache_mode == "clean_fifo":
        if c_cfg.psd_bad_source == "hard_bad":
            psd_bad = hard_bad.copy()
        elif c_cfg.psd_bad_source == "hard_bad_dil1":
            psd_bad = hard_bad | np.r_[False, hard_bad[:-1]]
            for s in starts:
                if 0 <= int(s) < n:
                    psd_bad[int(s)] = hard_bad[int(s)]
        elif c_cfg.psd_bad_source == "b5_failed":
            psd_bad = hard_bad | sqi_hb | (ch_state_arr == CH_STATE_FAILED)
        else:
            raise ValueError(f"Unsupported E30DCacheConfig.psd_bad_source={c_cfg.psd_bad_source!r}")

        if ("psd_raw_ch" in ch_feats) and ("saw_hit_all_ch" in ch_feats) and ("saw_filt_ch" in ch_feats):
            sp_iso = compute_spectral_components_clean_fifo(
                ch_feats["psd_raw_ch"],
                ch_feats["saw_hit_all_ch"],
                ob_map,
                ch_feats["saw_filt_ch"],
                psd_bad,
                starts,
                ends,
                win=int(c_cfg.psd_fifo_win_epochs),
                hold_during_bad=True,
            )
            c1_in = sp_iso["C1"]
            c2_in = sp_iso["C2"]
            c3_in = sp_iso["C3"]
            cnt_in = sp_iso["valid_psd_cnt_30s"]
            fresh_streak = sp_iso["fresh_clean_streak"]
            clean_fifo_len = sp_iso["clean_fifo_len"]
        else:
            fresh_streak, clean_fifo_len = compute_clean_fifo_streak(
                psd_bad, starts, ends, win=int(c_cfg.psd_fifo_win_epochs)
            )
        psd_cache_ready = (
            (fresh_streak >= int(c_cfg.psd_ready_min_fresh_epochs))
            & (clean_fifo_len >= int(c_cfg.psd_ready_min_fifo_epochs))
        )
    else:
        psd_bad = hard_bad.copy()
        fresh_streak, clean_fifo_len = compute_clean_fifo_streak(
            np.zeros(n, dtype=bool), starts, ends, win=60
        )
        psd_cache_ready = np.ones(n, dtype=bool)

    # 4. Single-channel OpenBSR FSM & HF FP cleanup (no sibling features)
    bsr_fsm = run_openbsr_state_machine(
        caseid,
        seg,
        ob_map,
        ch_feats["openbsr_ch"],
        cnt_in,
        c1_in,
        c2_in,
        c3_in,
        invalid_bsr_mask=hard_bad,
        hold_isoelectric=cfg.hold_isoelectric,
        max_hold_epochs=cfg.max_hold_epochs,
    )
    if use_step_guard:
        bsr_fsm = dict(bsr_fsm)
        bsr_fsm["bsr_clean"] = bsr_clean_for_sqi
    bsr_iso = _compute_single_channel_bsr(ch_feats, bsr_fsm, hard_bad, starts, ends, cfg)

    # 4. Single-channel white-box mixer + causal EMA + bounded hold
    ec = cfg.e28_cfg.build_e14_constants(cfg.locked_v2_cfg)
    p47 = np.asarray(ch_feats["pow_47_63_db_ch"], dtype=np.float64)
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
    bis_raw = causal_ema(mixer["final"], caseid, seg, tau_sec=cfg.output_ema_tau_sec)
    held = apply_bounded_hold(bis_raw, sqi_state, caseid, seg)

    return {
        "bis_raw": bis_raw,
        "bis_realtime": held["bis_realtime"],
        "bis_with_hold": held["bis_with_hold"],
        "mixer_final": mixer["final"],
        "general_weight": mixer["general_weight"],
        "emg_sed_reduction": mixer["emg_sed_reduction"],
        "bsr_iso": bsr_iso,
        "bsr_clean": bsr_fsm["bsr_clean"],
        "c1_held": bsr_fsm["C1_held"],
        "c2_held": bsr_fsm["C2_held"],
        "c3_held": bsr_fsm["C3_held"],
        "p47": p47,
        "sqi": sqi_q,
        "q_inst": q_inst_arr,
        "valid": valid_arr,
        "channel_state": ch_state_arr,
        "sqi_state": sqi_state,
        "is_held": is_held,
        "is_disconnected": is_disc_arr,
        "is_transient": is_trans_arr,
        "phys_sup": phys_sup_arr,
        "hard_bad": hard_bad,
        "pulse_train": pulse_arr,
        "psd_bad": psd_bad,
        "fresh_clean_streak": fresh_streak,
        "clean_fifo_len": clean_fifo_len,
        "psd_cache_ready": psd_cache_ready,
        "sqi_signals": sqi_res,
    }


def _select_primary_fallback(
    u1: np.ndarray,
    u2: np.ndarray,
    fail1: np.ndarray,
    fail2: np.ndarray,
    norm1: np.ndarray,
    norm2: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    sel_cfg: E30SelectionConfig,
) -> np.ndarray:
    """Causal primary-backup hard gating with switch confirmation & recovery dwell.

    Parameterized by ``sel_cfg.primary_channel`` (1 or 2) with identical logic on both
    slots to preserve structural channel symmetry while enforcing default primary preference.
    """
    pri = 1 if (sel_cfg.mode == "ch1_primary_fallback" or int(sel_cfg.primary_channel) == 1) else 2
    sec = 2 if pri == 1 else 1
    up_l = (u1 if pri == 1 else u2).tolist()
    ub_l = (u2 if pri == 1 else u1).tolist()
    fp_l = (fail1 if pri == 1 else fail2).tolist()
    fb_l = (fail2 if pri == 1 else fail1).tolist()
    np_l = (norm1 if pri == 1 else norm2).tolist()

    d_fail = max(1, int(sel_cfg.confirm_fail_epochs))
    d_soft = max(1, int(sel_cfg.confirm_soft_epochs))
    d_rec = max(1, int(sel_cfg.recover_dwell_epochs))
    d_min_fb = max(1, int(sel_cfg.min_fallback_epochs))
    req_norm = bool(sel_cfg.recover_require_normal_state)

    starts, ends = compute_segment_boundaries(caseid, seg)
    out = np.zeros(len(caseid), dtype=np.int8)

    for s, e in zip(starts, ends):
        cur = 0  # 0=invalid, 1=primary slot, 2=backup slot
        fail_p_cnt = 0
        soft_p_cnt = 0
        soft_b_cnt = 0
        rec_cnt = 0
        fb_age = 0
        for i in range(s, e):
            up = bool(up_l[i])
            ub = bool(ub_l[i])
            fp = bool(fp_l[i])
            fb = bool(fb_l[i])
            pri_clean = up and ((not req_norm) or bool(np_l[i]))

            if up:
                fail_p_cnt = 0
                soft_p_cnt = 0
            else:
                soft_p_cnt += 1
                fail_p_cnt = (fail_p_cnt + 1) if fp else 0

            if ub:
                soft_b_cnt = 0
            else:
                soft_b_cnt += 1

            p_confirmed_bad = (fp and fail_p_cnt >= d_fail) or (soft_p_cnt >= d_soft)
            b_confirmed_bad = fb or (soft_b_cnt >= d_soft)

            if (not up) and (not ub):
                # P0 safety invariant: dual-unusable epochs MUST immediately stop BIS output
                # regardless of soft-confirm counters, min_fallback_dwell, or recover_dwell.
                cur = 0
                fb_age = 0
                rec_cnt = 0
                out_slot = 0
            elif cur == 0:
                fb_age = 0
                rec_cnt = 0
                if up:
                    cur = 1
                elif ub and p_confirmed_bad:
                    cur = 2
                    fb_age = 1
                out_slot = cur
            elif cur == 1:
                fb_age = 0
                rec_cnt = 0
                if up:
                    out_slot = 1
                elif p_confirmed_bad:
                    if ub:
                        cur = 2
                        fb_age = 1
                        out_slot = 2
                    else:
                        cur = 0
                        out_slot = 0
                elif fp:
                    # Immediate safety blanking for unconfirmed hard fault (zero toxic BIS emitted)
                    out_slot = 0
                else:
                    out_slot = 1
            else:  # cur == 2 (backup active)
                fb_age += 1
                if not ub:
                    if up:
                        cur = 1
                        fb_age = 0
                        rec_cnt = 0
                        out_slot = 1
                    elif b_confirmed_bad:
                        cur = 0
                        fb_age = 0
                        rec_cnt = 0
                        out_slot = 0
                    else:
                        out_slot = 2
                else:
                    rec_cnt = (rec_cnt + 1) if pri_clean else 0
                    if (rec_cnt >= d_rec) and (fb_age >= d_min_fb):
                        cur = 1
                        fb_age = 0
                        rec_cnt = 0
                        out_slot = 1
                    else:
                        out_slot = 2

            if out_slot == 1:
                out[i] = pri
            elif out_slot == 2:
                out[i] = sec
            else:
                out[i] = 0
    return out


def _select_active_channel(
    ch1: Dict[str, Any],
    ch2: Dict[str, Any],
    caseid: np.ndarray,
    seg: np.ndarray,
    sel_cfg: E30SelectionConfig,
) -> np.ndarray:
    """Determine single active channel in {0 (none), 1 (EEG1), 2 (EEG2)} per epoch."""
    y1 = ch1["bis_with_hold"] if sel_cfg.output_basis == OUTPUT_BASIS_WITH_HOLD else ch1["bis_raw"]
    y2 = ch2["bis_with_hold"] if sel_cfg.output_basis == OUTPUT_BASIS_WITH_HOLD else ch2["bis_raw"]
    fail1 = np.asarray(ch1["channel_state"], dtype=np.int8) == CH_STATE_FAILED
    fail2 = np.asarray(ch2["channel_state"], dtype=np.int8) == CH_STATE_FAILED
    cache_ok1 = np.asarray(ch1.get("psd_cache_ready", np.ones(len(fail1), dtype=bool)), dtype=bool)
    cache_ok2 = np.asarray(ch2.get("psd_cache_ready", np.ones(len(fail2), dtype=bool)), dtype=bool)
    norm1 = (np.asarray(ch1["channel_state"], dtype=np.int8) == CH_STATE_NORMAL) & cache_ok1
    norm2 = (np.asarray(ch2["channel_state"], dtype=np.int8) == CH_STATE_NORMAL) & cache_ok2

    u1 = np.asarray(ch1["valid"], dtype=bool) & (~fail1) & np.isfinite(y1)
    u2 = np.asarray(ch2["valid"], dtype=bool) & (~fail2) & np.isfinite(y2)
    if sel_cfg.output_basis == OUTPUT_BASIS_WITH_HOLD:
        u1 = (u1 | np.asarray(ch1["is_held"], dtype=bool)) & (~fail1) & np.isfinite(y1)
        u2 = (u2 | np.asarray(ch2["is_held"], dtype=bool)) & (~fail2) & np.isfinite(y2)

    if sel_cfg.mode == "ch1_only":
        return np.where(u1, 1, 0).astype(np.int8)
    if sel_cfg.mode == "ch2_only":
        return np.where(u2, 2, 0).astype(np.int8)
    if sel_cfg.mode in ("primary_fallback", "ch1_primary_fallback"):
        active = _select_primary_fallback(u1, u2, fail1, fail2, norm1, norm2, caseid, seg, sel_cfg)
        return np.where(u1 | u2, active, np.int8(0)).astype(np.int8)
    if sel_cfg.mode != "best_valid_sqi":
        raise ValueError(f"Unsupported E30SelectionConfig.mode={sel_cfg.mode!r}")

    # Causal dwell hysteresis between usable channels based strictly on independent SQI
    q1 = np.asarray(ch1["sqi"], dtype=np.float64)
    q2 = np.asarray(ch2["sqi"], dtype=np.float64)
    margin = float(sel_cfg.sqi_switch_margin)
    d_enter = max(1, int(sel_cfg.dwell_enter_epochs))
    d_exit = max(1, int(sel_cfg.dwell_exit_epochs))

    starts, ends = compute_segment_boundaries(caseid, seg)
    active = np.zeros(len(caseid), dtype=np.int8)
    u1_l, u2_l = u1.tolist(), u2.tolist()
    q1_l, q2_l = q1.tolist(), q2.tolist()

    for s, e in zip(starts, ends):
        cur = 0
        cnt_to2 = 0
        cnt_to1 = 0
        for i in range(s, e):
            ok1, ok2 = u1_l[i], u2_l[i]
            if not ok1 and not ok2:
                cur = 0
                cnt_to2 = 0
                cnt_to1 = 0
            elif ok1 and not ok2:
                cur = 1
                cnt_to2 = 0
                cnt_to1 = 0
            elif ok2 and not ok1:
                cur = 2
                cnt_to2 = 0
                cnt_to1 = 0
            else:
                if cur == 0:
                    cur = 2 if (q2_l[i] > q1_l[i] + margin) else 1
                elif cur == 1:
                    if q2_l[i] >= q1_l[i] + margin:
                        cnt_to2 += 1
                        if cnt_to2 >= d_enter:
                            cur = 2
                            cnt_to2 = 0
                    else:
                        cnt_to2 = 0
                else:
                    if q1_l[i] >= q2_l[i] + margin:
                        cnt_to1 += 1
                        if cnt_to1 >= d_exit:
                            cur = 1
                            cnt_to1 = 0
                    else:
                        cnt_to1 = 0
            active[i] = cur
    return active


def select_single_channel_bis_e30(
    ch1: Dict[str, Any],
    ch2: Dict[str, Any],
    caseid: np.ndarray,
    seg: np.ndarray,
    sel_cfg: E30SelectionConfig,
) -> Dict[str, Any]:
    """Assemble strict single-channel BIS output with zero numerical blending."""
    basis_key = "bis_with_hold" if sel_cfg.output_basis == OUTPUT_BASIS_WITH_HOLD else "bis_raw"
    y1 = np.asarray(ch1[basis_key], dtype=np.float64)
    y2 = np.asarray(ch2[basis_key], dtype=np.float64)
    active = _select_active_channel(ch1, ch2, caseid, seg, sel_cfg)

    bis_out = np.full(len(active), np.nan, dtype=np.float64)
    m1 = active == 1
    m2 = active == 2
    bis_out[m1] = y1[m1]
    bis_out[m2] = y2[m2]

    sqi_state_out = np.full(len(active), SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS, dtype=np.int8)
    sqi_state_out[m1] = ch1["sqi_state"][m1]
    sqi_state_out[m2] = ch2["sqi_state"][m2]
    # Preserve global transient state if neither active and any channel is transient
    both_off = (~m1) & (~m2)
    any_trans = (ch1["sqi_state"] == SQI_STATE_TRANSIENT_ARTIFACT) | (ch2["sqi_state"] == SQI_STATE_TRANSIENT_ARTIFACT)
    sqi_state_out[both_off & any_trans] = SQI_STATE_TRANSIENT_ARTIFACT

    return {
        "bis_out": bis_out,
        "active_channel": active,
        "sqi_state_out": sqi_state_out,
    }


def infer_e30_from_eeg_dict(feats: Dict[str, Any], cfg: E30Config) -> Dict[str, Any]:
    """Run isomorphic independent E30 pipeline on EEG-only dual-channel feature dict."""
    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    seg = np.asarray(feats["seg"], dtype=np.int32)

    iso_ch1 = extract_single_channel_features(feats, "ch1")
    iso_ch2 = extract_single_channel_features(feats, "ch2")

    ch1_out = run_single_channel_bis_and_sqi(iso_ch1, cfg)
    ch2_out = run_single_channel_bis_and_sqi(iso_ch2, cfg)
    sel_out = select_single_channel_bis_e30(ch1_out, ch2_out, caseid, seg, cfg.selection)

    return {
        "ch1": ch1_out,
        "ch2": ch2_out,
        "bis_out": sel_out["bis_out"],
        "active_channel": sel_out["active_channel"],
        "sqi_state_out": sel_out["sqi_state_out"],
    }


def infer_e30_from_vital_file(vf: Any, cfg: E30Config, case_id: int = 0) -> Dict[str, Any]:
    """Run E30 EEG-only inference directly from a VitalFile (reads ONLY EEG1/EEG2)."""
    trk_e1 = vf.find_track("BIS/EEG1_WAV")
    trk_e2 = vf.find_track("BIS/EEG2_WAV")
    d = extract_eeg_only_feature_dict(trk_e1, trk_e2, float(vf.dtstart), case_id=case_id, macro_gap_s=cfg.macro_gap_s)
    if cfg.cache_cfg is not None and cfg.cache_cfg.psd_cache_mode == "clean_fifo":
        d.update(build_dual_raw_psd_fields(trk_e1, trk_e2, float(vf.dtstart), macro_gap_s=cfg.macro_gap_s))
    out = infer_e30_from_eeg_dict(d, cfg)
    out["features"] = d
    return out
