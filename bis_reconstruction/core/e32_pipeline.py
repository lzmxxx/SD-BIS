"""E32 Strictly Independent Dual-Channel BIS & Quality-Only Gated Selection Pipeline.

Design invariants (zero exceptions, verified by `test_e32_pipeline.py`):
1. Strict physical & algorithmic single-channel isolation:
   - EEG1 and EEG2 execute `run_single_channel_bis_and_sqi_e32` identically with zero access
     to the sibling channel's waveforms, BSR, spectral features, SQI, or BIS, and zero access
     to commercial monitor tracks (`bis`, `dev_sqi`, `dev_sr`, `corr12`).
   - Eliminates ALL cross-channel coupling present in E31 (zero `pair_offset_cal`, zero
     core `slew_rate_guard`, zero cross-channel `cortical_fallback_bsr_guard`).
2. Strict unmodified raw pass-through selection (`select_single_channel_bis_e32`):
   - `_arbitrate_e31a` inspects ONLY quality flags/SQI/cache-readiness (`valid`,
     `channel_state`, `psd_cache_ready`, `sqi`).
   - Whenever `active_channel == 1`, `bis_out == ch1["bis_raw"]` bitwise exact;
     whenever `active_channel == 2`, `bis_out == ch2["bis_raw"]` bitwise exact;
     whenever neither channel is usable (`active_channel == 0`), `bis_out == NaN`
     with 100% P0 stop-emission guarantee.
3. Scientific single-channel improvements calibrated strictly on Train 658:
   - `E32-D1`: Fast-attack / slow-decay causal high-frequency EMG envelope
     (`compute_causal_hf_emg_envelope`, frozen on `psd_bad` frames) aligning `pow_47_63_db`
     temporally to Connor's 30-second `C1/C2` spectral integration window while keeping
     post-electrocautery recovery instantaneous.
   - `E32-C1`: Tightened strictly single-channel attenuated-lead non-deep BSR guard
     (`bsr_rel_std_suppress_guard=0.62`, `bsr_nondeep_c2_floor_db=-25.5`).
   - `E32-A`: Quality-only arbitration (`confirm_soft_cache_ready_epochs=20`,
     `fallback_sqi_margin=16.0`, `backup_min_sqi=78.0`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .artifact_quality import (
    QualityRuleConfig,
    SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS,
    SQI_STATE_TRANSIENT_ARTIFACT,
    apply_bounded_hold,
    compute_instant_channel_quality,
)
from .e28_pipeline import E28Config
from .e29b_decision import CH_STATE_FAILED, E29BQualityConfig
from .e30_pipeline import (
    DEFAULT_E28_CONFIG_PATH,
    DEFAULT_E29B_CONFIG_PATH,
    DEFAULT_LOCKED_V2_PATH,
    _compute_single_channel_bsr,
    extract_single_channel_features,
)
from .e30b_sqi import E30BSQIConfig, evaluate_sqi_variant
from .e30d_cache import (
    E30DCacheConfig,
    build_dual_raw_psd_fields,
    compute_clean_fifo_streak,
    compute_spectral_components_clean_fifo,
)
from .e31_bsr_and_mixer import (
    E31BSRAndMixerConfig,
    apply_asymmetric_artifact_ema,
    compute_e31_mixer,
    compute_transient_artifact_weight,
    refine_single_channel_bsr_e31,
)
from .e31_pipeline import E31SelectionConfig, _arbitrate_e31a
from .inference_pipeline import extract_eeg_only_feature_dict
from .openbsr import (
    OpenBSRE24Config,
    compute_causal_step_collapse_bsr_map,
    compute_clean_bsr_from_map,
    compute_segment_boundaries,
    run_openbsr_state_machine,
)


@dataclass(frozen=True)
class E32EmgEnvelopeConfig:
    """Strictly single-channel 30s-window-aligned HF/EMG envelope parameters."""

    enable_p47_window_align: bool = True
    p47_mix_weight: float = 1.0
    p47_env_tau_up_sec: float = 1.5
    p47_env_tau_down_sec: float = 30.0


def default_e32_selection_config(primary_channel: int = 1) -> E31SelectionConfig:
    """Strictly quality-only arbitration settings (cross-ch offset & slew guards disabled)."""
    return E31SelectionConfig(
        mode="primary_fallback",
        primary_channel=int(primary_channel),
        confirm_fail_epochs=2,
        confirm_soft_epochs=6,
        confirm_soft_cache_ready_epochs=20,
        recover_dwell_epochs=10,
        min_fallback_epochs=8,
        recover_require_normal_state=True,
        fallback_sqi_margin=16.0,
        backup_min_sqi=78.0,
        blank_on_unconfirmed_fp=False,
        enable_pair_offset_cal=False,
        enable_slew_rate_guard=False,
    )


def default_e32_bsr_mixer_config() -> E31BSRAndMixerConfig:
    """Strictly single-channel BSR & mixer settings (cross-channel cortical guard disabled)."""
    return E31BSRAndMixerConfig(
        bsr_rel_std_suppress_guard=0.62,
        bsr_nondeep_c2_floor_db=-25.5,
        cortical_fallback_bsr_guard_enabled=False,
    )


@dataclass(frozen=True)
class E32Config:
    """Complete E32 strictly independent dual-channel pipeline configuration."""

    locked_v2_cfg: Dict[str, Any]
    e28_cfg: E28Config
    quality_cfg: E29BQualityConfig
    openbsr_e24_cfg: OpenBSRE24Config
    base_rule_cfg: QualityRuleConfig
    b5_sqi_cfg: E30BSQIConfig = field(default_factory=E30BSQIConfig)
    cache_cfg: E30DCacheConfig = field(
        default_factory=lambda: E30DCacheConfig(psd_cache_mode="clean_fifo", psd_bad_source="b5_failed")
    )
    bsr_mixer_cfg: E31BSRAndMixerConfig = field(default_factory=default_e32_bsr_mixer_config)
    emg_env_cfg: E32EmgEnvelopeConfig = field(default_factory=E32EmgEnvelopeConfig)
    selection: E31SelectionConfig = field(default_factory=default_e32_selection_config)
    hold_isoelectric: bool = True
    max_hold_epochs: int = 240
    bsr_fast_onset_mode: str = "none"
    macro_gap_s: float = 0.25
    warmup_sec: float = 15.0

    def __post_init__(self) -> None:
        if self.selection.enable_pair_offset_cal:
            raise ValueError("E32 forbids enable_pair_offset_cal (strict independence invariant).")
        if self.selection.enable_slew_rate_guard:
            raise ValueError("E32 forbids core enable_slew_rate_guard (strict raw passthrough invariant).")
        if self.bsr_mixer_cfg.cortical_fallback_bsr_guard_enabled:
            raise ValueError("E32 forbids cortical_fallback_bsr_guard_enabled (zero sibling access invariant).")

    @classmethod
    def from_baseline_configs(
        cls,
        locked_v2_path: Path = DEFAULT_LOCKED_V2_PATH,
        e28_path: Path = DEFAULT_E28_CONFIG_PATH,
        e29b_path: Path = DEFAULT_E29B_CONFIG_PATH,
        *,
        b5_sqi_cfg: Optional[E30BSQIConfig] = None,
        cache_cfg: Optional[E30DCacheConfig] = None,
        bsr_mixer_cfg: Optional[E31BSRAndMixerConfig] = None,
        emg_env_cfg: Optional[E32EmgEnvelopeConfig] = None,
        selection: Optional[E31SelectionConfig] = None,
    ) -> "E32Config":
        """Construct E32Config cleanly inheriting frozen E14/E28/E29B/E30D defaults."""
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
            b5_sqi_cfg=b5_sqi_cfg if b5_sqi_cfg is not None else E30BSQIConfig(),
            cache_cfg=cache_cfg if cache_cfg is not None else E30DCacheConfig(psd_cache_mode="clean_fifo", psd_bad_source="b5_failed"),
            bsr_mixer_cfg=bsr_mixer_cfg if bsr_mixer_cfg is not None else default_e32_bsr_mixer_config(),
            emg_env_cfg=emg_env_cfg if emg_env_cfg is not None else E32EmgEnvelopeConfig(),
            selection=selection if selection is not None else default_e32_selection_config(),
            hold_isoelectric=bool(fsm_raw.get("hold_isoelectric", True)),
            max_hold_epochs=int(fsm_raw.get("max_hold_epochs", 240)),
            bsr_fast_onset_mode="none",
            macro_gap_s=float(locked_v2.get("ingest", {}).get("macro_gap_s", 0.25)),
            warmup_sec=float(q_cfg.warmup_sec),
        )

    @classmethod
    def from_json(cls, config_path: Path) -> "E32Config":
        """Load locked E32 parameters from ``e32_config.json``."""
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        sel = E31SelectionConfig(**raw["selection"])
        bm = E31BSRAndMixerConfig(**raw["bsr_and_mixer"])
        emg_env = E32EmgEnvelopeConfig(**raw["emg_envelope"])
        cache = E30DCacheConfig(**raw["cache_isolation"])
        return cls.from_baseline_configs(
            cache_cfg=cache,
            bsr_mixer_cfg=bm,
            emg_env_cfg=emg_env,
            selection=sel,
        )


def compute_causal_hf_emg_envelope(
    p47: np.ndarray,
    psd_bad: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    tau_up_sec: float = 1.5,
    tau_down_sec: float = 30.0,
) -> np.ndarray:
    """Strictly causal fast-attack / slow-decay envelope of 47-63 Hz power aligned to 30s C1/C2.

    Freezes across `psd_bad` epochs (electrocautery / hard disconnect) so E30-D `clean_fifo`
    post-cautery recovery experiences zero delayed EMG subtraction drag.
    """
    a_up = 1.0 - float(np.exp(-0.5 / max(float(tau_up_sec), 0.25)))
    a_dn = 1.0 - float(np.exp(-0.5 / max(float(tau_down_sec), 1.0)))
    p_l = np.asarray(p47, dtype=np.float64).tolist()
    bad_l = np.asarray(psd_bad, dtype=bool).tolist()
    out = np.full(len(p_l), np.nan, dtype=np.float64)

    for s, e in zip(starts, ends):
        env = np.nan
        for i in range(int(s), int(e)):
            v = p_l[i]
            if bad_l[i] or (not np.isfinite(v)):
                out[i] = env if np.isfinite(env) else v
                continue
            if not np.isfinite(env):
                env = v
            elif v >= env:
                env = (1.0 - a_up) * env + a_up * v
            else:
                env = (1.0 - a_dn) * env + a_dn * v
            out[i] = env
    return out


def run_single_channel_bis_and_sqi_e32(ch_feats: Dict[str, Any], cfg: E32Config) -> Dict[str, Any]:
    """Execute 100% isolated single-channel E32 BIS + B5 SQI (zero sibling access)."""
    caseid = np.asarray(ch_feats["caseid"], dtype=np.int32)
    seg = np.asarray(ch_feats["seg"], dtype=np.int32)
    starts, ends = compute_segment_boundaries(caseid, seg)
    n = len(caseid)

    iq = compute_instant_channel_quality(ch_feats, "ch", cfg.base_rule_cfg)
    hard_bad = np.asarray(iq["hard_bad"], dtype=bool)
    c_cfg = cfg.cache_cfg
    ob_map = np.asarray(ch_feats["openbsr_map_ch"], dtype=bool)
    use_step_guard = (c_cfg.psd_cache_mode == "clean_fifo") and c_cfg.enable_bsr_step_guard

    std_ch = np.asarray(ch_feats["std_2s_ch"], dtype=np.float64)
    lf_ch = np.asarray(ch_feats["lf_05_3_frac_ch"], dtype=np.float64)
    hf_ch = np.asarray(ch_feats["hf_47_63_frac_ch"], dtype=np.float64)
    rep_ch = np.asarray(ch_feats["repeat_frac_ch"], dtype=np.float64)

    if use_step_guard:
        bsr_clean_for_sqi = compute_causal_step_collapse_bsr_map(
            ob_map,
            hard_bad,
            std_ch,
            lf_ch,
            rep_ch,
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
        bsr_clean_for_sqi = compute_clean_bsr_from_map(ob_map, hard_bad, starts, ends, win_epochs=126, exclude_invalid=True)

    sqi_res = evaluate_sqi_variant(
        ch_feats,
        "ch",
        bsr_clean_for_sqi,
        "B5_Proposed_E30B",
        b0_cfg=cfg.quality_cfg,
        b5_cfg=cfg.b5_sqi_cfg,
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

    c1_in = ch_feats["c1_ob_ch"]
    c2_in = ch_feats["c2_ob_ch"]
    c3_in = ch_feats["c3_ob_ch"]
    cnt_in = ch_feats["valid_psd_cnt_ob_ch"]

    if c_cfg.psd_cache_mode == "clean_fifo":
        psd_bad = hard_bad | sqi_hb | (ch_state_arr == CH_STATE_FAILED)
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
            fresh_streak, clean_fifo_len = compute_clean_fifo_streak(psd_bad, starts, ends, win=int(c_cfg.psd_fifo_win_epochs))
        psd_cache_ready = (fresh_streak >= int(c_cfg.psd_ready_min_fresh_epochs)) & (
            clean_fifo_len >= int(c_cfg.psd_ready_min_fifo_epochs)
        )
    else:
        psd_bad = hard_bad.copy()
        fresh_streak, clean_fifo_len = compute_clean_fifo_streak(np.zeros(n, dtype=bool), starts, ends, win=60)
        psd_cache_ready = np.ones(n, dtype=bool)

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

    class _CfgProxy:
        openbsr_e24_cfg = cfg.openbsr_e24_cfg
        cache_cfg = cfg.cache_cfg
        bsr_fast_onset_mode = cfg.bsr_fast_onset_mode

    bsr_e30 = _compute_single_channel_bsr(ch_feats, bsr_fsm, hard_bad, starts, ends, _CfgProxy())  # type: ignore[arg-type]
    bsr_e32, ob_refined, std_base = refine_single_channel_bsr_e31(
        ob_map,
        bsr_e30,
        hard_bad,
        std_ch,
        lf_ch,
        hf_ch,
        bsr_fsm["C1_held"],
        bsr_fsm["C2_held"],
        starts,
        ends,
        cfg.bsr_mixer_cfg,
    )

    p47_raw = np.asarray(ch_feats["pow_47_63_db_ch"], dtype=np.float64)
    ee = cfg.emg_env_cfg
    if ee.enable_p47_window_align and float(ee.p47_mix_weight) > 0.0:
        p47_env = compute_causal_hf_emg_envelope(
            p47_raw, psd_bad, starts, ends, tau_up_sec=ee.p47_env_tau_up_sec, tau_down_sec=ee.p47_env_tau_down_sec
        )
        w = float(ee.p47_mix_weight)
        p47_eff = (1.0 - w) * p47_raw + w * p47_env
    else:
        p47_eff = p47_raw

    ec = cfg.e28_cfg.build_e14_constants(cfg.locked_v2_cfg)
    mixer = compute_e31_mixer(
        bsr_fsm["C1_held"],
        bsr_fsm["C2_held"],
        bsr_fsm["C3_held"],
        bsr_e32,
        p47_eff,
        ec,
        cfg.e28_cfg.sed_zone_emg,
        cfg.bsr_mixer_cfg,
    )
    art_w = compute_transient_artifact_weight(
        q_inst_arr, hard_bad, is_trans_arr, bsr_fsm["C2_held"], caseid, seg, cfg.bsr_mixer_cfg
    )
    bis_raw = apply_asymmetric_artifact_ema(
        mixer["final"],
        art_w,
        caseid,
        seg,
        base_tau_sec=cfg.bsr_mixer_cfg.output_ema_tau_sec,
        extra_up_tau_sec=cfg.bsr_mixer_cfg.art_extra_up_tau_sec if cfg.bsr_mixer_cfg.enable_transient_art_damping else 0.0,
    )
    held = apply_bounded_hold(bis_raw, sqi_state, caseid, seg)

    return {
        "bis_raw": bis_raw,
        "bis_realtime": held["bis_realtime"],
        "bis_with_hold": held["bis_with_hold"],
        "mixer_final": mixer["final"],
        "general_weight": mixer["general_weight"],
        "emg_sed_reduction": mixer["emg_sed_reduction"],
        "bsr_iso": bsr_e32,
        "bsr_e30": bsr_e30,
        "bsr_clean": bsr_fsm["bsr_clean"],
        "ob_refined": ob_refined,
        "std_base": std_base,
        "std_2s": std_ch,
        "lf_05_3_frac": lf_ch,
        "art_weight": art_w,
        "c1_held": bsr_fsm["C1_held"],
        "c2_held": bsr_fsm["C2_held"],
        "c3_held": bsr_fsm["C3_held"],
        "p47": p47_raw,
        "p47_eff": p47_eff,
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
    }


def select_single_channel_bis_e32(
    ch1: Dict[str, Any],
    ch2: Dict[str, Any],
    caseid: np.ndarray,
    seg: np.ndarray,
    cfg: E32Config,
) -> Dict[str, Any]:
    """Strictly select and emit unmodified single-channel BIS (zero offset, zero slew, zero blend)."""
    active = _arbitrate_e31a(ch1, ch2, caseid, seg, cfg.selection)
    y1 = np.asarray(ch1["bis_raw"], dtype=np.float64)
    y2 = np.asarray(ch2["bis_raw"], dtype=np.float64)

    bis_out = np.where(active == 1, y1, np.where(active == 2, y2, np.nan))
    # Hard P0 & validity-synchrony invariant: active == 0 iff ~np.isfinite(bis_out)
    active = np.where(np.isfinite(bis_out), active, np.int8(0)).astype(np.int8)

    n = len(active)
    sqi_state_out = np.full(n, SQI_STATE_ELECTRODE_OFF_OR_LINE_LOSS, dtype=np.int8)
    m1 = active == 1
    m2 = active == 2
    sqi_state_out[m1] = ch1["sqi_state"][m1]
    sqi_state_out[m2] = ch2["sqi_state"][m2]
    both_off = (~m1) & (~m2)
    any_trans = (ch1["sqi_state"] == SQI_STATE_TRANSIENT_ARTIFACT) | (ch2["sqi_state"] == SQI_STATE_TRANSIENT_ARTIFACT)
    sqi_state_out[both_off & any_trans] = SQI_STATE_TRANSIENT_ARTIFACT

    return {
        "bis_out": bis_out,
        "active_channel": active,
        "sqi_state_out": sqi_state_out,
    }


def apply_display_only_slew_filter(
    bis_selected: np.ndarray,
    active_channel: np.ndarray,
    caseid: np.ndarray,
    seg: np.ndarray,
    *,
    slew_step_max: float = 2.0,
    slew_recover_max: float = 4.0,
    gap_reset_epochs: int = 5,
    max_window_epochs: int = 40,
) -> np.ndarray:
    """Optional UI display presentation smoother for channel-switch transitions ONLY.

    WARNING: Never use this display filter to evaluate or claim BIS reconstruction
    accuracy or inter-channel consistency. Core E32 evaluation always uses raw `bis_out`.
    """
    yb = np.asarray(bis_selected, dtype=np.float64)
    act = np.asarray(active_channel, dtype=np.int8)
    out = np.full(len(yb), np.nan, dtype=np.float64)
    starts, ends = compute_segment_boundaries(caseid, seg)
    yb_l, act_l = yb.tolist(), act.tolist()

    for s, e in zip(starts, ends):
        prev_y = np.nan
        prev_act = 0
        inv_gap = 0
        in_slew = False
        ticks = 0
        for i in range(int(s), int(e)):
            v = yb_l[i]
            ai = act_l[i]
            if ai == 0 or (not np.isfinite(v)):
                inv_gap += 1
                prev_act = 0
                in_slew = False
                continue
            if np.isfinite(prev_y) and inv_gap <= gap_reset_epochs and ((prev_act != 0 and ai != prev_act) or (inv_gap > 0)):
                in_slew = True
                ticks = 0
            elif inv_gap > gap_reset_epochs:
                in_slew = False

            if in_slew and np.isfinite(prev_y):
                cap = slew_step_max if ticks == 0 else slew_recover_max
                val = float(np.clip(v, prev_y - cap, prev_y + cap))
                ticks += 1
                if abs(val - v) < 1e-6 or ticks >= max_window_epochs:
                    val = v
                    in_slew = False
            else:
                val = v
            out[i] = val
            prev_y = val
            prev_act = ai
            inv_gap = 0
    return out


def infer_e32_from_eeg_dict(feats: Dict[str, Any], cfg: E32Config) -> Dict[str, Any]:
    """Run strictly isolated isomorphic E32 pipeline on EEG-only dual-channel dict."""
    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    seg = np.asarray(feats["seg"], dtype=np.int32)

    iso_ch1 = extract_single_channel_features(feats, "ch1")
    iso_ch2 = extract_single_channel_features(feats, "ch2")

    ch1_out = run_single_channel_bis_and_sqi_e32(iso_ch1, cfg)
    ch2_out = run_single_channel_bis_and_sqi_e32(iso_ch2, cfg)
    sel_out = select_single_channel_bis_e32(ch1_out, ch2_out, caseid, seg, cfg)

    return {
        "ch1": ch1_out,
        "ch2": ch2_out,
        "bis_out": sel_out["bis_out"],
        "active_channel": sel_out["active_channel"],
        "sqi_state_out": sel_out["sqi_state_out"],
    }


def infer_e32_from_vital_file(vf: Any, cfg: E32Config, case_id: int = 0) -> Dict[str, Any]:
    """Run E32 EEG-only inference directly from a VitalFile (reads ONLY EEG1/EEG2)."""
    trk_e1 = vf.find_track("BIS/EEG1_WAV")
    trk_e2 = vf.find_track("BIS/EEG2_WAV")
    d = extract_eeg_only_feature_dict(trk_e1, trk_e2, float(vf.dtstart), case_id=case_id, macro_gap_s=cfg.macro_gap_s)
    if cfg.cache_cfg.psd_cache_mode == "clean_fifo":
        d.update(build_dual_raw_psd_fields(trk_e1, trk_e2, float(vf.dtstart), macro_gap_s=cfg.macro_gap_s))
    out = infer_e32_from_eeg_dict(d, cfg)
    out["features"] = d
    return out


def export_e32_config_dict(
    cfg: E32Config,
    *,
    status: str,
    policy_name: str,
    sha256_map: Dict[str, str],
    train_highlights: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Serialize E32 config bundle & SHA256 lock map cleanly to JSON-compatible dict."""
    return {
        "stage": "E32",
        "status": status,
        "policy_name": policy_name,
        "sqi_variant": "B5_Proposed_E30B",
        "strict_single_channel_independence": True,
        "raw_unmodified_passthrough": True,
        "cross_channel_offset_cal": False,
        "core_slew_rate_guard": False,
        "cross_channel_cortical_guard": False,
        "calibration_split": "train_658_only",
        "val_blind_holdout_touched_during_fit": False,
        "selection": asdict(cfg.selection),
        "bsr_and_mixer": asdict(cfg.bsr_mixer_cfg),
        "emg_envelope": asdict(cfg.emg_env_cfg),
        "cache_isolation": asdict(cfg.cache_cfg),
        "locked_code_sha256": sha256_map,
        "train658_and_fault_highlights": train_highlights or {},
    }
