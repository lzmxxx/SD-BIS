"""E31 Dual-Channel Independent BIS, Cache-Aware Arbitration, and Transition Protection Pipeline.

Preserves ALL locked E30 architectural safety & provenance invariants without modifying
any E30 SHA256-locked file:
  - Isomorphic independent single-channel processing (`run_single_channel_bis_and_sqi_e31`)
    with zero cross-channel reads or commercial monitor dependencies.
  - Strict P0 highest-priority dual-unusable safety invariant: whenever neither
    primary nor backup is usable, active_channel = 0 and bis_out = NaN immediately.
  - E31-A: Cache-aware asymmetric soft confirmation (`confirm_soft_cache_ready_epochs`),
    SQI quality gain margin (`fallback_sqi_margin`), and zero single-epoch blanking ping-pong.
  - E31-B: Slow `BOTH_HEALTHY` primary-backup montage offset self-calibration and
    transition-only causal slew-rate limiter (zero steady-state blending or distortion).
  - E31-C: Adaptive baseline & awake-clear BSR + arbitration-layer bilateral cortical guard.
  - E31-D: Re-calibrated BSR compression & sub-failed transient artifact-memory damping.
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
from .e29b_decision import CH_STATE_FAILED, CH_STATE_NORMAL, E29BQualityConfig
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
from .inference_pipeline import extract_eeg_only_feature_dict
from .openbsr import (
    OpenBSRE24Config,
    compute_causal_step_collapse_bsr_map,
    compute_clean_bsr_from_map,
    compute_segment_boundaries,
    run_openbsr_state_machine,
)


@dataclass(frozen=True)
class E31SelectionConfig:
    """E31-A arbitration + E31-B transition offset/slew-rate protection settings."""

    mode: str = "primary_fallback"
    primary_channel: int = 1

    # E31-A cache-aware asymmetric gating & hysteresis
    confirm_fail_epochs: int = 2
    confirm_soft_epochs: int = 6
    confirm_soft_cache_ready_epochs: int = 16
    recover_dwell_epochs: int = 10
    min_fallback_epochs: int = 8
    recover_require_normal_state: bool = True
    fallback_sqi_margin: float = 14.0
    backup_min_sqi: float = 72.0
    blank_on_unconfirmed_fp: bool = False

    # E31-B BOTH_HEALTHY primary-backup slow offset calibration
    enable_pair_offset_cal: bool = True
    pair_offset_tau_sec: float = 180.0
    pair_offset_max_abs_bis: float = 6.0
    pair_offset_max_diff_bis: float = 15.0

    # E31-B transition-only slew-rate guard (inactive in steady state & post >=3s P0 outage)
    enable_slew_rate_guard: bool = True
    slew_step_max: float = 2.0
    slew_recover_max: float = 4.0
    slew_gap_reset_epochs: int = 5
    slew_max_window_epochs: int = 40


@dataclass(frozen=True)
class E31Config:
    """Complete E31 dual-channel pipeline configuration."""

    locked_v2_cfg: Dict[str, Any]
    e28_cfg: E28Config
    quality_cfg: E29BQualityConfig
    openbsr_e24_cfg: OpenBSRE24Config
    base_rule_cfg: QualityRuleConfig
    b5_sqi_cfg: E30BSQIConfig = field(default_factory=E30BSQIConfig)
    cache_cfg: E30DCacheConfig = field(
        default_factory=lambda: E30DCacheConfig(psd_cache_mode="clean_fifo", psd_bad_source="b5_failed")
    )
    bsr_mixer_cfg: E31BSRAndMixerConfig = field(default_factory=E31BSRAndMixerConfig)
    selection: E31SelectionConfig = field(default_factory=E31SelectionConfig)
    hold_isoelectric: bool = True
    max_hold_epochs: int = 240
    bsr_fast_onset_mode: str = "none"
    macro_gap_s: float = 0.25
    warmup_sec: float = 15.0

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
        selection: Optional[E31SelectionConfig] = None,
    ) -> "E31Config":
        """Construct E31Config cleanly inheriting frozen E14/E28/E29B/E30D defaults."""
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
            bsr_mixer_cfg=bsr_mixer_cfg if bsr_mixer_cfg is not None else E31BSRAndMixerConfig(),
            selection=selection if selection is not None else E31SelectionConfig(),
            hold_isoelectric=bool(fsm_raw.get("hold_isoelectric", True)),
            max_hold_epochs=int(fsm_raw.get("max_hold_epochs", 240)),
            bsr_fast_onset_mode="none",
            macro_gap_s=float(locked_v2.get("ingest", {}).get("macro_gap_s", 0.25)),
            warmup_sec=float(q_cfg.warmup_sec),
        )

    @classmethod
    def from_json(cls, config_path: Path) -> "E31Config":
        """Load locked E31 parameters from ``e31_config.json``."""
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        sel = E31SelectionConfig(**raw["selection"])
        bm = E31BSRAndMixerConfig(**raw["bsr_and_mixer"])
        cache = E30DCacheConfig(**raw["cache_isolation"])
        return cls.from_baseline_configs(
            cache_cfg=cache,
            bsr_mixer_cfg=bm,
            selection=sel,
        )


def run_single_channel_bis_and_sqi_e31(ch_feats: Dict[str, Any], cfg: E31Config) -> Dict[str, Any]:
    """Execute strictly isolated single-channel E31 BIS + B5 SQI (zero sibling access)."""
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

    # Inherit base step-collapse BSR isolation via lightweight proxy object
    class _CfgProxy:
        openbsr_e24_cfg = cfg.openbsr_e24_cfg
        cache_cfg = cfg.cache_cfg
        bsr_fast_onset_mode = cfg.bsr_fast_onset_mode

    bsr_e30 = _compute_single_channel_bsr(ch_feats, bsr_fsm, hard_bad, starts, ends, _CfgProxy())  # type: ignore[arg-type]

    # E31-C adaptive amplitude & awake hangover clear
    bsr_e31, ob_refined, std_base = refine_single_channel_bsr_e31(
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

    ec = cfg.e28_cfg.build_e14_constants(cfg.locked_v2_cfg)
    p47 = np.asarray(ch_feats["pow_47_63_db_ch"], dtype=np.float64)
    mixer = compute_e31_mixer(
        bsr_fsm["C1_held"],
        bsr_fsm["C2_held"],
        bsr_fsm["C3_held"],
        bsr_e31,
        p47,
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
        "bsr_iso": bsr_e31,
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
    }


def _arbitrate_e31a(
    ch1: Dict[str, Any],
    ch2: Dict[str, Any],
    caseid: np.ndarray,
    seg: np.ndarray,
    sel_cfg: E31SelectionConfig,
) -> np.ndarray:
    """E31-A asymmetric cache-aware arbitration obeying strict primary/backup swap symmetry."""
    pri = 1 if int(sel_cfg.primary_channel) == 1 else 2
    sec = 2 if pri == 1 else 1
    cp, cb = (ch1, ch2) if pri == 1 else (ch2, ch1)

    up_arr = np.asarray(cp["valid"], dtype=bool) & (np.asarray(cp["channel_state"], dtype=np.int8) != CH_STATE_FAILED) & np.isfinite(cp["bis_raw"])
    ub_arr = np.asarray(cb["valid"], dtype=bool) & (np.asarray(cb["channel_state"], dtype=np.int8) != CH_STATE_FAILED) & np.isfinite(cb["bis_raw"])
    fp_arr = np.asarray(cp["channel_state"], dtype=np.int8) == CH_STATE_FAILED
    fb_arr = np.asarray(cb["channel_state"], dtype=np.int8) == CH_STATE_FAILED
    ckp_arr = np.asarray(cp["psd_cache_ready"], dtype=bool)
    np_arr = (np.asarray(cp["channel_state"], dtype=np.int8) == CH_STATE_NORMAL) & ckp_arr
    qp_l = np.asarray(cp["sqi"], dtype=np.float64).tolist()
    qb_l = np.asarray(cb["sqi"], dtype=np.float64).tolist()
    csb_l = np.asarray(cb["channel_state"], dtype=np.int8).tolist()

    up_l, ub_l = up_arr.tolist(), ub_arr.tolist()
    fp_l, fb_l = fp_arr.tolist(), fb_arr.tolist()
    np_l, ckp_l = np_arr.tolist(), ckp_arr.tolist()

    d_fail = max(1, int(sel_cfg.confirm_fail_epochs))
    d_soft = max(1, int(sel_cfg.confirm_soft_epochs))
    d_soft_cache = max(d_soft, int(sel_cfg.confirm_soft_cache_ready_epochs))
    d_rec = max(1, int(sel_cfg.recover_dwell_epochs))
    d_min_fb = max(1, int(sel_cfg.min_fallback_epochs))
    req_norm = bool(sel_cfg.recover_require_normal_state)
    margin = float(sel_cfg.fallback_sqi_margin)
    b_min_sqi = float(sel_cfg.backup_min_sqi)
    blank_unconf = bool(sel_cfg.blank_on_unconfirmed_fp)

    starts, ends = compute_segment_boundaries(caseid, seg)
    out = np.zeros(len(caseid), dtype=np.int8)

    for s, e in zip(starts, ends):
        cur = 0
        fail_p = 0
        soft_p = 0
        soft_b = 0
        rec_cnt = 0
        fb_age = 0
        for i in range(int(s), int(e)):
            up = up_l[i]
            ub = ub_l[i]
            fp = fp_l[i]
            fb = fb_l[i]
            pri_clean = up and (np_l[i] if req_norm else True)

            if up:
                fail_p = 0
                soft_p = 0
            else:
                soft_p += 1
                fail_p = (fail_p + 1) if fp else 0

            if ub:
                soft_b = 0
            else:
                soft_b += 1

            d_soft_eff = d_soft_cache if ckp_l[i] else d_soft
            p_hard_bad = fp and (fail_p >= d_fail)
            p_soft_bad = soft_p >= d_soft_eff
            b_gain_ok = ((csb_l[i] == CH_STATE_NORMAL) or (qb_l[i] >= b_min_sqi)) and (
                p_hard_bad or ((qb_l[i] - qp_l[i]) >= margin)
            )
            p_confirmed_bad = p_hard_bad or p_soft_bad
            b_confirmed_bad = fb or (soft_b >= d_soft)

            if (not up) and (not ub):
                # P0 invariant: immediate zero output when neither channel is usable
                cur = 0
                fb_age = 0
                rec_cnt = 0
                if not fp:
                    soft_p = min(soft_p, 1)
                out_slot = 0
            elif cur == 0:
                fb_age = 0
                rec_cnt = 0
                if up:
                    cur = 1
                elif ub and b_gain_ok and p_confirmed_bad:
                    cur = 2
                    fb_age = 1
                out_slot = cur
            elif cur == 1:
                fb_age = 0
                rec_cnt = 0
                if up:
                    out_slot = 1
                elif p_confirmed_bad:
                    if ub and b_gain_ok:
                        cur = 2
                        fb_age = 1
                        out_slot = 2
                    elif not ub:
                        cur = 0
                        out_slot = 0
                    elif fp or (not ckp_l[i]):
                        cur = 0
                        out_slot = 0
                    else:
                        out_slot = 1
                elif fp and blank_unconf:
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

            out[i] = pri if out_slot == 1 else (sec if out_slot == 2 else 0)

    # Hard outer safety guarantee matching P0 invariant
    valid_any = (up_arr | ub_arr) if pri == 1 else (ub_arr | up_arr)
    return np.where(valid_any, out, np.int8(0)).astype(np.int8)


def _compute_backup_cortical_guarded_bis(
    cp: Dict[str, Any],
    cb: Dict[str, Any],
    caseid: np.ndarray,
    seg: np.ndarray,
    cfg: E31Config,
) -> np.ndarray:
    """Arbitration-layer bilateral cortical safeguard: prevent false backup BSR crash when primary is alive."""
    yb = np.asarray(cb["bis_raw"], dtype=np.float64)
    bm = cfg.bsr_mixer_cfg
    if not bm.cortical_fallback_bsr_guard_enabled:
        return yb

    bsr_p = np.asarray(cp["bsr_iso"], dtype=np.float64)
    bsr_b = np.asarray(cb["bsr_iso"], dtype=np.float64)
    pri_alive = (
        (~np.asarray(cp["is_disconnected"], dtype=bool))
        & (np.asarray(cp["std_2s"], dtype=np.float64) >= bm.cortical_pri_std_min_uv)
        & (np.asarray(cp["lf_05_3_frac"], dtype=np.float64) >= bm.cortical_pri_lf_min)
        & (bsr_p < bm.cortical_pri_bsr_max_pct)
        & (np.asarray(cp["c2_held"], dtype=np.float64) > bm.cortical_pri_c2_min_db)
    )
    need_guard = (bsr_b >= bm.cortical_backup_bsr_min_pct) & pri_alive
    if not np.any(need_guard):
        return yb

    bsr_b_guarded = np.where(need_guard, bsr_p, bsr_b)
    ec = cfg.e28_cfg.build_e14_constants(cfg.locked_v2_cfg)
    mx = compute_e31_mixer(
        cb["c1_held"],
        cb["c2_held"],
        cb["c3_held"],
        bsr_b_guarded,
        cb["p47"],
        ec,
        cfg.e28_cfg.sed_zone_emg,
        bm,
    )
    return apply_asymmetric_artifact_ema(
        mx["final"],
        cb["art_weight"],
        caseid,
        seg,
        base_tau_sec=bm.output_ema_tau_sec,
        extra_up_tau_sec=bm.art_extra_up_tau_sec if bm.enable_transient_art_damping else 0.0,
    )


def select_single_channel_bis_e31(
    ch1: Dict[str, Any],
    ch2: Dict[str, Any],
    caseid: np.ndarray,
    seg: np.ndarray,
    cfg: E31Config,
) -> Dict[str, Any]:
    """Assemble E31 output with P0 safety, cortical guard, BOTH_HEALTHY offset align & transition slew clamp."""
    sel_cfg = cfg.selection
    pri = 1 if int(sel_cfg.primary_channel) == 1 else 2
    sec = 2 if pri == 1 else 1
    cp, cb = (ch1, ch2) if pri == 1 else (ch2, ch1)

    active = _arbitrate_e31a(ch1, ch2, caseid, seg, sel_cfg)
    yp = np.asarray(cp["bis_raw"], dtype=np.float64)
    yb = _compute_backup_cortical_guarded_bis(cp, cb, caseid, seg, cfg)

    np_ok = (np.asarray(cp["channel_state"], dtype=np.int8) == CH_STATE_NORMAL) & np.asarray(cp["psd_cache_ready"], dtype=bool) & np.isfinite(yp)
    nb_ok = (np.asarray(cb["channel_state"], dtype=np.int8) == CH_STATE_NORMAL) & np.asarray(cb["psd_cache_ready"], dtype=bool) & np.isfinite(yb)

    n = len(active)
    bis_out = np.full(n, np.nan, dtype=np.float64)
    starts, ends = compute_segment_boundaries(caseid, seg)

    use_off = bool(sel_cfg.enable_pair_offset_cal)
    alpha_off = 1.0 - float(np.exp(-0.5 / max(float(sel_cfg.pair_offset_tau_sec), 1.0)))
    max_off = float(sel_cfg.pair_offset_max_abs_bis)
    max_cal_diff = float(sel_cfg.pair_offset_max_diff_bis)

    use_slew = bool(sel_cfg.enable_slew_rate_guard)
    slew_step = float(sel_cfg.slew_step_max)
    slew_rec = float(sel_cfg.slew_recover_max)
    gap_reset = int(sel_cfg.slew_gap_reset_epochs)
    slew_max_win = int(sel_cfg.slew_max_window_epochs)

    act_l = active.tolist()
    yp_l, yb_l = yp.tolist(), yb.tolist()
    np_l, nb_l = np_ok.tolist(), nb_ok.tolist()

    for s, e in zip(starts, ends):
        off = 0.0
        has_off = False
        prev_y = np.nan
        prev_act = 0
        inv_gap = 0
        in_slew = False
        slew_ticks = 0

        for i in range(int(s), int(e)):
            if use_off and np_l[i] and nb_l[i]:
                diff = yp_l[i] - yb_l[i]
                if abs(diff) <= max_cal_diff:
                    raw_off = diff if not has_off else (1.0 - alpha_off) * off + alpha_off * diff
                    off = float(np.clip(raw_off, -max_off, max_off))
                    has_off = True

            ai = act_l[i]
            if ai == 0:
                inv_gap += 1
                prev_act = 0
                in_slew = False
                continue

            if ai == pri:
                target = yp_l[i]
            else:
                target = float(np.clip(yb_l[i] + (off if use_off else 0.0), 0.0, 100.0)) if np.isfinite(yb_l[i]) else np.nan

            if not np.isfinite(target):
                active[i] = np.int8(0)
                inv_gap += 1
                prev_act = 0
                in_slew = False
                continue

            if use_slew:
                if np.isfinite(prev_y) and inv_gap <= gap_reset and ((prev_act != 0 and ai != prev_act) or (inv_gap > 0)):
                    in_slew = True
                    slew_ticks = 0
                elif inv_gap > gap_reset:
                    in_slew = False

                if in_slew and np.isfinite(prev_y):
                    cap = slew_step if slew_ticks == 0 else slew_rec
                    val = float(np.clip(target, prev_y - cap, prev_y + cap))
                    slew_ticks += 1
                    if abs(val - target) < 1e-6 or slew_ticks >= slew_max_win:
                        val = target
                        in_slew = False
                else:
                    val = target
            else:
                val = target

            bis_out[i] = val
            prev_y = val
            prev_act = ai
            inv_gap = 0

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
        "backup_bis_guarded": yb,
    }


def infer_e31_from_eeg_dict(feats: Dict[str, Any], cfg: E31Config) -> Dict[str, Any]:
    """Run isomorphic independent E31 pipeline on EEG-only dual-channel feature dict."""
    caseid = np.asarray(feats["caseid"], dtype=np.int32)
    seg = np.asarray(feats["seg"], dtype=np.int32)

    iso_ch1 = extract_single_channel_features(feats, "ch1")
    iso_ch2 = extract_single_channel_features(feats, "ch2")

    ch1_out = run_single_channel_bis_and_sqi_e31(iso_ch1, cfg)
    ch2_out = run_single_channel_bis_and_sqi_e31(iso_ch2, cfg)
    sel_out = select_single_channel_bis_e31(ch1_out, ch2_out, caseid, seg, cfg)

    return {
        "ch1": ch1_out,
        "ch2": ch2_out,
        "bis_out": sel_out["bis_out"],
        "active_channel": sel_out["active_channel"],
        "sqi_state_out": sel_out["sqi_state_out"],
    }


def infer_e31_from_vital_file(vf: Any, cfg: E31Config, case_id: int = 0) -> Dict[str, Any]:
    """Run E31 EEG-only inference directly from a VitalFile (reads ONLY EEG1/EEG2)."""
    trk_e1 = vf.find_track("BIS/EEG1_WAV")
    trk_e2 = vf.find_track("BIS/EEG2_WAV")
    d = extract_eeg_only_feature_dict(trk_e1, trk_e2, float(vf.dtstart), case_id=case_id, macro_gap_s=cfg.macro_gap_s)
    if cfg.cache_cfg.psd_cache_mode == "clean_fifo":
        d.update(build_dual_raw_psd_fields(trk_e1, trk_e2, float(vf.dtstart), macro_gap_s=cfg.macro_gap_s))
    out = infer_e31_from_eeg_dict(d, cfg)
    out["features"] = d
    return out


def export_e31_config_dict(
    cfg: E31Config,
    *,
    status: str,
    policy_name: str,
    sha256_map: Dict[str, str],
    train_highlights: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Serialize E31 config bundle & SHA256 lock map cleanly to JSON-compatible dict."""
    return {
        "stage": "E31",
        "status": status,
        "policy_name": policy_name,
        "sqi_variant": "B5_Proposed_E30B",
        "calibration_split": "train_658_only",
        "val_and_blind_touched_during_fit": False,
        "selection": asdict(cfg.selection),
        "bsr_and_mixer": asdict(cfg.bsr_mixer_cfg),
        "cache_isolation": asdict(cfg.cache_cfg),
        "locked_code_sha256": sha256_map,
        "train658_and_fault_highlights": train_highlights or {},
    }
