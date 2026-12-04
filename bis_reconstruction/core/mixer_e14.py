"""E14 Interpretable White-Box OpenIBIS Mixer & Observable Artifact Compensations.

Strictly traditional deterministic equations (ZERO black-box neural nets / GBDT):
  1. Level B/C Observable 47-63 Hz EMG deconvolution on C1/C2 above baseline noise floor.
  2. Level C Burst-suppression active-epoch C2 burst-inflation compensation.
  3. Level C C^0-continuous monotone General(C2) and upper-bounded Sedation(C1) calibration.
  4. Level C Smooth logistic Sed/Gen branch gating eliminating hard switching chattering.
  5. Level C Zero-deadzone nonlinear BSR transition blend [0..50%] + calibrated >=50% slope.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np

from .mixer_original import CONNOR_CONSTANTS, piecewise, scurve


@dataclass(frozen=True)
class E14CalibConstants:
    """Bounded physical & curve constants for the E14 white-box BIS reconstruction."""

    # Level C: Sedation(C1) logistic S-curve
    sed_eo: float = 95.0
    sed_emax: float = 39.0
    sed_x50: float = -13.0
    sed_xwidth: float = 4.5

    # Level C: C^0-continuous General(C2) split at -30 dB
    gen_y_m60: float = -17.0
    gen_y_m30: float = 42.0
    gen_right_emax: float = 54.0
    gen_right_x50: float = -23.5
    gen_right_xwidth: float = 3.0
    gen_split_c2: float = -30.0

    # Level B/C: Observable 47-63 Hz EMG deconvolution above baseline tau_emg_db
    k_emg_c1: float = 0.30
    k_emg_c2: float = 0.12
    tau_emg_db: float = -8.0
    emg_excess_cap_db: float = 25.0

    # Level C: Burst-suppression non-suppressed transient C2 compensation + nonlinear mix
    bsr_c2_drop: float = 5.5
    bsr_c2_scale: float = 1.5
    bsr_gamma: float = 1.4
    bsr_slope: float = 0.56

    # Level C: Smooth logistic branch gate temperature (BIS points)
    gw_gate_temp: float = 1.5

    # Level B/C: Dual-channel Ch2->Ch1 spectral offset equalization (Ch2 - Ch1)
    ch2_dc1: float = 0.946
    ch2_dc2: float = 1.432
    ch2_dc3: float = -0.244

    # Level B: Pure causal EMA output display filter (from E15)
    ema_tau_sec: float = 3.0

    # E25 & E23-B: General(C1, C2, C3) slow-wave/alpha-beta coupling & light-regime adaptive dual weights
    # Defaults k_c3_gen=0.0, k_c1_gen=0.0 preserve 100% E14/E20 bit-identical backward compatibility.
    k_c3_gen: float = 0.0
    c3_gen_ref: float = 6.0
    k_c1_gen: float = 0.0
    c1_gen_ref: float = -21.0
    ch2_c2_light: float = 0.0
    k_gw_conflict: float = 0.0

    def to_vector(self) -> np.ndarray:
        """Return the 16 trainable white-box curve/compensation parameters."""
        return np.array(
            [
                self.sed_eo, self.sed_emax, self.sed_x50, self.sed_xwidth,
                self.gen_y_m60, self.gen_y_m30, self.gen_right_emax, self.gen_right_x50, self.gen_right_xwidth,
                self.k_emg_c1, self.k_emg_c2, self.tau_emg_db,
                self.bsr_c2_drop, self.bsr_c2_scale, self.bsr_gamma, self.bsr_slope,
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_vector(
        cls,
        vec: np.ndarray,
        base: Optional["E14CalibConstants"] = None,
    ) -> "E14CalibConstants":
        """Reconstruct frozen config from a 16-element parameter vector."""
        b = base or cls()
        v = [float(x) for x in vec]
        return cls(
            sed_eo=v[0],
            sed_emax=v[1],
            sed_x50=v[2],
            sed_xwidth=v[3],
            gen_y_m60=v[4],
            gen_y_m30=v[5],
            gen_right_emax=v[6],
            gen_right_x50=v[7],
            gen_right_xwidth=v[8],
            k_emg_c1=v[9],
            k_emg_c2=v[10],
            tau_emg_db=v[11],
            bsr_c2_drop=v[12],
            bsr_c2_scale=v[13],
            bsr_gamma=v[14],
            bsr_slope=v[15],
            gw_gate_temp=b.gw_gate_temp,
            ch2_dc1=b.ch2_dc1,
            ch2_dc2=b.ch2_dc2,
            ch2_dc3=b.ch2_dc3,
            ema_tau_sec=b.ema_tau_sec,
            k_c3_gen=b.k_c3_gen,
            c3_gen_ref=b.c3_gen_ref,
            k_c1_gen=b.k_c1_gen,
            c1_gen_ref=b.c1_gen_ref,
            ch2_c2_light=b.ch2_c2_light,
            k_gw_conflict=b.k_gw_conflict,
        )

    def to_v2_vector(self) -> np.ndarray:
        """Return 23 trainable E25 + E23-B white-box parameters."""
        return np.r_[
            self.to_vector(),
            np.array(
                [
                    self.k_c3_gen,
                    self.c3_gen_ref,
                    self.k_c1_gen,
                    self.c1_gen_ref,
                    self.gw_gate_temp,
                    self.ch2_c2_light,
                    self.k_gw_conflict,
                ],
                dtype=np.float64,
            ),
        ]

    @classmethod
    def from_v2_vector(
        cls,
        vec: np.ndarray,
        base: Optional["E14CalibConstants"] = None,
    ) -> "E14CalibConstants":
        """Reconstruct config from a 23-element E25 + E23-B parameter vector."""
        c16 = cls.from_vector(vec[:16], base=base)
        return cls(
            **{
                **c16.to_dict(),
                "k_c3_gen": float(vec[16]),
                "c3_gen_ref": float(vec[17]),
                "k_c1_gen": float(vec[18]),
                "c1_gen_ref": float(vec[19]),
                "gw_gate_temp": float(vec[20]),
                "ch2_c2_light": float(vec[21]),
                "k_gw_conflict": float(vec[22]),
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to plain JSON-safe dictionary."""
        return asdict(self)


def e14_mixer(
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    bsr: np.ndarray,
    pow_47_63_db: Optional[np.ndarray] = None,
    cfg: E14CalibConstants = E14CalibConstants(),
    *,
    use_emg_deconv: bool = True,
    use_bsr_comp_nl: bool = True,
    use_calibrated_curves: bool = True,
    use_soft_gate: bool = True,
) -> Dict[str, np.ndarray]:
    """Run modular E14 white-box mixer allowing clean step-by-step counterfactual ablation."""
    k_orig = CONNOR_CONSTANTS
    c1v = np.asarray(c1, dtype=np.float64)
    c2v = np.asarray(c2, dtype=np.float64)
    c3v = np.asarray(c3, dtype=np.float64)
    bsrv = np.asarray(bsr, dtype=np.float64)

    # 1. Observable 47-63 Hz EMG spillover deconvolution
    if use_emg_deconv and pow_47_63_db is not None:
        p47 = np.asarray(pow_47_63_db, dtype=np.float64)
        p47_clean = np.where(np.isfinite(p47), p47, cfg.tau_emg_db)
        emg_ex = np.clip(p47_clean - cfg.tau_emg_db, 0.0, cfg.emg_excess_cap_db)
        c1_e = c1v - cfg.k_emg_c1 * emg_ex
        c2_e = c2v - cfg.k_emg_c2 * emg_ex
    else:
        c1_e = c1v
        c2_e = c2v

    # 2. Burst-suppression residual-burst C2 inflation compensation
    if use_bsr_comp_nl:
        bsr_pos = np.maximum(np.where(np.isfinite(bsrv), bsrv, 0.0), 0.0)
        c2_eff = c2_e - cfg.bsr_c2_drop * (bsr_pos / (bsr_pos + max(cfg.bsr_c2_scale, 1e-6)))
        c2_eff = np.where(np.isnan(bsrv), np.nan, c2_eff)
    else:
        c2_eff = c2_e

    # 3. Sedation & C^0-continuous General(C2, C3) mappings
    if use_calibrated_curves:
        sed = scurve(c1_e, cfg.sed_eo, cfg.sed_emax, cfg.sed_x50, cfg.sed_xwidth)

        def _eval_general_curve(
            c2_in: np.ndarray,
            y_m60: float,
            y_m30: float,
            right_emax: float,
            right_x50: float,
            right_xwidth: float,
            split_c2: float,
        ) -> np.ndarray:
            z_split = np.clip((split_c2 - right_x50) / right_xwidth, -500.0, 500.0)
            z_cur = np.clip((c2_in - right_x50) / right_xwidth, -500.0, 500.0)
            s_split = 1.0 / (1.0 + np.exp(z_split))
            s_cur = 1.0 / (1.0 + np.exp(z_cur))
            right = right_emax * (s_split - s_cur)
            slope_left = (y_m30 - y_m60) / (split_c2 - k_orig.gen_left_xp[0])
            left = y_m30 + slope_left * (c2_in - split_c2)
            out_g = np.where(c2_in < split_c2, left, y_m30 + right)
            return np.where(np.isnan(c2_in), np.nan, out_g)

        # E25: Bounded slow-wave C3 + alpha/gamma C1 coupling & full non-suppressed/BSR General decoupling
        is_v2_gen = (cfg.k_c3_gen != 0.0) or (cfg.k_c1_gen != 0.0)
        if is_v2_gen:
            bsr_pos_g = np.maximum(np.where(np.isfinite(bsrv), bsrv, 0.0), 0.0)
            bsr_non_sup = np.clip(1.0 - bsr_pos_g / 2.0, 0.0, 1.0)
            c3_safe = np.where(np.isfinite(c3v), c3v, cfg.c3_gen_ref)
            c3_dev = np.clip(c3_safe - cfg.c3_gen_ref, -6.0, 10.0)
            c1_safe = np.where(np.isfinite(c1_e), c1_e, cfg.c1_gen_ref)
            c1_dev = np.clip(c1_safe - cfg.c1_gen_ref, -8.0, 6.0)
            c2_gen_v2 = c2_eff - cfg.k_c3_gen * c3_dev - cfg.k_c1_gen * c1_dev
            gen_v2 = _eval_general_curve(
                c2_gen_v2,
                cfg.gen_y_m60,
                cfg.gen_y_m30,
                cfg.gen_right_emax,
                cfg.gen_right_x50,
                cfg.gen_right_xwidth,
                cfg.gen_split_c2,
            )
            # Anchor burst-suppression branch (BSR >= 2%) at validated E14-5 General curve constants
            gen_b = _eval_general_curve(
                c2_eff,
                -16.21462107729205,
                41.836883059963625,
                54.80417105558765,
                -25.072596484025535,
                3.427559343049065,
                -30.0,
            )
            gen = bsr_non_sup * gen_v2 + (1.0 - bsr_non_sup) * gen_b
        else:
            gen = _eval_general_curve(
                c2_eff,
                cfg.gen_y_m60,
                cfg.gen_y_m30,
                cfg.gen_right_emax,
                cfg.gen_right_x50,
                cfg.gen_right_xwidth,
                cfg.gen_split_c2,
            )
    else:
        is_v2_gen = False
        sed = scurve(c1_e, k_orig.sed_eo, k_orig.sed_emax, k_orig.sed_x50, k_orig.sed_xwidth)
        base = piecewise(c2_eff, k_orig.gen_left_xp, k_orig.gen_left_yp)
        right_orig = scurve(c2_eff, k_orig.gen_right_eo, k_orig.gen_right_emax, k_orig.gen_right_x50, k_orig.gen_right_xwidth)
        gen = np.where(np.isnan(c2_eff), np.nan, base + np.where(c2_eff >= k_orig.gen_split_c2, right_orig, 0.0))

    # 4. Branch Weight (hard vs smooth logistic transition)
    raw_w = piecewise(c3v, k_orig.gw_xp, k_orig.gw_yp)
    if use_soft_gate:
        gw_temp_eff = (bsr_non_sup * cfg.gw_gate_temp + (1.0 - bsr_non_sup) * 1.5) if is_v2_gen else cfg.gw_gate_temp
        z_gate = np.clip((gen - sed) / np.maximum(gw_temp_eff, 1e-6), -60.0, 60.0)
        gate = 1.0 / (1.0 + np.exp(z_gate))
    else:
        gate = np.asarray(gen < sed, dtype=np.float64)
    gw = np.where(np.isnan(c3v) | np.isnan(gen) | np.isnan(sed), np.nan, raw_w * gate)

    mixed = sed * (1.0 - gw) + gen * gw
    comp = piecewise(mixed, k_orig.out_xp, k_orig.out_yp)

    # 5. BSR blend (original [10, 50] linear vs zero-deadzone nonlinear + full-BSR guard)
    if use_bsr_comp_nl:
        bsr_s = np.clip(50.0 - cfg.bsr_slope * bsrv, 0.0, 50.0)
        frac = np.clip(bsrv / 50.0, 0.0, 1.0)
        bsr_w = 1.0 - np.power(1.0 - frac, cfg.bsr_gamma)
        bsr_s = np.where(np.isnan(bsrv), np.nan, bsr_s)
        bsr_w = np.where(np.isnan(bsrv), np.nan, bsr_w)
        out = comp * (1.0 - bsr_w) + bsr_s * bsr_w
        full_bsr = np.isfinite(bsrv) & (bsrv >= 50.0)
        out = np.where(full_bsr, bsr_s, out)
    else:
        bsr_s = piecewise(bsrv, k_orig.bsr_score_xp, k_orig.bsr_score_yp)
        bsr_w = piecewise(bsrv, k_orig.bsr_weight_xp, k_orig.bsr_weight_yp)
        out = comp * (1.0 - bsr_w) + bsr_s * bsr_w
        full_bsr = np.isfinite(bsrv) & (bsr_w >= 1.0 - 1e-12)
        out = np.where(full_bsr & (~np.isfinite(out)), bsr_s, out)

    return {
        "sedation": sed,
        "general": gen,
        "general_weight": gw,
        "compressed_base": comp,
        "bsr_score": bsr_s,
        "bsr_weight": bsr_w,
        "final": out,
    }
