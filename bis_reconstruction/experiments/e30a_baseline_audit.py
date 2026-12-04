"""E30-A: Isomorphic Dual-Channel Independent Baseline & Divergence Audit (Train 658 Only).

Evaluates strict single-channel isomorphic EEG1 & EEG2 BIS and SQI implementations:
1. Independent EEG1 vs EEG2 accuracy overall and across clinical depth/quality strata
   (plus diagnostic comparison with Ref_E28_Ch1 and asymmetric Ref_Legacy_E28_Ch2).
2. BIS2_iso - BIS1_iso distribution & raw spectral/BSR offset (C1, C2, C3, p47, BSR).
3. Relationship between each channel's own independent SQI (Q_k / 3-state FSM)
   and its own estimation error |BIS_k - BIS|.
4. Direct empirical test of whether SQI alone can reliably identify which valid
   channel has lower estimation error when both channels are usable.
5. Epoch-level and patient-level (658 subjects) win rates between EEG1 and EEG2.

Scope guard: STRICTLY Train 658 ONLY (Validation 141 and Blind 300 untouched).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.artifact_quality import SQI_STATE_VALID_GOOD  # noqa: E402
from bis_reconstruction.core.e28_pipeline import E28Config, infer_e28_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.e29b_decision import (  # noqa: E402
    CH_STATE_FAILED,
    CH_STATE_NORMAL,
    CH_STATE_TRANSIENT,
    E29BConfig,
    infer_e29b_from_eeg_dict,
)
from bis_reconstruction.core.e30_pipeline import (  # noqa: E402
    E30Config,
    E30SelectionConfig,
    infer_e30_from_eeg_dict,
    select_single_channel_bis_e30,
)
from bis_reconstruction.core.eval_helpers import CACHE_V1_DEFAULT, CFG_DEFAULT, save_json_clean, setup_mpl  # noqa: E402
from bis_reconstruction.core.io_loader import load_subject_map  # noqa: E402
from bis_reconstruction.core.spectral_features import COL_IDX  # noqa: E402
from bis_reconstruction.experiments.e29b_locked_validation import (  # noqa: E402
    ExactStatAccum,
    RateAccum,
    _load_train_chunk,
)

OUT_DIR = ROOT / "bis_reconstruction" / "reports" / "e30"
FIG_DIR = OUT_DIR / "figures"

COLS_NEEDED: List[str] = [
    "bis",
    "dev_sqi",
    "dev_sr",
    "dev_emg",
    "c1_ob_ch1",
    "c2_ob_ch1",
    "c3_ob_ch1",
    "openbsr_ch1",
    "valid_psd_cnt_ob_ch1",
    "pow_47_63_db_ch1",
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
    "c1_ob_ch2",
    "c2_ob_ch2",
    "c3_ob_ch2",
    "openbsr_ch2",
    "valid_psd_cnt_ob_ch2",
    "pow_47_63_db_ch2",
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

DEPTH_STRATA: Tuple[str, ...] = (
    "ALL",
    "BIS_0_20",
    "BIS_20_40_BSR0",
    "BIS_20_40_BSRgt0",
    "BIS_40_60",
    "BIS_60_80",
    "BIS_80_100",
)

Q_BINS: List[Tuple[str, float, float]] = [
    ("<40", -1.0, 40.0),
    ("40-60", 40.0, 60.0),
    ("60-70", 60.0, 70.0),
    ("70-80", 70.0, 80.0),
    ("80-85", 80.0, 85.0),
    ("85-90", 85.0, 90.0),
    ("90-95", 90.0, 95.0),
    ("95-100", 95.0, 100.01),
]

DQ_BINS: List[Tuple[str, float, float]] = [
    ("<-20", -101.0, -20.0),
    ("[-20,-10)", -20.0, -10.0),
    ("[-10,-5)", -10.0, -5.0),
    ("[-5,-2)", -5.0, -2.0),
    ("[-2,2)", -2.0, 2.0),
    ("[2,5)", 2.0, 5.0),
    ("[5,10)", 5.0, 10.0),
    ("[10,20)", 10.0, 20.0),
    (">=20", 20.0, 101.0),
]

SQI_MARGINS: Tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 15.0, 20.0)


class HistQuantAccum:
    """Exact streaming histogram & moment accumulator over bounded float ranges."""

    def __init__(self, lo: float = -80.0, hi: float = 80.0, bin_w: float = 0.05) -> None:
        self.lo = float(lo)
        self.hi = float(hi)
        self.bin_w = float(bin_w)
        self.n_bins = int(round((self.hi - self.lo) / self.bin_w))
        self.counts = np.zeros(self.n_bins, dtype=np.int64)
        self.n = 0
        self.sum = 0.0
        self.sum_sq = 0.0
        self.sum_abs = 0.0
        self.n_gt3 = 0
        self.n_gt5 = 0
        self.n_gt10 = 0
        self.n_gt15 = 0

    def update(self, x: np.ndarray, mask: np.ndarray) -> None:
        m = mask & np.isfinite(x)
        k = int(np.sum(m))
        if k == 0:
            return
        v = np.asarray(x[m], dtype=np.float64)
        av = np.abs(v)
        self.n += k
        self.sum += float(np.sum(v))
        self.sum_sq += float(np.sum(v * v))
        self.sum_abs += float(np.sum(av))
        self.n_gt3 += int(np.sum(av > 3.0))
        self.n_gt5 += int(np.sum(av > 5.0))
        self.n_gt10 += int(np.sum(av > 10.0))
        self.n_gt15 += int(np.sum(av > 15.0))

        idx = np.floor((np.clip(v, self.lo, self.hi - 1e-9) - self.lo) / self.bin_w).astype(np.int64)
        idx = np.clip(idx, 0, self.n_bins - 1)
        self.counts += np.bincount(idx, minlength=self.n_bins)

    def summarize(self) -> Dict[str, Any]:
        if self.n == 0:
            return {"n": 0}
        inv_n = 1.0 / self.n
        mean = self.sum * inv_n
        var = max(0.0, self.sum_sq * inv_n - mean * mean)
        cdf = np.cumsum(self.counts) / float(self.n)
        edges = self.lo + (np.arange(self.n_bins, dtype=np.float64) + 0.5) * self.bin_w

        def q(p: float) -> float:
            pos = int(np.searchsorted(cdf, p / 100.0, side="left"))
            pos = min(max(pos, 0), self.n_bins - 1)
            return float(edges[pos])

        return {
            "n": self.n,
            "mean": float(mean),
            "std": float(np.sqrt(var)),
            "mad": float(self.sum_abs * inv_n),
            "p1": q(1.0),
            "p5": q(5.0),
            "p25": q(25.0),
            "p50": q(50.0),
            "p75": q(75.0),
            "p95": q(95.0),
            "p99": q(99.0),
            "abs_gt3_pct": float(100.0 * self.n_gt3 * inv_n),
            "abs_gt5_pct": float(100.0 * self.n_gt5 * inv_n),
            "abs_gt10_pct": float(100.0 * self.n_gt10 * inv_n),
            "abs_gt15_pct": float(100.0 * self.n_gt15 * inv_n),
        }


class CorrAccum:
    """Exact streaming Pearson correlation & covariance between two arrays."""

    def __init__(self) -> None:
        self.n = 0
        self.sx = 0.0
        self.sy = 0.0
        self.sxx = 0.0
        self.syy = 0.0
        self.sxy = 0.0

    def update(self, x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> None:
        m = mask & np.isfinite(x) & np.isfinite(y)
        k = int(np.sum(m))
        if k == 0:
            return
        xv = np.asarray(x[m], dtype=np.float64)
        yv = np.asarray(y[m], dtype=np.float64)
        self.n += k
        self.sx += float(np.sum(xv))
        self.sy += float(np.sum(yv))
        self.sxx += float(np.sum(xv * xv))
        self.syy += float(np.sum(yv * yv))
        self.sxy += float(np.sum(xv * yv))

    def summarize(self) -> Dict[str, Any]:
        if self.n < 2:
            return {"n": self.n, "pearson_r": float("nan"), "x_mean": float("nan"), "y_mean": float("nan")}
        inv_n = 1.0 / self.n
        mx = self.sx * inv_n
        my = self.sy * inv_n
        vx = max(0.0, self.sxx * inv_n - mx * mx)
        vy = max(0.0, self.syy * inv_n - my * my)
        cov = self.sxy * inv_n - mx * my
        denom = np.sqrt(vx * vy)
        r = float(cov / denom) if denom > 1e-12 else float("nan")
        return {"n": self.n, "pearson_r": r, "x_mean": float(mx), "y_mean": float(my)}


class AucAccum:
    """Streaming binned ROC-AUC accumulator for score s predicting binary positive y."""

    def __init__(self, lo: float = -100.0, hi: float = 100.0, bin_w: float = 0.25) -> None:
        self.lo = float(lo)
        self.hi = float(hi)
        self.bin_w = float(bin_w)
        self.n_bins = int(round((self.hi - self.lo) / self.bin_w))
        self.pos = np.zeros(self.n_bins, dtype=np.int64)
        self.neg = np.zeros(self.n_bins, dtype=np.int64)

    def update(self, score: np.ndarray, pos_label: np.ndarray, mask: np.ndarray) -> None:
        m = mask & np.isfinite(score)
        if not np.any(m):
            return
        s = np.clip(np.asarray(score[m], dtype=np.float64), self.lo, self.hi - 1e-9)
        y = np.asarray(pos_label[m], dtype=bool)
        idx = np.clip(np.floor((s - self.lo) / self.bin_w).astype(np.int64), 0, self.n_bins - 1)
        if np.any(y):
            self.pos += np.bincount(idx[y], minlength=self.n_bins)
        if np.any(~y):
            self.neg += np.bincount(idx[~y], minlength=self.n_bins)

    def summarize(self) -> Dict[str, Any]:
        tot_p = int(np.sum(self.pos))
        tot_n = int(np.sum(self.neg))
        if tot_p == 0 or tot_n == 0:
            return {"n_pos": tot_p, "n_neg": tot_n, "auc": float("nan")}
        # Mann-Whitney U on binned scores (higher score -> higher rank)
        cum_neg_below = np.cumsum(self.neg) - self.neg
        auc = float(np.sum(self.pos * (cum_neg_below + 0.5 * self.neg)) / (float(tot_p) * float(tot_n)))
        return {"n_pos": tot_p, "n_neg": tot_n, "auc": auc, "pos_rate_pct": float(100.0 * tot_p / (tot_p + tot_n))}


def _depth_masks(bis: np.ndarray, dev_sr: np.ndarray, base: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "ALL": base,
        "BIS_0_20": base & (bis >= 0.0) & (bis < 20.0),
        "BIS_20_40_BSR0": base & (bis >= 20.0) & (bis < 40.0) & (dev_sr == 0.0),
        "BIS_20_40_BSRgt0": base & (bis >= 20.0) & (bis < 40.0) & (dev_sr > 0.0),
        "BIS_40_60": base & (bis >= 40.0) & (bis < 60.0),
        "BIS_60_80": base & (bis >= 60.0) & (bis < 80.0),
        "BIS_80_100": base & (bis >= 80.0) & (bis <= 100.0),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cfg_meta = json.loads(CFG_DEFAULT.read_text(encoding="utf-8"))
    smap = load_subject_map(Path(cfg_meta["data"]["nas_clinical_csv"]))
    manifest = json.loads((CACHE_V1_DEFAULT / "manifest.json").read_text(encoding="utf-8"))
    train_cids = np.asarray(manifest["splits"]["train"], dtype=np.int32)
    val_cids = set(manifest["splits"]["validation"])
    assert len(train_cids) == 658
    assert len(set(train_cids.tolist()) & val_cids) == 0

    train_subs = {smap[int(c)] for c in train_cids.tolist()}
    val_subs = {smap[int(c)] for c in val_cids}
    assert len(train_subs & val_subs) == 0, "Subject leak between train and validation!"

    locked_v2 = json.loads((ROOT / "bis_reconstruction" / "configs" / "locked_pipeline_v2.json").read_text(encoding="utf-8"))
    e28_cfg = E28Config.from_json(ROOT / "bis_reconstruction" / "configs" / "e28_config.json")
    e29b_cfg = E29BConfig.from_json(ROOT / "bis_reconstruction" / "configs" / "e29b_config.json")
    cfg_iso_none = E30Config.from_baseline_configs(bsr_fast_onset_mode="none")
    cfg_iso_fo = E30Config.from_baseline_configs(bsr_fast_onset_mode="single_ch")

    sel_idx = np.asarray([COL_IDX[c] for c in COLS_NEEDED], dtype=np.int64)

    # ------------------------------------------------------------------
    # Accumulator setup
    # ------------------------------------------------------------------
    fixed_slice_names = (
        "D90_ALL",
        "DSQI15_ALL",
        "LowSQI_15_75",
        "Fix4St",
        "OwnBothValid_DSQI15",
        "Own1Valid_DSQI15",
        "Own2Valid_DSQI15",
        "Only1Valid_DSQI15",
        "Only2Valid_DSQI15",
    )
    model_names_fixed = (
        "E30_EEG1_Iso",
        "E30_EEG2_Iso",
        "E30_EEG1_Iso_FO",
        "E30_EEG2_Iso_FO",
        "Ref_E28_Ch1",
        "Ref_Legacy_E28_Ch2",
        "Ref_E28_Dual",
        "Ref_E29B_Dual",
        "Oracle_EpochBest_Iso",
    )

    fixed_acc: Dict[str, Dict[str, ExactStatAccum]] = {
        sl: {mn: ExactStatAccum() for mn in model_names_fixed} for sl in fixed_slice_names
    }
    depth_acc_d90: Dict[str, Dict[str, ExactStatAccum]] = {
        st: {mn: ExactStatAccum() for mn in model_names_fixed} for st in DEPTH_STRATA
    }
    depth_acc_s15: Dict[str, Dict[str, ExactStatAccum]] = {
        st: {mn: ExactStatAccum() for mn in model_names_fixed} for st in DEPTH_STRATA
    }
    depth_acc_both: Dict[str, Dict[str, ExactStatAccum]] = {
        st: {mn: ExactStatAccum() for mn in model_names_fixed} for st in DEPTH_STRATA
    }

    # Margin sweep on DSQI15_ALL & Own-held coverage
    sel_margin_raw_acc: Dict[str, Dict[float, ExactStatAccum]] = {
        sl: {m: ExactStatAccum() for m in SQI_MARGINS} for sl in ("D90_ALL", "DSQI15_ALL", "DSQI15_BIS_60_80", "OwnBothValid_DSQI15")
    }
    sel_margin_hold_acc: Dict[float, ExactStatAccum] = {m: ExactStatAccum() for m in SQI_MARGINS}
    sel_margin_sw_rate: Dict[float, RateAccum] = {m: RateAccum() for m in SQI_MARGINS}
    sel_margin_prec_rate: Dict[float, RateAccum] = {m: RateAccum() for m in SQI_MARGINS}
    hold_single_acc = {"E30_EEG1_Iso": ExactStatAccum(), "E30_EEG2_Iso": ExactStatAccum(), "Ref_E29B_Dual": ExactStatAccum()}
    hold_cov_all = {k: RateAccum() for k in ("E30_EEG1_Valid", "E30_EEG2_Valid", "E30_EEG1_HoldOrValid", "E30_EEG2_HoldOrValid", "OwnBothValid", "Only1Valid", "Only2Valid", "NeitherValid")}
    hold_cov_s15 = {k: RateAccum() for k in hold_cov_all}

    # BIS2 - BIS1 & spectral divergence histograms by depth
    diff_vars = ("dBIS", "dC1", "dC2", "dC3", "dp47", "dBSR", "dStd")
    div_d90: Dict[str, Dict[str, HistQuantAccum]] = {
        st: {
            v: HistQuantAccum(lo=-80.0 if v != "dBSR" else -100.0, hi=80.0 if v != "dBSR" else 100.0, bin_w=0.05)
            for v in diff_vars
        }
        for st in DEPTH_STRATA
    }
    div_both: Dict[str, Dict[str, HistQuantAccum]] = {
        st: {
            v: HistQuantAccum(lo=-80.0 if v != "dBSR" else -100.0, hi=80.0 if v != "dBSR" else 100.0, bin_w=0.05)
            for v in diff_vars
        }
        for st in DEPTH_STRATA
    }

    # Own Q vs Own Error by Q bin & by 3-state FSM
    q_bin_acc: Dict[str, Dict[str, Dict[str, ExactStatAccum]]] = {
        ctx: {ch: {b[0]: ExactStatAccum() for b in Q_BINS} for ch in ("ch1", "ch2")}
        for ctx in ("DSQI15_ALL", "DSQI15_BIS_60_80", "LowSQI_15_75")
    }
    fsm_labels = ((CH_STATE_NORMAL, "NORMAL"), (CH_STATE_TRANSIENT, "TRANSIENT"), (CH_STATE_FAILED, "FAILED"))
    fsm_acc: Dict[str, Dict[str, Dict[str, ExactStatAccum]]] = {
        ctx: {ch: {lbl: ExactStatAccum() for _, lbl in fsm_labels} for ch in ("ch1", "ch2")}
        for ctx in ("DSQI15_ALL", "DSQI15_BIS_60_80")
    }

    # Signed dQ = Q2 - Q1 bins vs Ch1/Ch2 MAE and P(|e2| < |e1|)
    dq_acc_ch1: Dict[str, Dict[str, ExactStatAccum]] = {
        ctx: {b[0]: ExactStatAccum() for b in DQ_BINS} for ctx in ("OwnBothValid_DSQI15", "OwnBothValid_60_80", "OwnBothValid_LowSQI")
    }
    dq_acc_ch2: Dict[str, Dict[str, ExactStatAccum]] = {
        ctx: {b[0]: ExactStatAccum() for b in DQ_BINS} for ctx in ("OwnBothValid_DSQI15", "OwnBothValid_60_80", "OwnBothValid_LowSQI")
    }
    dq_win_ch2: Dict[str, Dict[str, RateAccum]] = {
        ctx: {b[0]: RateAccum() for b in DQ_BINS} for ctx in ("OwnBothValid_DSQI15", "OwnBothValid_60_80", "OwnBothValid_LowSQI")
    }
    dq_win_ch2_sig: Dict[str, Dict[str, RateAccum]] = {
        ctx: {b[0]: RateAccum() for b in DQ_BINS} for ctx in ("OwnBothValid_DSQI15", "OwnBothValid_60_80", "OwnBothValid_LowSQI")
    }

    # Correlations & AUCs
    corr_own_q_err = {"ch1_dsqi15": CorrAccum(), "ch2_dsqi15": CorrAccum(), "ch1_60_80": CorrAccum(), "ch2_60_80": CorrAccum()}
    corr_dq_derr = {"both_dsqi15": CorrAccum(), "both_d90": CorrAccum(), "both_60_80": CorrAccum(), "both_lowsqi": CorrAccum(), "both_dbis_gt3": CorrAccum()}
    auc_dq_win = {
        "both_dsqi15_all": AucAccum(),
        "both_dsqi15_derr_gt3": AucAccum(),
        "both_dsqi15_derr_gt5": AucAccum(),
        "both_60_80_derr_gt3": AucAccum(),
        "both_lowsqi_derr_gt3": AucAccum(),
        "both_d90_derr_gt3": AucAccum(),
    }

    # Epoch-level win counters
    epoch_win_names = ("D90_ALL", "DSQI15_ALL", "OwnBothValid_DSQI15", "DSQI15_BIS_60_80", "OwnBothValid_60_80")
    epoch_wins: Dict[str, Dict[str, RateAccum]] = {
        ctx: {k: RateAccum() for k in ("e1_lt_e2", "e2_lt_e1", "e1_sig_better_gt1", "e2_sig_better_gt1", "tie_le1")}
        for ctx in epoch_win_names
    }

    # ------------------------------------------------------------------
    # Stream Train 658 in 50-case chunks
    # ------------------------------------------------------------------
    batch_size = 50
    n_batches = (len(train_cids) + batch_size - 1) // batch_size
    total_epochs = 0

    for b_idx in range(n_batches):
        s_i = b_idx * batch_size
        e_i = min(len(train_cids), s_i + batch_size)
        d = _load_train_chunk(CACHE_V1_DEFAULT, train_cids[s_i:e_i], COLS_NEEDED, sel_idx)

        caseid = d["caseid"]
        seg = d["seg"]
        n = len(caseid)
        total_epochs += n

        bis = d["bis"]
        dev_sqi = d["dev_sqi"]
        dev_sr = d["dev_sr"]

        res_iso = infer_e30_from_eeg_dict(d, cfg_iso_none)
        res_fo = infer_e30_from_eeg_dict(d, cfg_iso_fo)
        e28_out = infer_e28_from_eeg_dict(d, locked_v2, e28_cfg)
        e29b_out = infer_e29b_from_eeg_dict(d, locked_v2, e28_cfg, e29b_cfg.quality, e29b_cfg.decision)

        c1 = res_iso["ch1"]
        c2 = res_iso["ch2"]
        y1 = c1["bis_raw"]
        y2 = c2["bis_raw"]
        q1 = c1["sqi"]
        q2 = c2["sqi"]
        v1 = c1["valid"]
        v2 = c2["valid"]
        h1 = v1 | c1["is_held"]
        h2 = v2 | c2["is_held"]

        fin_bis = np.isfinite(bis) & np.isfinite(dev_sqi)
        d90 = fin_bis & (dev_sqi > 90.0)
        ds15 = fin_bis & (dev_sqi >= 15.0)
        lowsqi = fin_bis & (dev_sqi >= 15.0) & (dev_sqi <= 75.0)
        fix4st = ds15 & (e28_out["valid_state"] == SQI_STATE_VALID_GOOD)
        both_v = ds15 & v1 & v2
        only1 = ds15 & v1 & (~v2)
        only2 = ds15 & v2 & (~v1)

        e1_abs = np.abs(y1 - bis)
        e2_abs = np.abs(y2 - bis)
        y_oracle = np.where(np.isfinite(y1) & np.isfinite(y2), np.where(e2_abs < e1_abs, y2, y1), np.where(np.isfinite(y1), y1, y2))

        preds_fixed = {
            "E30_EEG1_Iso": y1,
            "E30_EEG2_Iso": y2,
            "E30_EEG1_Iso_FO": res_fo["ch1"]["bis_raw"],
            "E30_EEG2_Iso_FO": res_fo["ch2"]["bis_raw"],
            "Ref_E28_Ch1": e28_out["e28_ch1_only"],
            "Ref_Legacy_E28_Ch2": e28_out["e28_ch2_only"],
            "Ref_E28_Dual": e28_out["bis_final"],
            "Ref_E29B_Dual": e29b_out["bis_final"],
            "Oracle_EpochBest_Iso": y_oracle,
        }

        slices = {
            "D90_ALL": d90,
            "DSQI15_ALL": ds15,
            "LowSQI_15_75": lowsqi,
            "Fix4St": fix4st,
            "OwnBothValid_DSQI15": both_v,
            "Own1Valid_DSQI15": ds15 & v1,
            "Own2Valid_DSQI15": ds15 & v2,
            "Only1Valid_DSQI15": only1,
            "Only2Valid_DSQI15": only2,
        }
        for sl_name, m_sl in slices.items():
            for mn, yp in preds_fixed.items():
                fixed_acc[sl_name][mn].update(yp, bis, caseid, m_sl)

        dm_d90 = _depth_masks(bis, dev_sr, d90)
        dm_s15 = _depth_masks(bis, dev_sr, ds15)
        dm_both = _depth_masks(bis, dev_sr, both_v)
        for st in DEPTH_STRATA:
            for mn, yp in preds_fixed.items():
                depth_acc_d90[st][mn].update(yp, bis, caseid, dm_d90[st])
                depth_acc_s15[st][mn].update(yp, bis, caseid, dm_s15[st])
                depth_acc_both[st][mn].update(yp, bis, caseid, dm_both[st])

        # Own coverage & bounded hold accuracy
        all_true = np.ones(n, dtype=bool)
        cov_masks = {
            "E30_EEG1_Valid": v1,
            "E30_EEG2_Valid": v2,
            "E30_EEG1_HoldOrValid": h1,
            "E30_EEG2_HoldOrValid": h2,
            "OwnBothValid": v1 & v2,
            "Only1Valid": v1 & (~v2),
            "Only2Valid": v2 & (~v1),
            "NeitherValid": (~v1) & (~v2),
        }
        for k_cov, cm in cov_masks.items():
            hold_cov_all[k_cov].update(cm, all_true)
            hold_cov_s15[k_cov].update(cm, ds15)

        hold_single_acc["E30_EEG1_Iso"].update(c1["bis_with_hold"], bis, caseid, ds15)
        hold_single_acc["E30_EEG2_Iso"].update(c2["bis_with_hold"], bis, caseid, ds15)
        hold_single_acc["Ref_E29B_Dual"].update(e29b_out["bis_with_hold"], bis, caseid, ds15)

        # SQI selection margin sweep (pure non-blending!)
        for marg in SQI_MARGINS:
            sel_raw = select_single_channel_bis_e30(
                c1, c2, caseid, seg,
                E30SelectionConfig(mode="best_valid_sqi", output_basis="raw", sqi_switch_margin=marg),
            )
            sel_hold = select_single_channel_bis_e30(
                c1, c2, caseid, seg,
                E30SelectionConfig(mode="best_valid_sqi", output_basis="with_hold", sqi_switch_margin=marg),
            )
            sel_margin_raw_acc["D90_ALL"][marg].update(sel_raw["bis_out"], bis, caseid, d90)
            sel_margin_raw_acc["DSQI15_ALL"][marg].update(sel_raw["bis_out"], bis, caseid, ds15)
            sel_margin_raw_acc["DSQI15_BIS_60_80"][marg].update(sel_raw["bis_out"], bis, caseid, dm_s15["BIS_60_80"])
            sel_margin_raw_acc["OwnBothValid_DSQI15"][marg].update(sel_raw["bis_out"], bis, caseid, both_v)
            sel_margin_hold_acc[marg].update(sel_hold["bis_out"], bis, caseid, ds15)
            sw2 = both_v & (sel_raw["active_channel"] == 2)
            sel_margin_sw_rate[marg].update(sw2, both_v)
            sel_margin_prec_rate[marg].update(e2_abs < e1_abs, sw2)

        # Divergence histograms
        diffs = {
            "dBIS": y2 - y1,
            "dC1": c2["c1_held"] - c1["c1_held"],
            "dC2": c2["c2_held"] - c1["c2_held"],
            "dC3": c2["c3_held"] - c1["c3_held"],
            "dp47": c2["p47"] - c1["p47"],
            "dBSR": c2["bsr_iso"] - c1["bsr_iso"],
            "dStd": d["std_2s_ch2"] - d["std_2s_ch1"],
        }
        for st in DEPTH_STRATA:
            for vn, arr in diffs.items():
                div_d90[st][vn].update(arr, dm_d90[st])
                div_both[st][vn].update(arr, dm_both[st])

        # Own Q_k vs Own |err_k| bins & FSM state
        ctx_q = {
            "DSQI15_ALL": ds15,
            "DSQI15_BIS_60_80": dm_s15["BIS_60_80"],
            "LowSQI_15_75": lowsqi,
        }
        for cname, q_arr, y_arr in (("ch1", q1, y1), ("ch2", q2, y2)):
            for ctx_n, m_ctx in ctx_q.items():
                for b_lbl, lo_q, hi_q in Q_BINS:
                    mb = m_ctx & np.isfinite(q_arr) & (q_arr >= lo_q) & (q_arr < hi_q)
                    q_bin_acc[ctx_n][cname][b_lbl].update(y_arr, bis, caseid, mb)

        for cname, st_arr, y_arr in (("ch1", c1["channel_state"], y1), ("ch2", c2["channel_state"], y2)):
            for ctx_n, m_ctx in (("DSQI15_ALL", ds15), ("DSQI15_BIS_60_80", dm_s15["BIS_60_80"])):
                for st_code, lbl in fsm_labels:
                    fsm_acc[ctx_n][cname][lbl].update(y_arr, bis, caseid, m_ctx & (st_arr == st_code))

        # Signed dQ = Q2 - Q1 bins vs Ch1/Ch2 MAE & P(|e2| < |e1|)
        dq = q2 - q1
        ch2_better = e2_abs < e1_abs
        d_bis_sig = np.abs(y2 - y1) >= 3.0
        ctx_dq = {
            "OwnBothValid_DSQI15": both_v,
            "OwnBothValid_60_80": both_v & (bis >= 60.0) & (bis < 80.0),
            "OwnBothValid_LowSQI": both_v & lowsqi,
        }
        for ctx_n, m_ctx in ctx_dq.items():
            for b_lbl, lo_d, hi_d in DQ_BINS:
                mb = m_ctx & np.isfinite(dq) & (dq >= lo_d) & (dq < hi_d) & np.isfinite(e1_abs) & np.isfinite(e2_abs)
                dq_acc_ch1[ctx_n][b_lbl].update(y1, bis, caseid, mb)
                dq_acc_ch2[ctx_n][b_lbl].update(y2, bis, caseid, mb)
                dq_win_ch2[ctx_n][b_lbl].update(ch2_better, mb)
                dq_win_ch2_sig[ctx_n][b_lbl].update(ch2_better, mb & d_bis_sig)

        # Correlations & AUCs
        corr_own_q_err["ch1_dsqi15"].update(q1, e1_abs, ds15)
        corr_own_q_err["ch2_dsqi15"].update(q2, e2_abs, ds15)
        corr_own_q_err["ch1_60_80"].update(q1, e1_abs, dm_s15["BIS_60_80"])
        corr_own_q_err["ch2_60_80"].update(q2, e2_abs, dm_s15["BIS_60_80"])

        derr = e1_abs - e2_abs  # positive => Ch2 has lower error
        both_fin = both_v & np.isfinite(y1) & np.isfinite(y2)
        corr_dq_derr["both_dsqi15"].update(dq, derr, both_fin)
        corr_dq_derr["both_d90"].update(dq, derr, d90 & v1 & v2)
        corr_dq_derr["both_60_80"].update(dq, derr, both_fin & (bis >= 60.0) & (bis < 80.0))
        corr_dq_derr["both_lowsqi"].update(dq, derr, both_fin & lowsqi)
        corr_dq_derr["both_dbis_gt3"].update(dq, derr, both_fin & d_bis_sig)

        auc_dq_win["both_dsqi15_all"].update(dq, ch2_better, both_fin & (e1_abs != e2_abs))
        auc_dq_win["both_dsqi15_derr_gt3"].update(dq, ch2_better, both_fin & (np.abs(derr) >= 3.0))
        auc_dq_win["both_dsqi15_derr_gt5"].update(dq, ch2_better, both_fin & (np.abs(derr) >= 5.0))
        auc_dq_win["both_60_80_derr_gt3"].update(dq, ch2_better, both_fin & (bis >= 60.0) & (bis < 80.0) & (np.abs(derr) >= 3.0))
        auc_dq_win["both_lowsqi_derr_gt3"].update(dq, ch2_better, both_fin & lowsqi & (np.abs(derr) >= 3.0))
        auc_dq_win["both_d90_derr_gt3"].update(dq, ch2_better, d90 & v1 & v2 & (np.abs(derr) >= 3.0))

        # Epoch wins
        ctx_ew = {
            "D90_ALL": d90 & np.isfinite(e1_abs) & np.isfinite(e2_abs),
            "DSQI15_ALL": ds15 & np.isfinite(e1_abs) & np.isfinite(e2_abs),
            "OwnBothValid_DSQI15": both_fin,
            "DSQI15_BIS_60_80": dm_s15["BIS_60_80"] & np.isfinite(e1_abs) & np.isfinite(e2_abs),
            "OwnBothValid_60_80": both_fin & (bis >= 60.0) & (bis < 80.0),
        }
        for ctx_n, mw in ctx_ew.items():
            epoch_wins[ctx_n]["e1_lt_e2"].update(e1_abs < e2_abs, mw)
            epoch_wins[ctx_n]["e2_lt_e1"].update(e2_abs < e1_abs, mw)
            epoch_wins[ctx_n]["e1_sig_better_gt1"].update((e2_abs - e1_abs) > 1.0, mw)
            epoch_wins[ctx_n]["e2_sig_better_gt1"].update((e1_abs - e2_abs) > 1.0, mw)
            epoch_wins[ctx_n]["tie_le1"].update(np.abs(e1_abs - e2_abs) <= 1.0, mw)

        print(f"Batch {b_idx+1:02d}/{n_batches} done (cases {s_i+1}-{e_i}, epochs={total_epochs:,})", flush=True)

    # ------------------------------------------------------------------
    # Patient-level win rates from exact per-case MAE accumulators
    # ------------------------------------------------------------------
    def _case_mae_map(acc: ExactStatAccum) -> Dict[int, float]:
        return {int(cid): v[0] / v[1] for cid, v in acc.case_sums.items() if v[1] > 0}

    patient_wins: Dict[str, Any] = {}
    patient_case_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for sl_n, sl_src in (
        ("D90_ALL", fixed_acc["D90_ALL"]),
        ("DSQI15_ALL", fixed_acc["DSQI15_ALL"]),
        ("OwnBothValid_DSQI15", fixed_acc["OwnBothValid_DSQI15"]),
        ("DSQI15_BIS_60_80", depth_acc_s15["BIS_60_80"]),
    ):
        m1_map = _case_mae_map(sl_src["E30_EEG1_Iso"])
        m2_map = _case_mae_map(sl_src["E30_EEG2_Iso"])
        common = sorted(set(m1_map) & set(m2_map))
        a1 = np.asarray([m1_map[c] for c in common], dtype=np.float64)
        a2 = np.asarray([m2_map[c] for c in common], dtype=np.float64)
        patient_case_arrays[sl_n] = (a1, a2)
        d_sub = a2 - a1
        # Oracle best channel chosen per patient (diagnostic upper bound if patient montage chosen)
        a_best_case = np.minimum(a1, a2)
        patient_wins[sl_n] = {
            "n_cases": len(common),
            "ch1_mean_case_mae": float(np.mean(a1)) if len(a1) else float("nan"),
            "ch2_mean_case_mae": float(np.mean(a2)) if len(a2) else float("nan"),
            "per_patient_oracle_best_mean_mae": float(np.mean(a_best_case)) if len(a1) else float("nan"),
            "pct_cases_ch1_better": float(100.0 * np.mean(a1 < a2)) if len(a1) else float("nan"),
            "pct_cases_ch2_better": float(100.0 * np.mean(a2 < a1)) if len(a1) else float("nan"),
            "pct_cases_ch1_better_gt1": float(100.0 * np.mean(d_sub > 1.0)) if len(a1) else float("nan"),
            "pct_cases_ch2_better_gt1": float(100.0 * np.mean(d_sub < -1.0)) if len(a1) else float("nan"),
            "pct_cases_ch1_better_gt2": float(100.0 * np.mean(d_sub > 2.0)) if len(a1) else float("nan"),
            "pct_cases_ch2_better_gt2": float(100.0 * np.mean(d_sub < -2.0)) if len(a1) else float("nan"),
            "diff_mae2_minus_mae1_p5": float(np.percentile(d_sub, 5)) if len(a1) else float("nan"),
            "diff_mae2_minus_mae1_p25": float(np.percentile(d_sub, 25)) if len(a1) else float("nan"),
            "diff_mae2_minus_mae1_p50": float(np.percentile(d_sub, 50)) if len(a1) else float("nan"),
            "diff_mae2_minus_mae1_p75": float(np.percentile(d_sub, 75)) if len(a1) else float("nan"),
            "diff_mae2_minus_mae1_p95": float(np.percentile(d_sub, 95)) if len(a1) else float("nan"),
        }

    # Summarize everything cleanly into structured JSON
    results = {
        "metadata": {
            "experiment": "E30-A",
            "split": "train",
            "n_cases": int(len(train_cids)),
            "n_subjects": int(len(train_subs)),
            "total_epochs": int(total_epochs),
            "validation_141_touched": False,
            "blind_300_touched": False,
            "runtime_sec": float(time.time() - t0),
        },
        "fixed_slices": {sl: {mn: acc.summarize() for mn, acc in md.items()} for sl, md in fixed_acc.items()},
        "depth_d90": {st: {mn: acc.summarize() for mn, acc in md.items()} for st, md in depth_acc_d90.items()},
        "depth_dsqi15": {st: {mn: acc.summarize() for mn, acc in md.items()} for st, md in depth_acc_s15.items()},
        "depth_both_valid": {st: {mn: acc.summarize() for mn, acc in md.items()} for st, md in depth_acc_both.items()},
        "own_hold_output": {k: v.summarize() for k, v in hold_single_acc.items()},
        "own_coverage_all_epochs": {k: v.summarize() for k, v in hold_cov_all.items()},
        "own_coverage_dsqi15": {k: v.summarize() for k, v in hold_cov_s15.items()},
        "sqi_margin_sweep_raw": {sl: {str(m): acc.summarize() for m, acc in md.items()} for sl, md in sel_margin_raw_acc.items()},
        "sqi_margin_sweep_hold": {str(m): acc.summarize() for m, acc in sel_margin_hold_acc.items()},
        "sqi_margin_switch_rate_on_both": {str(m): acc.summarize() for m, acc in sel_margin_sw_rate.items()},
        "sqi_margin_ch2_win_rate_when_switched": {str(m): acc.summarize() for m, acc in sel_margin_prec_rate.items()},
        "divergence_d90": {st: {v: acc.summarize() for v, acc in vd.items()} for st, vd in div_d90.items()},
        "divergence_both_valid": {st: {v: acc.summarize() for v, acc in vd.items()} for st, vd in div_both.items()},
        "own_q_vs_err_bins": {
            ctx: {ch: {b: acc.summarize() for b, acc in bd.items()} for ch, bd in chd.items()}
            for ctx, chd in q_bin_acc.items()
        },
        "fsm_state_vs_err": {
            ctx: {ch: {lbl: acc.summarize() for lbl, acc in ld.items()} for ch, ld in chd.items()}
            for ctx, chd in fsm_acc.items()
        },
        "signed_dq_bins": {
            ctx: {
                b[0]: {
                    "ch1": dq_acc_ch1[ctx][b[0]].summarize(),
                    "ch2": dq_acc_ch2[ctx][b[0]].summarize(),
                    "p_ch2_lt_ch1": dq_win_ch2[ctx][b[0]].summarize(),
                    "p_ch2_lt_ch1_when_dbis_ge3": dq_win_ch2_sig[ctx][b[0]].summarize(),
                }
                for b in DQ_BINS
            }
            for ctx in dq_acc_ch1
        },
        "correlations_own_q_vs_abs_err": {k: v.summarize() for k, v in corr_own_q_err.items()},
        "correlations_dq_vs_derr": {k: v.summarize() for k, v in corr_dq_derr.items()},
        "auc_dq_predicts_ch2_lower_err": {k: v.summarize() for k, v in auc_dq_win.items()},
        "epoch_win_rates": {
            ctx: {k: v.summarize() for k, v in kd.items()} for ctx, kd in epoch_wins.items()
        },
        "patient_win_rates": patient_wins,
    }
    json_path = OUT_DIR / "e30a_audit_results.json"
    save_json_clean(json_path, results)
    print(f"Saved JSON: {json_path}", flush=True)

    # ------------------------------------------------------------------
    # Generate high-DPI diagnostic charts
    # ------------------------------------------------------------------
    setup_mpl()
    _plot_depth_mae_bias(results, FIG_DIR / "fig1_e30a_depth_mae_and_bias.png")
    _plot_divergence_and_spectral(results, FIG_DIR / "fig2_e30a_divergence_and_spectral_offset.png")
    _plot_sqi_error_and_arbitration(results, patient_case_arrays, FIG_DIR / "fig3_e30a_sqi_error_and_arbitration.png")
    print(f"E30-A Audit completed in {time.time() - t0:.1f}s", flush=True)


def _plot_depth_mae_bias(res: Dict[str, Any], out_path: Path) -> None:
    strata = list(DEPTH_STRATA)
    labels = ["全部", "0-20\n深麻", "20-40\nBSR=0", "20-40\nBSR>0", "40-60\n维持", "60-80\n浅麻", "80-100\n清醒"]
    models = [
        ("E30_EEG1_Iso", "E30 EEG1 同构独立", "#1f77b4"),
        ("E30_EEG2_Iso", "E30 EEG2 同构独立", "#d62728"),
        ("Ref_E28_Ch1", "参考 E28 Ch1 (偶联BSR)", "#17becf"),
        ("Ref_Legacy_E28_Ch2", "历史 Ch2 (含直流补偿)", "#ff7f0e"),
    ]
    x = np.arange(len(strata))
    w = 0.20

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.8), sharex=True)
    for j, (mk, mlabel, col) in enumerate(models):
        maes = [res["depth_d90"][st][mk]["mae"] for st in strata]
        biases = [res["depth_d90"][st][mk]["bias"] for st in strata]
        off = (j - 1.5) * w
        b1 = axes[0].bar(x + off, maes, width=w, color=col, alpha=0.88, label=mlabel)
        axes[1].bar(x + off, biases, width=w, color=col, alpha=0.88, label=mlabel)
        if mk in ("E30_EEG1_Iso", "E30_EEG2_Iso"):
            for rect, val in zip(b1, maes):
                axes[0].text(rect.get_x() + rect.get_width() / 2.0, val + 0.12, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)

    axes[0].set_ylabel("MAE (BIS 点)", fontsize=10.5)
    axes[0].set_ylim(0.0, 8.2)
    axes[0].set_title("Train 658 高质量参考口径 (DevSQI > 90) 各麻醉深度 MAE 对比", fontsize=12, fontweight="bold", pad=28)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=9, frameon=True)
    axes[1].axhline(0.0, color="#333333", linewidth=1.0)
    axes[1].set_ylabel("系统偏差 Bias = Pred - BIS", fontsize=10.5)
    axes[1].set_ylim(-3.8, 5.8)
    axes[1].set_title("同构参数下 EEG1 与 EEG2 系统偏差比较（零人为 Ch2 偏置修正）", fontsize=11)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_divergence_and_spectral(res: Dict[str, Any], out_path: Path) -> None:
    strata = ["ALL", "BIS_0_20", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80", "BIS_80_100"]
    labels = ["全部", "0-20", "20-40\nBSR=0", "20-40\nBSR>0", "40-60", "60-80", "80-100"]
    x = np.arange(len(strata))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))
    p5 = [res["divergence_both_valid"][st]["dBIS"]["p5"] for st in strata]
    p25 = [res["divergence_both_valid"][st]["dBIS"]["p25"] for st in strata]
    p50 = [res["divergence_both_valid"][st]["dBIS"]["p50"] for st in strata]
    p75 = [res["divergence_both_valid"][st]["dBIS"]["p75"] for st in strata]
    p95 = [res["divergence_both_valid"][st]["dBIS"]["p95"] for st in strata]

    ax1.axhline(0.0, color="#333333", linewidth=1.0)
    for xi, a5, a25, a50, a75, a95 in zip(x, p5, p25, p50, p75, p95):
        ax1.plot([xi, xi], [a5, a95], color="#6baed6", linewidth=2.0)
        ax1.bar(xi, a75 - a25, bottom=a25, width=0.45, color="#2171b5", alpha=0.80)
        ax1.plot([xi - 0.23, xi + 0.23], [a50, a50], color="#ffffff", linewidth=2.0)
        ax1.text(xi, a95 + 0.5, f"{a50:+.2f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylim(-17.5, 14.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("BIS2_iso - BIS1_iso (BIS 点)", fontsize=10)
    ax1.set_title("双通道均有效时 BIS 独立输出差值分位 (P5/P25/P50/P75/P95)", fontsize=11, fontweight="bold")

    feats = [("dC1", "ΔC1 (dB)", "#1f77b4"), ("dC2", "ΔC2 (dB)", "#ff7f0e"), ("dC3", "ΔC3 (dB)", "#2ca02c"), ("dp47", "ΔP47-63Hz (dB)", "#9467bd"), ("dBSR", "ΔBSR (%)", "#d62728")]
    for fk, flabel, col in feats:
        meds = [res["divergence_both_valid"][st][fk]["p50"] for st in strata]
        ax2.plot(x, meds, marker="o", linewidth=2.0, label=flabel, color=col)
    ax2.axhline(0.0, color="#333333", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("物理特征中位差 (EEG2 - EEG1)", fontsize=10)
    ax2.set_title("EEG2 与 EEG1 同构底层特征差值中位数", fontsize=11, fontweight="bold")
    ax2.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_sqi_error_and_arbitration(
    res: Dict[str, Any],
    patient_case_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))

    # Panel A: Own Q bin vs Own MAE
    q_labels = [b[0] for b in Q_BINS]
    qx = np.arange(len(q_labels))
    m1 = [res["own_q_vs_err_bins"]["DSQI15_ALL"]["ch1"][b]["mae"] for b in q_labels]
    m2 = [res["own_q_vs_err_bins"]["DSQI15_ALL"]["ch2"][b]["mae"] for b in q_labels]
    axes[0].plot(qx, m1, marker="o", linewidth=2.0, color="#1f77b4", label="EEG1 (Q1 vs |e1|)")
    axes[0].plot(qx, m2, marker="s", linewidth=2.0, color="#d62728", label="EEG2 (Q2 vs |e2|)")
    axes[0].set_xticks(qx)
    axes[0].set_xticklabels(q_labels, rotation=30, fontsize=8.5)
    axes[0].set_xlabel("单通道独立 SQI 区间", fontsize=9.5)
    axes[0].set_ylabel("MAE (BIS 点)", fontsize=9.5)
    axes[0].set_title("A. 自身 SQI 与自身 BIS 误差关系 (DevSQI≥15)", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.5)

    # Panel B: Signed dQ = Q2 - Q1 vs Ch1/Ch2 MAE and Ch2 win rate
    dq_labels = [b[0] for b in DQ_BINS]
    dx = np.arange(len(dq_labels))
    mae1_dq = [res["signed_dq_bins"]["OwnBothValid_DSQI15"][b]["ch1"]["mae"] for b in dq_labels]
    mae2_dq = [res["signed_dq_bins"]["OwnBothValid_DSQI15"][b]["ch2"]["mae"] for b in dq_labels]
    win2_dq = [res["signed_dq_bins"]["OwnBothValid_DSQI15"][b]["p_ch2_lt_ch1"]["pct"] for b in dq_labels]

    axes[1].plot(dx, mae1_dq, marker="o", linewidth=2.0, color="#1f77b4", label="EEG1 MAE")
    axes[1].plot(dx, mae2_dq, marker="s", linewidth=2.0, color="#d62728", label="EEG2 MAE")
    axes[1].set_xticks(dx)
    axes[1].set_xticklabels(dq_labels, rotation=35, fontsize=8)
    axes[1].set_xlabel("dQ = Q2 - Q1 质量分差区间", fontsize=9.5)
    axes[1].set_ylabel("MAE (BIS 点)", fontsize=9.5)
    axes[1].set_title("B. 双通道均有效时 SQI 差值对误差胜率判断", fontsize=10.5, fontweight="bold")
    ax1b = axes[1].twinx()
    ax1b.plot(dx, win2_dq, marker="^", linestyle="--", linewidth=1.6, color="#2ca02c", label="P(|e2|<|e1|)%")
    ax1b.axhline(50.0, color="#888888", linestyle=":", linewidth=1.0)
    ax1b.set_ylim(25.0, 75.0)
    ax1b.set_ylabel("EEG2 误差更小比例 (%)", color="#2ca02c", fontsize=9)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.8)

    # Panel C: Patient-level distribution of MAE(EEG2) - MAE(EEG1) on DSQI15_ALL (658 patients)
    a1, a2 = patient_case_arrays["DSQI15_ALL"]
    diff_case = a2 - a1
    axes[2].hist(np.clip(diff_case, -10.0, 10.0), bins=41, color="#4c72b0", alpha=0.82, edgecolor="#ffffff")
    axes[2].axvline(0.0, color="#d62728", linestyle="--", linewidth=1.6)
    pw = res["patient_win_rates"]["DSQI15_ALL"]
    axes[2].set_xlabel("单患者 MAE(EEG2_Iso) - MAE(EEG1_Iso)", fontsize=9.5)
    axes[2].set_ylabel("病例数 (Train 658)", fontsize=9.5)
    axes[2].set_title("C. 患者级通道胜负分布 (DevSQI≥15)", fontsize=10.5, fontweight="bold")
    axes[2].text(
        0.04, 0.94,
        f"EEG1更优: {pw['pct_cases_ch1_better']:.1f}%\nEEG2更优: {pw['pct_cases_ch2_better']:.1f}%\n差值中位数: {pw['diff_mae2_minus_mae1_p50']:+.3f}",
        transform=axes[2].transAxes, va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffffff", alpha=0.85, edgecolor="#cccccc"),
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    if "--replot-figs12" in sys.argv:
        setup_mpl()
        _r = json.loads((OUT_DIR / "e30a_audit_results.json").read_text(encoding="utf-8"))
        _plot_depth_mae_bias(_r, FIG_DIR / "fig1_e30a_depth_mae_and_bias.png")
        _plot_divergence_and_spectral(_r, FIG_DIR / "fig2_e30a_divergence_and_spectral_offset.png")
        print("Replotted fig1 & fig2 cleanly.")
    else:
        main()
