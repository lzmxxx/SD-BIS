"""V5 Pre-Submission Outage Duration & Nested BSR Transition Audit (Holdout n=300).

Strictly read-only on locked caches and configs. Zero edits to any frozen module or JSON.
Writes `major_revision_audit_v5.json` containing:
1. Full contiguous NaN outage duration distribution (median, IQR, P95, P99, max,
   per-patient total/max continuous outage) across WARM_ALL, Usable EEG (SQI_ref >= 15),
   and High-SQI false blanking (SQI_ref > 90) for SD-BIS and M3_Gated.
2. Strictly nested & mutually exclusive 6-cell BSR threshold transition tables for
   Awake Clear (n=3,885) and Low-Amp Guard (n=42,793) during genuine burst suppression
   (SR_ref >= 5%) with commercial reference BIS_ref < 40.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if VITALDB_WHEEL.exists() and str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

from bis_reconstruction.core.e29b_decision import CH_STATE_FAILED  # noqa: E402
from bis_reconstruction.core.e32_pipeline import E32Config, infer_e32_from_eeg_dict  # noqa: E402
from bis_reconstruction.paper_bspc.run_major_revision_audits import (  # noqa: E402
    E32_CFG_PATH,
    HO_FEAT_DIR,
    HO_MAN_PATH,
    _load_full_case,
)

PAPER_DIR = ROOT / "bis_reconstruction" / "paper_bspc"
OUT_V5_PATH = PAPER_DIR / "major_revision_audit_v5.json"


def _contiguous_runs(mask: np.ndarray, seg: np.ndarray, dsqi: np.ndarray | None = None) -> List[Tuple[int, float, float]]:
    """Return contiguous True run lengths (in 0.5-s epochs), optionally with SQI_ref composition."""
    out: List[Tuple[int, float, float]] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        while j < n and mask[j] and seg[j] == seg[i]:
            j += 1
        if dsqi is not None:
            sl = dsqi[i:j]
            lt15 = float(np.mean((~np.isfinite(sl)) | (sl < 15.0)))
            gt90 = float(np.mean(np.isfinite(sl) & (sl > 90.0)))
            out.append((j - i, lt15, gt90))
        else:
            out.append((j - i, 0.0, 0.0))
        i = j
    return out


def _empty_trans() -> Dict[str, int]:
    return {
        "total_deep_ref": 0,
        "alt_lt50_to_m6_lt50": 0,
        "alt_lt50_to_m6_50_60": 0,
        "alt_lt50_to_m6_ge60": 0,
        "alt_50_60_to_m6_50_60": 0,
        "alt_50_60_to_m6_ge60": 0,
        "alt_ge60_to_m6_ge60": 0,
        "rev_lt50": 0,
        "rev_lt60": 0,
        "cases_new_ge50": 0,
        "cases_new_ge60": 0,
        "cases_lt50_to_ge60": 0,
        "cases_50_60_to_ge60": 0,
        "cases_union_new": 0,
    }


def _accum_trans(dst: Dict[str, int], v6: np.ndarray, va: np.ndarray) -> None:
    dst["total_deep_ref"] += int(len(v6))
    c_new50_a = (va < 50.0) & (v6 >= 50.0) & (v6 < 60.0)
    c_new50_b = (va < 50.0) & (v6 >= 60.0)
    c_50_60_to_60 = (va >= 50.0) & (va < 60.0) & (v6 >= 60.0)
    dst["alt_lt50_to_m6_lt50"] += int(np.sum((va < 50.0) & (v6 < 50.0)))
    dst["alt_lt50_to_m6_50_60"] += int(np.sum(c_new50_a))
    dst["alt_lt50_to_m6_ge60"] += int(np.sum(c_new50_b))
    dst["alt_50_60_to_m6_50_60"] += int(np.sum((va >= 50.0) & (va < 60.0) & (v6 < 60.0)))
    dst["alt_50_60_to_m6_ge60"] += int(np.sum(c_50_60_to_60))
    dst["alt_ge60_to_m6_ge60"] += int(np.sum((va >= 60.0) & (v6 >= 60.0)))
    dst["rev_lt50"] += int(np.sum((va >= 50.0) & (v6 < 50.0)))
    dst["rev_lt60"] += int(np.sum((va >= 60.0) & (v6 < 60.0)))
    if np.any((va < 50.0) & (v6 >= 50.0)):
        dst["cases_new_ge50"] += 1
    if np.any((va < 60.0) & (v6 >= 60.0)):
        dst["cases_new_ge60"] += 1
    if np.any(c_new50_b):
        dst["cases_lt50_to_ge60"] += 1
    if np.any(c_50_60_to_60):
        dst["cases_50_60_to_ge60"] += 1
    if np.any(((va < 50.0) & (v6 >= 50.0)) | ((va < 60.0) & (v6 >= 60.0))):
        dst["cases_union_new"] += 1


def _v5_worker(cids: List[int]) -> Dict[str, Any]:
    cfg_32 = E32Config.from_json(E32_CFG_PATH)
    cfg_naw = replace(cfg_32, bsr_mixer_cfg=replace(cfg_32.bsr_mixer_cfg, bsr_awake_clear_enabled=False))
    cfg_nla = replace(cfg_32, bsr_mixer_cfg=replace(cfg_32.bsr_mixer_cfg, bsr_low_amp_guard_enabled=False))

    out: Dict[str, Any] = {
        "m6_nan_runs": [],
        "m6_case_nan_ep": [],
        "m6_case_max_ep": [],
        "m6_ds15_runs": [],
        "m6_ds15_case_max_ep": [],
        "m6_d90_runs": [],
        "m6_d90_case_max_ep": [],
        "m3g_nan_runs": [],
        "m3g_case_nan_ep": [],
        "m3g_case_max_ep": [],
        "m3g_d90_runs": [],
        "m3g_d90_case_max_ep": [],
        "aw_trans": _empty_trans(),
        "la_trans": _empty_trans(),
    }

    for cid in cids:
        feats, ev = _load_full_case(HO_FEAT_DIR, cid)
        bis, dsqi, dsr = ev["bis"], ev["dev_sqi"], ev["dev_sr"]
        seg, seg_t = feats["seg"], feats["seg_elapsed_s"]
        warm = (seg_t >= 15.0) & np.isfinite(bis)
        d90 = warm & np.isfinite(dsqi) & (dsqi > 90.0)
        ds15 = warm & np.isfinite(dsqi) & (dsqi >= 15.0)

        o6 = infer_e32_from_eeg_dict(feats, cfg_32)
        y6 = np.asarray(o6["bis_out"], dtype=np.float64)
        ch1 = o6["ch1"]
        y3g = np.where(
            np.asarray(ch1["valid"], dtype=bool) & (np.asarray(ch1["channel_state"], dtype=np.int8) != CH_STATE_FAILED),
            np.asarray(ch1["bis_raw"], dtype=np.float64),
            np.nan,
        )

        m6_nan = warm & (~np.isfinite(y6))
        m3g_nan = warm & (~np.isfinite(y3g))

        r6 = _contiguous_runs(m6_nan, seg, dsqi=dsqi)
        out["m6_nan_runs"].extend(r6)
        out["m6_case_nan_ep"].append(int(np.sum(m6_nan)))
        out["m6_case_max_ep"].append(max((x[0] for x in r6), default=0))

        r6_ds15 = [x[0] for x in _contiguous_runs(ds15 & (~np.isfinite(y6)), seg)]
        out["m6_ds15_runs"].extend(r6_ds15)
        out["m6_ds15_case_max_ep"].append(max(r6_ds15, default=0))

        r6_d90 = [x[0] for x in _contiguous_runs(d90 & (~np.isfinite(y6)), seg)]
        out["m6_d90_runs"].extend(r6_d90)
        out["m6_d90_case_max_ep"].append(max(r6_d90, default=0))

        r3g = [x[0] for x in _contiguous_runs(m3g_nan, seg)]
        out["m3g_nan_runs"].extend(r3g)
        out["m3g_case_nan_ep"].append(int(np.sum(m3g_nan)))
        out["m3g_case_max_ep"].append(max(r3g, default=0))

        r3g_d90 = [x[0] for x in _contiguous_runs(d90 & (~np.isfinite(y3g)), seg)]
        out["m3g_d90_runs"].extend(r3g_d90)
        out["m3g_d90_case_max_ep"].append(max(r3g_d90, default=0))

        sr5 = warm & np.isfinite(y6) & np.isfinite(dsr) & (dsr >= 5.0)
        if np.any(sr5):
            act32 = np.asarray(o6["active_channel"], dtype=np.int8)
            b_m6 = np.where(act32 == 1, o6["ch1"]["bsr_iso"], np.where(act32 == 2, o6["ch2"]["bsr_iso"], np.nan))
            for cfg_alt, key in ((cfg_naw, "aw_trans"), (cfg_nla, "la_trans")):
                oa = infer_e32_from_eeg_dict(feats, cfg_alt)
                ya = np.asarray(oa["bis_out"], dtype=np.float64)
                ba = np.where(act32 == 1, oa["ch1"]["bsr_iso"], np.where(act32 == 2, oa["ch2"]["bsr_iso"], np.nan))
                trig = sr5 & np.isfinite(ya) & np.isfinite(b_m6) & np.isfinite(ba) & ((ba - b_m6) > 0.5)
                lt40 = trig & (bis < 40.0)
                if np.any(lt40):
                    _accum_trans(out[key], y6[lt40], ya[lt40])

    return out


def _summarize_runs(ep_list: List[int], case_max_list: List[int], case_tot_list: List[int] | None = None) -> Dict[str, Any]:
    rs = np.asarray(ep_list, dtype=np.float64) * 0.5
    cm = np.asarray(case_max_list, dtype=np.float64) * 0.5
    out: Dict[str, Any] = {
        "n_runs": int(len(rs)),
        "total_epochs": int(sum(ep_list)),
        "total_hours": float(rs.sum() / 3600.0),
        "run_median_s": float(np.median(rs)),
        "run_iqr_s": [float(np.percentile(rs, 25)), float(np.percentile(rs, 75))],
        "run_p95_s": float(np.percentile(rs, 95)),
        "run_p99_s": float(np.percentile(rs, 99)),
        "run_max_s": float(np.max(rs)),
        "pct_runs_le_5s": float(np.mean(rs <= 5.0) * 100.0),
        "pct_runs_le_30s": float(np.mean(rs <= 30.0) * 100.0),
        "n_runs_ge_60s": int(np.sum(rs >= 60.0)),
        "pct_time_in_runs_ge_60s": float(rs[rs >= 60.0].sum() / rs.sum() * 100.0),
        "n_runs_ge_300s": int(np.sum(rs >= 300.0)),
        "pct_time_in_runs_ge_300s": float(rs[rs >= 300.0].sum() / rs.sum() * 100.0),
        "per_case_max_continuous_median_s": float(np.median(cm)),
        "per_case_max_continuous_iqr_s": [float(np.percentile(cm, 25)), float(np.percentile(cm, 75))],
        "per_case_max_continuous_p95_s": float(np.percentile(cm, 95)),
        "per_case_max_continuous_max_s": float(np.max(cm)),
    }
    if case_tot_list is not None:
        ct = np.asarray(case_tot_list, dtype=np.float64) * 0.5 / 60.0
        out["per_case_total_nan_mean_min"] = float(np.mean(ct))
        out["per_case_total_nan_median_min"] = float(np.median(ct))
        out["per_case_total_nan_iqr_min"] = [float(np.percentile(ct, 25)), float(np.percentile(ct, 75))]
        out["per_case_total_nan_p95_min"] = float(np.percentile(ct, 95))
        out["per_case_total_nan_max_min"] = float(np.max(ct))
    return out


def _finalize_trans(t: Dict[str, int]) -> Dict[str, Any]:
    nested_m6_50 = t["alt_lt50_to_m6_50_60"] + t["alt_lt50_to_m6_ge60"] + t["alt_50_60_to_m6_50_60"] + t["alt_50_60_to_m6_ge60"] + t["alt_ge60_to_m6_ge60"]
    nested_alt_50 = t["alt_50_60_to_m6_50_60"] + t["alt_50_60_to_m6_ge60"] + t["alt_ge60_to_m6_ge60"] + t["rev_lt50"]
    nested_m6_60 = t["alt_lt50_to_m6_ge60"] + t["alt_50_60_to_m6_ge60"] + t["alt_ge60_to_m6_ge60"]
    nested_alt_60 = t["alt_ge60_to_m6_ge60"] + t["rev_lt60"]
    cell_sum = (
        t["alt_lt50_to_m6_lt50"]
        + t["alt_lt50_to_m6_50_60"]
        + t["alt_lt50_to_m6_ge60"]
        + t["alt_50_60_to_m6_50_60"]
        + t["alt_50_60_to_m6_ge60"]
        + t["alt_ge60_to_m6_ge60"]
    )
    assert cell_sum == t["total_deep_ref"] and t["rev_lt50"] == 0 and t["rev_lt60"] == 0
    assert nested_m6_60 <= nested_m6_50
    return {
        **t,
        "nested_m6_ge50": int(nested_m6_50),
        "nested_no_mod_ge50": int(nested_alt_50),
        "nested_m6_ge60": int(nested_m6_60),
        "nested_no_mod_ge60": int(nested_alt_60),
        "newly_crossing_50": int(t["alt_lt50_to_m6_50_60"] + t["alt_lt50_to_m6_ge60"]),
        "newly_crossing_60": int(t["alt_lt50_to_m6_ge60"] + t["alt_50_60_to_m6_ge60"]),
        "union_newly_elevated": int(t["alt_lt50_to_m6_50_60"] + t["alt_lt50_to_m6_ge60"] + t["alt_50_60_to_m6_ge60"]),
    }


def main() -> None:
    t0 = time.time()
    ho_cids = [int(c) for c in json.loads(HO_MAN_PATH.read_text(encoding="utf-8"))["splits"]["e32_holdout"]]
    shards = [ho_cids[i::8] for i in range(8) if ho_cids[i::8]]

    print("[V5 Audit] Running 8-worker Holdout 300 continuous outage & nested BSR transition audit...")
    parts = []
    with ProcessPoolExecutor(max_workers=len(shards)) as ex:
        for res in ex.map(_v5_worker, shards):
            parts.append(res)

    m6_runs_raw: List[Tuple[int, float, float]] = []
    m6_case_nan, m6_case_max, m6_ds15, m6_ds15_max, m6_d90, m6_d90_max = [], [], [], [], [], []
    m3g_runs, m3g_case_nan, m3g_case_max, m3g_d90, m3g_d90_max = [], [], [], [], []
    aw_acc, la_acc = _empty_trans(), _empty_trans()

    for p in parts:
        m6_runs_raw.extend(p["m6_nan_runs"])
        m6_case_nan.extend(p["m6_case_nan_ep"]); m6_case_max.extend(p["m6_case_max_ep"])
        m6_ds15.extend(p["m6_ds15_runs"]); m6_ds15_max.extend(p["m6_ds15_case_max_ep"])
        m6_d90.extend(p["m6_d90_runs"]); m6_d90_max.extend(p["m6_d90_case_max_ep"])
        m3g_runs.extend(p["m3g_nan_runs"])
        m3g_case_nan.extend(p["m3g_case_nan_ep"]); m3g_case_max.extend(p["m3g_case_max_ep"])
        m3g_d90.extend(p["m3g_d90_runs"]); m3g_d90_max.extend(p["m3g_d90_case_max_ep"])
        for k in aw_acc:
            aw_acc[k] += int(p["aw_trans"][k])
            la_acc[k] += int(p["la_trans"][k])

    m6_ep = [x[0] for x in m6_runs_raw]
    m6_all_summary = _summarize_runs(m6_ep, m6_case_max, m6_case_nan)
    long60 = [x for x in m6_runs_raw if x[0] * 0.5 >= 60.0]
    m6_all_summary["ge_60s_time_weighted_sqi_lt15_or_nan_pct"] = float(
        sum(x[0] * x[1] for x in long60) / sum(x[0] for x in long60) * 100.0
    )
    m6_all_summary["ge_60s_time_weighted_sqi_gt90_pct"] = float(
        sum(x[0] * x[2] for x in long60) / sum(x[0] for x in long60) * 100.0
    )

    out = {
        "holdout300_outage_durations": {
            "sd_bis_all_nan": m6_all_summary,
            "sd_bis_usable_sqi_ge15_nan": _summarize_runs(m6_ds15, m6_ds15_max),
            "sd_bis_high_sqi_gt90_false_blank": _summarize_runs(m6_d90, m6_d90_max),
            "m3_gated_all_nan": _summarize_runs(m3g_runs, m3g_case_max, m3g_case_nan),
            "m3_gated_high_sqi_gt90_false_blank": _summarize_runs(m3g_d90, m3g_d90_max),
        },
        "holdout300_bsr_nested_transitions": {
            "awake_clear_bis_ref_lt40": _finalize_trans(aw_acc),
            "low_amp_guard_bis_ref_lt40": _finalize_trans(la_acc),
        },
        "elapsed_sec": float(time.time() - t0),
    }
    OUT_V5_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[V5 Audit] ALL DONE in {out['elapsed_sec']:.1f}s -> {OUT_V5_PATH}")


if __name__ == "__main__":
    main()
