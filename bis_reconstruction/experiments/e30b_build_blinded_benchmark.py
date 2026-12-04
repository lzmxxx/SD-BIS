"""E30-B Step 1: Build blinded 128 Hz single-channel EEG benchmark (Train 658 only).

Strictly obeys E30 / AGENTS.md constraints:
- Uses ONLY Train 658 subjects (`Validation 141` and `Blind 300` never accessed).
- Reads original 128 Hz EEG1/EEG2 waveforms from read-only NAS `.vital` files.
- Reuses candidate timestamps `(caseid, seg, t_pc_s)` from E29-A2 WITHOUT reading
  any previous labels (`blind_raw_class`) or commercial BIS/SQI scores.
- Adds stratified physical EEG-only candidates across `EEG1` and `EEG2` targeting
  all 9 physical classes Q1..Q9, checks strict non-overlapping windows, saves raw
  `[-15s, +25s]` 128 Hz snippets locally to `LOCAL_CACHE/e30b_blinded_128hz.npz`,
  computes a transparent non-circular 128 Hz morphological physical reference, and
  exports blinded dual-reviewer sheets + empty human annotation CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VITALDB_WHEEL = ROOT / "vendor" / "vitaldb-wheel"
if VITALDB_WHEEL.exists() and str(VITALDB_WHEEL) not in sys.path:
    sys.path.insert(0, str(VITALDB_WHEEL))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import vitaldb  # noqa: E402

from bis_reconstruction.core.eval_helpers import setup_mpl
from bis_reconstruction.core.ingest_timebase import stitch_dual_eeg_segments
from bis_reconstruction.core.spectral_features import COL_IDX


NAS_VITAL_DIR = Path(
    r"\\192.168.1.103\204\VitalDB数据集\vitaldb-1.0.0\vitaldb-a-high-fidelity-multi-parameter-vital-signs-database-in-surgical-patients-1.0.0\vital_files"
)
CACHE_DIR_DEFAULT = Path("LOCAL_CACHE/vista_reconstruct_v1")
E29A2_CATALOG_DEFAULT = Path("bis_reconstruction/reports/e29a2/e29a2_blinded_waveform_catalog.csv")
OUT_NPZ_DEFAULT = Path("LOCAL_CACHE/e30b_blinded_128hz.npz")
PACK_DIR_DEFAULT = Path("bis_reconstruction/reports/e30/e30b_blinded_pack")

FS_HZ = 128.0
PRE_S = 15.0
POST_S = 25.0
N_PRE = int(round(PRE_S * FS_HZ))    # 1920
N_POST = int(round(POST_S * FS_HZ))  # 3200
N_WIN = N_PRE + N_POST               # 5120 (40.0 s)

PHYSICAL_CLASSES = [
    ("Q1", "正常连续EEG"),
    ("Q2", "生理性爆发抑制BSR"),
    ("Q3", "电极脱落/断线"),
    ("Q4", "ADC饱和/平线/冻结"),
    ("Q5", "周期性尖峰/脉冲干扰"),
    ("Q6", "电刀及高频/强工频干扰"),
    ("Q7", "低频漂移和运动伪迹"),
    ("Q8", "额肌肌电污染"),
    ("Q9", "干扰消失后的恢复阶段"),
    ("Uncertain", "边界/混合待定"),
]


def _load_train_caseids(cache_dir: Path) -> List[int]:
    manifest_path = cache_dir / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    splits = m.get("splits", {})
    train_ids = [int(x) for x in splits["train"]]
    val_set = set(int(x) for x in splits.get("validation", []))
    blind_set = set(int(x) for x in splits.get("blind", []))
    assert not (set(train_ids) & val_set), "Split integrity failure: train intersects validation!"
    assert not (set(train_ids) & blind_set), "Split integrity failure: train intersects blind!"
    return train_ids


def _load_e29a2_coords(catalog_path: Path, train_set: set[int]) -> List[Dict[str, Any]]:
    """Read ONLY (caseid, seg, t_pc_s) coordinates from E29-A2; never read old labels."""
    coords: List[Dict[str, Any]] = []
    if not catalog_path.exists():
        return coords
    with open(catalog_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            cid = int(row["caseid"])
            if cid not in train_set:
                continue
            coords.append(
                {
                    "caseid": cid,
                    "seg": int(row["seg"]),
                    "t_pc_s": float(row["t_pc_s"]),
                    # Deterministic balanced split across E29-A2 reuse so both channels appear,
                    # leaning Ch1 since original E29-A2 triggers came predominantly from Ch1.
                    "eval_ch": "ch1" if (idx % 4 != 3) else "ch2",
                    "source_pool": "e29a2_reused_coord",
                    "sampling_bucket": "E29A2_COORD_ONLY",
                }
            )
    return coords


def _bucket_candidates_for_case(
    cid: int,
    npz_path: Path,
    rng: np.random.Generator,
) -> Dict[str, List[Dict[str, Any]]]:
    """Scan ONE Train case `.npz` strictly using physical single-channel EEG metrics."""
    z = np.load(npz_path)
    x = z["x"]
    t_pc = z["time"][:, 0]
    seg_el = z["time"][:, 1]
    seg_id = z["seg_id"]

    # Determine segment max elapsed time per seg_id so [-15s, +25s] fits inside segment
    seg_max_el: Dict[int, float] = {}
    for sid in np.unique(seg_id):
        mask_s = seg_id == sid
        seg_max_el[int(sid)] = float(np.max(seg_el[mask_s]))
    max_el_arr = np.array([seg_max_el[int(sid)] for sid in seg_id], dtype=np.float64)

    # Require enough context before (-15s, noting epoch ends at seg_elapsed_s >= 4.75s)
    # and after (+25s -> end of window fits inside contiguous segment)
    geom_ok = (seg_el >= 18.0) & ((max_el_arr - seg_el) >= 26.0)

    out: Dict[str, List[Dict[str, Any]]] = {
        "B_Q1_Calm": [],
        "B_Q1_ShallowEdge": [],
        "B_Q2_LowAmpSlow_BSR": [],
        "B_Q3_OpenLead": [],
        "B_Q4_SatFreeze": [],
        "B_Q5_SpikyPulse": [],
        "B_Q6_HF_Line": [],
        "B_Q7_DriftMotion": [],
        "B_Q8_EMG_Frontal": [],
        "B_Q9_Recovery": [],
    }

    for ch in ("ch1", "ch2"):
        std = x[:, COL_IDX[f"std_2s_{ch}"]]
        ptp = x[:, COL_IDX[f"ptp_2s_{ch}"]]
        dc = x[:, COL_IDX[f"raw_dc_abs_{ch}"]]
        ad = x[:, COL_IDX[f"absdiff_p99_{ch}"]]
        rep = x[:, COL_IDX[f"repeat_frac_{ch}"]]
        kurt = x[:, COL_IDX[f"kurtosis_{ch}"]]
        hf = x[:, COL_IDX[f"hf_47_63_frac_{ch}"]]
        line = x[:, COL_IDX[f"line50_60_frac_{ch}"]]
        lf = x[:, COL_IDX[f"lf_05_3_frac_{ch}"]]
        se = x[:, COL_IDX[f"spec_ent_05_47_{ch}"]]
        p3047 = x[:, COL_IDX[f"pow_30_47_db_{ch}"]]

        finite_all = (
            geom_ok
            & np.isfinite(std)
            & np.isfinite(ptp)
            & np.isfinite(ad)
            & np.isfinite(hf)
            & np.isfinite(line)
            & np.isfinite(lf)
        )

        # Pure EEG physical masks (zero DevSQI / BIS / DevSR / cross-channel features!)
        masks: Dict[str, np.ndarray] = {
            "B_Q1_Calm": (
                finite_all
                & (std >= 5.0) & (std <= 36.0)
                & (ptp <= 130.0) & (ad <= 14.0)
                & (hf < 0.04) & (line < 0.03) & (lf >= 0.45) & (rep < 0.02) & (dc < 1500.0)
            ),
            "B_Q1_ShallowEdge": (
                finite_all
                & (std >= 6.0) & (std <= 55.0)
                & (se >= 0.65)
                & (hf < 0.08) & (line < 0.05)
                & (ad >= 11.0) & (ad <= 34.0)
                & (ptp >= 35.0) & (ptp <= 185.0)
                & (rep < 0.02) & (dc < 1500.0)
            ),
            "B_Q2_LowAmpSlow_BSR": (
                finite_all
                & (std >= 0.9) & (std <= 11.0)
                & (lf >= 0.65) & (se <= 0.65)
                & (hf < 0.08) & (line < 0.06) & (rep < 0.15)
            ),
            "B_Q3_OpenLead": (
                finite_all
                & (((std < 1.8) & (lf < 0.35)) | (std < 0.55) | (ptp >= 900.0))
            ),
            "B_Q4_SatFreeze": (
                finite_all
                & ((rep >= 0.15) | (ptp >= 450.0) | (dc >= 3000.0))
            ),
            "B_Q5_SpikyPulse": (
                finite_all
                & (
                    ((ad >= 26.0) & (line < 0.12) & (hf < 0.15))
                    | ((kurt >= 12.0) & (ptp >= 80.0) & (line < 0.12) & (hf < 0.15))
                )
            ),
            "B_Q6_HF_Line": (
                finite_all
                & ((line >= 0.12) | (hf >= 0.18))
            ),
            "B_Q7_DriftMotion": (
                finite_all
                & (
                    ((lf >= 0.85) & (ptp >= 150.0) & (ad < 26.0))
                    | ((std >= 48.0) & (ptp >= 220.0) & (hf < 0.12) & (line < 0.08))
                )
            ),
            "B_Q8_EMG_Frontal": (
                finite_all
                & (hf >= 0.055) & (hf < 0.18)
                & (line < 0.08)
                & (std >= 6.0) & (std <= 45.0)
                & np.isfinite(p3047) & (p3047 >= -4.0)
            ),
        }

        # B_Q9_Recovery: same-channel artifact in [-14s, -1s] (28..2 epochs prior) followed by clean [+4s, +20s]
        T = len(std)
        bad_raw = finite_all & (
            (ad >= 28.0) | (ptp >= 210.0) | (hf >= 0.14) | (line >= 0.10) | (std < 1.5) | (rep >= 0.15)
        )
        clean_raw = finite_all & (
            (std >= 4.0) & (std <= 40.0)
            & (ad < 18.0) & (ptp < 140.0) & (hf < 0.06) & (line < 0.04) & (rep < 0.03)
        )
        rec_mask = np.zeros(T, dtype=bool)
        if T > 75:
            # Vectorized prefix sums for exact sliding windows without segment boundaries crossed
            bad_cs = np.concatenate([[0], np.cumsum(bad_raw.astype(np.int32))])
            cln_cs = np.concatenate([[0], np.cumsum(clean_raw.astype(np.int32))])
            idx_arr = np.arange(30, T - 42)
            same_seg_span = seg_id[idx_arr - 28] == seg_id[idx_arr + 40]
            pre_bad_cnt = bad_cs[idx_arr - 1] - bad_cs[idx_arr - 28]      # [-14s, -1s]
            post_cln_cnt = cln_cs[idx_arr + 41] - cln_cs[idx_arr + 8]      # [+4s, +20.5s]
            at_recovery = (pre_bad_cnt >= 3) & (post_cln_cnt >= 30) & clean_raw[idx_arr + 4] & same_seg_span
            rec_mask[idx_arr[at_recovery]] = True
        masks["B_Q9_Recovery"] = rec_mask

        for bname, bmask in masks.items():
            idxs = np.flatnonzero(bmask)
            if len(idxs) == 0:
                continue
            # Pick at most 1 random epoch per channel per bucket per case (diverse subjects)
            pick = int(rng.choice(idxs))
            out[bname].append(
                {
                    "caseid": cid,
                    "seg": int(seg_id[pick]),
                    "t_pc_s": float(t_pc[pick]),
                    "eval_ch": ch,
                    "source_pool": "e30b_train_stratified",
                    "sampling_bucket": bname,
                    "_is_ultra_low_bsr": bool(bname == "B_Q2_LowAmpSlow_BSR" and std[pick] <= 4.5),
                }
            )
    return out


def sample_train_candidates(
    cache_dir: Path,
    e29a2_catalog: Path,
    seed: int = 20261115,
) -> List[Dict[str, Any]]:
    train_ids = _load_train_caseids(cache_dir)
    train_set = set(train_ids)
    rng = np.random.default_rng(seed)

    reused = _load_e29a2_coords(e29a2_catalog, train_set)
    print(f"[Sampling] Loaded {len(reused)} Train coordinates from E29-A2 (blinded; old labels ignored).")

    bucket_quotas: Dict[str, Tuple[int, int]] = {
        "B_Q1_Calm": (20, 20),
        "B_Q1_ShallowEdge": (25, 25),
        "B_Q2_LowAmpSlow_BSR": (23, 22),
        "B_Q3_OpenLead": (20, 20),
        "B_Q4_SatFreeze": (18, 17),
        "B_Q5_SpikyPulse": (20, 20),
        "B_Q6_HF_Line": (20, 20),
        "B_Q7_DriftMotion": (18, 17),
        "B_Q8_EMG_Frontal": (18, 17),
        "B_Q9_Recovery": (20, 20),
    }

    all_by_bucket: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        b: {"ch1": [], "ch2": []} for b in bucket_quotas
    }

    feat_dir = cache_dir / "features"
    shuffled_ids = list(train_ids)
    rng.shuffle(shuffled_ids)
    for cid in shuffled_ids:
        npz_path = feat_dir / f"{cid:04d}.npz"
        if not npz_path.exists():
            continue
        case_hits = _bucket_candidates_for_case(cid, npz_path, rng)
        for bname, items in case_hits.items():
            for it in items:
                all_by_bucket[bname][it["eval_ch"]].append(it)

    selected: List[Dict[str, Any]] = list(reused)
    taken_coords: List[Tuple[int, int, float]] = [(c["caseid"], c["seg"], c["t_pc_s"]) for c in reused]

    def _far_enough(cid: int, seg: int, t_s: float) -> bool:
        for tc, ts, tt in taken_coords:
            if tc == cid and ts == seg and abs(tt - t_s) < 45.0:
                return False
        return True

    for bname, (q1, q2) in bucket_quotas.items():
        for ch, quota in (("ch1", q1), ("ch2", q2)):
            pool = list(all_by_bucket[bname][ch])
            rng.shuffle(pool)
            # For B_Q2_LowAmpSlow_BSR, prioritize ~half ultra-low amplitude (<=4.5 uV) first
            if bname == "B_Q2_LowAmpSlow_BSR":
                ultra = [x for x in pool if x.get("_is_ultra_low_bsr")]
                rest = [x for x in pool if not x.get("_is_ultra_low_bsr")]
                pool = ultra[: quota // 2 + 4] + rest + ultra[quota // 2 + 4 :]
            cnt = 0
            for item in pool:
                if cnt >= quota:
                    break
                if _far_enough(item["caseid"], item["seg"], item["t_pc_s"]):
                    item.pop("_is_ultra_low_bsr", None)
                    selected.append(item)
                    taken_coords.append((item["caseid"], item["seg"], item["t_pc_s"]))
                    cnt += 1
            print(f"[Sampling] {bname:22s} {ch}: pool={len(all_by_bucket[bname][ch]):4d}, selected={cnt}/{quota}")

    print(f"[Sampling] Total candidate segments before NAS 128Hz extraction: {len(selected)}")
    return selected


def _extract_case_snippets(args: Tuple[int, List[Dict[str, Any]], Path]) -> List[Dict[str, Any]]:
    """Open one read-only `.vital` on NAS and slice [-15s, +25s] 128 Hz dual waveforms."""
    cid, items, vital_dir = args
    vpath = vital_dir / f"{cid:04d}.vital"
    if not vpath.exists():
        return []
    try:
        vf = vitaldb.VitalFile(str(vpath), track_names=["BIS/EEG1_WAV", "BIS/EEG2_WAV"])
    except Exception:
        return []
    trk_e1 = vf.trks.get("BIS/EEG1_WAV")
    trk_e2 = vf.trks.get("BIS/EEG2_WAV")
    if trk_e1 is None or trk_e2 is None:
        return []
    segs, _ = stitch_dual_eeg_segments(trk_e1, trk_e2, float(vf.dtstart), fs=FS_HZ)
    seg_map = {int(s.seg_id): s for s in segs}

    extracted: List[Dict[str, Any]] = []
    for it in items:
        s_obj = seg_map.get(int(it["seg"]))
        if s_obj is None or s_obj.n_epochs == 0:
            continue
        e_idx = int(np.argmin(np.abs(s_obj.t_pc - float(it["t_pc_s"]))))
        if abs(float(s_obj.t_pc[e_idx]) - float(it["t_pc_s"])) > 1.25:
            continue
        sample_end = 607 + e_idx * 64
        i0 = sample_end - N_PRE
        i1 = sample_end + N_POST
        if i0 < 0 or i1 > len(s_obj.eeg1):
            continue
        w1 = np.asarray(s_obj.eeg1[i0:i1], dtype=np.float32)
        w2 = np.asarray(s_obj.eeg2[i0:i1], dtype=np.float32)
        if not (np.all(np.isfinite(w1)) and np.all(np.isfinite(w2))):
            continue
        ev_ch = it["eval_ch"]
        rec = dict(it)
        rec["t_pc_s"] = float(s_obj.t_pc[e_idx])
        rec["eeg_eval"] = w1 if ev_ch == "ch1" else w2
        rec["eeg_other"] = w2 if ev_ch == "ch1" else w1
        extracted.append(rec)
    return extracted


def _welch_bands(sig: np.ndarray, fs: float = FS_HZ) -> Dict[str, float]:
    """Compute transparent spectral band fractions & narrowband 50/60 Hz SNR directly from 128 Hz array."""
    x = np.asarray(sig, dtype=np.float64) - np.median(sig)
    nperseg = min(len(x), 256)
    freqs, psd = signal.welch(x, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 0.5

    def bp(f0: float, f1: float) -> float:
        m = (freqs >= f0) & (freqs <= f1)
        if not np.any(m):
            return 0.0
        return float(np.sum(psd[m]) * df)

    p_tot = max(bp(0.5, 63.5), 1e-12)
    p_slow = bp(0.5, 3.0)
    p_delta = bp(0.5, 4.0)
    p_1_8 = bp(1.0, 8.0)
    p_05_20 = bp(0.5, 20.0)
    p_8_20 = bp(8.0, 20.0)
    p_20_45 = bp(20.0, 45.0)
    p_45_63 = bp(45.0, 63.5)
    p50 = bp(48.5, 51.5)
    p60 = bp(58.5, 61.5)
    p_line = p50 + p60

    m_20_45 = (freqs >= 20.0) & (freqs <= 45.0)
    mean_psd_20_45_db = float(10.0 * np.log10(max(float(np.mean(psd[m_20_45])) if np.any(m_20_45) else 1e-12, 1e-12)))

    # Narrowband line spike vs neighbor baseline (42-47 & 53-57 Hz)
    m_bg = ((freqs >= 42.0) & (freqs <= 47.0)) | ((freqs >= 53.0) & (freqs <= 57.0))
    bg_density = max(float(np.median(psd[m_bg])) if np.any(m_bg) else 1e-12, 1e-12)
    peak_50 = float(np.max(psd[(freqs >= 49.0) & (freqs <= 51.0)])) if np.any((freqs >= 49.0) & (freqs <= 51.0)) else 1e-12
    peak_60 = float(np.max(psd[(freqs >= 59.0) & (freqs <= 61.0)])) if np.any((freqs >= 59.0) & (freqs <= 61.0)) else 1e-12
    line_snr_db = float(10.0 * np.log10(max(peak_50, peak_60) / bg_density))

    # Spectral flatness in 1..45 Hz (geom_mean / arith_mean -> white noise approaches 1.0, 1/f EEG << 0.25)
    m_sf = (freqs >= 1.0) & (freqs <= 45.0)
    sf_vals = np.maximum(psd[m_sf], 1e-12)
    spec_flat = float(np.exp(np.mean(np.log(sf_vals))) / max(float(np.mean(sf_vals)), 1e-12))

    # Sub-0.5 Hz power relative to EEG (slow drift proxy)
    p_sub = bp(0.1, 0.5)
    return {
        "p_tot": p_tot,
        "lf_05_3_frac": p_slow / p_tot,
        "sub05_to_eeg_ratio": p_sub / max(bp(0.5, 30.0), 1e-12),
        "hf_45_63_frac": p_45_63 / p_tot,
        "line_frac": p_line / p_tot,
        "line_snr_db": line_snr_db,
        "emg_20_45_frac": p_20_45 / p_tot,
        "emg_to_05_20_ratio": p_20_45 / max(p_05_20, 1e-12),
        "emg_to_8_20_ratio": p_20_45 / max(p_8_20, 1e-12),
        "emg_20_63_frac": (p_20_45 + p_45_63) / p_tot,
        "mean_psd_20_45_db": mean_psd_20_45_db,
        "cortical_1_8_vs_20_45": p_1_8 / max(p_20_45, 1e-12),
        "spectral_flatness_1_45": spec_flat,
        "delta_frac": p_delta / p_tot,
    }


def _count_narrow_spikes(x: np.ndarray, fs: float = FS_HZ) -> Dict[str, Any]:
    """Detect discrete sharp impulse/spike events distinct from smooth 200-500 ms blinks."""
    # High-pass > 6 Hz isolates sharp edges / impulses while suppressing slow waves and eye blinks
    sos = signal.butter(4, 6.0, btype="highpass", fs=fs, output="sos")
    hp = signal.sosfiltfilt(sos, x.astype(np.float64) - np.median(x))
    dhp = np.diff(hp)
    mad = float(np.median(np.abs(hp - np.median(hp))))
    sigma_hp = max(1.4826 * mad, 1.0)
    dmad = float(np.median(np.abs(dhp - np.median(dhp))))
    sigma_dhp = max(1.4826 * dmad, 0.8)

    abs_hp = np.abs(hp)
    # Require genuinely sharp needle excursion relative to background HP variance
    amp_thr = max(35.0, 7.5 * sigma_hp)
    peaks, props = signal.find_peaks(abs_hp, height=amp_thr, distance=int(0.25 * fs))
    # Filter to sharp bursts/impulses where half-height width is < 100 ms (13 samples) or slope > 18 uV/sample
    narrow_peaks: List[int] = []
    for p in peaks:
        lo = max(0, p - 10)
        hi = min(len(hp), p + 10)
        max_slope = float(np.max(np.abs(np.diff(x[lo:hi])))) if hi - lo >= 2 else 0.0
        half_h = 0.5 * abs_hp[p]
        above_half = int(np.sum(abs_hp[max(0, p - 15) : min(len(abs_hp), p + 15)] >= half_h))
        if max_slope >= max(16.0, 9.0 * sigma_dhp) and above_half <= 14:
            narrow_peaks.append(int(p))
    peak_amps = [float(abs_hp[p]) for p in narrow_peaks]
    return {
        "n_spikes": len(narrow_peaks),
        "max_spike_hp_uv": max(peak_amps) if peak_amps else 0.0,
        "sigma_hp_uv": sigma_hp,
        "sigma_dhp_uv": sigma_dhp,
        "spike_positions": narrow_peaks,
    }


def _bsr_envelope_stats(x: np.ndarray, fs: float = FS_HZ) -> Dict[str, float]:
    """Measure alternating cortical bursts and isoelectric/low-voltage suppression intervals."""
    sos = signal.butter(4, [0.5, 30.0], btype="bandpass", fs=fs, output="sos")
    bp = signal.sosfiltfilt(sos, x.astype(np.float64) - np.median(x))
    win = int(round(0.5 * fs))  # 0.5 s RMS envelope
    sq = bp * bp
    kernel = np.ones(win, dtype=np.float64) / win
    env_rms = np.sqrt(np.maximum(np.convolve(sq, kernel, mode="same"), 0.0))
    sup_5 = float(np.mean(env_rms < 5.0))
    sup_45 = float(np.mean(env_rms < 4.5))
    sup_35 = float(np.mean(env_rms < 3.5))
    # Contiguous quiet suppression intervals (>= 1.0 s below 4.5 uV -> avoids half-cycle slow-wave zero crossings)
    is_low = env_rms < 4.5
    max_run = 0
    cur = 0
    total_sustained = 0
    min_run = int(round(1.0 * fs))
    for b in is_low:
        if b:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            if cur >= min_run:
                total_sustained += cur
            cur = 0
    if cur >= min_run:
        total_sustained += cur
    sustained_sup_frac = float(total_sustained) / max(len(env_rms), 1)
    burst_p95 = float(np.percentile(env_rms, 95.0))
    env_med = float(np.median(env_rms))
    return {
        "sup_frac_5uv": sup_5,
        "sup_frac_45uv": sup_45,
        "sup_frac_35uv": sup_35,
        "sustained_sup_frac": sustained_sup_frac,
        "max_sup_run_s": float(max_run) / fs,
        "burst_p95_uv": burst_p95,
        "env_med_uv": env_med,
    }


def _window_physical_summary(w: np.ndarray, fs: float = FS_HZ) -> Dict[str, Any]:
    w64 = np.asarray(w, dtype=np.float64)
    w_det = w64 - np.median(w64)
    std_w = float(np.std(w_det))
    ptp_w = float(np.ptp(w64))
    abs_max = float(np.max(np.abs(w64)))
    diffs = np.abs(np.diff(w64))
    zero_diff_frac = float(np.mean(diffs < 1e-3)) if len(diffs) else 0.0
    p05, p995 = float(np.percentile(w64, 0.5)), float(np.percentile(w64, 99.5))
    near_max = float(np.mean(np.abs(w64 - np.max(w64)) < 0.25)) if ptp_w > 1.0 else 0.0
    near_min = float(np.mean(np.abs(w64 - np.min(w64)) < 0.25)) if ptp_w > 1.0 else 0.0
    rail_frac = near_max + near_min
    p99_diff = float(np.percentile(diffs, 99.0)) if len(diffs) else 0.0
    # Slow baseline excursion (1s median filter peak-to-peak & max 2s DC step)
    k_med = int(fs) | 1
    med_trend = signal.medfilt(w64, kernel_size=k_med)
    drift_ptp = float(np.ptp(med_trend))
    step_samps = int(2.0 * fs)
    dc_step = float(np.max(np.abs(med_trend[step_samps:] - med_trend[:-step_samps]))) if len(med_trend) > step_samps else 0.0
    spec = _welch_bands(w64, fs=fs)
    return {
        "std": std_w,
        "ptp": ptp_w,
        "abs_max": abs_max,
        "zero_diff_frac": zero_diff_frac,
        "rail_frac": rail_frac,
        "p99_diff": p99_diff,
        "drift_ptp": drift_ptp,
        "dc_step": dc_step,
        "p05_p995_span": p995 - p05,
        **spec,
    }


def classify_raw_128hz_morphological_ref(eeg_40s: np.ndarray, fs: float = FS_HZ) -> Dict[str, Any]:
    """Non-circular 128 Hz morphological reference classifier for Q1..Q9 | Uncertain.

    Inspects ONLY raw 128 Hz samples of the single channel (`[-15s, +25s]`), zero
    cross-channel access and zero reuse of E29-B/E30 SQI formulas.
    """
    x = np.asarray(eeg_40s, dtype=np.float64)
    # pre_win: full [-15s, -1s] so edge saturation transients like [-15,-12]s are captured
    t0_w = x[N_PRE - int(2.5 * fs) : N_PRE + int(0.5 * fs)]
    loc_w = x[N_PRE - int(5.0 * fs) : N_PRE + int(3.0 * fs)]
    pre_w = x[0 : N_PRE - int(1.0 * fs)]
    post_w = x[N_PRE + int(3.0 * fs) : N_PRE + int(22.0 * fs)]
    bsr_w = x[N_PRE - int(15.0 * fs) : N_PRE + int(15.0 * fs)]

    s_t0 = _window_physical_summary(t0_w, fs=fs)
    s_loc = _window_physical_summary(loc_w, fs=fs)
    s_pre = _window_physical_summary(pre_w, fs=fs)
    s_post = _window_physical_summary(post_w, fs=fs)
    sp_loc = _count_narrow_spikes(x[N_PRE - int(8.0 * fs) : N_PRE + int(8.0 * fs)], fs=fs)
    sp_t0 = _count_narrow_spikes(x[N_PRE - int(3.0 * fs) : N_PRE + int(3.0 * fs)], fs=fs)
    sp_post = _count_narrow_spikes(post_w, fs=fs)
    bsr_st = _bsr_envelope_stats(bsr_w, fs=fs)

    # Check longest identical-sample freeze run near t0
    d_t0 = np.abs(np.diff(t0_w)) < 1e-4
    max_run = 0
    cur = 0
    for b in d_t0:
        if b:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0

    def _is_hf_or_strong_line(ws: Dict[str, Any]) -> bool:
        return bool(
            (ws["line_frac"] >= 0.12)
            or (ws["line_frac"] >= 0.05 and ws["line_snr_db"] >= 14.0)
            or (ws["hf_45_63_frac"] >= 0.20)
        )

    def _window_is_artifact(ws: Dict[str, Any], n_sp: int) -> Tuple[bool, str]:
        if ws["abs_max"] >= 1200.0 or ws["ptp"] >= 600.0 or ws["zero_diff_frac"] >= 0.35:
            return True, "freeze_sat"
        if ws["std"] < 1.8 and (ws["cortical_1_8_vs_20_45"] < 1.8 or ws["spectral_flatness_1_45"] > 0.30):
            return True, "open_lead"
        if _is_hf_or_strong_line(ws):
            return True, "hf_line"
        if n_sp >= 2:
            return True, "spikes"
        if ws["drift_ptp"] >= 160.0 or ws["dc_step"] >= 85.0 or ws["ptp"] >= 240.0:
            return True, "drift"
        if ws["emg_20_63_frac"] >= 0.24 and (ws["emg_to_05_20_ratio"] >= 0.25 or ws["mean_psd_20_45_db"] >= -8.0):
            return True, "emg"
        return False, "clean"

    post_is_clean = (
        (2.5 <= s_post["std"] <= 48.0)
        and (s_post["zero_diff_frac"] < 0.08)
        and (s_post["abs_max"] < 1200.0)
        and (s_post["line_frac"] < 0.08)
        and (s_post["hf_45_63_frac"] < 0.12)
        and (s_post["drift_ptp"] < 155.0)
        and (s_post["dc_step"] < 75.0)
        and (s_post["ptp"] < 210.0)
        and (sp_post["n_spikes"] == 0)
    )
    sp_pre = _count_narrow_spikes(pre_w, fs=fs)
    pre_had_art, pre_reason = _window_is_artifact(s_pre, sp_pre["n_spikes"])

    label = "Uncertain"
    conf = "medium"
    reason = ""

    # 1. Q4: ADC saturation / flatline / freeze (at t0/loc)
    if (
        s_t0["zero_diff_frac"] >= 0.35
        or max_run >= 48
        or s_t0["std"] < 0.20
        or s_t0["abs_max"] >= 2500.0
        or s_loc["rail_frac"] >= 0.12
        or s_t0["ptp"] >= 600.0
    ):
        label = "Q4"
        conf = "high"
        reason = f"zd={s_t0['zero_diff_frac']:.2f},run={max_run},std={s_t0['std']:.1f},ptp={s_t0['ptp']:.0f}"

    # 2. Q3: Electrode disconnect / open-lead noise (tiny RMS without cortical 1/f structure, or tiny 60Hz hum open-lead)
    elif (
        s_t0["std"] < 1.8
        and (
            s_t0["cortical_1_8_vs_20_45"] < 2.2
            or s_t0["spectral_flatness_1_45"] > 0.28
            or s_t0["line_frac"] >= 0.35
        )
    ) or (
        s_loc["std"] < 1.5 and s_loc["spectral_flatness_1_45"] > 0.30
    ):
        label = "Q3"
        conf = "high" if s_t0["std"] < 1.4 else "medium"
        reason = f"open_std={s_t0['std']:.2f},flat={s_t0['spectral_flatness_1_45']:.2f},line={s_t0['line_frac']:.2f}"

    # 3. Q9: Recovery phase after pre-t0 artifact stops and post-window cleanly stabilizes
    elif pre_had_art and post_is_clean and (s_t0["zero_diff_frac"] < 0.10) and (sp_post["n_spikes"] == 0):
        t0_still_severe = (
            _is_hf_or_strong_line(s_t0)
            or (s_t0["abs_max"] >= 1200.0)
            or (s_t0["drift_ptp"] >= 180.0)
            or (sp_t0["n_spikes"] >= 3)
        )
        if not t0_still_severe:
            label = "Q9"
            conf = "high" if (sp_t0["n_spikes"] <= 1 and s_t0["std"] >= 3.0) else "medium"
            reason = f"pre={pre_reason}->post(std={s_post['std']:.1f})"

    if label == "Uncertain":
        # 4. Q6: Electrocautery / HF / genuine strong 50/60 Hz line interference (never tiny -25dB bleed!)
        if _is_hf_or_strong_line(s_t0) or _is_hf_or_strong_line(s_loc):
            label = "Q6"
            conf = "high" if (s_t0["line_frac"] >= 0.20 or s_t0["hf_45_63_frac"] >= 0.24) else "medium"
            reason = f"line={s_t0['line_frac']:.2f},snr={s_t0['line_snr_db']:.0f}dB,hf={s_t0['hf_45_63_frac']:.2f}"

        # 5. Q5: Periodic or clustered narrow spikes PRESENT around t0 (not distant 16s edges only)
        elif sp_t0["n_spikes"] >= 2 or (sp_t0["n_spikes"] >= 1 and sp_loc["n_spikes"] >= 3 and s_t0["p99_diff"] >= 16.0):
            label = "Q5"
            conf = "high" if sp_t0["n_spikes"] >= 3 else "medium"
            reason = f"sp6s={sp_t0['n_spikes']},sp16s={sp_loc['n_spikes']},maxhp={sp_loc['max_spike_hp_uv']:.0f}"

        # 6. Q7: Severe low-frequency baseline drift / DC step / motion artifact
        elif (
            s_t0["drift_ptp"] >= 150.0
            or s_loc["drift_ptp"] >= 190.0
            or s_loc["dc_step"] >= 85.0
            or s_t0["ptp"] >= 240.0
        ):
            label = "Q7"
            conf = "high" if (s_loc["drift_ptp"] >= 210.0 or s_loc["dc_step"] >= 100.0 or s_t0["ptp"] >= 280.0) else "medium"
            reason = f"drift={s_loc['drift_ptp']:.0f},step={s_loc['dc_step']:.0f},ptp={s_t0['ptp']:.0f}"

        # 7. Q8: Frontal EMG contamination (elevated broadband 20-45 Hz myogenic energy, not narrowband line)
        elif (
            (s_t0["emg_20_63_frac"] >= 0.24 and s_t0["emg_to_8_20_ratio"] >= 0.45 and s_t0["emg_to_05_20_ratio"] >= 0.22)
            or (s_t0["mean_psd_20_45_db"] >= -6.0 and s_t0["emg_to_8_20_ratio"] >= 0.55)
            or (s_loc["emg_20_63_frac"] >= 0.26 and s_t0["hf_45_63_frac"] >= 0.05)
        ) and s_t0["line_frac"] < 0.12:
            label = "Q8"
            conf = "high" if (s_t0["emg_20_63_frac"] >= 0.35 or s_t0["mean_psd_20_45_db"] >= -2.0) else "medium"
            reason = f"emg={s_t0['emg_20_63_frac']:.2f},p20_45={s_t0['mean_psd_20_45_db']:.1f}dB,hf={s_t0['hf_45_63_frac']:.2f}"

        # 8. Q2: Physiological Burst Suppression (sustained >=1.0s flat suppression intervals + 1/f cortical bursts,
        # OR persistent low-voltage cortical 1/f suppression without pre-artifact freeze/spike settling)
        elif (
            (bsr_st["sustained_sup_frac"] >= 0.18 and bsr_st["burst_p95_uv"] >= 6.5 and s_loc["cortical_1_8_vs_20_45"] >= 3.0 and pre_reason != "freeze_sat")
            or (bsr_st["sustained_sup_frac"] >= 0.45 and s_t0["std"] <= 6.5 and s_t0["lf_05_3_frac"] >= 0.40 and s_t0["cortical_1_8_vs_20_45"] >= 2.5 and s_t0["spectral_flatness_1_45"] <= 0.26 and pre_reason != "freeze_sat")
            or (0.9 <= s_t0["std"] <= 4.5 and s_t0["lf_05_3_frac"] >= 0.55 and s_t0["cortical_1_8_vs_20_45"] >= 2.5 and pre_reason != "freeze_sat")
        ):
            label = "Q2"
            conf = "high" if (bsr_st["sustained_sup_frac"] >= 0.25 and s_t0["cortical_1_8_vs_20_45"] >= 4.0) else "medium"
            reason = f"sust={bsr_st['sustained_sup_frac']:.2f},run={bsr_st['max_sup_run_s']:.1f}s,std={s_t0['std']:.1f}"

        # 9. Q1: Normal continuous physiological EEG (including normal eye blinks / beta shallow EEG)
        elif (
            (3.5 <= s_t0["std"] <= 55.0)
            and (s_t0["ptp"] <= 200.0)
            and (s_loc["drift_ptp"] < 145.0)
            and (s_t0["line_frac"] < 0.08)
            and (s_t0["hf_45_63_frac"] < 0.08)
            and (s_t0["emg_20_63_frac"] < 0.23)
            and (sp_t0["n_spikes"] == 0)
            and (s_t0["zero_diff_frac"] < 0.05)
        ):
            label = "Q1"
            conf = "high" if (5.0 <= s_t0["std"] <= 42.0 and s_t0["ptp"] <= 165.0 and sp_loc["n_spikes"] == 0) else "medium"
            reason = f"clean(std={s_t0['std']:.1f},ptp={s_t0['ptp']:.0f},hf={s_t0['hf_45_63_frac']:.3f})"
        else:
            label = "Uncertain"
            conf = "borderline"
            reason = (
                f"mix(std={s_t0['std']:.1f},ptp={s_t0['ptp']:.0f},hf={s_t0['hf_45_63_frac']:.2f},"
                f"ln={s_t0['line_frac']:.2f},emg={s_t0['emg_20_63_frac']:.2f},sp={sp_t0['n_spikes']},su={bsr_st['sustained_sup_frac']:.2f})"
            )

    return {
        "morph_ref_label": label,
        "morph_confidence": conf,
        "morph_reason": reason,
        "t0_std_uv": s_t0["std"],
        "t0_ptp_uv": s_t0["ptp"],
        "t0_line_frac": s_t0["line_frac"],
        "t0_line_snr_db": s_t0["line_snr_db"],
        "t0_hf_frac": s_t0["hf_45_63_frac"],
        "t0_emg_frac": s_t0["emg_20_63_frac"],
        "t0_lf_frac": s_t0["lf_05_3_frac"],
        "loc_drift_ptp_uv": s_loc["drift_ptp"],
        "loc_dc_step_uv": s_loc["dc_step"],
        "n_spikes_6s": sp_t0["n_spikes"],
        "n_spikes_16s": sp_loc["n_spikes"],
        "sup_frac_5uv": bsr_st["sup_frac_5uv"],
        "spectral_flatness": s_t0["spectral_flatness_1_45"],
        "zero_diff_frac": s_t0["zero_diff_frac"],
    }


def _plot_contact_sheet(
    records: List[Dict[str, Any]],
    out_path: Path,
    title_text: str,
    show_morph_tag: bool = False,
) -> None:
    """Render up to 8 blinded waveforms per high-res PNG sheet: raw 40s + [-3,+3]s zoom + 0.5-64Hz PSD."""
    setup_mpl()
    n = len(records)
    fig, axes = plt.subplots(n, 3, figsize=(15.5, max(2.2 * n, 3.0)), gridspec_kw={"width_ratios": [2.2, 1.5, 1.1]})
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    t_all = np.linspace(-PRE_S, POST_S, N_WIN, endpoint=False)
    z0, z1 = N_PRE - int(3 * FS_HZ), N_PRE + int(3 * FS_HZ)
    t_zoom = np.linspace(-3.0, 3.0, z1 - z0, endpoint=False)

    for row_i, rec in enumerate(records):
        x = np.asarray(rec["eeg_eval"], dtype=np.float64)
        x_med = float(np.median(x))
        x_rel = x - x_med

        # Robust y-clip limit so one huge spike still shows background context when appropriate
        p_lo, p_hi = np.percentile(x_rel, [0.3, 99.7])
        span = max(p_hi - p_lo, 20.0)
        ylim = max(min(max(abs(p_lo), abs(p_hi)) * 1.18, 400.0), 25.0)
        if np.max(np.abs(x_rel)) > 450.0:
            ylim = min(np.max(np.abs(x_rel)) * 1.1, 1500.0)

        ax0, ax1, ax2 = axes[row_i]
        bid = rec["blind_id"]
        short_reason = rec["morph_reason"][:32]
        tag = f"  [{rec['morph_ref_label']}|{short_reason}]" if show_morph_tag else ""

        # Panel 1: full [-15, +25] s trace
        ax0.plot(t_all, x_rel, lw=0.65, color="#1f4e79")
        ax0.axvspan(-2.0, 0.0, color="#ffe8a1", alpha=0.55)
        ax0.axvline(0.0, color="#c0392b", lw=1.0, ls="--")
        ax0.set_xlim(-PRE_S, POST_S)
        ax0.set_ylim(-ylim, ylim)
        ax0.set_title(
            f"{bid} | std={rec['t0_std_uv']:.1f} ptp={rec['t0_ptp_uv']:.0f}{tag}",
            loc="left",
            fontsize=8.0,
            fontweight="bold",
        )
        ax0.set_ylabel("uV (med-0)", fontsize=7.5)
        ax0.grid(alpha=0.25, lw=0.5)
        if row_i == n - 1:
            ax0.set_xlabel("Time relative to trigger t0 (s)", fontsize=8)

        # Panel 2: zoomed [-3, +3] s morphology
        xz = x_rel[z0:z1]
        ylim_z = max(min(float(np.max(np.abs(xz))) * 1.15, 600.0), 18.0)
        ax1.plot(t_zoom, xz, lw=0.85, color="#0d3b66")
        ax1.axvspan(-2.0, 0.0, color="#ffe8a1", alpha=0.55)
        ax1.axvline(0.0, color="#c0392b", lw=1.0, ls="--")
        ax1.set_xlim(-3.0, 3.0)
        ax1.set_ylim(-ylim_z, ylim_z)
        ax1.set_title(
            f"Zoom [-3,+3]s | dc_med={x_med:.0f}uV, sp6s={rec['n_spikes_6s']}, sup5={rec['sup_frac_5uv']:.2f}",
            loc="left",
            fontsize=8.0,
        )
        ax1.grid(alpha=0.25, lw=0.5)
        if row_i == n - 1:
            ax1.set_xlabel("Local Time (s)", fontsize=8)

        # Panel 3: Welch PSD ([-2.5, +0.5] s in blue vs [+3, +22] s post in gray)
        t0_seg = x[N_PRE - int(2.5 * FS_HZ) : N_PRE + int(0.5 * FS_HZ)]
        post_seg = x[N_PRE + int(3.0 * FS_HZ) : N_PRE + int(22.0 * FS_HZ)]
        f0, p0 = signal.welch(t0_seg - np.median(t0_seg), fs=FS_HZ, window="hann", nperseg=min(len(t0_seg), 256), noverlap=128)
        fp, pp = signal.welch(post_seg - np.median(post_seg), fs=FS_HZ, window="hann", nperseg=min(len(post_seg), 256), noverlap=128)
        m0 = f0 >= 0.5
        mp = fp >= 0.5
        ax2.plot(f0[m0], 10.0 * np.log10(np.maximum(p0[m0], 1e-8)), lw=1.0, color="#b83b5e", label="t0 [-2.5,+0.5]s")
        ax2.plot(fp[mp], 10.0 * np.log10(np.maximum(pp[mp], 1e-8)), lw=0.8, color="#555555", alpha=0.75, label="post [+3,+22]s")
        ax2.axvline(50.0, color="#d97706", lw=0.6, ls=":")
        ax2.axvline(60.0, color="#d97706", lw=0.6, ls=":")
        ax2.set_xlim(0.5, 64.0)
        ax2.set_ylim(-50.0, 45.0)
        ax2.set_title(
            f"PSD | LF={rec['t0_lf_frac']:.2f} Line={rec['t0_line_frac']:.2f} HF={rec['t0_hf_frac']:.2f}",
            loc="left",
            fontsize=8.0,
        )
        ax2.grid(alpha=0.25, lw=0.5)
        if row_i == 0:
            ax2.legend(fontsize=6.5, loc="upper right", framealpha=0.7)
        if row_i == n - 1:
            ax2.set_xlabel("Frequency (Hz)", fontsize=8)

    fig.suptitle(title_text, fontsize=11, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def build_benchmark(
    cache_dir: Path,
    vital_dir: Path,
    e29a2_catalog: Path,
    out_npz: Path,
    pack_dir: Path,
    seed: int = 20261115,
    max_workers: int = 6,
    reclassify_only: bool = False,
) -> None:
    if reclassify_only and out_npz.exists():
        print(f"[Reclassify] Loading cached 128 Hz waveforms from {out_npz} ...")
        z = np.load(out_npz, allow_pickle=False)
        n_total = len(z["blind_id"])
        blind_ordered = []
        for i in range(n_total):
            rec: Dict[str, Any] = {
                "blind_id": str(z["blind_id"][i]),
                "caseid": int(z["caseid"][i]),
                "seg": int(z["seg"][i]),
                "t_pc_s": float(z["t_pc_s"][i]),
                "eval_ch": str(z["eval_ch"][i]),
                "source_pool": str(z["source_pool"][i]),
                "sampling_bucket": str(z["sampling_bucket"][i]),
                "eeg_eval": z["eeg_eval"][i],
                "eeg_other": z["eeg_other"][i],
                "contact_sheet_png": f"sheets/sheet_{i // 8 + 1:03d}.png",
            }
            ref = classify_raw_128hz_morphological_ref(rec["eeg_eval"], fs=FS_HZ)
            rec.update(ref)
            blind_ordered.append(rec)
    else:
        if not vital_dir.exists():
            raise FileNotFoundError(f"Read-only NAS vital directory unavailable: {vital_dir}")

        candidates = sample_train_candidates(cache_dir, e29a2_catalog, seed=seed)
        by_case: Dict[int, List[Dict[str, Any]]] = {}
        for c in candidates:
            by_case.setdefault(int(c["caseid"]), []).append(c)

        print(f"[Extract] Fetching 128 Hz [-15s, +25s] windows across {len(by_case)} Train cases from NAS...")
        extracted: List[Dict[str, Any]] = []
        done_cases = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_extract_case_snippets, (cid, items, vital_dir)) for cid, items in by_case.items()]
            for fut in as_completed(futs):
                res = fut.result()
                extracted.extend(res)
                done_cases += 1
                if done_cases % 60 == 0 or done_cases == len(by_case):
                    print(f"[Extract] {done_cases}/{len(by_case)} cases done, valid snippets={len(extracted)}")

        if not extracted:
            raise RuntimeError("Zero raw 128 Hz snippets extracted!")

        # Compute independent non-circular 128 Hz morphological reference for every snippet
        print("[MorphRef] Computing independent non-circular 128 Hz physical reference...")
        for rec in extracted:
            ref = classify_raw_128hz_morphological_ref(rec["eeg_eval"], fs=FS_HZ)
            rec.update(ref)

        # Sort deterministically by (caseid, seg, t_pc_s, eval_ch), then assign shuffled blind IDs
        extracted.sort(key=lambda r: (int(r["caseid"]), int(r["seg"]), float(r["t_pc_s"]), str(r["eval_ch"])))
        n_total = len(extracted)
        perm = np.random.default_rng(seed + 101).permutation(n_total)
        blind_ordered = []
        for idx_b, orig_i in enumerate(perm):
            rec = extracted[int(orig_i)]
            rec["blind_id"] = f"B{idx_b + 1:03d}"
            blind_ordered.append(rec)
        blind_ordered.sort(key=lambda r: r["blind_id"])

    # Summarize class distribution
    counts: Dict[str, int] = {}
    ch_counts = {"ch1": 0, "ch2": 0}
    for r in blind_ordered:
        counts[r["morph_ref_label"]] = counts.get(r["morph_ref_label"], 0) + 1
        ch_counts[r["eval_ch"]] = ch_counts.get(r["eval_ch"], 0) + 1
    print(f"[MorphRef] N={n_total}, channels={ch_counts}, classes={counts}")

    # 1) Save LOCAL_CACHE/e30b_blinded_128hz.npz
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    eeg_eval_arr = np.stack([r["eeg_eval"] for r in blind_ordered], axis=0).astype(np.float32)
    eeg_other_arr = np.stack([r["eeg_other"] for r in blind_ordered], axis=0).astype(np.float32)
    np.savez_compressed(
        out_npz,
        blind_id=np.array([r["blind_id"] for r in blind_ordered]),
        caseid=np.array([int(r["caseid"]) for r in blind_ordered], dtype=np.int32),
        seg=np.array([int(r["seg"]) for r in blind_ordered], dtype=np.int32),
        t_pc_s=np.array([float(r["t_pc_s"]) for r in blind_ordered], dtype=np.float64),
        eval_ch=np.array([r["eval_ch"] for r in blind_ordered]),
        source_pool=np.array([r["source_pool"] for r in blind_ordered]),
        sampling_bucket=np.array([r["sampling_bucket"] for r in blind_ordered]),
        morph_ref_label=np.array([r["morph_ref_label"] for r in blind_ordered]),
        morph_confidence=np.array([r["morph_confidence"] for r in blind_ordered]),
        eeg_eval=eeg_eval_arr,
        eeg_other=eeg_other_arr,
    )
    print(f"[Cache] Saved raw 128 Hz benchmark to {out_npz} ({eeg_eval_arr.shape})")

    # 2) Generate Blinded Contact Sheets (8 segments per sheet -> completely blind)
    pack_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir = pack_dir / "sheets"
    per_sheet = 8
    if not reclassify_only:
        for s_idx in range(0, n_total, per_sheet):
            chunk = blind_ordered[s_idx : s_idx + per_sheet]
            sheet_name = f"sheet_{s_idx // per_sheet + 1:03d}.png"
            for r in chunk:
                r["contact_sheet_png"] = f"sheets/{sheet_name}"
            _plot_contact_sheet(
                chunk,
                sheets_dir / sheet_name,
                f"E30-B Blinded Single-Channel 128 Hz Waveform Sheet ({chunk[0]['blind_id']}..{chunk[-1]['blind_id']})",
                show_morph_tag=False,
            )

    # 3) Generate Stratified Morph Preview Sheets (for internal visual audit ONLY — NEVER shown as ground truth to human reviewers)
    preview_dir = pack_dir / "morph_preview"
    rng_p = np.random.default_rng(seed + 777)
    for cls_code, cls_cn in PHYSICAL_CLASSES:
        sub = [r for r in blind_ordered if r["morph_ref_label"] == cls_code]
        if not sub:
            continue
        rng_p.shuffle(sub)
        sample_sub = sub[:8]
        _plot_contact_sheet(
            sample_sub,
            preview_dir / f"preview_{cls_code}.png",
            f"Internal Morphology Audit Preview: {cls_code} {cls_cn} (n_sample={len(sample_sub)} / total={len(sub)})",
            show_morph_tag=True,
        )

    # 4) Write blinded_review_catalog.csv (EMPTY human columns — ZERO fabricated labels!)
    blind_csv = pack_dir / "blinded_review_catalog.csv"
    with open(blind_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "blind_id",
                "fs_hz",
                "window_s",
                "contact_sheet_png",
                "reviewer_a_label",
                "reviewer_a_notes",
                "reviewer_b_label",
                "reviewer_b_notes",
                "adjudicated_label",
            ]
        )
        for r in blind_ordered:
            w.writerow(
                [
                    r["blind_id"],
                    int(FS_HZ),
                    int(PRE_S + POST_S),
                    r["contact_sheet_png"],
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )

    # 5) Write sealed unblinded_source_key.csv (mapping + morph reference, ZERO BIS/DevSQI/preds)
    key_csv = pack_dir / "unblinded_source_key.csv"
    with open(key_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "blind_id",
                "caseid",
                "seg",
                "t_pc_s",
                "eval_ch",
                "source_pool",
                "sampling_bucket",
                "morph_ref_label",
                "morph_confidence",
                "morph_reason",
                "t0_std_uv",
                "t0_ptp_uv",
                "t0_line_frac",
                "t0_line_snr_db",
                "t0_hf_frac",
                "t0_emg_frac",
                "t0_lf_frac",
                "loc_drift_ptp_uv",
                "loc_dc_step_uv",
                "n_spikes_6s",
                "n_spikes_16s",
                "sup_frac_5uv",
                "spectral_flatness",
                "zero_diff_frac",
            ]
        )
        for r in blind_ordered:
            w.writerow(
                [
                    r["blind_id"],
                    r["caseid"],
                    r["seg"],
                    f"{r['t_pc_s']:.3f}",
                    r["eval_ch"],
                    r["source_pool"],
                    r["sampling_bucket"],
                    r["morph_ref_label"],
                    r["morph_confidence"],
                    r["morph_reason"],
                    f"{r['t0_std_uv']:.3f}",
                    f"{r['t0_ptp_uv']:.3f}",
                    f"{r['t0_line_frac']:.4f}",
                    f"{r['t0_line_snr_db']:.2f}",
                    f"{r['t0_hf_frac']:.4f}",
                    f"{r['t0_emg_frac']:.4f}",
                    f"{r['t0_lf_frac']:.4f}",
                    f"{r['loc_drift_ptp_uv']:.2f}",
                    f"{r['loc_dc_step_uv']:.2f}",
                    r["n_spikes_6s"],
                    r["n_spikes_16s"],
                    f"{r['sup_frac_5uv']:.3f}",
                    f"{r['spectral_flatness']:.3f}",
                    f"{r['zero_diff_frac']:.4f}",
                ]
            )

    # 6) Write self-contained HTML instruction & contact-sheet navigator for blinded dual review
    n_sheets = (n_total + per_sheet - 1) // per_sheet
    sheet_links = "\n".join(
        f'<li><a href="sheets/sheet_{i:03d}.png" target="_blank">Sheet {i:03d} (B{(i-1)*per_sheet+1:03d}..B{min(i*per_sheet, n_total):03d})</a></li>'
        for i in range(1, n_sheets + 1)
    )
    class_rows = "\n".join(
        f"<tr><td><b>{c}</b></td><td>{desc}</td></tr>" for c, desc in PHYSICAL_CLASSES
    )
    html_text = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>E30-B 盲审双人波形标注手册 (N={n_total})</title>
<style>
body{{font-family:'Microsoft YaHei',sans-serif;max-width:1100px;margin:24px auto;line-height:1.55;color:#222}}
table{{border-collapse:collapse;width:100%;margin:14px 0}}
th,td{{border:1px solid #ccc;padding:6px 10px;text-align:left}}
th{{background:#f0f4f8}}
.grid{{column-count:3;column-gap:18px}}
</style></head>
<body>
<h1>E30-B 独立 SQI 物理波形盲审双人标注包（N = {n_total} 片段）</h1>
<p><b>盲法规则</b>：所有图形与表格均严格隐去病例号、通道来源（EEG1/EEG2）、商业 BIS / DevSQI 及所有算法输出，仅展示单通道 128 Hz 原始波形（<code>[-15s, +25s]</code>，黄色高亮为评价窗口 <code>[-2s, 0s]</code>，红虚线为 <code>t0=0</code>）、<code>[-3s, +3s]</code> 局部放大和 <code>0.5–64 Hz</code> Welch 功率谱。</p>
<p>请两位评审员各自独立打开下方波形图页，在 <code>blinded_review_catalog.csv</code> 的 <code>reviewer_a_label</code> 与 <code>reviewer_b_label</code> 列填入类别代码（<code>Q1..Q9</code> 或 <code>Uncertain</code>），并在分歧项协商形成 <code>adjudicated_label</code>。</p>
<h2>九类物理信号分类标准 + Uncertain</h2>
<table><tr><th>代码</th><th>物理信号定义与识别要点</th></tr>
{class_rows}
</table>
<h2>盲审波形图页（每页 8 条，共 {n_sheets} 页）</h2>
<ul class="grid">{sheet_links}</ul>
</body></html>"""
    (pack_dir / "blinded_review_viewer.html").write_text(html_text, encoding="utf-8")

    summary = {
        "n_total": n_total,
        "ch_counts": ch_counts,
        "morph_ref_counts": counts,
        "n_sheets": n_sheets,
        "npz_path": str(out_npz),
        "pack_dir": str(pack_dir),
    }
    (pack_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Done] Built blinded review pack in {pack_dir} ({n_sheets} sheets + preview sheets).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build E30-B blinded 128 Hz SQI benchmark (Train 658 only).")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR_DEFAULT)
    parser.add_argument("--vital-dir", type=Path, default=NAS_VITAL_DIR)
    parser.add_argument("--e29a2-catalog", type=Path, default=E29A2_CATALOG_DEFAULT)
    parser.add_argument("--out-npz", type=Path, default=OUT_NPZ_DEFAULT)
    parser.add_argument("--pack-dir", type=Path, default=PACK_DIR_DEFAULT)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--reclassify-only", action="store_true")
    args = parser.parse_args()
    build_benchmark(
        cache_dir=args.cache_dir,
        vital_dir=args.vital_dir,
        e29a2_catalog=args.e29a2_catalog,
        out_npz=args.out_npz,
        pack_dir=args.pack_dir,
        seed=args.seed,
        max_workers=args.workers,
        reclassify_only=args.reclassify_only,
    )


if __name__ == "__main__":
    main()
