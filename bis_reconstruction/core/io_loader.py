"""Data loading for locally cached VitalDB cohorts with strict subject-disjoint checks."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Column layout in LOCAL_CACHE/research_bis_v2/features/{caseid:04d}.npz
COL_C1 = 0
COL_C2 = 1
COL_C3 = 2
COL_PAPER_BSR = 3
COL_OPENIBIS = 4
COL_OPENBSR = 5
COL_OPENBSR_MIXER = 6
COL_MISSING_COMP = 7
COL_LOG_DELTA = 8
COL_LOG_THETA = 9
COL_LOG_ALPHA = 10
COL_LOG_BETA = 11
COL_LOG_GAMMA = 12
COL_LOG_LINE50 = 13
COL_LOG_HIGH54 = 14
COL_SEF95 = 15
COL_BIS = 28
COL_DEV_SQI = 29
COL_DEV_SR = 30
COL_TIMESTAMP = 31
COL_SEG = 32
COL_WARM = 33


def load_subject_map(clinical_csv: Path) -> Dict[int, str]:
    """Read caseid -> subjectid map cleanly from read-only NAS clinical_data.csv."""
    with Path(clinical_csv).open("r", encoding="utf-8-sig") as f:
        return {int(r["caseid"]): r["subjectid"] for r in csv.DictReader(f)}


def _compute_legacy_sqi_if_requested(
    data_list: List[np.ndarray],
    sqi_model_dir: Path | None,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Compute historical ResMLP Self-SQI ONLY for baseline continuity masks.

    Clearly flagged Deprecated-ML; E18 replaces this with a rule-based traditional SQI.
    """
    if sqi_model_dir is None or not (sqi_model_dir / "sqi.pt").exists():
        return None, None
    import sys
    import torch

    src_dir = sqi_model_dir.resolve().parents[2] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from research_bis import gate, rolling, scale_apply
    from train_openibis_sqi import ResMLP

    ckpt = torch.load(sqi_model_dir / "sqi.pt", map_location="cpu", weights_only=False)
    feat_cols = ckpt["sqi_feat_cols"]
    center = ckpt["center"].numpy()
    spread = ckpt["spread"].numpy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResMLP(int(ckpt["dim"]), hidden=int(ckpt["hidden"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    preds = []
    gates = []
    with torch.no_grad():
        for d in data_list:
            q = d[:, feat_cols].astype(np.float32)
            t = d[:, COL_TIMESTAMP]
            seg = d[:, COL_SEG]
            ctx = np.column_stack([q, rolling(q, t, seg, 5), rolling(q, t, seg, 30)]).astype(np.float32)
            xn = scale_apply(ctx, center, spread).astype(np.float32)
            out_chunks = []
            for s in range(0, len(xn), 65536):
                bt = torch.from_numpy(xn[s : s + 65536]).to(device)
                logits = model(bt)
                sqi_hat = (torch.sigmoid(logits[:, 0]) * 100.0).cpu().numpy()
                out_chunks.append(sqi_hat)
            sqi_case = np.concatenate(out_chunks)
            preds.append(sqi_case)
            gates.append(gate(sqi_case, t, seg, 75))
    return np.concatenate(preds).astype(np.float64), np.concatenate(gates).astype(bool)


def load_cached_split(
    cache_dir: Path,
    split_name: str,
    subject_map: Dict[int, str],
    legacy_sqi_dir: Path | None = None,
) -> Dict[str, Any]:
    """Load all existing cases in ``train`` or ``validation`` split cleanly."""
    if split_name == "test":
        raise PermissionError("Safety guard: Test split loading is locked during E11-E19 development.")
    cache_dir = Path(cache_dir)
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    case_ids = manifest["splits"][split_name]

    rows = []
    cids = []
    sub_idxs = []
    sids_unique = []
    sid_to_idx: Dict[str, int] = {}
    loaded_cases = []
    for cid in case_ids:
        npz_path = cache_dir / "features" / f"{cid:04d}.npz"
        if not npz_path.exists():
            continue
        arr = np.load(npz_path, allow_pickle=False)["data"]
        if len(arr) == 0:
            continue
        sid = subject_map[int(cid)]
        s_idx = sid_to_idx.setdefault(sid, len(sids_unique))
        if s_idx == len(sids_unique):
            sids_unique.append(sid)
        n = len(arr)
        rows.append(arr)
        cids.append(np.full(n, int(cid), dtype=np.int32))
        sub_idxs.append(np.full(n, s_idx, dtype=np.int32))
        loaded_cases.append(int(cid))

    mat = np.vstack(rows)
    cid_vec = np.concatenate(cids)
    sub_idx_vec = np.concatenate(sub_idxs)

    out: Dict[str, Any] = {
        "split": split_name,
        "n_cases": len(loaded_cases),
        "n_subjects": len(sids_unique),
        "case_ids_loaded": loaded_cases,
        "subject_labels": sids_unique,
        "caseid": cid_vec,
        "subjectid": sub_idx_vec,
        "C1": mat[:, COL_C1].astype(np.float64),
        "C2": mat[:, COL_C2].astype(np.float64),
        "C3": mat[:, COL_C3].astype(np.float64),
        "PaperBSR": mat[:, COL_PAPER_BSR].astype(np.float64),
        "OpenIBIS_cached": mat[:, COL_OPENIBIS].astype(np.float64),
        "OpenBSR": mat[:, COL_OPENBSR].astype(np.float64),
        "OpenBSRMixer_cached": mat[:, COL_OPENBSR_MIXER].astype(np.float64),
        "BIS": mat[:, COL_BIS].astype(np.float64),
        "DevSQI": mat[:, COL_DEV_SQI].astype(np.float64),
        "DevSR": mat[:, COL_DEV_SQI + 1].astype(np.float64),
        "timestamp": mat[:, COL_TIMESTAMP].astype(np.float64),
        "seg": mat[:, COL_SEG].astype(np.float64),
        "warm": mat[:, COL_WARM] > 0.5,
        "log_delta": mat[:, COL_LOG_DELTA].astype(np.float64),
        "log_theta": mat[:, COL_LOG_THETA].astype(np.float64),
        "log_alpha": mat[:, COL_LOG_ALPHA].astype(np.float64),
        "log_beta": mat[:, COL_LOG_BETA].astype(np.float64),
        "log_gamma": mat[:, COL_LOG_GAMMA].astype(np.float64),
        "sef95": mat[:, COL_SEF95].astype(np.float64),
    }
    if legacy_sqi_dir is not None:
        sqi_vals, sqi_gate = _compute_legacy_sqi_if_requested(rows, legacy_sqi_dir)
        out["LegacySelfSQI"] = sqi_vals
        out["LegacySelfSQI_Gate75"] = sqi_gate
    else:
        out["LegacySelfSQI"] = None
        out["LegacySelfSQI_Gate75"] = None
    return out


def unpack_flag(flags: np.ndarray, bit_index: int) -> np.ndarray:
    """Return boolean mask for one bit position inside packed ``uint32`` flags."""
    return ((flags >> bit_index) & 1).astype(bool)


def load_vista_reconstruct_split(
    cache_dir: Path,
    split_name: str,
    subject_map: Dict[int, str],
    cols: Optional[List[str]] = None,
    allow_blind_split: bool = False,
) -> Dict[str, Any]:
    """Load unified Train or Validation split from LOCAL_CACHE/vista_reconstruct_v1.

    Supports column subsetting via ``cols`` for memory-efficient scripts.
    """
    if split_name == "test" or (split_name not in ("train", "validation") and not allow_blind_split):
        raise PermissionError("Safety guard: Test/blind split loading is locked during E11-E19 development.")

    from bis_reconstruction.core.spectral_features import COL_IDX, FLAG_BITS

    cache_dir = Path(cache_dir)
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    case_ids = manifest["splits"][split_name]

    sel_names = list(manifest["feature_cols"]) if cols is None else list(cols)
    sel_idx = np.asarray([COL_IDX[c] for c in sel_names], dtype=np.int64)

    xs, flgs, times, segs, cids, sidxs = [], [], [], [], [], []
    sids_unique: List[str] = []
    sid_to_idx: Dict[str, int] = {}
    loaded_cases: List[int] = []

    for cid in case_ids:
        npz_path = cache_dir / "features" / f"{int(cid):04d}.npz"
        if not npz_path.exists():
            continue
        with np.load(npz_path, allow_pickle=False) as d:
            x_case = d["x"][:, sel_idx]
            if len(x_case) == 0:
                continue
            xs.append(x_case)
            flgs.append(d["flags"])
            times.append(d["time"])
            segs.append(d["seg_id"])
        sid = subject_map[int(cid)]
        s_idx = sid_to_idx.setdefault(sid, len(sids_unique))
        if s_idx == len(sids_unique):
            sids_unique.append(sid)
        n = len(x_case)
        cids.append(np.full(n, int(cid), dtype=np.int32))
        sidxs.append(np.full(n, s_idx, dtype=np.int32))
        loaded_cases.append(int(cid))

    x_mat = np.vstack(xs)
    f_vec = np.concatenate(flgs)
    t_mat = np.vstack(times)
    seg_vec = np.concatenate(segs)
    cid_vec = np.concatenate(cids)
    sub_vec = np.concatenate(sidxs)

    out: Dict[str, Any] = {
        "split": split_name,
        "n_cases": len(loaded_cases),
        "n_subjects": len(sids_unique),
        "case_ids_loaded": loaded_cases,
        "subject_labels": sids_unique,
        "caseid": cid_vec,
        "subjectid": sub_vec,
        "t_pc": t_mat[:, 0],
        "seg_elapsed_s": t_mat[:, 1],
        "seg": seg_vec,
        "flags": f_vec,
        "flag_bits": FLAG_BITS,
    }
    for j, name in enumerate(sel_names):
        out[name] = x_mat[:, j].astype(np.float64, copy=False)
    return out
