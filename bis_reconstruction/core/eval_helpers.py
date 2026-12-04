"""Shared evaluation & reporting helpers for E13-E20 traditional reconstruction experiments."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .io_loader import load_subject_map, load_vista_reconstruct_split
from .metrics import (
    build_strata_masks,
    compute_basic_metrics,
    compute_coverage_and_max_gap,
    compute_per_case_summary,
    subject_bootstrap_delta,
)

ROOT = Path(__file__).resolve().parents[2]
CACHE_V1_DEFAULT = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1"
CFG_DEFAULT = ROOT / "bis_reconstruction" / "configs" / "e11_config.json"


def setup_mpl() -> None:
    """Configure clean matplotlib defaults supporting Chinese & minus sign cleanly."""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.28
    plt.rcParams["grid.linestyle"] = "--"


def load_train_and_val(
    cols: Optional[List[str]] = None,
    cache_dir: Path = CACHE_V1_DEFAULT,
    cfg_path: Path = CFG_DEFAULT,
) -> Tuple[Dict[str, object], Dict[str, object], Dict[int, str]]:
    """Load strictly subject-disjoint Train (658) & Validation (141) splits cleanly."""
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    smap = load_subject_map(Path(cfg["data"]["nas_clinical_csv"]))
    tr = load_vista_reconstruct_split(cache_dir, "train", smap, cols=cols)
    va = load_vista_reconstruct_split(cache_dir, "validation", smap, cols=cols)
    assert len(set(tr["subject_labels"]) & set(va["subject_labels"])) == 0, "Subject leak!"
    return tr, va, smap


def eval_models_across_strata(
    preds: Dict[str, np.ndarray],
    y_true: np.ndarray,
    bsr_ref: np.ndarray,
    subjectid: np.ndarray,
    base_mask: np.ndarray,
    selected_strata: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, object]]:
    """Compute pooled, per-case, and stratified metrics identically across candidate models."""
    strata = build_strata_masks(y_true, bsr_ref, base_mask)
    if selected_strata is not None:
        keep = set(selected_strata)
        strata = [(name, m) for name, m in strata if name in keep]

    results: Dict[str, Dict[str, object]] = {}
    for model_name, y_pred in preds.items():
        fin = base_mask & np.isfinite(y_pred) & np.isfinite(y_true)
        overall_pool = compute_basic_metrics(y_pred[fin], y_true[fin])
        overall_case = compute_per_case_summary(y_pred, y_true, subjectid, fin)
        overall_case.pop("per_subject_arrays", None)
        strata_res: Dict[str, object] = {}
        for s_name, s_mask in strata:
            sm = s_mask & np.isfinite(y_pred) & np.isfinite(y_true)
            strata_res[s_name] = compute_basic_metrics(y_pred[sm], y_true[sm])
        results[model_name] = {
            "n_finite": int(np.sum(fin)),
            "pooled_all": overall_pool,
            "per_subject_all": overall_case,
            "strata": strata_res,
        }
    return results


def bootstrap_paired_comparisons(
    pairs: List[Tuple[str, str]],
    preds: Dict[str, np.ndarray],
    y_true: np.ndarray,
    bsr_ref: np.ndarray,
    subjectid: np.ndarray,
    base_mask: np.ndarray,
    strata_names: Sequence[str] = ("ALL", "BIS_20_40_BSR0", "BIS_20_40_BSRgt0", "BIS_40_60", "BIS_60_80"),
    n_boot: int = 2000,
    seed: int = 20261113,
) -> Dict[str, Dict[str, object]]:
    """Run paired 2000-resample subject-clustered Bootstrap across key strata cleanly."""
    strata_map = dict(build_strata_masks(y_true, bsr_ref, base_mask))
    out: Dict[str, Dict[str, object]] = {}
    for a_name, b_name in pairs:
        pa, pb = preds[a_name], preds[b_name]
        pair_key = f"{b_name} - {a_name}"
        out[pair_key] = {}
        common = np.isfinite(pa) & np.isfinite(pb) & np.isfinite(y_true)
        for st in strata_names:
            m = strata_map[st] & common
            if int(np.sum(m)) == 0:
                continue
            out[pair_key][st] = subject_bootstrap_delta(
                pa, pb, y_true, subjectid, m, n_boot=n_boot, seed=seed
            )
    return out


def save_json_clean(path: Path, obj: object) -> None:
    """Serialize JSON replacing non-finite floats safely."""
    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.ndarray):
            return _clean(o.tolist())
        return o

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2, ensure_ascii=False), encoding="utf-8")
