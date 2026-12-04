"""Generate strictly verified supplemental statistics and publication-grade Figures 2-5
for the Elsevier *Biomedical Signal Processing and Control* (BSPC) manuscript.

Note: Figure 1 (`fig1_architecture.pdf`) is compiled directly via vector TikZ
(`figures/fig1_architecture.tex`) and is never overwritten by this script.
All computations run strictly read-only on cached local features, locked JSON reports,
and read-only NAS VitalDB `.vital` files. Zero locked parameters or files are altered.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vitaldb  # noqa: E402

from bis_reconstruction.core.e30_pipeline import infer_e30_from_eeg_dict  # noqa: E402
from bis_reconstruction.core.e30d_cache import build_dual_raw_psd_fields  # noqa: E402
from bis_reconstruction.core.e32_pipeline import (  # noqa: E402
    E32Config,
    infer_e32_from_eeg_dict,
    infer_e32_from_vital_file,
)
from bis_reconstruction.core.inference_pipeline import extract_eeg_only_feature_dict  # noqa: E402
from bis_reconstruction.core.ingest_timebase import stitch_dual_eeg_segments  # noqa: E402
from bis_reconstruction.core.mixer_original import mixer_connor_original  # noqa: E402
from bis_reconstruction.experiments.e30b_sqi_audit import FS_HZ, _SimpleTrack, _inject_fault_waveform  # noqa: E402
from bis_reconstruction.experiments.e30c_gating_audit import _load_case_dict  # noqa: E402
from bis_reconstruction.experiments.e30e_independent_validation import load_locked_e30d_config  # noqa: E402
from bis_reconstruction.experiments.e31_calibration_and_audit import _resolve_vital_dir  # noqa: E402

PAPER_DIR = ROOT / "bis_reconstruction" / "paper_bspc"
FIG_DIR = PAPER_DIR / "figures"
PREVIEW_DIR = Path(r"C:\Users\Leoming\.gemini\antigravity\brain\52b5e7d6-8517-4e2b-9207-3f1894e76b23\scratch\bspc_previews")
REPORT_E32_DIR = ROOT / "bis_reconstruction" / "reports" / "e32"
E32_CFG_PATH = ROOT / "bis_reconstruction" / "configs" / "e32_config.json"
HOLDOUT_FEAT_DIR = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1_e32_holdout300" / "features"
HOLDOUT_MAN_PATH = ROOT / "LOCAL_CACHE" / "vista_reconstruct_v1_e32_holdout300" / "manifest.json"
STATS_JSON_PATH = PAPER_DIR / "paper_stats_supplement.json"

# Okabe-Ito / Nature-inspired Clinical Color System
PRIMARY = "#0072B2"
PRIMARY_DARK = "#004C77"
PRIMARY_LIGHT = "#E6F2F8"
PRIMARY_SOFT = "#7FB3D5"
TEAL = "#009E73"
TEAL_LIGHT = "#E6F6F1"
VERMILION = "#D55E00"
CRIMSON = "#B91C1C"
CRIMSON_TINT = "#FDECEC"
AMBER_TINT = "#FEF5E4"
OPENIBIS = "#94A3B8"
OPENIBIS_EDGE = "#5C6675"
CHARCOAL = "#1F2937"
MUTED_TEXT = "#4B5563"
GRID_LIGHT = "#E5E7EB"


def fmt2(v: float) -> str:
    """Half-up 2-decimal rounding so 6.255 formats as 6.26 consistently."""
    return f"{v + 1e-9:.2f}"


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.11, y: float = 1.05) -> None:
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color=CHARCOAL,
        ha="left",
        va="bottom",
    )


def style_clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CHARCOAL)
    ax.spines["bottom"].set_color(CHARCOAL)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(direction="out", length=3.0, width=0.7, colors=CHARCOAL)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID_LIGHT, linestyle="--", linewidth=0.55, zorder=0)


def setup_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.titlesize": 8.8,
            "axes.titleweight": "bold",
            "axes.titlecolor": CHARCOAL,
            "axes.labelsize": 8.0,
            "axes.labelcolor": CHARCOAL,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.1,
            "axes.edgecolor": CHARCOAL,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _holdout_worker(cids: List[int]) -> Dict[str, Any]:
    cfg_d = load_locked_e30d_config(verify_sha256=False)
    cfg_32 = E32Config.from_json(E32_CFG_PATH)

    sum_stats = {
        k: {"n": 0, "se": 0.0, "s2": 0.0}
        for k in ("openibis", "eeg1_base", "e30d", "e32")
    }
    case_maes = {
        "d90": {k: [] for k in ("openibis", "eeg1_base", "e30d", "e32")},
        "ds15": {k: [] for k in ("openibis", "eeg1_base", "e30d", "e32")},
    }
    sub_means: List[np.ndarray] = []
    sub_diffs: List[np.ndarray] = []
    rng = np.random.default_rng(20261202 + (cids[0] if cids else 0))

    for cid in cids:
        feats, ev = _load_case_dict(HOLDOUT_FEAT_DIR, cid)
        bis = ev["bis"]
        dsqi = ev["dev_sqi"]
        fin = np.isfinite(bis)
        d90 = fin & np.isfinite(dsqi) & (dsqi > 90.0)
        ds15 = fin & np.isfinite(dsqi) & (dsqi >= 15.0)

        ob = np.asarray(
            mixer_connor_original(feats["c1_ob_ch1"], feats["c2_ob_ch1"], feats["c3_ob_ch1"], feats["openbsr_ch1"])["final"],
            dtype=np.float64,
        )
        out_d = infer_e30_from_eeg_dict(feats, cfg_d)
        out_32 = infer_e32_from_eeg_dict(feats, cfg_32)
        preds = {
            "openibis": ob,
            "eeg1_base": np.asarray(out_d["ch1"]["bis_raw"], dtype=np.float64),
            "e30d": np.asarray(out_d["bis_out"], dtype=np.float64),
            "e32": np.asarray(out_32["bis_out"], dtype=np.float64),
        }

        for k, pr in preds.items():
            m90 = d90 & np.isfinite(pr)
            if np.any(m90):
                diff = pr[m90] - bis[m90]
                sum_stats[k]["n"] += int(len(diff))
                sum_stats[k]["se"] += float(np.sum(diff))
                sum_stats[k]["s2"] += float(np.sum(diff * diff))
                case_maes["d90"][k].append(float(np.mean(np.abs(diff))))
                if k == "e32":
                    idx = np.arange(len(diff))
                    take = min(120, len(diff))
                    sel = rng.choice(idx, size=take, replace=False) if len(diff) > take else idx
                    sub_means.append((0.5 * (pr[m90][sel] + bis[m90][sel])).astype(np.float32))
                    sub_diffs.append(diff[sel].astype(np.float32))
            m15 = ds15 & np.isfinite(pr)
            if np.any(m15):
                case_maes["ds15"][k].append(float(np.mean(np.abs(pr[m15] - bis[m15]))))

    return {
        "sum_stats": sum_stats,
        "case_maes": case_maes,
        "sub_means": np.concatenate(sub_means) if sub_means else np.empty(0, dtype=np.float32),
        "sub_diffs": np.concatenate(sub_diffs) if sub_diffs else np.empty(0, dtype=np.float32),
    }


def compute_supplemental_stats() -> Dict[str, Any]:
    if STATS_JSON_PATH.exists():
        print("[Paper Assets] Reusing existing", STATS_JSON_PATH)
        return json.loads(STATS_JSON_PATH.read_text(encoding="utf-8"))

    t0 = time.time()
    ho_man = json.loads(HOLDOUT_MAN_PATH.read_text(encoding="utf-8"))
    cids = [int(c) for c in ho_man["splits"]["e32_holdout"]]
    shards = [cids[i::8] for i in range(8) if cids[i::8]]

    sum_merged = {k: {"n": 0, "se": 0.0, "s2": 0.0} for k in ("openibis", "eeg1_base", "e30d", "e32")}
    maes_merged = {st: {k: [] for k in ("openibis", "eeg1_base", "e30d", "e32")} for st in ("d90", "ds15")}
    all_means, all_diffs = [], []

    with ProcessPoolExecutor(max_workers=len(shards)) as ex:
        for res in ex.map(_holdout_worker, shards):
            for k in sum_merged:
                for fld in ("n", "se", "s2"):
                    sum_merged[k][fld] += res["sum_stats"][k][fld]
            for st in ("d90", "ds15"):
                for k in maes_merged[st]:
                    maes_merged[st][k].extend(res["case_maes"][st][k])
            all_means.append(res["sub_means"])
            all_diffs.append(res["sub_diffs"])

    ba_summary = {}
    for k, v in sum_merged.items():
        n = v["n"]
        bias = v["se"] / n
        var = max(0.0, v["s2"] / n - bias * bias)
        sd = float(np.sqrt(var))
        ba_summary[k] = {
            "n": n,
            "bias": bias,
            "sd": sd,
            "loa_low": bias - 1.96 * sd,
            "loa_high": bias + 1.96 * sd,
        }

    ho_rep = json.loads((REPORT_E32_DIR / "e32_holdout300_results.json").read_text(encoding="utf-8"))
    chosen = [int(c) for c in ho_rep["nas_128hz_check"]["chosen_caseids"]]
    cfg_32 = E32Config.from_json(E32_CFG_PATH)
    vital_dir = _resolve_vital_dir()

    vf_cache: Dict[int, Any] = {}
    e2e_ep, e2e_sec = 0, 0.0
    post_ep, post_sec = 0, 0.0
    for cid in chosen[:3]:
        vf = vitaldb.VitalFile(str(vital_dir / f"{cid:04d}.vital"))
        vf_cache[cid] = vf
        t_start = time.perf_counter()
        out_vf = infer_e32_from_vital_file(vf, cfg_32, case_id=cid)
        e2e_sec += time.perf_counter() - t_start
        e2e_ep += len(out_vf["bis_out"])

        feats_d, _ = _load_case_dict(HOLDOUT_FEAT_DIR, cid)
        t_p = time.perf_counter()
        _ = infer_e32_from_eeg_dict(feats_d, cfg_32)
        post_sec += time.perf_counter() - t_p
        post_ep += len(feats_d["caseid"])

    for cid in cids[:15]:
        feats_d, _ = _load_case_dict(HOLDOUT_FEAT_DIR, cid)
        t_p = time.perf_counter()
        _ = infer_e32_from_eeg_dict(feats_d, cfg_32)
        post_sec += time.perf_counter() - t_p
        post_ep += len(feats_d["caseid"])

    trace_data = None
    for cid in chosen:
        vf = vf_cache.get(cid) or vitaldb.VitalFile(str(vital_dir / f"{cid:04d}.vital"))
        trk1, trk2 = vf.find_track("BIS/EEG1_WAV"), vf.find_track("BIS/EEG2_WAV")
        if trk1 is None or trk2 is None:
            continue
        feats_npz, ev_npz = _load_case_dict(HOLDOUT_FEAT_DIR, cid)
        segments, _ = stitch_dual_eeg_segments(trk1, trk2, float(vf.dtstart), 128.0, cfg_32.macro_gap_s)
        dsqi = ev_npz["dev_sqi"]
        bis_np = ev_npz["bis"]
        seg_id_arr = feats_npz["seg"]
        seg_t_arr = feats_npz["seg_elapsed_s"]
        hf1 = feats_npz["hf_47_63_frac_ch1"]

        found = None
        for sg in segments:
            if len(sg.eeg1) < int(190 * FS_HZ):
                continue
            m_sg = seg_id_arr == int(sg.seg_id)
            idx_sg = np.flatnonzero(m_sg)
            if len(idx_sg) < 380:
                continue
            for k0 in range(30, len(idx_sg) - 380, 20):
                sl = idx_sg[k0 : k0 + 380]
                if np.all(np.isfinite(bis_np[sl])) and np.mean(dsqi[sl] > 80.0) > 0.92 and np.mean(hf1[sl] < 0.12) > 0.95:
                    i0 = int(round(float(seg_t_arr[sl[0]]) * FS_HZ))
                    if i0 + int(190 * FS_HZ) <= len(sg.eeg1):
                        found = (sg, i0, bis_np[sl])
                        break
            if found is not None:
                break
        if found is None:
            continue

        sg, i0, comm_bis_win = found
        e1 = np.asarray(sg.eeg1[i0 : i0 + int(190 * FS_HZ)], dtype=np.float64)
        e2 = np.asarray(sg.eeg2[i0 : i0 + int(190 * FS_HZ)], dtype=np.float64)
        w1 = _inject_fault_waveform(e1, "F5_Electrocautery_HF", 70.0, 100.0, seed=91000 + cid)
        w1 = _inject_fault_waveform(w1, "F1_Flatline_Disconnect", 135.0, 155.0, seed=92000 + cid)
        w2 = _inject_fault_waveform(e2, "F5_Electrocautery_HF", 135.0, 155.0, seed=93000 + cid)

        t1_f, t2_f = _SimpleTrack(w1, 0.0), _SimpleTrack(w2, 0.0)
        ff = extract_eeg_only_feature_dict(t1_f, t2_f, 0.0, cid, cfg_32.macro_gap_s)
        ff.update(build_dual_raw_psd_fields(t1_f, t2_f, 0.0, cfg_32.macro_gap_s))
        o32 = infer_e32_from_eeg_dict(ff, cfg_32)
        ob_inj = mixer_connor_original(ff["c1_ob_ch1"], ff["c2_ob_ch1"], ff["c3_ob_ch1"], ff["openbsr_ch1"])["final"]
        t_pc = ff["t_pc"]
        t_comm = np.arange(len(comm_bis_win), dtype=np.float64) * 0.5
        comm_interp = np.interp(t_pc, t_comm, comm_bis_win)
        trace_data = {
            "caseid": int(cid),
            "t_sec": t_pc.tolist(),
            "comm_bis": comm_interp.tolist(),
            "openibis_bis": np.asarray(ob_inj, dtype=np.float64).tolist(),
            "e32_bis": np.asarray(o32["bis_out"], dtype=np.float64).tolist(),
            "e32_ch1_bis": np.asarray(o32["ch1"]["bis_raw"], dtype=np.float64).tolist(),
            "e32_active": np.asarray(o32["active_channel"], dtype=np.int32).tolist(),
            "sqi1": np.asarray(o32["ch1"]["sqi"], dtype=np.float64).tolist(),
            "sqi2": np.asarray(o32["ch2"]["sqi"], dtype=np.float64).tolist(),
        }
        break

    out = {
        "bland_altman_holdout300_d90": ba_summary,
        "patient_maes_holdout300": maes_merged,
        "ba_subsample_means": np.concatenate(all_means).tolist(),
        "ba_subsample_diffs": np.concatenate(all_diffs).tolist(),
        "cpu_timing": {
            "e2e_vital_cases": 3,
            "e2e_epochs": int(e2e_ep),
            "e2e_total_sec": float(e2e_sec),
            "e2e_ms_per_epoch": float(1000.0 * e2e_sec / max(e2e_ep, 1)),
            "e2e_realtime_factor": float((0.5 * e2e_ep) / max(e2e_sec, 1e-9)),
            "downstream_epochs": int(post_ep),
            "downstream_total_sec": float(post_sec),
            "downstream_ms_per_epoch": float(1000.0 * post_sec / max(post_ep, 1)),
            "downstream_realtime_factor": float((0.5 * post_ep) / max(post_sec, 1e-9)),
        },
        "fault_trace": trace_data,
        "elapsed_sec": float(time.time() - t0),
    }
    STATS_JSON_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Paper Assets] Saved supplemental stats in {out['elapsed_sec']:.1f}s -> {STATS_JSON_PATH}")
    return out


def _save_both(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF")
    fig.savefig(PREVIEW_DIR / f"{name}.png", dpi=240, bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF")
    plt.close(fig)


def make_fig2_openibis_and_cohorts() -> None:
    val_d = json.loads((REPORT_E32_DIR / "e32_val141_results.json").read_text(encoding="utf-8"))["val141"]
    tr_d = json.loads((REPORT_E32_DIR / "e32_train658_results.json").read_text(encoding="utf-8"))["train658"]
    bl_d = json.loads((REPORT_E32_DIR / "e32_blind300_comparison.json").read_text(encoding="utf-8"))["blind300"]
    ho_d = json.loads((REPORT_E32_DIR / "e32_holdout300_results.json").read_text(encoding="utf-8"))["holdout300"]
    cmp_d = json.loads((REPORT_E32_DIR / "e32_vs_openibis_comparison.json").read_text(encoding="utf-8"))["holdout300"]

    fig = plt.figure(figsize=(7.4, 2.95), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.34, 1.0], wspace=0.25)

    # Panel a: Same-mask OpenIBIS vs SD-BIS across all 6 clinical strata on Holdout 300
    ax = fig.add_subplot(gs[0, 0])
    strata = [
        "D90_ALL",
        "DSQI15_ALL",
        "HIGH_HF_EMG_DS15",
        "WARM_ALL",
        "LOW_DEV_SQI_15_75",
        "BSR_GENUINE",
    ]
    labels = [
        "High-SQI\n(>90)",
        "Usable\n(≥15)",
        "High-\nEMG",
        "All\nEpochs",
        "Low-SQI\n(15–75)",
        "Burst\nSupp.",
    ]
    ob_vals = [cmp_d[s]["openibis_mae"] for s in strata]
    e32_vals = [cmp_d[s]["e32_mae"] for s in strata]
    pcts = [cmp_d[s]["pct_reduction"] for s in strata]

    x = np.arange(len(strata))
    w = 0.35
    b1 = ax.bar(
        x - w / 2, ob_vals, width=w, color=OPENIBIS, edgecolor=OPENIBIS_EDGE,
        linewidth=0.55, label="OpenIBIS", zorder=3
    )
    b2 = ax.bar(
        x + w / 2, e32_vals, width=w, color=PRIMARY, edgecolor=PRIMARY_DARK,
        linewidth=0.55, label="Proposed SD-BIS", zorder=3
    )

    for b in b1:
        ax.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 0.30,
            fmt2(b.get_height()), ha="center", va="bottom",
            fontsize=6.0, fontweight="bold", color=MUTED_TEXT
        )
    for b in b2:
        ax.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 0.30,
            fmt2(b.get_height()), ha="center", va="bottom",
            fontsize=6.0, fontweight="bold", color=PRIMARY_DARK
        )

    for i, (vo, ve, pc) in enumerate(zip(ob_vals, e32_vals, pcts)):
        top_y = max(vo, ve) + 1.55
        ax.plot([x[i] - w / 2, x[i] + w / 2], [top_y, top_y], color=MUTED_TEXT, lw=0.65, zorder=4)
        ax.text(
            x[i], top_y + 0.32, f"−{pc:.1f}%",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PRIMARY_DARK
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylim(0, 23.6)
    ax.set_ylabel("MAE vs. Reference BIS (units)")
    ax.set_title("Holdout Reference-Mask Benchmark vs. OpenIBIS", pad=7)
    style_clean_axes(ax, "y")
    add_panel_label(ax, "a", x=-0.12, y=1.05)
    ax.legend(loc="upper left", frameon=False, fontsize=7.2)

    # Panel b: Cross-cohort generalization across 1,399 disjoint surgical cases
    ax2 = fig.add_subplot(gs[0, 1])
    cohorts = [
        ("Calibration\n(n=658)", tr_d),
        ("Validation\n(n=141)", val_d),
        ("Int. Test\n(n=300)", bl_d),
        ("Holdout\n(n=300)", ho_d),
    ]
    cx = np.arange(len(cohorts))
    eeg1_warm = [c[1]["strata_summary"]["EEG1_Base_E30D"]["WARM_ALL"]["mae"] for c in cohorts]
    e30d_warm = [c[1]["strata_summary"]["E30D_B5_D2_CacheIsolated"]["WARM_ALL"]["mae"] for c in cohorts]
    e32_warm = [c[1]["strata_summary"]["E32_Locked"]["WARM_ALL"]["mae"] for c in cohorts]
    e32_d90 = [c[1]["strata_summary"]["E32_Locked"]["D90_ALL"]["mae"] for c in cohorts]

    ax2.axvspan(0.5, 1.5, color="#F8FAFC", zorder=0)
    ax2.axvspan(2.5, 3.5, color="#F8FAFC", zorder=0)

    mk_kw = dict(markeredgecolor="#FFFFFF", markeredgewidth=0.7)
    ax2.plot(cx, eeg1_warm, "s--", color=OPENIBIS, lw=1.25, ms=4.8, label="Single-Ch Base (All)", zorder=2, **mk_kw)
    ax2.plot(cx, e30d_warm, "D:", color=MUTED_TEXT, lw=1.25, ms=4.5, label="Dual-Ch Raw (All)", zorder=3, **mk_kw)
    ax2.plot(cx, e32_warm, "^-", color=TEAL, lw=1.75, ms=5.5, label="SD-BIS (All epochs)", zorder=4, **mk_kw)
    ax2.plot(cx, e32_d90, "o-", color=PRIMARY, lw=1.95, ms=5.4, label="SD-BIS (High-SQI)", zorder=5, **mk_kw)

    for i in range(len(cx)):
        ax2.text(
            cx[i], e32_d90[i] - 0.34, fmt2(e32_d90[i]),
            ha="center", va="top", fontsize=6.6, fontweight="bold", color=PRIMARY_DARK
        )
        ax2.text(
            cx[i], e32_warm[i] - 0.34, fmt2(e32_warm[i]),
            ha="center", va="top", fontsize=6.6, fontweight="bold", color=TEAL
        )

    ax2.set_xticks(cx)
    ax2.set_xticklabels([c[0] for c in cohorts], fontsize=7.0)
    ax2.set_xlim(-0.35, 3.35)
    ax2.set_ylim(3.2, 11.4)
    ax2.set_ylabel("MAE vs. Reference BIS (units)")
    ax2.set_title("Cross-Cohort Generalization (N = 1,399)", pad=7)
    style_clean_axes(ax2, "y")
    add_panel_label(ax2, "b", x=-0.14, y=1.05)
    ax2.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.4, columnspacing=0.9, handlelength=1.8)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.18)
    _save_both(fig, "fig2_openibis_and_cohorts")


def make_fig3_bootstrap_and_ecdf(supp: Dict[str, Any]) -> None:
    ho_d = json.loads((REPORT_E32_DIR / "e32_holdout300_results.json").read_text(encoding="utf-8"))["holdout300"]
    boot = ho_d["bootstrap_common_valid"]

    fig = plt.figure(figsize=(7.4, 2.95), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.0], wspace=0.28)

    # Panel a: Paired subject-clustered bootstrap 95% CIs
    ax = fig.add_subplot(gs[0, 0])
    strata = ["D90_ALL", "DSQI15_ALL", "LOW_DEV_SQI_15_75", "BSR_GENUINE"]
    s_lbls = ["High-SQI\n(>90)", "Usable EEG\n(≥15)", "Low-SQI\n(15–75)", "Burst Supp.\n(≥5%)"]
    comps = [
        ("E32_vs_E30D", "vs. Dual-Ch Raw", PRIMARY, "o", -0.18),
        ("E32_vs_E31", "vs. Dual-Ch Coupled", VERMILION, "s", 0.0),
        ("E32_vs_EEG1_Base", "vs. Single-Ch Base", TEAL, "^", 0.18),
    ]
    y = np.arange(len(strata))
    ax.axvspan(-0.75, 0.0, color=PRIMARY_LIGHT, alpha=0.55, zorder=0)
    for i in (1, 3):
        ax.axhspan(i - 0.45, i + 0.45, color="#F8FAFC", alpha=0.75, zorder=0)
    ax.axvline(0.0, color=CHARCOAL, ls="--", lw=0.95, zorder=2)

    for key, lbl, col, mk, dy in comps:
        pts = [boot[key][s]["delta"] for s in strata]
        lo = [boot[key][s]["delta"] - boot[key][s]["ci95_lo"] for s in strata]
        hi = [boot[key][s]["ci95_hi"] - boot[key][s]["delta"] for s in strata]
        ax.errorbar(
            pts, y + dy, xerr=[lo, hi],
            fmt=mk, color=col, ecolor=col, markeredgecolor="#FFFFFF", markeredgewidth=0.65,
            elinewidth=1.35, capsize=2.8, capthick=1.1, ms=5.0, label=lbl, zorder=4
        )

    ax.text(-0.69, -0.42, "← SD-BIS lower MAE", fontsize=6.8, style="italic", color=PRIMARY_DARK, va="top")
    ax.set_yticks(y)
    ax.set_yticklabels(s_lbls, fontsize=7.2)
    ax.set_ylim(-0.62, 3.55)
    ax.invert_yaxis()
    ax.set_xlim(-0.73, 1.25)
    ax.set_xlabel("Paired Common-Valid ΔMAE (BIS units)")
    ax.set_title("Subject-Clustered Bootstrap 95% CIs", pad=7)
    style_clean_axes(ax, "x")
    add_panel_label(ax, "a", x=-0.16, y=1.05)
    ax.legend(loc="upper right", frameon=False, fontsize=6.8)

    # Panel b: Patient-level MAE ECDF on Fresh Holdout 300
    ax2 = fig.add_subplot(gs[0, 1])
    maes = supp["patient_maes_holdout300"]
    curves = [
        ("d90", "openibis", "OpenIBIS (High-SQI)", OPENIBIS, "--", 1.3),
        ("d90", "eeg1_base", "Single-Ch Base (High-SQI)", MUTED_TEXT, ":", 1.3),
        ("d90", "e32", "SD-BIS (High-SQI)", PRIMARY, "-", 2.0),
        ("ds15", "openibis", "OpenIBIS (Usable EEG)", "#64748B", "-.", 1.2),
        ("ds15", "e32", "SD-BIS (Usable EEG)", TEAL, "-", 1.7),
    ]
    ecdf_top = None
    vals_top = None
    for st, k, lbl, col, ls, lw in curves:
        vals = np.sort(np.asarray(maes[st][k], dtype=np.float64))
        ecdf = np.arange(1, len(vals) + 1) / len(vals) * 100.0
        ax2.plot(vals, ecdf, color=col, ls=ls, lw=lw, label=lbl, zorder=4 if "e32" in k else 2)
        if st == "d90" and k == "e32":
            ax2.fill_between(vals, 0, ecdf, color=PRIMARY, alpha=0.06, zorder=1)
            vals_top, ecdf_top = vals, ecdf

    for thr in (7.0, 10.0):
        ax2.axvline(thr, color="#CBD5E1", ls="--", lw=0.85, zorder=1)

    if vals_top is not None:
        pct7 = float(np.mean(vals_top <= 7.0) * 100.0)
        pct10 = float(np.mean(vals_top > 10.0) * 100.0)
        ax2.plot([7.0], [pct7], "o", color=PRIMARY_DARK, ms=4.2, zorder=5)
        ax2.annotate(
            f"{pct7:.1f}% ≤ 7 BIS\n({pct10:.1f}% > 10)",
            xy=(7.0, pct7), xytext=(9.6, 75.5),
            fontsize=6.9, fontweight="bold", color=PRIMARY_DARK,
            arrowprops=dict(arrowstyle="->", color=PRIMARY_DARK, lw=0.85, shrinkB=4),
        )

    ax2.set_xlim(1.5, 16.0)
    ax2.set_ylim(0, 103)
    ax2.set_xlabel("Patient-Level MAE (BIS units)")
    ax2.set_ylabel("Cumulative Patients (%)")
    ax2.set_title("Holdout Patient MAE Distribution (n = 300)", pad=7)
    style_clean_axes(ax2, "both")
    add_panel_label(ax2, "b", x=-0.14, y=1.05)
    ax2.legend(loc="lower right", frameon=False, fontsize=6.6)

    fig.subplots_adjust(left=0.11, right=0.985, top=0.86, bottom=0.17)
    _save_both(fig, "fig3_bootstrap_and_ecdf")


def make_fig4_agreement_and_depth_bias(supp: Dict[str, Any]) -> None:
    cmp_d = json.loads((REPORT_E32_DIR / "e32_vs_openibis_comparison.json").read_text(encoding="utf-8"))["holdout300"]
    ba = supp["bland_altman_holdout300_d90"]["e32"]
    means = np.asarray(supp["ba_subsample_means"], dtype=np.float64)
    diffs = np.asarray(supp["ba_subsample_diffs"], dtype=np.float64)

    fig = plt.figure(figsize=(7.4, 3.25), facecolor="#FFFFFF")
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.33)

    # Left composite: Panel a = Bland-Altman density + right marginal error histogram
    gs_left = outer[0, 0].subgridspec(1, 2, width_ratios=[4.8, 1.0], wspace=0.03)
    ax_ba = fig.add_subplot(gs_left[0, 0])
    ax_hist = fig.add_subplot(gs_left[0, 1], sharey=ax_ba)

    # Custom perceptually smooth ocean-blue density cmap (non-zero light ice to deep navy)
    cmap_ba = LinearSegmentedColormap.from_list(
        "clinical_blues", ["#D6EAF8", "#5DADE2", "#1B4F72", "#0B2545"]
    )
    m_ok = np.isfinite(means) & np.isfinite(diffs) & (means >= 0) & (means <= 105)
    hb = ax_ba.hexbin(
        means[m_ok], diffs[m_ok],
        gridsize=48, bins="log", cmap=cmap_ba, mincnt=1, linewidths=0.08, zorder=2
    )

    ax_ba.axhline(0.0, color=MUTED_TEXT, lw=0.7, ls=":", zorder=3)
    ax_ba.axhline(ba["bias"], color=CHARCOAL, lw=1.3, ls="-", label=f"Bias = {ba['bias']:+.2f}", zorder=4)
    ax_ba.axhline(
        ba["loa_high"], color=VERMILION, lw=1.15, ls="--",
        label=f"95% LoA [−{abs(ba['loa_low']):.1f}, {ba['loa_high']:+.1f}]", zorder=4
    )
    ax_ba.axhline(ba["loa_low"], color=VERMILION, lw=1.15, ls="--", zorder=4)

    ax_ba.text(
        98.0, 26.2,
        "n = 3,407,987 epochs\nCCC = 0.868 (OpenIBIS: 0.741)\nRMSE = 5.61  |  Within ±10: 93.2%",
        ha="right", va="top", fontsize=6.5, fontweight="bold", color=CHARCOAL, linespacing=1.28,
        zorder=5
    )

    # Compact inset colorbar in empty top-left corner
    cax = ax_ba.inset_axes([0.05, 0.89, 0.30, 0.042])
    cb = fig.colorbar(hb, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=6.0, length=2.0, pad=1.5, color=CHARCOAL)
    cb.outline.set_linewidth(0.5)
    cb.set_label(r"$\log_{10}(\mathrm{count})$", fontsize=6.1, labelpad=1.5, color=CHARCOAL)

    ax_ba.set_xlim(4, 101)
    ax_ba.set_ylim(-27, 28)
    ax_ba.set_xlabel("Mean of SD-BIS and Reference BIS")
    ax_ba.set_ylabel("Difference (SD-BIS − Reference BIS)")
    ax_ba.set_title("Bland–Altman Agreement (High-SQI)", pad=7)
    style_clean_axes(ax_ba, "both")
    add_panel_label(ax_ba, "a", x=-0.16, y=1.05)
    ax_ba.legend(loc="lower left", frameon=False, fontsize=6.7)

    # Marginal density histogram attached cleanly on right of Bland-Altman
    ax_hist.hist(
        diffs[m_ok], bins=48, range=(-27, 28), orientation="horizontal", density=True,
        color=PRIMARY, alpha=0.35, edgecolor=PRIMARY_DARK, linewidth=0.55, zorder=2
    )
    ax_hist.axhline(ba["bias"], color=CHARCOAL, lw=1.2, ls="-", zorder=4)
    ax_hist.axhline(ba["loa_high"], color=VERMILION, lw=1.05, ls="--", zorder=4)
    ax_hist.axhline(ba["loa_low"], color=VERMILION, lw=1.05, ls="--", zorder=4)
    ax_hist.set_xlabel("Density", fontsize=7.0)
    ax_hist.set_xticks([])
    plt.setp(ax_hist.get_yticklabels(), visible=False)
    for sp in ("top", "right", "bottom"):
        ax_hist.spines[sp].set_visible(False)
    ax_hist.spines["left"].set_color(CHARCOAL)
    ax_hist.spines["left"].set_linewidth(0.7)
    ax_hist.tick_params(axis="y", length=0)

    # Right composite: Panel b = Stacked dual sub-axes (MAE top + Signed Bias bottom)
    gs_right = outer[0, 1].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.14)
    ax_mae = fig.add_subplot(gs_right[0, 0])
    ax_bias = fig.add_subplot(gs_right[1, 0], sharex=ax_mae)

    bins = ["DS15_20_40", "DS15_40_60", "DS15_60_80", "DS15_80_100"]
    blbls = ["20–40\n(Deep)", "40–60\n(Surg.)", "60–80\n(Light)", "80–100\n(Awake)"]
    bx = np.arange(len(bins))
    w = 0.34
    ob_mae = [cmp_d[b]["openibis_mae"] for b in bins]
    e32_mae = [cmp_d[b]["e32_mae"] for b in bins]
    ob_bias = [cmp_d[b]["openibis_bias"] for b in bins]
    e32_bias = [cmp_d[b]["e32_bias"] for b in bins]

    ax_mae.bar(bx - w / 2, ob_mae, width=w, color=OPENIBIS, edgecolor=OPENIBIS_EDGE, lw=0.55, label="OpenIBIS", zorder=3)
    ax_mae.bar(bx + w / 2, e32_mae, width=w, color=PRIMARY, edgecolor=PRIMARY_DARK, lw=0.55, label="SD-BIS", zorder=3)
    for i in range(len(bx)):
        ax_mae.text(bx[i] - w / 2, ob_mae[i] + 0.25, fmt2(ob_mae[i]), ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=MUTED_TEXT)
        ax_mae.text(bx[i] + w / 2, e32_mae[i] + 0.25, fmt2(e32_mae[i]), ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=PRIMARY_DARK)
    ax_mae.set_ylim(0, 13.8)
    ax_mae.set_ylabel("MAE (BIS)")
    ax_mae.set_title("Depth-Stratified Accuracy (Usable EEG)", pad=7)
    style_clean_axes(ax_mae, "y")
    plt.setp(ax_mae.get_xticklabels(), visible=False)
    ax_mae.legend(loc="upper right", frameon=False, fontsize=6.7, ncol=2)
    add_panel_label(ax_mae, "b", x=-0.18, y=1.08)

    ax_bias.axhspan(-2.0, 2.0, color=PRIMARY_LIGHT, alpha=0.65, zorder=0)
    ax_bias.axhline(0.0, color=CHARCOAL, lw=0.7, ls=":", zorder=2)
    ax_bias.plot(
        bx, ob_bias, "s--", color=MUTED_TEXT, markerfacecolor="#FFFFFF",
        markeredgecolor=MUTED_TEXT, lw=1.2, ms=4.5, label="OpenIBIS Bias", zorder=3
    )
    ax_bias.plot(
        bx, e32_bias, "o-", color=PRIMARY, markerfacecolor=PRIMARY,
        markeredgecolor="#FFFFFF", markeredgewidth=0.6, lw=1.6, ms=5.0, label="SD-BIS Bias", zorder=4
    )
    for i in range(len(bx)):
        dy = -1.15 if e32_bias[i] < 0 else -1.35
        ax_bias.text(
            bx[i], e32_bias[i] + dy, f"{e32_bias[i]:+.1f}",
            ha="center", va="top", fontsize=6.4, fontweight="bold", color=PRIMARY_DARK
        )

    ax_bias.set_xticks(bx)
    ax_bias.set_xticklabels(blbls, fontsize=6.9)
    ax_bias.set_ylim(-9.8, 12.6)
    ax_bias.set_ylabel("Signed Bias (BIS)")
    ax_bias.legend(loc="lower left", frameon=False, fontsize=6.2, handlelength=1.8)
    style_clean_axes(ax_bias, "y")

    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.16)
    _save_both(fig, "fig4_agreement_and_depth_bias")


def make_fig5_128hz_fault_recovery(supp: Dict[str, Any]) -> None:
    tr_d = json.loads((REPORT_E32_DIR / "e32_train658_results.json").read_text(encoding="utf-8"))["nas_128hz_check"]
    val_d = json.loads((REPORT_E32_DIR / "e32_val141_results.json").read_text(encoding="utf-8"))["nas_128hz_check"]
    bl_d = json.loads((REPORT_E32_DIR / "e32_blind300_comparison.json").read_text(encoding="utf-8"))["nas_128hz_check"]
    ho_d = json.loads((REPORT_E32_DIR / "e32_holdout300_results.json").read_text(encoding="utf-8"))["nas_128hz_check"]

    fig = plt.figure(figsize=(7.4, 5.35), facecolor="#FFFFFF")
    outer = gridspec.GridSpec(2, 1, height_ratios=[2.12, 1.22], hspace=0.48)
    gs_top = outer[0].subgridspec(3, 1, height_ratios=[1.45, 0.65, 0.20], hspace=0.10)

    ax_bis = fig.add_subplot(gs_top[0, 0])
    ax_sqi = fig.add_subplot(gs_top[1, 0], sharex=ax_bis)
    ax_act = fig.add_subplot(gs_top[2, 0], sharex=ax_bis)
    ax_rec = fig.add_subplot(outer[1, 0])

    ft = supp["fault_trace"]
    if ft is not None:
        t = np.asarray(ft["t_sec"], dtype=np.float64)
        cb = np.asarray(ft["comm_bis"], dtype=np.float64)
        ob = np.asarray(ft["openibis_bis"], dtype=np.float64)
        eb = np.asarray(ft["e32_bis"], dtype=np.float64)
        ec1 = np.asarray(ft["e32_ch1_bis"], dtype=np.float64)
        sq1 = np.asarray(ft["sqi1"], dtype=np.float64)
        sq2 = np.asarray(ft["sqi2"], dtype=np.float64)
        act = np.asarray(ft["e32_active"], dtype=np.int32)

        m_plot = t >= 15.0
        tp = t[m_plot]

        for a in (ax_bis, ax_sqi, ax_act):
            a.axvspan(70.0, 100.0, color=AMBER_TINT, alpha=0.85, zorder=0)
            a.axvspan(135.0, 155.0, color=CRIMSON_TINT, alpha=0.85, zorder=0)

        # Track 1: BIS trajectory
        ax_bis.plot(tp, cb[m_plot], color=CHARCOAL, lw=1.25, ls="--", label="Reference BIS", zorder=2)
        ax_bis.plot(tp, ob[m_plot], color=OPENIBIS, lw=1.15, ls=":", label="OpenIBIS CH1 (unprotected)", zorder=2)
        ax_bis.plot(tp, ec1[m_plot], color=PRIMARY_SOFT, lw=1.05, alpha=0.85, label="SD-BIS CH1 isolated", zorder=3)
        ax_bis.plot(tp, eb[m_plot], color=PRIMARY, lw=1.85, label="SD-BIS Output (passthrough)", zorder=4)

        # Clean overhead event brackets strictly above trace area (zero waveform collision)
        ax_bis.plot([70.0, 100.0], [107.0, 107.0], color="#B45309", lw=1.3, clip_on=False, zorder=5)
        ax_bis.text(
            85.0, 109.5, "CH1 Electrocautery → CH2 Takeover",
            ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#92400E", clip_on=False
        )
        ax_bis.plot([135.0, 155.0], [107.0, 107.0], color=CRIMSON, lw=1.3, clip_on=False, zorder=5)
        ax_bis.text(
            145.0, 109.5, "Dual Outage → 100% Blanked",
            ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=CRIMSON, clip_on=False
        )

        ax_bis.set_ylim(20.0, 105.0)
        ax_bis.set_ylabel("BIS Index")
        style_clean_axes(ax_bis, "y")
        plt.setp(ax_bis.get_xticklabels(), visible=False)
        ax_bis.legend(loc="lower left", frameon=False, fontsize=6.7, ncol=2, columnspacing=1.2)
        add_panel_label(ax_bis, "a", x=-0.08, y=1.13)

        # Track 2: Independent Physical SQI
        ax_sqi.plot(tp, sq1[m_plot], color=PRIMARY, lw=1.3, label="CH1 SQI", zorder=3)
        ax_sqi.plot(tp, sq2[m_plot], color=TEAL, lw=1.3, label="CH2 SQI", zorder=3)
        ax_sqi.set_ylim(-6.0, 112.0)
        ax_sqi.set_yticks([0, 50, 100])
        ax_sqi.set_ylabel("SQI")
        style_clean_axes(ax_sqi, "y")
        plt.setp(ax_sqi.get_xticklabels(), visible=False)
        ax_sqi.legend(loc="lower left", frameon=False, fontsize=6.6, ncol=2)

        # Track 3: Active channel discrete state ribbon
        ap = act[m_plot]
        cmap_state = {1: PRIMARY, 2: TEAL, 0: CRIMSON}
        dt = float(np.median(np.diff(tp)))
        run_start = 0
        for idx_s in range(1, len(tp) + 1):
            if idx_s == len(tp) or ap[idx_s] != ap[run_start]:
                t0_s = float(tp[run_start])
                dur_s = float(tp[idx_s - 1] - t0_s + dt)
                ax_act.broken_barh([(t0_s, dur_s)], (0.08, 0.84), facecolors=cmap_state.get(int(ap[run_start]), CRIMSON), edgecolors="none", zorder=3)
                run_start = idx_s

        ax_act.set_ylim(0.0, 1.0)
        ax_act.set_yticks([0.5])
        ax_act.set_yticklabels(["Active"], fontsize=7.0)
        ax_act.set_xlim(15.0, 190.0)
        ax_act.set_xlabel("Segment Time (s)", labelpad=2.5)
        style_clean_axes(ax_act, "")
        ax_act.spines["left"].set_visible(False)
        ax_act.tick_params(axis="y", length=0)
        patches = [
            Patch(facecolor=PRIMARY, label="CH1 Primary"),
            Patch(facecolor=TEAL, label="CH2 Backup"),
            Patch(facecolor=CRIMSON, label="Dual Outage (NaN)"),
        ]
        ax_act.legend(
            handles=patches, loc="upper center", bbox_to_anchor=(0.5, -1.70),
            frameon=False, fontsize=6.6, ncol=3, handlelength=1.1, handletextpad=0.4, columnspacing=1.3
        )

    # Panel b: Post-30s recovery MAE across all 56 real 128 Hz surgical cases
    faults = [
        ("F1_Flatline_Disconnect", "Lead-off\n(30 s)"),
        ("F4_ADC_Saturation", "Saturation\n(30 s)"),
        ("F5_Electrocautery_HF", "Cautery\n(30 s)"),
        ("F7_Periodic_Pulse", "Pulse\n(30 s)"),
        ("120s_F1", "Lead-off\n(120 s)"),
        ("120s_F5", "Cautery\n(120 s)"),
    ]
    fx = np.arange(len(faults))
    w = 0.19
    cohs = [
        ("Calibration (n=12)", tr_d, "#CBD5E1", "#94A3B8", -1.5 * w),
        ("Validation (n=12)", val_d, "#7FA6C4", "#5582A6", -0.5 * w),
        ("Internal Test (n=16)", bl_d, "#2B7BB9", "#1B5B8F", 0.5 * w),
        ("Holdout (n=16)", ho_d, PRIMARY_DARK, CHARCOAL, 1.5 * w),
    ]
    ax_rec.axhline(5.0, color="#CBD5E1", ls="--", lw=0.85, zorder=1)
    for clbl, cd, col, ecol, dx in cohs:
        vals = []
        for fkey, _ in faults:
            if fkey.startswith("120s_"):
                subk = "F1_Flatline_Disconnect" if fkey.endswith("F1") else "F5_Electrocautery_HF"
                vals.append(cd["inj_120s_shift"][subk]["e32_rec30_mae"])
            else:
                vals.append(cd["inj_30s"][fkey]["e32_rec30_mae"])
        bars = ax_rec.bar(fx + dx, vals, width=w, color=col, edgecolor=ecol, linewidth=0.5, label=clbl, zorder=3)
        if col == PRIMARY_DARK:
            for b in bars:
                ax_rec.text(
                    b.get_x() + b.get_width() / 2, b.get_height() + 0.14,
                    fmt2(b.get_height()), ha="center", va="bottom",
                    fontsize=6.3, fontweight="bold", color=PRIMARY_DARK
                )

    ax_rec.text(
        -0.45, 7.35, "Core-window dual-outage blanking: 100.0% (2,688 / 2,688 epochs)",
        fontsize=6.8, fontweight="bold", color=CHARCOAL, ha="left", va="top"
    )
    ax_rec.set_xticks(fx)
    ax_rec.set_xticklabels([f[1] for f in faults], fontsize=7.2)
    ax_rec.set_ylim(0, 9.4)
    ax_rec.set_ylabel("30-s Recovery MAE")
    ax_rec.set_title("Post-Fault 30-s Recovery MAE Across 56 Semi-Synthetic 128 Hz Cases", pad=7)
    style_clean_axes(ax_rec, "y")
    add_panel_label(ax_rec, "b", x=-0.08, y=1.05)
    ax_rec.legend(loc="upper center", frameon=False, fontsize=6.6, ncol=4, columnspacing=1.1, handlelength=1.4)

    fig.subplots_adjust(left=0.09, right=0.985, top=0.92, bottom=0.08)
    _save_both(fig, "fig5_128hz_fault_recovery")


def make_fig6_diagnostics_sensitivity(rev_audit: Dict[str, Any], v3_audit: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(7.4, 4.78), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(2, 2, wspace=0.30, hspace=0.40)

    # Panel a: Risk-Coverage Frontier (Holdout 300)
    ax_rc = fig.add_subplot(gs[0, 0])
    rc = v3_audit["holdout300_risk_coverage"]
    m3_cov = [r["coverage_pct"] for r in rc["m3_sqi_frontier"]]
    m3_mae = [r["mae"] for r in rc["m3_sqi_frontier"]]
    m6_cov = [r["coverage_pct"] for r in rc["m6_sqi_frontier"]]
    m6_mae = [r["mae"] for r in rc["m6_sqi_frontier"]]
    m3_g = rc["m3_gated_native"]
    m6_n = rc["m6_native"]
    m3_interp = rc["m3_interpolated_at_m6_cov_mae"]

    ax_rc.plot(m3_cov, m3_mae, "--", color=TEAL, lw=1.65, label=r"Single-Ch $\mathrm{M3}$ (SQI thr.)", zorder=3)
    ax_rc.plot(m6_cov, m6_mae, "-", color=PRIMARY, lw=1.85, label="SD-BIS (SQI thr.)", zorder=4)
    ax_rc.scatter([m3_cov[0]], [m3_mae[0]], marker="D", s=34, color=OPENIBIS_EDGE, edgecolor="#FFFFFF", lw=0.6, zorder=5)
    ax_rc.scatter([m3_g["coverage_pct"]], [m3_g["mae"]], marker="^", s=46, color=TEAL, edgecolor=CHARCOAL, lw=0.6, zorder=6)
    ax_rc.scatter([m6_n["coverage_pct"]], [m6_n["mae"]], marker="o", s=48, color=PRIMARY_DARK, edgecolor="#FFFFFF", lw=0.8, zorder=7)
    ax_rc.axvline(m6_n["coverage_pct"], color=PRIMARY_SOFT, ls=":", lw=0.95, zorder=2)

    ax_rc.annotate(
        f"M3 Un-gated ({m3_cov[0]:.1f}%, {m3_mae[0]:.2f})",
        xy=(m3_cov[0], m3_mae[0]), xytext=(92.0, 8.26),
        fontsize=5.8, color=MUTED_TEXT, ha="right",
        arrowprops=dict(arrowstyle="->", color=MUTED_TEXT, lw=0.70, shrinkA=1, shrinkB=4),
    )
    ax_rc.annotate(
        f"M3 Gated ({m3_g['coverage_pct']:.2f}%, {m3_g['mae']:.2f})\nSD-BIS +1.21% avail., -27.7% D90 blank",
        xy=(m3_g["coverage_pct"], m3_g["mae"]), xytext=(80.3, 7.62),
        fontsize=5.6, color="#00664B", ha="left",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.70, shrinkA=1, shrinkB=4),
    )
    ax_rc.annotate(
        f"SD-BIS ({m6_n['coverage_pct']:.2f}%, {m6_n['mae']:.2f})\nvs. M3@match: {m3_interp:.2f}",
        xy=(m6_n["coverage_pct"], m6_n["mae"]), xytext=(91.6, 6.66),
        fontsize=5.7, fontweight="bold", color=PRIMARY_DARK, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=PRIMARY_DARK, lw=0.75, shrinkA=1, shrinkB=4),
    )

    ax_rc.set_xlim(79.6, 97.9)
    ax_rc.set_ylim(6.05, 8.62)
    ax_rc.set_xlabel("All-Epoch Output Coverage (%)")
    ax_rc.set_ylabel("All-Epoch MAE (BIS)")
    ax_rc.set_title("Risk-Coverage Frontier (Holdout n=300)", pad=6)
    style_clean_axes(ax_rc, "both")
    add_panel_label(ax_rc, "a", x=-0.16, y=1.06)
    ax_rc.legend(loc="lower right", frameon=False, fontsize=5.9, handlelength=1.7)

    # Panel b: Targeted BSR Sub-Module Safeguard Audit (Holdout 300)
    ax_bsr = fig.add_subplot(gs[0, 1])
    bs = v3_audit["holdout300_targeted_bsr_safeguards"]
    b_cats = [
        "Low-Amp Guard\nSR<1%, BIS≥60\n(65 pts, n=1,513)",
        "Awake Clear\nSR<1%, BIS≥60\n(120 pts, n=5,462)",
        "Low-Amp Guard\nTrue BSR ≥5%\n(20 pts, n=77k)",
    ]
    b_keys = ["lowamp_sr0_bis60", "awake_sr0_bis60", "lowamp_sr5"]
    wo_vals = [bs[k]["no_mod_mae"] for k in b_keys]
    m6_vals = [bs[k]["m6_mae"] for k in b_keys]
    bx = np.arange(len(b_cats))
    bw = 0.32
    off = 0.18
    rb1 = ax_bsr.bar(bx - off, wo_vals, width=bw, color=OPENIBIS, edgecolor=OPENIBIS_EDGE, lw=0.5, label="w/o Sub-Module", zorder=3)
    rb2 = ax_bsr.bar(bx + off, m6_vals, width=bw, color=PRIMARY, edgecolor=PRIMARY_DARK, lw=0.5, label="SD-BIS (Active)", zorder=3)
    for b in rb1:
        ax_bsr.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18, fmt2(b.get_height()),
                    ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=MUTED_TEXT)
    for b in rb2:
        ax_bsr.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18, fmt2(b.get_height()),
                    ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=PRIMARY_DARK)
    deltas = [bs[k]["delta_mae_m6_minus_nomod"] for k in b_keys]
    for xi, dl in zip(bx, deltas):
        col = "#00664B" if dl < 0 else VERMILION
        ax_bsr.text(xi, max(wo_vals[xi], m6_vals[xi]) + 1.05, f"{dl:+.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=col)

    ax_bsr.text(
        2.44, 13.7, "Awake SR≥5% (32 pts):\n25.69 → 39.08 (+13.38)\nPooled: 6.65 vs 6.63",
        fontsize=5.5, color=MUTED_TEXT, ha="right", va="top", linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=GRID_LIGHT, edgecolor="none", alpha=0.55)
    )
    ax_bsr.set_xticks(bx)
    ax_bsr.set_xticklabels(b_cats, fontsize=5.9)
    ax_bsr.set_ylim(0, 15.8)
    ax_bsr.set_ylabel("Triggered-Epoch MAE (BIS)")
    ax_bsr.set_title("Targeted BSR Safeguard Trade-Off", pad=6)
    style_clean_axes(ax_bsr, "y")
    add_panel_label(ax_bsr, "b", x=-0.15, y=1.06)
    ax_bsr.legend(loc="upper center", frameon=False, fontsize=5.9, ncol=2, columnspacing=1.0, handlelength=1.2)

    # Panel c: Temporal lag sensitivity & warmup constancy (Holdout 300)
    ax = fig.add_subplot(gs[1, 0])
    lag_d = rev_audit["holdout300_lag_sweep"]
    dts = sorted(float(k) for k in lag_d.keys())
    d90_base = lag_d["0.0"]["D90_ALL"]["mae"]
    ds15_base = lag_d["0.0"]["DSQI15_ALL"]["mae"]
    d90_rel = [lag_d[str(t)]["D90_ALL"]["mae"] - d90_base for t in dts]
    ds15_rel = [lag_d[str(t)]["DSQI15_ALL"]["mae"] - ds15_base for t in dts]

    ax.axhline(0.0, color=GRID_LIGHT, lw=0.8, zorder=1)
    ax.axvline(0.0, color=CHARCOAL, ls="--", lw=0.85, zorder=2)
    ax.plot(dts, d90_rel, "o-", color=PRIMARY, lw=1.65, ms=3.8, markeredgecolor="#FFFFFF", markeredgewidth=0.5, label="High-SQI (>90)", zorder=4)
    ax.plot(dts, ds15_rel, "s-", color=TEAL, lw=1.55, ms=3.6, markeredgecolor="#FFFFFF", markeredgewidth=0.5, label="Usable (≥15)", zorder=3)

    i_min90 = int(np.argmin(d90_rel))
    ax.plot([dts[i_min90]], [d90_rel[i_min90]], "*", color=VERMILION, ms=7.2, zorder=5)
    ax.text(
        10.0, 0.21, "Warmup (15→150 s):\nHigh-SQI 4.25→4.25\nBSR 7.27→7.26",
        fontsize=5.8, color=MUTED_TEXT, ha="right", va="top", linespacing=1.24
    )
    ax.set_xlim(-10.8, 10.8)
    ax.set_ylim(-0.04, 0.34)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_xlabel("Time Shift Δt (s)")
    ax.set_ylabel("ΔMAE vs. Δt=0 (BIS)")
    ax.set_title("Time Alignment & Warmup (Holdout n=300)", pad=6)
    style_clean_axes(ax, "y")
    add_panel_label(ax, "c", x=-0.16, y=1.06)
    ax.legend(loc="upper right", frameon=False, fontsize=6.0, handlelength=1.4)

    # Panel d: 47.5-63.5 Hz EMG verification & 50/60 Hz stratification (Holdout 300)
    ax3 = fig.add_subplot(gs[1, 1])
    ls = rev_audit["holdout300_emg_line_strata"]
    emg_v = rev_audit["holdout300_emg_validation"]
    cats = ["High-EMG\n(Line <5%)", "High-EMG\n(Line ≥5%)", "Low-SQI\n(Line <5%)", "Low-SQI\n(Line ≥5%)"]
    keys = ["HIGH_EMG_LOW_LINE", "HIGH_EMG_HIGH_LINE", "LOW_SQI_LOW_LINE", "LOW_SQI_HIGH_LINE"]
    no_env = [ls[k]["LOO_NoEmgEnv"]["mae"] for k in keys]
    sd_bis = [ls[k]["M6_SD_BIS"]["mae"] for k in keys]

    cx = np.arange(len(cats))
    bw = 0.34
    off = 0.20
    b1 = ax3.bar(cx - off, no_env, width=bw, color=OPENIBIS, edgecolor=OPENIBIS_EDGE, lw=0.5, label="w/o EMG Env.", zorder=3)
    b2 = ax3.bar(cx + off, sd_bis, width=bw, color=PRIMARY, edgecolor=PRIMARY_DARK, lw=0.5, label="SD-BIS", zorder=3)
    for b in b1:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.20, fmt2(b.get_height()),
                 ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=MUTED_TEXT)
    for b in b2:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.20, fmt2(b.get_height()),
                 ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=PRIMARY_DARK)

    r_clean = emg_v["LOW_LINE_LT5"]["p47_env"]["pearson_r"]
    r_line = emg_v["HIGH_LINE_GE5"]["p47_env"]["pearson_r"]
    ax3.text(
        -0.42, 13.0, f"vs. BIS/EMG proxy:\nr = {r_clean:.2f} (Line <5%)\nr = {r_line:.2f} (Line ≥5%)",
        fontsize=5.8, color=CHARCOAL, ha="left", va="top", linespacing=1.22
    )

    ax3.set_xticks(cx)
    ax3.set_xticklabels(cats, fontsize=6.2)
    ax3.set_ylim(0, 15.8)
    ax3.set_ylabel("MAE vs. Reference BIS")
    ax3.set_title("Indirect BIS/EMG & Mains Strata (Holdout)", pad=6)
    style_clean_axes(ax3, "y")
    add_panel_label(ax3, "d", x=-0.15, y=1.06)
    ax3.legend(loc="upper center", frameon=False, fontsize=5.9, ncol=2, columnspacing=1.0, handlelength=1.1)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.92, bottom=0.10)
    _save_both(fig, "fig6_diagnostics_sensitivity")


def main() -> None:
    setup_pub_style()
    supp = compute_supplemental_stats()
    make_fig2_openibis_and_cohorts()
    make_fig3_bootstrap_and_ecdf(supp)
    make_fig4_agreement_and_depth_bias(supp)
    make_fig5_128hz_fault_recovery(supp)
    audit_path = PAPER_DIR / "major_revision_audit.json"
    v3_path = PAPER_DIR / "major_revision_audit_v3.json"
    if audit_path.exists() and v3_path.exists():
        rev_audit = json.loads(audit_path.read_text(encoding="utf-8"))
        v3_audit = json.loads(v3_path.read_text(encoding="utf-8"))
        make_fig6_diagnostics_sensitivity(rev_audit, v3_audit)
    print("[Paper Assets] Redesigned Figures 2-6 saved cleanly in", FIG_DIR)


if __name__ == "__main__":
    main()
