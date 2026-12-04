"""Generate publication-grade Supplementary Figure S1 for BSPC Supplementary Material.

Reads strictly from `major_revision_audit_v6.json` (Cases 6037 and 2043) and saves:
- `bis_reconstruction/paper_bspc/figures/figS1_bsr_root_cause.pdf`
- preview PNG in scratch `bspc_previews/figS1_bsr_root_cause.png`
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.paper_bspc.generate_paper_assets import (  # noqa: E402
    CHARCOAL,
    FIG_DIR,
    MUTED_TEXT,
    PAPER_DIR,
    PREVIEW_DIR,
    PRIMARY,
    TEAL,
    VERMILION,
    add_panel_label,
    setup_pub_style,
    style_clean_axes,
)

V6_PATH = PAPER_DIR / "major_revision_audit_v6.json"


def _to_nan(arr: list) -> np.ndarray:
    return np.asarray([np.nan if v is None else float(v) for v in arr], dtype=np.float64)


def make_fig_s1() -> None:
    setup_pub_style()
    v6 = json.loads(V6_PATH.read_text(encoding="utf-8"))
    traces = v6["supplementary_figS1_traces"]
    specs = [
        ("6037", "Case 6037 (Persistent Burst-Dominated Suppression)", ("a", "c", "e")),
        ("2043", "Case 2043 (Low OpenBSR & SR Lag)", ("b", "d", "f")),
    ]

    fig = plt.figure(figsize=(7.4, 5.75), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(3, 2, height_ratios=[1.15, 0.95, 0.95], hspace=0.36, wspace=0.22)

    for col, (cid_str, title_str, labels) in enumerate(specs):
        tr = traces[cid_str]
        t = np.asarray(tr["t_min"], dtype=np.float64)
        bis_ref = _to_nan(tr["bis_ref"])
        bis_m6 = _to_nan(tr["bis_m6"])
        bis_naw = _to_nan(tr["bis_noaw"])
        bis_bo = _to_nan(tr["bis_bothoff"])
        dev_sr = _to_nan(tr["dev_sr"])
        obsr = _to_nan(tr["openbsr_raw"])
        bsr_m6 = _to_nan(tr["bsr_m6"])
        c2 = _to_nan(tr["c2"])
        sig = _to_nan(tr["sigma"])
        b60 = np.asarray(tr["base60"], dtype=bool)

        # Row 0: BIS Index trajectories
        ax0 = fig.add_subplot(gs[0, col])
        for s0, s1 in _contiguous_spans(b60):
            ax0.axvspan(t[s0], t[s1], color="#FEF3C7", alpha=0.85, zorder=1)
        ax0.axhline(60.0, color="#DC2626", ls=":", lw=0.75, alpha=0.85, zorder=2)
        ax0.axhline(40.0, color=MUTED_TEXT, ls=":", lw=0.70, alpha=0.75, zorder=2)
        l_ref, = ax0.plot(t, bis_ref, color=CHARCOAL, ls="--", lw=1.15, label="Commercial BIS/BIS", zorder=4)
        l_naw, = ax0.plot(t, bis_naw, color=TEAL, ls="-", lw=1.25, label="w/o Awake Clear", zorder=4)
        l_bo, = ax0.plot(t, bis_bo, color=PRIMARY, ls="--", lw=1.0, label="Both BSR Guards OFF", zorder=5)
        l_m6, = ax0.plot(t, bis_m6, color=VERMILION, ls="-", lw=1.05, alpha=0.85, label="SD-BIS (Awake Clear ON)", zorder=3)
        ax0.set_ylim(15, 98)
        ax0.set_xlim(t[0], t[-1])
        if col == 0:
            ax0.set_ylabel("BIS Index")
            ax0.text(t[-1] - 0.15, 61.8, "BIS=60", fontsize=5.8, color="#DC2626", ha="right", va="bottom")
            ax0.text(t[-1] - 0.15, 41.5, "BIS=40", fontsize=5.8, color=MUTED_TEXT, ha="right", va="bottom")
        ax0.set_title(title_str, pad=7, fontsize=8.0)
        style_clean_axes(ax0, "both")
        add_panel_label(ax0, labels[0], x=-0.11 if col == 0 else -0.10, y=1.06)
        if col == 1:
            fig.legend(
                [l_ref, l_m6, l_naw, l_bo],
                ["Commercial BIS/BIS", "SD-BIS (Awake Clear ON)", "w/o Awake Clear", "Both BSR Guards OFF"],
                loc="upper center",
                bbox_to_anchor=(0.51, 0.992),
                ncol=4,
                frameon=False,
                fontsize=6.4,
                columnspacing=1.1,
                handlelength=1.7,
            )

        # Row 1: BSR comparison
        ax1 = fig.add_subplot(gs[1, col], sharex=ax0)
        for s0, s1 in _contiguous_spans(b60):
            ax1.axvspan(t[s0], t[s1], color="#FEF3C7", alpha=0.85, zorder=1)
        ax1.axhline(5.0, color=MUTED_TEXT, ls=":", lw=0.70, alpha=0.75, zorder=2)
        l_sr, = ax1.plot(t, dev_sr, color=CHARCOAL, ls="--", lw=1.1, label="Commercial BIS/SR", zorder=4)
        l_ob, = ax1.plot(t, obsr, color=PRIMARY, ls="-", lw=1.0, label="Raw OpenBSR", zorder=3)
        l_bm6, = ax1.plot(t, bsr_m6, color=VERMILION, ls="-", lw=0.95, alpha=0.9, label="SD-BIS Effective BSR", zorder=5)
        ax1.set_ylim(-1, 42)
        if col == 0:
            ax1.set_ylabel("BSR (%)")
        style_clean_axes(ax1, "both")
        add_panel_label(ax1, labels[1], x=-0.11 if col == 0 else -0.09, y=1.03)
        if col == 1:
            ax1.legend(
                [l_sr, l_ob, l_bm6],
                ["Commercial BIS/SR", "Raw OpenBSR", "SD-BIS Effective BSR"],
                loc="upper right",
                frameon=True,
                facecolor="#FFFFFF",
                edgecolor="none",
                framealpha=0.88,
                fontsize=5.8,
                handlelength=1.4,
            )

        # Row 2: Cortical spectral ratio C2 (left) and RMS amplitude sigma (right)
        ax2 = fig.add_subplot(gs[2, col], sharex=ax0)
        for s0, s1 in _contiguous_spans(b60):
            ax2.axvspan(t[s0], t[s1], color="#FEF3C7", alpha=0.85, zorder=1)
        l_c2, = ax2.plot(t, c2, color=PRIMARY, lw=1.05, label=r"Cortical $C_2$", zorder=4)
        ax2.axhline(-19.5, color=PRIMARY, ls=":", lw=0.70, alpha=0.75, zorder=2)
        ax2.set_ylim(-31, -3)
        if col == 0:
            ax2.set_ylabel(r"$C_2$ (dB)", color=PRIMARY)
            ax2.tick_params(axis="y", colors=PRIMARY)
        else:
            ax2.tick_params(axis="y", labelleft=False)
        ax2.set_xlabel("Relative Segment Time (min)")
        style_clean_axes(ax2, "x")
        add_panel_label(ax2, labels[2], x=-0.11 if col == 0 else -0.09, y=1.03)

        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.spines["left"].set_visible(False)
        ax2_r.spines["right"].set_color(VERMILION)
        ax2_r.spines["right"].set_linewidth(0.70)
        l_sg, = ax2_r.plot(t, sig, color=VERMILION, lw=0.80, alpha=0.80, label=r"2-s EEG RMS $\sigma$", zorder=3)
        ax2_r.set_ylim(0, 34)
        if col == 1:
            ax2_r.set_ylabel(r"RMS $\sigma$ ($\mu$V)", color=VERMILION, fontsize=7.5)
            ax2_r.tick_params(axis="y", colors=VERMILION, labelsize=6.8)
            ax2_r.legend(
                [l_c2, l_sg],
                [r"Cortical $C_2$ ($-19.5$ dB thr.)", r"2-s EEG RMS $\sigma$"],
                loc="upper right",
                frameon=True,
                facecolor="#FFFFFF",
                edgecolor="none",
                framealpha=0.90,
                fontsize=5.6,
                handlelength=1.3,
            )
        else:
            ax2_r.tick_params(axis="y", labelright=False, length=0)
            ax2_r.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.085, right=0.925, top=0.90, bottom=0.085)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "figS1_bsr_root_cause.pdf", bbox_inches="tight", pad_inches=0.05, facecolor="#FFFFFF")
    fig.savefig(PREVIEW_DIR / "figS1_bsr_root_cause.png", dpi=240, bbox_inches="tight", pad_inches=0.05, facecolor="#FFFFFF")
    plt.close(fig)
    print("Saved figS1_bsr_root_cause.pdf and preview PNG")


def _contiguous_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        while j < n and mask[j]:
            j += 1
        spans.append((i, j - 1))
        i = j
    return spans


if __name__ == "__main__":
    make_fig_s1()
