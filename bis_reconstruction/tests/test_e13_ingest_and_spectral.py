"""Unit tests for packet-accurate ingestion, dual-channel DSP, SFS Bispectrum, and SEF95."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bis_reconstruction.core.connor_reference import (
    blackman_psd_2s,
    openibis_full_trace,
    prepare_channel_base,
    spectral_components_from_mask,
)
from bis_reconstruction.core.ingest_timebase import (
    align_numeric_asof_and_nearest,
    stitch_dual_eeg_segments,
)
from bis_reconstruction.core.spectral_features import (
    COL_IDX,
    FLAG_BITS,
    compute_channel_quality_metrics,
    compute_direct_bispectrum_sfs,
    compute_dual_channel_cross_metrics,
    compute_sef95,
    extract_segment_features,
)


def test_connor_refactor_exact_invariance():
    """Verify refactored prepare_channel_base + spectral_components_from_mask match openibis_full_trace."""
    rng = np.random.default_rng(7)
    eeg = 20.0 * np.sin(2.0 * np.pi * 10.0 * np.arange(128 * 90) / 128.0) + rng.normal(0.0, 5.0, 128 * 90)
    eeg[25 * 128 : 40 * 128] = rng.normal(0.0, 1.0, 15 * 128)  # simulated suppression burst

    for mode in ("paper_simple", "openbsr"):
        tr = openibis_full_trace(eeg, suppression_source=mode, strict_matlab_trim=False)
        base = prepare_channel_base(eeg)
        m = base["sup_simple"]["bsr_map"] if mode == "paper_simple" else base["sup_open"]["bsr_map"]
        sp = spectral_components_from_mask(base["psd_raw"], base["saw_hit_all"], m, base["saw_filt"], False)
        for k_ref, k_sp in [("C1", "C1"), ("C2", "C2"), ("C3", "C3"), ("bad_mask", "bad_mask")]:
            f = np.isfinite(tr[k_ref])
            assert np.array_equal(f, np.isfinite(sp[k_sp]))
            assert np.allclose(tr[k_ref][f], sp[k_sp][f], atol=1e-12)


def test_bispectrum_qpc_discrimination():
    """Verify complex SFS detects quadratic phase coupling whereas magnitude-only SFS_abs is invariant."""
    fs = 128.0
    n_epochs = 90
    rng = np.random.default_rng(2026)

    def _build_qpc_signal(coupled: bool) -> np.ndarray:
        epochs = []
        for _ in range(n_epochs):
            t = np.arange(256) / fs
            phi1 = rng.uniform(0, 2 * np.pi)
            phi2 = rng.uniform(0, 2 * np.pi)
            phi3 = (phi1 + phi2) if coupled else rng.uniform(0, 2 * np.pi)
            sig = (
                25.0 * np.cos(2 * np.pi * 4.0 * t + phi1)
                + 25.0 * np.cos(2 * np.pi * 14.0 * t + phi2)
                + 20.0 * np.cos(2 * np.pi * 18.0 * t + (phi1 + phi2))
                + 25.0 * np.cos(2 * np.pi * 5.0 * t + phi1)
                + 25.0 * np.cos(2 * np.pi * 36.0 * t + phi2)
                + 20.0 * np.cos(2 * np.pi * 41.0 * t + phi3)
                + rng.normal(0.0, 0.5, 256)
            )
            epochs.append(sig)
        return np.stack(epochs, axis=0)

    def _sfs_from_epochs(ep_2s):
        w = np.blackman(256)
        f = np.fft.rfft(ep_2s * w, axis=1)[:, :128]
        bad = np.zeros(len(ep_2s), dtype=bool)
        saw = np.zeros(len(ep_2s), dtype=bool)
        filt = np.ones(128, dtype=np.float64)
        return compute_direct_bispectrum_sfs(f, bad, saw, filt, win=60)

    res_coupled = _sfs_from_epochs(_build_qpc_signal(coupled=True))
    res_uncoupled = _sfs_from_epochs(_build_qpc_signal(coupled=False))

    abs_diff = abs(float(np.mean(res_coupled["sfs_abs_sum"][60:]) - np.mean(res_uncoupled["sfs_abs_sum"][60:])))
    c_diff = float(np.mean(res_coupled["sfs_c_sum"][60:]) - np.mean(res_uncoupled["sfs_c_sum"][60:]))
    assert abs_diff < 0.05, f"Magnitude-only control should match closely, got diff={abs_diff}"
    assert c_diff > 0.4, f"Complex Bispectrum should detect phase coupling strongly, got diff={c_diff}"


def test_sef95_and_quality_metrics():
    """Verify SEF95 localization and deterministic physical quality markers."""
    fs = 128.0
    t = np.arange(256) / fs
    s10 = 30.0 * np.sin(2.0 * np.pi * 10.0 * t)
    s50 = 30.0 * np.sin(2.0 * np.pi * 50.0 * t)
    sflat = np.full(256, 12.34)
    raw = np.vstack([s10, s50, sflat])
    psd = blackman_psd_2s(raw)

    sef = compute_sef95(psd, 1, 60, df=0.5)
    assert 9.5 <= sef[0] <= 11.0, f"Expected SEF95 near 10 Hz for 10 Hz sine, got {sef[0]}"
    assert np.isnan(sef[2]), "Flatline after detrending should yield NaN SEF95"

    qm = compute_channel_quality_metrics(raw, psd)
    assert qm["spec_ent_05_47"][0] < 0.25, "Pure sine must have low spectral entropy"
    assert qm["line50_60_frac"][1] > 0.90, "50 Hz sine must register >90% line50_60_frac"
    assert qm["repeat_frac"][2] == 1.0 and qm["std_2s"][2] < 1e-9, "Flatline must trigger repeat_frac=1 & std=0"

    corr, pdiff = compute_dual_channel_cross_metrics(raw[:2], -raw[:2], psd[:2], psd[:2] * 10.0)
    assert np.allclose(corr, [-1.0, -1.0], atol=1e-6)
    assert np.allclose(pdiff, [10.0, 10.0], atol=1e-6)


def test_ingest_synthetic_microgap_and_macrogap():
    """Verify +0.119s micro-tick keeps single segment & exact PC clock, while +2.0s gap splits."""
    fs = 128.0
    dtstart = 1000.0
    recs1, recs2 = [], []
    # Build 90s continuous packets of 16 samples each:
    # - at t=30s (pkt 240), add +0.119s clock resync tick (micro-gap)
    # - at t=60s (pkt 480), add +2.0s real dropout (macro-gap)
    cur_dt = dtstart + 0.1
    t_all = 0
    for p in range(720):
        if p == 240:
            cur_dt += 0.119
        elif p == 480:
            cur_dt += 2.000
        tt = (np.arange(16) + t_all) / fs
        w1 = 20.0 * np.sin(2.0 * np.pi * 8.0 * tt)
        w2 = 15.0 * np.sin(2.0 * np.pi * 12.0 * tt)
        recs1.append({"dt": cur_dt, "val": w1})
        recs2.append({"dt": cur_dt, "val": w2})
        cur_dt += 16.0 / fs
        t_all += 16

    trk1 = SimpleNamespace(recs=recs1, srate=fs, unit="uV")
    trk2 = SimpleNamespace(recs=recs2, srate=fs, unit="uV")
    segs, meta = stitch_dual_eeg_segments(trk1, trk2, dtstart=dtstart, fs=fs, macro_gap_s=0.25)

    assert meta["e1_e2_exact_recs"] is True
    assert meta["n_micro_gaps"] == 1
    assert meta["n_macro_gaps"] == 1
    assert len(segs) == 2, f"Expected 2 segments split only at 2.0s gap, got {len(segs)}"

    s0 = segs[0]
    assert np.any(s0.micro_gap_in_30s), "Micro-gap at 30s must be flagged cleanly inside trailing 30s"
    # Before 30s (e.g. t_pc < 30.0) should NOT see micro_gap_in_30s; far after (>60s) wouldn't either
    assert not np.any(s0.micro_gap_in_30s[s0.t_pc < 29.0])

    # Extract full 74-column feature matrix & bit flags for segment 0
    tq = s0.t_pc
    trk_t = np.arange(0.0, 100.0, 1.0)
    trk_v = np.full_like(trk_t, 55.0)
    v_a, dt_a, v_n, _ = align_numeric_asof_and_nearest(tq, trk_t, trk_v)
    targets = {
        "bis": v_a,
        "bis_nearest": v_n,
        "dt_bis_asof": dt_a,
        "dev_sqi": v_a,
        "dev_sr": np.zeros_like(v_a),
        "dev_sr_nearest": np.zeros_like(v_a),
        "dev_emg": np.full_like(v_a, 30.0),
        "dev_sef": np.full_like(v_a, 12.0),
        "dev_totpow": np.full_like(v_a, 60.0),
    }
    x, flags = extract_segment_features(s0, targets)
    assert x.shape == (s0.n_epochs, len(COL_IDX))
    assert np.allclose(x[:, COL_IDX["bis"]], 55.0)
    assert np.all(np.isfinite(x[65:, COL_IDX["sfs_c_sum_ch1"]]))
    assert np.any((flags >> FLAG_BITS["micro_gap_in_30s"]) & 1)


if __name__ == "__main__":
    test_connor_refactor_exact_invariance()
    test_bispectrum_qpc_discrimination()
    test_sef95_and_quality_metrics()
    test_ingest_synthetic_microgap_and_macrogap()
    print("ALL E13 INGEST & SPECTRAL UNIT TESTS PASSED!")
