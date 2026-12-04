# SD-BIS Reproducibility Package (BSPC Submission)

This package accompanies the manuscript *"Fault-Tolerant Dual-Channel White-Box Bispectral Index Estimation with Strict Channel Decoupling"* submitted to *Biomedical Signal Processing and Control*.

## 1. Package Contents & Data Access
- **`requirements.txt`**: Minimal pinned runtime dependencies (`numpy==2.0.2`, `scipy==1.13.1`, `vitaldb==1.7.2`, `psutil==7.1.3`; `vitaldb` is also vendored offline under `../../../vendor/vitaldb-wheel/`).
- **`reproducibility_manifest.json`** (byte-identical to `../reproducibility_manifest.json`): Exact **1,399 case IDs** and parallel **1,399 unique VitalDB `subjectid`s** (`658` Calibration, `141` Validation, `300` Internal Test, `300` Holdout; zero cross-cohort overlap), **56 end-to-end 128 Hz waveform case IDs**, locked `e32_config.json` hyperparameters, **15 SHA256 module/config hashes**, and reference workstation hardware specs (`12th Gen Intel Core i5-12400`, 32 GB RAM).
- **`verify_reproducibility.py`**: Single-command deterministic DSP, SHA256 lock, white-box unit test, and cohort/subject disjointness verifier.
- **Clinical Waveforms**: Raw `.vital` recordings and `clinical_data.csv` are publicly distributed via PhysioNet / VitalDB (<https://physionet.org/content/vitaldb/1.0.0/>; tracks `BIS/EEG1_WAV`, `BIS/EEG2_WAV`, `BIS/BIS`, `BIS/SQI`, `BIS/SR`, `BIS/EMG`).

## 2. Offline Single-Command Verification (No `.vital` Downloads Required)
From the repository root (`OPENIBS/`), run:

```bash
python bis_reconstruction/paper_bspc/reproducibility_package/verify_reproducibility.py
```

This verifies in one command:
1. **Exact DSP Specification Parity**: 0.65 Hz 2nd-order causal Butterworth HPF, linear detrending, 256-point Blackman FFT ($\Delta f = 0.5\,\mathrm{Hz}$), 47.5–63.5 Hz EMG / 50–60 Hz line bins, and Connor 2025 OpenBSR (1.0-s 128-point Blackman FFT).
2. **SHA256 Lock Integrity**: Exact match of all 15 frozen core Python modules and JSON configs against `bis_reconstruction/configs/e32_config.json`.
3. **All 9 E13 & E32 White-Box Unit Tests**: Strict zero-cross-channel decoupling, bitwise unmodified single-channel passthrough, swap isomorphism, P0 emergency stop, and `p47` envelope cautery freeze.
4. **Manifest Parity & Disjointness**: Byte-identical manifests, `1,399/1,399` unique `caseid`s, `1,399/1,399` unique `subjectid`s, `56` 128 Hz audit IDs, and informational check of local workstation `mtime` freeze order (skipped/non-fatal on extracted archives or clones where filesystem timestamps are not preserved). Note that SHA256 hashes guarantee exact code/config identity across runs, whereas local `2026-11-18` workstation filesystem timestamps are non-notarized local audit logs rather than external third-party pre-registration or signed Git commits.

## 3. Verifying `caseid`–`subjectid` Mapping Against Public VitalDB Metadata & Re-Running Full Audits
Once PhysioNet/VitalDB `clinical_data.csv` and raw `.vital` files are mounted locally (read-only):

```bash
python -c "import json; from pathlib import Path; from bis_reconstruction.core.io_loader import load_subject_map; man = json.loads(Path('bis_reconstruction/paper_bspc/reproducibility_package/reproducibility_manifest.json').read_text()); sm = load_subject_map(Path('/path/to/vitaldb/clinical_data.csv')); assert all(sm[c] == s for k in man['cohort_caseids'] for c, s in zip(man['cohort_caseids'][k], man['cohort_subjectids'][k])); print('1,399 VitalDB subjectids confirmed.')"
python bis_reconstruction/paper_bspc/run_major_revision_audits.py
python bis_reconstruction/paper_bspc/run_v3_revision_audits.py
python bis_reconstruction/paper_bspc/run_v4_presubmission_audit.py
python bis_reconstruction/paper_bspc/run_v5_outage_and_bsr_check.py
python bis_reconstruction/paper_bspc/run_v6_final_submission_audit.py
python bis_reconstruction/paper_bspc/generate_paper_assets.py
python bis_reconstruction/paper_bspc/generate_supplementary_assets.py
```

## 4. Prospective Clinical BSR Recommendation
For prospective clinical use beyond the frozen Holdout validation configuration, `bsr_awake_clear_enabled` should be set to `False` in a new prospective config release based on the patient-level suppression risk audit documented in Section 3.2 and Section 4 of the manuscript; `e32_config.json` remains unmodified here to preserve Holdout audit immutability.
