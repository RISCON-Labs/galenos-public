# GALENOS Public Audit Harness & Verification Packs

**Open-source computational audit code and P7-sanitized aggregate verification artifacts for GALENOS Medical Research Group (RISCON Labs, Seoul, Republic of Korea).**

> **Scope & Safety Boundary:** Research software only — **not cleared for clinical use** (`0` IRB approvals, `0` MFDS/FDA regulatory clearances, `0` independent human clinical auditor sign-offs). This repository contains **zero raw patient records, zero medical images, zero clinical notes, and zero trained model weights**. All credentialed PhysioNet datasets (`BRSET 1.0.0`, `mBRSET v1.0`, `MIMIC-IV v3.1`, `eICU-CRD v2.0`) must be obtained directly from [PhysioNet](https://physionet.org/) under the PhysioNet Credentialed Health Data License 1.5.0 and DUA 1.5.0.

---

## Published Preprints & Permanent Archives (Wave-1)

| Study | Clinical Domain & Transfer | Fail-Closed Verdict | Zenodo Archive (Version / Concept DOI) | medRxiv Status |
| :--- | :--- | :--- | :--- | :--- |
| **Pack #01** (`I03`) | Diabetic Retinopathy: `BRSET 1.0.0` (internal tabletop) → `mBRSET v1.0` (pure zero-shot external handheld) | Internal **HOLD** / External **FAIL** (calibration collapse `O:E 1.9123`, `33/294` STDR FNs) | Version [`10.5281/zenodo.25403042`](https://doi.org/10.5281/zenodo.25403042) · Concept [`10.5281/zenodo.25403041`](https://doi.org/10.5281/zenodo.25403041) | `MEDRXIV/2026/370931` *(screening)* |
| **Pack #02** (`B02`) | ICU 24h Mortality: `MIMIC-IV v3.1` → `eICU-CRD v2.0` (62 unseen US hospitals) | **HOLD** (`region=West` rank reversal & slope `0.7527` **FAIL**; ICU 24h `HOLD` `0.947×` **FAIL**, safety-net claim withdrawn) | Version [`10.5281/zenodo.25403057`](https://doi.org/10.5281/zenodo.25403057) · Concept [`10.5281/zenodo.25403056`](https://doi.org/10.5281/zenodo.25403056) | `MEDRXIV/2026/370932` *(screening)* |

- **Author:** Byung Chul (Alex) Lee — ORCID [`0009-0009-6157-1839`](https://orcid.org/0009-0009-6157-1839) · Correspondence: `alex@risconlabs.com`
- **Public Audit Ledger:** [galenos.risconlabs.com/evidence/](https://galenos.risconlabs.com/evidence/) · [Fundus DR Brief](https://galenos.risconlabs.com/brief/fundus-dr/) · [ICU Transportability Brief](https://galenos.risconlabs.com/brief/sepsis-ards/)
- **PhysioNet Clause 8 / DUA Clause 9 Compliance:** Openly contributed to the research community in fulfillment of PhysioNet Credentialed Health Data License 1.5.0 Clause 8 and Data Use Agreement 1.5.0 Clause 9.

---

## Repository Contents

- `audit_lib/clinical_utility.py` — Logistic calibration slope/intercept/O:E, 15-bin ECE, patient/hospital-cluster bootstrap Decision-Curve Analysis (DCA), 3×3 selective-prediction (`HOLD`) enrichment, and DerSimonian-Laird random-effects AUROC meta-analysis.
- `audit_lib/p7_suppression.py` — Automated small-cell (`< 10`) primary and complementary differential-reconstruction disclosure-control auditor.
- `scripts/audit_gates_v2.py` — Fail-closed governance gate engine (`I03`, `B02`, `B03`) with 11 synthetic adversarial counterfactual tests.
- `scripts/offline_utility_kit.py` — Zero-PHI synthetic 2× byte-identical determinism verifier (`N=400`, 0 clinical records).
- `kits/i03-mbrset-camera-shift/` — Pre-locked pure zero-shot `mBRSET v1.0` evaluator (`eval_mbrset_zeroshot.py`, 8/8 synthetic counterfactuals) and GPU runner (`run_mbrset_zeroshot_gpu.py`, requiring credentialed local PhysioNet data).
- `verification-packs/` — Self-contained `P7`-sanitized aggregate evidence JSONs, official `CLAIM 2024` / `TRIPOD+AI 2024` / adapted Medical Algorithmic Audit CSV checklists, and BibTeX references for Packs #01 and #02.

---

## Quick Zero-PHI Verification (No Clinical Data Required)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m unittest tests/test_public_verification.py -v
```

This verifies:
1. `P7` disclosure-control hygiene (`0` unprotected human cells in `1..9`) across both deposited `public_aggregate_evidence.json` files.
2. Two consecutive byte-identical synthetic clinical-utility runs (`run1_sha256 == run2_sha256`).
3. `8/8` synthetic fail-closed counterfactuals in `kits/i03-mbrset-camera-shift/eval_mbrset_zeroshot.py`.

## Licensing

- Source code (`audit_lib/`, `scripts/`, `kits/`, `tests/`): **MIT License** (see `LICENSE`).
- Aggregate verification JSONs, checklists, and bibliographies (`verification-packs/`): **CC BY 4.0**.
