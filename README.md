# GALENOS Public Audit Harness & Verification Packs

[![Zero-PHI Verification CI](https://github.com/RISCON-Labs/galenos-public/actions/workflows/verify.yml/badge.svg)](https://github.com/RISCON-Labs/galenos-public/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Packs%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**Open-source computational audit code, P7-sanitized aggregate verification packs, and deterministic figure generators for GALENOS Medical Research Group (RISCON Labs, Busan, Republic of Korea).**

> **Scope & Safety Boundary:** Research software only — **not cleared for clinical use** (`0` IRB approvals, `0` MFDS/FDA regulatory clearances, `0` independent human clinical auditor sign-offs). This repository contains **zero raw patient records, zero medical images, zero ECG waveforms, zero clinical notes, and zero trained model weights**. All credentialed PhysioNet datasets (`BRSET 1.0.0`, `mBRSET v1.0`, `MIMIC-IV v3.1`, `eICU-CRD v2.0`, `MIMIC-IV-ECG 1.0`) must be obtained directly from [PhysioNet](https://physionet.org/) under the PhysioNet Credentialed Health Data License 1.5.0 and DUA 1.5.0.

---

## Published Preprints & Permanent Zenodo Archives (Wave-1 & Wave-2)

| Study | Clinical Domain & Evaluation Scope | Fail-Closed Verdict | Zenodo Archive (Version / Concept DOI) | medRxiv Status |
| :--- | :--- | :--- | :--- | :--- |
| **Pack #01** (`I03`) | Diabetic Retinopathy: `BRSET 1.0.0` (internal tabletop) → `mBRSET v1.0` (pure zero-shot external handheld) | Internal **HOLD** / External **FAIL** (calibration collapse `O:E 1.9123`, `33/294` STDR FNs) | Version [`10.5281/zenodo.25403042`](https://doi.org/10.5281/zenodo.25403042) · Concept [`10.5281/zenodo.25403041`](https://doi.org/10.5281/zenodo.25403041) | `MEDRXIV/2026/370931` *(screening)* |
| **Pack #02** (`B02`) | ICU 24h Mortality: `MIMIC-IV v3.1` → `eICU-CRD v2.0` (62 unseen US hospitals) | **HOLD** (`region=West` rank reversal & slope `0.7527` **FAIL**; ICU 24h `HOLD` `0.947×` **FAIL**, safety-net claim withdrawn) | Version [`10.5281/zenodo.25403057`](https://doi.org/10.5281/zenodo.25403057) · Concept [`10.5281/zenodo.25403056`](https://doi.org/10.5281/zenodo.25403056) | `MEDRXIV/2026/370932` *(screening)* |
| **Pack #03** (`B03`) | Electrocardiogram Scope & Attenuation: `MIMIC-IV-ECG 1.0` 12-lead vs Lead-I (`12,056` patients) + v3.3 Pre-Seal Confirmatory Protocol (`ECG_SEALED_B` + `PTB-XL Fold 10`) | **HOLD** (`y_mi` `-0.1981`, `y_lvh` `-0.0808` single-lead collapse; 100% automated ECG-cart labels; v3.3 confirmatory protocol locked in `kits/b03-ecg-utility-audit/PROTOCOL_v3_preseal.md`) | Version [`10.5281/zenodo.25406004`](https://doi.org/10.5281/zenodo.25406004) · Concept [`10.5281/zenodo.25406003`](https://doi.org/10.5281/zenodo.25406003) | `MEDRXIV/2026/370948` *(return requested for v3 upgrade)* |
| **Pack #04** (`G01`) | Rare Disease Genomics (v3.4 Journal Upgrade): Within-Gene HPO Annotation Convergence (`13` Rankers, `n=1,874` matched, Common 61-Gene + Paired-37 DiD + Vocab-Fixed) & 40-Gene `ClinGen VCEP` Binary/3-Class VUS-Aware & 37-Gene PVS1 Audit | Common-61 within-index gain `+53.03~+65.04 pp` (`99.2%` vocab-fixed; `2.18%->87.38%` exact-term match) · 20-gene held-out ACMG-28 `70.10%` grouped concordance at `8.80%` ref-VUS P/LP vs 3-class safe `40.60%–49.13%` · 37-gene PVS1 `1,763` fires (`7` B/LB, `4` LP) | Version [`10.5281/zenodo.25406006`](https://doi.org/10.5281/zenodo.25406006) · Concept [`10.5281/zenodo.25406005`](https://doi.org/10.5281/zenodo.25406005) · v3.4 archive in `evidence/p4-rare19-v3/` | `MEDRXIV/2026/370949` *(return requested; v3.4 ready)* |

- **Author:** Byung Chul (Alex) Lee — ORCID [`0009-0009-6157-1839`](https://orcid.org/0009-0009-6157-1839) · Correspondence: `alex@risconlabs.com`
- **Citation Metadata:** See [`CITATION.cff`](CITATION.cff) (or click **"Cite this repository"** in GitHub).
- **Public Audit Ledger:** [galenos.risconlabs.com/evidence/](https://galenos.risconlabs.com/evidence/) · [Fundus DR Brief](https://galenos.risconlabs.com/brief/fundus-dr/) · [ICU Transportability Brief](https://galenos.risconlabs.com/brief/sepsis-ards/) · [ECG Scope Brief](https://galenos.risconlabs.com/brief/ecg-waveform/) · [Rare Genomics Brief](https://galenos.risconlabs.com/brief/rare-genomics/)
- **PhysioNet Clause 8 / DUA Clause 9 Compliance:** Openly contributed to the research community in fulfillment of PhysioNet Credentialed Health Data License 1.5.0 Clause 8 and Data Use Agreement 1.5.0 Clause 9.

---

## Repository Contents

- `audit_lib/clinical_utility.py` — Logistic calibration slope/intercept/O:E, 15-bin ECE, patient/hospital-cluster bootstrap Decision-Curve Analysis (DCA), 3×3 selective-prediction (`HOLD`) enrichment, and DerSimonian-Laird random-effects AUROC meta-analysis.
- `audit_lib/p7_suppression.py` — Automated small-cell (`< 10`) primary and complementary differential-reconstruction disclosure-control auditor.
- `scripts/audit_gates_v2.py` — Fail-closed governance gate engine (`I03`, `B02`, `B03`) with 11 synthetic adversarial counterfactual tests (`evidence/v2-governance/`).
- `scripts/offline_utility_kit.py` — Zero-PHI synthetic 2× byte-identical determinism verifier (`N=400`, 0 clinical records).
- `scripts/generate_wave1_v2_figures.py` & `scripts/generate_wave2_v2_figures.py` — Zero-reinference scripts reproducing all 12 publication-grade 300-DPI figures directly from `verification-packs/*/public_aggregate_evidence.json`.
- `scripts/run_p4_journal_benchmark.py`, `scripts/run_p4_v32_p0_controls.py`, `scripts/generate_p4_v3_figures.py`, & `scripts/build_p4_v3_package.py` — Complete deterministic Pack #04 v3.4 rare-disease phenotype convergence (13 rankers, paired-37 DiD, vocabulary-fixed, exact-term overlap) and 40-gene ClinGen (binary Platt, 3-class VUS-aware multinomial/ordinal, exact integer oracle Pareto, 37-gene PVS1) benchmark, figure, and audit suite (`evidence/p4-rare19-v3/`).
- `kits/b03-ecg-utility-audit/PROTOCOL_v3_preseal.md` — Pre-registered v3.3 confirmatory protocol locking Stage A (`DEV_TRAIN`/`DEV_VAL` isolation, `K=5` `df=4` spline `D1`, external public commit freeze) and Stage B (joint `O_EXCL` lock over `ECG_SEALED_B` `11,987` subjects + `PTB-XL Fold 10` `2,198` records, `aVF`/`aVL` channel-swap verification, Bonferroni `97.5%` hierarchical gates).
- `kits/i03-mbrset-camera-shift/` — Pre-locked pure zero-shot `mBRSET v1.0` evaluator (`eval_mbrset_zeroshot.py`, 8/8 synthetic counterfactuals) and GPU runner (`run_mbrset_zeroshot_gpu.py`, requiring credentialed local PhysioNet data).
- `kits/b03-vitaldb-transfer-kit/` — Zero-egress perioperative Lead-I/Lead-II transfer kit (`vitaldb_transfer_kit.py`, 2× byte-identical synthetic smoke verified; `0` real VitalDB runs).
- `verification-packs/` — Self-contained `P7`-sanitized aggregate evidence JSONs, official `CLAIM 2024` / `TRIPOD+AI 2024` / `GA4GH` / adapted Medical Algorithmic Audit CSV checklists, and BibTeX references for Packs #01–#04.

---

## Quick Zero-PHI Verification & 12-Figure Reproduction (No Clinical Data Required)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m unittest tests/test_public_verification.py -v
python3 scripts/audit_gates_v2.py --self-test
python3 kits/b03-vitaldb-transfer-kit/vitaldb_transfer_kit.py --synthetic-smoke
python3 scripts/generate_wave1_v2_figures.py
python3 scripts/generate_wave2_v2_figures.py
```

This verifies:
1. `P7` disclosure-control hygiene (`0` unprotected human cells in `1..9`) across all 4 deposited `public_aggregate_evidence.json` files.
2. Two consecutive byte-identical synthetic clinical-utility runs (`run1_sha256 == run2_sha256`).
3. `8/8` synthetic fail-closed counterfactuals in `kits/i03-mbrset-camera-shift/eval_mbrset_zeroshot.py` and `11/11` adversarial counterfactual traps in `scripts/audit_gates_v2.py --self-test`.
4. Deterministic synthetic perioperative quality-gate verification in `kits/b03-vitaldb-transfer-kit/vitaldb_transfer_kit.py`.
5. Zero-reinference reproduction of all 12 publication figures (`figures_out/`) from archived `P7`-sanitized aggregate JSONs.

## Licensing

- Source code (`audit_lib/`, `scripts/`, `kits/`, `tests/`): **MIT License** (see [`LICENSE`](LICENSE)).
- Aggregate verification JSONs, checklists, and bibliographies (`verification-packs/`, `evidence/v2-governance/`): **CC BY 4.0**.
