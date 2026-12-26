# GALENOS Public Audit Harness, Verification Packs & Hospital Partner Kit

[![Zero-PHI Verification CI](https://github.com/RISCON-Labs/galenos-public/actions/workflows/verify.yml/badge.svg)](https://github.com/RISCON-Labs/galenos-public/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Packs%20%26%20Docs-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**Open-source computational audit code, disclosure-controlled (`P7 < 10`) aggregate verification packs, zero-egress hospital validation kits, and deterministic figure generators for GALENOS Medical Research Group (RISCON Labs, Busan, Republic of Korea).**

> **Scope & Safety Boundary:** Research software only — **not cleared for clinical use** (`0` IRB approvals, `0` MFDS/FDA/CE regulatory clearances, `0` live clinical decision support deployments). This repository contains **zero raw patient records, zero medical images, zero ECG waveforms, zero clinical notes, and zero trained model weights**. All credentialed PhysioNet datasets (`BRSET 1.0.0`, `mBRSET v1.0`, `MIMIC-IV v3.1`, `eICU-CRD v2.0`, `MIMIC-IV-ECG 1.0`) must be obtained directly from [PhysioNet](https://physionet.org/) under the PhysioNet Credentialed Health Data License 1.5.0 and DUA 1.5.0; public rare-disease datasets (`GA4GH Phenopacket Store`, `HPO` releases, `ClinGen VCEP` catalog) must be obtained from their respective upstream open repositories.

---

## Hospital CMIO & CISO Turnkey Partner Kit (`2027` Specialized Hospital Collaboration)

For institutional AI Governance Boards, Chief Medical Information Officers (CMIOs), Chief Information Security Officers (CISOs), and Cardiology Principal Investigators evaluating a **hospital-hosted, zero-egress 4-week retrospective offline validation study**:

- [`docs/partner-kit-2027/CHAI_APPLIED_MODEL_CARD_ECG_v1.pdf`](docs/partner-kit-2027/CHAI_APPLIED_MODEL_CARD_ECG_v1.pdf) ([Markdown](docs/partner-kit-2027/CHAI_APPLIED_MODEL_CARD_ECG_v1.md)) — Standardized **CHAI Applied Model Card** detailing frozen release digests, intended retrospective scope vs. prohibited clinical uses, training/evaluation cohort provenance, Sex & Age subgroup calibration, and unfiltered failure disclosures (zero external mortality validation; external zero-shot diagnostic calibration drift `O:E 0.21–3.57`; negative `10.3%` selective-abstention binary error enrichment `0.99×`).
- [`docs/partner-kit-2027/CISO_INFOSEC_DATASHEET_v1.pdf`](docs/partner-kit-2027/CISO_INFOSEC_DATASHEET_v1.pdf) ([Markdown](docs/partner-kit-2027/CISO_INFOSEC_DATASHEET_v1.md)) — **CISO Security & Privacy Review Sheet** (`0 bytes` PHI/waveform/embedding egress, dual-layer `--network=none` + Python socket monkeypatch isolation, non-root read-only container hardening, HIPAA `45 CFR § 164.514`, GDPR Art. 89, Korean PIPA alignment, and `P7 < 10` complementary small-cell suppression).
- [`docs/partner-kit-2027/HOSPITAL_4WEEK_RETROSPECTIVE_PROTOCOL_AND_IRB_BRIEF_v1.pdf`](docs/partner-kit-2027/HOSPITAL_4WEEK_RETROSPECTIVE_PROTOCOL_AND_IRB_BRIEF_v1.pdf) ([Markdown](docs/partner-kit-2027/HOSPITAL_4WEEK_RETROSPECTIVE_PROTOCOL_AND_IRB_BRIEF_v1.md)) — **Hospital-Led 4-Week Retrospective Validation Protocol & IRB Synopsis** (Hospital Cardiology PI data custody & Lead/Corresponding ICMJE Authorship, `USD 0` fee, hospital name-use lock, unilateral PI clinical veto, and unconditional negative-result publication guarantee).
- [`kits/b03-ecg-utility-audit/partner_offline_kit/`](kits/b03-ecg-utility-audit/partner_offline_kit/) — **Zero-Egress Offline Partner Smoke Harness & CycloneDX 1.5 SBOM** (`Dockerfile.offline`, `SBOM.cdx.json`, pure Python 3 stdlib `offline_wfdb_smoke_validator.py`, and `run_offline_smoke.sh` verifying runtime socket blocking, dynamic `aVF/aVL` WFDB header remapping, Einthoven-Goldberger physical invariance, `P7 < 10` complementary masking, and `2×` byte-identical determinism in `~2s`).

```bash
bash kits/b03-ecg-utility-audit/partner_offline_kit/run_offline_smoke.sh
```

---

## Preprints, Confirmatory Evaluations & Technical Reports

| Study | Clinical Domain & Evaluation Scope | Empirical Findings & Governance Verdict | Public Archive / Evidence Path | Preprint Status |
| :--- | :--- | :--- | :--- | :--- |
| **High Discrimination Masks Calibration Collapse, Sight-Threatening False Negatives, and Decision-Curve Reversal Under Handheld Fundus Shift: An Internal (BRSET) and Zero-Shot External (mBRSET) Audit of Selective Diabetic Retinopathy Screening** (`v3.3`) | Diabetic Retinopathy: `BRSET 1.0.0` (internal tabletop, `n = 2,557` patients / `4,878` images) → `mBRSET v1.0` (external handheld zero-shot, `n = 5,164` images) | Internal **HOLD** (Nikon `19.07%` vs Canon `8.67%` abstention gap; negative HOLD=Refer ΔNB) / External **FAIL** (zero-shot AUROC `0.9299` masks calibration collapse `O:E 1.9123`, `15-bin ECE 0.0842`, `33/294` [`11.22%`] confident STDR FNs, and DCA sign reversal) | [Aggregate evidence](verification-packs/pack01-brset-mbrset-v33/) · [`kits/i03-fundus-dr-audit/`](kits/i03-fundus-dr-audit/) · Zenodo `v3.3` [`10.5281/zenodo.25515382`](https://doi.org/10.5281/zenodo.25515382) (Concept [`25403041`](https://doi.org/10.5281/zenodo.25403041)) | Zenodo `v3.3` live · Prepared for *Int. J. Med. Inform.* (`USD 0` Subscription Route); prior `MEDRXIV/2026/370931` declined at screening 2026-12-22 (`FAQ#computational-papers`) |
| **Resolving Regional Missingness Failure and Entropy-Based Selective Triage Cannot Overcome Academic-to-Community Base-Rate Calibration Shift in Multi-Hospital ICU Mortality Transfer: A Fail-Closed Audit and Exploratory Remediation Study (MIMIC-IV to eICU-CRD)** (`v3.1`) | ICU 24h Mortality: `MIMIC-IV v3.1` → `eICU-CRD v2.0` (62 unseen US hospitals, 45,036 stays; `SEALED_BUCKET_A` 60,254 stays 100% unopened) | Stage 2 v4.2 **HOLD** (West rank reversal `-0.0169`, slope `0.7527`; ICU HOLD `0.947×` withdrawn). Stage 3 exploratory `v4.3.1` fixes West (`+0.0009`, all-West `0.8368`, slope `0.8170`) & pure `H(p)` triage (`7.55×`/`13.83×`, 10%-budget missed deaths `55.29→39.06` & `30.42→15.85/1k`, West burden `-68.8%`, beats composite `u_v43`), yet halts (`HOLD_DO_NOT_OPEN_BUCKET_A`, 0 reserve rows read) as ICU zero-shot `O:E 0.7798 < 0.80` (`D22 0.480/0.290`); separated Level-1 hospital intercept passes `10/10` both (`O:E 0.9987/1.0033`, `ECE 0.0043/0.0039`). | [Aggregate evidence](verification-packs/pack02-eicu-62h-v3/) · [`kits/b02-eicu-v43-remediation/`](kits/b02-eicu-v43-remediation/) · Zenodo `v3.1` [`10.5281/zenodo.25516103`](https://doi.org/10.5281/zenodo.25516103) (Concept [`25403056`](https://doi.org/10.5281/zenodo.25403056)) | Zenodo `v3.1` live · Prepared for *JAMIA* (`USD 0` Subscription Route); prior `MEDRXIV/2026/370932` declined at screening 2026-12-22 (`FAQ#computational-papers`) |
| **Spatial Diagnostic Attenuation From 12-Lead to Single-Lead (Lead I) Electrocardiography and Prespecified Internal 1-Year Recorded Mortality Evaluation: A Two-Stage Confirmatory Study on PTB-XL and MIMIC-IV-ECG** (`v3.3`) | 12-Lead to Lead-I Spatial ECG Attenuation (`PTB-XL Fold 10`, `n = 2,198` human-reviewed ECGs) & Prespecified Internal 1-Year Recorded Mortality (`MIMIC-IV-ECG` untouched reserve, `n = 11,987`) | External Lead-I attenuation confirmed in 5-architecture ensemble & matched `XResNet1D` (MI `−0.1267`, LVH `−0.0804`; AF/flutter preserved `0.9771`; `100%` Einthoven pass after dynamic `aVF/aVL` remap; external `O:E 0.21–3.57` drift). Internal recorded 1-yr mortality `0.8359` vs nonlinear Age+Sex `0.7530` (`+0.0829`, Brier `−0.0063`; `0` external mortality validation; `10.3%` deferral neutral at `0.99×` binary error). | Pre-seal commit `4f4df31a` · Stage B receipt [`kits/b03-ecg-utility-audit/stage_b_public_evidence/`](kits/b03-ecg-utility-audit/stage_b_public_evidence/) · Zenodo `v3.3` [`10.5281/zenodo.25514422`](https://doi.org/10.5281/zenodo.25514422) (Concept [`25406003`](https://doi.org/10.5281/zenodo.25406003)) | Zenodo `v3.3` live · Prepared for *J. Electrocardiol.* (`USD 0` Subscription Route); prior `MEDRXIV/2026/370948` declined at screening 2026-12-22 (`FAQ#computational-papers`) |
| **Decomposing Common-Gene Cross-Release Effects in Rare-Disease Phenotype Prioritization and Reference-VUS Classification Trade-Offs Across 40 ClinGen Genes** (`v3.5`) | Rare Disease Genomics: Order-Independent Deduplicated HPO Cross-Release Benchmark (`13` re-implemented rankers, `n = 1,777` matched `2024–2025`, `61` common genes `n = 633` + `112` absent genes [`108` entering v2026-09-01] + Paired-37 DiD) & 40-Gene `ClinGen VCEP` Binary/3-Class VUS-Aware & 37-Gene PVS1 Audit | Common-61 net cross-release effect `+53.31` to `+65.07 pp` (`99.2%` vocab-fixed; Paired-37 DiD `+1.89 pp [−9.35, +13.54]`; `2.48% → 86.78%` exact-term match on 24 common genes without pre-cutoff cases). Held-out 20-gene ACMG-28 `70.10%` grouped concordance at `8.80%` ref-VUS→P/LP vs 3-class safe `40.60%–49.13%` (exact integer oracle ceiling `48.85%–56.57%`); 37-gene PVS1 `1,763` fires (`93.87%` ref P/LP, `7` B/LB). | [`evidence/p4-rare19-v3/`](evidence/p4-rare19-v3/) · Zenodo `v3.5` [`10.5281/zenodo.25515041`](https://doi.org/10.5281/zenodo.25515041) (Concept [`25406005`](https://doi.org/10.5281/zenodo.25406005)) | Zenodo `v3.5` live Permanent Technical Report; prior `MEDRXIV/2026/370949` declined at screening 2026-12-22 (`FAQ#computational-papers`) |

- **Author:** Byung Chul (Alex) Lee — GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea · ORCID [`0009-0009-6157-1839`](https://orcid.org/0009-0009-6157-1839) · Correspondence: `alex@risconlabs.com`
- **Citation Metadata:** See [`CITATION.cff`](CITATION.cff).
- **PhysioNet Clause 8 / DUA Clause 9 Compliance:** Openly contributed to the research community in fulfillment of PhysioNet Credentialed Health Data License 1.5.0 Clause 8 and Data Use Agreement 1.5.0 Clause 9.

---

## Repository Contents

- `docs/partner-kit-2027/` — CHAI Applied Model Card, CISO InfoSec Datasheet, and Hospital-Led 4-Week Retrospective Validation Protocol & IRB Synopsis (Markdown + PDF + `MANIFEST.sha256`).
- `kits/b02-eicu-v43-remediation/` — Track B02 Phase 2a exploratory remediation harness (`run_eicu_v43_phase2a.py`, `train_resnet_subproc.py`, `PROTOCOL_v43_phase2a.md`, standalone figure reproducer `build_pack02_v3_package.py`) and unit/counterfactual suite (`tests/test_b02_eicu_v43_phase2a.py`).
- `kits/b03-ecg-utility-audit/` — Pre-sealed Stage A protocol & SHA-256 manifest (`PROTOCOL_v3_preseal.md`, `SHA256SUMS_PRE_SEAL.txt`, `phase3_ecg_confirmatory_v3.py`, `test_ptbxl_lead_swap.py`), v3.3 publication & figure builders, P7-clean Stage B confirmatory evidence (`stage_b_public_evidence/`), and zero-egress offline hospital smoke kit (`partner_offline_kit/`).
- `scripts/run_p4_journal_benchmark.py`, `scripts/run_p4_v32_p0_controls.py`, `scripts/generate_p4_v3_figures.py`, & `scripts/build_p4_v3_package.py` — End-to-end deterministic pipeline for the rare-disease phenotype-prioritization report v3.5 (`--galenos-root /path/to/data_root` or `GALENOS_ROOT` environment variable; reproduces all JSONs, figures, tables, and 165 numerical/SHA-256 anchors in `evidence/p4-rare19-v3/` once upstream open HPO/Phenopacket/ClinGen archives are placed under `raw_public/rare19_v2/`).
- `audit_lib/` — Calibration slope/intercept/O:E, 15-bin ECE, cluster-bootstrap DCA, selective-prediction (`HOLD`) enrichment, random-effects meta-analysis (`clinical_utility.py`), fixed-budget clinical workload & probability-entropy triage (`clinical_workload.py`), and `P7 < 10` primary + complementary differential-suppression verifier (`p7_suppression.py`).
- `scripts/audit_gates_v2.py` & `scripts/offline_utility_kit.py` — Fail-closed governance gate engine (`11/11` adversarial counterfactuals) and zero-PHI `2×` determinism verifier.
- `kits/i03-mbrset-camera-shift/` & `kits/b03-vitaldb-transfer-kit/` — Handheld retinal camera-shift evaluator and perioperative WFDB synthetic smoke kit.
- `verification-packs/` — `P7`-sanitized aggregate evidence JSONs, checklists, and BibTeX bibliographies for the four studies above.

---

## Quick Zero-PHI Verification (No Clinical Data Required)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m unittest tests/test_public_verification.py -v
python3 scripts/audit_gates_v2.py --self-test
python3 kits/b03-vitaldb-transfer-kit/vitaldb_transfer_kit.py --synthetic-smoke
bash kits/b03-ecg-utility-audit/partner_offline_kit/run_offline_smoke.sh
python3 scripts/generate_wave1_v2_figures.py
python3 scripts/generate_wave2_v2_figures.py
```

### Rare-Disease Phenotype-Prioritization Report v3.5: Full Clean Regeneration (Requires Open Upstream HPO / Phenopacket / ClinGen Archives)

```bash
export GALENOS_ROOT=/path/to/galenos_data_root
python3 scripts/run_p4_journal_benchmark.py --galenos-root "$GALENOS_ROOT"
python3 scripts/run_p4_v32_p0_controls.py --galenos-root "$GALENOS_ROOT"
python3 scripts/generate_p4_v3_figures.py --galenos-root "$GALENOS_ROOT"
python3 scripts/build_p4_v3_package.py --galenos-root "$GALENOS_ROOT"
```

---

## Licensing

- **Source Code & Executable Scripts** (`audit_lib/`, `scripts/`, `kits/**/*.py`, `kits/**/*.sh`, `kits/**/Dockerfile*`, `tests/`): **MIT License** (see [`LICENSE`](LICENSE)).
- **Aggregate Verification JSONs, Protocols, Model Cards, CISO/IRB Briefs, Checklists, Figures & Bibliographies** (`docs/`, `evidence/`, `verification-packs/`, `kits/**/PROTOCOL*.md`, `kits/**/stage_b_public_evidence/`, `kits/**/partner_smoke_receipt.json`): **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
