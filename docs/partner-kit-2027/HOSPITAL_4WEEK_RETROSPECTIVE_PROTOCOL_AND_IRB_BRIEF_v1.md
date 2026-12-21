# Hospital-Led 4-Week Retrospective Offline ECG Validation Protocol & IRB Synopsis (`v1.0`)

> **RESEARCH-ONLY RETROSPECTIVE BENCHMARK ARTIFACT — NOT AN FDA/CE/MFDS-CLEARED MEDICAL DEVICE OR LIVE CLINICAL DECISION SUPPORT TOOL**

**Prepared For:** Chief of Cardiology, Chief Medical Information Officer (CMIO), Chief Research Information Officer (CRIO), and Institutional Review Board (IRB) / AI Governance Committee  
**Baseline Reference Artifact:** `5-Model 12-Lead/Lead-I Ensemble` & `Matched XResNet1D` (Pre-Seal Commit `4f4df31a92281a28e3e8fdddc0b512d45e5b279b`; Canonical Stage B Receipt SHA-256 `52ba6040ac132a7996f82e0f8be693a2195f2bdcce783a8677e9f496cc4c5369`)  
**Reporting Framework:** TRIPOD+AI (BMJ 2024) | **Study Classification:** Retrospective, Non-Interventional, De-Identified Offline Validation (`0` Patient Contact, `0` Data Egress)

---

## 1. Scientific Rationale, Governance & ICMJE Authorship Structure

In pre-sealed confirmatory testing (`4f4df31a92281a28e3e8fdddc0b512d45e5b279b`), compressing native `500-Hz` 12-lead hospital ECGs to Lead I on **`External PTB-XL Fold 10 n = 2,198`** (`1,904` patients; `100%` human-validated SCP statements) substantially degraded myocardial infarction (`ΔAUROC -0.1267`, `0.9186 → 0.7920`; `Matched XResNet1D` `-0.1384`) and left ventricular hypertrophy (`ΔAUROC -0.0804`, `0.9327 → 0.8523`; `Matched XResNet1D` `-0.0720`) discrimination while preserving atrial fibrillation/flutter (`Lead-I AUROC 0.9771`, `ΔAUROC -0.0040`). On **`Internal Reserve Cohort n = 11,987`**, combining 12-lead ECG voltages with a 5-knot restricted cubic spline (RCS) of age and sex (`D3`, `AUROC 0.8359`) outperformed nonlinear age and sex alone (`D1`, `0.7530`; `ΔAUROC +0.0829`, `ΔBrier -0.0063`, positive modeled DCA net benefit at `6/6` thresholds `0.02–0.30`), yet revealed **three critical gaps** motivating independent hospital validation: (1) **zero external mortality validation** (`PTB-XL` lacks survival follow-up), (2) **wide zero-shot cross-hospital probability calibration drift (`O:E 0.21` to `3.57`)** plus elderly (`>= 73` years) slope attenuation (`0.8136`), and (3) **lack of clinical ECG/EHR covariate baselines** (HR, QRS, QTc, comorbidities) and neutral binary threshold-0.10 abstention enrichment (`0.99×`).

- **Full Hospital PI Control & Lead/Corresponding Authorship:** The Partner Hospital Cardiology Principal Investigator (PI) retains **100% study governance, local cohort custody, statistical audit authority, and First / Lead and Corresponding Authorship (ICMJE)** on any resulting manuscript.
- **Strict Zero-Data-Transfer Role of RISCON Labs:** RISCON Labs supplies only the frozen open-source container (`MIT` license) and pre-registered scoring scripts, receiving **zero raw ECG waveforms, zero patient identifiers, zero embeddings, and zero row-level exports**.

---

## 2. Five Non-Negotiable Partner Charter Protections

| Charter Clause | Binding Institutional Protection for the Partner Hospital |
| :--- | :--- |
| **1. Strict Anti-Marketing & Name Lock** | RISCON Labs is strictly prohibited from using the hospital's name, seal, department, or investigator names in any press release, website, fundraising deck, or commercial material without separate prior written institutional consent. |
| **2. Zero Raw / Derived PHI Egress** | All waveform decoding and model inference run inside the hospital's air-gapped enclave (`--network=none` + runtime Python socket block). Only P7-masked (`count < 10` suppressed) aggregate summary statistics approved by the hospital Privacy Officer may ever enter a joint manuscript. |
| **3. Unilateral Hospital PI Clinical Veto** | The Hospital Cardiology PI, CMIO, or CISO holds unilateral authority to issue a `HOLD` or `STOP` order at any milestone without penalty, cure period, or external counter-approval. |
| **4. Unconditional Negative-Result (`NULL`/`FAIL`) Publication** | If the frozen models fail discrimination, subgroup calibration, or incremental utility over clinical covariates (`NULL` or `FAIL`), RISCON Labs unconditionally guarantees zero interference with—and full technical support for—hospital-led publication of the negative results without post-hoc weight retuning. |
| **5. `USD 0` Licensing & Evaluation Cost** | `USD 0` software fee, `USD 0` licensing cost, zero procurement obligation, and zero commercial tie-in. Hospital uses existing internal research VM/workstation resources (`< 30 minutes` single-shot GPU/CPU compute for `2,000–10,000` ECGs). |

---

## 3. Concrete 4-Week Turnkey Milestone Plan

| Week | Lead Owner(s) | Operational Activities & Verification Deliverables | Exit Gate |
| :---: | :--- | :--- | :--- |
| **Week 1** | Hospital CISO / IT Security & Cardiology PI | 1) Execute offline security & physics smoke harness (`shasum -a 256 -c MANIFEST.sha256 && bash run_offline_smoke.sh`, `< 3 seconds`, `0` internet).<br/>2) Submit Retrospective De-Identified Secondary-Use IRB Exemption / Expedited Synopsis (Section 6).<br/>3) Lock local inclusion/exclusion criteria and `20% / 80%` patient-disjoint recalibration/test split seed prior to waveform access. | CISO `EXIT=0` sign-off + IRB exemption/approval letter |
| **Week 2** | Hospital Research Data Engineer | 1) Extract de-identified native `500-Hz` 10-second resting 12-lead ECGs (`>= 2,000` unique adults, index ECG per patient) inside hospital storage.<br/>2) Run pre-inference WFDB `.hea` dynamic lead-name remapper (`aVF/aVL` check), Einthoven-Goldberger residual check (`< 0.02 mV`), and raw 500-Hz physical-mV `SIGNAL_HOLD` scan (`0` model forward passes). | Einthoven-Goldberger pass **`>= 98.0%`** & `SIGNAL_HOLD <= 15.0%` |
| **Week 3** | Hospital Biostatistician / Cardiology Fellow | 1) Fit two-parameter affine logistic recalibration (intercept + slope) strictly on the `20%` local calibration split (`>= 400` patients) without updating neural weights.<br/>2) Run **single-shot frozen inference** (`5-Model 12-Lead/Lead-I Ensemble` & `Matched XResNet1D`) once on the locked `80%` confirmatory test split (`>= 1,600` patients).<br/>3) Compare against (a) nonlinear 5-knot RCS Age+Sex (`D1`) and (b) **Expanded Clinical Covariate Baseline** (Age + Sex + ECG-cart HR, QRS, QTc + coded heart failure, CKD, diabetes, prior MI/CAD). | Single-shot locked JSON receipt (`2,000` patient-cluster bootstraps) |
| **Week 4** | Chief of Cardiology, Cardiology PI & CMIO | 1) Audit P7-masked (`< 10`) aggregate tables: discrimination, post-recalibration slope/O:E, patient-level DCA (`pt ∈ [0.02, 0.30]`), and Sex/Age (`<55`, `55–72`, `>=73`) subgroup fairness.<br/>2) Hospital PI adjudicates final `PASS` / `HOLD` / `FAIL` verdict and selects target cardiology/informatics journal. | Privacy Officer P7 sign-off + PI manuscript decision |

---

## 4. Pre-Specified Co-Primary Endpoints & Sample-Size Target

- **Sample-Size Target (`N >= 2,000` Unique Adult Patients, `1` Index Resting 12-Lead ECG/Patient):** Partitioned deterministically by hashed patient ID into a **`20%` Local Recalibration Split (`n >= 400`)** and an **`80%` Single-Shot Confirmatory Test Split (`n >= 1,600`)**, targeting `>= 120–150` 1-year all-cause mortality events and `>= 100` adjudicated MI/LVH cases in the test split (`> 90%` power at Bonferroni two-sided `alpha = 0.025` [`97.5%` CIs] to detect `|ΔAUROC| >= 0.03`).
- **Co-Primary Endpoint Family A (Adjudicated 12-Lead → Lead-I Spatial Attenuation & Rhythm Control):** Using cardiologist-adjudicated or clinical/echocardiographic reference labels on the `80%` test split, confirm paired `ΔAUROC (Lead-I - 12-Lead)` upper `97.5%` CI `< -0.03` for MI and LVH across both `5-Model 12-Lead/Lead-I Ensemble` and `Matched XResNet1D`, while AF/flutter `ΔAUROC` `97.5%` CI remains within `(-0.03, +0.03)` with Lead-I lower `97.5%` CI `>= 0.90`.
- **Co-Primary Endpoint Family B (External 1-Year Mortality Utility Over Age+Sex & Clinical Covariates):** On the `80%` test split with verified vital-status follow-up, evaluate whether locally recalibrated frozen 12-lead ECG + covariates improves 1-year mortality discrimination (`ΔAUROC` lower `97.5%` CI `> +0.015`), lowers Brier score (`ΔBrier` upper `97.5%` CI `< 0.0`), maintains calibration slope within `0.85–1.15`, and increases modeled patient-level DCA net benefit (`pt ∈ [0.02, 0.30]`) over both `D1` (5-knot Age+Sex RCS) and the **Expanded Clinical Covariate Baseline** (Age, Sex, HR, QRS, QTc, comorbidities).

---

## 5. Pre-Specified Pause, Failure & Stop Criteria

| Condition Observed During Local Execution | Mandatory Study Action |
| :--- | :--- |
| Pre-inference Einthoven-Goldberger physical pass rate (`< 0.02 mV`) **`< 98.0%`** or raw `SIGNAL_HOLD > 15.0%` | **`PAUSE` Before Model Inference:** Audit WFDB export script for channel-order permutation (`aVF/aVL`) or gain/unit mismatch; do not run neural weights on corrupted signals. |
| Post-recalibration subgroup calibration slope **`< 0.70`** or `O:E` outside **`[0.80, 1.25]`** (notably Age `>= 73` years) | **Mandatory Subgroup `HOLD` Disclosure:** Flag stratum miscalibration prominently in primary results; prohibit uniform risk-threshold claims across age strata. |
| Paired `ΔAUROC` lower `95%` CI **`<= 0.00`** or modeled DCA `ΔNB <= 0.00` vs Expanded Clinical Covariate Baseline | **Declare Transparent `NULL` / `FAIL` Result:** Zero weight retuning permitted; publish negative external transportability finding under Hospital PI leadership. |
| Any P7 small-cell leakage (`1 <= count < 10` or back-calculable complement) in summary tables | **Immediate Privacy `BLOCK`:** Reject export until recursive P7 suppression passes (`0` small cells). |

---

## 6. Copy-Pasteable IRB Protocol Synopsis Block (Exempt / Expedited Secondary Research)

> **IRB PROTOCOL SYNOPSIS — RETROSPECTIVE DE-IDENTIFIED OFFLINE ECG VALIDATION**  
> **Title:** External Validation of Single-Lead Spatial ECG Attenuation and Incremental 1-Year Mortality Prediction Over Clinical Covariates Using a Frozen Air-Gapped Deep-Learning Benchmark  
> **Design & Regulatory Status:** Retrospective, non-interventional secondary analysis of existing hospital ECG waveforms and structured EHR records. The evaluated software (`GALENOS ECG v3.8`, commit `4f4df31a92281a28e3e8fdddc0b512d45e5b279b`) is a frozen research benchmark, not a cleared medical device, and produces zero real-time or clinician-facing outputs.  
> **Study Population:** Existing archived resting 10-second `500-Hz` 12-lead ECGs from `>= 2,000` unique adults (`age >= 18` years; earliest index ECG per patient) with linked historical diagnostic/echocardiographic adjudications and 1-year vital-status follow-up. Zero prospective recruitment and zero patient contact.  
> **Privacy, De-Identification & Zero-Egress Controls:** Prior to analysis, hospital research IT strips direct identifiers (names, MRNs, exact dates shifted or converted to elapsed days-to-event) inside a hospital-controlled workspace. Model execution runs inside an unprivileged, read-only, network-disabled container (`docker run --network=none --read-only --user 10001:10001`) with runtime Python socket blocking. **Zero raw waveforms, patient-level rows, or embeddings ever leave hospital infrastructure.** Any external manuscript tables report only aggregate statistics enforcing strict small-cell suppression (`counts < 10` masked as `"<10"` with complementary subtraction masking).  
> **Waiver of Informed Consent & Exemption Rationale:** Meets criteria for minimal-risk secondary research on existing de-identified / hospital-held clinical records (`45 CFR 46.104(d)(4)` / GDPR Art. 89(1) / Korean PIPA Art. 28-2): research involves no clinical intervention or care alteration, poses zero physical or privacy egress risk, and could not practicably be conducted with retrospective re-contact across thousands of historical ECGs.
