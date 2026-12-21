# CHAI Applied Model Card: Frozen 12-Lead & Single-Lead ECG Waveform Benchmark Suite (`GALENOS ECG v3.8`)

> **RESEARCH-ONLY RETROSPECTIVE BENCHMARK ARTIFACT — NOT AN FDA/CE/MFDS-CLEARED MEDICAL DEVICE OR LIVE CLINICAL DECISION SUPPORT TOOL**

**CHAI Governance Alignment:** Coalition for Health AI (CHAI) Applied Model Card & Academic Medical Center (AMC) AI Governance Standard (2025–2026) | **Reporting Standard:** TRIPOD+AI (BMJ 2024)  
**Document Version:** `v1.0` (`2026-12-21`) | **Maintainer:** Byung Chul Lee, GALENOS Medical Research Group, RISCON Labs (`alex@risconlabs.com`, ORCID `0009-0009-6157-1839`)

---

## 1. Model Identity, Cryptographic Versioning & Regulatory Status

| Governance Attribute | Verified Institutional Record |
| :--- | :--- |
| **Artifact Name & Release Schema** | `5-Model 12-Lead/Lead-I Ensemble` & `Matched XResNet1D` (`galenos-b03-ecg-sealed-b-ptbxl10-v3.8`) |
| **Regulatory & Clinical Status** | **Research-Only Retrospective Benchmark Artifact** (`0` FDA 510(k)/De Novo/PMA, `0` EU MDR CE, `0` Korean MFDS clearances; `0` prospective clinical trials) |
| **Pre-Seal Public Git Commit** | `4f4df31a92281a28e3e8fdddc0b512d45e5b279b` (`https://github.com/RISCON-Labs/galenos-public`, MIT License; Zenodo Concept DOI `10.5281/zenodo.25406003`) |
| **Stage B Public Receipt SHA-256** | `52ba6040ac132a7996f82e0f8be693a2195f2bdcce783a8677e9f496cc4c5369` (`completed_utc: 2026-12-21T00:26:03Z`; Stage A Frozen Checkpoint Manifest SHA-256: `b251ad65036828dc99f123cb6c3122a6acca4c1ff22f9f1e0c077b8280eb5a6d`) |
| **Architecture Summary** | **1) `5-Model 12-Lead/Lead-I Ensemble`:** Spans 5 distinct 1D/time-frequency neural architecture families (`MultiScaleSEResNet1D`, `ConvNeXt1DSE`, `BiGRUAttResNet1D` [plus mortality-specialized `MortBiGRU_Spec`], `InceptionTime1DSE`, and dual-branch `MortSpectro2D_Spec`; 6 frozen 12-lead neural checkpoints total, augmented for 12-lead 1-year mortality by `LightGBM` and `CatBoost` over `144` pure-waveform biomarkers) paired with a 3-backbone Lead-I counterpart (`MultiScaleSEResNet1D`, `BiGRUAttResNet1D`, `InceptionTime1DSE`).<br/>**2) `Matched XResNet1D`:** Single-network 1D residual comparator trained identically on 12-lead and Lead-I waveforms (`0` EHR inputs) to isolate spatial lead-loss from ensemble size.<br/>**3) Nonlinear Age+Sex Comparator (`D1`):** L2-regularized logistic regression using a 5-knot Harrell restricted cubic spline on age (`K = 5` knots at `{5th, 27.5th, 50th, 72.5th, 95th}` development percentiles; `4` spline basis terms), binary sex, and `4` spline-by-sex interaction terms (`9` non-intercept predictors), compared against pure 12-lead waveform (`D2`) and combined 12-lead waveform + Age+Sex RCS (`D3`). |
| **Required Input Signal Contract** | Native `500-Hz` 10-second (`5,000 × 12`, `120,000`-byte format-16 WFDB) resting 12-lead ECG scaled dynamically to physical millivolts, remapped by `.hea` lead name to `[I, II, III, aVR, aVF, aVL, V1..V6]`, verified via Einthoven-Goldberger identities (`< 0.02 mV`), and block-averaged `500 → 100 Hz`. |

---

## 2. Intended Institutional Evaluation Use vs. Prohibited Uses

| Scope Category | Operational Boundary for Hospital Governance Committees |
| :--- | :--- |
| **Intended Institutional Evaluation Use** | **Air-Gapped Retrospective Offline Validation Only:** Hospital-hosted (`--network=none`), IRB-exempt or IRB-approved retrospective statistical evaluation on de-identified native `500-Hz` 10-second resting 12-lead hospital ECG archives to test (a) single-lead spatial attenuation on cardiologist-adjudicated diagnoses and (b) incremental 1-year mortality prediction and local recalibration over demographic and clinical covariates. |
| **Explicitly Prohibited Uses** | **1. Live Clinical Triage or Bedside Alerting:** Never connect to PACS/EMR live order streams or real-time emergency/inpatient triage.<br/>**2. Acute MI, Ischemia, or Structural Rule-Out:** Never use 12-lead or Lead-I outputs to exclude myocardial infarction, unstable angina, or left ventricular hypertrophy.<br/>**3. Outpatient Wearable Substitution:** Resting supine hospital Lead-I results do not generalize to ambulatory patches or smartwatches with motion artifacts and dry-electrode drift.<br/>**4. Automated Treatment Modification:** Never initiate, withhold, or titrate medications, anticoagulation, or invasive procedures from model scores. |

---

## 3. Development & Evaluation Data Provenance

All cohorts are strictly de-duplicated at the patient level. A global cross-corpus overlap check across **7 linked Beth Israel Deaconess Medical Center (BIDMC) PhysioNet releases (`368,206` unique subjects)** quarantined `278` official `MIMIC-CXR` test-overlap patients from all ECG development splits and verified `0` subject overlap across development, prior burned holdout (`n = 12,056`, permanently locked with zero re-inference), and the untouched internal reserve.

| Cohort Partition | Source Archive & Official DOI | Scale (Unique Patients) | Reference Outcome Provenance & Ascertainment Caveats |
| :--- | :--- | :---: | :--- |
| **Model Fitting & Early Stopping** (`DEV_TRAIN`) | `MIMIC-IV-ECG 1.0` (`doi:10.13026/4nqg-sb35`) + `MIMIC-IV v3.1` (`doi:10.13026/kpb9-mt58`) | `48,000` ECGs (`42,100` fit + `5,900` early stop; `1`/patient) | Automated ECG-cart text labels (9 targets) + recorded 1-year mortality (`0` exposure of `DEV_VAL` during backbone or GBDT training). |
| **Unseen Calibration & Cutoff Split** (`DEV_VAL`) | `MIMIC-IV-ECG 1.0` + `MIMIC-IV v3.1` | `12,000` ECGs (`12,000` patients) | Strictly unseen by base learners; used solely to fit stacking weights, affine temperature scalers, `D3` combination weights, and `90th`-percentile epistemic deferral cutoff (`tau_epi_90 = 0.7049`). |
| **`External PTB-XL Fold 10 n = 2,198`** *(Confirmatory Family 1)* | `PTB-XL v1.0.3` (`doi:10.13026/kfzx-aw45`, stratified benchmark test Fold 10; `500 Hz`) | `2,198` ECGs (`1,904` unique patients; **zero-shot**) | **`100%` human-validated** 12-lead clinical SCP annotations (`validated_by_human == True`; dual-reviewer `second_opinion == True` in `3.1%` [`68/2,198`]). **No survival follow-up.** Dynamic `aVF/aVL` header remapping passed Einthoven-Goldberger on `100.00%` (`2,198/2,198`, p99 residual `0.0003 mV`). |
| **`Internal Reserve Cohort n = 11,987`** *(Confirmatory Family 2)* | `MIMIC-IV-ECG 1.0` + `MIMIC-IV v3.1` (odd hash parity reserve; `500 Hz`) | `11,987` ECGs (`11,987` unique patients; **single-shot**) | Diagnostic labels are **automated ECG-cart statements** (not cardiologist gold). Recorded 1-year all-cause mortality (`974` deaths; eligible denominator P7-masked) links BIDMC & Massachusetts vital records up to 1 year post-last discharge; **blank `dod` is coded as assumed 1-year survivor** (potential right-censoring bias for unlinked outpatient ECGs or out-of-state deaths). Einthoven-Goldberger pass `>99.9%` (p99 `0.0156 mV`). |

---

## 4. Quantitative Performance, Subgroup Fairness & Unfiltered Limitations

### 4.1 Primary Confirmatory Results (`2,000`-Replicate Patient-Cluster Bootstrap, Bonferroni `97.5%` CIs)

| Confirmatory Cohort & Endpoint | Model / Comparator | Primary Metric (`97.5%` Bonferroni CI) | Paired Difference / Secondary Calibration & DCA | Gate Verdict |
| :--- | :--- | :---: | :--- | :---: |
| **`External PTB-XL Fold 10 n = 2,198`**<br/>Myocardial Infarction (`pos = 415`, `18.88%`) | `5-Model 12-Lead/Lead-I Ensemble`<br/>`Matched XResNet1D` | `12L 0.9186` → `1L 0.7920`<br/>`12L 0.9100` → `1L 0.7715` | **`ΔAUROC -0.1267`** (`-0.1557` to `-0.0973`); AUPRC `0.7652 → 0.4736`<br/>**`ΔAUROC -0.1384`** (`-0.1705` to `-0.1053`); AUPRC `0.7416 → 0.4484` | **CONFIRMED**<br/>*(Lead-I Loss)* |
| **`External PTB-XL Fold 10 n = 2,198`**<br/>Left Ventricular Hypertrophy (`pos = 177`, `8.05%`) | `5-Model 12-Lead/Lead-I Ensemble`<br/>`Matched XResNet1D` | `12L 0.9327` → `1L 0.8523`<br/>`12L 0.9172` → `1L 0.8452` | **`ΔAUROC -0.0804`** (`-0.1090` to `-0.0523`); AUPRC `0.6422 → 0.4456`<br/>**`ΔAUROC -0.0720`** (`-0.1050` to `-0.0379`); AUPRC `0.6179 → 0.4310` | **CONFIRMED**<br/>*(Lead-I Loss)* |
| **`External PTB-XL Fold 10 n = 2,198`**<br/>AF / Flutter Control (`pos = 157`, `7.14%`) | `5-Model 12-Lead/Lead-I Ensemble`<br/>`Matched XResNet1D` | `12L 0.9811` → **`1L 0.9771`** (`0.9571`–`0.9924`)<br/>`12L 0.9795` → `1L 0.9761` | **`ΔAUROC -0.0040`** (`-0.0139` to `+0.0040`); AUPRC `0.9305 → 0.9161`<br/>**`ΔAUROC -0.0033`** (`-0.0125` to `+0.0035`); Macro-9 `0.9357 → 0.8895` | **CONFIRMED**<br/>*(Preserved)* |
| **`Internal Reserve Cohort n = 11,987`**<br/>Recorded 1-Yr Mortality (`974` deaths; `n_elig` P7-masked) | `D3`: 12L ECG + Age+Sex 5-Knot RCS<br/>`D2`: Pure 12L ECG (`0` demographics)<br/>`D1`: Nonlinear Age+Sex 5-Knot RCS | **`0.8359`** (`0.8210` to `0.8499`)<br/>**`0.8221`** (`0.8066` to `0.8367`)<br/>**`0.7530`** (`0.7355` to `0.7700`) | **`ΔAUROC (D3-D1) +0.0829`** (`+0.0683` to `+0.0976`); **`ΔBrier -0.0063`** (`-0.0078` to `-0.0048`; `0.0630` vs `0.0693`); `D3` slope `0.9344`, O:E `1.0098`, ECE `0.0069`; **Modeled DCA `D3 > D1` at `6/6` thresholds (`0.02–0.30`)**, peak `ΔNB +0.0159` at `pt = 0.10`. *(Internal MI `12L→1L`: `-0.2062`; LVH: `-0.0747`)* | **CONFIRMED**<br/>*(Incremental)* |

### 4.2 Demographic Subgroup Fairness & Calibration Heterogeneity (`Internal Reserve Cohort n = 11,987`)

| Demographic Stratum | Total `n` *(P7-Controlled)* | `D1` Age+Sex RCS AUROC | `D2` Pure 12L ECG AUROC | `D3` Combined AUROC | `D3` Brier / 15-Bin ECE | `D3` Cal. Slope / O:E Ratio | 12L MI / AF-Flutter AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sex: Female** | `MASKED_P7` | `0.7811` | `0.8307` | **`0.8484`** | `0.0535` / `0.0072` | `0.9885` / `0.9601` | `0.9506` / `0.9833` |
| **Sex: Male** | `MASKED_P7` | `0.7192` | `0.8124` | **`0.8206`** | `0.0735` / `0.0160` | `0.8840` / `1.0532` | `0.9345` / `0.9855` |
| **Sex: Other / Unknown** | `MASKED_P7` | `MASKED_P7` | `MASKED_P7` | `MASKED_P7` | `MASKED_P7` | `MASKED_P7` | `MASKED_P7` |
| **Age: `< 55` years** | `5,062` | `0.6820` | `0.8111` | **`0.8218`** | `0.0225` / `0.0046` | `1.0323` / **`1.1423`** | `0.9410` / `0.9772` |
| **Age: `55–72` years** | `3,974` | `0.5727` | `0.7891` | **`0.7893`** | `0.0608` / `0.0107` | `1.0761` / `1.0331` | `0.9419` / `0.9790` |
| **Age: `>= 73` years** | `2,951` | `0.6173` | `0.7201` | **`0.7280`** | `0.1355` / `0.0265` | **`0.8136`** / `0.9722` | `0.9267` / `0.9811` |

*Note: Integer counts in Sex strata and mortality denominators in Age strata are masked under P7 (`< 10`) complementary disclosure control to block subtraction reconstruction of small unknown-sex or unlinked-mortality cells. Notice elderly (`>= 73` years) logistic calibration slope attenuation (`D3` slope `0.8136`; pure-waveform `D2` slope `0.7532`, O:E `1.2470`) and `< 55` years under-prediction (`O:E 1.1423`).*

> **HIGHLIGHTED RISK & KNOWN-FAILURE DISCLOSURE BOX (CMIO GOVERNANCE ANCHOR)**
> 1. **Zero External Mortality Validation:** `PTB-XL` contains no survival follow-up; 1-year mortality results derive solely from a single US tertiary academic center (`BIDMC`). External multi-center mortality transportability and comparison against clinical covariates (HR, QRS, QTc, comorbidities) remain unproven.
> 2. **Severe External Zero-Shot Probability Calibration Drift (`O:E 0.21` to `3.57`):** On zero-shot `External PTB-XL Fold 10 n = 2,198`, uncalibrated observed-to-expected (`O:E`) ratios ranged from **`0.21`** (sinus bradycardia `12L O:E 0.2086`; prolonged QT `1L XResNet1D 0.2094`, `12L Ensemble 0.2736`) and **`0.61`** (LVH `0.6144`) to **`1.15`** (MI `1.1463`), **`1.89`** (RBBB `1.8901`), and **`3.57`** (composite abnormal ECG `3.5728`, Brier `0.3707`, 15-bin ECE `0.4076`). **Mandatory local logistic recalibration** on a separated hospital split is required prior to any probability or DCA interpretation.
> 3. **Negative Selective-Abstention Result Disclosed Verbatim:** Pre-locked epistemic-plus-quality deferral (`tau_epi_90 = 0.7049`, `10.3%` deferred) showed **`+25.7%` higher Brier error** (`0.0772` in deferred vs `0.0614` in decided records) and higher observed mortality across all risk bands (`2.60% vs 1.75%`, `11.85% vs 8.76%`, `33.64% vs 31.66%`), yet produced **neutral binary threshold-0.10 error enrichment (`0.99×` [`0.9886×`]; counterfactual error `0.2066` vs `0.2090`; Decided AUROC `0.8368` vs `0.8359` overall)**. This abstention rule is **not** claimed as an effective binary clinical triage filter.

---

## 5. Pre-Defined Pause / De-Adoption Triggers for Hospital Retrospective Pilots

| Trigger Domain | Quantitative Threshold | Mandatory Institutional Governance Action |
| :--- | :---: | :--- |
| **1. Lead-Header / Einthoven Physics Gate** | Pass rate **`< 98.0%`** (`MAD >= 0.02 mV`) | **Immediate Pipeline `STOP` before inference:** Inspect WFDB `.hea` channel order (`aVF` vs `aVL`) and ADC gain/unit (`/mV`) scaling. |
| **2. Raw 500-Hz Signal Artifact Surge** | `SIGNAL_HOLD` rate **`> 15.0%`** | **Pipeline `PAUSE`:** Audit ECG archive export filters for flatline leads (`std < 0.01 mV` in `>=2` leads) or amplifier-rail clipping (`>= 9.9 mV` / `> 15 mV`). |
| **3. Subgroup Calibration Attenuation** | Post-recalibration slope **`< 0.70`** or `O:E` outside **`[0.80, 1.25]`** | **Stratum `HOLD`:** Suspend probability and DCA claims for affected subgroup (mandatory check on elderly `>= 73` years and sex strata with `>= 50` events). |
| **4. Null Incremental Utility Over Clinical Baseline** | Paired `95%` CI lower bound **`<= 0.00`** vs local clinical baseline | **De-Adopt & Publish `NULL`/`FAIL`:** Prohibit post-hoc weight retuning; proceed directly to hospital-led negative-result reporting under Partner Charter Clause 4. |
| **5. Privacy / Small-Cell Suppression Gate** | Any exposed cell **`1 <= count < 10`** or active network route | **Immediate Security `STOP`:** Quarantine output artifact, purge unmasked file inside hospital enclave, and notify CISO / Privacy Officer. |
