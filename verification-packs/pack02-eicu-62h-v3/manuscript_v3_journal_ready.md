# Resolving Regional Missingness Failure and Entropy-Based Selective Triage Cannot Overcome Academic-to-Community Base-Rate Calibration Shift in Multi-Hospital ICU Mortality Transfer: A Fail-Closed Audit and Exploratory Remediation Study (MIMIC-IV to eICU-CRD)

**Author:** Byung Chul (Alex) Lee, RISCON Labs (GALENOS Medical Research Group), Seoul, Republic of Korea  
**Correspondence:** alex@risconlabs.com | **ORCID:** 0009-0009-6157-1839  
**Permanent Archive (Concept DOI):** https://doi.org/10.5281/zenodo.25403056 (Version 3.0; supersedes v1.2 DOI 10.5281/zenodo.25403057)  
**Public Verification Code (MIT):** https://github.com/RISCON-Labs/galenos-public  
**Article Type:** Original Research (Developer Self-Audit & Exploratory Remediation; Research-Only Dry-Lab Evaluation, Not Peer Reviewed)  
**Date:** December 22, 2026

---

## Abstract

**Background.** Single-center intensive care unit (ICU) mortality models routinely beat legacy severity scores in pooled discrimination while hiding regional calibration collapse, charting-missingness shifts, and ineffective abstention rules. We audited hospital-disjoint transfer across 62 unseen US hospitals and tested whether root-cause remediation resolves observed failures without unsealing an independent reserve cohort.

**Methods.** Models trained strictly on MIMIC-IV v3.1 (51,835 training; 11,223 validation adult stays >=24 hours) were evaluated on 62 unseen eICU-CRD v2.0 hospitals (45,036 stays; 35,722 patients; 4,031 in-hospital deaths [8.95%]; 2,106 ICU deaths [4.68%]). After pre-locked single-shot testing of frozen GALENOS v4.2 (Stage 1) and an exploratory clinical-utility audit (Stage 2), we ran an exploratory remediation ablation (Stage 3: v4.3 and v4.3.1) on the same burned cohort using raw-before-feature stream dropout, five observed-organ SOFA substitutes, isolated neural-tabular stacking, and calibrated binary-entropy triage H(p) versus logit disagreement and composite uncertainty. A 60,254-stay reserve (43,603 patients) remained 100% unopened under a 500-draw hospital-cluster readiness floor (>=0.80).

**Findings.** Frozen v4.2 passed primary discrimination gates (AUROC 0.8705 in-hospital; 0.8996 ICU) and continuous decision-curve analysis versus APACHE IVa, but failed West-region transportability (matched AUROC 0.8319 vs 0.8488; slope 0.7527) and ICU abstention enrichment (0.947x; 95% CI 0.806–1.099). In exploratory remediation, zero-shot v4.3.1 resolved every engineering defect: West in-hospital AUROC rose to 0.8368 (+0.0180; matched 0.8497 vs 0.8488, slope 0.8170), and pure H(p) enrichment reached 7.55x (in-hospital) and 13.83x (ICU), cutting 10%-budget missed deaths from 55.29 to 39.06 and 30.42 to 15.85 per 1,000 stays while reducing West review burden by 68.8%. Pure H(p) beat composite uncertainty at 5% (+3.00 and +1.60 pp) and 10% (+2.33 pp) budgets. Yet academic-to-community mortality shift (7.61% vs 4.68%) held zero-shot ICU O:E at 0.7798 (<0.80) and 10-gate cluster readiness at 0.480/0.290, halting reserve unsealing (0 rows read). Single-parameter hospital-intercept updating (Van Calster Level 1) restored O:E to 0.9987/1.0033 and ECE to 0.0043/0.0039 (10/10 gates both endpoints).

**Interpretation.** Charting-missingness collapse and defective abstention are fixable engineering failures, whereas inter-institutional base-rate shift is structural and requires local Level-1 intercept updating before confirmatory validation.

**Funding.** Self-funded by RISCON Labs (USD 0 external funding).

---

## Research in Context

**Evidence before this study.** Machine learning mortality models trained on single-center critical-care databases frequently outperform APACHE IVa in pooled AUROC during external validation [1,8,10]. However, medical algorithmic audit and calibration frameworks warn that pooled discrimination masks geographic calibration drift, documentation heterogeneity across hospital electronic health record (EHR) workflows, and unvalidated selective-prediction alerts [3,4]. Few multi-hospital ICU studies pair fail-closed failure disclosure with controlled root-cause engineering remediation, fixed-budget clinician workload auditing, and programmatic protection of an untouched confirmatory hospital reserve.

**Added value of this study.** Across 62 unseen US hospitals (45,036 ICU stays), we first documented two concrete transportability failures in a frozen ensemble (v4.2)—regional rank reversal with calibration-slope collapse in West hospitals alongside heavy neurologic and renal charting missingness, and failed ICU abstention enrichment—and formally withdrew the abstention safety-net claim. We then traced four exact software and statistical root causes and showed in an exploratory remediation ablation (v4.3.1) on the burned cohort that raw-before-feature dropout, observed-organ SOFA features, and calibrated binary entropy H(p) recover West discrimination and calibration slope, cut fixed-budget missed deaths sharply, collapse regional review-burden disparity (2.68x to 1.44x), and outperform heuristic composite uncertainty. Equally important, even after fixing every engineering defect, zero-shot ICU O:E remained below 0.80 due to an irreducible 1.63-fold academic-to-community mortality-rate shift, causing our fail-closed readiness gate to keep a 60,254-stay reserve cohort 100% unopened while demonstrating that 1-parameter Van Calster Level-1 hospital-intercept updating immediately restores full 10/10 gate compliance.

**Implications of all the available evidence.** Multi-hospital ICU deployment protocols should separate transportable model properties (discrimination, calibration slope, and probability-space entropy triage) from site-specific baseline-risk prevalence. Hospitals should evaluate selective triage under fixed clinician review budgets rather than unconstrained abstention rules, require parsimonious H(p) as the mandatory baseline against any complex uncertainty heuristic, and pre-register local Level-1 intercept recalibration before prospective clinical evaluation.

---

## 1. Introduction

Machine learning models for critical-care mortality prediction routinely achieve higher pooled area under the receiver operating characteristic curve (AUROC) than legacy severity scores such as APACHE IV and APACHE IVa across multi-center EHR cohorts [1,8,10]. Yet clinical prediction governance frameworks—including the Medical Algorithmic Audit [3], TRIPOD+AI [5], and the Van Calster calibration hierarchy [4]—emphasize that pooled discrimination cannot certify bedside safety. Multi-organ ICU scoring relies on heterogeneous hospital charting across respiratory, cardiovascular, renal, hematologic, and neurologic streams; when models trained at a resource-intensive academic center transfer to community hospitals with distinct documentation workflows and lower baseline acuity, aggregate metrics can conceal severe local degradation [6,7].

Three operational questions determine whether a multi-hospital ICU risk model is ready for confirmatory clinical evaluation:

1. **Regional charting-shift transportability:** Does multi-hospital discrimination and calibration slope survive institutional missingness shifts (such as omitted neurologic motor subscores or hourly urine output), or does aggregate performance hide regional rank reversal below APACHE IVa?
2. **Fixed-budget selective triage utility:** When clinicians can manually review a fixed fraction of ICU stays (for example, 5%, 10%, or 20% of admissions), does an abstention flag meaningfully concentrate errors and reduce missed deaths per 1,000 automated stays without imposing disproportionate alert burden on hospitals with sparser charting?
3. **Zero-shot boundary versus local site updating:** Once software and feature-engineering defects are corrected, can pure zero-shot transfer satisfy stringent multi-hospital calibration ratio (observed-to-expected, O:E) standards, or does academic-to-community prevalence shift require hospital-level intercept updating (Van Calster Level 1) [4]?

In this three-stage developer self-audit and exploratory remediation study, we trace the complete lifecycle of a 24-hour ICU mortality ensemble trained on single-center MIMIC-IV v3.1 [8,9] and evaluated on 62 unseen US hospitals in eICU-CRD v2.0 [10,11]. Stage 1 established frozen single-shot external performance (v4.2); Stage 2 exposed regional and selective-prediction failures and formally withdrew the ICU abstention safety-net claim; and Stage 3 (v4.3 and v4.3.1) executed an exploratory root-cause remediation ablation on the already-burned 62-hospital cohort while keeping an independent 60,254-stay reserve cohort 100% unopened under a fail-closed hospital-cluster readiness stop gate.

---

## 2. Methods

### 2.1 Study design, data sources, and reserve isolation

**Development cohort (MIMIC-IV v3.1, 2008–2022).** Model development used MIMIC-IV v3.1 (Beth Israel Deaconess Medical Center, Boston, MA, USA) under PhysioNet Credentialed Health Data License 1.5.0 [8,9,12]. Adult ICU stays (age >=18 years) surviving and remaining in the ICU at least 24 hours (24-hour landmark, preventing stop-time leakage) were split strictly by patient identifier into development training (51,835 stays; 37,941 unique patients) and untouched internal validation (11,223 stays; 8,305 unique patients). Cross-release patient-overlap auditing confirmed zero overlap with reserved internal splits or official MIMIC-CXR test subjects (0/293), excluded MIMIC-III [13] permanently from external claims, and excluded post-outcome discharge summaries.

**Hospital-disjoint external cohort (eICU-CRD v2.0, 2014–2015) and reserve governance.** External data came from the 208-hospital US Philips eICU Collaborative Research Database v2.0 [10,11], partitioned prior to sealing into three hospital-disjoint buckets (removing 3,017 cross-bucket patients from the development-shift partition; Figure 1):

1. **Development-shift partition (82 hospitals):** Used exclusively during initial architecture design (v4.0–v4.2) to guide domain-invariant feature design and verify pre-seal readiness. Accordingly, this study represents hospital-disjoint external transfer (zero target-hospital labels from evaluated buckets entered training or calibration) rather than zero-information transfer.
2. **Evaluated external cohort (Bucket B; burned):** Selected by a non-author automated audit prior to initial unblinding and comprising **62 unseen US hospitals, 45,036 adult >=24-hour ICU stays, and 35,722 unique patients**, with **4,031 stays ending in in-hospital death (8.95%)** and **2,106 stays ending in ICU death (4.68%)**. Following Stage 1 single-shot evaluation, Bucket B is permanently designated **burned**: all Stage 2 utility audits and Stage 3 remediation experiments (v4.3 and v4.3.1) on Bucket B are explicitly exploratory and never counted as confirmatory blind validation.
3. **Confirmatory reserve (Bucket A; 100% unopened):** Comprises **60,254 adult stays across 43,603 unique patients** (hospital count complementarily suppressed alongside Bucket B's pre-inclusion allocation to prevent subtraction of <10 excluded hospitals from the 208-hospital total). Programmatic runtime guards verified 0 rows read from Bucket A and 0 hospital overlap across every Stage 3 run. Cross-bucket patient disjointness between Bucket B and unopened Bucket A remains to be asserted programmatically prior to any future confirmatory protocol.

![Figure 1. Study cohort isolation, three-stage evaluation and remediation pipeline, and fail-closed reserve governance.](figures/fig1_cohort_design_and_remediation_flow.png){width=full}

**Endpoints and data residency.** Co-primary endpoints were algorithmically extracted stay-level EHR labels without independent clinician adjudication: 24-hour landmark in-hospital mortality and ICU mortality. Because repeated stays occur within patients (45,036 stays across 35,722 patients), event counts denote stays ending in death, and all confidence intervals used hospital-cluster resampling. All primary Stage 1 and Stage 3 computations executed on isolated domestic local-area-network hardware (USD 0 cloud spend in Stage 1 and Stage 3; ephemeral single-tenant encrypted cloud replay in Stage 2 destroyed upon completion), with zero participant-level data transmitted to external language-model APIs.

### 2.2 Frozen baseline (v4.2) and four engineering root causes

Both MIMIC-IV and eICU-CRD were harmonized onto an identical 24-bin 1-hour vital-sign grid (eliminating the 12-fold 5-minute versus hourly charting-density gap), causal physiological windows (0 to 1,440 minutes for vitals/GCS/FiO2/urine/vasopressors; -360 to 1,440 minutes for labs), and 146 aligned features including an analyzer-invariant calculated anion gap (`ag_calc`) and a 6-organ SOFA-proxy score [14] while excluding native APACHE IV/IVa scores.

Frozen **GALENOS v4.2** combined 5-fold subject-grouped LightGBM, XGBoost, CatBoost, and PyTorch `TabularResNet` learners via out-of-fold Platt alignment, simplex stacking, and internal validation Platt calibration, paired with an epistemic abstention rule flagging stays with cross-family calibrated-logit standard deviation >= the 90th percentile on MIMIC validation.

Static code inspection following Stage 2 failures traced **four exact root causes** in frozen v4.2:

1. **Post-feature-engineering dropout leakage:** Stream-dropout augmentation masked raw columns *after* engineered aggregates were computed, leaving `log_urine_24h`, organ-specific SOFA subscores, `organ_fail_ge2_cnt`, `age_x_lactate`, liver log-transforms, and albumin-corrected anion gap unmasked during training. Under real West-hospital omissions (`gcs_motor_min` +45.8 percentage points [pp], `urine_24h_ml` +32.2 pp), normal-value SOFA defaults artificially deflated predicted risk and collapsed calibration slope (0.7527).
2. **Uncoupled motor-GCS masking:** Augmentation masked total GCS only jointly, never mimicking West hospitals' asymmetric 72.02% missingness in `gcs_motor_min` versus 48.89% in total GCS.
3. **Logit-space disagreement pathology in selective prediction:** Measuring ensemble dispersion in log-odds space (`std(logit(p))`) yields large variance among ultra-low-risk certain survivors (for example, p = 0.001 vs 0.005 shifts logits by 1.6 units while altering clinical error probability negligibly). Consequently, v4.2 routed thousands of low-risk survivors to manual review, collapsing ICU error enrichment to 0.947x and driving 258.1 reviews per 1,000 stays in West hospitals.
4. **Irreducible academic-to-community baseline mortality shift:** ICU mortality prevalence fell 1.63-fold from MIMIC-IV development (7.61%) to eICU Bucket B (4.68%), creating a systematic zero-shot calibration-in-the-large intercept offset independent of model discrimination.

### 2.3 Stage 3 exploratory remediation architecture (v4.3 and v4.3.1)

To isolate architectural versus calibration mechanisms cleanly on the same burned 62-hospital split with zero Bucket B training labels, we evaluated four apples-to-apples arms on identical patient-grouped folds (plus an explicitly separated sensitivity arm):

- **APACHE IVa:** Native eICU severity score (matched on 34,210 in-hospital and 36,675 ICU stays).
- **B1 LogReg (Recalibrated):** L2 logistic regression with MIMIC validation Platt calibration.
- **GALENOS v4.2 (Frozen Reproduction):** Exact legacy post-feature-engineering pipeline re-run inside the unified harness.
- **GALENOS v4.3 (3-GBDT Ablation) and v4.3.1 (Full 4-Family Remediation):** Moved heavy West-like stream dropout strictly *before* feature recomputation (including independent `gcs_motor_min` masking at 45% probability); added **five missingness-invariant observed-organ SOFA features** (`sofa_resp_sf`, `sofa_ren_cr_only`, `sofa_obs_mean`, `sofa_obs_max`, `sofa_obs_frac_ge2`) that normalize strictly over measured organs without normal-value substitution; restored isolated `TabularResNet` in v4.3.1 (preventing Apple Silicon OpenMP library contention via standalone subprocess training, contributing 29.11% in-hospital and 25.24% ICU stacking weight); tested monotonic missingness-aware temperature scaling (which converged to gamma = 0.0 on MIMIC validation); and replaced logit-space disagreement with **pure calibrated binary entropy** `H(p) = -[p log2(p) + (1-p) log2(1-p)]`, benchmarked head-to-head against a composite probability-space score (`u_v43`, adding calibrated probability dispersion and missingness fraction).
- **Sensitivity Arm (Non-Zero-Shot Level-1 Hospital Intercept):** Strictly separated from zero-shot headlines, applying out-of-fold 1-parameter logistic intercept updating (Van Calster Level 1, fixed slope = 1.0) per hospital to test whether baseline prevalence shift alone explains residual zero-shot O:E drift.

### 2.4 Statistical analysis, clinical workload auditing, and small-cell governance

Calibration followed the Van Calster hierarchy [4] (O:E ratio, calibration-in-the-large, logistic slope and intercept, and 15-bin expected calibration error [ECE]). Retrospective decision-curve analysis (DCA) [15] evaluated continuous probability thresholds across pt = 0.05–0.20 (and 0.05–0.30 in Stage 2) with hospital-cluster bootstrap 95% confidence intervals. Between-hospital discrimination heterogeneity in Stage 2 used DerSimonian-Laird random-effects meta-analysis on logit(AUROC) with t-distributed 95% prediction intervals [16–19].

To translate selective prediction into bedside staffing terms, Stage 3 evaluated **fixed clinician review budgets** of 5%, 10%, and 20% (50, 100, and 200 manual chart reviews per 1,000 stays), reporting error capture rate, forced-error enrichment ratio, residual missed deaths per 1,000 automated stays (decision threshold p = 0.50), paired hospital-cluster bootstrap differences versus pure H(p), and regional review-burden equity.

A pre-specified **10-gate remediation panel** required passing all 6 primary gates (`G1–G6`: external AUROC >=0.85, beating APACHE IVa in AUROC and Brier, matching or beating the strongest single GBDT, 15-bin ECE <=0.030, worst eligible subgroup AUROC >=0.82) plus 4 remediation gates (`R1` global slope and O:E in [0.80, 1.20]; `R2` West matched AUROC >= APACHE IVa and West slope in [0.80, 1.20]; `R3` abstention enrichment 95% CI lower bound >1.0; `R4` continuous DCA beating APACHE IVa across pt = 0.05–0.20). Unsealing the untouched Bucket A reserve required a 500-draw hospital-cluster joint 10-gate pass rate >=0.80 on both endpoints. All human, hospital, and calibration-bin cells in 1..9 were suppressed (`<10`) with complementary masking across strata and public JSON exports (Supplementary Appendix S1). Reporting completeness was self-assessed against TRIPOD+AI (items 1–27) [5] and adapted Medical Algorithmic Audit stages [3] (`checklist_tripod_ai_maa_v3.csv`).

---

## 3. Results

### 3.1 Stage 1 and Stage 2 baseline: pooled superiority masked regional and abstention failures

In Stage 1 pre-locked single-shot evaluation (62 unseen hospitals; 45,036 stays; 35,722 patients), frozen **GALENOS v4.2** passed 6/6 primary gates on both endpoints (in-hospital AUROC 0.8705 [95% CI 0.8617–0.8774], Brier 0.0610, ECE 0.0073; ICU AUROC 0.8996 [0.8894–0.9081], Brier 0.0340, ECE 0.0075), outperforming APACHE IVa by +0.0378 (in-hospital, n = 34,210) and +0.0456 (ICU, n = 36,675) and surpassing uncalibrated single-tree comparators descriptively (Supplementary Table S1). In Stage 2 secondary auditing, DerSimonian-Laird 95% hospital prediction intervals were [0.8455, 0.8885] (in-hospital, 46/62 eligible hospitals) and [0.8846, 0.9040] (ICU, 39/62 eligible hospitals), and continuous DCA beat APACHE IVa across pt = 0.05–0.30 (in-hospital +0.00604 to +0.01145; ICU +0.00523 to +0.01049; all cluster CIs >0).

However, Stage 2 fail-closed auditing issued an overall **HOLD** verdict (2 pass, 2 fail) because two clinical-safety gates broke:

1. **West regional failure:** Across 13 West hospitals (4,146 stays; 61.65% APACHE-matched), frozen v4.2 reversed below APACHE IVa for in-hospital mortality (0.8319 vs 0.8488; delta -0.0169) and suffered calibration slope collapse (0.7527 < 0.80), co-occurring with +45.78 pp missingness in `gcs_motor_min` (72.02% vs 26.24%) and +32.24 pp in `urine_24h_ml` (58.88% vs 26.63%). Separately, Midwest ICU O:E fell to 0.6986.
2. **ICU abstention failure and withdrawal:** Under logit-space disagreement, ICU abstention (21.71% of stays) yielded forced-error enrichment of 0.947x (95% CI 0.806–1.099), and escalating abstained stays (`HOLD = Act`) added 8,608 false positives at pt = 0.10 (incremental Net Benefit -0.00959 vs APACHE IVa; negative absolute Net Benefit from pt = 0.15 onward). The ICU abstention safety-net claim was formally withdrawn. Prior negative benchmarks (PhysioNet 2019 early sepsis and a 4-cohort dementia-inclusive composite prediction) remain preserved in full [18,19].

### 3.2 Stage 3 exploratory remediation: v4.3.1 fixes every engineering defect while hitting the zero-shot O:E wall

Re-running all four arms on identical folds inside the Stage 3 harness reproduced frozen v4.2's failures cleanly (West matched in-hospital AUROC 0.8272 vs APACHE IVa 0.8488, delta -0.0216; West slope 0.7473; in-hospital HOLD enrichment 1.137x [CI 0.991–1.297]; ICU HOLD enrichment 1.052x [CI 0.893–1.235]; Table 1).

| Endpoint & Arm (Exploratory Stage 3, Burned Bucket B, n = 45,036) | Ext AUROC | APACHE-Matched Delta AUROC | Brier | 15-Bin ECE | Global Slope | Global O:E | West All / Matched AUROC (vs APACHE) | West Slope | HOLD Enrichment (95% CI) | Gates Passed (10-Gate) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **InHosp: APACHE IVa** | 0.7766 | 0.0000 (0.8368) | 0.0727 | 0.0261 | 0.8131 | 0.7960 | 0.7482 / 0.8488 (0.0000) | 0.8004 | 5.372x (4.922–5.862) | 3/10 |
| **InHosp: B1 LogReg (Recal.)** | 0.8325 | +0.0006 | 0.0650 | 0.0105 | 0.8361 | 0.9575 | 0.7756 / 0.7917 (-0.0571) | 0.6817 | 6.230x (5.758–6.750) | 5/10 |
| **InHosp: GALENOS v4.2 Frozen** | 0.8695 | +0.0365 | 0.0611 | 0.0086 | 0.9310 | 0.9139 | 0.8188 / 0.8272 (-0.0216) | 0.7473 | 1.137x (0.991–1.297) | 7/10 |
| **InHosp: GALENOS v4.3 (3-GBDT)** | 0.8745 | +0.0420 | 0.0612 | 0.0176 | 0.9587 | 0.8365 | 0.8339 / 0.8466 (-0.0022) | 0.8211 | 7.654x (6.992–8.321) | 9/10 (R2 miss) |
| **InHosp: GALENOS v4.3.1 Zero-Shot** | **0.8751** | **+0.0425** | **0.0606** | 0.0158 | **0.9582** | **0.8508** | **0.8368 / 0.8497 (+0.0009)** | **0.8170** | **7.553x (6.891–8.203)** | **10/10 PASS** |
| *InHosp: v4.3.1 + Level-1 Intercept* | *0.8748* | *+0.0420* | *0.0599* | *0.0043* | *0.9564* | *0.9987* | *0.8359 / 0.8489 (0.0000)* | *0.8132* | *7.330x (6.751–8.031)* | *10/10 PASS* |
| **ICU: APACHE IVa** | 0.8247 | 0.0000 (0.8532) | 0.0416 | 0.0239 | 0.8334 | 0.6616 | 0.7969 / 0.8509 (0.0000) | 0.8245 | 9.367x (7.988–10.973) | 3/10 |
| **ICU: B1 LogReg (Recal.)** | 0.8686 | +0.0168 | 0.0359 | 0.0063 | 0.8373 | 0.9267 | 0.8287 / 0.8266 (-0.0243) | 0.7689 | 11.498x (9.811–13.192) | 8/10 |
| **ICU: GALENOS v4.2 Frozen** | 0.8991 | +0.0453 | 0.0340 | 0.0078 | 0.9508 | 0.8571 | 0.8697 / 0.8698 (+0.0189) | 0.8808 | 1.052x (0.893–1.235) | 9/10 (R3 miss) |
| **ICU: GALENOS v4.3 (3-GBDT)** | 0.9010 | +0.0471 | 0.0346 | 0.0147 | 0.9476 | 0.7611 | 0.8764 / 0.8763 (+0.0255) | 0.9309 | 13.529x (11.755–15.756) | 9/10 (R1 O:E) |
| **ICU: GALENOS v4.3.1 Zero-Shot** | **0.9025** | **+0.0484** | **0.0342** | 0.0132 | **0.9541** | **0.7798** | **0.8783 / 0.8781 (+0.0272)** | **0.9249** | **13.829x (12.165–15.835)** | **9/10 (R1 O:E)** |
| *ICU: v4.3.1 + Level-1 Intercept* | *0.9017* | *+0.0475* | *0.0336* | *0.0039* | *0.9515* | *1.0033* | *0.8788 / 0.8782 (+0.0273)* | *0.9336* | *13.065x (11.650–15.212)* | *10/10 PASS* |

*Table 1 notes.* All Stage 3 metrics are exploratory on burned `SEALED_BUCKET_B` (62 hospitals; 45,036 stays; 35,722 patients). Level-1 Hospital Intercept arms (italicized) are out-of-fold non-zero-shot sensitivity analyses excluded from zero-shot headlines.

The ablation from v4.2 to v4.3 (3-GBDT with raw-before-feature dropout and observed-organ SOFA) to v4.3.1 (restoring isolated `TabularResNet` and pure `H(p)`) isolated the exact contribution of each repair:

- **West regional recovery (Figure 3A):** Raw-before-feature dropout plus observed-SOFA alone (v4.3) raised all-West in-hospital AUROC from 0.8188 to 0.8339 and West slope from 0.7473 to 0.8211, cutting the matched gap versus APACHE IVa from -0.0216 to -0.0022. Restoring `TabularResNet` in v4.3.1 closed the final margin, lifting all-West AUROC to **0.8368 (+0.0180)**, flipping matched West AUROC **positive above APACHE IVa (0.8497 vs 0.8488, +0.0009)**, maintaining West slope at **0.8170 (>=0.80)**, and achieving **10/10 remediation gates** for zero-shot in-hospital mortality. West ICU AUROC climbed to 0.8783 (matched +0.0272 vs APACHE IVa; slope 0.9249).
- **Continuous DCA superiority preserved (Figure 3B):** Across pt = 0.05–0.20, zero-shot v4.3.1 outperformed APACHE IVa at every threshold (in-hospital incremental Net Benefit +0.00604 to +0.01201; ICU +0.00515 to +0.00970; all hospital-cluster 95% CIs >0), and eliminating the defective logit-disagreement flag removed the `HOLD = Act` Net Benefit collapse entirely.
- **Irreducible zero-shot base-rate shift and Level-1 calibration recovery (Figure 2):** Despite 0.9025 AUROC and 0.9541 slope, zero-shot v4.3.1 ICU O:E remained **0.7798** (0.0202 below the 0.80 floor; Midwest ICU O:E 0.6425), reflecting the 1.63-fold mortality drop from academic MIMIC-IV (7.61%) to multi-center eICU (4.68%)—a shift that affected APACHE IVa even more severely (ICU O:E 0.6616). On 500-draw hospital-cluster readiness resampling, v4.3.1 achieved **0.968** (in-hospital) and **1.000** (ICU) on the 6 primary gates, yet only **0.480** (in-hospital) and **0.290** (ICU) on the full 10-gate joint panel (strictly below 0.80). Our fail-closed gate therefore issued **HOLD** and kept the 60,254-stay Bucket A reserve 100% unopened (0 rows read). By contrast, adding a **single-parameter Van Calster Level-1 hospital intercept** snapped 15-bin reliability curves onto the diagonal (Figure 2), bringing global O:E to **0.9987** (in-hospital) and **1.0033** (ICU), cutting 15-bin ECE to **0.0043** and **0.0039**, and passing **10/10 gates on both endpoints**.

![Figure 2. External 62-hospital 15-bin calibration reliability curves comparing APACHE IVa, frozen v4.2, zero-shot v4.3.1, and Van Calster Level-1 hospital-intercept updating.](figures/fig2_calibration_15bin_zeroshot_vs_level1.png){width=full}

![Figure 3. West-region transportability recovery across remediation stages and multi-hospital continuous decision-curve analysis.](figures/fig3_west_transportability_and_dca.png){width=full}

### 3.3 Clinical workload auditing: pure H(p) outperforms logit disagreement and composite heuristics

Replacing logit-space disagreement with calibrated binary entropy `H(p)` transformed selective prediction into an effective clinical triage mechanism under fixed staffing budgets (Table 2; Figure 4). At a **10% clinician review budget** (100 reviews per 1,000 ICU stays, 90% automated):

- **In-hospital mortality:** Pure `H(p)` captured **46.32%** of all prediction errors (7.764x enrichment; 95% CI 7.191–8.422) versus **11.60%** for v4.2 logit disagreement (+34.72 pp), cutting residual missed deaths from **60.55 to 39.06 per 1,000 automated stays** (16.23 fewer missed deaths per 1,000 stays than v4.2's 55.29/1,000 at identical staffing). At 20% review budget, residual missed deaths fell to **24.42/1,000** (68.28% error capture).
- **ICU mortality:** Pure `H(p)` captured **61.28%** of all errors (14.243x enrichment) versus **10.23%** for v4.2 (+51.05 pp), halving residual missed ICU deaths from **32.55 to 15.85 per 1,000 stays** (vs 30.42/1,000 under v4.2; falling to **8.73/1,000** at 20% budget). At the MIMIC-locked q90 operating point, overall abstention enrichment reached **7.553x** (in-hospital, 8.03% HOLD) and **13.829x** (ICU, 7.35% HOLD).

| Endpoint & Review Budget | v4.2 Logit Disagreement: Error Capture / Missed Deaths (per 1k) | v4.3.1 Pure H(p): Error Capture / Missed Deaths (per 1k) | v4.3.1 Composite u_v43: Error Capture / Missed Deaths (per 1k) | Paired Delta (u_v43 minus Pure H(p), 95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| **InHosp: 0% (All Auto)** | 0.0% / 62.88 | 0.0% / 60.55 | 0.0% / 60.55 | Reference |
| **InHosp: 5% (50/1k)** | 6.11% / 58.78 | **26.84% / 49.76** | 23.84% / 50.14 | **-3.00 pp (-5.28 to -0.61)** |
| **InHosp: 10% (100/1k)** | 11.60% / 55.29 | **46.32% / 39.06** | 43.99% / 40.15 | **-2.33 pp (-3.68 to -0.77)** |
| **InHosp: 20% (200/1k)** | 21.90% / 48.81 | **68.28% / 24.42** | 68.14% / 24.47 | -0.14 pp (-1.11 to +0.85) |
| **ICU: 0% (All Auto)** | 0.0% / 33.89 | 0.0% / 32.55 | 0.0% / 32.55 | Reference |
| **ICU: 5% (50/1k)** | 5.85% / 31.75 | **40.99% / 23.07** | 39.39% / 23.71 | **-1.60 pp (-3.18 to -0.09)** |
| **ICU: 10% (100/1k)** | 10.23% / 30.42 | **61.28% / 15.85** | 60.92% / 16.12 | -0.36 pp (-1.45 to +0.68) |
| **ICU: 20% (200/1k)** | 20.72% / 27.20 | **79.35% / 8.73** | 78.88% / 8.99 | -0.46 pp (-1.17 to +0.17) |

**Parsimony wins over composite uncertainty.** Across fixed 5% and 10% review budgets, adding ensemble probability dispersion and missingness penalties (`u_v43`) on top of `H(p)` **significantly degraded** error capture relative to pure `H(p)` (`-3.00 pp` [CI -5.28 to -0.61] at 5% in-hospital; `-2.33 pp` [-3.68 to -0.77] at 10% in-hospital, adding +1.09 missed deaths/1,000 [CI +0.15 to +2.00]; `-1.60 pp` [-3.18 to -0.09] at 5% ICU).

**Regional review-burden equity (Figure 4B).** Under frozen v4.2 logit disagreement, high charting missingness inflated West-hospital manual review burden to **258.1 reviews per 1,000 stays** (2.68-fold Northeast's 96.2/1,000). Under v4.3.1 pure `H(p)`, West review burden fell **68.8%** to **80.6 per 1,000 stays** (ICU: 70.2/1,000), restoring near-uniform clinician workload across all US regions (63.7 to 91.5 reviews/1,000; max/min ratio 1.44x) with comparable residual missed-death rates across teaching (42.2/1,000) and non-teaching (43.1/1,000) hospitals.

![Figure 4. Fixed-budget clinical workload triage comparing pure binary entropy H(p), logit disagreement, and composite uncertainty u_v43, alongside regional review-burden equity.](figures/fig4_clinical_workload_hp_vs_disagreement.png){width=full}

---

## 4. Discussion

### 4.1 Separating fixable engineering failures from structural epidemiological shift

This longitudinal multi-hospital audit demonstrates why fail-closed evaluation must distinguish **remediable software/statistical failures** from **irreducible institutional shifts**. Four empirical findings generalize beyond a single critical-care ensemble:

1. **Dropout order and normal-value score substitution drive regional collapse.** Masking raw physiological variables *after* computing derived scores (such as SOFA proxies or log-urine aggregates) creates silent training-time leakage whenever missingness patterns shift across hospital EHR systems. Moving dropout strictly before feature construction and computing observed-organ SOFA ratios recovered +0.0180 AUROC and +0.070 calibration slope in West hospitals without touching a single target-hospital label.
2. **Neural-tabular diversity complements gradient-boosted trees under heavy missingness.** While the 3-GBDT v4.3 ablation recovered most of the West gap (-0.0022 vs APACHE IVa), restoring isolated `TabularResNet` in v4.3.1 (25–29% stacking weight) provided the final discrimination and calibration boost needed to surpass APACHE IVa in West hospitals (+0.0009) and achieve 10/10 zero-shot in-hospital gates.
3. **Calibrated binary entropy `H(p)` is a formidable parsimonious baseline for clinical triage.** Logit-space ensemble variance failed catastrophically because it penalizes extreme low-risk stays where log-odds differences have negligible clinical error impact (contrasting with supervised image-inadequacy abstention in retinal screening [2]). Pure `H(p)` targets stays near the decision boundary where misclassifications actually occur, cutting fixed-budget missed deaths sharply, collapsing West alert-fatigue disparity by 68.8%, and beating composite heuristics (`u_v43`) with statistical significance. Future selective-prediction studies should require any heuristic uncertainty score to outperform calibrated `H(p)` under fixed clinician review budgets.
4. **Zero-shot multi-hospital ICU transfer hits a structural base-rate ceiling.** When transferring from a tertiary academic referral center (MIMIC-IV, 7.61% ICU death) to heterogeneous community ICUs (eICU-CRD, 4.68% ICU death; Midwest 3.29%), even a well-discriminating model with slope 0.954 overpredicts baseline mortality (O:E 0.7798), paralleling APACHE IVa's own drift (O:E 0.6616). Because a single-parameter hospital intercept (Van Calster Level 1) immediately restored O:E to 1.0033 and ECE to 0.0039 across 62 hospitals without altering discrimination, institutional onboarding protocols should treat periodic Level-1 intercept monitoring and recalibration as mandatory rather than expecting uncalibrated zero-shot probabilities to hold across health systems [4,7].

### 4.2 Limitations

- **Exploratory status of Stage 3 remediation:** All v4.3 and v4.3.1 results executed on the already-burned `SEALED_BUCKET_B` (62 hospitals) and are exploratory; they do not constitute confirmatory blind validation. Confirmatory testing requires a newly pre-registered protocol on the untouched `SEALED_BUCKET_A` reserve (60,254 stays; 43,603 patients; 0 rows read) and non-US cohorts such as VitalDB [20].
- **Developer self-audit without clinical sign-off:** This study is a research-only dry-lab evaluation by a single human principal investigator with 0 independent intensivist sign-offs, 0 institutional review board (IRB) prospective deployments, and 0 cleared medical-device claims.
- **Hospital-disjoint rather than zero-information transfer:** Earlier design iterations (v4.0–v4.2) consulted 82 separate eICU hospitals (`EXT_DEV_SHIFT`); additionally, cross-bucket patient disjointness between burned Bucket B and unopened Bucket A has not yet been programmatically asserted.
- **Out-of-fold Level-1 sensitivity boundary:** The Level-1 sensitivity arm estimated hospital intercepts via out-of-fold cross-validation within each hospital rather than temporal prospective split; prospective longitudinal stability of local intercept updating remains to be tested.
- **Outcome and fairness scope:** Mortality flags were extracted algorithmically without clinician adjudication; the 24-hour landmark excludes early hours 0–24 deaths/transfers; APACHE IVa availability varied regionally (61.65% West vs 83.97% Midwest); and patient-level sociodemographic fairness (race, ethnicity, sex, age, payer) and bedside alert fatigue were not prospectively measured. Both databases reflect US hospitals only.

### 4.3 Path to confirmatory validation

Before unsealing `SEALED_BUCKET_A` or initiating external hospital collaboration, three governance steps are required: (1) programmatically verify zero patient overlap between Bucket B and Bucket A; (2) publicly pre-register a dual-track confirmatory protocol evaluating (a) zero-shot discrimination, calibration slope, and fixed-budget `H(p)` triage and (b) temporally split Van Calster Level-1 local hospital-intercept updating; and (3) pair retrospective non-US transfer (e.g., VitalDB [20]) with independent intensivist review and DECIDE-AI early clinical evaluation [21].

---

## 5. Declarations

**Ethics.** Secondary computational analysis of two credentialed, HIPAA Safe Harbor de-identified critical-care databases (MIMIC-IV v3.1, BIDMC IRB waiver [8]; eICU-CRD v2.0, Privacert IRB-exempt certification [10]) under signed PhysioNet Data Use Agreements with zero direct human-subject contact.

**Data availability.** MIMIC-IV v3.1 (`doi:10.13026/kpb9-mt58`) and eICU-CRD v2.0 (`doi:10.13026/C2WM1R`) are available to credentialed researchers via PhysioNet [12]. No participant-level rows, hospital identifiers, or trained model weights are redistributed. All P7-sanitized aggregate evidence across Stages 1–3, 15-bin calibration tables, workload tables, and canonical hashes are permanently archived in `public_aggregate_evidence_v3.json` under Zenodo Concept DOI `https://doi.org/10.5281/zenodo.25403056`.

**Code availability.** Open-source MIT-licensed audit harnesses, P7 suppression verifiers, clinical workload modules, Stage 3 remediation pipeline scripts, and figure-reproduction scripts are published at `https://github.com/RISCON-Labs/galenos-public` (verified by automated continuous integration) and bundled inside the Zenodo v3.0 archive (`https://doi.org/10.5281/zenodo.25403056`), shared in compliance with PhysioNet Credentialed Health Data License 1.5.0 Clause 8 and Data Use Agreement 1.5.0 Clause 9.

**Competing interests.** Byung Chul (Alex) Lee is Founder and Principal Investigator of RISCON Labs (Seoul, Republic of Korea), which developed GALENOS and operates TESTIED, an external cryptographic medical-record sealing vault structured without private dividends or commercial compute-resale revenue. This work is an academic dry-lab self-audit (0 cleared SaMD products; USD 0 paid to external clinicians).

**AI assistance.** Large language models were used strictly for software engineering, static code review, statistical scripting, and language editing under the sole direction and verification of the human author; zero participant-level data were transmitted to external APIs, there are no AI authors, and the author takes full responsibility for all analyses and text. Automated LLM checks do not constitute independent human clinical review. Detailed automated provenance records appear in Supplementary Appendix S1.

**Funding.** Self-funded by RISCON Labs with no external grant or commercial sponsor funding. Stage 1 and Stage 3 model evaluations ran strictly on isolated domestic local-area-network hardware (USD 0 cloud compute); ephemeral encrypted Stage 2 cloud replay and LLM tooling were funded from RISCON Labs operational accounts, with zero provider involvement in study design, analysis, or interpretation.

---

## References

1. Zimmerman JE, Kramer AA, McNair DS, Malila FM. Acute Physiology and Chronic Health Evaluation (APACHE) IV: Hospital mortality assessment for today's critically ill patients. *Critical Care Medicine*. 2006;34(5):1297–1310. doi:10.1097/01.CCM.0000215112.84523.F0
2. Nakayama LF, Restrepo D, Matos J, Ribeiro LZ, Malerbi FK, Celi LA, Regatieri CS. BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos. *PLOS Digital Health*. 2024;3(7):e0000454. doi:10.1371/journal.pdig.0000454
3. Liu X, Glocker B, McCradden MM, Ghassemi M, Denniston AK, Oakden-Rayner L. The medical algorithmic audit. *The Lancet Digital Health*. 2022;4(5):e384–e397. doi:10.1016/S2589-7500(22)00003-6
4. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. *BMC Medicine*. 2019;17(1):230. doi:10.1186/s12916-019-1466-7
5. Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*. 2024;385:e078378. doi:10.1136/bmj-2023-078378
6. Riley RD, Higgins JPT, Deeks JJ. Interpretation of random effects meta-analyses. *BMJ*. 2011;342:d549. doi:10.1136/bmj.d549
7. Riley RD, Ensor J, Snell KIE, Debray TPA, Altman DG, Moons KGM, Collins GS. External validation of clinical prediction models using big datasets from e-health records or IPD meta-analysis: opportunities and challenges. *BMJ*. 2016;353:i3140. doi:10.1136/bmj.i3140
8. Johnson AEW, Bulgarelli L, Shen L, Gayles A, Shammout A, Horng S, et al. MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data*. 2023;10(1):1. doi:10.1038/s41597-022-01899-x
9. Johnson A, Bulgarelli L, Pollard T, Gow B, Moody B, Horng S, Celi LA, Mark R. MIMIC-IV (version 3.1). *PhysioNet*. 2024. doi:10.13026/kpb9-mt58
10. Pollard TJ, Johnson AEW, Raffa JD, Celi LA, Mark RG, Badawi O. The eICU Collaborative Research Database, a freely available multi-center database for critical care research. *Scientific Data*. 2018;5(1):180178. doi:10.1038/sdata.2018.178
11. Pollard T, Johnson A, Raffa J, Celi LA, Badawi O, Mark R. eICU Collaborative Research Database (version 2.0). *PhysioNet*. 2019. doi:10.13026/C2WM1R
12. Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PCh, Mark RG, et al. PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals. *Circulation*. 2000;101(23):e215–e220. doi:10.1161/01.CIR.101.23.e215
13. Johnson AEW, Pollard TJ, Shen L, Lehman LH, Feng M, Ghassemi M, et al. MIMIC-III, a freely accessible critical care database. *Scientific Data*. 2016;3(1):160035. doi:10.1038/sdata.2016.35
14. Vincent JL, Moreno R, Takala J, Willatts S, De Mendonca A, Bruining H, et al. The SOFA (Sepsis-related Organ Failure Assessment) score to describe organ dysfunction/failure. *Intensive Care Medicine*. 1996;22(7):707–710. doi:10.1007/BF01709751
15. Vickers AJ, Elkin EB. Decision Curve Analysis: A Novel Method for Evaluating Prediction Models. *Medical Decision Making*. 2006;26(6):565–574. doi:10.1177/0272989X06295361
16. DerSimonian R, Laird N. Meta-analysis in clinical trials. *Controlled Clinical Trials*. 1986;7(3):177–188. doi:10.1016/0197-2456(86)90046-2
17. Hanley JA, McNeil BJ. The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*. 1982;143(1):29–36. doi:10.1148/radiology.143.1.7063747
18. Reyna MA, Josef CS, Jeter R, Shashikumar SP, Westover MB, Nemati S, Clifford GD, Sharma A. Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*. 2020;48(2):210–217. doi:10.1097/CCM.0000000000004145
19. Dagley A, LaPoint M, Huijbers W, Hedden T, McLaren DG, Chatwal JP, et al. Harvard Aging Brain Study: Dataset and accessibility. *NeuroImage*. 2017;144:255–258. doi:10.1016/j.neuroimage.2015.03.069
20. Lee HC, Park Y, Yoon SB, Yang SM, Park D, Jung CW. VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients. *Scientific Data*. 2022;9(1):279. doi:10.1038/s41597-022-01411-5
21. Vasey B, Nagendran M, Campbell B, Clifton DA, Collins GS, Denaxas S, et al. Reporting guideline for the early-stage clinical evaluation of decision support systems driven by artificial intelligence: DECIDE-AI. *Nature Medicine*. 2022;28(5):924–933. doi:10.1038/s41591-022-01772-9
