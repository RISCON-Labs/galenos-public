# High Discrimination Masks Calibration Collapse, Sight-Threatening False Negatives, and Decision-Curve Reversal Under Handheld Fundus Shift: An Internal (BRSET) and Zero-Shot External (mBRSET) Audit of Selective Diabetic Retinopathy Screening

**Author:** Byung Chul (Alex) Lee, Independent Researcher (ORCID: 0009-0009-6157-1839)
**Affiliation:** GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea
**Correspondence:** Byung Chul (Alex) Lee (alex@risconlabs.com)
**Article Type:** Original Research Article (Prepared for *International Journal of Medical Informatics* — Traditional Subscription Route, USD 0 APC)
**Running Title:** Handheld Fundus Shift Audit of Selective DR Screening
**Keywords:** Diabetic Retinopathy; Fundus Photography; Handheld Camera; Calibration; Decision Curve Analysis; Selective Prediction; Algorithmic Audit
**Permanent Archive (Concept DOI):** https://doi.org/10.5281/zenodo.25403041 (Version 3.3)
**Public Verification Code (MIT):** https://github.com/RISCON-Labs/galenos-public
**Date:** December 22, 2026

---

## Highlights

- A frozen selective diabetic retinopathy ensemble preserved high zero-shot AUROC (0.9299) on handheld mBRSET images while failing calibration severely (O:E 1.9123, 15-bin ECE 0.0842).
- Thirty-three of 294 sight-threatening diabetic retinopathy images (11.22%; 95% upper bound 14.72%) were misclassified as confident negatives on external handheld testing.
- Decision-curve net-benefit differences for abstention-as-referral reversed sign from negative on low-prevalence tabletop BRSET to positive on higher-prevalence handheld mBRSET.
- Abstention enriched forced errors 4.94-fold internally and 3.99-fold externally and captured 69.29% of ungradable handheld photographs, yet did not eliminate severe missed disease.

---

## Abstract

**Background:** Deep learning models for diabetic retinopathy (DR) screening often report high area under the receiver operating characteristic curve (AUROC) on tabletop fundus datasets while omitting calibration, severe-disease safety, and decision-curve utility under portable hardware shift.

**Methods:** A frozen multi-backbone selective-prediction ensemble trained exclusively on tabletop Brazilian fundus photographs (BRSET v1.0.0) was audited on an internal BRSET holdout (2,557 patients; 4,878 images; Canon CR and Nikon NF5050 cameras; referable DR prevalence 5.37%) and evaluated strictly zero-shot without recalibration on the external handheld mBRSET v1.0 dataset (5,164 Phelcom Eyer images; 4,884 graded; 280 ungradable; prevalence 17.65%). Prespecified gates assessed discrimination, calibration, sight-threatening DR (ICDR >= 3) false negatives, abstention error enrichment, patient-cluster decision-curve analysis (DCA), and subgroup drift.

**Results:** Internal BRSET replay achieved AUROC 0.9820, O:E 0.9621, 15-bin ECE 0.0057, and 4.936-fold abstention error enrichment, yet failed camera abstention parity (Nikon 19.07% vs Canon 8.67%) and showed negative abstention-as-referral net benefit versus ConvNeXt-Small. On zero-shot handheld mBRSET, discrimination remained high (AUROC 0.9299, 95% CI 0.9146–0.9434), yet calibration collapsed (O:E 1.9123, ECE 0.0842, CITL +2.2423), 33/294 (11.22%) sight-threatening DR images were confident false negatives, and abstention-as-referral DCA reversed to positive at thresholds 0.05 (+0.00695) and 0.10 (+0.00462).

**Conclusions:** High zero-shot AUROC concealed severe under-prediction, sight-threatening false negatives, and prevalence-dependent DCA sign reversal, establishing that handheld screening requires local recalibration and clinician-audited operating thresholds before deployment.

---

## 1. Introduction

Automated retinal screening for referable diabetic retinopathy (ICDR grade >= 2) and sight-threatening diabetic retinopathy (STDR; ICDR grade >= 3) represents a flagship application of medical imaging artificial intelligence [1,2]. To expand reach into primary care and community clinics, screening programs increasingly rely on low-cost portable smartphone-based fundus cameras rather than stationary tabletop cameras [4,5]. However, handheld retinal acquisition alters optics, illumination, field geometry, artifact frequency, and baseline disease prevalence simultaneously.

Clinical prediction reporting and algorithmic audit frameworks—including the Medical Algorithmic Audit [7], the Van Calster calibration hierarchy [8], decision-curve analysis (DCA) [9], TRIPOD+AI [10], CLAIM 2024 [11], and STARD-AI [12]—warn that high pooled discrimination cannot verify clinical safety across deployment environments. When a screening algorithm incorporates selective prediction (deferring uncertain or low-quality images to human graders), operational net benefit depends jointly on probability calibration, baseline prevalence, referral workflow policy, and worst-case miss rates for vision-threatening disease.

In this retrospective dry-lab audit, we evaluate a frozen selective-prediction DR ensemble developed exclusively on tabletop photographs from the Brazilian Multilabel Ophthalmological Dataset (BRSET v1.0.0) [2,3] across two distinct regimes: (1) a fixed-seed secondary clinical-utility audit on the locked internal BRSET patient holdout and (2) a strictly zero-shot external validation on the handheld Mobile Brazilian Retinal Dataset (mBRSET v1.0) [4,5] with zero target-site threshold tuning or recalibration. Rather than optimizing post-hoc metrics, we enforce pre-specified safety gates and report every internal HOLD and external FAIL finding transparently.

---

## 2. Methods

### 2.1 Cohorts, Hardware Shift, and Endpoints

Source photographs and labels were obtained from PhysioNet [6] under executed data use agreements with zero direct human-subject contact. Both cohorts originate from distinct Brazilian clinical populations with paired hardware and care-setting shifts:

- **Internal tabletop cohort (BRSET v1.0.0; doi:10.13026/xcxw-8198):** Comprises 16,266 retinal images from 8,524 patients acquired at three tertiary outpatient centers in Sao Paulo, Brazil using stationary Canon CR and Nikon NF5050 cameras [2,3]. Model development used a patient-disjoint training and calibration split; the locked internal holdout comprised 2,557 unseen patients contributing 4,878 images (referable DR prevalence 5.37%, n = 262 positive images; STDR n = 162; Canon CR n = 3,184 vs Nikon NF5050 n = 1,694).
- **External handheld cohort (mBRSET v1.0; doi:10.13026/qxpd-1y65):** Comprises 5,164 photographs from 1,291 patients acquired in ambulatory diabetes-outreach settings in Bahia, Brazil using the portable smartphone-mounted Phelcom Eyer handheld camera [4,5]. Across all 5,164 images, 280 lacked an ICDR severity grade (ungradable; 267 explicitly labeled inadequate quality) and 4,884 carried ICDR grades 0 to 4 (referable DR prevalence 17.65%, n = 862 positive images; STDR n = 294). Because handheld hardware, outreach site, and a 3.29-fold baseline prevalence jump (5.37% to 17.65%) co-occur completely between BRSET and mBRSET, all cross-cohort differences reflect composite hardware-plus-setting shift rather than an isolated optical effect.

The primary binary endpoint was referable DR (ICDR >= 2 vs 0–1) [1]. The primary clinical safety endpoint was confident false-negative misclassification of sight-threatening DR (ICDR >= 3 classified as decided negative at operating probability 0.50).

### 2.2 Frozen Architecture, Comparators, and Selective Abstention Rule

The primary evaluated model was a frozen multi-backbone retinal ensemble combining Swin-Base [14] and ConvNeXt-Small [15] encoders trained strictly on BRSET development splits with auxiliary image-quality prediction heads and BRSET development-split Platt probability calibration. Two single-backbone standard comparators trained on identical BRSET splits served as external benchmarks: ResNet50 [13] and ConvNeXt-Small [15].

The selective-prediction policy flagged an image for human deferral (HOLD) if any of three frozen BRSET-calibrated triggers fired: (1) predicted inadequate-quality probability >= 0.45, (2) predicted referable-DR probability within the intermediate uncertainty band [0.15, 0.65], or (3) cross-backbone logit disagreement >= the 96th percentile locked on BRSET development (2.8433). On mBRSET, all weights, Platt parameters, and abstention cutoffs remained strictly frozen with zero target-site recalibration or refitting.

### 2.3 Prespecified Audit Gates, Statistical Analysis, and Disclosure Control

Seven prespecified audit domains governed the evaluation:

1. **Calibration and discrimination (E1):** Referable DR AUROC with 2,000-replicate patient-cluster bootstrap 95% confidence intervals (CIs), Brier score, observed-to-expected (O:E) event ratio, calibration-in-the-large (CITL), logistic calibration slope, and 15-bin expected calibration error (ECE). Calibration gates required O:E within [0.80, 1.20], slope within [0.80, 1.20], and 15-bin ECE <= 0.030.
2. **Abstention stability and camera parity (E2):** External abstention rate capped at <= 1.5 times the BRSET pooled baseline (18.42%) and <= 25% absolute deployability ceiling, with within-BRSET camera parity capped at <= 1.5 times Canon CR.
3. **Sight-threatening DR safety (E3):** Zero-tolerance screen for confident false negatives among ICDR >= 3 images at operating threshold 0.50, reported with Clopper-Pearson one-sided 95% upper confidence bounds.
4. **Decision-curve analysis (E4):** Patient-cluster bootstrap net-benefit differences versus ConvNeXt-Small across clinically plausible referral thresholds (pt = 0.05, 0.10, and 0.20, plus extended BRSET grid 0.01 to 0.40) under both continuous risk scoring and a clinically conservative abstention-as-referral policy (treating all deferred HOLD images as referred) [9].
5. **Selective error enrichment and ungradable capture (E5–E6):** Forced-error enrichment ratio comparing error rates in abstained versus decided images (requiring 95% CI lower bound > 1.0 and target >= 3.0), capture rate of ungradable empty-ICDR photographs, and a descriptive contralateral sibling-eye proxy (explicitly non-causal).
6. **Unit-of-analysis sensitivity and subgroup shift (E7):** Eye-level and patient-level maximum-risk aggregation on mBRSET, plus 10-bin ECE, O:E, AUROC, and hold rates across camera, sex, age band, diabetes duration, insulin status, image artifacts, and macular edema. Individual race and ancestry were verified absent from both source metadata tables and designated non-auditable rather than proxied by geography.

All human patient, eye, and event counts between 1 and 9 were suppressed (<10) with complementary masking across totals and derived rates to comply strictly with PhysioNet data use agreements. Protocol deviations—specifically executing fixed-seed replay and zero-shot GPU inference on an ephemeral single-tenant encrypted cloud workstation destroyed immediately upon completion rather than local hardware, and correcting two legacy summary-generator string bugs—are fully documented in Supplementary Appendix S1. Reporting completeness was self-assessed against TRIPOD+AI [10] and CLAIM 2024 [11].

---

## 3. Results

### 3.1 Cross-Cohort Overview: High Zero-Shot AUROC Co-Occurs With Calibration Collapse

On the locked internal BRSET holdout (2,557 patients; 4,878 images), fixed-seed secondary replay closely matched the original single-shot sealed evaluation within 0.0007 on every discrimination and calibration metric (Table 1; Figure 1): referable DR AUROC 0.9820 (sealed 0.9818; ConvNeXt-Small 0.9744; ResNet50 0.9548), AUPRC 0.8897, Brier score 0.0151, 15-bin ECE 0.0057, O:E ratio 0.9621, and calibration slope 0.9323. Nevertheless, internal clinical-utility auditing downgraded BRSET to an overall HOLD verdict because Nikon NF5050 cameras triggered 2.20-fold more abstentions than Canon CR (19.07% vs 8.67%), confident STDR false negatives were non-zero (<10 of 162, suppressed), and abstention-as-referral DCA lost net benefit relative to ConvNeXt-Small.

| Metric or Audit Gate | Internal Tabletop BRSET (n = 4,878; 2,557 Patients) | Zero-Shot Handheld mBRSET (n = 4,884 Graded; 5,164 Total) | Cross-Cohort Shift / Verdict |
| :--- | :---: | :---: | :---: |
| **Referable DR Prevalence (ICDR >= 2)** | 5.37% (262 / 4,878) | 17.65% (862 / 4,884) | 3.29-fold prevalence jump |
| **Ensemble AUROC (95% CI)** | 0.9820 (sealed 0.9818) | 0.9299 (0.9146–0.9434) | -0.0521 (high rank preserved) |
| **Comparator AUROC: ConvNeXt / ResNet50** | 0.9744 / 0.9548 | 0.9357 / 0.8248 | ConvNeXt slightly ahead (+0.0058) |
| **Observed-to-Expected Ratio (O:E)** | 0.9621 | 1.9123 | Severe under-prediction (FAIL) |
| **Calibration-in-the-Large (CITL)** | -0.1816 | +2.2423 | +2.4239 logit intercept shift |
| **Calibration Slope / 15-Bin ECE** | 0.9323 / 0.0057 | 1.2129 / 0.0842 | 14.8-fold ECE degradation (FAIL) |
| **Brier Score (Full Coverage)** | 0.0151 | 0.0818 | 5.4-fold Brier increase |
| **Abstention Rate (Graded / All)** | 12.28% (599 / 4,878) | 15.32% (748 / 4,884) / 18.24% | Within 1.5x pooled cap (PASS) |
| **Abstention Error Enrichment (95% CI)** | 4.936x (3.190–7.279) | 3.991x (3.264–4.889) | Strong error concentration (PASS) |
| **Sight-Threatening DR Confident FNs** | <10 / 162 (suppressed; HOLD) | 33 / 294 (11.22%; upper 14.72%) | Critical safety failure (FAIL) |
| **Overall Governance Verdict** | **HOLD** | **FAIL** | Do not deploy zero-shot |

*Table 1. Primary discrimination, calibration, selective-prediction, and sight-threatening diabetic retinopathy safety metrics across internal tabletop BRSET replay and pure zero-shot handheld mBRSET external validation.*

Under pure zero-shot transfer to handheld mBRSET (4,884 graded images), the frozen ensemble preserved high discrimination (AUROC 0.9299, 95% CI 0.9146–0.9434), slightly behind ConvNeXt-Small (0.9357) and substantially ahead of ResNet50 (0.8248). However, calibration failed every prespecified gate (E1 FAIL): O:E rose to 1.9123 (systematic risk under-prediction by nearly half), CITL shifted to +2.2423, logistic intercept reached +3.1321, calibration slope steepened to 1.2129, 15-bin ECE surged 14.8-fold to 0.0842 (ConvNeXt-Small 0.0802; ResNet50 0.1000), and full-coverage Brier score climbed to 0.0818.

![Figure 1. Cross-cohort discrimination preservation versus severe zero-shot calibration collapse from tabletop BRSET to handheld mBRSET.](figures/fig1_cross_cohort_discrimination_vs_calibration.png)

### 3.2 Selective Prediction, Ungradable Capture, and Sight-Threatening DR Failure

Across both cohorts, selective abstention meaningfully concentrated prediction errors and poor-quality images (Figure 3A). Internally on BRSET, abstained images (12.28%, 599/4,878) exhibited a 6.34% forced-error rate versus 1.29% among decided images (4.936-fold enrichment; 95% CI 3.190–7.279), with inadequate-quality images enriched nearly 10-fold in abstained versus decided sets (53.92% vs 5.61%). Externally on mBRSET, abstention remained within the 1.5-fold pooled rate cap (15.32% on graded images, 748/4,884; 18.24% across all 5,164 images), enriched forced errors 3.991-fold (25.67% vs 6.43%; 95% CI 3.264–4.889) and referable DR prevalence 3.09-fold (41.31% vs 13.37%), and routed 194/280 (69.29%) ungradable empty-ICDR handheld images to HOLD. Trigger decomposition shifted from quality-dominant abstention on BRSET (inadequate quality 76.46%, uncertainty band 11.02%, ensemble disagreement 18.70%) toward substantially greater epistemic disagreement and probability uncertainty on mBRSET (59.89%, 21.26%, and 33.69%). Among the 748 abstained mBRSET images, 83.29% had a decided contralateral eye (descriptive proxy only).

Despite strong error enrichment, abstention did not protect against vision-threatening false negatives (E3 FAIL; Figure 3A). Among 294 graded mBRSET images with sight-threatening DR (ICDR >= 3), the frozen ensemble routed 176 (59.86%) to decided positive and 85 (28.91%) to HOLD, leaving **33 confident false negatives (11.22%; Clopper-Pearson 95% upper bound 14.72%)** cleared as negative at operating probability 0.50. Because under-calibration depressed predicted probabilities across the cohort (O:E 1.9123), a fixed 0.50 threshold became overly permissive. Unit-of-analysis sensitivity confirmed that this failure persisted at both eye-level maximum risk (2,523 eyes; AUROC 0.9324; ECE 0.0801; 10/167 confident STDR false negatives) and patient-level maximum risk (1,287 patients; AUROC 0.9260; ECE 0.0918; <10/99 confident STDR false negatives, suppressed).

### 3.3 Cross-Cohort Reversal in Decision-Curve Net-Benefit Differences

Decision-curve analysis exposed a striking cross-cohort sign reversal driven by the interaction between abstention policy, baseline prevalence, and probability miscalibration (Table 2; Figure 2). Under continuous probability scoring without abstention, the ensemble showed no statistically significant net-benefit advantage over ConvNeXt-Small on either cohort across pt = 0.05, 0.10, and 0.20 (all 95% patient-cluster CIs crossed zero). Under the clinically conservative abstention-as-referral policy (HOLD = Refer), however, net-benefit differences reversed sign completely:

| Decision Threshold (pt) | BRSET Continuous Delta NB vs ConvNeXt (95% CI) | BRSET Abstention=Refer Delta NB vs ConvNeXt (95% CI) | mBRSET Continuous Delta NB vs ConvNeXt (95% CI) | mBRSET Abstention=Refer Delta NB vs ConvNeXt (95% CI) |
| :---: | :---: | :---: | :---: | :---: |
| **0.05** | -0.00001 (-0.00117 to +0.00111) | **-0.00488 (-0.00621 to -0.00351)** | -0.00167 (-0.00489 to +0.00143) | **+0.00695 (+0.00250 to +0.01167)** |
| **0.10** | +0.00118 (-0.00039 to +0.00270) | **-0.00954 (-0.01138 to -0.00760)** | -0.00314 (-0.00651 to +0.00005) | **+0.00462 (+0.00007 to +0.00980)** |
| **0.20** | +0.00005 (-0.00148 to +0.00153) | **-0.02440 (-0.02727 to -0.02141)** | +0.00005 (-0.00301 to +0.00310) | +0.00041 (-0.00523 to +0.00691) |

*Table 2. Cross-cohort decision-curve incremental net benefit (NB) versus ConvNeXt-Small with 2,000-replicate patient-cluster bootstrap 95% confidence intervals.*

On low-prevalence BRSET (5.37%), referring all 599 abstained images (true referable DR prevalence inside HOLD only 6.68%) generated excessive false-positive referrals, reducing net benefit significantly at every threshold from pt = 0.02 (-0.00208) through pt = 0.40 (-0.06909). Conversely, on higher-prevalence, severely under-calibrated mBRSET (17.65% overall; 41.31% referable DR inside HOLD), referring abstained images partially offset the frozen model's systematic probability under-prediction, producing statistically significant positive net-benefit gains over ConvNeXt-Small at pt = 0.05 (+0.00695) and pt = 0.10 (+0.00462). Critically, this positive mBRSET DCA artifact cannot override calibration collapse or 33 missed STDR cases; it demonstrates that abstention-as-referral can mask under-calibration by acting as a crude sensitivity rescue.

![Figure 2. Cross-cohort sign reversal in decision-curve incremental net benefit for abstention-as-referral versus continuous probability scoring.](figures/fig2_dca_cross_cohort_reversal.png)

### 3.4 Subgroup Shift and Clinical-Stratum Calibration Degradation

Subgroup auditing confirmed that calibration failure was pervasive across every adequate demographic, clinical, and image-quality stratum in mBRSET, whereas BRSET maintained near-ideal calibration across cameras and sex (Table 3; Figure 3B). On BRSET, Canon CR and Nikon NF5050 achieved nearly identical AUROC (0.9809 vs 0.9845) and 10-bin ECE (0.0065 vs 0.0060), yet Nikon NF5050 triggered 2.20-fold higher abstention (19.07% vs 8.67%), violating device-parity workload constraints.

| Cohort and Stratum | Images (n) | Positive (n) | Ensemble AUROC | ConvNeXt AUROC | 10-Bin ECE | O:E Ratio | Hold Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BRSET: Canon CR** | 3,184 | 170 | 0.9809 | 0.9704 | 0.0065 | 0.9569 | 8.67% |
| **BRSET: Nikon NF5050** | 1,694 | 92 | 0.9845 | 0.9847 | 0.0060 | 0.9718 | 19.07% |
| **mBRSET: Female** | 3,185 | 501 | 0.9280 | 0.9399 | 0.0746 | 1.9030 | 15.10% |
| **mBRSET: Male** | 1,699 | 361 | 0.9329 | 0.9304 | 0.1021 | 1.9253 | 15.72% |
| **mBRSET: Age 45–64 y** | 2,449 | 495 | 0.9362 | 0.9390 | 0.0920 | 1.8354 | 13.27% |
| **mBRSET: Age >= 65 y** | 2,028 | 322 | 0.9307 | 0.9423 | 0.0842 | 2.1277 | 18.20% |
| **mBRSET: DM 5–14 y** | 1,886 | 314 | 0.9260 | 0.9333 | 0.0855 | 2.0564 | 15.43% |
| **mBRSET: DM >= 15 y** | 1,252 | 459 | 0.9375 | 0.9433 | **0.1736** | 1.8990 | 20.37% |
| **mBRSET: Insulin Yes** | 1,002 | 421 | 0.9304 | 0.9325 | **0.1826** | 1.7687 | 22.55% |
| **mBRSET: Artifacts Yes** | 3,996 | 750 | 0.9328 | 0.9379 | 0.0890 | 1.9010 | 16.89% |
| **mBRSET: Edema Yes** | 423 | 390 | 0.9102 | 0.9199 | **0.3059** | 1.4966 | 33.57% |

*Table 3. Key hardware, demographic, clinical, and image-quality subgroup metrics across BRSET and mBRSET (full strata including insufficient-event groups and suppressed cells in Supplementary Table S2).*

On mBRSET, calibration error intensified sharply in high-risk clinical subpopulations: 10-bin ECE climbed to 0.1736 in patients with diabetes duration >= 15 years (vs 0.0200 in < 5 years), 0.1826 in insulin-treated patients (vs 0.0598 in non-insulin patients), and 0.3059 in eyes with macular edema (with 33.57% abstention). Visible artifacts affected 3,996 of 4,884 graded handheld photographs (81.82%), more than doubling abstention relative to artifact-free images (16.89% vs 8.22%). Individual race or ancestry was absent from both source datasets and therefore recorded as non-auditable rather than inferred from country of origin.

![Figure 3. Sight-threatening diabetic retinopathy routing failure on handheld mBRSET and subgroup calibration drift across device and clinical strata.](figures/fig3_stdr_safety_and_subgroup_shift.png)

---

## 4. Discussion

### 4.1 Principal Findings and Clinical-Informatics Implications

This two-cohort audit illustrates four operational principles for clinical deployment of retinal AI screening systems:

1. **AUROC alone is an unsafe release metric under portable hardware shift.** A frozen tabletop ensemble achieved 0.9299 zero-shot AUROC on handheld Phelcom Eyer photographs—a headline score often cited as clinically strong—while under-predicting referable DR risk by nearly half (O:E 1.9123, CITL +2.2423) and misclassifying 11.22% of sight-threatening DR images as confident negatives. This mirrors Van Calster's warning that calibration is the Achilles heel of external model transport [8].
2. **Decision-curve utility depends on the interplay of prevalence, miscalibration, and workflow policy.** Escalating abstained images to full ophthalmologist referral hurt net benefit across nearly all thresholds on low-prevalence tabletop BRSET (5.37%) yet yielded positive incremental net benefit at pt = 0.05 and 0.10 on under-calibrated, higher-prevalence handheld mBRSET (17.65%). Evaluating selective prediction therefore requires pairing DCA with calibration diagnostics and severe-disease miss bounds so that referral-heavy abstention does not disguise miscalibrated risk outputs.
3. **Device-parity workload auditing is essential even within well-calibrated datasets.** Inside BRSET, Nikon NF5050 and Canon CR showed virtually identical AUROC and ECE, yet Nikon triggered 2.20-fold more human reviews—a workflow disparity invisible to pooled accuracy metrics.
4. **Quality-driven abstention is useful but insufficient without local recalibration.** Routing 69.29% of ungradable handheld images and enriching forced errors 3.99-fold demonstrates genuine signal in the quality-and-disagreement abstention head, yet leaving 33/294 STDR cases as confident negatives proves that an abstention gate cannot substitute for site-specific intercept recalibration and lower clinical referral operating points.

### 4.2 Limitations

Five boundaries frame this study. First, BRSET and mBRSET differ simultaneously in camera hardware (tabletop Canon/Nikon vs handheld Phelcom Eyer), geographic care setting (Sao Paulo tertiary clinics vs Bahia diabetes outreach), and baseline prevalence (5.37% vs 17.65%); device optics cannot be causally separated from population shift. Second, both evaluations are retrospective dry-lab analyses by a single non-clinician investigator without prospective clinical adjudication or ophthalmologist sign-off. Third, 10/15-bin reliability curve coordinates were not saved during the initial single-shot runs, and both splits are permanently retired from further model tuning to prevent leakage; consequently, post-hoc recalibration curves are deferred to a future independent handheld cohort. Fourth, individual race and ancestry fields are absent from both public datasets, preventing equity auditing along that axis. Fifth, contralateral sibling-eye availability (83.29%) is purely descriptive and does not substitute for same-eye repeat photography.

### 4.3 Conclusions

High zero-shot discrimination on portable handheld retinal photographs masked severe probability under-prediction, an 11.22% confident false-negative rate for sight-threatening diabetic retinopathy, and a prevalence-driven sign reversal in abstention-as-referral decision-curve net benefit. Pre-deployment clinical governance for portable DR screening should require mandatory site-specific calibration updating, device-stratified abstention workload bounds, explicit sight-threatening DR miss ceilings, and prospective clinician-in-the-loop validation prior to patient care.

---

## 5. Declarations

**CRediT Author Contributions.** Byung Chul (Alex) Lee: Conceptualization, Methodology, Software, Validation, Formal analysis, Data curation, Visualization, Writing – original draft, Writing – review & editing.

**Ethics Approval.** Secondary computational analysis of de-identified public retinal datasets (BRSET v1.0.0 and mBRSET v1.0 on PhysioNet) approved by their originating institutional review boards under signed PhysioNet Data Use Agreements with zero direct human-subject contact or re-identification.

**Data and Code Availability (Dual Licensing).** Raw fundus photographs and clinical tables are governed directly by PhysioNet (BRSET v1.0.0: doi:10.13026/xcxw-8198; mBRSET v1.0: doi:10.13026/qxpd-1y65); zero participant-level images, identifiers, or trained weights are redistributed. Open verification and figure-reproduction scripts are archived under the MIT License, and disclosure-controlled aggregate evidence receipts and documentation are archived under CC BY 4.0 at https://github.com/RISCON-Labs/galenos-public and Zenodo Concept DOI 10.5281/zenodo.25403041.

**Funding.** None (self-funded independent computational research by RISCON Labs; USD 0 external grant or commercial sponsor funding).

**Competing Interests.** Byung Chul (Alex) Lee is Founder and Principal Investigator of RISCON Labs (Busan, Republic of Korea), which develops clinical-audit software. No commercial medical-device products, external grants, sponsorships, or payments to external clinicians exist.

**Declaration of Generative AI and AI-Assisted Technologies.** Large language models (Anthropic Claude, OpenAI GPT, and Google Gemini families) assisted under sole human author direction with software engineering, pre-evaluation static code review, figure scripting, and English prose editing. Zero retinal images or participant-level records were transmitted to external APIs. No AI system is listed as an author, and the human author verified all computations, numerical anchors, figures, and claims.

---

## References

1. Wilkinson CP, Ferris FL 3rd, Klein RE, Lee PP, Agardh CD, Davis M, et al. Proposed international clinical diabetic retinopathy and diabetic macular edema disease severity scales. Ophthalmology. 2003;110(9):1677–1682. doi:10.1016/S0161-6420(03)00475-5
2. Nakayama LF, Restrepo D, Matos J, Ribeiro LZ, Malerbi FK, Celi LA, Regatieri CS. BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos. PLOS Digit Health. 2024;3(7):e0000454. doi:10.1371/journal.pdig.0000454
3. Nakayama LF, Goncalves M, Zago Ribeiro L, Santos H, Ferraz D, Malerbi F, et al. A Brazilian Multilabel Ophthalmological Dataset (BRSET) (version 1.0.0). PhysioNet. 2023. doi:10.13026/xcxw-8198
4. Wu C, Restrepo D, Nakayama LF, Zago Ribeiro L, Shuai Z, Barboza NS, et al. A portable retina fundus photos dataset for clinical, demographic, and diabetic retinopathy prediction. Sci Data. 2025;12(1):323. doi:10.1038/s41597-025-04627-3
5. Nakayama LF, Zago Ribeiro L, Restrepo D, Santos Barboza N, Dias Fiterman R, Vieira Sousa ML, et al. mBRSET, a Mobile Brazilian Retinal Dataset (version 1.0). PhysioNet. 2024. doi:10.13026/qxpd-1y65
6. Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PC, Mark RG, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. Circulation. 2000;101(23):e215–e220. doi:10.1161/01.CIR.101.23.e215
7. Liu X, Glocker B, McCradden MM, Ghassemi M, Denniston AK, Oakden-Rayner L. The medical algorithmic audit. Lancet Digit Health. 2022;4(5):e384–e397. doi:10.1016/S2589-7500(22)00003-6
8. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17(1):230. doi:10.1186/s12916-019-1466-7
9. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Med Decis Making. 2006;26(6):565–574. doi:10.1177/0272989X06295361
10. Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378
11. Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update. Radiol Artif Intell. 2024;6(4):e240300. doi:10.1148/ryai.240300
12. Sounderajah V, Guni A, Liu X, et al. The STARD-AI reporting guideline for diagnostic accuracy studies using artificial intelligence. Nat Med. 2025;31(10):3283–3289. doi:10.1038/s41591-025-03953-8
13. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. Proc IEEE Conf Comput Vis Pattern Recognit (CVPR). 2016:770–778. doi:10.1109/CVPR.2016.90
14. Liu Z, Lin Y, Cao Y, Hu H, Wei Y, Zhang Z, et al. Swin Transformer: hierarchical vision transformer using shifted windows. Proc IEEE/CVF Int Conf Comput Vis (ICCV). 2021:9992–10002. doi:10.1109/ICCV48922.2021.00986
15. Liu Z, Mao H, Wu CY, Feichtenhofer C, Darrell T, Xie S. A ConvNet for the 2020s. Proc IEEE/CVF Conf Comput Vis Pattern Recognit (CVPR). 2022:11966–11976. doi:10.1109/CVPR52688.2022.01167
