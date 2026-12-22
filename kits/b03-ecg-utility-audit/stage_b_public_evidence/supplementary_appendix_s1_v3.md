# Supplementary Material — Appendix S1: Spatial Diagnostic Attenuation From 12-Lead to Single-Lead (Lead I) Electrocardiography and Prespecified Internal 1-Year Recorded Mortality Evaluation: A Two-Stage Confirmatory Study on PTB-XL and MIMIC-IV-ECG

**Author:** Byung Chul (Alex) Lee, Independent Researcher (ORCID: 0009-0009-6157-1839)
**Affiliation:** GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea
**Pre-Registration Public Commit:** 4f4df31a92281a28e3e8fdddc0b512d45e5b279b
**Confirmatory Aggregate Receipt Digest (SHA-256):** 52ba6040ac132a7996f82e0f8be693a2195f2bdcce783a8677e9f496cc4c5369
**Licensing:** Code and scripts under MIT License; aggregate receipts and documentation under CC BY 4.0.

---

## Supplementary Figure S1. Prespecified Selective Abstention and Descriptive Demographic Subgroup Performance

![Supplementary Figure S1. Prespecified selective abstention calibration stratification and descriptive sex/age subgroup performance on the untouched internal reserve cohort (n = 11,987). Panel A compares Decided mean predicted risk, Decided observed 1-year recorded mortality, and Deferred observed 1-year recorded mortality across prespecified D3 risk bands, annotating the threshold-0.10 counterfactual binary error ratio and Brier scores. Panel B compares recorded 1-year mortality AUROC for D1 (Age+Sex RCS), D2 (12-Lead ECG Only), and D3 (Combined) across Female, Male, <55 years, 55–72 years, and >=73 years subgroups with D3 logistic calibration slopes.](figures/fig4_selective_hold_and_subgroup_fairness.png)

---

## Supplementary Table S1. Prespecified MIMIC-IV-ECG to PTB-XL Fold 10 Human-Reviewed 12-Lead SCP Label Map

| Diagnostic Endpoint | Frozen PTB-XL 12-Lead SCP Mapping Rule (Fixed Prior to Evaluation) | PTB-XL Fold 10 Positives (n = 2,198) |
| :--- | :--- | :---: |
| Myocardial infarction (primary) | Any SCP statement with diagnostic_class == MI and likelihood >= 50 | 415 (18.88%) |
| Left ventricular hypertrophy (primary) | LVH >= 50 | 177 (8.05%) |
| Atrial fibrillation or flutter (control) | Key presence of AFIB or AFLT in scp_codes | 157 (7.14%) |
| Right bundle branch block | CRBBB >= 50 or IRBBB >= 50 | 166 (7.55%) |
| Left bundle branch block | CLBBB >= 50 or ILBBB >= 50 | 62 (2.82%) |
| Sinus bradycardia | Key presence of SBRAD in scp_codes | 64 (2.91%) |
| Sinus tachycardia | Key presence of STACH in scp_codes | 82 (3.73%) |
| Prolonged QT interval | Key presence of LNGQT in scp_codes | 11 (0.50%) |
| Composite abnormal ECG | scp_codes.get(NORM, 0) < 50 | 1,244 (56.60%) |

*Supplementary Table S1. Deterministic SCP mapping fixed prior to external evaluation. PTB-XL clinical reviewers annotated 12-lead resting ECGs; rhythm and form statements (AFIB, AFLT, SBRAD, STACH, LNGQT) carry likelihood 0.0 by PTB-XL convention, where key presence is the standard benchmark rule [8].*

---

## Supplementary Table S2. Complete 9-Target External Performance and Calibration on PTB-XL Fold 10 (n = 2,198)

| Diagnostic Endpoint | Positives (%) | Ensemble 12L AUROC (95% CI) | Ensemble 1L AUROC (95% CI) | Ensemble AUPRC (12L / 1L) | Ensemble 12L Brier / ECE | Ensemble 12L Slope / O:E | XResNet1D 12L to 1L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sinus tachycardia | 82 (3.73%) | 0.9913 (0.9807 to 0.9978) | 0.9906 (0.9782 to 0.9978) | 0.8818 / 0.8388 | 0.0112 / 0.0117 | 0.80 / 0.78 | 0.9862 to 0.9898 |
| Sinus bradycardia | 64 (2.91%) | 0.9507 (0.9348 to 0.9652) | 0.9448 (0.9289 to 0.9592) | 0.3860 / 0.3348 | 0.0944 / 0.1105 | 0.64 / 0.21 | 0.9450 to 0.9264 |
| Atrial fibrillation or flutter (control) | 157 (7.14%) | 0.9811 (0.9680 to 0.9918) | 0.9771 (0.9604 to 0.9909) | 0.9305 / 0.9161 | 0.0132 / 0.0100 | 1.13 / 0.99 | 0.9795 to 0.9761 |
| Left bundle branch block | 62 (2.82%) | 0.9796 (0.9403 to 0.9992) | 0.9821 (0.9491 to 0.9983) | 0.9022 / 0.8906 | 0.0061 / 0.0082 | 1.14 / 0.88 | 0.9702 to 0.9821 |
| Prolonged QT interval | 11 (0.50%) | 0.9079 (0.8197 to 0.9657) | 0.8623 (0.7598 to 0.9386) | 0.0514 / 0.0325 | 0.0088 / 0.0133 | 0.61 / 0.27 | 0.9213 to 0.8201 |
| Right bundle branch block | 166 (7.55%) | 0.9376 (0.9177 to 0.9564) | 0.8269 (0.7843 to 0.8645) | 0.7614 / 0.5888 | 0.0359 / 0.0356 | 0.88 / 1.89 | 0.9241 to 0.8171 |
| Composite abnormal ECG | 1,244 (56.60%) | 0.8215 (0.8039 to 0.8389) | 0.7776 (0.7574 to 0.7963) | 0.8692 / 0.8395 | 0.3707 / 0.4076 | 0.56 / 3.57 | 0.7521 to 0.7401 |
| Left ventricular hypertrophy (primary) | 177 (8.05%) | 0.9327 (0.9133 to 0.9505) | 0.8523 (0.8230 to 0.8807) | 0.6422 / 0.4456 | 0.0521 / 0.0505 | 0.89 / 0.61 | 0.9172 to 0.8452 |
| Myocardial infarction (primary) | 415 (18.88%) | 0.9186 (0.9034 to 0.9326) | 0.7920 (0.7665 to 0.8150) | 0.7652 / 0.4736 | 0.0833 / 0.0342 | 0.80 / 1.15 | 0.9100 to 0.7715 |

*Supplementary Table S2. Full external discrimination and unrecalibrated probability metrics on native 500-Hz PTB-XL Fold 10 (100% human-reviewed 12-lead ECGs; 3.1% dual-reviewer second opinion).*

---

## Supplementary Table S3. Complete 10-Target Performance and Calibration on the Internal Reserve Cohort (n = 11,987)

| Endpoint | Pos / n | Ensemble 12L AUROC (95% CI) | Ensemble 1L AUROC (95% CI) | Ensemble AUPRC (12L / 1L) | Ensemble 12L ECE | Ensemble 12L Slope / O:E | XResNet1D 12L to 1L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sinus tachycardia | 1,173 / 11,987 | 0.9967 (0.9956 to 0.9977) | 0.9962 (0.9947 to 0.9975) | 0.9679 / 0.9616 | 0.0040 | 0.88 / 1.01 | 0.9949 to 0.9951 |
| Sinus bradycardia | 1,513 / 11,987 | 0.9922 (0.9896 to 0.9943) | 0.9908 (0.9881 to 0.9930) | 0.9532 / 0.9374 | 0.0052 | 0.94 / 0.99 | 0.9914 to 0.9904 |
| Atrial fibrillation or flutter (control) | 753 / 11,987 | 0.9847 (0.9796 to 0.9893) | 0.9795 (0.9736 to 0.9852) | 0.9063 / 0.8845 | 0.0031 | 1.00 / 0.98 | 0.9822 to 0.9784 |
| Left bundle branch block | 231 / 11,987 | 0.9950 (0.9915 to 0.9973) | 0.9892 (0.9841 to 0.9935) | 0.8917 / 0.7902 | 0.0017 | 1.08 / 0.99 | 0.9937 to 0.9879 |
| Prolonged QT interval | 358 / 11,987 | 0.9637 (0.9557 to 0.9713) | 0.9476 (0.9373 to 0.9574) | 0.5354 / 0.4685 | 0.0056 | 0.89 / 1.08 | 0.9592 to 0.9501 |
| Right bundle branch block | 732 / 11,987 | 0.9936 (0.9917 to 0.9953) | 0.9554 (0.9462 to 0.9639) | 0.9313 / 0.8318 | 0.0036 | 0.99 / 1.00 | 0.9926 to 0.9513 |
| Composite abnormal ECG | 3,528 / 11,987 | 0.9541 (0.9505 to 0.9578) | 0.8818 (0.8745 to 0.8885) | 0.9067 / 0.8105 | 0.0089 | 0.98 / 1.00 | 0.9489 to 0.8761 |
| Left ventricular hypertrophy (primary) | 803 / 11,987 | 0.9556 (0.9491 to 0.9621) | 0.8809 (0.8680 to 0.8941) | 0.7137 / 0.5217 | 0.0071 | 1.08 / 0.98 | 0.9504 to 0.8771 |
| Myocardial infarction (primary) | 1,804 / 11,987 | 0.9431 (0.9379 to 0.9483) | 0.7369 (0.7242 to 0.7494) | 0.7902 / 0.3319 | 0.0088 | 0.95 / 0.98 | 0.9369 to 0.7267 |
| Recorded 1-year all-cause mortality (D2) | 974 / Suppressed (DUA <10 rule) | 0.8221 (0.8087 to 0.8353) | 0.7862 (0.7712 to 0.8004) | 0.3260 / 0.2548 | 0.0067 | 0.96 / 1.02 | 0.8019 to 0.7767 |

*Supplementary Table S3. Full internal reserve metrics (n = 11,987 unique patients). Nine diagnostic endpoints reflect automated ECG-cart statements; recorded 1-year mortality links to MIMIC-IV v3.1 hospital and vital records (974 deaths among 11,978–11,986 eligible patients; exact count of <10 unlinked records suppressed per PhysioNet DUA small-cell rule).*

---

## Supplementary Table S4. Complete Modeled Patient-Level Decision Curve Analysis Grid (Internal Reserve Cohort)

| Threshold (p_t) | Treat All NB | D1 Age+Sex RCS NB | D2 12L ECG NB | D3 Combined NB | Delta NB (D3 - D1, 95% CI) | D3 Beats D1, All & None |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.02 | Suppressed (DUA <10 rule) | 0.0641 | 0.0648 | 0.0659 | +0.0017 (+0.0006 to +0.0029) | Yes |
| 0.05 | Suppressed (DUA <10 rule) | 0.0442 | 0.0506 | 0.0528 | +0.0086 (+0.0066 to +0.0107) | Yes |
| 0.10 | Suppressed (DUA <10 rule) | 0.0228 | 0.0368 | 0.0387 | +0.0159 (+0.0129 to +0.0187) | Yes |
| 0.15 | Suppressed (DUA <10 rule) | 0.0133 | 0.0263 | 0.0269 | +0.0136 (+0.0104 to +0.0167) | Yes |
| 0.20 | Suppressed (DUA <10 rule) | 0.0069 | 0.0171 | 0.0183 | +0.0114 (+0.0083 to +0.0145) | Yes |
| 0.30 | Suppressed (DUA <10 rule) | 0.0000 | 0.0089 | 0.0075 | +0.0075 (+0.0043 to +0.0106) | Yes |

*Supplementary Table S4. Modeled patient-level net benefit (NB) across the prespecified threshold grid (0.02–0.30) with 2,000-replicate bootstrap 95% CIs. Treat-All net benefit is omitted under PhysioNet DUA complementary suppression so the <10 unlinked mortality records cannot be reconstructed arithmetically.*

---

## Supplementary Table S5. Exploratory Prespecified Selective Abstention Action Matrix and Fixed-Band Calibration

**Summary at Prespecified Threshold 0.10 (integer subcells suppressed under PhysioNet DUA <10 primary and complementary suppression because <10 records failed physical-QC checks or lacked mortality linkage):**
- Abstention rate: 10.3% (approximately 1,235 deferred patients; operational target <=25%) | Frozen 90th-percentile inter-model dispersion cutoff = 0.7049.
- Counterfactual binary error rate (threshold 0.10): Deferred 0.2066 vs Decided 0.2090 | Descriptive ratio 0.99-fold (no bootstrap CI) | Decided-only AUROC 0.8368 vs full-cohort 0.8359 | Brier Deferred 0.0772 vs Decided 0.0614 (+25.7%).

| Outcome | Low Risk (p < 0.10 & Decided) | Deferred (Abstained) | High Risk (p >= 0.10 & Decided) |
| :--- | :---: | :---: | :---: |
| No recorded death within 365 days | Suppressed (DUA <10 rule) | Suppressed (DUA <10 rule) | Suppressed (DUA <10 rule) |
| Recorded death within 365 days | Suppressed (DUA <10 rule) | Suppressed (DUA <10 rule) | Suppressed (DUA <10 rule) |

| Fixed D3 Risk Band | Decided Alive / Dead | Decided Obs / Pred Risk | Deferred Alive / Dead | Deferred Obs / Pred Risk |
| :--- | :---: | :---: | :---: | :---: |
| [0.00, 0.05) | Suppressed (DUA <10 rule) / Suppressed (DUA <10 rule) | 1.84% / 1.75% | Suppressed (DUA <10 rule) / Suppressed (DUA <10 rule) | 2.60% / 1.75% |
| [0.05, 0.15) | Suppressed (DUA <10 rule) / Suppressed (DUA <10 rule) | 9.35% / 8.89% | Suppressed (DUA <10 rule) / Suppressed (DUA <10 rule) | 11.85% / 8.76% |
| [0.15, 1.00] | Suppressed (DUA <10 rule) / Suppressed (DUA <10 rule) | 27.60% / 29.03% | Suppressed (DUA <10 rule) / Suppressed (DUA <10 rule) | 33.64% / 31.66% |

*Supplementary Table S5. Disclosure-controlled selective abstention action matrix and fixed-band calibration on the internal reserve cohort.*

---

## Supplementary Table S6. Descriptive Sex and Age Subgroup Performance on the Internal Reserve Cohort

| Subgroup | Total n | Mort1Y Deaths / Eligible | D1 AUROC | D2 AUROC | D3 AUROC | D3 Slope / O:E | 12L MI / AFib AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sex: Female | Suppressed (DUA <10 rule) | Suppressed (DUA <10 rule) / Suppressed (DUA <10 rule) | 0.7811 | 0.8307 | 0.8484 | 0.99 / 0.96 | 0.9506 / 0.9833 |
| Sex: Male | Suppressed (DUA <10 rule) | Suppressed (DUA <10 rule) / Suppressed (DUA <10 rule) | 0.7192 | 0.8124 | 0.8206 | 0.88 / 1.05 | 0.9345 / 0.9855 |
| Sex: Other / Unknown | Suppressed (DUA <10 rule) | Suppressed | Suppressed | Suppressed | Suppressed | Suppressed | Suppressed |
| Age: 55–72 years | 3,974 | Suppressed (DUA <10 rule) / Suppressed (DUA <10 rule) | 0.5727 | 0.7891 | 0.7893 | 1.08 / 1.03 | 0.9419 / 0.9790 |
| Age: >=73 years | 2,951 | Suppressed (DUA <10 rule) / Suppressed (DUA <10 rule) | 0.6173 | 0.7201 | 0.7280 | 0.81 / 0.97 | 0.9267 / 0.9811 |
| Age: <55 years | 5,062 | Suppressed (DUA <10 rule) / Suppressed (DUA <10 rule) | 0.6820 | 0.8111 | 0.8218 | 1.03 / 1.14 | 0.9410 / 0.9772 |

*Supplementary Table S6. Descriptive demographic subgroup discrimination and calibration across sex and prespecified age strata (point estimates without subgroup bootstrap CIs). Integer counts in sex strata and age mortality strata are suppressed under PhysioNet DUA complementary small-cell rules to prevent reconstruction of <10 unknown-sex or unlinked-mortality counts.*

---

## Supplementary Table S7. Cryptographic Provenance Registry and AI Assistance Disclosure Log

| Artifact / Provenance Item | Verified SHA-256 Digest / Record |
| :--- | :--- |
| Pre-Registration Public Git Commit | 4f4df31a92281a28e3e8fdddc0b512d45e5b279b |
| Pre-Registration Code Manifest | b7b726e9fe151eeb93491913c5ab878a579798a04a3022e54227263b2b68bdd6 |
| Frozen Development Weights & Calibration Manifest | b251ad65036828dc99f123cb6c3122a6acca4c1ff22f9f1e0c077b8280eb5a6d |
| Development Cohort Metadata CSV (60,000 subjects) | 66df8edd65e92e2e8e7c15d88d17a420ff7bab6c62cf1f75e30f3d51373fa453 |
| Internal Reserve Cohort Metadata CSV (11,987 subjects) | a8581c3d7e5bf6f7ccfff6ad3ee641e410b6d09178033605af1a3f351ba63382 |
| PTB-XL v1.0.3 Database CSV (doi:10.13026/kfzx-aw45) | 7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b |
| Single-Pass Evaluation Execution Lock Digest | c181f96ac3ec93f94f649f2bb2eaa352a7d66249f9f6a26ccba6d7054185b2f6 |
| Single-Pass Write-Once Evaluation Marker Digest | 11018d027cf96b6c874f3285efb48273f550d0f335017cfd660bd1e504028bb9 |
| Final Aggregate Receipt Output Digest | 52ba6040ac132a7996f82e0f8be693a2195f2bdcce783a8677e9f496cc4c5369 |

**Generative AI Assistance Role Log (Elsevier / ICMJE Policy; December 20–21, 2026):**
- **Human Author (Byung Chul (Alex) Lee):** Study conception, prespecified protocol design, local workstation compute execution, primary-source numerical verification, editorial decisions, and sole accountability.
- **Anthropic Claude, OpenAI GPT, and Google Gemini Model Families (assistive tools only; zero raw ECG waveforms or participant-level records transmitted):** Assisted with software engineering, pre-evaluation static code and manuscript review (checking WFDB header remapping, calibration-split isolation, multiplicity bounds, and PhysioNet DUA small-cell suppression), figure-generation scripting, and prose editing. AI outputs were treated strictly as assistive checks rather than independent clinical adjudication and were verified line-by-line against primary aggregate receipts by the human author.
