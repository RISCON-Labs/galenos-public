# Cover Letter — Journal of Electrocardiology

**Date:** December 22, 2026

**To:**
Editor-in-Chief
*Journal of Electrocardiology*

**Re:** Original Research Submission — Traditional Subscription Publishing Route (USD 0 APC)
**Title:** Spatial Diagnostic Attenuation From 12-Lead to Single-Lead (Lead I) Electrocardiography and Prespecified Internal 1-Year Recorded Mortality Evaluation: A Two-Stage Confirmatory Study on PTB-XL and MIMIC-IV-ECG

Dear Editor-in-Chief and Editorial Board,

Please consider our Original Research manuscript for publication in the *Journal of Electrocardiology*. Using a publicly timestamped, two-stage confirmatory design, we evaluated how much 12-lead electrocardiographic diagnostic signal is preserved or lost when resting 10-second hospital tracings are reduced to single-lead Lead I across external human-reviewed PTB-XL Fold 10 (2,198 native 500-Hz ECGs across 1,904 patients), replicated every lead-loss estimate in an architecture-matched single-network XResNet1D comparator, and reported our prespecified single-center internal reserve analysis of 1-year recorded mortality (11,987 patients) without touching or re-evaluating our retired prior holdout (12,056 patients).

### Core Contributions to the *Journal of Electrocardiology* Readership
1. **External 12-lead-to-Lead-I spatial diagnostic attenuation and architecture-matched replication:** On PTB-XL Fold 10, collapsing 12 leads to Lead I substantially reduced discrimination for 12-lead electrocardiographic myocardial infarction (-0.1267 AUROC; 97.5% CI, -0.1557 to -0.0973) and left ventricular hypertrophy (-0.0804 AUROC; 97.5% CI, -0.1090 to -0.0523) in our five-architecture ensemble and concordantly in an architecture-matched single XResNet1D network (-0.1384 and -0.0720), while preserving atrial fibrillation or flutter (0.9771). We explicitly bound this result to preservation of 12-lead ECG interpretation rather than echocardiographic hypertrophy, clinically adjudicated myocardial infarction, or ambulatory wearable strips.
2. **Cross-archive WFDB header remapping and physical verification:** We document and correct an incompatible channel-4/5 aVF-versus-aVL storage order and five-fold gain difference between MIMIC-IV-ECG and PTB-XL, achieving a 100.00% (2,198/2,198) pass rate on pre-inference Einthoven and Goldberger physical identity checks (<0.02 mV residual).
3. **Prespecified internal 1-year recorded mortality benchmark with transparent boundaries:** On the untouched 11,987-patient MIMIC-IV-ECG internal reserve cohort (974 recorded deaths), combining 12-lead ECG waveforms with a 5-knot restricted cubic spline age-and-sex baseline (D3, AUROC 0.8359, calibration slope 0.9344, O:E 1.0098) improved discrimination (+0.0829 AUROC; 97.5% CI, +0.0683 to +0.0976), Brier score (-0.0063), and modeled net benefit across 6/6 thresholds over age and sex alone (D1, 0.7530; waveform-only D2, 0.8221). We transparently report our negative selective-abstention finding (10.3% deferral; 0.99-fold threshold-0.10 error ratio), external probability calibration drift (composite abnormality O:E 3.57), D1-versus-D3 fitting-split differences, omitted ECG-interval/comorbidity covariates, operational coding of blank death dates as surviving, and the absence of external mortality follow-up in PTB-XL.

### Publishing Route, Preprint Status, Authorship, Competing Interests, AI Disclosure, and Licensing
- **Traditional Subscription Route (USD 0 APC):** I explicitly elect the **Traditional Subscription publishing route (zero article publishing charge, USD 0 APC)** rather than paid Gold Open Access.
- **Preprint & exclusivity disclosure:** This study is archived as a public preprint on Zenodo (Concept DOI 10.5281/zenodo.25406003, updated from v2.0 to this v3.3 confirmatory manuscript). An earlier v2.0 submission to medRxiv (MEDRXIV/2026/370948) was declined at initial screening on December 22, 2026 as out of scope under medRxiv's computational analysis of public data policy (FAQ#computational-papers; explicitly not a peer review of scientific merit). This manuscript is not under consideration at any other peer-reviewed journal.
- **Sole non-clinician authorship & competing interests:** I am an independent computational researcher and founder of RISCON Labs (Busan, Republic of Korea), which develops clinical-audit software, submitting without clinical co-authors. No external grants, commercial sponsor funding, medical-device revenue, patents, or third-party payments were received for this study. Hospital-controlled cardiologist-adjudicated validation is explicitly framed as mandatory prior to any clinical application.
- **Generative AI disclosure (Elsevier / ICMJE policy):** Large language models from the Anthropic Claude, OpenAI GPT, and Google Gemini families assisted under my sole human direction with software engineering, pre-evaluation static code and manuscript review, figure scripting, and prose editing. Zero raw ECG waveforms or participant-level data were transmitted to external APIs. No AI system is listed as an author, and I verified all code, aggregate data, figures, and claims personally.
- **Open code and aggregate data (dual licensing):** All analysis, header-verification, and figure scripts are publicly archived under the **MIT License**, and the prespecified protocol and PhysioNet-DUA-compliant aggregate receipts are archived under **CC BY 4.0** at https://github.com/RISCON-Labs/galenos-public (commit 4f4df31a92281a28e3e8fdddc0b512d45e5b279b).

Thank you for your time and editorial consideration.

Sincerely,

**Byung Chul (Alex) Lee**
Founder & Principal Investigator, GALENOS Medical Research Group, RISCON Labs
Busan, Republic of Korea
ORCID: 0009-0009-6157-1839
Email: alex@risconlabs.com
