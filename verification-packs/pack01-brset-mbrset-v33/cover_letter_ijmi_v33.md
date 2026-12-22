# Cover Letter — International Journal of Medical Informatics

**Date:** December 22, 2026

**To:**
Editor-in-Chief
*International Journal of Medical Informatics*

**Re:** Original Research Submission — Traditional Subscription Publishing Route (USD 0 APC)
**Title:** High Discrimination Masks Calibration Collapse, Sight-Threatening False Negatives, and Decision-Curve Reversal Under Handheld Fundus Shift: An Internal (BRSET) and Zero-Shot External (mBRSET) Audit of Selective Diabetic Retinopathy Screening

Dear Editor-in-Chief and Editorial Board,

Please consider our Original Research manuscript for publication in the *International Journal of Medical Informatics*. As mobile smartphone-based fundus cameras expand diabetic retinopathy screening into community clinics, algorithms validated on stationary tabletop datasets face simultaneous optical, workflow, and prevalence shifts.

We present a transparent, disclosure-controlled clinical-informatics audit of a frozen multi-backbone selective-prediction diabetic retinopathy ensemble trained solely on tabletop Brazilian photographs (BRSET v1.0.0; internal holdout 2,557 patients, 4,878 images) and evaluated strictly zero-shot without recalibration on the external handheld Phelcom Eyer cohort (mBRSET v1.0; 5,164 images, 4,884 graded, 280 ungradable):

1. **High AUROC masking calibration collapse:** Zero-shot discrimination remained 0.9299 (95% CI 0.9146–0.9434), yet calibration broke across every gate (O:E 1.9123, CITL +2.2423, 15-bin ECE 0.0842, Brier 0.0818), worsening sharply in high-risk diabetes strata (duration >=15 years ECE 0.1736; insulin users 0.1826; macular edema 0.3059).
2. **Sight-threatening DR safety failure despite error-enriching abstention:** Although selective abstention enriched forced errors 4.94-fold internally and 3.99-fold externally and captured 69.29% of ungradable handheld photographs, 33 of 294 sight-threatening DR images (11.22%, 95% upper bound 14.72%) were still cleared as confident negatives at probability 0.50.
3. **Cross-cohort decision-curve sign reversal:** Under an abstention-as-referral policy, incremental net benefit versus ConvNeXt-Small reversed from significantly negative on low-prevalence tabletop BRSET (-0.00488 to -0.02440 across pt = 0.05–0.20) to significantly positive on under-calibrated handheld mBRSET (+0.00695 at pt = 0.05; +0.00462 at pt = 0.10), illustrating how heavy referral escalation can mask probability miscalibration.

### Publishing Route, Preprint History, Authorship, AI Disclosure, and Licensing
- **Traditional Subscription Route (USD 0 APC):** I explicitly elect the **Traditional Subscription publishing route (USD 0 APC)** rather than paid Gold Open Access.
- **Preprint & exclusivity disclosure:** This study is permanently archived as a public preprint on Zenodo (Concept DOI 10.5281/zenodo.25403041, updated from v1.0 to this journal-grade v3.3 manuscript). An earlier v1.0 draft submitted to medRxiv (MEDRXIV/2026/370931) was declined at initial screening on December 22, 2026 as out of scope under medRxiv's policy on computational analyses of public datasets (FAQ#computational-papers; not a peer review of scientific merit). This manuscript is not under consideration at any other peer-reviewed journal.
- **Independent non-clinician authorship & competing interests:** I am an independent computational researcher and founder of RISCON Labs (Busan, Republic of Korea) submitting without clinical co-authors. No external grant funding, commercial sponsorships, medical-device revenue, or clinician payments were received. Prospective clinician-audited validation and local recalibration are explicitly framed as mandatory before clinical use.
- **Generative AI disclosure (Elsevier / ICMJE policy):** Large language models (Anthropic Claude, OpenAI GPT, and Google Gemini) assisted under my sole human direction with software engineering, static code review, figure scripting, and prose editing. Zero retinal images or participant-level data entered external APIs; no AI system is listed as an author; I verified every analysis, figure, and numerical claim personally.
- **Open code and aggregate data:** Verification and figure-reproduction scripts are released under the **MIT License**, and disclosure-controlled aggregate receipts are released under **CC BY 4.0** at https://github.com/RISCON-Labs/galenos-public and https://doi.org/10.5281/zenodo.25403041.

Thank you for your time and editorial consideration.

Sincerely,

**Byung Chul (Alex) Lee**
Founder & Principal Investigator, GALENOS Medical Research Group, RISCON Labs
Busan, Republic of Korea
ORCID: 0009-0009-6157-1839
Email: alex@risconlabs.com
