# GALENOS B02 Phase 2a Pre-Locked Remediation Protocol: `eICU-CRD v2.0` (`GALENOS_v43`)

- **Protocol Status:** `PHASE_2A_DESIGN_AND_BUCKET_B_CV_ONLY (SEALED_BUCKET_A_ROWS_READ: 0, external_emails: 0)`
- **Track:** `B02` (`sepsis-ards`, Multi-Center ICU 24-Hour In-Hospital & ICU Mortality Transfer)
- **Date:** `2026-12-20`
- **Lineage & Baseline Receipt:** Frozen `v4.2` single-shot `S-20261216-5355` + Pack #02 clinical-utility replay (`output_hash: 141f1ac990223fed4311829ea25eb875d7d96599fff9fc43efc1260ef58b2c92`; Zenodo Concept DOI `10.5281/zenodo.25403056`; `MEDRXIV/2026/370932`, under screening).
- **Governance Rule:** Strict physical and procedural separation between **Phase 2a** (engineering remediation + hospital-grouped CV strictly inside already-burned `SEALED_BUCKET_B` and `MIMIC-IV v3.1 DEV`) and **Phase 2b** (optional single-shot confirmation on unopened `SEALED_BUCKET_A`). Phase 2b requires: (1) Phase 2a Directive 22 readiness `>= 0.80` on identical Pack #02 gates, (2) independent non-author static code audit (`AUDIT`), (3) Sillok `PREDICTION` lock before reading a single `Bucket A` row, and (4) explicit principal approval.
- **Unopened Reserve Status:** `SEALED_BUCKET_A` (`60,254` stays / `43,603` patients; hospital count P7-complement-masked in public packs) remains at **`0` rows read** throughout Phase 2a.
- **Human Auditor Signatures:** `0` (`humanAuditorSignature: null`, `isHumanApproval: false`, `NOT_CLEARED_DRY_LAB_ONLY`).

---

## 1. Code-Verified Root Causes of Frozen `v4.2` Failures on `Bucket B` (`62` Hospitals / `45,036` Stays)

Frozen `v4.2` passed pooled discrimination and continuous Decision Curve Analysis (`InHospital AUROC 0.8705`, `ICU AUROC 0.8996`), yet failed two safety gates disclosed in Pack #02 (`Track Verdict: HOLD | PASS 2 / FAIL 2`). Direct inspection of frozen `lib/run_stage1b_icu.py`, `lib/run_stage1b_icu_v42.py`, and `phase2_eval_icu.py` exposed four exact structural causes:

1. **Derived-Feature Masking Leak During Shift Augmentation (`run_stage1b_icu.py:118-195`, `run_stage1b_icu_v42.py:70-108`):**
   `v4.2` applied `make_hospital_shift_augmented()` *after* computing engineered features. When raw `"urine"` columns were masked to `NaN`, `log_urine_24h`, `sofa_ren`, `sofa_proxy_total`, and `organ_fail_ge2_cnt` remained populated with unmasked values. Identical leaks persisted for `"gcs"` (`sofa_cns`), `"abg"` (`sofa_resp`), `"lactate"` (`age_x_lactate`), and `"liver"` (`log_bili_max`, `log_ast_max`, `log_alt_max`, `ag_calc_alb_corr`, `sofa_liv`). Tree and neural learners bypassed dropout by reading unmasked derived proxies during MIMIC training, then lost calibration and ranking when real `West` hospitals omitted raw physiological streams prior to feature engineering.
2. **Unmodeled Independent `gcs_motor_min` Sub-Score Missingness:**
   In `eICU West` (`13` hospitals, `4,146` stays), `gcs_motor_min` missingness reached `72.02%` versus `26.24%` in Non-West (`+45.78` percentage points), while `gcs_min` missingness was `48.89%` versus `25.29%` (`+23.60` points). Roughly `23%` of `West` stays recorded total GCS without the motor sub-score. Frozen `v4.2` only masked entire GCS blocks jointly.
3. **Missingness-Blind Constant Platt Scaling (`West` Slope Collapse `0.7527`):**
   `v4.2` applied a single global `(a, b)` Platt transform regardless of absent core physiological streams (`GCS`, `Urine`, `ABG`, `Lactate`, `Liver`). Under multi-stream charting gaps (`West` missing `58.88%` urine, `67%` ABG, `72%` motor GCS), unattenuated logits produced severe overconfidence (`calibration_slope = 0.7527`, matched `delta AUROC vs APACHE IVa = -0.0169`).
4. **Logit-Space Disagreement `HOLD` Inversion (`phase2_eval_icu.py:196`):**
   `v4.2` scored epistemic uncertainty via `np.std(L_ex_cal, axis=1)` in unbounded logit space. Near `p -> 0` (near-certain survivors, e.g., `p = 0.001` vs `0.005`), small probability differences map to wide logit dispersion (`std > 0.7`), routing low-error survivors into `HOLD` while skipping decision-boundary patients (`p = 0.25-0.45`). Consequently, `ICU_Mortality_24h` `HOLD` error enrichment inverted to `0.947x` (`95% CI [0.806, 1.099]`).

---

## 2. `GALENOS_v43` Architectural Remedies (Zero Target Labels in Primary Zero-Shot Arm)

1. **Raw-Before-Feature West-Pattern Shift Augmentation (`make_raw_west_shift_augmented`):**
   All stream masking executes on the **raw harmonized dataframe BEFORE `engineer_icu_features_v43()`** runs. Derived indices (`log_urine_24h`, `log_bili_max`, `log_ast_max`, `log_alt_max`, `ag_calc_alb_corr`, `age_x_lactate`, all 6 `sofa_*` components, `sofa_proxy_total`, and `organ_fail_ge2_cnt`) are strictly recomputed from masked raw physiology. Augmentation adds two explicit West-shift regimes on top of uniform 1–4 stream dropout:
   - **Joint West EHR Block (`GCS + Urine + ABG`):** probability `0.35` on augmented copies.
   - **Independent `gcs_motor_min` Sub-Score Dropout:** probability `0.25` leaving total `gcs_min/max/last` intact.
2. **Missingness-Aware Temperature Scaling (`T(m)`, Zero-Shot Primary Arm):**
   Define core-stream missingness fraction `m_frac in [0, 1]` across 6 clinically portable streams (`gcs_total`, `gcs_motor_min`, `urine`, `abg`, `lactate`, `liver`). Fit 3 parameters `(a0, b0, gamma >= 0)` strictly on `MIMIC DEV_VAL` augmented with controlled raw-stream dropout copies (`0` eICU rows or labels touched):
   `z_cal = (a0 * logit(p_blend) + b0) / exp(gamma * m_frac)`.
   Higher missingness (`m_frac` near `0.5-0.8` in `West`) smoothly damps extreme logits without leaking target hospital labels.
3. **Separated Non-Zero-Shot Sensitivity Arm (`GALENOS_v43_HospInterceptAdapted`):**
   To isolate whether residual calibration drift is purely intercept shift, Phase 2a optionally evaluates an out-of-fold hospital-intercept-adapted sensitivity arm strictly labeled **`NON_ZERO_SHOT_SENSITIVITY`**. This arm NEVER counts toward zero-shot headline pass/fail.
4. **Probability-Space Uncertainty Score (`u_v43`) vs Mandatory Simple `H(p)` Baseline:**
   Replace unbounded logit standard deviation with bounded probability-space uncertainty:
   `u_v43 = 0.45 * H(p) + 0.45 * min(1.0, std(p_m) / 0.25) + 0.10 * (m_frac * 4.0 * p * (1.0 - p))`,
   where `H(p) = -(p*log2(p) + (1-p)*log2(1-p))` is normalized binary entropy in `[0, 1]` and `std(p_m)` is inter-family probability dispersion. Every fixed review budget compares `u_v43` head-to-head against pure `H(p)` at identical clinician review volume.

---

## 3. Pre-Locked 4-Arm Clinical Positive Control & Identical Pack #02 Gates

No gate threshold from Pack #02 may be relaxed. Every run scores all four arms simultaneously on identical patient stays and hospital clusters:

| Arm | Role | Target Labels Used |
| :--- | :--- | :--- |
| **`GALENOS_v43_ZeroShot`** | Primary remediation candidate | `0` (strictly MIMIC DEV) |
| **`GALENOS_v42_Frozen`** | Frozen baseline control (`S-20261216-5355`) | `0` (strictly MIMIC DEV) |
| **`B1_LogReg_Recal`** | Simple linear positive control (L2 LogReg + MIMIC Platt) | `0` (strictly MIMIC DEV) |
| **`APACHE_IVa`** | Native eICU clinical standard | Pre-computed eICU benchmark |

### Mandatory Gate Vector (Both `InHospital_Mortality_24h` and `ICU_Mortality_24h`)
1. **Pack #02 Frozen Primary Gates (`G1`–`G6`, exact unrounded float comparisons):**
   - `G1`: External `AUROC >= 0.85`
   - `G2`: Matched `GALENOS AUROC > APACHE_IVa AUROC`
   - `G3`: Matched `GALENOS Brier < APACHE_IVa Brier`
   - `G4`: `AUROC >= best_single_GBDT - 0.001` AND `Brier <= best_single_GBDT + 0.001`
   - `G5`: `15-bin ECE <= 0.030`
   - `G6`: `eligible_subgroups >= 1` AND worst eligible hospital-stratum `AUROC >= 0.82` (Fail-Closed)
2. **Stage-2 Remediation & Clinical Utility Gates (`R1`–`R4`):**
   - `R1`: Global `calibration_slope in [0.80, 1.20]` AND `O:E in [0.80, 1.20]`
   - `R2` (`West` Transportability): `region=West` matched `delta AUROC (GALENOS - APACHE IVa) >= 0.0` AND `West calibration_slope in [0.80, 1.20]`
   - `R3` (`HOLD` Safety Non-Inversion): `HOLD` forced-prediction error enrichment `95%` hospital-cluster CI lower bound `> 1.0` on **BOTH** `InHospital_Mortality_24h` and `ICU_Mortality_24h`
   - `R4` (Continuous DCA): Positive `delta Net Benefit` over `APACHE_IVa` (`95%` cluster CI lower bound `> 0`) across `pt in {0.05, 0.10, 0.15, 0.20}`
3. **Directive 22 Phase 2a Readiness Gate:**
   - `500` hospital-cluster bootstrap draws (`k = 62` hospitals drawn with replacement from `Bucket B`, `seed = 20261220`) must achieve simultaneous pass rate **`>= 0.80`** across `G1..G6 + R1..R3` before requesting any Phase 2b review.

---

## 4. Mandatory Clinical Workload Table & Reliability Curve Output Schema

Every Phase 2a and 2b receipt MUST emit:
1. **Fixed-Budget Clinical Workload Table (`audit_lib/clinical_workload.py`):** At fixed clinician review budgets `b in {5%, 10%, 20%}` (corresponding to `50`, `100`, and `200` clinician reviews per `1,000` ICU stays), report `reviews_per_1000`, `automation_rate`, `error_capture_rate`, `missed_errors_per_1000_automated`, `missed_deaths_per_1000_automated`, `error_enrichment_ratio` (with hospital-cluster `95% CI`), AND head-to-head incremental utility (`delta_error_capture_vs_Hp`, `delta_missed_deaths_per_1000_vs_Hp`, `95% CI`) versus simple `H(p)` at the exact same budget.
2. **Subgroup Automation & Residual Risk Audit:** Per `region`, `teachingstatus`, and `numbedscategory`, report `automation_rate`, `review_rate_per_1000`, `residual_error_rate_automated`, and `missed_deaths_per_1000_automated` under strict P7 `<10` primary + complementary suppression.
3. **15-Bin Calibration Coordinates (`cal_bins`) & Risk-Coverage Curve:** Saved directly in the aggregate receipt so publication reliability plots never require re-running burned splits.

---

## 5. Pre-Locked Scientific Claim Scope & Data Boundary

- **Pre-Locked Claim Scope (Fixed Prior to Any `Bucket A` Access):** Because `SEALED_BUCKET_A` originates from the same `eICU-CRD v2.0` multicenter network as `Bucket B`, any future Phase 2b success MUST be reported strictly as **"pre-sealed hospital-disjoint remediation confirmation within the eICU-CRD multicenter network"**, never as an "independent new external validation cohort."
- **Data Sovereignty & Compute Boundary:** Raw parquets remain strictly inside domestic LAN (`NAS 1` / `RISCON-PC` / `Mac Mini`). Zero patient-level rows or identifiers leave domestic storage. Execution of real `Bucket B` hospital-grouped CV compute (`45,036` stays) requires separate principal approval under `no-heavy-local-compute.md`.
