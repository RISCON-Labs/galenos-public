# GALENOS B03 (Paper 3) Confirmatory Journal-Upgrade Pre-Seal Protocol (`PROTOCOL_v3_preseal.md`, v3.8)

- **Protocol Version:** `galenos-b03-ecg-v3.8-preseal` (`2026-12-21 KST`; closes all cross-model pre-seal static audit findings from `GPT-6.3 Astra` and `Claude Fable 5.2` across Locks 1–3: strict 13-line native 500 Hz `/mV` exact 120,000-byte WFDB grammar, raw 500 Hz physical-mV HOLD quality flags, single-read `keep_default_na=False` metadata validation prior to waveform reads, authenticated waveform cache provenance, `DEV_FIT`/`DEV_ES` vs 100% unseen `DEV_VAL` separation, strict open-interval H1c equivalence, global cross-table / cross-subgroup positive & negative event P7 disclosure control, script-anchored canonical `governance_sealed/` lock/burn/receipt paths, OS exclusive process mutex, and irreversible `METRICS_STARTED.burn` marker)
- **Target Manuscript:** Paper 3 (`MEDRXIV/2026/370948` return-requested; target journals: *Circulation: Population Health and Outcomes* / *JAMIA* / *Journal of Electrocardiology*, `$0` traditional subscription track)
- **Prior Burned Holdout (PERMANENTLY LOCKED — ZERO RE-INFERENCE):** `ECG_SEALED_A` (`12,056` unique MIMIC-IV-ECG subjects; Sillok `S-20261216-5355`, `output_hash = 4e2084237c2deb92f971ff355ab61e816bc6db048a26a6701f10cbca23517c7e`).
- **Untouched Domestic Confirmatory Reserve:** `ECG_SEALED_B` (`11,987` unique MIMIC-IV-ECG subjects; `opened = false`).
- **Sole External Human-Validated Zero-Shot Cohort:** `PTB-XL` official benchmark test **Fold 10** (`n = 2,198` native 500 Hz 10-second resting 12-lead ECGs across `1,904` unique patients; **100% `validated_by_human == True`**, with exact measured `second_opinion == True` dual-review fraction = `68/2,198` [`3.1%`], reported explicitly without assuming 100% two-cardiologist adjudication; native 500 Hz `records500_fold10` archived verbatim from PhysioNet PTB-XL v1.0.3, `4,396/4,396` `.hea`/`.dat` files, `265,097,300` bytes). *Note: Fold 1 is excluded from evaluation and suppressed to avoid P7 small-cell disclosure.*
- **Compute Policy:** Zero heavy compute executed prior to Founder separate approval (`no-heavy-local-compute.md`). Target execution node after approval: domestic LAN **`RISCON-PC`** (`NVIDIA GeForce RTX 2070 SUPER 8GB`, `31.9 GiB RAM`, `$0` marginal cost, 100% domestic zero-egress LAN, zero patient waveforms sent to external APIs).

---

## Lock 1 — Data Integrity, Lead-Order Swap Unit Test, Preprocessing, and Provenance Boundary

### 1.1 Mandatory Canonical Lead-Order Remap & Failing-by-Default Unit Test
Forensic inspection of raw `.hea` headers revealed a **critical channel-order mismatch** between `MIMIC-IV-ECG 1.0` and `PTB-XL`:
- **`MIMIC-IV-ECG 1.0` canonical training order (12 channels, 0-indexed):**
  `[0: I, 1: II, 2: III, 3: aVR, 4: aVF, 5: aVL, 6: V1, 7: V2, 8: V3, 9: V4, 10: V5, 11: V6]`
- **`PTB-XL` WFDB storage order (12 channels, 0-indexed):**
  `[0: I, 1: II, 2: III, 3: AVR, 4: AVL, 5: AVF, 6: V1, 7: V2, 8: V3, 9: V4, 10: V5, 11: V6]`

**Pre-inference invariant (`require_true`, immune to `python -O`):**
1. The PTB-XL loader MUST parse all 12 channel names dynamically from each `.hea` file, assert **exact cardinality 12 with zero duplicate lead names** (`len(parsed_names) == 12 and len(set(parsed_names)) == 12`), and map `[I, II, III, aVR, aVF, aVL, V1, V2, V3, V4, V5, V6]` explicitly by canonical case-insensitive name (swapping PTB-XL indices `4 ↔ 5`: `AVF -> ch4`, `AVL -> ch5`), aborting immediately on any missing, unknown, or duplicated lead.
2. Standalone unit test `test_ptbxl_lead_swap.py` executes in two strict phases:
   - **Stage A (`0` reserve/external data access):** Synthetic 12-channel impulse fixture confirms `PTB-XL ch5 (AVF)` lands in `MIMIC ch4`, `PTB-XL ch4 (AVL)` lands in `MIMIC ch5`, duplicate-lead and zero-gain `.hea` fixtures raise `GateViolation`, Harrell RCS `K=5` tail linearity (`d2 == 0`) holds, `fast_auroc` matches `sklearn.metrics.roc_auc_score` to `< 1e-12`, P7 2D complementary suppression passes, and `ECG_DEV` decoded physical mV waveforms satisfy Einthoven/Goldberger per-record DC-invariant MAD residuals `< 0.02 mV` on `>= 99.0%` of records (plus exact pre-median physical mV residual logging);
   - **Stage B (executed strictly AFTER lockfile creation, prior to model forward pass on `PTB-XL Fold 10`):** Compute the **per-record DC-invariant median absolute deviation (`MAD = median(|r(t) - median(r)|)`)** across the 1,000 samples (removing only the constant scalar offset introduced by per-lead temporal median centering, while catching any lead-order swap or gain mismatch at `~0.15–0.80 mV >> 0.02 mV`) AND log raw pre-median physical mV residuals for all four Einthoven/Goldberger identities (`II - (I + III)`, `aVR + (I + II)/2`, `aVL - (I - III)/2`, `aVF - (II + III)/2`); assert `< 0.02 mV` on **`>= 99.0%`** of records (`<= 1.0%` tolerance for clinical lead-noise outliers, logging the exact failing-record count), and verify Lead-I extraction uses channel `0` header `"I"`.

### 1.2 Physical-Unit Signal Preprocessing (Identical 500 Hz → 100 Hz Pipeline)
- `ECG_DEV`, `ECG_SEALED_B`, and `PTB-XL Fold 10` (`records500_fold10`) are ALL native **500 Hz** WFDB format-16 12-lead recordings decoded through the **exact same function** (`test_ptbxl_lead_swap.py:parse_wfdb_canonical_12lead_to_100hz(..., expected_fs=500)`): per-lead physical-unit scaling `(raw - baseline) / gain` parsed dynamically from `.hea` (abort on missing/zero gain, handling MIMIC `200.0/mV` vs PTB-XL `1000.0/mV`), explicit lead-name remap to canonical MIMIC channel order `[I, II, III, aVR, aVF, aVL, V1..V6]`, identical 5-sample anti-aliased block average (`5000 -> 1000` samples, 100 Hz), per-lead temporal median subtraction across the 1,000 samples, clipping to `[-10.0, 10.0]` mV, `float16` casting (`(N, 12, 1000)`), and `0` missing `.dat`/`.hea` tolerance (`seen == N`).

### 1.3 Frozen `MIMIC-IV-ECG` → `PTB-XL Fold 10` Human-Validated SCP-Code Label Map
All 9 diagnostic endpoints from `lib/run_stage1c2_ecg.py:PATHOLOGY_COLS` map deterministically to `PTB-XL Fold 10` (`n = 2,198`, `1,904` unique patients; **100% `validated_by_human == True`; all 9 targets `>= 11`, zero P7 small-cell suppression required**):

| MIMIC Target | Frozen PTB-XL SCP Mapping Rule | Fold 10 Positives (`n = 2,198`) |
| :--- | :--- | :---: |
| `y_mi` *(Primary Spatial Target 1)* | Any `diagnostic_class == "MI"` with likelihood `>= 50` | `415` (`18.88%`) |
| `y_lvh` *(Primary Spatial Target 2)* | `LVH >= 50` | `177` (`8.05%`) |
| `y_afib` *(Primary Rhythm Control)* | `"AFIB" in scp_codes` or `"AFLT" in scp_codes` *(single frozen definition; subset counts suppressed per P7 `< 10` complement rule)* | `157` (`7.14%`) |
| `y_rbbb` | `CRBBB >= 50` or `IRBBB >= 50` *(single frozen definition)* | `166` (`7.55%`) |
| `y_lbbb` | `CLBBB >= 50` or `ILBBB >= 50` *(single frozen definition; subset counts suppressed per P7 `< 10` complement rule)* | `62` (`2.82%`) |
| `y_sbrady` | `"SBRAD" in scp_codes` | `64` (`2.91%`) |
| `y_stach` | `"STACH" in scp_codes` | `82` (`3.73%`) |
| `y_longqt` | `"LNGQT" in scp_codes` | `11` (`0.50%`) |
| `y_abnormal` | `scp_codes.get("NORM", 0) < 50` | `1,244` (`56.60%`) |

*(Rhythm/form codes `AFIB`, `AFLT`, `SBRAD`, `STACH`, and `LNGQT` carry likelihood `0.0` in PTB-XL `scp_codes` by official dataset convention; key-presence is the standard PTB-XL mapping.)*

### 1.4 Disjointness & Explicit Label-Provenance Separation
- **Subject Disjointness Proof:** Runtime `require_true` verifies `0` intersection of `subject_hmac` and `rel_path` across `ECG_DEV`, `ECG_SEALED_A` (odd parity `% 2 == 1` on `ECG_SEALED_B` mathematically disjoint from even-parity `ECG_SEALED_A`), and `ECG_SEALED_B`, plus `1` unique record per unique patient in `ECG_SEALED_B` (`11,987` subjects = `11,987` rows), logging SHA-256 digests of `ECG_DEV` CSV/NPY, `ECG_SEALED_B` CSV/NPY, and `ptbxl_database.csv` + native 500 Hz `records500_fold10` manifest.
- **Label-Provenance Boundary:** `ECG_SEALED_B` diagnostic labels are explicitly reported as **MIMIC-IV-ECG automated machine-cart reports**, whereas `PTB-XL Fold 10` diagnostic labels are **independent external human-validated clinical annotations** (`validated_by_human == True`, explicitly reporting the `second_opinion == True` dual-review proportion). `mort_1yr` is evaluated exclusively on `ECG_SEALED_B`.

---

## Lock 2 — Pre-Registered Endpoints, Single Primary Comparators, Mortality Ascertainment, HOLD Semantics, and Multiplicity Policy

### 2.1 Mortality Outcome Ascertainment & Eligibility (`mort_1yr` on `ECG_SEALED_B`)
- Identical to the frozen Phase 1/2 MIMIC-IV-ECG extractor (`MIMIC-IV v3.1 hosp/patients.csv.gz` linked to `mimic-iv-ecg-1.0/machine_measurements.csv`): for patients present in `patients.csv.gz` with a valid `ecg_time`, `mort_1yr = 1` if `patients.dod` (linked by MIMIC-IV v3.1 to BIDMC hospital records and the Massachusetts Registry of Vital Records through up to 1 year post-last hospital discharge) satisfies `0 <= (dod - ecg_time).days <= 365`; `mort_1yr = 0` if `(dod - ecg_time).days > 365` OR `patients.dod` is blank (no recorded death in BIDMC or Massachusetts vital-records linkage); records with negative `(dod - ecg_time).days < 0`, missing `ecg_time`, or unlinked `subject_id` have `mort_1yr = NaN` (`M[:, 9] = 0`) and are excluded strictly from mortality evaluation (`n_mort` logged subject to P7 `< 10` complement masking; zero imputation). Methods and Limitations MUST explicitly disclose that MIMIC-IV v3.1 date-shifts calendar dates and does not provide a patient-level censoring date for unlinked outpatient ECGs or out-of-state deaths, so blank `dod` carries potential right-censoring bias.

### 2.2 Frozen Comparators & Strict `DEV_TRAIN` (`DEV_FIT` / `DEV_ES`) vs `DEV_VAL` Separation (Zero `DEV_VAL` Leakage!)
To eliminate any in-sample `DEV_VAL` contamination of temperature scaling, stacking weights, or epistemic uncertainty `tau_epi_90`:
- `DEV_TRAIN` (`48,000` unique subjects) is deterministically partitioned by `subject_hmac` (`int(subject_hmac[:16], 16) % 8 == 0`) into **`DEV_FIT` (`~42,000`, `7/8`) for gradient updates / tree fitting** and **`DEV_ES` (`~6,000`, `1/8`) for epoch checkpoint selection and GBDT early stopping**. All neural backbones (`12L B1`, `12L GALENOS_v42` 6 backbones, `1L B1`, `1L GALENOS_v42` 3 backbones), both `WaveBio` GBDTs, and `D1_AgeSex_Spline` (+ secondary `D0_AgeSex_Linear` / `D1b_AgeSex_LGBM`) train strictly within `DEV_TRAIN` ONLY (`SEED = 20261215`, **100% zero `DEV_VAL` exposure**).
- **Out-of-sample `DEV_VAL` (`12,000`, strictly unseen by all backbones and GBDTs)** is used exclusively to fit temperature scalers, stacking weights, `D3` combination coefficients, and the 90th-percentile epistemic threshold `tau_epi_90` (`u_epi = std([logit_k(mort_1yr) for k in 6_12L_neural_backbones], ddof=0)`, computed on `DEV_VAL` mortality-eligible subjects `M_va[:, 9] > 0.5`), all frozen by SHA-256 in **Stage A** prior to Stage B:
- **`D1_AgeSex_Spline` (SOLE PRIMARY Demographic Comparator):** Harrell natural/restricted cubic spline on `age` with **`K = 5` knots** placed at `DEV_TRAIN` mortality-eligible finite-age `{5th, 27.5th, 50th, 72.5th, 95th}` percentiles yielding **exact `df = K − 1 = 4` non-intercept spline basis columns** (missing ages imputed to `DEV_TRAIN` mortality-eligible median), plus binary `sex` (`1` df) and `spline(age) × sex` interaction (`4` df) in L2-regularized logistic regression (`C = 1.0`, `9` non-intercept predictors + `1` intercept), fitted strictly on `DEV_TRAIN` (`M_tr[:, 9] > 0.5`). *(Secondary descriptive-only sensitivity: `D1b_AgeSex_LGBM` and `D0_AgeSex_Linear` — explicitly NOT used for primary gate adjudication.)*
- **`D2_RawECG_Only`:** Frozen `12L GALENOS_v42` pure waveform `mort_1yr` (zero demographics).
- **`D3_RawECG_Plus_AgeSex`:** Logistic regression combining frozen `D2` waveform `DEV_VAL` logit + frozen `D1_AgeSex_Spline` basis, fitted strictly on `DEV_VAL`.

### 2.3 Co-Primary Confirmatory Families, Cross-Family Bonferroni (`97.5%` CIs), and Fixed Hierarchical Gates
All paired CIs use **2,000-replicate patient-cluster bootstrap** (`seed = 20261221`, resampling unique `patient_id` in PTB-XL Fold 10 and unique `subject_hmac` in `ECG_SEALED_B`). To control overall familywise Type-I error `<= 0.05` across BOTH cohort families simultaneously, **all confirmatory primary gates (`H1a–H1c` and `H2a`) use Bonferroni-adjusted two-sided `97.5%` CIs (`alpha = 0.025` per family)** (standard `95%` CIs are also printed for descriptive comparability). Within each cohort family, a **strict fixed hierarchical gate sequence** applies (downstream gates are claimed CONFIRMED only if all upstream gates in that family pass):

1. **Cohort Family 1 — External Human-Validated `12-Lead → Lead-I` Spatial Attenuation (`PTB-XL Fold 10`, `n = 2,198`, `1,904` unique patients; zero-shot; `alpha = 0.025`, `97.5%` CIs):**
   - **Step H1a (Primary — Spatial MI Attenuation):** `ΔAUROC(MI) = AUROC(1L) − AUROC(12L)` has upper two-sided **`97.5%` CI `< −0.03`** on BOTH `GALENOS_v42` and `B1_XResNet1D`.
   - **Step H1b (Co-Primary, gated on H1a — Spatial LVH Attenuation):** `ΔAUROC(LVH) = AUROC(1L) − AUROC(12L)` has upper two-sided **`97.5%` CI `< −0.03`** on BOTH `GALENOS_v42` and `B1_XResNet1D`.
   - **Step H1c (Rhythm Equivalence Control, gated on H1b — AFib Preservation):** Two-sided **`97.5%` CI** for `ΔAUROC(AFIB)` lies strictly inside the open interval `(−0.03, +0.03)` (`lower > −0.03` AND `upper < +0.03`) AND `1L AFIB AUROC` lower **`97.5%` CI `>= 0.90`** on `GALENOS_v42`.
   - **Secondary Descriptive Reporting:** All 9 diagnostic targets (`12L` vs `1L` AUROC, AUPRC, `ΔAUROC` 95%/97.5% CIs, Brier, 15-bin ECE, logistic calibration intercept/slope, O:E ratio) reported verbatim without suppression.

2. **Cohort Family 2 — Untouched Reserve `ECG_SEALED_B` (`n = 11,987` Unique MIMIC Patients; `alpha = 0.025`, `97.5%` CIs):**
   - **Step H2a (Primary Confirmatory Endpoint — Incremental 1-Year Mortality Value Over `D1_AgeSex_Spline`):** ALL THREE sub-conditions hold simultaneously under two-sided **`97.5%` bootstrap CIs**:
     1. Paired `ΔAUROC(D3 − D1)` lower **`97.5%` CI `> +0.015`**;
     2. Paired `ΔBrier(D3 − D1)` upper **`97.5%` CI `< 0.0`**;
     3. Pure-waveform `D2_RawECG_Only` lower **`97.5%` CI `>= 0.80`** (strictly lower bound, zero point-estimate ambiguity).
   - **Step H2b (Secondary — Full Calibration & Patient-Level DCA):** Report 15-bin ECE, Brier, logistic calibration intercept, logistic calibration slope (descriptive reference band `0.85–1.15`), and O:E ratio (descriptive reference band `0.90–1.10`) for `D1`, `D2`, `D3`, and all 9 machine-cart targets; compute Net Benefit across pre-locked grid `pt ∈ {0.02, 0.05, 0.10, 0.15, 0.20, 0.30}` with paired 95% CIs on `ΔNB(D3 − D1)`.
   - **Step H2c (Secondary — Fully Specified Pre-Locked Selective `HOLD` Rule on `D3` `mort_1yr`):**
     - **Uncertainty Aggregation:** For each patient, compute `u_epi = std([logit_k(mort_1yr) for k in 6_neural_backbones])` across the 6 `DEV_TRAIN`-fitted neural backbones in `12L GALENOS_v42`.
     - **Frozen `HOLD` Trigger (cutoffs locked on unseen `DEV_VAL` in Stage A):** Flag `HOLD = True` if `u_epi > tau_epi_90` (`90th` percentile of `u_epi` on unseen `DEV_VAL`) OR raw waveform quality check flags flatline (`std < 0.01 mV` in `>= 2` leads) OR saturation (`|x| >= 9.9 mV` in `> 5%` of samples).
     - **Decision Cutoff, Counterfactual Error Definition & Exact `2×3` Action + Fixed-Band Calibration Tables:** At pre-locked clinical risk threshold `pt_hold = 0.10`, report the exact `2×3` action matrix `Truth {Alive_1yr, Dead_1yr} × Action {Low_Risk (p < 0.10 & !HOLD), HOLD, High_Risk (p >= 0.10 & !HOLD)}` plus a separate `2×3` fixed-band calibration table `Truth {Alive_1yr, Dead_1yr} × Fixed Risk Band {[0.00, 0.05), [0.05, 0.15), [0.15, 1.00]}` (decided vs HOLD stratified). Define counterfactual binary error on any patient as `err_i = 1[(p_i >= 0.10) != y_i]` so `err_rate(HOLD)` and `err_rate(Decided)` share identical binary semantics; if `n_HOLD == 0` or `n_Decided == 0`, return `null` with explicit `ZERO_DENOMINATOR_UNCOMPUTABLE` flag (never divide by zero). Report abstention rate (descriptive operational target `<= 25%`, NOT a primary confirmatory gate), `HOLD` vs `Decided` Brier score, and error enrichment ratio (`err_rate(HOLD) / err_rate(Decided)`).
   - **Step H2d (Secondary — Paired `12L → 1L` Attenuation CIs & Sex/Age Subgroup Fairness):** Paired 2,000-bootstrap 95% CIs on `ΔAUROC = 1L − 12L` across all 10 targets, plus `Sex (M/F)` and `Age (<55, 55–72, >=73)` AUROC/slope/O:E with strict `P7 < 10` primary and complementary cell suppression.

---

## Lock 3 — Two-Stage Freeze & Atomic Single-Shot Unsealing Governance

To eliminate any timing conflict between checkpoint hashing and reserve unsealing, execution is strictly split into **Stage A** and **Stage B**:

### Stage A — `DEV_TRAIN` / `DEV_VAL`-Only Training, Freeze, Dry-Run, External Public Timestamp, and Automated Cross-Model Audit (`0` Reserve / Fold-10 Access)
1. Train all four model suites (`12L B1`, `12L GALENOS_v42`, `1L B1`, `1L GALENOS_v42`) and `D1_AgeSex_Spline` strictly on **`DEV_TRAIN` ONLY** on `RISCON-PC` (`RTX 2070 SUPER 8GB`, `$0`) after Founder separate approval; fit temperature scalers, stacking weights, `D3`, and `tau_epi_90` strictly on unseen **`DEV_VAL`**.
2. Serialize all frozen weights, scalers, `D1`/`D3` parameters, and `tau_epi_90` to disk and record their exact SHA-256 digests in `SHA256SUMS_STAGE_A_FROZEN.txt`.
3. Run `test_ptbxl_lead_swap.py --stage-a` (synthetic + authenticated `ECG_DEV` only, producing `stage_a_selftest_receipt.json`) and `phase3_ecg_confirmatory_v3.py --stage dry-run-dev` on authenticated `DEV_VAL` + synthetic 500 Hz PTB-XL fixture (`exit = 0`, producing `dryrun_stage_a_receipt.json`).
4. **Zero-Prior-Inference Attestation & External Immutable Timestamp Anchor:**
   - **Verified Prior-Inference Attestation (`PTB-XL Fold 10`):** Verified directly against `/Volumes/RISCON Labs/Vericull/handoff/2026-11-29-d5-galenos-sota/ptbxl_fold10_local_replay.json`: an unrelated earlier Nov 29 PTB-XL-trained ONNX model (`onnx_sha256 = 8d56a5cf...`, `super5_then_scp71`) was replayed on `PTB-XL Fold 10`; **zero** MIMIC-IV-ECG `GALENOS_v42` or `B1_XResNet1D` weights (`SEED = 20261215`, built exclusively on MIMIC-IV-ECG `ECG_DEV`) have ever performed inference on `PTB-XL Fold 10` (zero-shot untouched for the MIMIC-IV-ECG v4.2 model family). Native 500 Hz `PTB-XL records500` Fold 10 (`4,396/4,396` `.hea`/`.dat`, `265,097,300` bytes, `120,000` bytes/record) is archived prior to Stage A lock so both cohorts use identical 5-sample 500→100 Hz decimation.
   - Lock `PROTOCOL_v3_preseal.md`, `test_ptbxl_lead_swap.py`, `phase3_ecg_confirmatory_v3.py`, `SHA256SUMS_PRE_SEAL.txt`, and `SHA256SUMS_STAGE_A_FROZEN.txt` BOTH locally (Sillok `SNAPSHOT` + `PREDICTION`) AND **externally via a public timestamped git commit (`RISCON-Labs/galenos-public`)** prior to Stage B, and pass automated cross-model static code audit (`Claude Fable 5.2` + `GPT-6.3 Astra`).

### Stage B — Atomic Single-Shot Unseal (`ECG_SEALED_B` AND `PTB-XL Fold 10` Jointly Locked)
1. **Script-Pinned Canonical Governance Root, Exclusive Lockfile, and Irreversible Burn Marker:** Stage B pins canonical governance files inside the script-anchored directory `SCRIPT_DIR / "governance_sealed"` (`ECG_SEALED_B_AND_PTBXL10_ACCESS.lock`, `ECG_SEALED_B_AND_PTBXL10_ATTEMPT2.lock`, `ECG_SEALED_B_AND_PTBXL10_METRICS_STARTED.burn`, `sealed_ecg_b_ptbxl_receipt.json`) — non-relocatable via `--work-dir` — and validates all manifests, external commit SHA, `B == 2000`, and Stage A dry-run/self-test receipts strictly BEFORE acquiring `O_CREAT | O_EXCL` on the joint lockfile (which happens strictly BEFORE reading any byte of `ECG_SEALED_B` or `PTB-XL Fold 10`).
   - If `sealed_ecg_b_ptbxl_receipt.json` OR `ECG_SEALED_B_AND_PTBXL10_METRICS_STARTED.burn` exists, Stage B ALWAYS aborts unconditionally (`BURNED_HOLDOUT_REINFERENCE_BLOCKED`).
   - Immediately before computing the very first held-out metric on either cohort, Stage B writes and `fsync`s `ECG_SEALED_B_AND_PTBXL10_METRICS_STARTED.burn` permanently prohibiting any restart.
   - If `ECG_SEALED_B_AND_PTBXL10_ACCESS.lock` exists without `.burn` or final receipt (pre-metric hardware/OOM crash), Stage B aborts unless `--restart-auth-json` passes literal-boolean (`is True`), S-defect-bound, original-lock-SHA-bound, manifest-bound verification and exclusively acquires single-use `ECG_SEALED_B_AND_PTBXL10_ATTEMPT2.lock`.
2. **Pre-Inference Stage B Physical-Waveform Gate:** Immediately after lock creation, verify `PTB-XL Fold 10` lead names (zero duplicates) and per-record Einthoven/Goldberger median absolute residuals `< 0.02 mV` on `>= 99.0%` of records; abort before forward pass on violation.
3. **Atomic Receipt Commit:** All metrics are written to `sealed_ecg_b_ptbxl_receipt.json.tmp`, `fsync`ed, SHA-256 hashed, and atomically renamed via `os.replace()` to `sealed_ecg_b_ptbxl_receipt.json`.
4. **Zero Post-Unseal Retraining or Retuning:** All `PASS` and `FAIL` outcomes are reported verbatim under the RISCON Technical Truthfulness Principle.
