# Supplementary Appendix S1: Cryptographic Provenance, Small-Cell Suppression Map, Ablation Tables, and Reproducibility Audit (GALENOS Track B02 v3.0)

**Companion to:** *Resolving Regional Missingness Failure and Entropy-Based Selective Triage Cannot Overcome Academic-to-Community Base-Rate Calibration Shift in Multi-Hospital ICU Mortality Transfer: A Fail-Closed Audit and Exploratory Remediation Study (MIMIC-IV to eICU-CRD)*  
**Author:** Byung Chul (Alex) Lee (ORCID: 0009-0009-6157-1839), RISCON Labs (GALENOS Medical Research Group), Seoul, Republic of Korea  
**Permanent Archive (Concept DOI):** https://doi.org/10.5281/zenodo.25403056  
**Public Verification Code (MIT):** https://github.com/RISCON-Labs/galenos-public  
**Date:** December 22, 2026

---

## S1. Cryptographic Receipt Provenance and Burned-Split Governance

All internal governance identifiers, SHA-256 digests, and execution-host provenance details omitted from the main manuscript for readability are consolidated below. All files are verified against `public_aggregate_evidence_v3.json` (`public_extract_canonical_sha256: b64918c439f224c8e121679ba5528bfdba5e6d7aba341ce1413681c9380f8345`).

| Stage & Artifact | Classification | Execution Host & Spend | Immutable Receipt / Canonical SHA-256 | Reserve Guard (`SEALED_BUCKET_A`) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1: `GALENOS_v42` Single-Shot** (`2026-12-16`) | Confirmatory on `SEALED_BUCKET_B` (now `BURNED`) | Domestic LAN RTX 2070 SUPER (`USD 0` cloud) | Ledger `S-20261216-5355`; `sealed_icu_receipt.json` `output_hash: 9dbdece889e3e6c4f8f5d10ae68547d317668a21367e5fe75e465b1902af245c` | Untouched (`0` rows read) |
| **Stage 2: `v4.2` Utility Replay Audit** (`2026-12-17`) | Exploratory post-unblinding audit (`HOLD`, 2 PASS / 2 FAIL) | Ephemeral single-tenant AWS Seoul `g6.2xlarge` (destroyed on teardown; `0` S3 uploads) | Pack #02 v1.2 `public_aggregate_evidence.json` `sha256: e7970f41b27e6587e462b2f43550ec15e762583547de86fe94933ec5ea4d3458` (`eval_input_matches_sealed_receipt: false`, replay drift disclosed) | Untouched (`0` rows read) |
| **Stage 3a: `GALENOS_v43` 3-GBDT Ablation** (`2026-12-21`) | Exploratory remediation on burned `SEALED_BUCKET_B` (`HOLD_DO_NOT_OPEN_BUCKET_A`) | Domestic LAN Mac Mini M2 Pro (`USD 0` cloud) | Ledger `S-20261221-6338`; `b02-eicu-v43-phase2a-bucket-b-receipt.json` `output_hash: 5646ef6a09be108321e5e8acc80ddaab10f40b542abe09b631786c8af3fa074e` | `0` rows read (`BLOCK_CONFIRMED`, `0` overlap across forbidden hospital HMACs) |
| **Stage 3b: `GALENOS_v43.1` Full 4-Family + `H(p)`** (`2026-12-21`) | Exploratory remediation on burned `SEALED_BUCKET_B` (`HOLD_DO_NOT_OPEN_BUCKET_A`) | Domestic LAN Mac Mini M2 Pro (`27m 41s`, `USD 0` cloud) | Ledger `S-20261221-6382`; `b02-eicu-v43-1-phase2a-bucket-b-receipt.json` `output_hash: 1f2693d4c918f9ef5151b62774ce007a2f8b8d402b6f386e9ef9d148dff12cc1` | `0` rows read (`BLOCK_CONFIRMED`, `6/6` counterfactual probes blocked) |

**Regulatory & clinical boundary.** `regulatory_status: NOT_CLEARED_DRY_LAB_ONLY`; `humanAuditorSignature: null`; `isHumanApproval: false`; independent human clinical auditor signatures: `0`; external clinical partner emails sent: `0`.

**Prior negative benchmark records preserved.** (1) PhysioNet/CinC Challenge 2019 early sepsis Attempt 1 resolved `MISS` (`S-20261208-3570`). (2) Pre-committed 4-cohort Phase 2 composite prediction (`>=6/8` endpoints across HABS, eICU-CRD, BRSET, MIMIC-IV-ECG) resolved `MISS` (`S-20261216-5357`, 5/8 passed after all three HABS 5-year dementia survival endpoints missed noninferiority). (3) Four Wave-1/Wave-2 medRxiv submissions (`MEDRXIV/2026/370931`, `370932`, `370948`, `370949`) were declined at initial screening on `2026-12-22` as out of scope under medRxiv's computational analysis of public data policy (`FAQ#computational-papers`; explicitly not a judgment on scientific merit); Zenodo Concept DOIs remain the permanent public archives.

---

## S2. Small-Cell Suppression (P7) Governance Map

All human participant, stay, clinical-event, calibration-bin, and institutional hospital counts in `1..9` are suppressed (`<10`) together with complementary masking (`MASKED_P7_COMPLEMENT`) in `public_aggregate_evidence_v3.json`, verified deterministically by `audit_lib/p7_suppression.py` (`0` violations):

1. **Bucket-level hospital allocation:** Pre-inclusion allocated Bucket B hospital count and unopened `SEALED_BUCKET_A` hospital count are both complementarily masked (`MASKED_P7_COMPLEMENT`) against eICU-CRD's 208-hospital total.
2. **Regional hospital counts:** `region=Northeast` (`<10`) and `region=None` (`<10`) are paired with `region=South` (`MASKED_P7_COMPLEMENT`), leaving 29 hospitals distributed across those three strata alongside disclosed `Midwest` (20) and `West` (13).
3. **Teaching status and bed size:** `teachingstatus=True` (`<10`) is paired with `teachingstatus=False` (`MASKED_P7_COMPLEMENT`); `numbedscategory` `250–499` (`<10`) and `>=500` (`<10`) are paired with `numbedscategory=None` (`MASKED_P7_COMPLEMENT`).
4. **APACHE-matched hospital cluster count:** Masked as `MASKED_P7_COMPLEMENT` (preventing reconstruction of `<10` hospitals lacking APACHE IVa scores out of 62).
5. **Risk-coverage curves and extreme calibration bins:** Adjacent-coverage denominators in `risk_coverage_curve` are redacted (`REDACTED_P7_ADJACENT_DENOMINATOR_PROTECTION`), and upper 15-bin calibration cells with `<10` stays or `<10` non-events are masked (`<10` / `MASKED_P7`, with complementary bin masking whenever a single bin is suppressed).

---

## S3. Stage 1 Single-Shot Baseline Summary (Supplementary Table S1)

Author-attested against privately archived `sealed_icu_receipt.json` (`S-20261216-5355`, `GALENOS_v42` headline values confirmed in `public_aggregate_evidence_v3.json`):

| Endpoint & Model (`S-20261216-5355`) | Population (`n` Stays) | Ext AUROC (`95% CI` or Desc. Delta) | Ext AUPRC | Ext Brier (`95% CI`) | 15-Bin ECE | MIMIC Val AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **InHospital: `GALENOS_v42`** | Full (45,036) | **0.8705** (0.8617–0.8774) | 0.4874 | 0.0610 (0.0570–0.0658) | 0.0073 | 0.9050 |
| InHospital: `B2_LightGBM` (uncal.) | Full (45,036) | 0.8618 (+0.0087 desc.) | 0.4667 | 0.0640 | 0.0293 | 0.9033 |
| InHospital: `B3_XGBoost_CUDA` (uncal.) | Full (45,036) | 0.8598 (+0.0107 desc.) | 0.4584 | 0.0653 | 0.0322 | 0.9022 |
| InHospital: `B4_CatBoost_GPU` (uncal.) | Full (45,036) | 0.8379 (+0.0326 desc.) | 0.4160 | 0.0748 | 0.0582 | 0.9038 |
| InHospital: `B1_LogReg_L2` (uncal.) | Full (45,036) | 0.8322 (+0.0383 desc.) | 0.4353 | 0.0649 | 0.0101 | 0.8865 |
| InHospital: `GAL` vs `APACHE IVa` | Matched (34,210) | 0.8746 vs 0.8368 (+0.0378; 0.0261–0.0481) | 0.5043 vs 0.3928 | 0.0602 vs 0.0701 | 0.0069 vs 0.0383 | — |
| **ICU 24h: `GALENOS_v42`** | Full (45,036) | **0.8996** (0.8894–0.9081) | 0.4348 | 0.0340 (0.0291–0.0390) | 0.0075 | 0.9241 |
| ICU 24h: `B2_LightGBM` (uncal.) | Full (45,036) | 0.8937 (+0.0059 desc.) | 0.4195 | 0.0347 | 0.0141 | 0.9206 |
| ICU 24h: `B3_XGBoost_CUDA` (uncal.) | Full (45,036) | 0.8919 (+0.0077 desc.) | 0.4203 | 0.0350 | 0.0180 | 0.9220 |
| ICU 24h: `B1_LogReg_L2` (uncal.) | Full (45,036) | 0.8703 (+0.0293 desc.) | 0.3868 | 0.0359 | 0.0071 | 0.9085 |
| ICU 24h: `B4_CatBoost_GPU` (uncal.) | Full (45,036) | 0.8677 (+0.0319 desc.) | 0.3758 | 0.0417 | 0.0465 | 0.9199 |
| ICU 24h: `GAL` vs `APACHE IVa` | Matched (36,675) | 0.8988 vs 0.8532 (+0.0456; 0.0359–0.0543) | 0.4483 vs 0.2991 | 0.0361 vs 0.0442 | 0.0074 vs 0.0298 | — |

---

## S4. Stage 3 Remediation Parameters, Regional Subgroups, and 3x3 Triage Matrix (Supplementary Tables S2–S4)

### Supplementary Table S2: Model Stacking Weights, MIMIC-Only Temperature Parameters, and Cluster Readiness (`v4.3` vs `v4.3.1`)

| Revision & Endpoint | Stack Weights `[LGB, XGB, CB, ResNet]` | MIMIC-Only Platt + Missingness Temp (`a0, b0, gamma`) | MIMIC q90 `H(p)` Threshold | 500-Draw Primary 6-Gate Pass Rate | 500-Draw Full 10-Gate Pass Rate | Readiness Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4.3` InHospital (3-GBDT) | `[0.3760, 0.3456, 0.2784, 0.0000]` | `1.0714, 0.1011, 0.0` | `0.45558` (u_v43) | `0.932` | `0.396` | `HOLD_DO_NOT_OPEN_BUCKET_A` |
| `v4.3` ICU (3-GBDT) | `[0.4254, 0.2792, 0.2955, 0.0000]` | `1.0808, 0.0748, 0.0` | `0.36688` (u_v43) | `1.000` | `0.190` | `HOLD_DO_NOT_OPEN_BUCKET_A` |
| **`v4.3.1` InHospital (4-Family)** | **`[0.3005, 0.2234, 0.1850, 0.2911]`** | `1.1097, 0.1568, 0.0` | `0.88701` (`H(p)`) | **`0.968`** | **`0.480`** | `HOLD_DO_NOT_OPEN_BUCKET_A` |
| **`v4.3.1` ICU (4-Family)** | **`[0.2798, 0.3295, 0.1383, 0.2524]`** | `1.1009, 0.1124, 0.0` | `0.71415` (`H(p)`) | **`1.000`** | **`0.290`** | `HOLD_DO_NOT_OPEN_BUCKET_A` |

### Supplementary Table S3: Regional Transportability and Review Burden (`GALENOS_v43_ZeroShot` v4.3.1)

| Region & Endpoint | `n` Stays (`n` Hosp, P7-Safe) | AUROC | Brier | Slope | O:E | Reviews / 1,000 Stays (`v4.2` -> `v4.3.1`) | Missed Deaths / 1,000 Automated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **InHosp: Midwest** | 14,514 (20) | 0.8756 | 0.0524 | 0.9929 | 0.8345 | 160.5 -> **63.7** | 39.82 |
| **InHosp: Northeast** | 3,722 (`<10`) | 0.8828 | 0.0639 | 1.0125 | 0.9314 | 96.2 -> **85.7** | 44.33 |
| **InHosp: South** | 17,638 (`P7-COMP`) | 0.8784 | 0.0669 | 0.9482 | 0.8820 | 167.3 -> **91.5** | 46.04 |
| **InHosp: Unknown** | 5,016 (`<10`) | 0.8795 | 0.0580 | 0.9929 | 0.7255 | 142.2 -> **84.7** | 37.88 |
| **InHosp: West** | 4,146 (13) | **0.8368** | 0.0628 | **0.8170** | 0.8409 | **258.1 -> 80.6 (-68.8%)** | 44.62 |
| **ICU: Midwest** | 14,514 (20) | 0.9063 | 0.0257 | 0.9956 | **0.6425** | 216.0* -> **59.0** | 13.85 |
| **ICU: Northeast** | 3,722 (`<10`) | 0.9288 | 0.0375 | 1.1412 | 0.9845 | 137.0* -> **79.8** | 21.76 |
| **ICU: South** | 17,638 (`P7-COMP`) | 0.8942 | 0.0403 | 0.8800 | 0.8030 | 212.0* -> **83.4** | 22.68 |
| **ICU: Unknown** | 5,016 (`<10`) | 0.9139 | 0.0346 | 1.0323 | 0.7902 | 200.0* -> **78.4** | 19.54 |
| **ICU: West** | 4,146 (13) | **0.8783** | 0.0350 | **0.9249** | 0.8835 | **336.0* -> 70.2 (-79.1%)** | 21.71 |

*\*Stage 2 replay regional ICU HOLD rates per 1,000 stays for reference.*

### Supplementary Table S4: 3x3 Triage Matrix at MIMIC-Locked q90 `H(p)` Operating Point (`GALENOS_v43_ZeroShot` v4.3.1)

| Endpoint & Triage Row | `n` Stays (`%`) | Stays Ending in Death | Surviving Stays | True Prevalence | Forced Error Rate (`p = 0.50`) | Error Enrichment (`95% CI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **InHosp: Decided Pos** | 931 (2.07%) | 710 | 221 | 76.26% | — | — |
| **InHosp: Decided Neg** | 40,490 (89.91%) | 1,930 | 38,560 | 4.77% | 5.19% (all Decided) | — |
| **InHosp: `HOLD` (Pure `H(p)`)** | **3,615 (8.03%)** | **1,391** | 2,224 | **38.48%** | **39.23%** | **7.553x (6.891–8.203)** |
| **ICU: Decided Pos** | 293 (0.65%) | 239 | 54 | 81.57% | — | — |
| **ICU: Decided Neg** | 41,435 (92.00%) | 870 | 40,565 | 2.10% | 2.21% (all Decided) | — |
| **ICU: `HOLD` (Pure `H(p)`)** | **3,308 (7.35%)** | **997** | 2,311 | **30.14%** | **30.62%** | **13.829x (12.165–15.835)** |

---

## S5. Automated Language-Model Audit Log and Offline Verification Commands

**Automated LLM engineering and static audit record (zero PHI transmitted):** Under sole direction of the human principal investigator, `Google Gemini 4 Neon` assisted with software engineering, statistical scripting, and manuscript drafting; `Anthropic Claude Fable 5.2`, `Anthropic Claude Opus 5.5`, `Anthropic Claude Mythos 5.2`, `OpenAI GPT-6.3 Astra`, and `xAI Grok 4.7` performed non-author static code, governance, receipt-hash, and editorial cross-checks on code and P7-sanitized aggregate JSON artifacts only (`ZERO_PARTICIPANT_LEVEL_DATA_TO_EXTERNAL_LLM_APIS`).

**Offline reproduction commands (in `RISCON-Labs/galenos-public` or Zenodo v3.0 archive):**
```bash
shasum -a 256 -c MANIFEST.sha256
python3 -m unittest discover -s tests -p "test_b02_eicu_v43_phase2a.py"
python3 kits/b02-eicu-v43-remediation/build_pack02_v3_package.py --out-dir /tmp/pack02_v3_repro
```
