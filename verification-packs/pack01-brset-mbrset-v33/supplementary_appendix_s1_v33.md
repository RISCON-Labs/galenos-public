# Supplementary Material — Appendix S1

**Title:** High Discrimination Masks Calibration Collapse, Sight-Threatening False Negatives, and Decision-Curve Reversal Under Handheld Fundus Shift: An Internal (BRSET) and Zero-Shot External (mBRSET) Audit of Selective Diabetic Retinopathy Screening
**Author:** Byung Chul (Alex) Lee (ORCID: 0009-0009-6157-1839), GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea
**Permanent Archive (Concept DOI):** https://doi.org/10.5281/zenodo.25403041 (Version 3.3)
**Public Code Repository (MIT):** https://github.com/RISCON-Labs/galenos-public

---

## Supplementary Table S1. Cryptographic Input, Code, and Aggregate Receipt Provenance

| Artifact | Scope | SHA-256 Digest |
| :--- | :--- | :--- |
| Public Aggregate Evidence JSON | Disclosure-controlled BRSET + mBRSET extract | cc92db4fbaafc448421fcb776744a959fba4d2b8b9c2bf3d4e7cd12c60b86fc3 |
| BRSET Secondary Replay Receipt | Locked internal holdout (n = 4,878; seed 20261215) | 9be05b3e89fd8500127b7c2f9dc7f71b15f5cc804a1c82a0bf30fa209103e095 |
| mBRSET Zero-Shot External Receipt | Pure zero-shot handheld evaluation (n = 5,164) | b94f44980d9c2cb498ddb29a4c051012dc89cfa6d34c3da4b9586697d3ee0bc7 |
| mBRSET Pre-Evaluation Protocol | Locked protocol before external evaluation | 1e4aab9c31477afeeed40e6e7e855b6b42a8489aa2b87357339f9e5d1316f3ef |
| Frozen Model Checkpoint Bundle | Swin-Base + ConvNeXt-Small BRSET-only weights | 22d16d7c2db62f843792a033bedc3fe9487237ee54636d1bc6b70d216028ea73 |
| BRSET Development Input Manifest | Patient-disjoint training/calibration split | 116ee00a57e0cb644cdec49fd4ab77d1fa2f4adbfec6aa97f97f14c847202a9a |
| mBRSET Labels CSV | External PhysioNet v1.0 label table (5,164 images) | 530fa47270c322493c29242063e6741218341981fdac6edfebf4d6ff4b957689 |
| Pre-Evaluation Code Hash Manifest | Frozen evaluation scripts bundle | 72a806b270953b30b0daaa26ed0daa3a210e89178995f83325cb3efb158f8463 |

---

## Supplementary Table S2. Complete Unit-of-Analysis Sensitivity and Extended mBRSET Subgroup Audit

| Analysis Unit or Stratum | Units / Images | Referable DR Pos | Ensemble AUROC | ConvNeXt AUROC | ECE | O:E Ratio | Hold Rate | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| mBRSET Eye-Level Max Risk | 2,523 eyes | 488 (167 STDR) | 0.9324 | 0.9393 | 0.0801 (15-bin) | — | 25.05% | 10 confident STDR FNs |
| mBRSET Patient-Level Max Risk | 1,287 patients | 299 (99 STDR) | 0.9260 | 0.9288 | 0.0918 (15-bin) | — | 38.93% | <10 confident STDR FNs (suppressed) |
| mBRSET Age < 45 y | 395 | Suppressed (complementary) | 0.9141 | 0.9116 | 0.0465 (10-bin) | 1.4843 | Suppressed | <100 events (insufficient) |
| mBRSET DM < 5 y | 1,694 | Suppressed (complementary) | 0.8935 | 0.9015 | 0.0200 (10-bin) | 1.6043 | 11.33% | <100 events (insufficient) |
| mBRSET Insulin No | 3,839 | 441 | 0.9191 | 0.9259 | 0.0598 (10-bin) | 2.0852 | 13.28% | Adequate (>=100 events) |
| mBRSET Artifacts No | 888 | 112 | 0.9108 | 0.9198 | 0.0628 (10-bin) | 1.9917 | 8.22% | Adequate (>=100 events) |
| mBRSET Edema No | 4,461 | 472 | 0.8904 | 0.9015 | 0.0632 (10-bin) | 2.4819 | 13.58% | Adequate (>=100 events) |
| BRSET Female / Male | 3,016 / 1,862 | 110 / 152 | 0.9852 / 0.9800 | 0.9727 / 0.9777 | 0.0057 / 0.0092 | 0.9314 / 0.9856 | 12.67% / 11.65% | Both adequate |
| BRSET & mBRSET Ancestry/Race | — | — | Not auditable | Not auditable | Not auditable | Not auditable | — | Column absent from source CSVs |

---

## Supplementary Table S3. Protocol Deviations, Compute Boundary, and Small-Cell Disclosure Control

1. **Compute environment deviation:** Pre-evaluation notes originally specified local domestic workstation hardware; fixed-seed BRSET replay (4,581.0 s) and zero-shot mBRSET inference (5,361.2 s) executed on an ephemeral single-tenant encrypted GPU instance (NVIDIA L4, ap-northeast-2) under sole PI control with SSH /32 lock, zero S3 uploads, zero external LLM data transmission, and immediate destruction of instance, security group, and encrypted volumes upon completion (December 18, 2026).
2. **Legacy summary string corrections:** Two internal post-processing summary strings from an earlier draft were corrected in public_aggregate_evidence.json: BRSET diabetes duration >= 15 y (81 positive events, ECE 0.0626, insufficient-events status) and BRSET referable-DR sensitivity at pt = 0.05 (0.9046) versus pt = 0.10.
3. **PhysioNet DUA small-cell suppression:** All counts in 1..9 (including BRSET confident STDR false negatives <10, mBRSET patient-level confident STDR false negatives <10, mBRSET decided-positive false positives <10, and <10 patients contributing exclusively ungradable images) plus complementary totals are suppressed across all public tables and JSON archives.
