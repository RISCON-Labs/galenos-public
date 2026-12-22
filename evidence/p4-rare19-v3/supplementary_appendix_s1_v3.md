# Supplementary Appendix S1

**Title:** Decomposing Common-Gene Cross-Release Effects in Rare-Disease Phenotype Prioritization and Reference-VUS Classification Trade-Offs Across 40 ClinGen Genes
**Author:** Byung Chul (Alex) Lee (ORCID: 0009-0009-6157-1839), Independent Researcher, RISCON Labs, Busan, Republic of Korea

---

## Supplementary Table S1. Public Input Corpora, Cryptographic SHA-256 Digests, Schema Versions, and Order-Independent Period-Set Deduplication

| Public Input Resource | Release / File | Key Dimensions | Raw Input SHA-256 Digest | Notes |
| :--- | :--- | :--- | :--- | :--- |
| GA4GH Phenopacket Store | v0.1.27 (phenopackets.zip) | 11,079 entries; 10,377 JSON cases; 9,030 cases with 132,795 excluded HPO annotations | d0c70005bb09b87035087516252b6b539fbc0415be7c664b73c9cde7eedf205a | Order-independent deduplicated by (HGNC gene, variant descriptors, positive HPO set) after canonical sort by (pub_date, PMID, archive path) |
| PubMed Publication Dates | publication-dates.tsv | 1,733 resolved PMIDs (34,644 bytes) | 40c4b5827f8c3ad90861b899da20f61bfdf636a49e94615d4ef0f86ebe2fc7d5 | Defines disjoint windows: ≤ 2022-12-20, 2022-12-21 to 2023-12-31, 2024-01-01 to 2025-12-31, and > 2025-12-31 |
| Frozen HPO Ontology Graph | v2022-12-15 (hp.obo) | 16,810 active terms (7,962,407 bytes) | 978a9afc2e6fb82db5f2544f98ff25fbd6d9f052c459a35454a1303f1255e092 | Primary frozen pre-cutoff HPO reference ontology snapshot |
| Frozen HPO Gene-to-Phenotype | v2022-12-15 (genes_to_phenotype.txt) | 4,900 genes; 8,460 diseases; 268,056 rows (9-column format) | a66d2b20b916e19cf568bc450407e3c41d235b1efbc068046d36483591f8cc49 | Legacy 9-column G2P format (frequency col 6; disease ID col 9) |
| Contemporary HPO Ontology Graph | v2026-09-01 (hp.obo) | 19,894 active terms (10,863,613 bytes) | 93dace952fcb3ec4728818857f6ba76bc2d5312f4d83266519b8694b8e798f22 | Contemporary HPO ontology DAG snapshot |
| Contemporary HPO Gene-to-Phenotype | v2026-09-01 (genes_to_phenotype.txt) | 5,277 genes; 9,177 diseases; 333,983 rows (6-column format) | 507a17bff9c49e6329fbd88b1f91734fa7e9fdea5c06304044c0892eb6ab248c | Schema-updated 6-column G2P format (frequency col 5; disease ID col 6); unified parser recovers all 9,177 disease profiles |
| HGNC Gene Nomenclature | 2022-10-01 (hgnc-20221001.tsv) | Approved symbols + NCBI Gene IDs (16,274,884 bytes) | 3cb0f6f85262ce5d1d7ad52d8ef81e0b5a9cd4536ada39f2911bdfc3b6a1176c | NCBI Gene ID normalization rescues 6 deduplicated MT-TV (TRNV) evaluation cases in HPO v2022-12-15 |
| ClinGen VCEP Truth Assertions | GRCh38 (clingen-truth.json.gz) | 8,667 expert-curated variants across 40 gene-disjoint genes | f27bf6e7b98574eb9277e69651a8288bbad760e544ea1fc1e1638dfaf17ae0c7 | 20 dev genes (3,817 variants: 2,112 P/LP, 685 B/LB, 1,020 VUS); 20 held-out genes (4,850 variants: 1,890 P/LP, 1,324 B/LB, 1,636 VUS) |
| ClinGen Variant & Gene Feature Table | GRCh38 (knowledge.json.gz) | Public gnomAD AF, REVEL, SpliceAI, CADD, constraint, non-panel codons | f43cc0449f4355906f3562101f6de51c93ac63781bded21b982e034a98cf1edb | All 8,667 evaluated variant keys excluded prior to constructing non-panel codon/hotspot lookup tables |
| ClinGen Locked Gene-Split Manifest | GRCh38 (literature.json.gz) | Locked 20-development / 20-held-out gene partition metadata | 379febffc84d926632a5ef77ee515744936479024c21cbf4031b14a6fc519b39 | Zero gene overlap between development and held-out sets |

**Order-Independent Temporal Deduplication Accounting (HPO v2022-12-15 vs HPO v2026-09-01):**
- Pre-cutoff reference (≤ 2022-12-20): 6,744 deduplicated cases (7,282 raw eligible; 538 within-window duplicates) under v2022-12-15 vs 6,760 (7,308 raw; 548 within-window duplicates) under v2026-09-01 (strict nesting: 0 v2022-only cases).
- Development selection (2022-12-21 to 2023-12-31): 1,003 deduplicated cases across 130 genes (1,054 raw; 51 within-window duplicates; 0 cross-period duplicates) in both releases.
- Primary evaluation (2024-01-01 to 2025-12-31): n = 1,777 deduplicated cases (1,874 raw; 97 within-window duplicates; 0 cross-period duplicates) under v2022-12-15 vs n = 1,778 (1,875 raw) under v2026-09-01; exact matched n = 1,777 across 173 genes (61 common genes, n = 633; 112 absent genes, n = 1,144, with 108 genes / 1,080 cases entering v2026-09-01 and 4 genes / 64 cases unindexed in both; 1 v2026-only SMARCB1 case excluded from matched comparison).
- Post-2025 holdout (> 2025-12-31): n = 66 deduplicated cases across 9 genes (68 raw; 2 within-window duplicates; 0 cross-period overlaps across all six pairwise window comparisons including 2024–2025 evaluation vs post-2025 holdout).

---

## Supplementary Table S2. ClinGen 40-Gene Disjoint Partition, Heuristic LoF-Eligibility Filter, and Development-Fitted Parameters

- **20 Development Genes (n = 3,817 total variants: 2,112 P/LP, 685 B/LB [2,797 definitive], 1,020 reference VUS):** APC, CDKL5, CYP1B1, DYSF, F9, FBN1, GAA, GAMT, GFAP, GUCY2D, HNF1A, HNF4A, IDUA, ITGA2B, MECP2, MYH7, PAH, RPE65, RYR1, VWF
- **20 Held-Out Evaluation Genes (n = 4,850 total variants: 1,890 P/LP, 1,324 B/LB [3,214 definitive], 1,636 reference VUS):** ABCA4, ACADVL, ATM, BMPR2, CAPN3, CDH1, DCLRE1C, DICER1, F8, GALT, GCK, ITGB3, MYOC, PTEN, RPGR, RS1, RUNX1, SERPINC1, SLC6A8, TP53
- **3 Heuristic LoF-Ineligible Genes (517 variants; PVS1 suppressed via heuristic <3 non-panel established P/LP entries or <10% canonical LoF among established P/LP entries and gnomAD LOEUF ≥ 0.35; not asserted as biologically proven gain-of-function):** GFAP, MYH7, MYOC
- **37 LoF-Eligible Genes (8,150 variants)**
- **Development-Fitted Parameters:** REVEL tie-breaker scale = 2.49999 (unbounded dev opt = 12.7412); ACMG-28 in-sample Platt (fitted on n = 2,797 definitive dev scores) intercept = -1.3922, slope = 1.0551; Binary 7-Feature LogReg (L2 = 0.002, standardized on n = 2,797 definitive dev variants) 5-fold gene-grouped OOF Platt intercept = -0.1592, slope = 1.1924; dev-tuned cutoffs p_low = 0.13, p_high = 0.88; Three-Class Multinomial & Ordinal LogReg (L2 = 0.005, standardized on all n = 3,817 dev variants including 1,020 reference VUS).
- **Held-Out Tie-Breaker Sensitivity (AUROC / AUPRC):** w=0.0 (0.9842 / 0.9903), w=1.0 (0.9838 / 0.9899), w=2.5 (0.9838 / 0.9900), unbounded w=12.74 (0.9825 / 0.9880).

---

## Supplementary Table S3. Post-2025 Holdout Consistency Check (n = 66 Deduplicated Cases, 9 Genes)

Order-independent deduplicated cases published after 2025-12-31 (n = 66; 8 cases indexed across 4 genes in HPO v2022-12-15 vs 66 cases indexed across 9 genes in HPO v2026-09-01; zero signature overlap with earlier windows) reproduced the same common-gene net cross-release effect and index-expansion pattern (87.88%–90.91% across the seven positive-query semantic rankers and 81.82% for LIRICAL-Style LR Pos+Neg):

| Method | Frozen 2022 All Top-5 (%) | Frozen 2022 Indexed Top-5 (%) | Contemporary 2026 All Top-5 (%) |
| :--- | :---: | :---: | :---: |
| Hybrid Disease+Gene BMA | 4.55 | 37.50 | 89.39 |
| Symmetric Resnik BMA (re-impl.) | 4.55 | 37.50 | 89.39 |
| Symmetric Lin BMA (re-impl.) | 3.03 | 25.00 | 87.88 |
| Phenomizer Resnik (re-impl.) | 4.55 | 37.50 | 89.39 |
| Phrank Gene-Level (re-impl.) | 6.06 | 50.00 | 90.91 |
| Phrank Disease-Level (re-impl.) | 6.06 | 50.00 | 89.39 |
| LIRICAL-Style LR (Pos Only, re-impl.) | 1.52 | 12.50 | 87.88 |
| LIRICAL-Style LR (Pos+Neg, re-impl.) | 1.52 | 12.50 | 81.82 |

---

## Supplementary Table S4. Paired Gene-Cluster Bootstrap Comparisons vs Hybrid Disease+Gene BMA (HPO v2022-12-15 Indexed, n = 633, 61 Common Genes; 2,000 Replicates)

| Comparator / Ablation | Δ Case-Weighted Top-5 (pp, 95% CI) | Δ Gene-Macro Top-5 (pp, 95% CI) | Δ Gene-Macro MRR (95% CI) |
| :--- | :---: | :---: | :---: |
| Symmetric Resnik BMA (re-impl.) | -2.21 (-6.29 to +0.73) | -2.49 (-8.96 to +3.47) | -0.0434 (-0.0965 to +0.0080) |
| Symmetric Lin BMA (re-impl.) | -3.00 (-7.29 to -0.12) | -2.77 (-9.41 to +3.57) | -0.0415 (-0.0991 to +0.0198) |
| Phenomizer Resnik (re-impl.) | -3.79 (-7.54 to -1.10) | -3.34 (-9.29 to +1.82) | -0.0327 (-0.0781 to +0.0150) |
| Phrank Gene-Level (re-impl.) | -3.32 (-6.49 to -1.26) | -6.62 (-12.48 to -1.97) | -0.0654 (-0.1048 to -0.0327) |
| Phrank Disease-Level (re-impl.) | -4.43 (-8.39 to -1.77) | -8.13 (-15.35 to -2.54) | -0.0527 (-0.0915 to -0.0210) |
| LIRICAL-Style LR (Pos Only, re-impl.) | -9.32 (-18.11 to -3.75) | -10.72 (-18.19 to -4.82) | -0.0928 (-0.1423 to -0.0488) |
| LIRICAL-Style LR (Pos+Neg, re-impl.) | -8.85 (-18.08 to -3.31) | -10.85 (-18.28 to -5.08) | -0.0929 (-0.1427 to -0.0482) |
| Direct HPO Jaccard | -13.90 (-25.82 to -4.40) | -10.38 (-18.61 to -2.96) | -0.1034 (-0.1656 to -0.0436) |
| Annotation Breadth Prior | -12.96 (-24.12 to -5.77) | -22.29 (-31.94 to -13.20) | -0.1710 (-0.2475 to -0.1016) |
| Ablation: No Disease Profile | +0.16 (-1.16 to +1.41) | -1.10 (-3.14 to +0.43) | -0.0376 (-0.0661 to -0.0127) |
| Ablation: No Reverse BMA | -0.63 (-2.08 to +0.20) | -2.30 (-7.87 to +3.28) | -0.0178 (-0.0436 to +0.0014) |
| Ablation: No Ancestor Prune | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | +0.0000 (+0.0000 to +0.0000) |

---

## Supplementary Table S5. Per-Gene Held-Out Performance Across All 20 Held-Out ClinGen Genes (ACMG-28 Full, n = 4,850)

| Gene | Def. n (P/LP, B/LB) | Ref. VUS n | AUROC | Grouped Definitive Concordant (%) | Discordant Calls | Ref. VUS Called P/LP | Ref. VUS Called B/LB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ABCA4 | 144 (121, 23) | 24 | 0.9847 | 102 (70.8%) | 3 | 5 | 3 |
| ACADVL | 205 (166, 39) | 69 | 1.0000 | 143 (69.8%) | 0 | 16 | 3 |
| ATM | 118 (99, 19) | 27 | 0.9926 | 80 (67.8%) | 1 | 3 | 3 |
| BMPR2 | 59 (41, 18) | 22 | 0.9248 | 33 (55.9%) | 1 | 4 | 4 |
| CAPN3 | 84 (76, 8) | 3 | 0.9753 | 41 (48.8%) | 2 | 1 | 0 |
| CDH1 | 288 (153, 135) | 44 | 0.9854 | 224 (77.8%) | 4 | 11 | 16 |
| DCLRE1C | 37 (24, 13) | 56 | 1.0000 | 23 (62.2%) | 0 | 1 | 11 |
| DICER1 | 101 (42, 59) | 90 | 0.9435 | 50 (49.5%) | 3 | 6 | 2 |
| F8 | 68 (45, 23) | 9 | 0.9807 | 27 (39.7%) | 0 | 2 | 1 |
| GALT | 40 (25, 15) | 24 | 0.9893 | 24 (60.0%) | 0 | 6 | 2 |
| GCK | 258 (247, 11) | 49 | 0.9481 | 217 (84.1%) | 3 | 32 | 4 |
| ITGB3 | 116 (78, 38) | 63 | 1.0000 | 53 (45.7%) | 0 | 1 | 3 |
| MYOC | 105 (49, 56) | 162 | 0.9969 | 51 (48.6%) | 1 | 0 | 49 |
| PTEN | 167 (129, 38) | 61 | 0.9921 | 136 (81.4%) | 1 | 18 | 12 |
| RPGR | 242 (164, 78) | 18 | 0.9890 | 172 (71.1%) | 3 | 0 | 0 |
| RS1 | 87 (70, 17) | 16 | 1.0000 | 74 (85.1%) | 0 | 3 | 0 |
| RUNX1 | 807 (209, 598) | 804 | 0.9975 | 686 (85.0%) | 1 | 18 | 95 |
| SERPINC1 | 61 (38, 23) | 28 | 0.9382 | 31 (50.8%) | 5 | 3 | 7 |
| SLC6A8 | 74 (38, 36) | 33 | 0.9605 | 39 (52.7%) | 1 | 3 | 4 |
| TP53 | 153 (76, 77) | 34 | 0.9356 | 47 (30.7%) | 0 | 11 | 0 |

---

## Supplementary Table S6. Complete Audit of ClinGen Reference Benign/Likely Benign Variants Activating PVS1 Across All 37 LoF-Eligible Genes (8,150 Variants Out of 8,667 Total)

All seven ClinGen reference B/LB variants across the 37 LoF-eligible genes that activated a PVS1 criterion without exon-level transcript filtering (discordant with ClinGen reference classifications, consistent with potential NMD escape or alternative transcript usage pending variant-specific transcript adjudication) are enumerated below:

| Split | Gene | Variant (GRCh38) | Consequence | PVS1 Strength | ACMG Points | Assigned Tier | gnomAD AF | ClinGen Reference |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| dev | HNF1A | 12-121001169-C-T | stop_gained | PVS1 | 9 | Likely pathogenic | 0 | Likely benign |
| held-out | CDH1 | 16-68821999-A-C | splice_acceptor_variant | PVS1 | 9 | Likely pathogenic | 6.21e-07 | Likely benign |
| held-out | TP53 | 17-7675132-C-T | start_lost | PVS1_Moderate | 4 | Uncertain significance | 2.48e-06 | Likely benign |
| dev | RYR1 | 19-38580126-CA-C | frameshift_variant | PVS1 | 9 | Likely pathogenic | 0 | Likely benign |
| held-out | RUNX1 | 21-35048959-C-T | splice_acceptor_variant | PVS1_Strong | 4 | Uncertain significance | 9.28e-05 | Benign |
| dev | CDKL5 | X-18650553-C-T | stop_gained | PVS1_Strong | 4 | Uncertain significance | 1.73e-05 | Likely benign |
| held-out | RPGR | X-38287348-G-GT | frameshift_variant | PVS1 | 8 | Likely pathogenic | 1.38e-04 | Benign |

**Top Criteria Combinations Driving Held-Out Reference VUS Called P/LP (n = 144; reference discordance, not confirmed clinical harm):**

- PM2_Supporting+PVS1: 59 variants (41.0%)
- PM2_Supporting+PM1+PP2+PP3_Strong: 16 variants (11.1%)
- PM2_Supporting+PP2+PP3_Strong: 12 variants (8.3%)
- PM2_Supporting+PM1+PP2+PP3_Moderate: 11 variants (7.6%)
- PM2_Supporting+PM1_Supporting+PP3_Strong: 8 variants (5.6%)
- PM2_Supporting+PM5+PM1+PP2+PP3_Strong: 7 variants (4.9%)
- PM2_Supporting+PM5+PM1+PP3_Moderate: 6 variants (4.2%)
- PM2_Supporting+PM1+PP3_Strong: 5 variants (3.5%)

---

## Supplementary Table S7. Common-Gene Cross-Release Controls: Vocabulary-Fixed Split, Paired 37-Gene Pre-Cutoff DiD (≤ 2022-12-20 vs 2024–2025), and Direct Exact-Term Coverage

Only 38/633 deduplicated common-gene 2024-01-01 to 2025-12-31 cases contained any post-2022 HPO term (46 terms total). Across the exact 37 common genes with eligible cases in both windows (n = 1,379 deduplicated ≤ 2022-12-20 cases; n = 270 deduplicated 2024–2025 cases; 2,000-replicate paired gene-cluster bootstrap), every semantic ranker showed large cross-release recall gains in both windows with all paired 37-gene DiD 95% CIs spanning zero:

| Method | 61g Vocab-Fixed Gain (Cross-Rel. / Vocab. +pp) | ≤2022-12-20 37g GM Top-5 (22 → 26, +pp) | 2024–2025 Paired 37g GM Top-5 (22 → 26, +pp) | Paired 37g DiD (pp, 95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| Hybrid Disease+Gene BMA | +57.14 / +0.47 | 42.08 → 85.66 (+43.58) | 33.67 → 79.15 (+45.48) | +1.89 (-9.35 to +13.54) |
| Symmetric Resnik BMA (re-impl.) | +54.42 / +0.41 | 38.96 → 81.01 (+42.05) | 28.83 → 72.02 (+43.19) | +1.15 (-8.88 to +12.62) |
| Symmetric Lin BMA (re-impl.) | +52.30 / +1.01 | 40.68 → 80.80 (+40.12) | 29.70 → 70.06 (+40.36) | +0.23 (-12.18 to +13.30) |
| Phenomizer Resnik (re-impl.) | +54.55 / +0.00 | 35.14 → 80.69 (+45.55) | 28.23 → 69.59 (+41.35) | -4.20 (-17.95 to +9.61) |
| Phrank Gene-Level (re-impl.) | +58.37 / +0.00 | 38.13 → 77.33 (+39.20) | 23.04 → 71.62 (+48.58) | +9.37 (-2.72 to +22.49) |
| Phrank Disease-Level (re-impl.) | +60.11 / +0.00 | 34.97 → 81.23 (+46.26) | 20.10 → 70.94 (+50.84) | +4.58 (-7.18 to +17.43) |
| LIRICAL-Style LR Pos (re-impl.) | +65.32 / -0.25 | 28.38 → 82.39 (+54.01) | 20.17 → 75.95 (+55.78) | +1.77 (-8.50 to +11.89) |
| LIRICAL-Style LR Pos+Neg (re-impl.) | +55.54 / -0.26 | 27.11 → 75.66 (+48.55) | 19.94 → 62.65 (+42.71) | -5.84 (-14.95 to +3.74) |

**Direct Exact-Term Convergence Forensics (HPO v2022-12-15 → v2026-09-01; genes_to_phenotype.txt lacks citation-level PMID provenance):**
- Deduplicated ≤ 2022-12-20 cases on 37 paired genes (n = 1,379): 100% exact-term coverage rose from 19.72% (272) to 72.59% (1,001); gene-macro direct hit 47.02% → 92.11%.
- Deduplicated 2024-01-01 to 2025-12-31 cases on 37 paired genes (n = 270): 100% exact-term coverage rose from 18.15% (49) to 84.07% (227); gene-macro direct hit 38.00% → 84.08%.
- Deduplicated 2024-01-01 to 2025-12-31 cases across the 24 common genes without eligible pre-2022-12-21 cases (n = 363): 100% exact-term coverage rose 35-fold from 2.48% (9) to 86.78% (315); Hybrid BMA gene-macro Top-5 rose +76.33 pp (8.91% → 85.24%).
- Mean direct HPO terms per gene: 4,737 background HPO genes grew 1.17× (44.34 → 51.93), versus 1.58× for the 37 paired genes (96.70 → 153.00) and 1.96× for the 24 common genes without eligible pre-2022-12-21 cases (41.92 → 82.12).

---

## Supplementary Table S8. Three-Class VUS-Aware Logistic Comparators (Trained on All 3,817 Dev Variants Incl. 1,020 Reference VUS; 2,000-Replicate Cluster CIs) and Unified Exhaustive Integer Oracle Pareto Ceilings

| Model Regime (20 Held-Out Genes, n = 4,850) | Def. AUROC (95% CI) | GM AUROC | Grouped Conc. (%, 95% CI) | Called Acc. (%) | Def. Discord. (n) | Ref. VUS → P/LP (n, %) | Ref. VUS → B/LB (n, %) | Ref. VUS Kept (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3-Class Multinomial (Argmax) | 0.9759 (0.9618–0.9878) | 0.9873 | 79.99 (72.98–88.92) | 95.26 | 128 | 1,023 (62.53%) | 139 (8.50%) | 28.97% |
| 3-Class Multinomial (Dev-OOF Safe ≥98.5% acc: p_PLP≥0.74, p_BLB≥0.58) | 0.9759 (0.9618–0.9878) | 0.9873 | 40.60 (31.97–52.34) | 99.01 | 13 | 101 (6.17%) | 34 (2.08%) | 91.75% |
| 3-Class Multinomial (Tavtigian p≥0.90) | 0.9759 (0.9618–0.9878) | 0.9873 | 27.97 (20.80–36.82) | 99.56 | 4 | 76 (4.65%) | 0 (0.00%) | 95.35% |
| 3-Class Proportional-Odds Ordinal (Argmax) | 0.9813 (0.9670–0.9896) | 0.9860 | 68.29 (55.39–81.12) | 98.12 | 42 | 667 (40.77%) | 68 (4.16%) | 55.07% |
| 3-Class Ordinal (Dev-OOF Safe ≥98.0% acc: p_PLP≥0.80, p_BLB≥0.40) | 0.9813 (0.9670–0.9896) | 0.9860 | 49.13 (40.10–58.89) | 98.81 | 19 | 99 (6.05%) | 89 (5.44%) | 88.51% |

**Infeasible Exhaustive Held-Out Oracle Pareto Ceilings (Exact Integer Constraints Over All Unique Cutpoints + 1.01 Abstention Sentinel; P_PLP ≥ t_p Prioritized on Ties):**
- Binary 7-Feature LogReg (unified L2 = 0.002, n = 2,797 definitive dev + 5-fold OOF Platt; 3,018×3,018 unique cutpoints): at VUS→P/LP ≤ 144 and called acc ≥ 2,253/2,282 (98.73%), max grouped concordance = 52.33% (1,682/3,214; 21 discordances); at ≥97.5% acc = 55.16% (1,773; 45 discordances); min VUS→P/LP at ≥2,253 concordant & ≥98.73% acc = 461 (28.18%).
- 3-Class Multinomial LogReg (L2 = 0.005, n = 3,817 dev incl. 1,020 VUS; 3,018×3,018 unique cutpoints): at VUS→P/LP ≤ 144 & ≥98.73% acc, max grouped concordance = 48.85% (1,570/3,214; 20 discordances); at ≥97.5% acc = 59.58% (1,915; 49 discordances); ≥2,253 concordant at ≥98.73% acc is infeasible (0 cutpoint pairs; min VUS→P/LP at ≥97.5% acc = 313 [19.13%]).
- 3-Class Proportional-Odds Ordinal LogReg (L2 = 0.005, n = 3,817 dev incl. 1,020 VUS; 3,018×3,018 unique cutpoints): at VUS→P/LP ≤ 144 & ≥98.73% acc, max grouped concordance = 56.57% (1,818/3,214; 23 discordances); at ≥97.5% acc = 68.76% (2,210; 56 discordances); min VUS→P/LP at ≥2,253 concordant & ≥98.73% acc = 377 (23.04%), or 159 (9.72%) at ≥97.5% acc (57 discordances).
- Reference ACMG-28 operating point: grouped definitive concordance 70.10% (2,253/3,214), called accuracy 98.73% (2,253/2,282; 29 discordances), VUS→P/LP 144/1,636 (8.80%).

---

## Supplementary Note S1. End-to-End Reproducibility Commands and Licensing

All JSON metrics, tables, figures, manuscript verification gates, and SHA-256 manifests reproduce end-to-end from local public inputs (with zero disconnected post-processing steps) via:

    export GALENOS_ROOT=/path/to/GALENOS
    python3 run_p4_journal_benchmark.py --galenos-root "$GALENOS_ROOT"
    python3 run_p4_v32_p0_controls.py --galenos-root "$GALENOS_ROOT"
    python3 generate_p4_v3_figures.py --galenos-root "$GALENOS_ROOT"
    python3 build_p4_v3_package.py --galenos-root "$GALENOS_ROOT"

Code scripts are licensed under the MIT License; aggregate benchmark JSON outputs and documentation are licensed under CC BY 4.0.
