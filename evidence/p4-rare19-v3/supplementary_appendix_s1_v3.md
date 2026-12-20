# Supplementary Appendix S1

**Title:** Decomposing Within-Gene Ontology Annotation Convergence in Rare-Disease Phenotype Prioritization and Grouped Variant-Classification Trade-Offs Across 40 ClinGen Genes
**Author:** Byung Chul Lee (ORCID: 0009-0009-6157-1839), Independent Researcher, RISCON Labs, Busan, Republic of Korea

---

## Supplementary Table S1. Public Corpus Inventory, Schema Versions, and Exact Set Nesting

| Resource | Release / Snapshot | Key Dimensions | Notes |
| :--- | :--- | :--- | :--- |
| GA4GH Phenopacket Store | v0.1.27 | 11,079 zip entries; 10,377 JSON cases; 9,030 cases with 132,795 excluded HPO terms | Deduplicated by (gene, variant calls, positive HPO set) across 1,733 PMIDs |
| Human Phenotype Ontology (Frozen) | v2022-12-15 | 16,810 active terms; 4,900 genes; 8,460 diseases; 268,056 rows (9-column format) | Primary leakage-free temporal benchmark snapshot |
| Human Phenotype Ontology (Contemporary) | v2026-09-01 | 19,894 active terms; 5,277 genes; 9,177 diseases; 333,983 rows (6-column format) | Schema-corrected parser recovers all 9,177 disease profiles |
| HGNC Gene Nomenclature | 2022-10-01 | Approved symbols + NCBI Gene IDs | NCBI ID normalization rescues 10 MT-TV (TRNV) cases in HPO v2022-12-15 |
| 2024–2025 Exact Cross-Release Matching | v2022 vs v2026 | n = 1,874 (v2022) vs n = 1,875 (v2026); exact matched n = 1,874 | Strict nesting verified (0 v2022-only; 1 v2026-only SMARCB1 case excluded from matched comparison) |
| ClinGen VCEP 40-Gene Panel | GRCh38 | 8,667 variants: 20 dev genes (3,817 variants) / 20 held-out genes (4,850 variants: 1,890 P/LP, 1,324 B/LB, 1,636 reference VUS) | Zero gene overlap; all 8,667 evaluated keys excluded from codon/hotspot catalog |

---

## Supplementary Table S2. ClinGen 40-Gene Disjoint Partition and LoF Mechanism Classification

- **20 Development Genes (n = 3,817 variants):** APC, CDKL5, CYP1B1, DYSF, F9, FBN1, GAA, GAMT, GFAP, GUCY2D, HNF1A, HNF4A, IDUA, ITGA2B, MECP2, MYH7, PAH, RPE65, RYR1, VWF
- **20 Held-Out Genes (n = 4,850 variants):** ABCA4, ACADVL, ATM, BMPR2, CAPN3, CDH1, DCLRE1C, DICER1, F8, GALT, GCK, ITGB3, MYOC, PTEN, RPGR, RS1, RUNX1, SERPINC1, SLC6A8, TP53
- **3 Non-LoF / Gain-of-Function Genes (517 variants; PVS1 suppressed):** GFAP, MYH7, MYOC
- **37 LoF-Eligible Genes (8,150 variants)**
- **Development-Fitted Parameters:** REVEL tie-breaker scale = 2.49999 (unbounded dev opt = 12.7412); ACMG-28 Platt intercept = -1.3922, slope = 1.0551; 7-Feature LogReg OOF Platt intercept = -0.1592, slope = 1.1924; dev-tuned cutoffs p_low = 0.13, p_high = 0.88.
- **Held-Out Tie-Breaker Sensitivity (AUROC / AUPRC):** w=0.0 (0.9842 / 0.9903), w=1.0 (0.9838 / 0.9899), w=2.5 (0.9838 / 0.9900), unbounded w=12.74 (0.9825 / 0.9880).

---

## Supplementary Table S3. Post-2025 Prospective Consistency Check (n = 68 Cases, 9 Genes)

Cases published after 2025-12-31 (n = 68; 8 indexed across 4 genes in HPO v2022-12-15 vs 68 indexed across 9 genes in HPO v2026-09-01) reproduced the exact same ontology-leakage dynamic:

| Method | Frozen 2022 All Top-5 (%) | Frozen 2022 Indexed Top-5 (%) | Contemporary 2026 All Top-5 (%) |
| :--- | :---: | :---: | :---: |
| Hybrid Disease+Gene BMA | 4.41 | 37.50 | 89.71 |
| Symmetric Resnik BMA | 4.41 | 37.50 | 89.71 |
| Phenomizer (Asym Resnik) | 4.41 | 37.50 | 89.71 |
| Phrank (Gene-Level) | 5.88 | 50.00 | 91.18 |
| LIRICAL-Style LR (Pos Only) | 1.47 | 12.50 | 88.24 |
| LIRICAL-Style LR (Pos+Neg) | 1.47 | 12.50 | 82.35 |

---

## Supplementary Table S4. Paired Gene-Cluster Bootstrap Comparisons vs Hybrid Disease+Gene BMA (HPO v2022-12-15 Indexed, n = 701, 61 Genes)

| Comparator / Ablation | Δ Case-Weighted Top-5 (pp, 95% CI) | Δ Gene-Macro Top-5 (pp, 95% CI) | Δ Gene-Macro MRR (95% CI) |
| :--- | :---: | :---: | :---: |
| Symmetric Resnik BMA | -1.99 (-5.79 to +0.67) | -2.46 (-8.93 to +3.48) | -0.0433 (-0.0964 to +0.0082) |
| Symmetric Lin BMA | -2.71 (-6.80 to -0.11) | -2.80 (-9.43 to +3.59) | -0.0413 (-0.0989 to +0.0203) |
| Phenomizer (Asym Resnik) | -3.42 (-7.05 to -0.98) | -3.30 (-9.28 to +1.86) | -0.0328 (-0.0785 to +0.0148) |
| Phrank (Gene-Level) | -2.99 (-6.10 to -1.09) | -6.63 (-12.48 to -1.99) | -0.0657 (-0.1051 to -0.0330) |
| Phrank (Disease-Level) | -3.99 (-7.63 to -1.58) | -8.09 (-15.29 to -2.51) | -0.0529 (-0.0914 to -0.0212) |
| LIRICAL-Style LR (Pos Only) | -8.84 (-16.90 to -3.47) | -10.73 (-18.20 to -4.86) | -0.0931 (-0.1430 to -0.0487) |
| LIRICAL-Style LR (Pos+Neg) | -7.99 (-16.60 to -2.90) | -10.84 (-18.24 to -5.05) | -0.0931 (-0.1430 to -0.0483) |
| Direct HPO Jaccard | -13.55 (-25.50 to -3.89) | -10.32 (-18.55 to -2.89) | -0.1033 (-0.1654 to -0.0432) |
| Annotation Breadth Prior | -11.69 (-22.48 to -5.12) | -22.26 (-31.86 to -13.18) | -0.1709 (-0.2473 to -0.1016) |
| Ablation: No Disease Profile | +0.15 (-1.07 to +1.32) | -1.12 (-3.15 to +0.40) | -0.0376 (-0.0660 to -0.0127) |
| Ablation: No Reverse BMA | -0.57 (-1.90 to +0.18) | -2.29 (-7.87 to +3.28) | -0.0179 (-0.0436 to +0.0013) |
| Ablation: No Ancestor Prune | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | +0.0000 (+0.0000 to +0.0000) |

---

## Supplementary Table S5. Per-Gene Held-Out Performance Across All 20 Held-Out ClinGen Genes (ACMG-28 Full, n = 4,850)

| Gene | Def. n (P/LP, B/LB) | Ref. VUS n | AUROC | Strict 5-Tier Concordant (%) | Discordant Calls | Ref. VUS Overcalled P/LP | Ref. VUS Called B/LB |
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

## Supplementary Table S6. Complete Audit of Benign/Likely Benign Variants Triggering PVS1 Across All 37 LoF Genes (8,150 Variants Out of 8,667 Total)

All seven ClinGen B/LB variants across the 37 LoF-eligible genes that activated a PVS1 criterion without exon-level NMD/splicing filtering are enumerated below:

| Split | Gene | Variant (GRCh38) | Consequence | PVS1 Strength | ACMG Points | Assigned Tier | gnomAD AF | ClinGen Truth |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| dev | HNF1A | 12-121001169-C-T | stop_gained | PVS1 | 9 | Likely pathogenic | 0 | Likely benign |
| held-out | CDH1 | 16-68821999-A-C | splice_acceptor_variant | PVS1 | 9 | Likely pathogenic | 6.21e-07 | Likely benign |
| held-out | TP53 | 17-7675132-C-T | start_lost | PVS1_Moderate | 4 | Uncertain significance | 2.48e-06 | Likely benign |
| dev | RYR1 | 19-38580126-CA-C | frameshift_variant | PVS1 | 9 | Likely pathogenic | 0 | Likely benign |
| held-out | RUNX1 | 21-35048959-C-T | splice_acceptor_variant | PVS1_Strong | 4 | Uncertain significance | 9.28e-05 | Benign |
| dev | CDKL5 | X-18650553-C-T | stop_gained | PVS1_Strong | 4 | Uncertain significance | 1.73e-05 | Likely benign |
| held-out | RPGR | X-38287348-G-GT | frameshift_variant | PVS1 | 8 | Likely pathogenic | 1.38e-04 | Benign |

**Top Criteria Combinations Driving Held-Out Reference VUS Over-Calling as P/LP (n = 144):**

- PM2_Supporting+PVS1: 59 variants (41.0%)
- PM2_Supporting+PM1+PP2+PP3_Strong: 16 variants (11.1%)
- PM2_Supporting+PP2+PP3_Strong: 12 variants (8.3%)
- PM2_Supporting+PM1+PP2+PP3_Moderate: 11 variants (7.6%)
- PM2_Supporting+PM1_Supporting+PP3_Strong: 8 variants (5.6%)
- PM2_Supporting+PM5+PM1+PP2+PP3_Strong: 7 variants (4.9%)
- PM2_Supporting+PM5+PM1+PP3_Moderate: 6 variants (4.2%)
- PM2_Supporting+PM1+PP3_Strong: 5 variants (3.5%)

---

## Supplementary Table S7. Mechanistic Convergence Controls: Vocabulary-Fixed Split, Paired 37-Gene Pre-2023 DiD, and Direct Exact-Term Coverage

Only 38/701 common-gene 2024–2025 cases contained any post-2022 HPO term (46 terms total). Across the exact 37 common genes present in both eras (n = 1,600 pre-2023 cases; n = 289 2024–2025 cases), every semantic ranker showed large recall gains on BOTH pre-2023 and 2024–2025 cases with paired 37-gene DiD 95% CIs spanning zero:

| Method | 61g Vocab-Fixed Gain (Annot. / Vocab. +pp) | Pre-2023 37g GM Top-5 (22 → 26, +pp) | 2024–2025 Paired 37g GM Top-5 (22 → 26, +pp) | Paired 37g DiD (pp, 95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| Hybrid Disease+Gene BMA | +56.65 / +0.47 | 41.86 → 84.95 (+43.09) | 33.63 → 79.10 (+45.48) | +2.38 (-9.27 to +14.14) |
| Symmetric Resnik BMA (re-impl.) | +54.01 / +0.41 | 38.69 → 80.25 (+41.56) | 28.83 → 72.02 (+43.19) | +1.63 (-8.14 to +13.44) |
| Symmetric Lin BMA (re-impl.) | +52.03 / +1.00 | 40.25 → 79.92 (+39.66) | 29.68 → 70.05 (+40.36) | +0.70 (-11.15 to +13.92) |
| Phenomizer Resnik (re-impl.) | +53.84 / +0.00 | 34.74 → 79.82 (+45.08) | 28.24 → 69.59 (+41.35) | -3.73 (-17.83 to +9.82) |
| Phrank Gene-Level (re-impl.) | +57.80 / +0.00 | 37.57 → 76.28 (+38.72) | 22.97 → 71.57 (+48.61) | +9.89 (-1.77 to +22.87) |
| Phrank Disease-Level (re-impl.) | +59.41 / +0.00 | 34.58 → 80.35 (+45.77) | 20.11 → 70.94 (+50.83) | +5.06 (-6.48 to +17.74) |
| LIRICAL-Style LR Pos (re-impl.) | +65.28 / -0.24 | 28.38 → 82.21 (+53.83) | 20.13 → 75.95 (+55.82) | +2.00 (-7.81 to +12.08) |
| LIRICAL-Style LR Pos+Neg (re-impl.) | +55.49 / -0.24 | 26.82 → 74.90 (+48.08) | 19.95 → 62.63 (+42.68) | -5.40 (-15.24 to +3.95) |

**Direct Exact-Term Convergence Forensics (HPO v2022-12-15 → v2026-09-01; genes_to_phenotype.txt lacks citation-level PMID provenance):**
- Pre-2023 cases on 37 paired genes (n = 1,600): 100% exact-term coverage rose from 27.25% (436) to 75.81% (1,213); gene-macro direct hit 47.25% → 92.16%.
- 2024–2025 cases on 37 paired genes (n = 289): 100% exact-term coverage rose from 19.03% (55) to 84.78% (245); gene-macro direct hit 37.96% → 84.04%.
- 2024–2025 cases on 24 post-2022-phenopacketed common genes (n = 412): 100% exact-term coverage rose 40-fold from 2.18% (9) to 87.38% (360); Hybrid BMA gene-macro Top-5 jumped +75.07 pp (8.91% → 83.98%).
- Mean direct HPO terms per gene: 4,737 background HPO genes grew 1.17× (44.34 → 51.93), versus 1.58× for the 37 paired genes (96.70 → 153.00) and 1.96× for the 24 post-2022-phenopacketed common genes (41.92 → 82.12).

---

## Supplementary Table S8. Three-Class VUS-Aware Logistic Comparators (Trained on All 3,817 Dev Variants Incl. 1,020 VUS) and Exhaustive Integer Oracle Pareto Ceilings

| Model Regime (20 Held-Out Genes, n = 4,850) | Def. AUROC (95% CI) | GM AUROC | Grouped Conc. (%, 95% CI) | Called Acc. (%) | Def. Discord. (n) | Ref. VUS → P/LP (n, %) | Ref. VUS → B/LB (n, %) | Ref. VUS Kept (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3-Class Multinomial (Argmax) | 0.9759 (0.9620–0.9879) | 0.9873 | 79.99 (73.22–89.02) | 95.26 | 128 | 1,023 (62.53%) | 139 (8.50%) | 28.97% |
| 3-Class Multinomial (Dev-OOF Safe: p_PLP≥0.74, p_BLB≥0.58) | 0.9759 (0.9620–0.9879) | 0.9873 | 40.60 (31.79–52.05) | 99.01 | 13 | 101 (6.17%) | 34 (2.08%) | 91.75% |
| 3-Class Multinomial (Tavtigian p≥0.90) | 0.9759 (0.9620–0.9879) | 0.9873 | 27.97 (20.92–36.65) | 99.56 | 4 | 76 (4.65%) | 0 (0.00%) | 95.35% |
| 3-Class Proportional-Odds Ordinal (Argmax) | 0.9813 (0.9671–0.9899) | 0.9860 | 68.29 (55.22–80.96) | 98.12 | 42 | 667 (40.77%) | 68 (4.16%) | 55.07% |
| 3-Class Ordinal (Dev-OOF Safe: p_PLP≥0.80, p_BLB≥0.40) | 0.9813 (0.9671–0.9899) | 0.9860 | 49.13 (40.44–58.85) | 98.81 | 19 | 99 (6.05%) | 89 (5.44%) | 88.51% |

**Infeasible Exhaustive Held-Out Oracle Pareto Ceilings (Exact Integer Constraints Over All Unique Cutpoints; P_PLP ≥ t_p Prioritized on Ties):**
- Binary 7-Feature LogReg (3018×3018 unique cutpoints): at VUS→P/LP ≤ 144 and called acc ≥ 2,253/2,282 (98.73%), max grouped concordance = 51.40% (1,652/3,214; 21 discordances); at ≥97.5% acc = 55.04% (1,769; 45 discordances); min VUS→P/LP at ≥2,253 concordant & ≥98.73% acc = 547 (33.44%).
- 3-Class Multinomial LogReg (3018×3018 unique cutpoints): at VUS→P/LP ≤ 144 & ≥98.73% acc, max grouped concordance = 48.85% (1,570/3,214; 20 discordances); at ≥97.5% acc = 59.58% (1,915; 49 discordances); ≥2,253 concordant at ≥98.73% acc is infeasible (0 cutpoint pairs; min VUS→P/LP at ≥97.5% acc = 313 [19.13%]).
- 3-Class Proportional-Odds Ordinal LogReg (3018×3018 unique cutpoints): at VUS→P/LP ≤ 144 & ≥98.73% acc, max grouped concordance = 56.57% (1,818/3,214; 23 discordances); at ≥97.5% acc = 68.76% (2,210; 56 discordances); min VUS→P/LP at ≥2,253 concordant & ≥98.73% acc = 377 (23.04%), or 159 (9.72%) at ≥97.5% acc (52 discordances).
- Reference ACMG-28 operating point: grouped definitive concordance 70.10% (2,253/3,214), called accuracy 98.73% (2,253/2,282; 29 discordances), VUS→P/LP 144/1,636 (8.80%).

---

## Supplementary Note S1. Reproducibility Commands

All tables, figures, and JSON metrics in this manuscript reproduce deterministically from public local inputs via:

    python3 scripts/run_p4_journal_benchmark.py
    python3 scripts/run_p4_v32_p0_controls.py
    python3 scripts/generate_p4_v3_figures.py
    python3 scripts/build_p4_v3_package.py
