#!/usr/bin/env python3
"""Build complete publication-grade GALENOS P4 (RARE19) v3.5 package.

Generates in `<GALENOS_ROOT>/docs/preprint/journal-submissions/jmg-pack04/v3_journal_ready/`:
  - manuscript_jmg_v3.md / .docx
  - manuscript_medrxiv_v3.pdf (typeset via headless Chrome with %20-encoded file:// URIs)
  - supplementary_appendix_s1_v3.md / .docx / .pdf (Tables S1-S8 auto-populated from JSON, incl. SHA-256 digests)
  - cover_letter_jmg_v3.md / .docx (auto-populated from JSON; aligned licenses & training-set scopes)
  - checklist_tripod_ai_ga4gh_v3.csv (explicit Items 18c, 18d, 19)
  - figures/ (3x 300-DPI PNG copies + 3x LZW-compressed 300-DPI TIFF exports Figure_1.tif..Figure_3.tif)
  - p4_journal_benchmark_v3.json & p4_v32_p0_controls.json (canonical machine-readable evidence archives)
  - AUDIT_REPORT_v3.json (exhaustive numerical, CI, table-cell, SHA-256, and terminology verifier)
  - MANIFEST.sha256
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

CHROME_CANDIDATES = [
    Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    Path("/usr/bin/google-chrome"),
    Path("/usr/bin/chromium"),
    Path("/usr/bin/chromium-browser"),
]

FORBIDDEN_JARGON = [
    "RARE19-F1", "VUS-HOLD", "fail-closed", "burned", "TESTIED",
    "Track G01", "S-2026", "NAS 1", "RISCON-PC", "humanAuditorSignature",
    "self-audit", "G1.1", "G1.2", "G1.3", "rare19_v2", "Dr. Lee",
    "catastrophic", "chasm", "massive", "dramatic", "orthogonal",
    "back-ingestion", "proved", "strict five-tier", "Strict 5-Tier",
    "curation overlap", "post-2022-curated", "inflated", "closely paralleling",
    "Within-Index Inflation", "ontology-leakage dynamic", "leakage-free",
    "Prospective Consistency Check", "post-2022-phenopacketed",
    "entering Phenopacket Store after 2022", "exon-level PVS1 failures",
    "26 verified references",
]


def build_supplement_md(data: dict[str, Any], p0_data: dict[str, Any]) -> str:
    s22 = data["hpo_snapshots"]["v2022_12_15"]
    s26 = data["hpo_snapshots"]["v2026_09_01"]
    nest = data["exact_set_nesting_2022_vs_2026"]
    da = data["deduplication_audit"]
    da22 = da["v2022_12_15_ncbi"]
    da26 = da["v2026_09_01_ncbi"]
    dig = data["input_sha256_digests"]
    t22 = data["hpo_test_2024_2025_v2022_ncbi"]
    sym22 = data["hpo_test_2024_2025_v2022_symbol_only_sensitivity"]
    a22 = data["hpo_after_2025_v2022_ncbi"]
    a26 = data["hpo_after_2025_v2026_ncbi"]
    cg = data["clingen_40gene_audit"]
    bm_full = cg["blind_models"]["C3_ACMG28_Full_BayesianPoints"]
    pvs1 = cg["all_37_lof_gene_pvs1_audit"]
    vf = cg["blind_ref_vus_overcall_forensics"]

    p22 = da22["periods"]
    p26 = da26["periods"]
    n_rescued_mttv = t22["n_indexed_cases"] - sym22["n_indexed_cases"]

    lines: list[str] = [
        "# Supplementary Appendix S1",
        "",
        "**Title:** Decomposing Common-Gene Cross-Release Effects in Rare-Disease Phenotype Prioritization and Reference-VUS Classification Trade-Offs Across 40 ClinGen Genes",
        "**Author:** Byung Chul (Alex) Lee (ORCID: 0009-0009-6157-1839), Independent Researcher, RISCON Labs, Busan, Republic of Korea",
        "",
        "---",
        "",
        "## Supplementary Table S1. Public Input Corpora, Cryptographic SHA-256 Digests, Schema Versions, and Order-Independent Period-Set Deduplication",
        "",
        "| Public Input Resource | Release / File | Key Dimensions | Raw Input SHA-256 Digest | Notes |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| GA4GH Phenopacket Store | v0.1.27 (phenopackets.zip) | {da22['zip_total_entries']:,} entries; {da22['zip_json_cases']:,} JSON cases; {da22['cases_with_excluded_hpo_terms']:,} cases with {da22['total_excluded_hpo_annotations']:,} excluded HPO annotations | {dig['phenopackets_v0_1_27_zip']['sha256']} | Order-independent deduplicated by (HGNC gene, variant descriptors, positive HPO set) after canonical sort by (pub_date, PMID, archive path) |",
        f"| PubMed Publication Dates | publication-dates.tsv | 1,733 resolved PMIDs ({dig['publication_dates_tsv']['bytes']:,} bytes) | {dig['publication_dates_tsv']['sha256']} | Defines disjoint windows: ≤ 2022-12-20, 2022-12-21 to 2023-12-31, 2024-01-01 to 2025-12-31, and > 2025-12-31 |",
        f"| Frozen HPO Ontology Graph | v2022-12-15 (hp.obo) | {s22['activeTerms']:,} active terms ({dig['hpo_v2022_12_15_obo']['bytes']:,} bytes) | {dig['hpo_v2022_12_15_obo']['sha256']} | Primary frozen pre-cutoff HPO reference ontology snapshot |",
        f"| Frozen HPO Gene-to-Phenotype | v2022-12-15 (genes_to_phenotype.txt) | {s22['genes']:,} genes; {s22['diseases']:,} diseases; {s22['g2pRows']:,} rows ({s22['schemaCols']}-column format) | {dig['hpo_v2022_12_15_g2p']['sha256']} | Legacy 9-column G2P format (frequency col 6; disease ID col 9) |",
        f"| Contemporary HPO Ontology Graph | v2026-09-01 (hp.obo) | {s26['activeTerms']:,} active terms ({dig['hpo_v2026_09_01_obo']['bytes']:,} bytes) | {dig['hpo_v2026_09_01_obo']['sha256']} | Contemporary HPO ontology DAG snapshot |",
        f"| Contemporary HPO Gene-to-Phenotype | v2026-09-01 (genes_to_phenotype.txt) | {s26['genes']:,} genes; {s26['diseases']:,} diseases; {s26['g2pRows']:,} rows ({s26['schemaCols']}-column format) | {dig['hpo_v2026_09_01_g2p']['sha256']} | Schema-updated 6-column G2P format (frequency col 5; disease ID col 6); unified parser recovers all {s26['diseases']:,} disease profiles |",
        f"| HGNC Gene Nomenclature | 2022-10-01 (hgnc-20221001.tsv) | Approved symbols + NCBI Gene IDs ({dig['hgnc_2022_10_01_tsv']['bytes']:,} bytes) | {dig['hgnc_2022_10_01_tsv']['sha256']} | NCBI Gene ID normalization rescues {n_rescued_mttv} deduplicated MT-TV (TRNV) evaluation cases in HPO v2022-12-15 |",
        f"| ClinGen VCEP Truth Assertions | GRCh38 (clingen-truth.json.gz) | 8,667 expert-curated variants across 40 gene-disjoint genes | {dig['clingen_truth_json_gz']['sha256']} | 20 dev genes (3,817 variants: 2,112 P/LP, 685 B/LB, 1,020 VUS); 20 held-out genes (4,850 variants: 1,890 P/LP, 1,324 B/LB, 1,636 VUS) |",
        f"| ClinGen Variant & Gene Feature Table | GRCh38 (knowledge.json.gz) | Public gnomAD AF, REVEL, SpliceAI, CADD, constraint, non-panel codons | {dig['clingen_knowledge_json_gz']['sha256']} | All 8,667 evaluated variant keys excluded prior to constructing non-panel codon/hotspot lookup tables |",
        f"| ClinGen Locked Gene-Split Manifest | GRCh38 (literature.json.gz) | Locked 20-development / 20-held-out gene partition metadata | {dig['clingen_literature_json_gz']['sha256']} | Zero gene overlap between development and held-out sets |",
        "",
        "**Order-Independent Temporal Deduplication Accounting (HPO v2022-12-15 vs HPO v2026-09-01):**",
        f"- Pre-cutoff reference (≤ 2022-12-20): {p22['pre_cutoff_le_2022_12_20']['kept_deduplicated_cases']:,} deduplicated cases ({p22['pre_cutoff_le_2022_12_20']['raw_eligible_cases']:,} raw eligible; {p22['pre_cutoff_le_2022_12_20']['excluded_within_period_duplicate_cases']:,} within-window duplicates) under v2022-12-15 vs {p26['pre_cutoff_le_2022_12_20']['kept_deduplicated_cases']:,} ({p26['pre_cutoff_le_2022_12_20']['raw_eligible_cases']:,} raw; {p26['pre_cutoff_le_2022_12_20']['excluded_within_period_duplicate_cases']:,} within-window duplicates) under v2026-09-01 (strict nesting: 0 v2022-only cases).",
        f"- Development selection (2022-12-21 to 2023-12-31): {p22['dev_2022_12_21_to_2023_12_31']['kept_deduplicated_cases']:,} deduplicated cases across {p22['dev_2022_12_21_to_2023_12_31']['kept_unique_genes']} genes ({p22['dev_2022_12_21_to_2023_12_31']['raw_eligible_cases']:,} raw; {p22['dev_2022_12_21_to_2023_12_31']['excluded_within_period_duplicate_cases']} within-window duplicates; 0 cross-period duplicates) in both releases.",
        f"- Primary evaluation (2024-01-01 to 2025-12-31): n = {nest['n_2022']:,} deduplicated cases ({p22['eval_2024_01_01_to_2025_12_31']['raw_eligible_cases']:,} raw; {p22['eval_2024_01_01_to_2025_12_31']['excluded_within_period_duplicate_cases']} within-window duplicates; 0 cross-period duplicates) under v2022-12-15 vs n = {nest['n_2026']:,} ({p26['eval_2024_01_01_to_2025_12_31']['raw_eligible_cases']:,} raw) under v2026-09-01; exact matched n = {nest['exact_matched_n']:,} across 173 genes (61 common genes, n = {t22['n_indexed_cases']}; {da['absent_in_2022_n_genes']} absent genes, n = {da['absent_in_2022_n_cases']:,}, with {da['entered_v2026_n_genes']} genes / {da['entered_v2026_n_cases']:,} cases entering v2026-09-01 and 4 genes / 64 cases unindexed in both; 1 v2026-only SMARCB1 case excluded from matched comparison).",
        f"- Post-2025 holdout (> 2025-12-31): n = {p22['post_2025_gt_2025_12_31']['kept_deduplicated_cases']} deduplicated cases across {p22['post_2025_gt_2025_12_31']['kept_unique_genes']} genes ({p22['post_2025_gt_2025_12_31']['raw_eligible_cases']} raw; {p22['post_2025_gt_2025_12_31']['excluded_within_period_duplicate_cases']} within-window duplicates; 0 cross-period overlaps across all six pairwise window comparisons including 2024–2025 evaluation vs post-2025 holdout).",
        "",
        "---",
        "",
        "## Supplementary Table S2. ClinGen 40-Gene Disjoint Partition, Heuristic LoF-Eligibility Filter, and Development-Fitted Parameters",
        "",
        f"- **20 Development Genes (n = 3,817 total variants: 2,112 P/LP, 685 B/LB [2,797 definitive], 1,020 reference VUS):** {', '.join(cg['dev_genes'])}",
        f"- **20 Held-Out Evaluation Genes (n = 4,850 total variants: 1,890 P/LP, 1,324 B/LB [3,214 definitive], 1,636 reference VUS):** {', '.join(cg['blind_genes'])}",
        f"- **3 Heuristic LoF-Ineligible Genes ({cg['n_variants_in_3_non_lof_genes']} variants; PVS1 suppressed via heuristic <3 non-panel established P/LP entries or <10% canonical LoF among established P/LP entries and gnomAD LOEUF ≥ 0.35; not asserted as biologically proven gain-of-function):** {', '.join(cg['gof_non_lof_genes'])}",
        f"- **37 LoF-Eligible Genes ({cg['n_variants_in_37_lof_genes']:,} variants)**",
        f"- **Development-Fitted Parameters:** REVEL tie-breaker scale = {cg['dev_tuned_revel_scale']:.5f} (unbounded dev opt = {cg['dev_tuned_revel_scale_unbounded']:.4f}); ACMG-28 in-sample Platt (fitted on n = 2,797 definitive dev scores) intercept = {cg['dev_platt_params']['intercept']:.4f}, slope = {cg['dev_platt_params']['slope']:.4f}; Binary 7-Feature LogReg (L2 = 0.002, standardized on n = 2,797 definitive dev variants) 5-fold gene-grouped OOF Platt intercept = {cg['fair_logreg_platt_params']['intercept']:.4f}, slope = {cg['fair_logreg_platt_params']['slope']:.4f}; dev-tuned cutoffs p_low = {cg['fair_logreg_dev_tuned_cutoffs']['p_low']:.2f}, p_high = {cg['fair_logreg_dev_tuned_cutoffs']['p_high']:.2f}; Three-Class Multinomial & Ordinal LogReg (L2 = 0.005, standardized on all n = 3,817 dev variants including 1,020 reference VUS).",
        f"- **Held-Out Tie-Breaker Sensitivity (AUROC / AUPRC):** w=0.0 ({cg['tiebreaker_sensitivity_heldout']['w_0.0_points_only']['auroc']:.4f} / {cg['tiebreaker_sensitivity_heldout']['w_0.0_points_only']['auprc']:.4f}), w=1.0 ({cg['tiebreaker_sensitivity_heldout']['w_1.0']['auroc']:.4f} / {cg['tiebreaker_sensitivity_heldout']['w_1.0']['auprc']:.4f}), w=2.5 ({cg['tiebreaker_sensitivity_heldout']['w_2.5_capped']['auroc']:.4f} / {cg['tiebreaker_sensitivity_heldout']['w_2.5_capped']['auprc']:.4f}), unbounded w={cg['dev_tuned_revel_scale_unbounded']:.2f} ({[v for k, v in cg['tiebreaker_sensitivity_heldout'].items() if k.endswith('_unbounded')][0]['auroc']:.4f} / {[v for k, v in cg['tiebreaker_sensitivity_heldout'].items() if k.endswith('_unbounded')][0]['auprc']:.4f}).",
        "",
        "---",
        "",
        f"## Supplementary Table S3. Post-2025 Holdout Consistency Check (n = {a22['n_total_cases']} Deduplicated Cases, {a22['n_unique_genes_all']} Genes)",
        "",
        f"Order-independent deduplicated cases published after 2025-12-31 (n = {a22['n_total_cases']}; {a22['n_indexed_cases']} cases indexed across {a22['n_unique_genes_indexed']} genes in HPO v2022-12-15 vs {a26['n_indexed_cases']} cases indexed across {a26['n_unique_genes_indexed']} genes in HPO v2026-09-01; zero signature overlap with earlier windows) reproduced the same common-gene net cross-release effect and index-expansion pattern (87.88%–90.91% across the seven positive-query semantic rankers and 81.82% for LIRICAL-Style LR Pos+Neg):",
        "",
        "| Method | Frozen 2022 All Top-5 (%) | Frozen 2022 Indexed Top-5 (%) | Contemporary 2026 All Top-5 (%) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for m_key, m_lbl in [
        ("M1_GALENOS_v3_Hybrid_BMA", "Hybrid Disease+Gene BMA"),
        ("B3_Resnik_Sym_BMA", "Symmetric Resnik BMA (re-impl.)"),
        ("B4_Lin_Sym_BMA", "Symmetric Lin BMA (re-impl.)"),
        ("B2_Phenomizer_Resnik_Asym", "Phenomizer Resnik (re-impl.)"),
        ("B5a_Phrank_Gene", "Phrank Gene-Level (re-impl.)"),
        ("B5b_Phrank_Disease", "Phrank Disease-Level (re-impl.)"),
        ("B6a_LIRICAL_Bayes_PosOnly", "LIRICAL-Style LR (Pos Only, re-impl.)"),
        ("B6b_LIRICAL_Bayes_PosNeg", "LIRICAL-Style LR (Pos+Neg, re-impl.)"),
    ]:
        r22 = a22["methods"][m_key]
        r26 = a26["methods"][m_key]
        lines.append(f"| {m_lbl} | {r22['all_cases']['top5_pct']:.2f} | {r22['indexed_cases']['top5_pct']:.2f} | {r26['all_cases']['top5_pct']:.2f} |")

    lines.extend([
        "",
        "---",
        "",
        f"## Supplementary Table S4. Paired Gene-Cluster Bootstrap Comparisons vs Hybrid Disease+Gene BMA (HPO v2022-12-15 Indexed, n = {t22['n_indexed_cases']}, {t22['n_unique_genes_indexed']} Common Genes; 2,000 Replicates)",
        "",
        "| Comparator / Ablation | Δ Case-Weighted Top-5 (pp, 95% CI) | Δ Gene-Macro Top-5 (pp, 95% CI) | Δ Gene-Macro MRR (95% CI) |",
        "| :--- | :---: | :---: | :---: |",
    ])
    paired = t22["paired_vs_best_indexed"]["vs_M1_GALENOS_v3"]["deltas"]
    nice_names = {
        "B3_Resnik_Sym_BMA": "Symmetric Resnik BMA (re-impl.)",
        "B4_Lin_Sym_BMA": "Symmetric Lin BMA (re-impl.)",
        "B2_Phenomizer_Resnik_Asym": "Phenomizer Resnik (re-impl.)",
        "B5a_Phrank_Gene": "Phrank Gene-Level (re-impl.)",
        "B5b_Phrank_Disease": "Phrank Disease-Level (re-impl.)",
        "B6a_LIRICAL_Bayes_PosOnly": "LIRICAL-Style LR (Pos Only, re-impl.)",
        "B6b_LIRICAL_Bayes_PosNeg": "LIRICAL-Style LR (Pos+Neg, re-impl.)",
        "B1_Direct_HPO_Jaccard": "Direct HPO Jaccard",
        "B0_Annotation_Breadth_Prior": "Annotation Breadth Prior",
        "A1_v3_Ablation_NoDisease": "Ablation: No Disease Profile",
        "A2_v3_Ablation_NoReverseBMA": "Ablation: No Reverse BMA",
        "A3_v3_Ablation_NoPrune": "Ablation: No Ancestor Prune",
    }
    for k, lbl in nice_names.items():
        r = paired[k]
        lines.append(
            f"| {lbl} | {r['delta_idx_top5_cw_pp']:+.2f} ({r['delta_idx_top5_cw_ci95'][0]:+.2f} to {r['delta_idx_top5_cw_ci95'][1]:+.2f}) "
            f"| {r['delta_idx_top5_gm_pp']:+.2f} ({r['delta_idx_top5_gm_ci95'][0]:+.2f} to {r['delta_idx_top5_gm_ci95'][1]:+.2f}) "
            f"| {r['delta_idx_mrr_gm']:+.4f} ({r['delta_idx_mrr_gm_ci95'][0]:+.4f} to {r['delta_idx_mrr_gm_ci95'][1]:+.4f}) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Supplementary Table S5. Per-Gene Held-Out Performance Across All 20 Held-Out ClinGen Genes (ACMG-28 Full, n = 4,850)",
        "",
        "| Gene | Def. n (P/LP, B/LB) | Ref. VUS n | AUROC | Grouped Definitive Concordant (%) | Discordant Calls | Ref. VUS Called P/LP | Ref. VUS Called B/LB |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for g, pg in sorted(bm_full["per_gene"].items()):
        auc_s = f"{pg['auroc']:.4f}" if pg["auroc"] is not None else "N/A"
        conc_pct = 100.0 * pg["strict_ok"] / max(1, pg["n_def"])
        lines.append(
            f"| {g} | {pg['n_def']} ({pg['n_plp']}, {pg['n_blb']}) | {pg['n_vus']} | {auc_s} | {pg['strict_ok']} ({conc_pct:.1f}%) | {pg['def_wrong']} | {pg['vus_over_plp']} | {pg['vus_over_blb']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Supplementary Table S6. Complete Audit of ClinGen Reference Benign/Likely Benign Variants Activating PVS1 Across All 37 LoF-Eligible Genes (8,150 Variants Out of 8,667 Total)",
        "",
        "All seven ClinGen reference B/LB variants across the 37 LoF-eligible genes that activated a PVS1 criterion without exon-level transcript filtering (discordant with ClinGen reference classifications, consistent with potential NMD escape or alternative transcript usage pending variant-specific transcript adjudication) are enumerated below:",
        "",
        "| Split | Gene | Variant (GRCh38) | Consequence | PVS1 Strength | ACMG Points | Assigned Tier | gnomAD AF | ClinGen Reference |",
        "| :--- | :---: | :--- | :--- | :---: | :---: | :--- | :---: | :--- |",
    ])
    for row in pvs1["blb_false_pvs1_cases"]:
        af_s = f"{row['af']:.2e}" if row["af"] else "0"
        sp_lbl = "held-out" if row["split"] == "blind" else row["split"]
        lines.append(
            f"| {sp_lbl} | {row['gene']} | {row['variant']} | {row['so']} | {row['criterion']} | {row['points']} | {row['final_class']} | {af_s} | {row['clingen_truth']} |"
        )

    lines.extend([
        "",
        "**Top Criteria Combinations Driving Held-Out Reference VUS Called P/LP (n = 144; reference discordance, not confirmed clinical harm):**",
        "",
    ])
    for combo, cnt in vf["overcalled_plp_top_criteria"][:8]:
        lines.append(f"- {combo}: {cnt} variants ({100.0 * cnt / max(1, vf['overcalled_plp_n']):.1f}%)")

    n_c61 = t22["n_indexed_cases"]
    lines.extend([
        "",
        "---",
        "",
        "## Supplementary Table S7. Common-Gene Cross-Release Controls: Vocabulary-Fixed Split, Paired 37-Gene Pre-Cutoff DiD (≤ 2022-12-20 vs 2024–2025), and Direct Exact-Term Coverage",
        "",
        f"Only {p0_data['test61_cases_with_post2022_hpo_terms']}/{n_c61} deduplicated common-gene 2024-01-01 to 2025-12-31 cases contained any post-2022 HPO term ({p0_data['test61_total_post2022_hpo_terms']} terms total). Across the exact 37 common genes with eligible cases in both windows (n = {p0_data['pre2023_common61_n_cases']:,} deduplicated ≤ 2022-12-20 cases; n = {p0_data['post2024_paired37_n_cases']} deduplicated 2024–2025 cases; 2,000-replicate paired gene-cluster bootstrap), every semantic ranker showed large cross-release recall gains in both windows with all paired 37-gene DiD 95% CIs spanning zero:",
        "",
        "| Method | 61g Vocab-Fixed Gain (Cross-Rel. / Vocab. +pp) | ≤2022-12-20 37g GM Top-5 (22 → 26, +pp) | 2024–2025 Paired 37g GM Top-5 (22 → 26, +pp) | Paired 37g DiD (pp, 95% CI) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    did_m = p0_data["did_and_vocab_split"]
    p37_m = p0_data["paired37_did_with_ci"]
    for mk, ml in [
        ("M1_GALENOS_v3_Hybrid_BMA", "Hybrid Disease+Gene BMA"),
        ("B3_Resnik_Sym_BMA", "Symmetric Resnik BMA (re-impl.)"),
        ("B4_Lin_Sym_BMA", "Symmetric Lin BMA (re-impl.)"),
        ("B2_Phenomizer_Resnik_Asym", "Phenomizer Resnik (re-impl.)"),
        ("B5a_Phrank_Gene", "Phrank Gene-Level (re-impl.)"),
        ("B5b_Phrank_Disease", "Phrank Disease-Level (re-impl.)"),
        ("B6a_LIRICAL_Bayes_PosOnly", "LIRICAL-Style LR Pos (re-impl.)"),
        ("B6b_LIRICAL_Bayes_PosNeg", "LIRICAL-Style LR Pos+Neg (re-impl.)"),
    ]:
        dm = did_m[mk]
        pm = p37_m[mk]
        lines.append(
            f"| {ml} | +{dm['post24_gm_annot_only']:.2f} / {dm['post24_gm_vocab_only']:+.2f} | "
            f"{pm['pre23_gm_2022']:.2f} → {pm['pre23_gm_2026']:.2f} ({pm['pre23_delta_gm']:+.2f}) | "
            f"{pm['post24_p37_gm_2022']:.2f} → {pm['post24_p37_gm_2026']:.2f} ({pm['post24_p37_delta_gm']:+.2f}) | "
            f"{pm['paired37_did_gm_pp']:+.2f} ({pm['paired37_did_gm_ci95'][0]:+.2f} to {pm['paired37_did_gm_ci95'][1]:+.2f}) |"
        )

    bi = p0_data["back_ingestion_forensics"]
    cov = bi["direct_exact_term_coverage"]
    tg = bi["gene_direct_term_count_growth"]
    g24r = bi["g24_hybrid_bma_top5"]
    fold_24g = round(cov["post2024_24g_hpo2026"]["exact_100pct_rate_pct"] / max(0.01, cov["post2024_24g_hpo2022"]["exact_100pct_rate_pct"]))
    lines.extend([
        "",
        "**Direct Exact-Term Convergence Forensics (HPO v2022-12-15 → v2026-09-01; genes_to_phenotype.txt lacks citation-level PMID provenance):**",
        f"- Deduplicated ≤ 2022-12-20 cases on 37 paired genes (n = {cov['pre2023_37g_hpo2022']['n_cases']:,}): 100% exact-term coverage rose from {cov['pre2023_37g_hpo2022']['exact_100pct_rate_pct']:.2f}% ({cov['pre2023_37g_hpo2022']['exact_100pct_cases']:,}) to {cov['pre2023_37g_hpo2026']['exact_100pct_rate_pct']:.2f}% ({cov['pre2023_37g_hpo2026']['exact_100pct_cases']:,}); gene-macro direct hit {cov['pre2023_37g_hpo2022']['gm_direct_hit_pct']:.2f}% → {cov['pre2023_37g_hpo2026']['gm_direct_hit_pct']:.2f}%.",
        f"- Deduplicated 2024-01-01 to 2025-12-31 cases on 37 paired genes (n = {cov['post2024_37g_hpo2022']['n_cases']}): 100% exact-term coverage rose from {cov['post2024_37g_hpo2022']['exact_100pct_rate_pct']:.2f}% ({cov['post2024_37g_hpo2022']['exact_100pct_cases']}) to {cov['post2024_37g_hpo2026']['exact_100pct_rate_pct']:.2f}% ({cov['post2024_37g_hpo2026']['exact_100pct_cases']}); gene-macro direct hit {cov['post2024_37g_hpo2022']['gm_direct_hit_pct']:.2f}% → {cov['post2024_37g_hpo2026']['gm_direct_hit_pct']:.2f}%.",
        f"- Deduplicated 2024-01-01 to 2025-12-31 cases across the 24 common genes without eligible pre-2022-12-21 cases (n = {cov['post2024_24g_hpo2022']['n_cases']}): 100% exact-term coverage rose {fold_24g}-fold from {cov['post2024_24g_hpo2022']['exact_100pct_rate_pct']:.2f}% ({cov['post2024_24g_hpo2022']['exact_100pct_cases']}) to {cov['post2024_24g_hpo2026']['exact_100pct_rate_pct']:.2f}% ({cov['post2024_24g_hpo2026']['exact_100pct_cases']}); Hybrid BMA gene-macro Top-5 rose +{g24r['gm_delta_pp']:.2f} pp ({g24r['gm_2022_pct']:.2f}% → {g24r['gm_2026_pct']:.2f}%).",
        f"- Mean direct HPO terms per gene: {tg['other_4700_hpo_genes']['n_genes']:,} background HPO genes grew {tg['other_4700_hpo_genes']['ratio_2026_over_2022']:.2f}× ({tg['other_4700_hpo_genes']['mean_direct_terms_2022']:.2f} → {tg['other_4700_hpo_genes']['mean_direct_terms_2026']:.2f}), versus {tg['g37_pre23_and_post24']['ratio_2026_over_2022']:.2f}× for the 37 paired genes ({tg['g37_pre23_and_post24']['mean_direct_terms_2022']:.2f} → {tg['g37_pre23_and_post24']['mean_direct_terms_2026']:.2f}) and {tg['g24_post24_only_in_pstore']['ratio_2026_over_2022']:.2f}× for the 24 common genes without eligible pre-2022-12-21 cases ({tg['g24_post24_only_in_pstore']['mean_direct_terms_2022']:.2f} → {tg['g24_post24_only_in_pstore']['mean_direct_terms_2026']:.2f}).",
        "",
        "---",
        "",
        "## Supplementary Table S8. Three-Class VUS-Aware Logistic Comparators (Trained on All 3,817 Dev Variants Incl. 1,020 Reference VUS; 2,000-Replicate Cluster CIs) and Unified Exhaustive Integer Oracle Pareto Ceilings",
        "",
        "| Model Regime (20 Held-Out Genes, n = 4,850) | Def. AUROC (95% CI) | GM AUROC | Grouped Conc. (%, 95% CI) | Called Acc. (%) | Def. Discord. (n) | Ref. VUS → P/LP (n, %) | Ref. VUS → B/LB (n, %) | Ref. VUS Kept (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    c3v = p0_data["clingen_3class_vus_aware_comparators"]
    for mk, ml in [
        ("M3a_Multinomial3Class_Argmax", "3-Class Multinomial (Argmax)"),
        ("M3b_Multinomial3Class_SafeTuned", f"3-Class Multinomial (Dev-OOF Safe ≥98.5% acc: p_PLP≥{c3v['dev_tuned_safe_cutoffs']['p_plp_min']:.2f}, p_BLB≥{c3v['dev_tuned_safe_cutoffs']['p_blb_min']:.2f})"),
        ("M3c_Multinomial3Class_P90", "3-Class Multinomial (Tavtigian p≥0.90)"),
        ("M3d_Ordinal3Class_Argmax", "3-Class Proportional-Odds Ordinal (Argmax)"),
        ("M3e_Ordinal3Class_SafeTuned", f"3-Class Ordinal (Dev-OOF Safe ≥98.0% acc: p_PLP≥{c3v['dev_tuned_ordinal_safe_cutoffs']['p_plp_min']:.2f}, p_BLB≥{c3v['dev_tuned_ordinal_safe_cutoffs']['p_blb_min']:.2f})"),
    ]:
        r = c3v["models"][mk]
        lines.append(
            f"| {ml} | {r['auroc_definitive']:.4f} ({r['auroc_ci95'][0]:.4f}–{r['auroc_ci95'][1]:.4f}) | {r['gene_macro_auroc']:.4f} | "
            f"{r['strict_definitive_concordance_pct']:.2f} ({r['conc_ci95'][0]:.2f}–{r['conc_ci95'][1]:.2f}) | "
            f"{r['definitive_called_accuracy_pct']:.2f} | {r['definitive_discordant_n']} | "
            f"{r['ref_vus_overcalled_plp_n']:,} ({r['ref_vus_overcalled_plp_pct']:.2f}%) | "
            f"{r['ref_vus_called_blb_n']} ({r['ref_vus_called_blb_pct']:.2f}%) | {r['ref_vus_kept_vus_pct']:.2f}% |"
        )
    op = c3v["oracle_pareto_bounds_exact_integer"]
    lines.extend([
        "",
        "**Infeasible Exhaustive Held-Out Oracle Pareto Ceilings (Exact Integer Constraints Over All Unique Cutpoints + 1.01 Abstention Sentinel; P_PLP ≥ t_p Prioritized on Ties):**",
        f"- Binary 7-Feature LogReg (unified L2 = 0.002, n = 2,797 definitive dev + 5-fold OOF Platt; {op['Binary_LogReg']['n_unique_tp']:,}×{op['Binary_LogReg']['n_unique_tb']:,} unique cutpoints): at VUS→P/LP ≤ 144 and called acc ≥ 2,253/2,282 (98.73%), max grouped concordance = {op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}% ({op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_n']:,}/3,214; {op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_acmg']['discordant_n']} discordances); at ≥97.5% acc = {op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_975']['conc_pct']:.2f}% ({op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_975']['conc_n']:,}; {op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_975']['discordant_n']} discordances); min VUS→P/LP at ≥2,253 concordant & ≥98.73% acc = {op['Binary_LogReg']['min_vus_at_conc_ge_2253_acc_ge_acmg']['vus_plp_n']} ({op['Binary_LogReg']['min_vus_at_conc_ge_2253_acc_ge_acmg']['vus_plp_pct']:.2f}%).",
        f"- 3-Class Multinomial LogReg (L2 = 0.005, n = 3,817 dev incl. 1,020 VUS; {op['Multinomial_3Class']['n_unique_tp']:,}×{op['Multinomial_3Class']['n_unique_tb']:,} unique cutpoints): at VUS→P/LP ≤ 144 & ≥98.73% acc, max grouped concordance = {op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}% ({op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_n']:,}/3,214; {op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['discordant_n']} discordances); at ≥97.5% acc = {op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_975']['conc_pct']:.2f}% ({op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_975']['conc_n']:,}; {op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_975']['discordant_n']} discordances); ≥2,253 concordant at ≥98.73% acc is infeasible (0 cutpoint pairs; min VUS→P/LP at ≥97.5% acc = {op['Multinomial_3Class']['min_vus_at_conc_ge_2253_acc_ge_975']['vus_plp_n']} [{op['Multinomial_3Class']['min_vus_at_conc_ge_2253_acc_ge_975']['vus_plp_pct']:.2f}%]).",
        f"- 3-Class Proportional-Odds Ordinal LogReg (L2 = 0.005, n = 3,817 dev incl. 1,020 VUS; {op['Ordinal_3Class']['n_unique_tp']:,}×{op['Ordinal_3Class']['n_unique_tb']:,} unique cutpoints): at VUS→P/LP ≤ 144 & ≥98.73% acc, max grouped concordance = {op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}% ({op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_n']:,}/3,214; {op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['discordant_n']} discordances); at ≥97.5% acc = {op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_975']['conc_pct']:.2f}% ({op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_975']['conc_n']:,}; {op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_975']['discordant_n']} discordances); min VUS→P/LP at ≥2,253 concordant & ≥98.73% acc = {op['Ordinal_3Class']['min_vus_at_conc_ge_2253_acc_ge_acmg']['vus_plp_n']} ({op['Ordinal_3Class']['min_vus_at_conc_ge_2253_acc_ge_acmg']['vus_plp_pct']:.2f}%), or {op['Ordinal_3Class']['min_vus_at_conc_ge_2253_acc_ge_975']['vus_plp_n']} ({op['Ordinal_3Class']['min_vus_at_conc_ge_2253_acc_ge_975']['vus_plp_pct']:.2f}%) at ≥97.5% acc ({op['Ordinal_3Class']['min_vus_at_conc_ge_2253_acc_ge_975']['discordant_n']} discordances).",
        "- Reference ACMG-28 operating point: grouped definitive concordance 70.10% (2,253/3,214), called accuracy 98.73% (2,253/2,282; 29 discordances), VUS→P/LP 144/1,636 (8.80%).",
        "",
        "---",
        "",
        "## Supplementary Note S1. End-to-End Reproducibility Commands and Licensing",
        "",
        "All JSON metrics, tables, figures, manuscript verification gates, and SHA-256 manifests reproduce end-to-end from local public inputs (with zero disconnected post-processing steps) via:",
        "",
        "    export GALENOS_ROOT=/path/to/GALENOS",
        "    python3 run_p4_journal_benchmark.py --galenos-root \"$GALENOS_ROOT\"",
        "    python3 run_p4_v32_p0_controls.py --galenos-root \"$GALENOS_ROOT\"",
        "    python3 generate_p4_v3_figures.py --galenos-root \"$GALENOS_ROOT\"",
        "    python3 build_p4_v3_package.py --galenos-root \"$GALENOS_ROOT\"",
        "",
        "Code scripts are licensed under the MIT License; aggregate benchmark JSON outputs and documentation are licensed under CC BY 4.0.",
        "",
    ])
    return "\n".join(lines)


def build_cover_letter_md(data: dict[str, Any], p0_data: dict[str, Any]) -> str:
    nest = data["exact_set_nesting_2022_vs_2026"]
    da = data["deduplication_audit"]
    t22 = data["hpo_test_2024_2025_v2022_ncbi"]
    p37 = p0_data["paired37_did_with_ci"]["M1_GALENOS_v3_Hybrid_BMA"]
    bi = p0_data["back_ingestion_forensics"]
    cov24_22 = bi["direct_exact_term_coverage"]["post2024_24g_hpo2022"]["exact_100pct_rate_pct"]
    cov24_26 = bi["direct_exact_term_coverage"]["post2024_24g_hpo2026"]["exact_100pct_rate_pct"]
    op = p0_data["clingen_3class_vus_aware_comparators"]["oracle_pareto_bounds_exact_integer"]

    return f"""# Accompanying Submission & Methodological Technical Report Note (v3.5)

**Date:** December 22, 2026
**From:** Byung Chul (Alex) Lee, Independent Researcher, RISCON Labs, Busan, Republic of Korea (ORCID: 0009-0009-6157-1839; alex@risconlabs.com)
**Manuscript Title:** Decomposing Common-Gene Cross-Release Effects in Rare-Disease Phenotype Prioritization and Reference-VUS Classification Trade-Offs Across 40 ClinGen Genes
**Document Type:** Methodological Preprint / Technical Report (v3.5)

Dear Editors and Readers,

We present v3.5 of our methodological preprint and technical report, *"Decomposing Common-Gene Cross-Release Effects in Rare-Disease Phenotype Prioritization and Reference-VUS Classification Trade-Offs Across 40 ClinGen Genes."*

This deterministic investigation examines two separate public rare-disease reference benchmarks—GA4GH Phenopacket Store v0.1.27 (10,377 JSON cases) and a 40-gene ClinGen Variant Curation Expert Panel (VCEP) dataset (8,667 GRCh38 variants)—to evaluate how reference-resource construction and evaluation endpoint choice reshape apparent algorithmic performance:

1. **Order-Independent Temporal Deduplication and Common-Gene Net Cross-Release Effect Across 13 Re-Implemented Rankers:** Partitioning eligible phenopackets into four disjoint publication windows (pre-cutoff reference ≤ 2022-12-20; development 2022-12-21 to 2023-12-31; primary evaluation 2024-01-01 to 2025-12-31; post-2025 holdout > 2025-12-31) with canonical sorting and full prior-window signature filtering yielded n = {nest['exact_matched_n']:,} matched evaluation cases across 173 genes (zero cross-period signature overlap). Restricting strictly to the 61 Mendelian genes indexed in both HPO v2022-12-15 and HPO v2026-09-01 (n = {t22['n_indexed_cases']}) yielded a +53.31 to +65.07 percentage-point common-gene net cross-release effect in gene-macro Top-5 recall across all eight re-implemented semantic rankers. Vocabulary-fixed queries preserved 99.2% of Hybrid BMA's gain, paired pre-2022-12-21 difference-in-differences across 37 shared genes detected no difference between eras ({p37['paired37_did_gm_pp']:+.2f} pp, 95% CI {p37['paired37_did_gm_ci95'][0]:+.2f} to {p37['paired37_did_gm_ci95'][1]:+.2f}; n = {p0_data['pre2023_common61_n_cases']:,} pre-cutoff vs n = {p0_data['post2024_paired37_n_cases']} evaluation cases), and 100% exact-term coverage rose from {cov24_22:.2f}% to {cov24_26:.2f}% across the 24 common genes without eligible pre-2022-12-21 cases (with 1.96× direct annotation growth vs 1.17× across 4,737 background HPO genes). Across all {nest['exact_matched_n']:,} matched cases, total cross-release gain decomposed into +15.14 to +20.60 pp common-gene net cross-release effect and +45.64 to +56.50 pp absent-gene index expansion ({da['absent_in_2022_n_genes']} absent genes in 2022; {da['entered_v2026_n_genes']} entering v2026-09-01).
2. **Separating Binary and Three-Class VUS-Aware Statistical Comparators on Complete 3×5 ClinGen Matrices:** Across 20 held-out ClinGen genes (n = 4,850, including 1,636 reference VUS), we distinguished binary Platt-calibrated 7-feature logistic regression (L2 = 0.002, trained on the 2,797 definitive development variants) from three-class VUS-aware multinomial and proportional-odds ordinal 7-feature regressions (L2 = 0.005, trained on all 3,817 development variants including all 1,020 development reference VUS). Although binary and three-class argmax models reached 0.9759–0.9813 definitive AUROC (vs 0.9838 for ACMG-28), they classified 40.77%–62.53% of held-out reference VUS as P/LP (vs 8.80%, 144/1,636 for ACMG-28). Enforcing ≤10% development-OOF VUS-to-P/LP calls lowered grouped definitive concordance to 40.60% (multinomial, ≥98.5% OOF accuracy floor) and 49.13% (ordinal, ≥98.0% OOF accuracy floor) versus 70.10% (2,253/3,214) for ACMG-28; exhaustive post-hoc search across all 3,018 × 3,018 unique held-out cutpoints at ≤144 VUS→P/LP calls and ≥98.73% called accuracy capped grouped concordance at {op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}% (binary), {op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}% (multinomial), and {op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}% (ordinal).
3. **Bounded Local Feature Ablations and Exploratory Reference-Label DCA:** Removing local non-panel ClinVar codon lookups (PS1/PM5/PM1) left definitive AUROC unchanged (0.9849 vs 0.9838) while cutting reference-VUS P/LP calls by 31.9% (without removing shared ACMG/AMP framework, allele-frequency, or in-silico lineage), whereas removing in-silico predictors lowered AUROC by −0.0531 to 0.9308. Exploratory reference-label decision-curve analysis is scoped explicitly to the 3,214 definitive held-out variants (1,636 reference VUS excluded).
4. **Complete 3×5 Matrix and 37-Gene PVS1 Reference-Discordance Audit:** Across all 1,763 PVS1 activations in 37 LoF-eligible genes (8,150 variants; 93.87% ClinGen reference P/LP proportion among activations), 101 occurred on reference VUS and 7 on reference B/LB variants (4 called Likely Pathogenic: 2 held-out, 2 development)—activations discordant with ClinGen reference classifications, consistent with potential NMD escape or alternative transcript usage pending variant-specific transcript adjudication.

The package maintains concise reporting bounds (Structured Abstract ≤ 250 words; main text ≤ 4,000 words; 6 display items; 27 references including PhEval [2025]; Supplementary Appendix S1 with input SHA-256 digests; complete TRIPOD+AI checklist including Items 18c, 18d, and 19). All analysis scripts are released under the MIT License, and aggregate benchmark JSON archives and documentation are released under the CC BY 4.0 License at https://github.com/RISCON-Labs/galenos-public.

Sincerely,

Byung Chul (Alex) Lee
Independent Researcher, RISCON Labs
Busan, Republic of Korea
ORCID: 0009-0009-6157-1839
Email: alex@risconlabs.com
"""


def add_inline_formatted(p, text: str) -> None:
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.italic = True
        else:
            p.add_run(tok)


def md_to_docx(md_text: str, out_path: Path, fig_base_dir: Path | None = None, embed_figs: bool = False) -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s or s == "---":
            i += 1
            continue
        if s.startswith("# "):
            p = doc.add_heading(s[2:].strip(), level=0)
            p.runs[0].font.size = Pt(16)
            i += 1
        elif s.startswith("## "):
            doc.add_heading(s[3:].strip(), level=1)
            i += 1
        elif s.startswith("### "):
            doc.add_heading(s[4:].strip(), level=2)
            i += 1
        elif s.startswith("![") and "](" in s and s.endswith(")"):
            m = re.match(r"^!\[(.*?)\]\((.*?)\)$", s)
            if m:
                cap, rel = m.group(1), m.group(2)
                if embed_figs and fig_base_dir is not None:
                    fp = fig_base_dir / rel
                    if fp.exists():
                        p_img = doc.add_paragraph()
                        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        p_img.add_run().add_picture(str(fp), width=Inches(6.4))
                p_cap = doc.add_paragraph()
                r = p_cap.add_run(cap)
                r.italic = True
                r.font.size = Pt(9.5)
            i += 1
        elif s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            parsed = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                    continue
                parsed.append(cells)
            if parsed:
                t = doc.add_table(rows=len(parsed), cols=len(parsed[0]))
                t.style = "Table Grid"
                t.alignment = WD_TABLE_ALIGNMENT.CENTER
                for r_idx, row in enumerate(parsed):
                    for c_idx, val in enumerate(row):
                        cell = t.cell(r_idx, c_idx)
                        p = cell.paragraphs[0]
                        p.paragraph_format.space_before = Pt(2)
                        p.paragraph_format.space_after = Pt(2)
                        add_inline_formatted(p, val)
                        for run in p.runs:
                            run.font.size = Pt(8.5)
                            if r_idx == 0:
                                run.bold = True
                        if r_idx == 0:
                            tcPr = cell._tc.get_or_add_tcPr()
                            shd = OxmlElement("w:shd")
                            shd.set(qn("w:fill"), "E8EEF5")
                            tcPr.append(shd)
                doc.add_paragraph()
        elif s.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_inline_formatted(p, s[2:].strip())
            i += 1
        elif re.match(r"^\d+\.\s+", s):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.first_line_indent = Inches(-0.22)
            add_inline_formatted(p, s)
            i += 1
        elif ln.startswith("    "):
            p = doc.add_paragraph()
            r = p.add_run(s)
            r.font.name = "Courier New"
            r.font.size = Pt(9.0)
            i += 1
        else:
            p = doc.add_paragraph()
            add_inline_formatted(p, s)
            i += 1

    doc.save(str(out_path))


def inline_md_to_html(text: str) -> str:
    esc = html.escape(text)
    esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
    esc = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", esc)
    return esc


def find_chrome_binary() -> Path | None:
    env_bin = os.environ.get("CHROME_BIN")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin)
    for cand in CHROME_CANDIDATES:
        if cand.exists():
            return cand
    return None


def md_to_pdf_chrome(md_text: str, out_pdf: Path, fig_base_dir: Path, title: str) -> None:
    chrome_bin = find_chrome_binary()
    if chrome_bin is None:
        raise RuntimeError("Headless Chrome/Chromium binary not found; set CHROME_BIN to render PDFs.")

    parts: list[str] = []
    lines = md_text.splitlines()
    i = 0
    in_ul = False

    def close_ul():
        nonlocal in_ul
        if in_ul:
            parts.append("</ul>")
            in_ul = False

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s or s == "---":
            close_ul()
            if s == "---":
                parts.append("<hr/>")
            i += 1
            continue
        if s.startswith("# "):
            close_ul()
            parts.append(f"<h1>{inline_md_to_html(s[2:].strip())}</h1>")
            i += 1
        elif s.startswith("## "):
            close_ul()
            parts.append(f"<h2>{inline_md_to_html(s[3:].strip())}</h2>")
            i += 1
        elif s.startswith("### "):
            close_ul()
            parts.append(f"<h3>{inline_md_to_html(s[4:].strip())}</h3>")
            i += 1
        elif s.startswith("![") and "](" in s and s.endswith(")"):
            close_ul()
            m = re.match(r"^!\[(.*?)\]\((.*?)\)$", s)
            if m:
                cap, rel = m.group(1), m.group(2)
                fp_uri = (fig_base_dir / rel).resolve().as_uri()
                parts.append(
                    f'<figure><img src="{fp_uri}" alt="figure"/><figcaption>{inline_md_to_html(cap)}</figcaption></figure>'
                )
            i += 1
        elif s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            close_ul()
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            parsed = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                    continue
                parsed.append(cells)
            if parsed:
                t_html = ["<table><thead><tr>"]
                for hcell in parsed[0]:
                    t_html.append(f"<th>{inline_md_to_html(hcell)}</th>")
                t_html.append("</tr></thead><tbody>")
                for row in parsed[1:]:
                    t_html.append("<tr>" + "".join(f"<td>{inline_md_to_html(c)}</td>" for c in row) + "</tr>")
                t_html.append("</tbody></table>")
                parts.append("".join(t_html))
        elif s.startswith("- "):
            if not in_ul:
                parts.append("<ul>")
                in_ul = True
            parts.append(f"<li>{inline_md_to_html(s[2:].strip())}</li>")
            i += 1
        elif ln.startswith("    "):
            close_ul()
            parts.append(f"<pre>{html.escape(s)}</pre>")
            i += 1
        else:
            close_ul()
            cls = ' class="caption"' if (s.startswith("*Table ") or s.startswith("*Supplementary Table")) else ""
            parts.append(f"<p{cls}>{inline_md_to_html(s)}</p>")
            i += 1
    close_ul()

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
  @page {{ size: A4; margin: 18mm 17mm 19mm 17mm; }}
  body {{ font-family: "Georgia", "Times New Roman", serif; font-size: 9.8pt; line-height: 1.48; color: #1a1a1a; }}
  h1 {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 15.5pt; line-height: 1.25; color: #0f2942; margin: 0 0 10px 0; }}
  h2 {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 11.8pt; color: #0f2942; border-bottom: 1px solid #cbd5e1; padding-bottom: 3px; margin: 16px 0 7px 0; page-break-after: avoid; }}
  h3 {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 10.3pt; color: #1e3a5f; margin: 12px 0 5px 0; page-break-after: avoid; }}
  p {{ margin: 0 0 7px 0; text-align: justify; }}
  p.caption {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 8.3pt; color: #334155; text-align: left; margin-top: -3px; margin-bottom: 11px; }}
  ul {{ margin: 4px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 4px; }}
  hr {{ border: none; border-top: 1px solid #e2e8f0; margin: 10px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 9px 0 6px 0; font-family: "Helvetica Neue", Arial, sans-serif; font-size: 7.4pt; line-height: 1.28; page-break-inside: avoid; word-break: break-word; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 4px 5px; text-align: left; vertical-align: top; }}
  th {{ background: #eef4fa; color: #0f2942; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  figure {{ margin: 12px 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; }}
  figcaption {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 8.2pt; color: #334155; text-align: left; margin-top: 5px; line-height: 1.35; }}
  pre {{ font-family: "Menlo", monospace; font-size: 8.2pt; background: #f1f5f9; padding: 6px 8px; border-radius: 3px; }}
</style>
</head>
<body>
{''.join(parts)}
</body>
</html>"""

    tmp_html = out_pdf.with_suffix(".tmp.html")
    tmp_html.write_text(html_doc, encoding="utf-8")
    try:
        # Use .as_uri() so spaces in paths (e.g. '/Volumes/RISCON Labs/...') are percent-encoded as %20!
        subprocess.run(
            [
                str(chrome_bin),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                f"--print-to-pdf={out_pdf}",
                "--no-pdf-header-footer",
                tmp_html.resolve().as_uri(),
            ],
            check=True,
            capture_output=True,
        )
    finally:
        tmp_html.unlink(missing_ok=True)


def export_lzw_tiffs(fig_out_dir: Path) -> list[Path]:
    """Export 300-DPI LZW-compressed TIFF figures alongside PNGs when macOS `sips` is available."""
    sips_bin = shutil.which("sips")
    if not sips_bin:
        return []
    mapping = [
        ("fig1_temporal_ontology_leakage_benchmark.png", "Figure_1.tif"),
        ("fig2_clingen_comparators_and_ablations.png", "Figure_2.tif"),
        ("fig3_complete_3x5_vus_and_pvs1_forensics.png", "Figure_3.tif"),
    ]
    exported: list[Path] = []
    for src_name, tif_name in mapping:
        src_p = fig_out_dir / src_name
        dst_p = fig_out_dir / tif_name
        if src_p.exists():
            subprocess.run(
                [sips_bin, "-s", "format", "tiff", "-s", "formatOptions", "lzw", str(src_p), "--out", str(dst_p)],
                check=True,
                capture_output=True,
            )
            exported.append(dst_p)
    return exported


def build_tripod_checklist_v3() -> str:
    rows = [
        ("checklist", "item_ref", "topic", "manuscript_section", "verdict", "evidence_file", "note"),
        ("TRIPOD+AI", "Item 1", "Title: study design, population, and outcome", "Title", "MET", "manuscript_jmg_v3.md", "Identifies common-gene HPO cross-release effect decomposition and 40-gene ClinGen reference-VUS classification trade-offs across two public benchmarks"),
        ("TRIPOD+AI", "Item 2", "Structured abstract <=250 words", "Abstract", "MET", "manuscript_jmg_v3.md", "Structured Background/Methods/Results/Conclusion <=250 words with order-independent deduplicated counts (n=1,777, 61 common n=633, 112 absent / 108 entering v2026) and 3-class ClinGen results"),
        ("TRIPOD+AI", "Item 3a-b", "Healthcare context, intended purpose, users", "1. Introduction / 2.1", "MET", "manuscript_jmg_v3.md", "Cites PhEval (2025), Exomiser, Phrank, LIRICAL, HPO, GA4GH, ACMG/AMP, Tavtigian, ClinGen, and TRIPOD+AI; scoped strictly to two independent public reference benchmarks"),
        ("TRIPOD+AI", "Item 3c", "Sociodemographic health inequalities", "4.2 / 4.3", "PARTIAL", "manuscript_jmg_v3.md", "Discloses absence of non-European allele-frequency stress audit (KRGDB deferred)"),
        ("TRIPOD+AI", "Item 4", "Study objectives", "1. Introduction", "MET", "manuscript_jmg_v3.md", "Defines two-benchmark methodological study: common-gene net cross-release HPO decomposition and 3x5 ClinGen comparator/PVS1 reference-discordance audit"),
        ("TRIPOD+AI", "Item 5a-b", "Data sources, dates, and cryptographic input digests", "2.1 / Table S1", "MET", "p4_journal_benchmark_v3.json", "GA4GH Phenopacket Store v0.1.27 (10,377 JSONs), HPO v2022-12-15 & v2026-09-01, HGNC 2022-10-01, ClinGen 40-gene panel (8,667 variants), with exact SHA-256 digests in Table S1"),
        ("TRIPOD+AI", "Item 6a-c", "Eligibility, disjoint date windows, and order-independent deduplication", "2.1 / Table S1", "MET", "p4_journal_benchmark_v3.json", "Disjoint windows (<=2022-12-20 n=6,744; 2022-12-21..2023-12-31 n=1,003; 2024-01-01..2025-12-31 matched n=1,777, common61 n=633; >2025-12-31 n=66; 0 cross-period overlaps) and 20-dev/20-held-out ClinGen split"),
        ("TRIPOD+AI", "Item 7", "Data preparation and quality checks", "2.1", "MET", "p4_journal_benchmark_v3.json", "Unified 9-col/6-col HPO parser, NCBI Gene ID normalization rescuing 6 deduplicated MT-TV/TRNV cases, strict cross-release set nesting (1,777 vs 1,778)"),
        ("TRIPOD+AI", "Item 8a-c", "Outcome definition and incorporation bias", "2.1 / 2.3 / 4.2", "MET", "p4_journal_benchmark_v3.json", "Causal gene rank and ClinGen 3-class reference assertions; 8,667 evaluated keys excluded from codon catalogs; local codon ablation bounded vs shared ACMG/AF/in-silico lineage"),
        ("TRIPOD+AI", "Item 9a-c", "Predictors and re-implementation specifications", "2.2 / 2.3", "MET", "manuscript_jmg_v3.md", "13 closed-form Python rankers (documenting LIRICAL max-ancestor LR & 0.50 default frequency and Phenomizer raw Resnik), 28 ACMG criteria, and 7 variant covariates fully specified"),
        ("TRIPOD+AI", "Item 10", "Sample size justification", "2.1 / 4.2", "PARTIAL", "manuscript_jmg_v3.md", "Exhaustive eligible public reference corpora analyzed without prospective power calculation"),
        ("TRIPOD+AI", "Item 11", "Missing data handling", "2.1 / 2.2 / 2.3", "MET", "p4_journal_benchmark_v3.json", "Documented 1,777 vs 1,778 HPO term-resolution nesting, vocabulary-fixed filter (38/633 cases), 0.50 unannotated HPO frequency default, and missing-REVEL indicator"),
        ("TRIPOD+AI", "Item 12a-c", "Analytical methods, standardization scope, and OOF tuning", "2.2 / 2.3", "MET", "p4_v32_p0_controls.json", "20-dev/20-held-out ClinGen split; binary Platt (n=2,797 def dev, L2=0.002) vs 3-class (n=3,817 dev, L2=0.005); OOF safe accuracy floors (>=98.5% multinomial, >=98.0% ordinal); iterative held-out status disclosed"),
        ("TRIPOD+AI", "Item 12d-e", "Cluster heterogeneity, 2,000-rep CIs, calibration, and exploratory DCA", "2.2 / 2.3 / 3.1-3.2", "MET", "p4_journal_benchmark_v3.json", "Uniform 2,000-replicate gene-cluster bootstrap 95% CIs (seed 20261221) across HPO, paired-37 DiD, and all ClinGen models; Brier, O:E, slope, and exploratory definitive-only DCA (n=3,214; 1,636 VUS excluded)"),
        ("TRIPOD+AI", "Item 13-14", "Class imbalance and fairness", "2.3 / 4.2", "PARTIAL", "manuscript_jmg_v3.md", "Full 3-class prevalence and per-gene breakdowns reported; ancestry AF subgroup stress test deferred"),
        ("TRIPOD+AI", "Item 15-16", "Output pathways, thresholds, and oracle ceilings", "2.3 / 3.2 / Table 2 & S8", "MET", "p4_v32_p0_controls.json", "Table 2 footnote separates continuous AUROC, probability Brier/DCA, and discrete point/cutoff tier pathways; unified L2=0.002 binary & 3-class 3,018x3,018 exact integer oracle ceilings"),
        ("TRIPOD+AI", "Item 17", "Ethical approval", "5. Declarations", "MET", "manuscript_jmg_v3.md", "Exclusively open, de-identified public reference corpora with zero hospital records or human-subjects interaction; IRB review not required"),
        ("TRIPOD+AI", "Item 18a-b", "Funding, competing interests, and AI assistance disclosure", "5. Declarations", "MET", "manuscript_jmg_v3.md", "Zero external funding; RISCON Labs founder disclosure; explicit AI disclosure naming Anthropic Claude, OpenAI GPT, and Google Gemini roles under sole human verification with zero PHI egress"),
        ("TRIPOD+AI", "Item 18c", "Study protocol access and pre-registration status", "5. Declarations", "MET", "manuscript_jmg_v3.md", "Protocol was not externally pre-registered prior to analysis; versioned benchmark scripts and SHA-256 manifests archived at github.com/RISCON-Labs/galenos-public"),
        ("TRIPOD+AI", "Item 18d", "Study registration", "5. Declarations", "MET", "manuscript_jmg_v3.md", "Not a clinical trial or prospective human-subjects study; trial registration not applicable (N/A)"),
        ("TRIPOD+AI", "Item 18e-f", "Data and code availability with asset-specific licenses", "5. Declarations / Note S1", "MET", "manuscript_jmg_v3.md", "Portable scripts (--galenos-root / GALENOS_ROOT) under MIT License; aggregate JSON archives and documentation under CC BY 4.0"),
        ("TRIPOD+AI", "Item 19", "Patient and public involvement", "5. Declarations", "MET", "manuscript_jmg_v3.md", "No patients or members of the public were involved in this public-corpus dry-lab methodological benchmark study"),
        ("TRIPOD+AI", "Item 20-23", "Cohort flow, model performance, and discordance analysis", "3.1-3.3 / Tables 1-3 & S1-S8", "MET", "p4_v32_p0_controls.json", "Order-independent period accounting, complete 3x5 matrix incl. 1,636 ref VUS, 37-gene PVS1 audit (1,763 fires, 93.87% ref P/LP share, 101 ref VUS, 7 ref B/LB), and convergence forensics"),
        ("TRIPOD+AI", "Item 25-27", "Limitations, cautious interpretation, and benchmarking standards", "4.1-4.3", "MET", "manuscript_jmg_v3.md", "Eight explicit limitations (two separate benchmarks, closed-form re-implementations, missing HPO citation provenance, iterative held-out status, shared ACMG lineage, heuristic LoF filter, 7-feature linear scope, ascertainment skew)"),
        ("GA4GH_CLINGEN", "GA4GH-1", "Order-independent time-locked ontology and cross-release decomposition", "3.1 / Table 1 & S7", "MET", "p4_v32_p0_controls.json", "61-gene common-gene net cross-release effect (+53.31 to +65.07 pp), vocab-fixed (99.2%), paired-37 DiD (+1.89 pp, CI -9.35 to +13.54), 35-fold exact-term jump (2.48%->86.78% on 24 genes without pre-2022-12-21 cases)"),
        ("GA4GH_CLINGEN", "GA4GH-2", "40-gene PVS1 heuristic mechanism and reference-discordance audit", "3.3 / Table S6", "MET", "p4_journal_benchmark_v3.json", "0/40 LoF fires in 3 heuristic LoF-ineligible genes (+40 ablation); 1,763 PVS1* fires across 37 LoF-eligible genes (93.87% ref P/LP proportion, 101 ref VUS, 7 ref B/LB pending transcript adjudication)"),
        ("GA4GH_CLINGEN", "GA4GH-3", "Complete 3x5 matrix with binary and 3-class VUS-aware comparators", "3.2-3.3 / Table 2-3 & S8", "MET", "p4_v32_p0_controls.json", "All 1,636 held-out ref VUS persisted; binary (L2=0.002), 3-class multinomial, and 3-class ordinal (argmax, Dev-OOF safe, 3,018x3,018 exact integer oracle) compared vs ACMG-28"),
        ("GA4GH_CLINGEN", "GA4GH-4", "Multi-paradigm phenotype re-implementations and excluded terms", "3.1 / Table 1 & S4", "MET", "p4_journal_benchmark_v3.json", "13 closed-form rankers evaluated across 132,795 excluded annotations (-12.94 pp under 0.50 default frequency)"),
    ]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerows(rows)
    return buf.getvalue()


def audit_package(
    ms_text: str,
    sup_text: str,
    cl_text: str,
    data: dict[str, Any],
    p0_data: dict[str, Any],
) -> dict[str, Any]:
    """Exhaustive automated verification of word limits, citations, terminology, input SHA-256 digests,
    and EVERY headline metric, table cell, and 95% confidence interval across manuscript and supplement."""
    m_abs = re.search(r"## Abstract\n+(.*?)\n+---", ms_text, re.S)
    abs_txt = m_abs.group(1) if m_abs else ""
    abs_words = len(re.sub(r"\*\*", "", abs_txt).split())

    m_body = re.search(r"(## 1\. Introduction.*?)\n+## 5\. Declarations", ms_text, re.S)
    body_raw = m_body.group(1) if m_body else ""
    body_clean_lines = [
        ln for ln in body_raw.splitlines()
        if not ln.strip().startswith("|")
        and not ln.strip().startswith("![")
        and not ln.strip().startswith("*Table ")
        and not ln.strip().startswith("#")
    ]
    body_words = len(re.sub(r"\*\*", "", "\n".join(body_clean_lines)).split())

    m_refs = re.search(r"## References\n+(.*)", ms_text, re.S)
    ref_lines = [ln for ln in (m_refs.group(1).splitlines() if m_refs else []) if re.match(r"^\d+\.\s+", ln.strip())]
    n_refs = len(ref_lines)
    pre_refs = ms_text.split("## References")[0]
    cited_nums: set[int] = set()
    for grp in re.findall(r"\[([0-9,\-–\s]+)\]", pre_refs):
        for tok in grp.split(","):
            tok = tok.strip()
            if "–" in tok or "-" in tok:
                sep = "–" if "–" in tok else "-"
                a, b = tok.split(sep, 1)
                if a.strip().isdigit() and b.strip().isdigit():
                    cited_nums.update(range(int(a), int(b) + 1))
            elif tok.isdigit():
                cited_nums.add(int(tok))
    expected_refs = set(range(1, n_refs + 1))
    uncited = sorted(expected_refs - cited_nums)
    undefined = sorted(cited_nums - expected_refs)

    backtick_count = ms_text.count("`")
    combined_docs = {"manuscript": ms_text, "supplement": sup_text, "cover_letter": cl_text}
    jargon_hits: dict[str, int] = {}
    for doc_name, dtxt in combined_docs.items():
        for j in FORBIDDEN_JARGON:
            pat = (r"\b" + re.escape(j) + r"\b") if j.isalpha() else re.escape(j)
            flags = 0 if j == "S-2026" else re.I
            cnt = len(re.findall(pat, dtxt, flags=flags))
            if cnt > 0:
                jargon_hits[f"{doc_name}:{j}"] = cnt

    n_figs = len(re.findall(r"^!\[Figure ", ms_text, re.M))
    n_tables = len(re.findall(r"^\*Table \d+\.", ms_text, re.M))

    # Build exhaustive verbatim anchor list from canonical JSONs (including EVERY Table 1 & Table 2 row + ALL 95% CIs!)
    t22 = data["hpo_test_2024_2025_v2022_ncbi"]
    c61_22 = data["hpo_common61_v2022"]["methods"]
    leak = data["temporal_leakage_inflation_by_method"]
    bm = data["clingen_40gene_audit"]["blind_models"]
    pdeltas = {r["pair"]: r for r in data["clingen_40gene_audit"]["paired_auroc_deltas"]}
    did_h = p0_data["did_and_vocab_split"]["M1_GALENOS_v3_Hybrid_BMA"]
    p37_h = p0_data["paired37_did_with_ci"]["M1_GALENOS_v3_Hybrid_BMA"]
    bi = p0_data["back_ingestion_forensics"]
    m3 = p0_data["clingen_3class_vus_aware_comparators"]["models"]
    op = p0_data["clingen_3class_vus_aware_comparators"]["oracle_pareto_bounds_exact_integer"]

    ms_anchors: list[str] = [
        # Deduplicated cohort sizes
        f"n = {data['exact_set_nesting_2022_vs_2026']['exact_matched_n']:,}",
        f"n = {t22['n_indexed_cases']}",
        f"{data['deduplication_audit']['entered_v2026_n_genes']} entering v2026-09-01",
        f"n = {p0_data['pre2023_common61_n_cases']:,}",
        # Mechanistic controls & paired-37 DiD CI
        f"{did_h['post24_gm_2026_vocabfixed']:.2f}%",
        f"+{did_h['post24_gm_annot_only']:.2f} pp",
        f"{p37_h['paired37_did_gm_pp']:+.2f} pp",
        f"−{abs(p37_h['paired37_did_gm_ci95'][0]):.2f} to +{p37_h['paired37_did_gm_ci95'][1]:.2f}",
        f"{bi['direct_exact_term_coverage']['pre2023_37g_hpo2022']['exact_100pct_rate_pct']:.2f}%",
        f"{bi['direct_exact_term_coverage']['pre2023_37g_hpo2026']['exact_100pct_rate_pct']:.2f}%",
        f"{bi['direct_exact_term_coverage']['post2024_24g_hpo2022']['exact_100pct_rate_pct']:.2f}%",
        f"{bi['direct_exact_term_coverage']['post2024_24g_hpo2026']['exact_100pct_rate_pct']:.2f}%",
        f"+{bi['g24_hybrid_bma_top5']['gm_delta_pp']:.2f} pp",
        # Hybrid BMA v2022 common-gene 95% CI & paired comparator CIs
        f"{c61_22['M1_GALENOS_v3_Hybrid_BMA']['all_cases']['gene_macro_top5_ci95'][0]:.2f}%–{c61_22['M1_GALENOS_v3_Hybrid_BMA']['all_cases']['gene_macro_top5_ci95'][1]:.2f}%",
        # Post-2025 explicit positive-only range + Pos+Neg 81.82%
        "87.88%–90.91%",
        "81.82%",
        # Exact integer oracle ceilings (unified L2=0.002 binary + multinomial + ordinal)
        f"{op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}%",
        f"{op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_975']['conc_pct']:.2f}%",
        f"{op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}%",
        f"{op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}%",
        f"{op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_975']['conc_pct']:.2f}%",
        # Paired ClinGen AUROC delta CIs
        f"−{abs(pdeltas['C2b_7Feature_LogReg_Platt - C3_ACMG28_Full']['cluster_ci95'][0]):.4f} to +{pdeltas['C2b_7Feature_LogReg_Platt - C3_ACMG28_Full']['cluster_ci95'][1]:.4f}",
        f"−{abs(pdeltas['A1_NoClinVarCodons - C3_ACMG28_Full']['cluster_ci95'][0]):.4f} to +{pdeltas['A1_NoClinVarCodons - C3_ACMG28_Full']['cluster_ci95'][1]:.4f}",
        f"−{abs(pdeltas['A2_NoInSilico - C3_ACMG28_Full']['cluster_ci95'][0]):.4f} to −{abs(pdeltas['A2_NoInSilico - C3_ACMG28_Full']['cluster_ci95'][1]):.4f}",
        f"−{abs(pdeltas['A3_NoCodons_NoInSilico - C3_ACMG28_Full']['cluster_ci95'][0]):.4f} to −{abs(pdeltas['A3_NoCodons_NoInSilico - C3_ACMG28_Full']['cluster_ci95'][1]):.4f}",
        # DCA anchors
        f"{bm['C3_ACMG28_Full_BayesianPoints']['calibration_and_dca']['dca'][2]['nb_model']:.4f}",
        f"{bm['C2b_7Feature_LogReg_Platt_TavCutoffs']['calibration_and_dca']['dca'][2]['nb_model']:.4f}",
        f"{bm['C3_ACMG28_Full_BayesianPoints']['calibration_and_dca']['dca'][4]['nb_model']:.4f}",
        f"{bm['C2b_7Feature_LogReg_Platt_TavCutoffs']['calibration_and_dca']['dca'][4]['nb_model']:.4f}",
        # PhEval DOI
        "10.1186/s12859-025-06105-4",
    ]

    # Every single row of Table 1 (all 13 methods)
    for m_key, lk in leak.items():
        mrr22 = c61_22[m_key]["all_cases"]["gene_macro_mrr"]
        ms_anchors.extend([
            f"{lk['common61_gm_2022_pct']:.2f} → {lk['common61_gm_2026_pct']:.2f}",
            f"{lk['common61_cw_2022_pct']:.2f} → {lk['common61_cw_2026_pct']:.2f}",
            f"{mrr22:.4f}",
            f"{lk['all_top5_2022_pct']:.2f} → {lk['all_top5_2026_matched_pct']:.2f}",
        ])

    # Every single Table 2 model from p4_journal_benchmark_v3.json (exact AUROC + 95% CI, GM AUROC, Conc + 95% CI, CallAcc, VUS->PLP, VUS->BLB)
    table2_bench_keys = [
        "C3_ACMG28_Full_BayesianPoints",
        "C3_ACMG28_ExactTavtigianBenignLeMinus7",
        "C3_ACMG28_TavtigianPrior010",
        "C2b_7Feature_LogReg_Platt_TavCutoffs",
        "C2c_7Feature_LogReg_Platt_DevTunedCutoffs",
        "C1_REVEL_Pejaver_Only",
        "C0_gnomAD_AF_Only",
        "A1_ACMG_NoClinVarCodons",
        "A2_ACMG_NoInSilico",
        "A3_ACMG_NoCodons_NoInSilico",
        "A4_ACMG_NoGeneMechFilter",
    ]
    for mk in table2_bench_keys:
        r = bm[mk]
        ms_anchors.extend([
            f"{r['auroc']:.4f} ({r['auroc_gene_cluster_ci95'][0]:.4f}–{r['auroc_gene_cluster_ci95'][1]:.4f})",
            f"{r['gene_macro_auroc']:.4f}",
            f"{r['strict_definitive_concordance_pct']:.2f} ({r['strict_concordance_cluster_ci95'][0]:.2f}–{r['strict_concordance_cluster_ci95'][1]:.2f})",
            f"{r['definitive_called_accuracy_pct']:.2f}",
            f"{r['ref_vus_overcalled_plp_n']:,} ({r['ref_vus_overcalled_plp_pct']:.2f}%)",
            f"{r['ref_vus_called_blb_n']:,} ({r['ref_vus_called_blb_pct']:.2f}%)",
        ])

    # Every single Table 2 three-class model from p4_v32_p0_controls.json (exact AUROC + 95% CI, GM AUROC, Conc + 95% CI, CallAcc, VUS->PLP, VUS->BLB)
    for mk in [
        "M3a_Multinomial3Class_Argmax",
        "M3b_Multinomial3Class_SafeTuned",
        "M3d_Ordinal3Class_Argmax",
        "M3e_Ordinal3Class_SafeTuned",
    ]:
        r = m3[mk]
        ms_anchors.extend([
            f"{r['auroc_definitive']:.4f} ({r['auroc_ci95'][0]:.4f}–{r['auroc_ci95'][1]:.4f})",
            f"{r['gene_macro_auroc']:.4f}",
            f"{r['strict_definitive_concordance_pct']:.2f} ({r['conc_ci95'][0]:.2f}–{r['conc_ci95'][1]:.2f})",
            f"{r['definitive_called_accuracy_pct']:.2f}",
            f"{r['ref_vus_overcalled_plp_n']:,} ({r['ref_vus_overcalled_plp_pct']:.2f}%)",
            f"{r['ref_vus_called_blb_n']:,} ({r['ref_vus_called_blb_pct']:.2f}%)",
        ])

    missing_ms_anchors = sorted({a for a in ms_anchors if a not in ms_text})

    # Verify all 10 input SHA-256 digests and all 5 three-class CIs appear verbatim in Supplementary Appendix S1
    sup_anchors = [v["sha256"] for v in data["input_sha256_digests"].values()]
    for mk, r in m3.items():
        sup_anchors.append(f"{r['auroc_definitive']:.4f} ({r['auroc_ci95'][0]:.4f}–{r['auroc_ci95'][1]:.4f})")
        sup_anchors.append(f"{r['strict_definitive_concordance_pct']:.2f} ({r['conc_ci95'][0]:.2f}–{r['conc_ci95'][1]:.2f})")
    missing_sup_anchors = sorted({a for a in sup_anchors if a not in sup_text})

    return {
        "schema": "galenos-p4-v3.5-audit-report",
        "abstract_words": abs_words,
        "abstract_cap_250_pass": abs_words <= 250,
        "body_words_excl_tables": body_words,
        "body_cap_4000_pass": body_words <= 4000,
        "figures": n_figs,
        "tables": n_tables,
        "display_items_total": n_figs + n_tables,
        "display_cap_6_pass": (n_figs + n_tables) <= 6,
        "references": n_refs,
        "references_cap_50_pass": n_refs <= 50,
        "uncited_refs": uncited,
        "undefined_citations": undefined,
        "inline_backticks": backtick_count,
        "inline_backticks_zero_pass": backtick_count == 0,
        "internal_jargon_hits": jargon_hits,
        "internal_jargon_zero_pass": len(jargon_hits) == 0,
        "seoul_hits": ms_text.count("Seoul"),
        "busan_hits": ms_text.count("Busan"),
        "manuscript_json_anchors_checked": len(set(ms_anchors)),
        "missing_manuscript_json_anchors": missing_ms_anchors,
        "supplement_sha256_and_ci_anchors_checked": len(set(sup_anchors)),
        "missing_supplement_anchors": missing_sup_anchors,
        "all_gates_pass": (
            abs_words <= 250
            and body_words <= 4000
            and (n_figs + n_tables) <= 6
            and n_refs <= 50
            and not uncited
            and not undefined
            and backtick_count == 0
            and len(jargon_hits) == 0
            and ms_text.count("Seoul") == 0
            and len(missing_ms_anchors) == 0
            and len(missing_sup_anchors) == 0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and verify GALENOS P4 v3.5 publication package.")
    parser.add_argument("--galenos-root", type=str, default=None, help="Path to GALENOS root directory (or set GALENOS_ROOT).")
    args = parser.parse_args()

    galenos_root = Path(args.galenos_root or os.environ.get("GALENOS_ROOT", "/Volumes/RISCON Labs/GALENOS")).expanduser().resolve()
    src_dir = galenos_root / "rare19_v2" / "journal_upgrade_v3"
    out_dir = galenos_root / "docs" / "preprint" / "journal-submissions" / "jmg-pack04" / "v3_journal_ready"

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_out = out_dir / "figures"
    fig_out.mkdir(parents=True, exist_ok=True)

    data = json.loads((src_dir / "p4_journal_benchmark_v3.json").read_text(encoding="utf-8"))
    p0_data = json.loads((src_dir / "p4_v32_p0_controls.json").read_text(encoding="utf-8"))
    ms_md = (src_dir / "manuscript_v3_journal.md").read_text(encoding="utf-8")
    sup_md = build_supplement_md(data, p0_data)
    cl_md = build_cover_letter_md(data, p0_data)
    chk_csv = build_tripod_checklist_v3()

    for png in sorted((src_dir / "figures").glob("*.png")):
        shutil.copy2(png, fig_out / png.name)
    tiffs = export_lzw_tiffs(fig_out)

    shutil.copy2(src_dir / "p4_journal_benchmark_v3.json", out_dir / "p4_journal_benchmark_v3.json")
    shutil.copy2(src_dir / "p4_v32_p0_controls.json", out_dir / "p4_v32_p0_controls.json")

    (out_dir / "manuscript_jmg_v3.md").write_text(ms_md, encoding="utf-8")
    (out_dir / "supplementary_appendix_s1_v3.md").write_text(sup_md, encoding="utf-8")
    (out_dir / "cover_letter_jmg_v3.md").write_text(cl_md, encoding="utf-8")
    (out_dir / "checklist_tripod_ai_ga4gh_v3.csv").write_text(chk_csv, encoding="utf-8")

    md_to_docx(ms_md, out_dir / "manuscript_jmg_v3.docx", fig_base_dir=out_dir, embed_figs=False)
    md_to_docx(sup_md, out_dir / "supplementary_appendix_s1_v3.docx")
    md_to_docx(cl_md, out_dir / "cover_letter_jmg_v3.docx")

    md_to_pdf_chrome(ms_md, out_dir / "manuscript_v3_journal_ready.pdf", out_dir, "Decomposing Common-Gene Cross-Release Effects and Reference-VUS Trade-Offs")
    md_to_pdf_chrome(sup_md, out_dir / "supplementary_appendix_s1_v3.pdf", out_dir, "Supplementary Appendix S1")

    audit = audit_package(ms_md, sup_md, cl_md, data, p0_data)
    (out_dir / "AUDIT_REPORT_v3.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if not audit["all_gates_pass"]:
        print("=== AUDIT FAILED ===")
        print(json.dumps(audit, indent=2))
        raise SystemExit(1)

    manifest_lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.sha256":
            rel = p.relative_to(out_dir).as_posix()
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            manifest_lines.append(f"{h}  {rel}")
    (out_dir / "MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    print("=== P4 v3.5 AUDIT REPORT ===")
    print(json.dumps(audit, indent=2))
    print(f"MANIFEST entries: {len(manifest_lines)} (incl. {len(tiffs)} 300-DPI LZW TIFFs)")
    for p in sorted(out_dir.glob("*.pdf")) + sorted(out_dir.glob("*.docx")):
        print(f"  {p.name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
