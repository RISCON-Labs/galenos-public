#!/usr/bin/env python3
"""Build complete publication-grade P4 (RARE19) v3 package for medRxiv & JMG/EJHG/JAMIA.

Generates in `evidence/p4-rare19-v3/`:
  - manuscript_jmg_v3.md / .docx
  - manuscript_medrxiv_v3.pdf (typeset via headless Chrome with embedded 300-DPI figures)
  - supplementary_appendix_s1_v3.md / .docx / .pdf (Tables S1-S6 auto-populated from JSON)
  - cover_letter_jmg_v3.md / .docx
  - figures/ (3x 300-DPI PNG copies)
  - p4_journal_benchmark_v3.json (machine-readable evidence archive)
  - AUDIT_REPORT_v3.json (strict 20-gate quality & numerical consistency verifier)
  - MANIFEST.sha256
"""
from __future__ import annotations

import hashlib
import html
import json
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
from docx.shared import Inches, Pt, RGBColor

SRC_DIR = Path(__import__("os").environ.get("GALENOS_P4_OUT_DIR", str(Path(__file__).resolve().parents[1] / "evidence" / "p4-rare19-v3")))
OUT_DIR = Path(__import__("os").environ.get("GALENOS_P4_PKG_DIR", str(Path(__file__).resolve().parents[1] / "evidence" / "p4-rare19-v3")))
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

FORBIDDEN_JARGON = [
    "RARE19-F1", "VUS-HOLD", "fail-closed", "burned", "TESTIED",
    "Track G01", "S-2026", "NAS 1", "RISCON-PC", "humanAuditorSignature",
    "self-audit", "G1.1", "G1.2", "G1.3", "rare19_v2", "(Alex)", "Dr. Lee",
    "catastrophic", "chasm", "massive", "dramatic", "orthogonal",
    "back-ingestion", "proved", "strict five-tier",
    "curation overlap", "post-2022-curated", "inflated", "closely paralleling",
]


def build_supplement_md(data: dict[str, Any], p0_data: dict[str, Any]) -> str:
    s22 = data["hpo_snapshots"]["v2022_12_15"]
    s26 = data["hpo_snapshots"]["v2026_09_01"]
    nest = data["exact_set_nesting_2022_vs_2026"]
    t22 = data["hpo_test_2024_2025_v2022_ncbi"]
    a22 = data["hpo_after_2025_v2022_ncbi"]
    a26 = data["hpo_after_2025_v2026_ncbi"]
    cg = data["clingen_40gene_audit"]
    bm_full = cg["blind_models"]["C3_ACMG28_Full_BayesianPoints"]
    pvs1 = cg["all_37_lof_gene_pvs1_audit"]
    vf = cg["blind_ref_vus_overcall_forensics"]

    lines: list[str] = [
        "# Supplementary Appendix S1",
        "",
        "**Title:** Decomposing Within-Gene Ontology Annotation Convergence in Rare-Disease Phenotype Prioritization and Grouped Variant-Classification Trade-Offs Across 40 ClinGen Genes",
        "**Author:** Byung Chul Lee (ORCID: 0009-0009-6157-1839), Independent Researcher, RISCON Labs, Busan, Republic of Korea",
        "",
        "---",
        "",
        "## Supplementary Table S1. Public Corpus Inventory, Schema Versions, and Exact Set Nesting",
        "",
        "| Resource | Release / Snapshot | Key Dimensions | Notes |",
        "| :--- | :--- | :--- | :--- |",
        "| GA4GH Phenopacket Store | v0.1.27 | 11,079 zip entries; 10,377 JSON cases; 9,030 cases with 132,795 excluded HPO terms | Deduplicated by (gene, variant calls, positive HPO set) across 1,733 PMIDs |",
        f"| Human Phenotype Ontology (Frozen) | v2022-12-15 | {s22['activeTerms']:,} active terms; {s22['genes']:,} genes; {s22['diseases']:,} diseases; {s22['g2pRows']:,} rows ({s22['schemaCols']}-column format) | Primary leakage-free temporal benchmark snapshot |",
        f"| Human Phenotype Ontology (Contemporary) | v2026-09-01 | {s26['activeTerms']:,} active terms; {s26['genes']:,} genes; {s26['diseases']:,} diseases; {s26['g2pRows']:,} rows ({s26['schemaCols']}-column format) | Schema-corrected parser recovers all {s26['diseases']:,} disease profiles |",
        "| HGNC Gene Nomenclature | 2022-10-01 | Approved symbols + NCBI Gene IDs | NCBI ID normalization rescues 10 MT-TV (TRNV) cases in HPO v2022-12-15 |",
        f"| 2024–2025 Exact Cross-Release Matching | v2022 vs v2026 | n = {nest['n_2022']:,} (v2022) vs n = {nest['n_2026']:,} (v2026); exact matched n = {nest['exact_matched_n']:,} | Strict nesting verified (0 v2022-only; 1 v2026-only SMARCB1 case excluded from matched comparison) |",
        "| ClinGen VCEP 40-Gene Panel | GRCh38 | 8,667 variants: 20 dev genes (3,817 variants) / 20 held-out genes (4,850 variants: 1,890 P/LP, 1,324 B/LB, 1,636 reference VUS) | Zero gene overlap; all 8,667 evaluated keys excluded from codon/hotspot catalog |",
        "",
        "---",
        "",
        "## Supplementary Table S2. ClinGen 40-Gene Disjoint Partition and LoF Mechanism Classification",
        "",
        f"- **20 Development Genes (n = 3,817 variants):** {', '.join(cg['dev_genes'])}",
        f"- **20 Held-Out Genes (n = 4,850 variants):** {', '.join(cg['blind_genes'])}",
        f"- **3 Non-LoF / Gain-of-Function Genes ({cg['n_variants_in_3_non_lof_genes']} variants; PVS1 suppressed):** {', '.join(cg['gof_non_lof_genes'])}",
        f"- **37 LoF-Eligible Genes ({cg['n_variants_in_37_lof_genes']:,} variants)**",
        f"- **Development-Fitted Parameters:** REVEL tie-breaker scale = {cg['dev_tuned_revel_scale']:.5f} (unbounded dev opt = {cg['dev_tuned_revel_scale_unbounded']:.4f}); ACMG-28 Platt intercept = {cg['dev_platt_params']['intercept']:.4f}, slope = {cg['dev_platt_params']['slope']:.4f}; 7-Feature LogReg OOF Platt intercept = {cg['fair_logreg_platt_params']['intercept']:.4f}, slope = {cg['fair_logreg_platt_params']['slope']:.4f}; dev-tuned cutoffs p_low = {cg['fair_logreg_dev_tuned_cutoffs']['p_low']:.2f}, p_high = {cg['fair_logreg_dev_tuned_cutoffs']['p_high']:.2f}.",
        f"- **Held-Out Tie-Breaker Sensitivity (AUROC / AUPRC):** w=0.0 ({cg['tiebreaker_sensitivity_heldout']['w_0.0_points_only']['auroc']:.4f} / {cg['tiebreaker_sensitivity_heldout']['w_0.0_points_only']['auprc']:.4f}), w=1.0 ({cg['tiebreaker_sensitivity_heldout']['w_1.0']['auroc']:.4f} / {cg['tiebreaker_sensitivity_heldout']['w_1.0']['auprc']:.4f}), w=2.5 ({cg['tiebreaker_sensitivity_heldout']['w_2.5_capped']['auroc']:.4f} / {cg['tiebreaker_sensitivity_heldout']['w_2.5_capped']['auprc']:.4f}), unbounded w={cg['dev_tuned_revel_scale_unbounded']:.2f} ({[v for k, v in cg['tiebreaker_sensitivity_heldout'].items() if k.endswith('_unbounded')][0]['auroc']:.4f} / {[v for k, v in cg['tiebreaker_sensitivity_heldout'].items() if k.endswith('_unbounded')][0]['auprc']:.4f}).",
        "",
        "---",
        "",
        "## Supplementary Table S3. Post-2025 Prospective Consistency Check (n = 68 Cases, 9 Genes)",
        "",
        f"Cases published after 2025-12-31 (n = {a22['n_total_cases']}; {a22['n_indexed_cases']} indexed across {a22['n_unique_genes_indexed']} genes in HPO v2022-12-15 vs {a26['n_indexed_cases']} indexed across {a26['n_unique_genes_indexed']} genes in HPO v2026-09-01) reproduced the exact same ontology-leakage dynamic:",
        "",
        "| Method | Frozen 2022 All Top-5 (%) | Frozen 2022 Indexed Top-5 (%) | Contemporary 2026 All Top-5 (%) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for m_key, m_lbl in [
        ("M1_GALENOS_v3_Hybrid_BMA", "Hybrid Disease+Gene BMA"),
        ("B3_Resnik_Sym_BMA", "Symmetric Resnik BMA"),
        ("B2_Phenomizer_Resnik_Asym", "Phenomizer (Asym Resnik)"),
        ("B5a_Phrank_Gene", "Phrank (Gene-Level)"),
        ("B6a_LIRICAL_Bayes_PosOnly", "LIRICAL-Style LR (Pos Only)"),
        ("B6b_LIRICAL_Bayes_PosNeg", "LIRICAL-Style LR (Pos+Neg)"),
    ]:
        r22 = a22["methods"][m_key]
        r26 = a26["methods"][m_key]
        lines.append(f"| {m_lbl} | {r22['all_cases']['top5_pct']:.2f} | {r22['indexed_cases']['top5_pct']:.2f} | {r26['all_cases']['top5_pct']:.2f} |")

    lines.extend([
        "",
        "---",
        "",
        "## Supplementary Table S4. Paired Gene-Cluster Bootstrap Comparisons vs Hybrid Disease+Gene BMA (HPO v2022-12-15 Indexed, n = 701, 61 Genes)",
        "",
        "| Comparator / Ablation | Δ Case-Weighted Top-5 (pp, 95% CI) | Δ Gene-Macro Top-5 (pp, 95% CI) | Δ Gene-Macro MRR (95% CI) |",
        "| :--- | :---: | :---: | :---: |",
    ])
    paired = t22["paired_vs_best_indexed"]["vs_M1_GALENOS_v3"]["deltas"]
    nice_names = {
        "B3_Resnik_Sym_BMA": "Symmetric Resnik BMA",
        "B4_Lin_Sym_BMA": "Symmetric Lin BMA",
        "B2_Phenomizer_Resnik_Asym": "Phenomizer (Asym Resnik)",
        "B5a_Phrank_Gene": "Phrank (Gene-Level)",
        "B5b_Phrank_Disease": "Phrank (Disease-Level)",
        "B6a_LIRICAL_Bayes_PosOnly": "LIRICAL-Style LR (Pos Only)",
        "B6b_LIRICAL_Bayes_PosNeg": "LIRICAL-Style LR (Pos+Neg)",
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
        "| Gene | Def. n (P/LP, B/LB) | Ref. VUS n | AUROC | Strict 5-Tier Concordant (%) | Discordant Calls | Ref. VUS Overcalled P/LP | Ref. VUS Called B/LB |",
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
        "## Supplementary Table S6. Complete Audit of Benign/Likely Benign Variants Triggering PVS1 Across All 37 LoF Genes (8,150 Variants Out of 8,667 Total)",
        "",
        "All seven ClinGen B/LB variants across the 37 LoF-eligible genes that activated a PVS1 criterion without exon-level NMD/splicing filtering are enumerated below:",
        "",
        "| Split | Gene | Variant (GRCh38) | Consequence | PVS1 Strength | ACMG Points | Assigned Tier | gnomAD AF | ClinGen Truth |",
        "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in pvs1["blb_false_pvs1_cases"]:
        af_s = f"{row['af']:.2e}" if row["af"] else "0"
        sp_lbl = "held-out" if row["split"] == "blind" else row["split"]
        lines.append(
            f"| {sp_lbl} | {row['gene']} | {row['variant']} | {row['so']} | {row['criterion']} | {row['points']} | {row['final_class']} | {af_s} | {row['clingen_truth']} |"
        )

    lines.extend([
        "",
        "**Top Criteria Combinations Driving Held-Out Reference VUS Over-Calling as P/LP (n = 144):**",
        "",
    ])
    for combo, cnt in vf["overcalled_plp_top_criteria"][:8]:
        lines.append(f"- {combo}: {cnt} variants ({100.0 * cnt / 144.0:.1f}%)")

    lines.extend([
        "",
        "---",
        "",
        "## Supplementary Table S7. Mechanistic Convergence Controls: Vocabulary-Fixed Split, Paired 37-Gene Pre-2023 DiD, and Direct Exact-Term Coverage",
        "",
        f"Only {p0_data['test61_cases_with_post2022_hpo_terms']}/701 common-gene 2024–2025 cases contained any post-2022 HPO term ({p0_data['test61_total_post2022_hpo_terms']} terms total). Across the exact 37 common genes present in both eras (n = {p0_data['pre2023_common61_n_cases']:,} pre-2023 cases; n = {p0_data['post2024_paired37_n_cases']} 2024–2025 cases), every semantic ranker showed large recall gains on BOTH pre-2023 and 2024–2025 cases with paired 37-gene DiD 95% CIs spanning zero:",
        "",
        "| Method | 61g Vocab-Fixed Gain (Annot. / Vocab. +pp) | Pre-2023 37g GM Top-5 (22 → 26, +pp) | 2024–2025 Paired 37g GM Top-5 (22 → 26, +pp) | Paired 37g DiD (pp, 95% CI) |",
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
    lines.extend([
        "",
        "**Direct Exact-Term Convergence Forensics (HPO v2022-12-15 → v2026-09-01; genes_to_phenotype.txt lacks citation-level PMID provenance):**",
        f"- Pre-2023 cases on 37 paired genes (n = {cov['pre2023_37g_hpo2022']['n_cases']:,}): 100% exact-term coverage rose from {cov['pre2023_37g_hpo2022']['exact_100pct_rate_pct']:.2f}% ({cov['pre2023_37g_hpo2022']['exact_100pct_cases']:,}) to {cov['pre2023_37g_hpo2026']['exact_100pct_rate_pct']:.2f}% ({cov['pre2023_37g_hpo2026']['exact_100pct_cases']:,}); gene-macro direct hit {cov['pre2023_37g_hpo2022']['gm_direct_hit_pct']:.2f}% → {cov['pre2023_37g_hpo2026']['gm_direct_hit_pct']:.2f}%.",
        f"- 2024–2025 cases on 37 paired genes (n = {cov['post2024_37g_hpo2022']['n_cases']}): 100% exact-term coverage rose from {cov['post2024_37g_hpo2022']['exact_100pct_rate_pct']:.2f}% ({cov['post2024_37g_hpo2022']['exact_100pct_cases']}) to {cov['post2024_37g_hpo2026']['exact_100pct_rate_pct']:.2f}% ({cov['post2024_37g_hpo2026']['exact_100pct_cases']}); gene-macro direct hit {cov['post2024_37g_hpo2022']['gm_direct_hit_pct']:.2f}% → {cov['post2024_37g_hpo2026']['gm_direct_hit_pct']:.2f}%.",
        f"- 2024–2025 cases on 24 post-2022-phenopacketed common genes (n = {cov['post2024_24g_hpo2022']['n_cases']}): 100% exact-term coverage rose 40-fold from {cov['post2024_24g_hpo2022']['exact_100pct_rate_pct']:.2f}% ({cov['post2024_24g_hpo2022']['exact_100pct_cases']}) to {cov['post2024_24g_hpo2026']['exact_100pct_rate_pct']:.2f}% ({cov['post2024_24g_hpo2026']['exact_100pct_cases']}); Hybrid BMA gene-macro Top-5 jumped +{g24r['gm_delta_pp']:.2f} pp ({g24r['gm_2022_pct']:.2f}% → {g24r['gm_2026_pct']:.2f}%).",
        f"- Mean direct HPO terms per gene: {tg['other_4700_hpo_genes']['n_genes']:,} background HPO genes grew {tg['other_4700_hpo_genes']['ratio_2026_over_2022']:.2f}× ({tg['other_4700_hpo_genes']['mean_direct_terms_2022']:.2f} → {tg['other_4700_hpo_genes']['mean_direct_terms_2026']:.2f}), versus {tg['g37_pre23_and_post24']['ratio_2026_over_2022']:.2f}× for the 37 paired genes ({tg['g37_pre23_and_post24']['mean_direct_terms_2022']:.2f} → {tg['g37_pre23_and_post24']['mean_direct_terms_2026']:.2f}) and {tg['g24_post24_only_in_pstore']['ratio_2026_over_2022']:.2f}× for the 24 post-2022-phenopacketed common genes ({tg['g24_post24_only_in_pstore']['mean_direct_terms_2022']:.2f} → {tg['g24_post24_only_in_pstore']['mean_direct_terms_2026']:.2f}).",
        "",
        "---",
        "",
        "## Supplementary Table S8. Three-Class VUS-Aware Logistic Comparators (Trained on All 3,817 Dev Variants Incl. 1,020 VUS) and Exhaustive Integer Oracle Pareto Ceilings",
        "",
        "| Model Regime (20 Held-Out Genes, n = 4,850) | Def. AUROC (95% CI) | GM AUROC | Grouped Conc. (%, 95% CI) | Called Acc. (%) | Def. Discord. (n) | Ref. VUS → P/LP (n, %) | Ref. VUS → B/LB (n, %) | Ref. VUS Kept (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    c3v = p0_data["clingen_3class_vus_aware_comparators"]
    for mk, ml in [
        ("M3a_Multinomial3Class_Argmax", "3-Class Multinomial (Argmax)"),
        ("M3b_Multinomial3Class_SafeTuned", f"3-Class Multinomial (Dev-OOF Safe: p_PLP≥{c3v['dev_tuned_safe_cutoffs']['p_plp_min']:.2f}, p_BLB≥{c3v['dev_tuned_safe_cutoffs']['p_blb_min']:.2f})"),
        ("M3c_Multinomial3Class_P90", "3-Class Multinomial (Tavtigian p≥0.90)"),
        ("M3d_Ordinal3Class_Argmax", "3-Class Proportional-Odds Ordinal (Argmax)"),
        ("M3e_Ordinal3Class_SafeTuned", f"3-Class Ordinal (Dev-OOF Safe: p_PLP≥{c3v['dev_tuned_ordinal_safe_cutoffs']['p_plp_min']:.2f}, p_BLB≥{c3v['dev_tuned_ordinal_safe_cutoffs']['p_blb_min']:.2f})"),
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
        "**Infeasible Exhaustive Held-Out Oracle Pareto Ceilings (Exact Integer Constraints Over All Unique Cutpoints; P_PLP ≥ t_p Prioritized on Ties):**",
        f"- Binary 7-Feature LogReg ({op['Binary_LogReg']['n_unique_tp']}×{op['Binary_LogReg']['n_unique_tb']} unique cutpoints): at VUS→P/LP ≤ 144 and called acc ≥ 2,253/2,282 (98.73%), max grouped concordance = {op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}% ({op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_n']:,}/3,214; {op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_acmg']['discordant_n']} discordances); at ≥97.5% acc = {op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_975']['conc_pct']:.2f}% ({op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_975']['conc_n']:,}; {op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_975']['discordant_n']} discordances); min VUS→P/LP at ≥2,253 concordant & ≥98.73% acc = {op['Binary_LogReg']['min_vus_at_conc_ge_2253_acc_ge_acmg']['vus_plp_n']} ({op['Binary_LogReg']['min_vus_at_conc_ge_2253_acc_ge_acmg']['vus_plp_pct']:.2f}%).",
        f"- 3-Class Multinomial LogReg ({op['Multinomial_3Class']['n_unique_tp']}×{op['Multinomial_3Class']['n_unique_tb']} unique cutpoints): at VUS→P/LP ≤ 144 & ≥98.73% acc, max grouped concordance = {op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}% ({op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_n']:,}/3,214; {op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['discordant_n']} discordances); at ≥97.5% acc = {op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_975']['conc_pct']:.2f}% ({op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_975']['conc_n']:,}; {op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_975']['discordant_n']} discordances); ≥2,253 concordant at ≥98.73% acc is infeasible (0 cutpoint pairs; min VUS→P/LP at ≥97.5% acc = {op['Multinomial_3Class']['min_vus_at_conc_ge_2253_acc_ge_975']['vus_plp_n']} [{op['Multinomial_3Class']['min_vus_at_conc_ge_2253_acc_ge_975']['vus_plp_pct']:.2f}%]).",
        f"- 3-Class Proportional-Odds Ordinal LogReg ({op['Ordinal_3Class']['n_unique_tp']}×{op['Ordinal_3Class']['n_unique_tb']} unique cutpoints): at VUS→P/LP ≤ 144 & ≥98.73% acc, max grouped concordance = {op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}% ({op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_n']:,}/3,214; {op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['discordant_n']} discordances); at ≥97.5% acc = {op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_975']['conc_pct']:.2f}% ({op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_975']['conc_n']:,}; {op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_975']['discordant_n']} discordances); min VUS→P/LP at ≥2,253 concordant & ≥98.73% acc = {op['Ordinal_3Class']['min_vus_at_conc_ge_2253_acc_ge_acmg']['vus_plp_n']} ({op['Ordinal_3Class']['min_vus_at_conc_ge_2253_acc_ge_acmg']['vus_plp_pct']:.2f}%), or {op['Ordinal_3Class']['min_vus_at_conc_ge_2253_acc_ge_975']['vus_plp_n']} ({op['Ordinal_3Class']['min_vus_at_conc_ge_2253_acc_ge_975']['vus_plp_pct']:.2f}%) at ≥97.5% acc ({op['Ordinal_3Class']['min_vus_at_conc_ge_2253_acc_ge_975']['discordant_n']} discordances).",
        f"- Reference ACMG-28 operating point: grouped definitive concordance 70.10% (2,253/3,214), called accuracy 98.73% (2,253/2,282; 29 discordances), VUS→P/LP 144/1,636 (8.80%).",
        "",
        "---",
        "",
        "## Supplementary Note S1. Reproducibility Commands",
        "",
        "All tables, figures, and JSON metrics in this manuscript reproduce deterministically from public local inputs via:",
        "",
        "    python3 scripts/run_p4_journal_benchmark.py",
        "    python3 scripts/run_p4_v32_p0_controls.py",
        "    python3 scripts/generate_p4_v3_figures.py",
        "    python3 scripts/build_p4_v3_package.py",
        "",
    ])
    return "\n".join(lines)


def build_cover_letter_md() -> str:
    return """# Cover Letter — Journal of Medical Genetics

**Date:** December 21, 2026
**To:** Editorial Office, *Journal of Medical Genetics*
**From:** Byung Chul Lee, Independent Researcher, RISCON Labs, Busan, Republic of Korea (ORCID: 0009-0009-6157-1839; alex@risconlabs.com)
**Manuscript Title:** Decomposing Within-Gene Ontology Annotation Convergence in Rare-Disease Phenotype Prioritization and Grouped Variant-Classification Trade-Offs Across 40 ClinGen Genes

Dear Editor,

Please consider our substantially revised Original Research Article, *"Decomposing Within-Gene Ontology Annotation Convergence in Rare-Disease Phenotype Prioritization and Grouped Variant-Classification Trade-Offs Across 40 ClinGen Genes,"* for publication in *Journal of Medical Genetics* under the traditional subscription publication track (no Open Access fee waiver requested).

Clinical rare-disease genomics benchmarks face two widespread evaluation biases: (1) scoring patient phenopackets against contemporary Human Phenotype Ontology (HPO) releases exhibits severe within-gene annotation convergence—even within already-indexed genes—and obscures gene-cohort skew, and (2) definitive-only variant metrics (binary AUROC and two-class concordance) conceal a steep grouped-concordance-versus-VUS-restraint Pareto trade-off and exon-level PVS1 misclassifications.

Our deterministic study on open public biomedical corpora (10,377 GA4GH Phenopacket Store cases and 8,667 ClinGen VCEP variants across 40 gene-disjoint genes) provides four core contributions:

1. **Within-Gene Ontology Annotation Convergence Across 13 Rankers:** Restricting strictly to the 61 Mendelian genes already indexed in both HPO v2022-12-15 and HPO v2026-09-01 (n = 701), every re-implemented semantic paradigm—Phenomizer, symmetric Resnik and Lin BMA, Phrank, LIRICAL-style likelihood ratios, and hybrid disease–gene BMA—gained +53.03 to +65.04 percentage points in gene-macro Top-5 recall under HPO v2026-09-01. Vocabulary-fixed controls (99.2% persistence under 2022-only HPO query terms), paired pre-2023 difference-in-differences across 37 common genes (+2.38 pp, 95% CI −9.27 to +14.14; no detectable difference), and 40-fold exact-term coverage increases (2.18% to 87.38% on 24 post-2022-phenopacketed common genes, with 1.96× annotation growth vs 1.17× across 4,737 background HPO genes) quantify pervasive cross-release annotation convergence across both historical and recent publications. We also report additive matched-cohort decomposition (+16.49 to +20.70 pp common-gene release effect vs +43.97 to +54.49 pp index expansion), the tenfold LMNA cohort-skew artifact (16.41% case-weighted vs 1.64% gene-macro), and a −12.65 pp penalty from uncalibrated excluded HPO terms.
2. **Binary and Three-Class VUS-Aware Statistical Comparators Reveal a Pareto Trade-Off:** On 20 held-out ClinGen genes (n = 4,850, including 1,636 reference VUS), binary Platt-calibrated and three-class argmax (multinomial and ordinal) 7-feature logistic regressions trained on all 3,817 development variants including all 1,020 development VUS achieved comparable definitive AUROC to ACMG-28 (0.9759–0.9813 vs 0.9838) yet called 40.77%–62.53% of held-out reference VUS P/LP versus 8.80% (144/1,636) for ACMG-28. Constraining three-class models via development OOF to ≤10% VUS calls lowered grouped definitive concordance to 40.60% (multinomial) and 49.13% (ordinal) versus 70.10% (2,253/3,214) for ACMG-28; an exhaustive search over all unique held-out probability cutpoints under exact integer constraints matching ACMG-28 (≤144 VUS calls, ≥98.73% called accuracy) capped grouped concordance at 51.40% (binary), 48.85% (multinomial), and 56.57% (ordinal).
3. **Mechanistic Circularity Ablations and Sensitivity Checks:** Removing ClinVar codon lookups (PS1/PM5/PM1) left AUROC unchanged (0.9849 vs 0.9838) while cutting VUS over-calling by 31.9%, whereas removing in-silico predictors (REVEL/SpliceAI/CADD) dropped AUROC by −0.0531 to 0.9308 and strict concordance to 37.34%. Exact Tavtigian Benign ≤ −7 and tie-breaker sensitivity checks confirmed robustness.
4. **Complete 3×5 Tier Matrix and 37-Gene PVS1 Forensic Audit:** Auditing all 1,763 PVS1 activations across 37 LoF-eligible genes (8,150 variants; PPV 93.87%) identified 101 VUS and 7 benign/likely benign triggers (4 miscalled Likely Pathogenic: 2 held-out, 2 development), underscoring the need for transcript-aware exon-level PVS1 decision trees and VCEP gene caps.

This manuscript complies with *Journal of Medical Genetics* Original Research limits (Structured Abstract ≤ 250 words; main text within 4,000 words; 6 total display items comprising 3 figures and 3 tables; 26 verified references; Supplementary Appendix S1; TRIPOD+AI checklist). The study uses exclusively public, de-identified reference corpora, is original and not under consideration elsewhere, and all scripts and benchmark archives are released under the MIT License at https://github.com/RISCON-Labs/galenos-public.

Thank you for your consideration.

Sincerely,

Byung Chul Lee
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


def md_to_pdf_chrome(md_text: str, out_pdf: Path, fig_base_dir: Path, title: str) -> None:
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
                fp = (fig_base_dir / rel).resolve()
                parts.append(
                    f'<figure><img src="file://{fp}" alt="figure"/><figcaption>{inline_md_to_html(cap)}</figcaption></figure>'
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
  table {{ width: 100%; border-collapse: collapse; margin: 9px 0 6px 0; font-family: "Helvetica Neue", Arial, sans-serif; font-size: 7.7pt; line-height: 1.3; page-break-inside: avoid; }}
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
        subprocess.run(
            [
                str(CHROME_BIN),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                f"--print-to-pdf={out_pdf}",
                "--no-pdf-header-footer",
                f"file://{tmp_html.resolve()}",
            ],
            check=True,
            capture_output=True,
        )
    finally:
        tmp_html.unlink(missing_ok=True)


def build_tripod_checklist_v3() -> str:
    rows = [
        ("checklist", "item_ref", "topic", "manuscript_section", "verdict", "evidence_file", "note"),
        ("TRIPOD+AI", "Item 1", "Title: study design, population, and outcome", "Title", "MET", "manuscript_jmg_v3.md", "Identifies within-gene HPO annotation convergence decomposition and 40-gene ClinGen grouped variant-classification trade-offs"),
        ("TRIPOD+AI", "Item 2", "Structured abstract <=250 words", "Abstract", "MET", "manuscript_jmg_v3.md", "Structured Background/Methods/Results/Conclusion <=250 words with exact 61-gene, paired-37 DiD, and 3-class VUS counts"),
        ("TRIPOD+AI", "Item 3a-b", "Healthcare context, intended purpose, users", "1. Introduction / 2.1", "MET", "manuscript_jmg_v3.md", "Cites Exomiser/Phrank/LIRICAL/HPO/GA4GH/ACMG/Tavtigian/ClinGen/TRIPOD+AI; scoped strictly to public computational benchmarking"),
        ("TRIPOD+AI", "Item 3c", "Sociodemographic health inequalities", "4.2 / 4.3", "PARTIAL", "manuscript_jmg_v3.md", "Discloses absence of non-European allele-frequency stress audit (KRGDB deferred)"),
        ("TRIPOD+AI", "Item 4", "Study objectives", "1. Introduction", "MET", "manuscript_jmg_v3.md", "Defines two-axis deterministic audit: within-index ontology back-ingestion and 3x5 ClinGen comparator/PVS1 forensics"),
        ("TRIPOD+AI", "Item 5a-b", "Data sources and dates", "2.1 / Table S1", "MET", "p4_journal_benchmark_v3.json", "GA4GH Phenopacket Store v0.1.27 (10,377 JSONs), HPO v2022-12-15 & v2026-09-01, HGNC 2022-10-01, ClinGen 40-gene panel (8,667 variants)"),
        ("TRIPOD+AI", "Item 6a-c", "Eligibility and setting", "2.1 / 4.2", "MET", "p4_journal_benchmark_v3.json", "Single-PMID solved HPO-resolvable cases (exact matched n=1,874; 61 common genes n=701; pre-2023 n=1,600) and 20-dev/20-held-out ClinGen split"),
        ("TRIPOD+AI", "Item 7", "Data preparation and quality checks", "2.1", "MET", "p4_journal_benchmark_v3.json", "Unified 9-col/6-col HPO parser, NCBI Gene ID normalization rescuing 10 MT-TV/TRNV cases, exact cross-release set nesting"),
        ("TRIPOD+AI", "Item 8a-c", "Outcome definition and incorporation bias", "2.1 / 2.3 / 4.2", "MET", "p4_journal_benchmark_v3.json", "Causal gene rank and ClinGen 3-class reference assertions; 8,667 evaluated keys excluded from codon catalogs; incorporation bias quantified via ablations"),
        ("TRIPOD+AI", "Item 9a-c", "Predictors and definitions", "2.2 / 2.3", "MET", "manuscript_jmg_v3.md", "13 deterministic rankers, 28 ACMG criteria, and 7 public genomic features for binary/3-class comparators fully specified"),
        ("TRIPOD+AI", "Item 10", "Sample size justification", "2.1 / 4.2", "PARTIAL", "manuscript_jmg_v3.md", "Exhaustive public reference corpora used without prospective power calculation"),
        ("TRIPOD+AI", "Item 11", "Missing data handling", "2.1 / 2.3", "MET", "p4_journal_benchmark_v3.json", "Documented 1,874 vs 1,875 HPO term-resolution nesting, vocabulary-fixed filter (38/701 cases), and missing-REVEL indicator"),
        ("TRIPOD+AI", "Item 12a-c", "Analytical methods and partitioning", "2.1 / 2.2 / 2.3", "MET", "p4_v32_p0_controls.json", "Zero-overlap 20-dev/20-held-out ClinGen split, 5-fold gene-grouped OOF Platt & VUS-safe tuning, 2023-only dev HPO selection, iterative audit status disclosed"),
        ("TRIPOD+AI", "Item 12d-e", "Cluster heterogeneity, CIs, calibration, DCA", "2.2 / 2.3 / 3.1-3.2", "MET", "p4_journal_benchmark_v3.json", "2,000-rep gene-cluster bootstrap CIs (HPO), 1,000-rep gene-cluster paired CIs (ClinGen & paired-37 DiD), Brier, logistic slope, O:E, and DCA"),
        ("TRIPOD+AI", "Item 13-14", "Class imbalance and fairness", "2.3 / 4.2", "PARTIAL", "manuscript_jmg_v3.md", "Full 3-class prevalence and per-gene breakdowns reported; ancestry AF subgroup stress test deferred"),
        ("TRIPOD+AI", "Item 15-16", "Model outputs, thresholds, and dev vs eval comparison", "2.3 / 3.2 / Table S2 & S8", "MET", "p4_v32_p0_controls.json", "Tavtigian points (B<=-6 and exact <=-7 sensitivity), binary Platt cutoffs, 3-class argmax/OOF-safe/oracle Pareto thresholds"),
        ("TRIPOD+AI", "Item 17-18", "Ethics, funding, COI, data & code availability", "5. Declarations", "MET", "manuscript_jmg_v3.md", "Public de-identified data (no IRB required), zero external funding, MIT code at github.com/RISCON-Labs/galenos-public, ICMJE AI disclosure"),
        ("TRIPOD+AI", "Item 20-23", "Participant flow, model performance, failure analysis", "3.1-3.3 / Tables 1-3 & S1-S8", "MET", "p4_v32_p0_controls.json", "Complete matched counts, 3x5 matrix including 1,636 ref VUS, 37-gene PVS1 audit (1,763 fires, 7 B/LB), and convergence forensics"),
        ("TRIPOD+AI", "Item 25-27", "Limitations, cautious interpretation, clinical informatics implications", "4.1-4.3", "MET", "manuscript_jmg_v3.md", "Eight explicit limitations (re-implementations, missing HPO citation provenance, iterative held-out status, incorporation bias, SNV/indel scope, non-linear ML deferred)"),
        ("GA4GH_CLINGEN", "GA4GH-1", "Time-locked ontology and cross-release convergence audit", "3.1 / Table 1 & S7", "MET", "p4_v32_p0_controls.json", "61-gene within-index gain (+53.0 to +65.0 pp), vocab-fixed (99.2%), paired-37 DiD (+2.38 pp), 40-fold exact-term jump (2.18%->87.38%)"),
        ("GA4GH_CLINGEN", "GA4GH-2", "40-gene PVS1 mechanism and exon-level specificity audit", "3.3 / Table S6", "MET", "p4_journal_benchmark_v3.json", "0/40 LoF fires in 3 non-LoF genes (+40 ablation); 1,763 PVS1* fires across 37 LoF genes (PPV 93.87%, 101 VUS, 7 B/LB incl. 2 held-out + 2 dev LP)"),
        ("GA4GH_CLINGEN", "GA4GH-3", "Complete 3x5 matrix with 3-class VUS-aware comparators", "3.2-3.3 / Table 2-3 & S8", "MET", "p4_v32_p0_controls.json", "All 1,636 held-out ref VUS persisted; binary, 3-class multinomial, and 3-class ordinal (argmax, Dev-OOF safe, oracle Pareto) compared vs ACMG-28"),
        ("GA4GH_CLINGEN", "GA4GH-4", "Multi-paradigm phenotype comparators and negated terms", "3.1 / Table 1 & S4", "MET", "p4_journal_benchmark_v3.json", "13 rankers (re-implemented Phenomizer, Resnik/Lin BMA, Phrank, LIRICAL Pos & Pos+Neg across 132,795 excluded terms, Hybrid BMA, 3 ablations, 2 baselines)"),
    ]
    import csv, io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerows(rows)
    return buf.getvalue()


def audit_manuscript(md_text: str, data: dict[str, Any], p0_data: dict[str, Any]) -> dict[str, Any]:
    # Extract abstract (standard ScholarOne/Word whitespace word count)
    m_abs = re.search(r"## Abstract\n+(.*?)\n+---", md_text, re.S)
    abs_txt = m_abs.group(1) if m_abs else ""
    abs_words = len(re.sub(r"\*\*", "", abs_txt).split())

    # Extract main body (Introduction through Discussion, excluding tables and figure captions)
    m_body = re.search(r"(## 1\. Introduction.*?)\n+## 5\. Declarations", md_text, re.S)
    body_raw = m_body.group(1) if m_body else ""
    body_clean_lines = [
        ln for ln in body_raw.splitlines()
        if not ln.strip().startswith("|")
        and not ln.strip().startswith("![")
        and not ln.strip().startswith("*Table ")
        and not ln.strip().startswith("#")
    ]
    body_words = len(re.sub(r"\*\*", "", "\n".join(body_clean_lines)).split())

    # References check
    m_refs = re.search(r"## References\n+(.*)", md_text, re.S)
    ref_lines = [ln for ln in (m_refs.group(1).splitlines() if m_refs else []) if re.match(r"^\d+\.\s+", ln.strip())]
    n_refs = len(ref_lines)
    # Find all cited numbers in text before References
    pre_refs = md_text.split("## References")[0]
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

    backtick_count = md_text.count("`")
    jargon_hits = {}
    for j in FORBIDDEN_JARGON:
        pat = (r"\b" + re.escape(j) + r"\b") if j.isalpha() else re.escape(j)
        flags = 0 if j == "S-2026" else re.I
        cnt = len(re.findall(pat, md_text, flags=flags))
        if cnt > 0:
            jargon_hits[j] = cnt
    n_figs = len(re.findall(r"^!\[Figure ", md_text, re.M))
    n_tables = len(re.findall(r"^\*Table \d+\.", md_text, re.M))

    # Cross-check 35 key numerical anchors directly against BOTH JSON outputs
    s22 = data["hpo_test_2024_2025_v2022_ncbi"]["methods"]
    s26 = data["hpo_test_2024_2025_v2026_matched1874_ncbi"]["methods"]
    leak = data["temporal_leakage_inflation_by_method"]
    bm = data["clingen_40gene_audit"]["blind_models"]
    did_h = p0_data["did_and_vocab_split"]["M1_GALENOS_v3_Hybrid_BMA"]
    p37_h = p0_data["paired37_did_with_ci"]["M1_GALENOS_v3_Hybrid_BMA"]
    bi = p0_data["back_ingestion_forensics"]
    m3 = p0_data["clingen_3class_vus_aware_comparators"]["models"]
    op = p0_data["clingen_3class_vus_aware_comparators"]["oracle_pareto_bounds_exact_integer"]
    anchors = [
        f"{s22['M1_GALENOS_v3_Hybrid_BMA']['all_cases']['top5_pct']:.2f}",
        f"{leak['M1_GALENOS_v3_Hybrid_BMA']['common61_gm_2022_pct']:.2f}",
        f"{leak['M1_GALENOS_v3_Hybrid_BMA']['common61_gm_2026_pct']:.2f}",
        f"{leak['M1_GALENOS_v3_Hybrid_BMA']['common61_gm_growth_pp']:.2f}",
        f"{s26['M1_GALENOS_v3_Hybrid_BMA']['all_cases']['top5_pct']:.2f}",
        f"{s22['B0_Annotation_Breadth_Prior']['indexed_cases']['top5_pct']:.2f}",
        f"{s22['B0_Annotation_Breadth_Prior']['indexed_cases']['gene_macro_top5_pct']:.2f}",
        f"{s26['B6b_LIRICAL_Bayes_PosNeg']['all_cases']['top5_pct']:.2f}",
        f"{did_h['post24_gm_2026_vocabfixed']:.2f}",
        f"{did_h['post24_gm_annot_only']:.2f}",
        f"{p37_h['paired37_did_gm_pp']:.2f}",
        f"{bi['direct_exact_term_coverage']['pre2023_37g_hpo2022']['exact_100pct_rate_pct']:.2f}",
        f"{bi['direct_exact_term_coverage']['pre2023_37g_hpo2026']['exact_100pct_rate_pct']:.2f}",
        f"{bi['direct_exact_term_coverage']['post2024_24g_hpo2022']['exact_100pct_rate_pct']:.2f}",
        f"{bi['direct_exact_term_coverage']['post2024_24g_hpo2026']['exact_100pct_rate_pct']:.2f}",
        f"{bi['g24_hybrid_bma_top5']['gm_delta_pp']:.2f}",
        f"{bm['C3_ACMG28_Full_BayesianPoints']['auroc']:.4f}",
        f"{bm['C2b_7Feature_LogReg_Platt_TavCutoffs']['auroc']:.4f}",
        f"{bm['C2b_7Feature_LogReg_Platt_TavCutoffs']['gene_macro_auroc']:.4f}",
        f"{bm['C3_ACMG28_Full_BayesianPoints']['strict_definitive_concordance_pct']:.2f}",
        f"{bm['C2b_7Feature_LogReg_Platt_TavCutoffs']['strict_definitive_concordance_pct']:.2f}",
        f"{bm['C2c_7Feature_LogReg_Platt_DevTunedCutoffs']['strict_definitive_concordance_pct']:.2f}",
        f"{bm['C3_ACMG28_Full_BayesianPoints']['ref_vus_overcalled_plp_pct']:.2f}",
        f"{bm['C2b_7Feature_LogReg_Platt_TavCutoffs']['ref_vus_overcalled_plp_pct']:.2f}",
        f"{bm['C2c_7Feature_LogReg_Platt_DevTunedCutoffs']['ref_vus_overcalled_plp_pct']:.2f}",
        f"{m3['M3a_Multinomial3Class_Argmax']['strict_definitive_concordance_pct']:.2f}",
        f"{m3['M3a_Multinomial3Class_Argmax']['ref_vus_overcalled_plp_pct']:.2f}",
        f"{m3['M3b_Multinomial3Class_SafeTuned']['strict_definitive_concordance_pct']:.2f}",
        f"{m3['M3d_Ordinal3Class_Argmax']['ref_vus_overcalled_plp_pct']:.2f}",
        f"{m3['M3e_Ordinal3Class_SafeTuned']['strict_definitive_concordance_pct']:.2f}",
        f"{op['Binary_LogReg']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}",
        f"{op['Multinomial_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}",
        f"{op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_acmg']['conc_pct']:.2f}",
        f"{op['Ordinal_3Class']['max_conc_at_vus_le_144_acc_ge_975']['conc_pct']:.2f}",
        f"{bm['A1_ACMG_NoClinVarCodons']['auroc']:.4f}",
        f"{bm['A2_ACMG_NoInSilico']['auroc']:.4f}",
        f"{bm['C3_ACMG28_Full_BayesianPoints']['calibration_and_dca']['dca'][2]['nb_model']:.4f}",
        f"{bm['C2b_7Feature_LogReg_Platt_TavCutoffs']['calibration_and_dca']['dca'][2]['nb_model']:.4f}",
        f"{bm['C3_ACMG28_Full_BayesianPoints']['calibration_and_dca']['dca'][4]['nb_model']:.4f}",
        f"{bm['C2b_7Feature_LogReg_Platt_TavCutoffs']['calibration_and_dca']['dca'][4]['nb_model']:.4f}",
    ]
    missing_anchors = [a for a in anchors if a not in md_text]

    return {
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
        "seoul_hits": md_text.count("Seoul"),
        "busan_hits": md_text.count("Busan"),
        "json_numerical_anchors_checked": len(anchors),
        "missing_json_anchors": missing_anchors,
        "all_gates_pass": (
            abs_words <= 250
            and body_words <= 4000
            and (n_figs + n_tables) <= 6
            and n_refs <= 50
            and not uncited
            and not undefined
            and backtick_count == 0
            and len(jargon_hits) == 0
            and md_text.count("Seoul") == 0
            and len(missing_anchors) == 0
        ),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_out = OUT_DIR / "figures"
    fig_out.mkdir(parents=True, exist_ok=True)

    data = json.loads((SRC_DIR / "p4_journal_benchmark_v3.json").read_text(encoding="utf-8"))
    p0_data = json.loads((SRC_DIR / "p4_v32_p0_controls.json").read_text(encoding="utf-8"))
    ms_md = (SRC_DIR / "manuscript_v3_journal.md").read_text(encoding="utf-8")
    sup_md = build_supplement_md(data, p0_data)
    cl_md = build_cover_letter_md()
    chk_csv = build_tripod_checklist_v3()

    for png in sorted((SRC_DIR / "figures").glob("*.png")):
        shutil.copy2(png, fig_out / png.name)
    shutil.copy2(SRC_DIR / "p4_journal_benchmark_v3.json", OUT_DIR / "p4_journal_benchmark_v3.json")
    shutil.copy2(SRC_DIR / "p4_v32_p0_controls.json", OUT_DIR / "p4_v32_p0_controls.json")

    (OUT_DIR / "manuscript_jmg_v3.md").write_text(ms_md, encoding="utf-8")
    (OUT_DIR / "supplementary_appendix_s1_v3.md").write_text(sup_md, encoding="utf-8")
    (OUT_DIR / "cover_letter_jmg_v3.md").write_text(cl_md, encoding="utf-8")
    (OUT_DIR / "checklist_tripod_ai_ga4gh_v3.csv").write_text(chk_csv, encoding="utf-8")

    # Build DOCX (editable Word for BMJ/JMG/EJHG) and PDF (typeset for medRxiv & merged review)
    md_to_docx(ms_md, OUT_DIR / "manuscript_jmg_v3.docx", fig_base_dir=OUT_DIR, embed_figs=False)
    md_to_docx(sup_md, OUT_DIR / "supplementary_appendix_s1_v3.docx")
    md_to_docx(cl_md, OUT_DIR / "cover_letter_jmg_v3.docx")

    md_to_pdf_chrome(ms_md, OUT_DIR / "manuscript_medrxiv_v3.pdf", OUT_DIR, "Decomposing Within-Gene Ontology Annotation Convergence and Grouped Variant Trade-Offs")
    md_to_pdf_chrome(sup_md, OUT_DIR / "supplementary_appendix_s1_v3.pdf", OUT_DIR, "Supplementary Appendix S1")

    audit = audit_manuscript(ms_md, data, p0_data)
    (OUT_DIR / "AUDIT_REPORT_v3.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Write MANIFEST.sha256
    manifest_lines = []
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.sha256":
            rel = p.relative_to(OUT_DIR).as_posix()
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            manifest_lines.append(f"{h}  {rel}")
    (OUT_DIR / "MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    print("=== P4 v3.2 AUDIT REPORT ===")
    print(json.dumps(audit, indent=2))
    print(f"MANIFEST entries: {len(manifest_lines)}")
    for p in sorted(OUT_DIR.glob("*.pdf")) + sorted(OUT_DIR.glob("*.docx")):
        print(f"  {p.name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
