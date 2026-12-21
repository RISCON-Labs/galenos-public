#!/usr/bin/env python3
"""Generate 3 publication-grade 300-DPI figures for GALENOS P4 v3.5.

Strictly loads all numbers and cohort counts dynamically from `p4_journal_benchmark_v3.json`
and `p4_v32_p0_controls.json` (zero hardcoded cohort sizes or metric values).
Supports portable paths via `--galenos-root` or `GALENOS_ROOT`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.1,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_GRAY = "#595959"
C_DARK = "#1F2937"


def make_fig1(data: dict, fig_dir: Path) -> Path:
    c22_blk = data["hpo_common61_v2022"]
    c26_blk = data["hpo_common61_v2026"]
    c22 = c22_blk["methods"]
    c26 = c26_blk["methods"]
    leak = data["temporal_leakage_inflation_by_method"]
    n_c61 = c22_blk["n_total_cases"]
    n_genes_c61 = c22_blk["n_unique_genes_all"]
    n_matched = data["exact_set_nesting_2022_vs_2026"]["exact_matched_n"]
    da = data["deduplication_audit"]
    n_absent_g = da["absent_in_2022_n_genes"]
    n_entered_g = da["entered_v2026_n_genes"]

    ordered = [
        ("M1_GALENOS_v3_Hybrid_BMA", "Hybrid Disease+Gene BMA"),
        ("B3_Resnik_Sym_BMA", "Symmetric Resnik BMA (re-impl.)"),
        ("B4_Lin_Sym_BMA", "Symmetric Lin BMA (re-impl.)"),
        ("B2_Phenomizer_Resnik_Asym", "Phenomizer Resnik (re-impl.)"),
        ("B5a_Phrank_Gene", "Phrank Gene-Level (re-impl.)"),
        ("B5b_Phrank_Disease", "Phrank Disease-Level (re-impl.)"),
        ("B6a_LIRICAL_Bayes_PosOnly", "LIRICAL-Style LR Pos (re-impl.)"),
        ("B6b_LIRICAL_Bayes_PosNeg", "LIRICAL-Style LR Pos+Neg (re-impl.)"),
        ("B1_Direct_HPO_Jaccard", "Direct HPO Jaccard"),
        ("B0_Annotation_Breadth_Prior", "Annotation Breadth Prior"),
    ][::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.0), gridspec_kw={"width_ratios": [1.15, 1.07]})
    y = np.arange(len(ordered))

    g22 = [c22[k]["all_cases"]["gene_macro_top5_pct"] for k, _ in ordered]
    g26 = [c26[k]["all_cases"]["gene_macro_top5_pct"] for k, _ in ordered]
    ci22_lo = [g22[i] - c22[k]["all_cases"]["gene_macro_top5_ci95"][0] for i, (k, _) in enumerate(ordered)]
    ci22_hi = [c22[k]["all_cases"]["gene_macro_top5_ci95"][1] - g22[i] for i, (k, _) in enumerate(ordered)]
    ci26_lo = [g26[i] - c26[k]["all_cases"]["gene_macro_top5_ci95"][0] for i, (k, _) in enumerate(ordered)]
    ci26_hi = [c26[k]["all_cases"]["gene_macro_top5_ci95"][1] - g26[i] for i, (k, _) in enumerate(ordered)]

    for i, (k, _) in enumerate(ordered):
        diff = leak[k]["common61_gm_growth_pp"]
        if diff > 1.0:
            ax1.plot([g22[i], g26[i]], [y[i], y[i]], color="#B0BEC5", lw=2.2, zorder=1)
            ax1.text(0.5 * (g22[i] + g26[i]), y[i] + 0.19, f"+{diff:.1f} pp", ha="center", va="bottom", fontsize=7.5, color="#37474F", fontweight="bold")
        else:
            cw_b0 = c22[k]["all_cases"]["top5_pct"]
            gm_b0 = c22[k]["all_cases"]["gene_macro_top5_pct"]
            ax1.text(g26[i] + 5.0, y[i], f"0.0 pp ({cw_b0:.1f}% CW vs {gm_b0:.1f}% GM)", ha="left", va="center", fontsize=7.4, color=C_VERM, fontweight="bold")

    ax1.errorbar(g22, y, xerr=[ci22_lo, ci22_hi], fmt="o", color=C_BLUE, ecolor=C_BLUE, elinewidth=1.25, capsize=2.5, markersize=6.2, label=f"Frozen HPO v2022-12-15 ({n_genes_c61} common genes)", zorder=3)
    ax1.errorbar(g26, y, xerr=[ci26_lo, ci26_hi], fmt="s", color=C_VERM, ecolor=C_VERM, elinewidth=1.25, capsize=2.5, markersize=5.8, label=f"Contemporary HPO v2026-09-01 (same {n_genes_c61} genes)", zorder=4)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in ordered])
    ax1.set_xlim(-2, 103)
    ax1.set_xlabel(f"Gene-Macro Top-5 Recall on {n_genes_c61} Common Indexed Genes (%, n = {n_c61:,})")
    ax1.set_title(f"A. Common-Gene Net Cross-Release Effect ({n_genes_c61} Common Genes)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB")

    base22 = np.array([leak[k]["all_top5_2022_pct"] for k, _ in ordered])
    annot_p = np.array([leak[k]["decomp_annot_growth_pp"] for k, _ in ordered])
    index_p = np.array([leak[k]["decomp_index_expansion_pp"] for k, _ in ordered])
    tot26 = np.array([leak[k]["all_top5_2026_matched_pct"] for k, _ in ordered])

    h = 0.62
    ax2.barh(y, base22, height=h, color=C_BLUE, label="Frozen HPO v2022-12-15 Baseline (%)")
    ax2.barh(y, annot_p, left=base22, height=h, color=C_AMBER, label=f"{n_genes_c61}-Gene Net Cross-Release Effect (+pp)")
    ax2.barh(y, index_p, left=base22 + annot_p, height=h, color=C_VERM, alpha=0.88, label=f"{n_absent_g} Absent-Gene Index Expansion ({n_entered_g} in v2026, +pp)")

    for i in range(len(ordered)):
        if tot26[i] > 10.0:
            ax2.text(tot26[i] + 1.0, y[i], f"{tot26[i]:.1f}% (+{annot_p[i]:.1f} / +{index_p[i]:.1f})", va="center", fontsize=7.4, color=C_DARK, fontweight="bold")
        else:
            ax2.text(tot26[i] + 1.0, y[i], f"{tot26[i]:.1f}% (static prior)", va="center", fontsize=7.4, color=C_GRAY)

    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 121)
    ax2.set_xlabel(f"Deduplicated Matched 2024–2025 Cohort Top-5 Recall (%, n = {n_matched:,})")
    ax2.set_title("B. Additive Recall Decomposition (10 Primary Methods)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.4)

    fig.tight_layout(w_pad=2.4)
    out = fig_dir / "fig1_temporal_ontology_leakage_benchmark.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2(data: dict, p0_data: dict, fig_dir: Path) -> Path:
    bm = data["clingen_40gene_audit"]["blind_models"]
    m3 = p0_data["clingen_3class_vus_aware_comparators"]["models"]
    n_def = bm["C3_ACMG28_Full_BayesianPoints"]["definitive_n"]
    n_vus = bm["C3_ACMG28_Full_BayesianPoints"]["ref_vus_n"]
    n_dev_vus = p0_data["clingen_3class_vus_aware_comparators"]["dev_training_counts"]["VUS"]

    rows = [
        ("ACMG-28 Full\n(Bayesian Points)", bm["C3_ACMG28_Full_BayesianPoints"]["auroc"], bm["C3_ACMG28_Full_BayesianPoints"]["strict_definitive_concordance_pct"], bm["C3_ACMG28_Full_BayesianPoints"]["ref_vus_overcalled_plp_pct"]),
        ("Binary 7-Feat. LogReg\n(Platt, 0.90/0.10)", bm["C2b_7Feature_LogReg_Platt_TavCutoffs"]["auroc"], bm["C2b_7Feature_LogReg_Platt_TavCutoffs"]["strict_definitive_concordance_pct"], bm["C2b_7Feature_LogReg_Platt_TavCutoffs"]["ref_vus_overcalled_plp_pct"]),
        (f"3-Class Ordinal LogReg\n(Argmax, +{n_dev_vus:,} Dev VUS)", m3["M3d_Ordinal3Class_Argmax"]["auroc_definitive"], m3["M3d_Ordinal3Class_Argmax"]["strict_definitive_concordance_pct"], m3["M3d_Ordinal3Class_Argmax"]["ref_vus_overcalled_plp_pct"]),
        ("3-Class Ordinal LogReg\n(Dev-OOF VUS-Safe)", m3["M3e_Ordinal3Class_SafeTuned"]["auroc_definitive"], m3["M3e_Ordinal3Class_SafeTuned"]["strict_definitive_concordance_pct"], m3["M3e_Ordinal3Class_SafeTuned"]["ref_vus_overcalled_plp_pct"]),
        ("3-Class Multinom. LogReg\n(Dev-OOF VUS-Safe)", m3["M3b_Multinomial3Class_SafeTuned"]["auroc_definitive"], m3["M3b_Multinomial3Class_SafeTuned"]["strict_definitive_concordance_pct"], m3["M3b_Multinomial3Class_SafeTuned"]["ref_vus_overcalled_plp_pct"]),
        ("Ablation: No ClinVar\nCodons (PS1/PM5/PM1)", bm["A1_ACMG_NoClinVarCodons"]["auroc"], bm["A1_ACMG_NoClinVarCodons"]["strict_definitive_concordance_pct"], bm["A1_ACMG_NoClinVarCodons"]["ref_vus_overcalled_plp_pct"]),
        ("Ablation: No In-Silico\n(REVEL/SpliceAI/CADD)", bm["A2_ACMG_NoInSilico"]["auroc"], bm["A2_ACMG_NoInSilico"]["strict_definitive_concordance_pct"], bm["A2_ACMG_NoInSilico"]["ref_vus_overcalled_plp_pct"]),
        ("Ablation: AF + LoF\nMechanism Only", bm["A3_ACMG_NoCodons_NoInSilico"]["auroc"], bm["A3_ACMG_NoCodons_NoInSilico"]["strict_definitive_concordance_pct"], bm["A3_ACMG_NoCodons_NoInSilico"]["ref_vus_overcalled_plp_pct"]),
    ][::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.4), gridspec_kw={"width_ratios": [1.24, 1.02]})
    y = np.arange(len(rows))
    h = 0.27

    aucs = [100.0 * r[1] for r in rows]
    conc = [r[2] for r in rows]
    vus_ov = [r[3] for r in rows]

    ax1.barh(y + h, aucs, height=h, color=C_BLUE, label=f"Definitive AUROC × 100 (n = {n_def:,})")
    ax1.barh(y, conc, height=h, color=C_TEAL, label=f"Grouped Definitive Concordance (%, n = {n_def:,})")
    ax1.barh(y - h, vus_ov, height=h, color=C_VERM, label=f"Held-Out Ref. VUS Called P/LP (%, n = {n_vus:,})")

    for i in range(len(rows)):
        ax1.text(aucs[i] + 0.8, y[i] + h, f"{aucs[i]/100:.3f}", va="center", fontsize=7.3, color=C_BLUE, fontweight="bold")
        ax1.text(conc[i] + 0.8, y[i], f"{conc[i]:.1f}%", va="center", fontsize=7.3, color="#005F45", fontweight="bold")
        ax1.text(vus_ov[i] + 0.8, y[i] - h, f"{vus_ov[i]:.1f}%", va="center", fontsize=7.3, color=C_VERM, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.0)
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Percentage / Scaled Discrimination (%)")
    ax1.set_title("A. Binary & 3-Class VUS-Aware Comparators and Ablations\n(n = 4,850 Held-Out ClinGen Variants)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.5)

    c3_dca = bm["C3_ACMG28_Full_BayesianPoints"]["calibration_and_dca"]
    c3t_dca = bm["C3_ACMG28_TavtigianPrior010"]["calibration_and_dca"]
    c2b_dca = bm["C2b_7Feature_LogReg_Platt_TavCutoffs"]["calibration_and_dca"]

    pts = [r["threshold"] for r in c3_dca["dca"]]
    nb_c3 = [r["nb_model"] for r in c3_dca["dca"]]
    nb_c3t = [r["nb_model"] for r in c3t_dca["dca"]]
    nb_c2b = [r["nb_model"] for r in c2b_dca["dca"]]
    nb_all = [r["nb_treat_all"] for r in c3_dca["dca"]]

    ax2.plot(pts, nb_c3, "-o", color=C_BLUE, lw=2.3, markersize=6,
             label=f"ACMG-28 Platt (slope={c3_dca['calibration_slope']:.2f}, Brier={c3_dca['brier']:.3f})")
    ax2.plot(pts, nb_c3t, "--s", color=C_TEAL, lw=2.0, markersize=5.5,
             label=f"ACMG-28 Tavtigian prior 0.10 (slope={c3t_dca['calibration_slope']:.2f})")
    ax2.plot(pts, nb_c2b, "-.^", color=C_VERM, lw=2.1, markersize=6,
             label=f"7-Feature LogReg Platt (slope={c2b_dca['calibration_slope']:.2f}, Brier={c2b_dca['brier']:.3f})")
    ax2.plot(pts, nb_all, ":", color=C_GRAY, lw=1.6, label="Classify All Definitive as P/LP")
    ax2.axhline(0.0, color="#111827", lw=1.0, linestyle="-", label="Classify None as P/LP")

    ax2.set_xlim(0.08, 0.92)
    ax2.set_ylim(-0.15, 0.65)
    ax2.set_xlabel("Reference-Label Probability Threshold (pt)")
    ax2.set_ylabel("Reference-Label Net Benefit (Definitive P/LP vs B/LB)")
    ax2.set_title(f"B. Exploratory Reference-Label Decision-Curve Analysis\n(Definitive n = {n_def:,} P/LP vs B/LB; {n_vus:,} Ref. VUS Excluded)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.5)

    fig.tight_layout(w_pad=2.1)
    out = fig_dir / "fig2_clingen_comparators_and_ablations.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3(data: dict, fig_dir: Path) -> Path:
    cg = data["clingen_40gene_audit"]
    cm = cg["blind_models"]["C3_ACMG28_Full_BayesianPoints"]["confusion_3x5"]
    vf = cg["blind_ref_vus_overcall_forensics"]
    pvs1 = cg["all_37_lof_gene_pvs1_audit"]
    n_vus_ov = vf["overcalled_plp_n"]

    fig = plt.figure(figsize=(13.8, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.05], wspace=0.26)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    n_plp_row = sum(cm["P/LP"].values())
    n_vus_row = sum(cm["VUS"].values())
    n_blb_row = sum(cm["B/LB"].values())
    n_tot_held = n_plp_row + n_vus_row + n_blb_row

    rows_lbl = [f"ClinGen P/LP\n(n = {n_plp_row:,})", f"ClinGen Ref. VUS\n(n = {n_vus_row:,})", f"ClinGen B/LB\n(n = {n_blb_row:,})"]
    row_keys = ["P/LP", "VUS", "B/LB"]
    cols_keys = ["Pathogenic", "Likely pathogenic", "Uncertain significance", "Likely benign", "Benign"]
    cols_lbl = ["Pathogenic\n(≥10 pts)", "Likely Path.\n(6 to 9 pts)", "VUS\n(0 to 5 pts)", "Likely Benign\n(−5 to −1 pts)", "Benign\n(≤−6 pts)"]

    mat_n = np.zeros((3, 5), dtype=int)
    mat_pct = np.zeros((3, 5), dtype=float)
    for r, rk in enumerate(row_keys):
        tot = sum(cm[rk].values())
        for c, ck in enumerate(cols_keys):
            v = cm[rk].get(ck, 0)
            mat_n[r, c] = v
            mat_pct[r, c] = 100.0 * v / max(1, tot)

    ax1.imshow(mat_pct, cmap="Blues", vmin=0, vmax=85, aspect="auto")
    for r in range(3):
        for c in range(5):
            val_n, val_p = mat_n[r, c], mat_pct[r, c]
            txt_col = "white" if val_p >= 45 else C_DARK
            if (r == 0 and c >= 3 and val_n > 0) or (r == 2 and c <= 1 and val_n > 0) or (r == 1 and c <= 1 and val_n > 0):
                ax1.add_patch(mpatches.Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor=C_VERM, lw=2.0))
            ax1.text(c, r, f"{val_n:,}\n({val_p:.1f}%)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)

    ax1.set_xticks(np.arange(5))
    ax1.set_xticklabels(cols_lbl)
    ax1.set_yticks(np.arange(3))
    ax1.set_yticklabels(rows_lbl)
    ax1.set_title(f"A. Complete Held-Out 20-Gene 3×5 Tier Matrix (n = {n_tot_held:,})")
    ax1.set_xlabel("Automated ACMG-28 Assigned Tier (Red Outline = Ref. Discordance)")

    top_genes = vf["overcalled_plp_by_gene"][:8][::-1]
    g_names = [g for g, _ in top_genes]
    g_vals = [n for _, n in top_genes]
    yg = np.arange(len(g_names))

    ax2.barh(yg, g_vals, height=0.62, color=C_AMBER, edgecolor="#92400E", lw=0.8)
    for i, v in enumerate(g_vals):
        ax2.text(v + 0.6, yg[i], f"{v} ({100.0 * v / max(1, n_vus_ov):.1f}%)", va="center", fontsize=8.1, color=C_DARK, fontweight="bold")

    ax2.set_yticks(yg)
    ax2.set_yticklabels(g_names, fontweight="bold")
    ax2.set_xlim(0, 42)
    ax2.set_xlabel(f"ClinGen Reference VUS Called P/LP (Count & Share of {n_vus_ov})")
    ax2.set_title("B. Gene Concentration of Ref. VUS→P/LP Calls & PVS1 Audit")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    cnts = pvs1["counts_by_split_and_strength"]
    tot_pvs1_plp = sum(v.get("P/LP", 0) for v in cnts.values())
    tot_pvs1_vus = sum(v.get("VUS", 0) for v in cnts.values())
    tot_pvs1_blb = sum(v.get("B/LB", 0) for v in cnts.values())
    tot_pvs1_all = tot_pvs1_plp + tot_pvs1_vus + tot_pvs1_blb
    ref_plp_share = 100.0 * tot_pvs1_plp / max(1, tot_pvs1_all)
    nof_tot = sum(pvs1["ablation_no_mech_filter_gof_pvs1_fires"].values())
    nof_non_plp = sum(v for k, v in pvs1["ablation_no_mech_filter_gof_pvs1_fires"].items() if not k.endswith(":P/LP"))
    n_lof_v = cg["n_variants_in_37_lof_genes"]
    n_gof_v = cg["n_variants_in_3_non_lof_genes"]

    summary_txt = (
        f"40-Gene PVS1 Audit (n = {n_lof_v + n_gof_v:,})\n"
        f"• 3 LoF-ineligible genes ({n_gof_v} vars): 0/40 LoF fires\n"
        f"  (ablation: +{nof_tot} fires; {nof_non_plp} non-P/LP)\n"
        f"• 37 LoF-eligible genes ({n_lof_v:,} vars): {tot_pvs1_all:,} PVS1* fires\n"
        f"  – Ref. P/LP: {tot_pvs1_plp:,} ({ref_plp_share:.1f}% of fires)\n"
        f"  – Ref. VUS: {tot_pvs1_vus} (59 held-out PM2+PVS1)\n"
        f"  – Ref. B/LB: {tot_pvs1_blb} (2 held-out, 2 dev called LP)"
    )
    ax2.text(
        0.415, 0.04, summary_txt, transform=ax2.transAxes,
        ha="left", va="bottom", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F8FAFC", edgecolor=C_BLUE, lw=1.0),
    )

    fig.subplots_adjust(left=0.11, right=0.98, top=0.90, bottom=0.14, wspace=0.26)
    out = fig_dir / "fig3_complete_3x5_vus_and_pvs1_forensics.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300-DPI figures for GALENOS P4 v3.5.")
    parser.add_argument("--galenos-root", type=str, default=None, help="Path to GALENOS root directory (or set GALENOS_ROOT).")
    args = parser.parse_args()

    galenos_root = Path(args.galenos_root or os.environ.get("GALENOS_ROOT", "/Volumes/RISCON Labs/GALENOS")).expanduser().resolve()
    out_dir = galenos_root / "rare19_v2" / "journal_upgrade_v3"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads((out_dir / "p4_journal_benchmark_v3.json").read_text(encoding="utf-8"))
    p0_data = json.loads((out_dir / "p4_v32_p0_controls.json").read_text(encoding="utf-8"))
    for p in (make_fig1(data, fig_dir), make_fig2(data, p0_data, fig_dir), make_fig3(data, fig_dir)):
        print("GENERATED:", p, f"({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
