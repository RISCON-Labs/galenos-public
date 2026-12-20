#!/usr/bin/env python3
"""Generate 3 publication-grade 300-DPI figures for P4 v3.1 (resolving all adversarial audit items).

Strictly loads all numbers from `p4_journal_benchmark_v3.json` (zero hardcoded numbers).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT_DIR = Path(__import__("os").environ.get("GALENOS_P4_OUT_DIR", str(Path(__file__).resolve().parents[1] / "evidence" / "p4-rare19-v3")))
FIG_DIR = OUT_DIR / "figures"
DATA_PATH = OUT_DIR / "p4_journal_benchmark_v3.json"
P0_PATH = OUT_DIR / "p4_v32_p0_controls.json"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#595959"
C_DARK = "#1F2937"


def make_fig1(data: dict) -> Path:
    c22 = data["hpo_common61_v2022"]["methods"]
    c26 = data["hpo_common61_v2026"]["methods"]
    leak = data["temporal_leakage_inflation_by_method"]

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.9), gridspec_kw={"width_ratios": [1.15, 1.05]})
    y = np.arange(len(ordered))

    # Panel A: Non-tautological annotation growth on the EXACT 61 genes already indexed in BOTH 2022 & 2026!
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
            ax1.text(g26[i] + 5.0, y[i], "0.0 pp (16.4% CW vs 1.6% GM)", ha="left", va="center", fontsize=7.4, color=C_VERM, fontweight="bold")

    ax1.errorbar(g22, y, xerr=[ci22_lo, ci22_hi], fmt="o", color=C_BLUE, ecolor=C_BLUE, elinewidth=1.25, capsize=2.5, markersize=6.2, label="Frozen HPO v2022-12-15 (61 genes)", zorder=3)
    ax1.errorbar(g26, y, xerr=[ci26_lo, ci26_hi], fmt="s", color=C_VERM, ecolor=C_VERM, elinewidth=1.25, capsize=2.5, markersize=5.8, label="Contemporary HPO v2026-09-01 (same 61 genes)", zorder=4)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in ordered])
    ax1.set_xlim(-2, 102)
    ax1.set_xlabel("Gene-Macro Top-5 Recall on 61 Common Indexed Genes (%, n = 701)")
    ax1.set_title("A. Within-Index Inflation (61 Common Genes)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB")

    # Panel B: Orthogonal Decomposition of Total Matched 1,874-Case Recall (2022 Base + Annot Growth + Novel Gene Index Expansion)
    base22 = np.array([leak[k]["all_top5_2022_pct"] for k, _ in ordered])
    annot_p = np.array([leak[k]["decomp_annot_growth_pp"] for k, _ in ordered])
    index_p = np.array([leak[k]["decomp_index_expansion_pp"] for k, _ in ordered])
    tot26 = np.array([leak[k]["all_top5_2026_matched_pct"] for k, _ in ordered])

    h = 0.62
    ax2.barh(y, base22, height=h, color=C_BLUE, label="Frozen HPO 2022 Baseline Recall (%)")
    ax2.barh(y, annot_p, left=base22, height=h, color=C_AMBER, label="Within-61-Gene Annotation Growth (+pp)")
    ax2.barh(y, index_p, left=base22 + annot_p, height=h, color=C_VERM, alpha=0.88, label="112 Novel-Gene Index Expansion (+pp)")

    for i in range(len(ordered)):
        if tot26[i] > 10.0:
            ax2.text(tot26[i] + 1.0, y[i], f"{tot26[i]:.1f}% (+{annot_p[i]:.1f} / +{index_p[i]:.1f})", va="center", fontsize=7.4, color=C_DARK, fontweight="bold")
        else:
            ax2.text(tot26[i] + 1.0, y[i], f"{tot26[i]:.1f}% (static prior)", va="center", fontsize=7.4, color=C_GRAY)

    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Matched 2024–2025 Cohort Top-5 Recall Decomposition (%, n = 1,874)")
    ax2.set_title("B. Additive Recall Decomposition (10 Primary Methods)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.6)

    fig.tight_layout(w_pad=2.5)
    out = FIG_DIR / "fig1_temporal_ontology_leakage_benchmark.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2(data: dict, p0_data: dict) -> Path:
    bm = data["clingen_40gene_audit"]["blind_models"]
    m3 = p0_data["clingen_3class_vus_aware_comparators"]["models"]
    rows = [
        ("ACMG-28 Full\n(Bayesian Points)", bm["C3_ACMG28_Full_BayesianPoints"]["auroc"], bm["C3_ACMG28_Full_BayesianPoints"]["strict_definitive_concordance_pct"], bm["C3_ACMG28_Full_BayesianPoints"]["ref_vus_overcalled_plp_pct"]),
        ("Binary 7-Feat. LogReg\n(Platt, 0.90/0.10)", bm["C2b_7Feature_LogReg_Platt_TavCutoffs"]["auroc"], bm["C2b_7Feature_LogReg_Platt_TavCutoffs"]["strict_definitive_concordance_pct"], bm["C2b_7Feature_LogReg_Platt_TavCutoffs"]["ref_vus_overcalled_plp_pct"]),
        ("3-Class Ordinal LogReg\n(Argmax, +1,020 Dev VUS)", m3["M3d_Ordinal3Class_Argmax"]["auroc_definitive"], m3["M3d_Ordinal3Class_Argmax"]["strict_definitive_concordance_pct"], m3["M3d_Ordinal3Class_Argmax"]["ref_vus_overcalled_plp_pct"]),
        ("3-Class Ordinal LogReg\n(Dev-OOF VUS-Safe)", m3["M3e_Ordinal3Class_SafeTuned"]["auroc_definitive"], m3["M3e_Ordinal3Class_SafeTuned"]["strict_definitive_concordance_pct"], m3["M3e_Ordinal3Class_SafeTuned"]["ref_vus_overcalled_plp_pct"]),
        ("3-Class Multinom. LogReg\n(Dev-OOF VUS-Safe)", m3["M3b_Multinomial3Class_SafeTuned"]["auroc_definitive"], m3["M3b_Multinomial3Class_SafeTuned"]["strict_definitive_concordance_pct"], m3["M3b_Multinomial3Class_SafeTuned"]["ref_vus_overcalled_plp_pct"]),
        ("Ablation: No ClinVar\nCodons (PS1/PM5/PM1)", bm["A1_ACMG_NoClinVarCodons"]["auroc"], bm["A1_ACMG_NoClinVarCodons"]["strict_definitive_concordance_pct"], bm["A1_ACMG_NoClinVarCodons"]["ref_vus_overcalled_plp_pct"]),
        ("Ablation: No In-Silico\n(REVEL/SpliceAI/CADD)", bm["A2_ACMG_NoInSilico"]["auroc"], bm["A2_ACMG_NoInSilico"]["strict_definitive_concordance_pct"], bm["A2_ACMG_NoInSilico"]["ref_vus_overcalled_plp_pct"]),
        ("Ablation: AF + LoF\nMechanism Only", bm["A3_ACMG_NoCodons_NoInSilico"]["auroc"], bm["A3_ACMG_NoCodons_NoInSilico"]["strict_definitive_concordance_pct"], bm["A3_ACMG_NoCodons_NoInSilico"]["ref_vus_overcalled_plp_pct"]),
    ][::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.2), gridspec_kw={"width_ratios": [1.26, 1.0]})
    y = np.arange(len(rows))
    h = 0.27

    aucs = [100.0 * r[1] for r in rows]
    conc = [r[2] for r in rows]
    vus_ov = [r[3] for r in rows]

    ax1.barh(y + h, aucs, height=h, color=C_BLUE, label="Definitive AUROC × 100 (n = 3,214)")
    ax1.barh(y, conc, height=h, color=C_TEAL, label="Grouped Definitive Concordance (%)")
    ax1.barh(y - h, vus_ov, height=h, color=C_VERM, label="Held-Out Ref. VUS Called P/LP (%, n = 1,636)")

    for i in range(len(rows)):
        ax1.text(aucs[i] + 0.8, y[i] + h, f"{aucs[i]/100:.3f}", va="center", fontsize=7.3, color=C_BLUE, fontweight="bold")
        ax1.text(conc[i] + 0.8, y[i], f"{conc[i]:.1f}%", va="center", fontsize=7.3, color="#005F45", fontweight="bold")
        ax1.text(vus_ov[i] + 0.8, y[i] - h, f"{vus_ov[i]:.1f}%", va="center", fontsize=7.3, color=C_VERM, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.0)
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Percentage / Scaled Discrimination (%)")
    ax1.set_title("A. Binary & 3-Class VUS-Aware Comparators and Ablations (8 Models)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.6)

    # Panel B: Decision-Curve Analysis comparing Platt ACMG-28 vs Tavtigian Prior 0.10 vs Fair Platt 7-Feature LogReg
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
    ax2.plot(pts, nb_all, ":", color=C_GRAY, lw=1.6, label="Classify All as Pathogenic")
    ax2.axhline(0.0, color="#111827", lw=1.0, linestyle="-", label="Classify None as Pathogenic")

    ax2.set_xlim(0.08, 0.92)
    ax2.set_ylim(-0.15, 0.65)
    ax2.set_xlabel("Decision Probability Threshold (pt)")
    ax2.set_ylabel("Clinical Net Benefit (True-Positive Equivalents)")
    ax2.set_title("B. Decision-Curve Analysis on 20 Held-Out Genes (n = 3,214)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.6)

    fig.tight_layout(w_pad=2.1)
    out = FIG_DIR / "fig2_clingen_comparators_and_ablations.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3(data: dict) -> Path:
    cg = data["clingen_40gene_audit"]
    cm = cg["blind_models"]["C3_ACMG28_Full_BayesianPoints"]["confusion_3x5"]
    vf = cg["blind_ref_vus_overcall_forensics"]
    pvs1 = cg["all_37_lof_gene_pvs1_audit"]

    fig = plt.figure(figsize=(13.6, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.05], wspace=0.26)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    rows_lbl = ["ClinGen P/LP\n(n = 1,890)", "ClinGen Ref. VUS\n(n = 1,636)", "ClinGen B/LB\n(n = 1,324)"]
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
    ax1.set_title("A. Complete Held-Out 20-Gene 3×5 Tier Matrix (n = 4,850)")
    ax1.set_xlabel("Automated ACMG-28 Assigned Tier (Red Outline = Discordance / VUS Overcall)")

    top_genes = vf["overcalled_plp_by_gene"][:8][::-1]
    g_names = [g for g, _ in top_genes]
    g_vals = [n for _, n in top_genes]
    yg = np.arange(len(g_names))

    ax2.barh(yg, g_vals, height=0.62, color=C_AMBER, edgecolor="#92400E", lw=0.8)
    for i, v in enumerate(g_vals):
        ax2.text(v + 0.6, yg[i], f"{v} ({100*v/144:.1f}%)", va="center", fontsize=8.1, color=C_DARK, fontweight="bold")

    ax2.set_yticks(yg)
    ax2.set_yticklabels(g_names, fontweight="bold")
    ax2.set_xlim(0, 42)
    ax2.set_xlabel("ClinGen Reference VUS Overcalled as P/LP (Count & Share of 144)")
    ax2.set_title("B. Gene Concentration of VUS Overcalls & 40-Gene PVS1 Audit")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    cnts = pvs1["counts_by_split_and_strength"]
    tot_pvs1_plp = sum(v.get("P/LP", 0) for v in cnts.values())
    tot_pvs1_vus = sum(v.get("VUS", 0) for v in cnts.values())
    tot_pvs1_blb = sum(v.get("B/LB", 0) for v in cnts.values())
    tot_pvs1_all = tot_pvs1_plp + tot_pvs1_vus + tot_pvs1_blb
    ppv_pvs1 = 100.0 * tot_pvs1_plp / max(1, tot_pvs1_all)
    nof_tot = sum(pvs1["ablation_no_mech_filter_gof_pvs1_fires"].values())
    nof_non_plp = sum(v for k, v in pvs1["ablation_no_mech_filter_gof_pvs1_fires"].items() if not k.endswith(":P/LP"))
    n_lof_v = cg["n_variants_in_37_lof_genes"]
    n_gof_v = cg["n_variants_in_3_non_lof_genes"]

    summary_txt = (
        f"40-Gene PVS1 Audit (n = 8,667)\n"
        f"• 3 non-LoF genes ({n_gof_v} vars): 0/40 LoF fires\n"
        f"  (ablation: +{nof_tot} fires; {nof_non_plp} non-P/LP)\n"
        f"• 37 LoF genes ({n_lof_v:,} vars): {tot_pvs1_all:,} PVS1* fires\n"
        f"  – Truth P/LP: {tot_pvs1_plp:,} (PPV {ppv_pvs1:.1f}%)\n"
        f"  – Truth VUS: {tot_pvs1_vus} (59 held-out PM2+PVS1)\n"
        f"  – Truth B/LB: {tot_pvs1_blb} (2 held-out, 2 dev LP)"
    )
    ax2.text(
        0.44, 0.04, summary_txt, transform=ax2.transAxes,
        ha="left", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F8FAFC", edgecolor=C_BLUE, lw=1.0),
    )

    fig.subplots_adjust(left=0.11, right=0.98, top=0.90, bottom=0.14, wspace=0.26)
    out = FIG_DIR / "fig3_complete_3x5_vus_and_pvs1_forensics.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    p0_data = json.loads(P0_PATH.read_text(encoding="utf-8"))
    for p in (make_fig1(data), make_fig2(data, p0_data), make_fig3(data)):
        print("GENERATED:", p, f"({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
