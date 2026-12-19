#!/usr/bin/env python3
"""Generate 6 zero-reinference publication figures for GALENOS Wave-2 Journal-Grade v2 packs.

Strictly reads archived P7-sanitized public_aggregate_evidence.json files ONLY.
Zero re-inference on BURNED splits; DejaVu Sans typography; colorblind-safe clinical palette.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
P3_JSON = REPO_ROOT / "verification-packs/pack03-ecg/public_aggregate_evidence.json"
P4_JSON = REPO_ROOT / "verification-packs/pack04-rare-genomics/public_aggregate_evidence.json"

OUT_P3 = REPO_ROOT / "figures_out/pack03-ecg"
OUT_P4 = REPO_ROOT / "figures_out/pack04-rare-genomics"

NAVY = "#1B365D"
TEAL = "#0E7490"
RED = "#B91C1C"
AMBER = "#B45309"
GREEN = "#15803D"
SLATE = "#475569"
LIGHT_GRAY = "#E2E8F0"
BG_SOFT = "#F8FAFC"
BG_RED = "#FEF2F2"
BG_AMBER = "#FFFBEB"
BG_TEAL = "#ECFEFF"
BG_GREEN = "#F0FDF4"
INK = "#0F172A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.8,
    "axes.titlesize": 10.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.9,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "legend.fontsize": 7.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.16,
})


def draw_box(ax, x, y, w, h, title, lines, fc=BG_SOFT, ec=NAVY, title_color=NAVY,
             badge=None, badge_fc=RED, lw=1.2, title_fs=8.3, body_fs=7.2, line_step=0.034):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(box)
    top_y = y + h - 0.018
    ax.text(x + 0.012, top_y, title, fontsize=title_fs, fontweight="bold",
            color=title_color, va="top", ha="left", zorder=3)
    if badge:
        ax.text(
            x + w - 0.010, top_y + 0.001, badge,
            fontsize=6.5, fontweight="bold", color="white",
            va="top", ha="right", zorder=4,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_fc, edgecolor="none")
        )
    cur_y = top_y - 0.039
    for ln in lines:
        ax.text(x + 0.012, cur_y, ln, fontsize=body_fs, color=INK,
                va="top", ha="left", zorder=3)
        cur_y -= line_step


def draw_arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.3):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.52,head_width=0.30",
                        color=color, lw=lw, shrinkA=0, shrinkB=0),
        zorder=3
    )


# ============================================================================
# PACK #03 FIGURES (ECG: MIMIC-IV-ECG 1.0 Spatial Attenuation & Scope Audit)
# ============================================================================

def make_pack03_fig1(p3: dict) -> None:
    part = p3["bidmc_ecg_scoped_overlap_summary"]["ecg_master_partition"]
    fig, ax = plt.subplots(figsize=(12.2, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.245, 0.985, "A. BIDMC 7-Release Isolation & ECG Partition",
            fontsize=9.5, fontweight="bold", color=NAVY, ha="center", va="top")
    ax.text(0.755, 0.985, "B. Sealed Evaluation, Scope Audit & Reserve Boundary",
            fontsize=9.5, fontweight="bold", color=TEAL, ha="center", va="top")
    ax.plot([0.50, 0.50], [0.02, 0.95], color=LIGHT_GRAY, lw=1.1, ls="--", zorder=1)

    draw_box(
        ax, 0.015, 0.78, 0.465, 0.155,
        "BIDMC 7-Release Global Subject Isolation (368,206 Subjects)",
        [
            f"• MIMIC-IV-ECG 1.0: {part['sum_check']:,} unique subjects (resting 10s hospital ECGs)",
            f"• Excluded {part['excluded_cxr_test_overlap']} subjects overlapping official MIMIC-CXR test split",
            "• Pure 10s waveform input only: ZERO age, sex, or EHR covariates in primary run",
        ],
        fc=BG_SOFT, ec=NAVY, title_color=NAVY, line_step=0.036
    )

    draw_arrow(ax, 0.13, 0.772, 0.13, 0.710)
    draw_arrow(ax, 0.365, 0.772, 0.365, 0.710)

    draw_box(
        ax, 0.015, 0.485, 0.222, 0.215,
        "DEV_TRAIN",
        [
            f"• {part['dev_train']:,} unique subjects",
            "• Frozen deep 1D-CNN +",
            "  GBDT hybrid ensemble",
            "  (GALENOS_v42)",
            "• Comparator: XResNet1D",
        ],
        fc=BG_TEAL, ec=TEAL, title_color=TEAL, title_fs=8.1, body_fs=7.2
    )

    draw_box(
        ax, 0.252, 0.485, 0.228, 0.215,
        "DEV_VAL",
        [
            f"• {part['dev_val']:,} unique subjects",
            "• Strictly subject-disjoint",
            "• Probability calibration",
            "• Zero target-label tuning",
            "  on sealed splits",
        ],
        fc=BG_SOFT, ec=NAVY, title_color=NAVY, title_fs=8.1, body_fs=7.2
    )

    draw_arrow(ax, 0.245, 0.477, 0.245, 0.395)

    draw_box(
        ax, 0.015, 0.045, 0.465, 0.340,
        "Upstream Provenance & Historical Failure Context",
        [
            "• Diagnostic labels (9 targets): 100% automated ECG-cart machine reports",
            "  (NOT blinded cardiologist adjudication); 1-year mortality linked via EHR",
            "• Signal context: resting 10s hospital diagnostic ECGs — NOT ambulatory",
            "  wearable patches (lead-I proxy cannot certify patch deployment)",
            "• Preserved historical failures: PTB-XL attempt 1 MISS & attempt 2 VOID",
            "• Composite 4-cohort multi-track prediction resolved MISS (disclosed)",
            "• Zero patient-level re-inference after unblinding ECG_SEALED_A",
        ],
        fc=BG_SOFT, ec=SLATE, title_color=SLATE, title_fs=8.2, body_fs=7.15, line_step=0.039
    )

    # Right top
    draw_box(
        ax, 0.520, 0.78, 0.465, 0.155,
        f"Sealed Subject-Disjoint Holdout Pool ({part['sealed_eval_total']:,} Subjects)",
        [
            "• Partitioned into two subject-disjoint single-record-per-patient halves",
            "• Zero overlap with DEV_TRAIN, DEV_VAL, or official MIMIC-CXR test",
            "• Only ECG_SEALED_A opened once; ECG_SEALED_B preserved untouched",
        ],
        fc=BG_SOFT, ec=TEAL, title_color=TEAL, line_step=0.036
    )

    draw_arrow(ax, 0.635, 0.772, 0.635, 0.710)
    draw_arrow(ax, 0.870, 0.772, 0.870, 0.710)

    draw_box(
        ax, 0.520, 0.485, 0.222, 0.215,
        "ECG_SEALED_A",
        [
            f"• {part['sealed_a_burned']:,} subjects",
            "• 1 record / subject",
            "• 1st-shot 6/6 PASS:",
            "  Macro-9 0.9746",
            "  1-Yr Mort 0.8298",
        ],
        fc=BG_AMBER, ec=AMBER, title_color=AMBER,
        badge="BURNED", badge_fc=AMBER, title_fs=8.0, body_fs=7.2
    )

    draw_box(
        ax, 0.757, 0.485, 0.228, 0.215,
        "ECG_SEALED_B",
        [
            f"• {part['sealed_b_unopened']:,} subjects",
            "• ZERO model access",
            "• Reserved for future",
            "  patient-level DCA &",
            "  pre-locked HOLD audit",
        ],
        fc=BG_GREEN, ec=GREEN, title_color=GREEN,
        badge="RESERVE", badge_fc=GREEN, title_fs=8.0, body_fs=7.2
    )

    # Transfer corridor from DEV to ECG_SEALED_A
    ax.plot([0.39, 0.39, 0.57, 0.57], [0.477, 0.435, 0.435, 0.477],
            color=NAVY, lw=1.45, ls="--", zorder=3)
    draw_arrow(ax, 0.57, 0.445, 0.57, 0.478, color=NAVY, lw=1.45)
    ax.text(0.495, 0.435, "Frozen Transfer (0 Target Labels)",
            fontsize=6.9, fontweight="bold", color=NAVY, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=NAVY, lw=0.8), zorder=5)

    draw_arrow(ax, 0.635, 0.477, 0.635, 0.395)

    draw_box(
        ax, 0.520, 0.045, 0.465, 0.340,
        "Zero-Reinference Scope & Attenuation Audit",
        [
            "• Lead-I Spatial Attenuation FAIL: y_mi drops −0.1981 (0.9440 → 0.7459,",
            "  AUPRC −57.97%); y_lvh drops −0.0808 (0.9552 → 0.8744, AUPRC −27.59%)",
            "• Rhythm preserved on Lead-I (y_afib 0.9755, y_stach 0.9965, y_sbrady 0.9891)",
            "• 1-Yr Mortality age+sex-only baseline NOT evaluated (incremental gain unproven)",
            "• Patient-level DCA & HOLD 3×3 NOT performed (no pre-locked HOLD rule)",
            "• Synthetic perioperative kit verified deterministically (0 real VitalDB runs)",
            "• Fail-closed Verdict: HOLD (PASS 2 / HOLD 4 / FAIL 1; single-lead MI/LVH barred)",
        ],
        fc=BG_AMBER, ec=AMBER, title_color=AMBER,
        badge="Verdict: HOLD", badge_fc=AMBER, title_fs=8.0, body_fs=7.15, line_step=0.039
    )

    fig.suptitle(
        "Figure 1. BIDMC Cross-Dataset Isolation, MIMIC-IV-ECG Partitioning, and Fail-Closed Scope Audit (n = 12,056)",
        fontsize=10.8, fontweight="bold", color=INK, y=1.01
    )
    OUT_P3.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_P3 / "fig1_bidmc_ecg_partition_flow.png")
    plt.close(fig)


def make_pack03_fig2(p3: dict) -> None:
    pt = p3["ecg_attenuation_and_scope_audit"]["lead12_to_lead1_spatial_attenuation"]["GALENOS_v42"]["per_target"]
    xres = p3["ecg_attenuation_and_scope_audit"]["lead12_to_lead1_spatial_attenuation"]["B1_XResNet1D"]["per_target"]

    order = ["y_stach", "y_lbbb", "y_sbrady", "y_afib", "y_longqt", "mort_1yr", "y_rbbb", "y_abnormal", "y_lvh", "y_mi"]
    names = {
        "y_stach": "Sinus Tachycardia",
        "y_lbbb": "LBBB (Lateral)",
        "y_sbrady": "Sinus Bradycardia",
        "y_afib": "Atrial Fibrillation",
        "y_longqt": "Prolonged QT",
        "mort_1yr": "1-Yr Mortality",
        "y_rbbb": "RBBB (Precordial)",
        "y_abnormal": "Any Abnormal ECG",
        "y_lvh": "LVH (Structural) [FAIL]",
        "y_mi": "MI (Ischemic) [FAIL]",
    }

    y = np.arange(len(order))
    a12 = [pt[k]["auroc_12lead"] for k in order]
    a1 = [pt[k]["auroc_lead1"] for k in order]
    da = [pt[k]["delta_auroc_lead1_minus_12lead"] for k in order]
    rel_auprc = [pt[k]["relative_auprc_change_pct"] for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]}, sharey=True)

    # Panel A: 12-Lead -> Lead-I AUROC Dumbbell
    for yi, v12, v1, d, k in zip(y, a12, a1, da, order):
        clr = RED if k in ("y_mi", "y_lvh") else (AMBER if abs(d) >= 0.04 else TEAL)
        if k in ("y_mi", "y_lvh"):
            ax1.axhspan(yi - 0.38, yi + 0.38, color=BG_RED, alpha=0.65, zorder=0)
        ax1.plot([v1, v12], [yi, yi], color=clr, lw=2.5, zorder=2)
        ax1.text(v1 - 0.006, yi, f"{d:+.4f}", fontsize=7.4,
                 fontweight="bold" if k in ("y_mi", "y_lvh") else "normal",
                 color=clr, ha="right", va="center")

    ax1.scatter(a12, y, color=NAVY, s=62, marker="o", label="12-Lead GALENOS_v42", zorder=4)
    ax1.scatter(a1, y, color=RED, s=58, marker="s", label="Lead-I Only GALENOS_v42", zorder=5)

    ax1.set_yticks(y)
    ax1.set_yticklabels([names[k] for k in order], fontsize=8.1)
    ax1.invert_yaxis()
    ax1.set_xlim(0.665, 1.015)
    ax1.set_xlabel("AUROC on ECG_SEALED_A (n = 12,056)")
    ax1.set_title("A. 12-Lead → Lead-I AUROC Attenuation\n(Rhythm Preserved vs Precordial/Ischemic Collapse)", pad=22)
    ax1.grid(axis="x", color=LIGHT_GRAY, lw=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False, fontsize=7.7)

    # Panel B: Relative AUPRC Change (%)
    bar_colors = [RED if k in ("y_mi", "y_lvh") else (AMBER if abs(r) >= 12 else TEAL) for k, r in zip(order, rel_auprc)]
    for yi, k in zip(y, order):
        if k in ("y_mi", "y_lvh"):
            ax2.axhspan(yi - 0.38, yi + 0.38, color=BG_RED, alpha=0.65, zorder=0)
    ax2.barh(y, rel_auprc, height=0.58, color=bar_colors, alpha=0.90, zorder=3)
    ax2.axvline(0, color=SLATE, lw=0.9)

    for yi, r, k in zip(y, rel_auprc, order):
        ax2.text(r - 1.3, yi, f"{r:.1f}%", fontsize=7.5,
                 fontweight="bold" if k in ("y_mi", "y_lvh") else "normal",
                 color=RED if k in ("y_mi", "y_lvh") else INK, ha="right", va="center")

    ax2.set_xlim(-71, 4)
    ax2.set_xlabel("Relative AUPRC Change: Lead-I vs 12-Lead (%)")
    ax2.set_title("B. Relative Precision-Recall (AUPRC) Loss\n(MI Drops −58.0%, LVH Drops −27.6%)", pad=22)
    ax2.grid(axis="x", color=LIGHT_GRAY, lw=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.text(
        0.04, 0.44,
        f"Parallel collapse in comparator\nXResNet1D (descriptive parity):\n• y_mi: {xres['y_mi']['delta_auroc_lead1_minus_12lead']:+.4f} (0.9335 → 0.7395)\n• y_lvh: {xres['y_lvh']['delta_auroc_lead1_minus_12lead']:+.4f} (0.9513 → 0.8683)",
        transform=ax2.transAxes, fontsize=7.3, color=NAVY, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#93C5FD", lw=0.85)
    )

    fig.suptitle(
        "Figure 2. Target-Specific Spatial Attenuation from 12-Lead to Lead-I Across 10 Resting ECG Endpoints (ECG_SEALED_A)",
        fontsize=10.5, fontweight="bold", color=INK, y=1.01
    )
    plt.tight_layout()
    fig.savefig(OUT_P3 / "fig2_lead12_to_lead1_attenuation.png")
    plt.close(fig)


def make_pack03_fig3(p3: dict) -> None:
    comp = p3["ecg_attenuation_and_scope_audit"]["comparator_margin_vs_xresnet1d"]
    cov = p3["ecg_attenuation_and_scope_audit"]["mortality_covariate_increment_audit"]

    order = ["mort_1yr", "y_mi", "y_abnormal", "y_lbbb", "y_lvh", "y_longqt", "y_rbbb", "y_stach", "y_afib", "y_sbrady"]
    labels = {
        "mort_1yr": "1-Yr Mortality",
        "y_mi": "MI",
        "y_abnormal": "Any Abnormal",
        "y_lbbb": "LBBB",
        "y_lvh": "LVH",
        "y_longqt": "Prolonged QT",
        "y_rbbb": "RBBB",
        "y_stach": "Sinus Tachy",
        "y_afib": "AFib",
        "y_sbrady": "Sinus Brady",
    }

    y = np.arange(len(order))
    d12 = [comp["lead12_per_target"][k]["delta_auroc_vs_xresnet1d"] for k in order]
    d1 = [comp["lead1_per_target"][k]["delta_auroc_vs_xresnet1d"] for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.9), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Comparator Margin vs XResNet1D
    bh = 0.36
    ax1.barh(y - bh / 2, d12, height=bh, color=NAVY, label="12-Lead ΔAUROC (Macro-9: +0.0036)", zorder=3)
    ax1.barh(y + bh / 2, d1, height=bh, color=TEAL, alpha=0.85, label="Lead-I ΔAUROC (Macro-9: +0.0042)", zorder=3)
    ax1.axvline(0, color=SLATE, lw=0.9)

    for yi, v12, v1 in zip(y, d12, d1):
        ax1.text(v12 + 0.0004, yi - bh / 2, f"+{v12:.4f}", fontsize=7.0, color=NAVY, va="center")
        ax1.text(v1 + 0.0004, yi + bh / 2, f"+{v1:.4f}", fontsize=7.0, color=TEAL, va="center")

    ax1.set_yticks(y)
    ax1.set_yticklabels([labels[k] for k in order], fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.0245)
    ax1.set_xlabel("AUROC Margin (GALENOS_v42 minus XResNet1D)")
    ax1.set_title("A. Point-Estimate Margins vs XResNet1D\n(Modest Rhythm Margins; Paired CIs Unavailable)", pad=22)
    ax1.grid(axis="x", color=LIGHT_GRAY, lw=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=2, frameon=False, fontsize=7.2)

    # Panel B: 1-Year Mortality Covariate Increment Boundary
    cats = ["Pure 12-Lead\nWaveform\n(0 Demographics)", "12-Lead Waveform\n+ Age & Sex\n(Exploratory)", "Age + Sex Only\nBaseline\n(NOT EVALUATED)"]
    vals = [cov["pure_waveform_12lead_auroc"], cov["waveform_plus_age_sex_auroc"], 0.0]
    x = np.arange(3)
    bars = ax2.bar(x[:2], vals[:2], width=0.52, color=[NAVY, TEAL], zorder=3)

    # 95% CI on pure waveform
    lo = vals[0] - cov["pure_waveform_12lead_ci95"][0]
    hi = cov["pure_waveform_12lead_ci95"][1] - vals[0]
    ax2.errorbar([0], [vals[0]], yerr=[[lo], [hi]], fmt="none", ecolor=INK, elinewidth=1.5, capsize=4.5, zorder=4)

    # Missing baseline placeholder box
    ax2.bar([2], [0.818], width=0.60, facecolor=BG_AMBER, edgecolor=AMBER, lw=1.4, ls="--", zorder=3)
    ax2.text(2, 0.762, "NOT EVALUATED\nIN SEALED RUN\n\nIncremental gain\nover Age + Sex\nNOT established",
             ha="center", va="center", fontsize=6.6, fontweight="bold", color=AMBER, zorder=4)

    ax2.text(0, vals[0] + hi + 0.004, f"{vals[0]:.4f}\n[0.8177–0.8429]\nECE {cov['pure_waveform_12lead_ece_15bin']:.4f}",
             ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=NAVY)
    ax2.text(1, vals[1] + 0.004, f"{vals[1]:.4f}\n(Δ = +{cov['delta_adding_age_sex_to_waveform']:.4f})\nECE {cov['waveform_plus_age_sex_ece_15bin']:.4f}",
             ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=TEAL)

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.8)
    ax2.set_ylim(0.70, 0.90)
    ax2.set_ylabel("1-Year All-Cause Mortality AUROC")
    ax2.set_title("B. 1-Year Mortality Covariate Boundary\n(Demographics-Only Comparator Missing)", pad=22)
    ax2.grid(axis="y", color=LIGHT_GRAY, lw=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Figure 3. Comparator Margins vs XResNet1D and Unverified Demographic Increment for 1-Year Mortality (ECG_SEALED_A)",
        fontsize=10.5, fontweight="bold", color=INK, y=1.01
    )
    plt.tight_layout()
    fig.savefig(OUT_P3 / "fig3_comparator_margins_and_covariate_gap.png")
    plt.close(fig)


# ============================================================================
# PACK #04 FIGURES (Rare Genomics: RARE19-F1 Temporal Failure & ClinGen Blind)
# ============================================================================

def make_pack04_fig1(p4: dict) -> None:
    ts = p4["temporal_phenopacket_counts_verified"]["temporalSplit"]
    gs = p4["rare19_v2_run_summary"]["geneSplitSummary"]
    cm = p4["clingen_blind_3214_exact_tier_matrix_non_patient_variants"]
    rm = p4["rare19_v2_run_summary"]["reportedMetrics"]

    fig, ax = plt.subplots(figsize=(12.2, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.245, 0.985, "A. Temporal Phenotype Ranking Audit (RARE19-F1)",
            fontsize=9.5, fontweight="bold", color=RED, ha="center", va="top")
    ax.text(0.755, 0.985, "B. Blind 20-Gene ClinGen VCEP ACMG-28 Audit",
            fontsize=9.5, fontweight="bold", color=NAVY, ha="center", va="top")
    ax.plot([0.50, 0.50], [0.02, 0.95], color=LIGHT_GRAY, lw=1.1, ls="--", zorder=1)

    # Left column: Temporal Phenopackets
    draw_box(
        ax, 0.015, 0.78, 0.465, 0.155,
        "GA4GH Phenopacket Store Public Corpus (10,377 JSONs)",
        [
            "• Public literature-derived phenopackets (0 raw hospital PHI; 0 LLM egress)",
            f"• Temporal cutoff (2024–2025): {ts['n_total_cases']:,} leakage-free holdout cases",
            "• Evaluated strictly under frozen HPO v2022-12-15 snapshot (Disease+Gene BMA)",
        ],
        fc=BG_SOFT, ec=NAVY, title_color=NAVY, line_step=0.036
    )

    draw_arrow(ax, 0.13, 0.772, 0.13, 0.710)
    draw_arrow(ax, 0.365, 0.772, 0.365, 0.710)

    draw_box(
        ax, 0.015, 0.485, 0.222, 0.215,
        "Absent in 2022 Index",
        [
            f"• {ts['n_absent_from_2022_hpo_post2022_genes']:,} / {ts['n_total_cases']:,} cases",
            "  (63.13% of all cases)",
            "• Structurally unrankable",
            "  under frozen 2022 HPO",
            "• 70.54% of all misses",
        ],
        fc=BG_RED, ec=RED, title_color=RED, title_fs=8.0, body_fs=7.2
    )

    draw_box(
        ax, 0.252, 0.485, 0.228, 0.215,
        "Indexed in 2022 HPO",
        [
            f"• {ts['n_indexed_in_2022_hpo']:,} / {ts['n_total_cases']:,} cases",
            f"• Top-5 hits: {ts['top5_hits']} (28.51%)",
            f"• Top-5 misses: {ts['top5_misses_within_indexed']}",
            "  (71.49% indexed miss)",
            "• 29.46% of all misses",
        ],
        fc=BG_AMBER, ec=AMBER, title_color=AMBER, title_fs=8.0, body_fs=7.2
    )

    draw_arrow(ax, 0.245, 0.477, 0.245, 0.390)

    draw_box(
        ax, 0.015, 0.045, 0.465, 0.335,
        "Temporal Ranking Outcome (RARE19-F1)",
        [
            f"• Overall Top-5 Recall: {ts['top5_recall_all_pct']:.2f}% ({ts['top5_hits']}/{ts['n_total_cases']:,}); Top-1: 8.00%; Top-10: 11.21%",
            f"• Non-leakage-free HPO 2026 reference: {ts['non_leakage_free_hpo_2026_reference_pct']:.2f}% Top-5 (inflation artifact)",
            "• Exact arithmetic miss split (1,677 total misses):",
            "  70.54% frozen-index absence + 29.46% residual phenotype-ranking shortfall",
            "• Author-defined benchmark verdict: FAIL (phenotype-only ranking insufficient",
            "  without live ontology sync and genotype/exome integration)",
        ],
        fc=BG_RED, ec=RED, title_color=RED,
        badge="RARE19-F1: FAIL", badge_fc=RED, title_fs=8.1, body_fs=7.2, line_step=0.041
    )

    # Right column: ClinGen Blind 20-Gene
    draw_box(
        ax, 0.520, 0.78, 0.465, 0.155,
        "ClinGen VCEP Curated Variant Corpus (40 Genes, 8,667 Variants)",
        [
            "• Strictly gene-disjoint 20 dev genes vs 20 unseen blind genes",
            "• Knowledge catalog overlap exclusion: 1,872 evaluated variants removed",
            "• REVEL score scaling calibrated strictly on 20 dev genes only (2.500)",
        ],
        fc=BG_SOFT, ec=TEAL, title_color=TEAL, line_step=0.036
    )

    draw_arrow(ax, 0.635, 0.772, 0.635, 0.710)
    draw_arrow(ax, 0.870, 0.772, 0.870, 0.710)

    draw_box(
        ax, 0.520, 0.485, 0.222, 0.215,
        "20 Dev Genes",
        [
            f"• {gs['devTotalVariants']:,} total variants",
            f"• {gs['devDefinitiveVariants']:,} definitive P/LP/B/LB",
            f"• {gs['devVusVariants']:,} reference VUS",
            f"• Dev AUROC: {rm['dev20GeneAuroc']:.4f}",
            "• GoF guard: GFAP, MYH7",
        ],
        fc=BG_TEAL, ec=TEAL, title_color=TEAL, title_fs=8.0, body_fs=7.2
    )

    draw_box(
        ax, 0.757, 0.485, 0.228, 0.215,
        "20 Blind Genes",
        [
            f"• {gs['blindTotalVariants']:,} total variants",
            f"• {gs['blindDefinitiveVariants']:,} definitive P/LP/B/LB",
            f"• {gs['blindVusVariants']:,} reference VUS",
            "• Never seen in tuning",
            "• GoF guard: MYOC",
        ],
        fc=BG_SOFT, ec=NAVY, title_color=NAVY,
        badge="BLIND SPLIT", badge_fc=NAVY, title_fs=8.0, body_fs=7.2
    )

    draw_arrow(ax, 0.755, 0.477, 0.755, 0.390)

    draw_box(
        ax, 0.520, 0.045, 0.465, 0.335,
        "Blind ACMG-28 & Adversarial Audit Outcome",
        [
            f"• Blind AUROC {rm['blind20GeneAuroc']:.4f} (CI 0.9797–0.9879) vs naive {rm['blind20GeneNaiveBaselineAuroc']:.4f}",
            f"• Binary concordance (≥4 pts): {cm['binary_acmgPoints_ge4_concordance']['rate']*100:.2f}% ({cm['binary_acmgPoints_ge4_concordance']['count']:,}/3,214)",
            f"• Strict 5-tier concordance: {cm['strict_definitive_tier_concordance']['rate']*100:.2f}% ({cm['strict_definitive_tier_concordance']['count']:,}/3,214) due to 29.0% VUS-HOLD",
            "• Severe polarity errors rare: 3/1,324 B/LB → LP (0 P); 26/1,890 P/LP → LB (0 B)",
            "• GoF non-LoF PVS1 fires: 0/40 truth LoF; adversarial interception: 2,500/2,500",
            "• Governance scope: Standard Dry-Lab Audit (0 hospital PHI; clinical sign-off null)",
        ],
        fc=BG_GREEN, ec=GREEN, title_color=GREEN,
        badge="Standard Audit", badge_fc=TEAL, title_fs=8.0, body_fs=7.15, line_step=0.041
    )

    fig.suptitle(
        "Figure 1. Dual-Axis Rare-Disease Audit: Temporal Phenotype Ranking Failure (RARE19-F1) & Blind 20-Gene ACMG-28 Split",
        fontsize=10.6, fontweight="bold", color=INK, y=1.01
    )
    OUT_P4.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_P4 / "fig1_rare19_architecture_and_split_flow.png")
    plt.close(fig)


def make_pack04_fig2(p4: dict) -> None:
    pe = p4["rare19_v2_run_summary"]["phenopacketStoreEvaluation"]
    ts = p4["temporal_phenopacket_counts_verified"]["temporalSplit"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.0), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel A: Recall across 4 regimes
    regimes = [
        "Temporal Holdout\nFrozen HPO 2022\nAll (n = 1,874)",
        "Temporal Holdout\nFrozen HPO 2022\nIndexed (n = 691)",
        "Full Solved Store\nFrozen HPO 2022\n(n = 10,278)",
        "Non-Leakage-Free\nHPO 2026 Ref.\n(n = 1,875)",
    ]
    r1 = [
        pe["temporalHoldout1874"]["top1RecallPct"],
        pe["temporalHoldout1874"]["top1RecallIndexedPct"],
        pe["fullSolvedStore"]["top1RecallPct"],
        pe["contemporaryReanalysis2026"]["top1RecallPct"],
    ]
    r5 = [
        pe["temporalHoldout1874"]["top5RecallPct"],
        pe["temporalHoldout1874"]["top5RecallIndexedPct"],
        pe["fullSolvedStore"]["top5RecallPct"],
        pe["contemporaryReanalysis2026"]["top5RecallPct"],
    ]
    r10 = [
        pe["temporalHoldout1874"]["top10RecallPct"],
        pe["temporalHoldout1874"]["top10RecallIndexedPct"],
        pe["fullSolvedStore"]["top10RecallPct"],
        pe["contemporaryReanalysis2026"]["top10RecallPct"],
    ]

    x = np.arange(len(regimes))
    w = 0.25
    b1 = ax1.bar(x - w, r1, width=w, color=SLATE, label="Top-1 Recall", zorder=3)
    b5 = ax1.bar(x, r5, width=w, color=NAVY, label="Top-5 Recall (Primary)", zorder=3)
    b10 = ax1.bar(x + w, r10, width=w, color=TEAL, label="Top-10 Recall", zorder=3)

    # Highlight leakage-free primary vs non-leakage-free inflation
    ax1.axvspan(2.52, 3.48, color=BG_AMBER, alpha=0.65, zorder=0)
    ax1.text(3.0, 104.0, "Temporal leakage\ninflation (+72.7 pp)", fontsize=7.2, fontweight="bold",
             color=AMBER, ha="center", va="top")

    for xi, v5 in zip(x, r5):
        ax1.text(xi, v5 + 1.6, f"{v5:.1f}%", fontsize=7.4, fontweight="bold", color=NAVY, ha="center", va="bottom")

    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=7.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Phenotype-Only Ranking Recall (%)")
    ax1.set_title("A. Phenotype Recall Across Temporal & Reference Regimes\n(Frozen HPO 2022 vs Non-Leakage-Free HPO 2026)", pad=22)
    ax1.grid(axis="y", color=LIGHT_GRAY, lw=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=3, frameon=False, fontsize=7.4)

    # Panel B: Exact 3-row stacked decomposition
    y_rows = np.array([0, 1, 2])
    row_labels = [
        "All Temporal Cases\n(n = 1,874)",
        "All Top-5 Misses\n(n = 1,677)",
        "Indexed Cases Only\n(n = 691)",
    ]

    # Row 0: Hit 197 (10.51%), Indexed miss 494 (26.36%), Frozen-index absent 1183 (63.13%)
    # Row 1: Hit 0%, Indexed miss 494 (29.46%), Frozen-index absent 1183 (70.54%)
    # Row 2: Hit 197 (28.51%), Indexed miss 494 (71.49%), Absent 0%
    p_hit = [10.51, 0.0, 28.51]
    p_idx_miss = [26.36, 29.46, 71.49]
    p_absent = [63.13, 70.54, 0.0]

    ax2.barh(y_rows, p_hit, height=0.50, color=GREEN, label="Top-5 Hit", zorder=3)
    ax2.barh(y_rows, p_idx_miss, left=p_hit, height=0.50, color=AMBER, label="Residual Indexed Miss", zorder=3)
    ax2.barh(y_rows, p_absent, left=np.array(p_hit) + np.array(p_idx_miss), height=0.50, color=RED, label="Absent in Frozen 2022 HPO", zorder=3)

    # Row 0 labels
    ax2.text(5.2, 0, "197\n10.5%", color="white", fontsize=7.2, fontweight="bold", ha="center", va="center")
    ax2.text(10.51 + 13.18, 0, "494\n(26.4%)", color="white", fontsize=7.4, fontweight="bold", ha="center", va="center")
    ax2.text(10.51 + 26.36 + 31.56, 0, "1,183\n(63.1%)", color="white", fontsize=7.6, fontweight="bold", ha="center", va="center")

    # Row 1 labels
    ax2.text(14.73, 1, "494\n(29.46%)", color="white", fontsize=7.5, fontweight="bold", ha="center", va="center")
    ax2.text(29.46 + 35.27, 1, "1,183 (70.54% of misses)\nFrozen-Index Absence", color="white", fontsize=7.6, fontweight="bold", ha="center", va="center")

    # Row 2 labels
    ax2.text(14.25, 2, "197\n(28.51%)", color="white", fontsize=7.5, fontweight="bold", ha="center", va="center")
    ax2.text(28.51 + 35.75, 2, "494 (71.49% indexed miss)\nAlgorithmic Shortfall", color="white", fontsize=7.6, fontweight="bold", ha="center", va="center")

    ax2.set_yticks(y_rows)
    ax2.set_yticklabels(row_labels, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of Denominator (%)")
    ax2.set_title("B. Exact Arithmetic Miss Decomposition\n(Ontology Index Lag vs Phenotype Ranking Limit)", pad=22)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=3, frameon=False, fontsize=7.1, columnspacing=0.7)

    fig.suptitle(
        "Figure 2. Decomposing Temporal Failure in Phenotype-Only Rare-Disease Ranking (Phenopacket Store, n = 1,874)",
        fontsize=10.6, fontweight="bold", color=INK, y=1.01
    )
    plt.tight_layout()
    fig.savefig(OUT_P4 / "fig2_temporal_failure_decomposition.png")
    plt.close(fig)


def make_pack04_fig3(p4: dict) -> None:
    cm = p4["clingen_blind_3214_exact_tier_matrix_non_patient_variants"]
    rm = p4["rare19_v2_run_summary"]["reportedMetrics"]
    gof = p4["non_lof_gof_pvs1_denominator_verified"]
    syn = p4["synthetic_diagnostic_panel_breakdown_non_patient"]

    plp = cm["truth_PLP_by_engine_tier"]
    blb = cm["truth_BLB_by_engine_tier"]
    n_plp = cm["truth_PLP_n"]
    n_blb = cm["truth_BLB_n"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.0), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: 2x5 Exact ClinGen Blind Tier Distribution (100% stacked horizontal bars)
    tiers = ["P", "LP", "VUS", "LB", "B"]
    t_colors = {"P": "#7F1D1D", "LP": RED, "VUS": AMBER, "LB": TEAL, "B": NAVY}
    t_labels = {"P": "P", "LP": "LP", "VUS": "Engine VUS-HOLD", "LB": "LB", "B": "B"}

    y_pos = np.array([0, 1])
    plp_pct = [plp[t] / n_plp * 100 for t in tiers]
    blb_pct = [blb[t] / n_blb * 100 for t in tiers]

    left_plp = 0.0
    left_blb = 0.0
    for i, t in enumerate(tiers):
        ax1.barh([0], [plp_pct[i]], left=[left_plp], height=0.48, color=t_colors[t], label=t_labels[t], zorder=3)
        ax1.barh([1], [blb_pct[i]], left=[left_blb], height=0.48, color=t_colors[t], zorder=3)
        if plp_pct[i] >= 10.0:
            ax1.text(left_plp + plp_pct[i] / 2, 0, f"{plp[t]}\n({plp_pct[i]:.1f}%)",
                     color="white", fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=4)
        elif plp_pct[i] >= 3.5:
            ax1.text(left_plp + plp_pct[i] / 2, 0, f"{plp[t]}",
                     color="white", fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=4)
            ax1.text(left_plp + plp_pct[i] / 2, -0.34, f"P: {plp[t]} ({plp_pct[i]:.1f}%)",
                     color="#7F1D1D", fontsize=6.9, fontweight="bold", ha="left", va="bottom", zorder=4)
        if blb_pct[i] >= 10.0:
            ax1.text(left_blb + blb_pct[i] / 2, 1, f"{blb[t]}\n({blb_pct[i]:.1f}%)",
                     color="white", fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=4)
        elif blb_pct[i] >= 5.0:
            ax1.text(left_blb + blb_pct[i] / 2, 1, f"{blb[t]}",
                     color="white", fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=4)
            ax1.text(100.0, 0.68, f"B: {blb[t]} ({blb_pct[i]:.1f}%)",
                     color=NAVY, fontsize=6.9, fontweight="bold", ha="right", va="bottom", zorder=4)
        left_plp += plp_pct[i]
        left_blb += blb_pct[i]

    # Callout arrows for rare polarity errors (26 LB undercalls in P/LP; 3 LP overcalls in B/LB)
    ax1.annotate("26 LB undercalls (1.4%)\n0 Benign", xy=(99.3, 0.24), xytext=(80, 0.50),
                 fontsize=7.1, fontweight="bold", color=RED, ha="center",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_RED, edgecolor="#FCA5A5", lw=0.7))
    ax1.annotate("3 LP overcalls (0.2%)\n0 Pathogenic", xy=(0.15, 0.76), xytext=(22, 0.50),
                 fontsize=7.1, fontweight="bold", color=NAVY, ha="center",
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_SOFT, edgecolor="#93C5FD", lw=0.7))

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"ClinGen Truth\nP / LP\n(n = {n_plp:,})", f"ClinGen Truth\nB / LB\n(n = {n_blb:,})"], fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_ylim(1.75, -0.58)
    ax1.set_xlabel("Engine Predicted ACMG-28 Tier Share (%)")
    ax1.set_title("A. Blind 20-Gene 5-Tier ACMG-28 Distribution (n = 3,214)\n(Binary ≥4 pts: 88.02% vs Strict 5-Tier: 70.10%)", pad=22)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=5, frameon=False, fontsize=7.0, columnspacing=0.6, handlelength=1.0)
    ax1.text(
        50, 1.56,
        "Conservative abstention: 932 / 3,214 (29.0%) definitive blind variants placed in algorithmic VUS-HOLD\n"
        "(1,636 ClinGen reference VUS excluded from binary accuracy; engine tiers on reference VUS not persisted)",
        fontsize=7.0, color=AMBER, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_AMBER, edgecolor="#F59E0B", lw=0.8)
    )

    # Panel B: Blind ACMG Discrimination & Guardrail Verification
    metrics_y = np.arange(5)
    m_labels = [
        "Blind 20-Gene AUROC\n(GALENOS ACMG-28)",
        "Blind 20-Gene AUROC\n(Naive Baseline)",
        "Adversarial Interception\n(2,500 / 2,500 Mut.)",
        "GoF PVS1 Non-Fire\n(40 / 40 Truth LoF*)",
        "Synthetic Neg. Spec.\n(233 / 240 Panels)",
    ]
    m_vals = [
        rm["blind20GeneAuroc"] * 100,
        rm["blind20GeneNaiveBaselineAuroc"] * 100,
        rm["adversarialInterceptionPct"],
        100.0,
        syn["blind_negative_specificity_pct"],
    ]
    m_clrs = [NAVY, SLATE, GREEN, TEAL, AMBER]
    m_texts = [
        f"0.9838 [0.9797–0.9879]",
        f"0.9383 (Δ +0.0456)",
        f"100.0% (2,500/2,500)",
        f"100.0% (0/40 fires*)",
        f"97.08% (7 FP ≥ 0.80)",
    ]

    ax2.barh(metrics_y, m_vals, height=0.54, color=m_clrs, alpha=0.90, zorder=3)
    for yi, v, txt in zip(metrics_y, m_vals, m_texts):
        ax2.text(v - 1.5, yi, txt, color="white", fontsize=7.4, fontweight="bold", ha="right", va="center", zorder=4)

    ax2.set_yticks(metrics_y)
    ax2.set_yticklabels(m_labels, fontsize=7.7)
    ax2.invert_yaxis()
    ax2.set_xlim(75, 102)
    ax2.set_xlabel("Score / Rate (%)")
    ax2.set_title("B. Blind Discrimination & Safety Guardrails\n(*LoF-Gene PVS1 FP Rate Not Audited)", pad=22)
    ax2.grid(axis="x", color=LIGHT_GRAY, lw=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Figure 3. Blind 20-Gene ClinGen VCEP 5-Tier Concordance Matrix, Conservative VUS-HOLD, and Safety Guardrails",
        fontsize=10.5, fontweight="bold", color=INK, y=1.01
    )
    plt.tight_layout()
    fig.savefig(OUT_P4 / "fig3_clingen_blind_5tier_matrix_and_safety.png")
    plt.close(fig)


def main() -> int:
    p3 = json.loads(P3_JSON.read_text(encoding="utf-8"))
    p4 = json.loads(P4_JSON.read_text(encoding="utf-8"))

    make_pack03_fig1(p3)
    make_pack03_fig2(p3)
    make_pack03_fig3(p3)

    make_pack04_fig1(p4)
    make_pack04_fig2(p4)
    make_pack04_fig3(p4)

    for p in sorted(list(OUT_P3.glob("*.png")) + list(OUT_P4.glob("*.png"))):
        print(f"FIGURE_OK {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
