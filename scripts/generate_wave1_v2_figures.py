#!/usr/bin/env python3
"""Generate 6 zero-reinference publication figures for GALENOS Wave-1 Journal-Grade v2 packs.

Strictly reads archived P7-sanitized public_aggregate_evidence.json files ONLY.
Zero re-inference on BURNED splits; zero fabricated calibration bin curves (cal_bins=False);
strict P7 small-cell suppression (<10 and complementary masks preserved verbatim).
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
P1_JSON = REPO_ROOT / "verification-packs/pack01-brset-mbrset/public_aggregate_evidence.json"
P2_JSON = REPO_ROOT / "verification-packs/pack02-eicu-62h/public_aggregate_evidence.json"

OUT_P1 = REPO_ROOT / "figures_out/pack01-brset-mbrset"
OUT_P2 = REPO_ROOT / "figures_out/pack02-eicu-62h"

# Colorblind-safe clinical journal palette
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

# Use DejaVu Sans so Unicode arrows (→), minus (−), ×, ≥, Δ render natively with zero missing glyphs
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.8,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.16,
})


def draw_box(ax, x, y, w, h, title, lines, fc=BG_SOFT, ec=NAVY, title_color=NAVY,
             badge=None, badge_fc=RED, lw=1.2, title_fs=8.4, body_fs=7.3, line_step=0.032):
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
            fontsize=6.6, fontweight="bold", color="white",
            va="top", ha="right", zorder=4,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_fc, edgecolor="none")
        )
    cur_y = top_y - 0.038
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
# PACK #01 FIGURES (DR: BRSET -> mBRSET)
# ============================================================================

def make_pack01_fig1(p1: dict) -> None:
    br = p1["brset_replay_p7_sanitized"]
    mb = p1["mbrset_zeroshot_p7_sanitized"]
    ug = mb["ungradable_empty_icdr_audit"]
    e1 = mb["gates"]["E1"]
    e2 = mb["gates"]["E2"]
    e3 = mb["gates"]["E3"]

    fig, ax = plt.subplots(figsize=(12.0, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.245, 0.985, "A. Internal Tabletop Cohort (BRSET 1.0.0 — São Paulo)",
            fontsize=9.3, fontweight="bold", color=NAVY, ha="center", va="top")
    ax.text(0.755, 0.985, "B. Zero-Shot Handheld Cohort (mBRSET v1.0 — Bahia)",
            fontsize=9.3, fontweight="bold", color=TEAL, ha="center", va="top")
    ax.plot([0.50, 0.50], [0.02, 0.95], color=LIGHT_GRAY, lw=1.1, ls="--", zorder=1)

    # Left top box
    draw_box(
        ax, 0.015, 0.78, 0.465, 0.155,
        "BRSET 1.0.0 Source Cohort (Tabletop Retinal Cameras)",
        [
            "• 16,266 color fundus images across 8,524 unique patients",
            "• Two tabletop cameras: Canon CR and NIKON NF5050; specialist ICDR grading",
            "• Partitioned strictly disjoint by patient HMAC and image identifier",
        ],
        fc=BG_SOFT, ec=NAVY, title_color=NAVY, line_step=0.035
    )

    draw_arrow(ax, 0.13, 0.772, 0.13, 0.710)
    draw_arrow(ax, 0.365, 0.772, 0.365, 0.710)

    # Left middle row
    draw_box(
        ax, 0.015, 0.465, 0.222, 0.235,
        "DEV_OPEN (Training)",
        [
            "• 11,388 images / 5,967 pts",
            "• 3-backbone frozen ensemble",
            "  (GALENOS_v4)",
            "• Dev-only Platt calibration",
            "• Frozen 3-trigger HOLD rule",
        ],
        fc=BG_TEAL, ec=TEAL, title_color=TEAL, title_fs=8.1, body_fs=7.2, line_step=0.034
    )

    draw_box(
        ax, 0.252, 0.465, 0.228, 0.235,
        "BRSET Holdout",
        [
            "• 4,878 images / 2,557 pts",
            "• RefDR: 262 (5.37%)",
            "• STDR: 162 images",
            "• Same source clinic pool",
            "• Zero BRSET reserve left",
        ],
        fc=BG_AMBER, ec=AMBER, title_color=AMBER,
        badge="BURNED", badge_fc=AMBER, title_fs=8.1, body_fs=7.2, line_step=0.034
    )

    # Clean dedicated horizontal transfer corridor between y=0.38 and y=0.455
    ax.plot([0.125, 0.125, 0.875, 0.875], [0.457, 0.405, 0.405, 0.457],
            color=NAVY, lw=1.45, ls="--", zorder=3)
    draw_arrow(ax, 0.875, 0.415, 0.875, 0.458, color=NAVY, lw=1.45)
    ax.text(0.50, 0.405,
            "Frozen Weights + Dev Calibration + HOLD Thresholds Transferred Zero-Shot (Zero Target Tuning)",
            fontsize=7.3, fontweight="bold", color=NAVY, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=NAVY, lw=0.9),
            zorder=5)

    draw_arrow(ax, 0.365, 0.457, 0.365, 0.340)

    # Left bottom box
    draw_box(
        ax, 0.015, 0.035, 0.465, 0.295,
        "Internal Audit Outcome (Pre-Locked + Replay)",
        [
            f"• Sealed AUROC {br['parity_vs_sealed_S20261216_5355']['sealed_auroc']:.4f} "
            f"(replay {br['parity_vs_sealed_S20261216_5355']['replayed_auroc']:.4f}); "
            f"O:E {br['calibration_audit']['oe_ratio']:.4f}; ECE {br['calibration_audit']['ece_15bin']:.4f}",
            f"• HOLD rate {br['hold_3x3_and_risk_coverage']['hold_vs_decided_enrichment']['hold_rate']*100:.2f}% "
            f"(599/4,878); forced-error enrichment {br['hold_3x3_and_risk_coverage']['hold_vs_decided_enrichment']['error_rate_ratio_hold_over_decided']:.3f}×",
            "• Device disparity: NIKON 19.07% vs Canon 8.67% (2.20× — FAIL)",
            "• DCA ΔNB vs ConvNeXt: Continuous null; HOLD=Refer −0.0049 to −0.0244",
            "• Governance verdict: HOLD (research-only; no clinical clearance)",
        ],
        fc=BG_AMBER, ec=AMBER, title_color=AMBER,
        badge="Verdict: HOLD", badge_fc=AMBER, title_fs=8.1, body_fs=7.2, line_step=0.044
    )

    # Right top box
    draw_box(
        ax, 0.520, 0.78, 0.465, 0.155,
        "mBRSET v1.0 External Cohort (Handheld Phelcom Eyer)",
        [
            f"• {ug['n_total_mbrset_images']:,} total fundus images (Itabuna Diabetes Campaign, Bahia)",
            "• Dual retina-specialist ICDR grading with senior specialist adjudication",
            "• Pure zero-shot evaluation: zero target labels, tuning, or recalibration",
        ],
        fc=BG_SOFT, ec=TEAL, title_color=TEAL, line_step=0.035
    )

    draw_arrow(ax, 0.635, 0.772, 0.635, 0.710)
    draw_arrow(ax, 0.870, 0.772, 0.870, 0.710)

    # Right middle row
    draw_box(
        ax, 0.520, 0.465, 0.222, 0.235,
        "Ungradable (No ICDR)",
        [
            f"• {ug['n_ungradable_empty_icdr']} images excluded from",
            "  graded ICDR 0–4 primary",
            "• <10 ungradable-only pts",
            "  (small-cell suppressed)",
            f"• {ug['ungradable_routed_to_hold_count']}/{ug['n_ungradable_empty_icdr']} "
            f"({ug['ungradable_routed_to_hold_rate']*100:.1f}%) → HOLD",
        ],
        fc=BG_SOFT, ec=SLATE, title_color=SLATE, title_fs=8.0, body_fs=7.2, line_step=0.034
    )

    draw_box(
        ax, 0.757, 0.465, 0.228, 0.235,
        "Graded Primary",
        [
            f"• {mb['n_images']:,} images / {mb['n_patients']:,} pts",
            f"• {mb['sensitivity_units']['eye_level_max_risk']['n_units']:,} eyes (sensitivity)",
            f"• RefDR: {mb['graded_refdr_pos']} ({mb['graded_refdr_prevalence']*100:.2f}%)",
            f"• STDR: {e3['n_total_stdr']} images",
            "• Single-shot external burn",
        ],
        fc=BG_RED, ec=RED, title_color=RED,
        badge="BURNED", badge_fc=RED, title_fs=8.1, body_fs=7.2, line_step=0.034
    )

    draw_arrow(ax, 0.835, 0.457, 0.835, 0.340)

    # Right bottom box
    draw_box(
        ax, 0.520, 0.035, 0.465, 0.295,
        "External Zero-Shot Outcome (Gates E1–E7)",
        [
            f"• AUROC {e1['auroc']:.4f} (CI {e1['auroc_ci95'][0]:.4f}–{e1['auroc_ci95'][1]:.4f}) "
            f"masks O:E {e1['oe_ratio']:.4f}, ECE {e1['ece_15bin']:.4f} (E1 FAIL)",
            f"• STDR safety breach: {e3['confident_fn_stdr_count_p7']}/{e3['n_total_stdr']} "
            f"(11.22%) confident FN at p=0.5 (E3 FAIL)",
            f"• HOLD {e2['hold_rate']*100:.2f}% (748/4,884): E2 PASS vs pooled, E2b FAIL vs Canon",
            "• DCA ΔNB sign reversal (+0.00695 at pt=5%) driven by under-prediction",
            "• Governance verdict: FAIL (local recalibration mandatory before pilot)",
        ],
        fc=BG_RED, ec=RED, title_color=RED,
        badge="Verdict: FAIL", badge_fc=RED, title_fs=8.1, body_fs=7.2, line_step=0.044
    )

    fig.suptitle(
        "Figure 1. Cohort Partitioning, Leakage Isolation, and Fail-Closed Governance Verdicts (BRSET → mBRSET)",
        fontsize=11.0, fontweight="bold", color=INK, y=1.01
    )
    OUT_P1.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_P1 / "fig1_cohort_split_flow.png")
    plt.close(fig)


def make_pack01_fig2(p1: dict) -> None:
    br_curve = {
        row["threshold_pt"]: row["delta_nb_vs_comparators"]["B2_ConvNeXt_Small_Std"]
        for row in p1["brset_replay_p7_sanitized"]["dca_patient_cluster_bootstrap"]["curve"]
    }
    mb_thr = p1["mbrset_zeroshot_p7_sanitized"]["gates"]["E4"]["by_threshold"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8), sharey=True)

    # Panel A: BRSET
    pts_a = [0.05, 0.10, 0.15, 0.20]
    x_a = np.arange(len(pts_a))
    off = 0.14

    c_a = [br_curve[p]["delta_continuous"] for p in pts_a]
    c_a_lo = [br_curve[p]["delta_continuous"] - br_curve[p]["ci95_continuous"][0] for p in pts_a]
    c_a_hi = [br_curve[p]["ci95_continuous"][1] - br_curve[p]["delta_continuous"] for p in pts_a]

    h_a = [br_curve[p]["delta_hold_eq_act"] for p in pts_a]
    h_a_lo = [br_curve[p]["delta_hold_eq_act"] - br_curve[p]["ci95_hold_eq_act"][0] for p in pts_a]
    h_a_hi = [br_curve[p]["ci95_hold_eq_act"][1] - br_curve[p]["delta_hold_eq_act"] for p in pts_a]

    ax1.axhline(0, color=SLATE, lw=1.0, ls="--", zorder=1)
    ax1.axhspan(-0.032, 0, color=BG_RED, alpha=0.45, zorder=0)
    ax1.axhspan(0, 0.0175, color=BG_GREEN, alpha=0.35, zorder=0)

    ax1.errorbar(x_a - off, c_a, yerr=[c_a_lo, c_a_hi], fmt="o-", color=NAVY,
                 capsize=4, lw=1.8, markersize=6, label="GALENOS_v4 Continuous vs ConvNeXt-Small", zorder=3)
    ax1.errorbar(x_a + off, h_a, yerr=[h_a_lo, h_a_hi], fmt="s-", color=RED,
                 capsize=4, lw=1.8, markersize=6, label="GALENOS_v4 HOLD = Refer vs ConvNeXt-Small", zorder=3)

    for xi, val, lo in zip(x_a + off, h_a, h_a_lo):
        ax1.text(xi, val - lo - 0.0014, f"{val:+.5f}", fontsize=7.2, color=RED,
                 fontweight="bold", ha="center", va="top")
    ax1.text(x_a[0] - off, c_a[0] + c_a_hi[0] + 0.0012, f"{c_a[0]:+.5f}", fontsize=7.2, color=NAVY, ha="center", va="bottom")
    ax1.text(x_a[1] - off, c_a[1] + c_a_hi[1] + 0.0012, f"{c_a[1]:+.5f}", fontsize=7.2, color=NAVY, ha="center", va="bottom")

    ax1.set_xticks(x_a)
    ax1.set_xticklabels([f"{int(p*100)}%" for p in pts_a])
    ax1.set_xlabel("Decision Threshold Probability ($p_t$)")
    ax1.set_ylabel("Net-Benefit Difference ($\\Delta$NB vs ConvNeXt-Small)")
    ax1.set_title("A. Internal Tabletop (BRSET, n = 4,878; Prev 5.37%)\nWell-Calibrated (O:E = 0.9621, ECE = 0.0057)", pad=8)
    ax1.set_ylim(-0.032, 0.0175)
    ax1.grid(axis="y", color=LIGHT_GRAY, lw=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY)
    ax1.text(0.98, 0.94, "Escalating HOLD harms NB\nunder low prevalence & tight calibration",
             transform=ax1.transAxes, fontsize=7.4, color=RED, ha="right", va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#FCA5A5", lw=0.8))

    # Panel B: mBRSET
    pts_b_keys = ["0.05", "0.10", "0.20"]
    x_b = np.arange(len(pts_b_keys))

    c_b = [mb_thr[k]["delta_continuous"] for k in pts_b_keys]
    c_b_lo = [mb_thr[k]["delta_continuous"] - mb_thr[k]["ci95_continuous"][0] for k in pts_b_keys]
    c_b_hi = [mb_thr[k]["ci95_continuous"][1] - mb_thr[k]["delta_continuous"] for k in pts_b_keys]

    h_b = [mb_thr[k]["delta_hold_refer"] for k in pts_b_keys]
    h_b_lo = [mb_thr[k]["delta_hold_refer"] - mb_thr[k]["ci95_hold_refer"][0] for k in pts_b_keys]
    h_b_hi = [mb_thr[k]["ci95_hold_refer"][1] - mb_thr[k]["delta_hold_refer"] for k in pts_b_keys]

    ax2.axhline(0, color=SLATE, lw=1.0, ls="--", zorder=1)
    ax2.axhspan(-0.032, 0, color=BG_RED, alpha=0.45, zorder=0)
    ax2.axhspan(0, 0.0175, color=BG_GREEN, alpha=0.35, zorder=0)

    ax2.errorbar(x_b - off, c_b, yerr=[c_b_lo, c_b_hi], fmt="o-", color=NAVY,
                 capsize=4, lw=1.8, markersize=6, label="GALENOS_v4 Continuous vs ConvNeXt-Small", zorder=3)
    ax2.errorbar(x_b + off, h_b, yerr=[h_b_lo, h_b_hi], fmt="s-", color=TEAL,
                 capsize=4, lw=1.8, markersize=6, label="GALENOS_v4 HOLD = Refer vs ConvNeXt-Small", zorder=3)

    for xi, val, hi in zip(x_b + off, h_b, h_b_hi):
        ax2.text(xi, val + hi + 0.0012, f"{val:+.5f}",
                 fontsize=7.3, color=TEAL, fontweight="bold", ha="center", va="bottom")
    for xi, val, lo in zip(x_b - off, c_b, c_b_lo):
        ax2.text(xi, val - lo - 0.0014, f"{val:+.5f}",
                 fontsize=7.2, color=NAVY, ha="center", va="top")

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(["5%", "10%", "20%"])
    ax2.set_xlabel("Decision Threshold Probability ($p_t$)")
    ax2.set_title("B. External Handheld (mBRSET, n = 4,884; Prev 17.65%)\nSeverely Under-Predicted (O:E = 1.9123; Pre-DCA Gate FAIL)", pad=8)
    ax2.grid(axis="y", color=LIGHT_GRAY, lw=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY)
    ax2.text(0.98, 0.23, "Sign reversal (+0.00695 at pt=5%)\nreflects forced-referral offset of\nO:E = 1.9123 downward drift — NOT\nsuperior calibrated discrimination",
             transform=ax2.transAxes, fontsize=7.3, color=AMBER, ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.32", facecolor=BG_AMBER, edgecolor="#F59E0B", lw=0.9))

    fig.suptitle(
        "Figure 2. Cross-Cohort Sign Reversal in Decision-Curve Net-Benefit Difference (2,000 Patient-Cluster Bootstrap 95% CIs)",
        fontsize=10.6, fontweight="bold", color=INK, y=1.02
    )
    plt.tight_layout()
    fig.savefig(OUT_P1 / "fig2_dca_cross_cohort_reversal.png")
    plt.close(fig)


def make_pack01_fig3(p1: dict) -> None:
    br = p1["brset_replay_p7_sanitized"]
    mb = p1["mbrset_zeroshot_p7_sanitized"]
    cam = br["subgroup_shift_audit"]["camera"]
    br_enr = br["hold_3x3_and_risk_coverage"]["hold_vs_decided_enrichment"]
    mb_enr = mb["gates"]["E5"]["hold_3x3"]["hold_vs_decided_enrichment"]
    e2 = mb["gates"]["E2"]
    e3 = mb["gates"]["E3"]
    stdr_bd = e3["stdr_breakdown_p7"]

    fig = plt.figure(figsize=(11.8, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.05, 1.0], wspace=0.28, hspace=0.58)
    ax_cam = fig.add_subplot(gs[:, 0])
    ax_enr = fig.add_subplot(gs[0, 1])
    ax_stdr = fig.add_subplot(gs[1, 1])

    # Left panel: Camera & Cohort HOLD disparity
    labels = [
        "BRSET\nCanon CR\n(n = 3,184)",
        "BRSET\nPooled\n(n = 4,878)",
        "mBRSET\nPhelcom Eyer\n(n = 4,884)",
        "BRSET\nNIKON NF5050\n(n = 1,694)",
    ]
    rates = [
        cam["Canon CR"]["hold_rate"] * 100,
        br_enr["hold_rate"] * 100,
        e2["hold_rate"] * 100,
        cam["NIKON NF5050"]["hold_rate"] * 100,
    ]
    colors = [NAVY, SLATE, AMBER, RED]
    x = np.arange(len(labels))
    bars = ax_cam.bar(x, rates, width=0.54, color=colors, edgecolor="white", lw=0.8, zorder=3)

    mb_lo = (e2["hold_rate"] - e2["hold_rate_ci95"][0]) * 100
    mb_hi = (e2["hold_rate_ci95"][1] - e2["hold_rate"]) * 100
    ax_cam.errorbar([2], [rates[2]], yerr=[[mb_lo], [mb_hi]], fmt="none", ecolor=INK,
                    elinewidth=1.4, capsize=4, zorder=4)

    # Reference caps with non-overlapping clean left-side pill callouts
    ax_cam.axhline(13.00, color=AMBER, lw=1.2, ls="--", zorder=2)
    ax_cam.axhline(18.42, color=RED, lw=1.2, ls=":", zorder=2)

    ax_cam.text(-0.42, 14.3, "1.5× Canon cap (13.00%)\nmBRSET E2b FAIL",
                fontsize=7.1, color=AMBER, fontweight="bold", ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_AMBER, edgecolor="#F59E0B", lw=0.7), zorder=5)
    ax_cam.text(-0.42, 19.6, "1.5× Pooled cap (18.42%)\nNIKON 2.20× FAIL",
                fontsize=7.1, color=RED, fontweight="bold", ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_RED, edgecolor="#FCA5A5", lw=0.7), zorder=5)

    # Bar value labels cleanly positioned (12.28% inside bar top so never touches 13.00% line!)
    ax_cam.text(0, rates[0] + 0.45, f"{rates[0]:.2f}%", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", color=NAVY)
    ax_cam.text(1, rates[1] - 1.35, f"{rates[1]:.2f}%", ha="center", va="top",
                fontsize=7.9, fontweight="bold", color="white", zorder=5)
    ax_cam.text(2, rates[2] + mb_hi + 0.45, f"{rates[2]:.2f}%\n[14.1–16.6%]",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=AMBER,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88), zorder=5)
    ax_cam.text(3, rates[3] + 0.45, f"{rates[3]:.2f}%\n(2.20× Canon)",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=RED)

    ax_cam.set_xticks(x)
    ax_cam.set_xticklabels(labels, fontsize=7.8)
    ax_cam.set_xlim(-0.55, 3.55)
    ax_cam.set_ylim(0, 26.2)
    ax_cam.set_ylabel("Abstention (HOLD) Rate (%)")
    ax_cam.set_title("A. Abstention Disparity Across Camera Systems\n(Confounded Across Device, Site & Population)", pad=8)
    ax_cam.grid(axis="y", color=LIGHT_GRAY, lw=0.6)
    ax_cam.spines["top"].set_visible(False)
    ax_cam.spines["right"].set_visible(False)

    # Top-right: Selective Error Enrichment Ratio
    y_e = np.array([1, 0])
    ratios = [
        br_enr["error_rate_ratio_hold_over_decided"],
        mb_enr["error_rate_ratio_hold_over_decided"],
    ]
    lo_e = [
        ratios[0] - br_enr["error_rate_ratio_cluster_ci95"][0],
        ratios[1] - mb_enr["error_rate_ratio_cluster_ci95"][0],
    ]
    hi_e = [
        br_enr["error_rate_ratio_cluster_ci95"][1] - ratios[0],
        mb_enr["error_rate_ratio_cluster_ci95"][1] - ratios[1],
    ]
    ax_enr.axvline(1.0, color=SLATE, lw=1.0, ls="--")
    ax_enr.axvline(3.0, color=GREEN, lw=1.1, ls=":")
    ax_enr.errorbar(ratios, y_e, xerr=[lo_e, hi_e], fmt="D", color=NAVY, ecolor=NAVY,
                    elinewidth=2.0, capsize=4, markersize=6.5, zorder=3)
    ax_enr.text(ratios[0] + 0.15, 1.28,
                f"4.94× (95% CI {br_enr['error_rate_ratio_cluster_ci95'][0]:.2f}–{br_enr['error_rate_ratio_cluster_ci95'][1]:.2f})",
                fontsize=7.5, fontweight="bold", color=NAVY, ha="center")
    ax_enr.text(3.22, 0.28,
                f"3.99× (95% CI {mb_enr['error_rate_ratio_cluster_ci95'][0]:.2f}–{mb_enr['error_rate_ratio_cluster_ci95'][1]:.2f})",
                fontsize=7.5, fontweight="bold", color=TEAL, ha="left")
    ax_enr.text(2.85, -0.45, "3.0× target", fontsize=7.0, color=GREEN, fontweight="bold", ha="right")
    ax_enr.set_yticks(y_e)
    ax_enr.set_yticklabels(["BRSET\n(Internal)", "mBRSET\n(Zero-Shot)"], fontsize=8.0)
    ax_enr.set_xlim(0.5, 8.2)
    ax_enr.set_ylim(-0.60, 1.72)
    ax_enr.set_xlabel("Forced-Error Enrichment Ratio (HOLD / Decided)")
    ax_enr.set_title("B. Selective Error Enrichment (Preserved Under Shift)", pad=6)
    ax_enr.grid(axis="x", color=LIGHT_GRAY, lw=0.6)
    ax_enr.spines["top"].set_visible(False)
    ax_enr.spines["right"].set_visible(False)

    # Bottom-right: mBRSET STDR Disposition (n = 294) + Calibration collapse strip
    dp = stdr_bd["decided_positive"]
    ha = stdr_bd["hold_abstained"]
    fn = stdr_bd["confident_fn"]
    tot = e3["n_total_stdr"]
    p_dp, p_ha, p_fn = dp / tot * 100, ha / tot * 100, fn / tot * 100

    ax_stdr.barh([0], [p_dp], color=NAVY, height=0.46, label=f"Decided Pos: {dp} ({p_dp:.1f}%)")
    ax_stdr.barh([0], [p_ha], left=[p_dp], color=AMBER, height=0.46, label=f"HOLD Abstained: {ha} ({p_ha:.1f}%)")
    ax_stdr.barh([0], [p_fn], left=[p_dp + p_ha], color=RED, height=0.46, label=f"Confident FN: {fn} ({p_fn:.1f}%)")

    ax_stdr.text(p_dp / 2, 0, f"{dp}\n({p_dp:.1f}%)", color="white", fontsize=7.8, fontweight="bold", ha="center", va="center")
    ax_stdr.text(p_dp + p_ha / 2, 0, f"{ha}\n({p_ha:.1f}%)", color="white", fontsize=7.8, fontweight="bold", ha="center", va="center")
    ax_stdr.text(p_dp + p_ha + p_fn / 2, 0, f"{fn}\n(11.2%)", color="white", fontsize=7.3, fontweight="bold", ha="center", va="center")

    ax_stdr.set_xlim(0, 100)
    ax_stdr.set_ylim(-0.92, 0.82)
    ax_stdr.set_yticks([])
    ax_stdr.set_xlabel("Share of mBRSET Sight-Threatening DR Images (n = 294, p = 0.5)")
    ax_stdr.set_title("C. Zero-Shot STDR Safety Failure (Gate E3 = FAIL) & Calibration Shift", pad=10)
    ax_stdr.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, fontsize=6.7,
                   frameon=False, handlelength=1.0, columnspacing=0.6)
    ax_stdr.text(
        50, -0.66,
        "Calibration Collapse (BRSET → mBRSET):  O:E 0.9621 → 1.9123  |  ECE 0.0057 → 0.0842  |  CITL −0.18 → +2.24",
        fontsize=6.9, fontweight="bold", color=RED, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_RED, edgecolor="#FCA5A5", lw=0.8)
    )
    ax_stdr.spines["top"].set_visible(False)
    ax_stdr.spines["right"].set_visible(False)
    ax_stdr.spines["left"].set_visible(False)

    fig.suptitle(
        "Figure 3. Device-Stratified Abstention Disparity, Selective Error Enrichment, and Zero-Shot STDR Safety Breakdown",
        fontsize=10.6, fontweight="bold", color=INK, y=1.01
    )
    fig.savefig(OUT_P1 / "fig3_device_disparity_and_safety_audit.png")
    plt.close(fig)


# ============================================================================
# PACK #02 FIGURES (ICU: MIMIC-IV -> eICU-CRD 62 Hospitals)
# ============================================================================

def make_pack02_fig1(p2: dict) -> None:
    ih = p2["eicu_replay_p7_sanitized"]["endpoints"]["InHospital_Mortality_24h"]
    ic = p2["eicu_replay_p7_sanitized"]["endpoints"]["ICU_Mortality_24h"]

    fig, ax = plt.subplots(figsize=(12.2, 6.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.24, 0.985, "A. Single-Center Development (MIMIC-IV v3.1 — BIDMC)",
            fontsize=10.2, fontweight="bold", color=NAVY, ha="center", va="top")
    ax.text(0.76, 0.985, "B. Hospital-Disjoint Multi-Center Transfer (eICU-CRD v2.0)",
            fontsize=10.2, fontweight="bold", color=TEAL, ha="center", va="top")
    ax.plot([0.50, 0.50], [0.02, 0.95], color=LIGHT_GRAY, lw=1.1, ls="--", zorder=1)

    # Left top
    draw_box(
        ax, 0.015, 0.78, 0.465, 0.155,
        "MIMIC-IV v3.1 Source Cohort & Leakage Isolation",
        [
            "• BIDMC academic ICU admissions (2008–2022; adult ≥18y, ICU LOS ≥24h)",
            "• 7-release BIDMC isolation: 0/293 official MIMIC-CXR test subjects in dev",
            "• Excluded: internal holdout (9,712), MIMIC-III (barred), post-outcome notes",
        ],
        fc=BG_SOFT, ec=NAVY, title_color=NAVY, line_step=0.035
    )

    draw_arrow(ax, 0.13, 0.772, 0.13, 0.715)
    draw_arrow(ax, 0.365, 0.772, 0.365, 0.715)

    # Left middle
    draw_box(
        ax, 0.015, 0.515, 0.222, 0.192,
        "DEV_TRAIN (5-Fold)",
        [
            "• 51,835 ICU stays",
            "• 37,941 unique subjects",
            "• Stream-dropout aug.",
            "  (0.85) + ag_calc feature",
        ],
        fc=BG_TEAL, ec=TEAL, title_color=TEAL, title_fs=8.0, body_fs=7.2, line_step=0.034
    )

    draw_box(
        ax, 0.252, 0.515, 0.228, 0.192,
        "DEV_VAL (Calibration)",
        [
            "• 11,223 ICU stays",
            "• 8,305 unique subjects",
            "• Zero subject overlap",
            "• Platt stacking + HOLD",
        ],
        fc=BG_SOFT, ec=NAVY, title_color=NAVY, title_fs=8.0, body_fs=7.2, line_step=0.034
    )

    draw_arrow(ax, 0.245, 0.507, 0.245, 0.415)

    # Left bottom
    draw_box(
        ax, 0.015, 0.035, 0.465, 0.372,
        "Frozen 4-Family Ensemble (GALENOS_v42)",
        [
            "• 4 model families (LightGBM, XGBoost, CatBoost, Tabular ResNet)",
            "  trained strictly on MIMIC-IV DEV_TRAIN with 5-fold subject grouping",
            "• Out-of-fold Platt alignment + ridge meta-stacking + variance HOLD rule",
            "• Feature shift design informed by eICU EXT_DEV_SHIFT (82 separate hosp.)",
            "• ZERO target-hospital labels from SEALED_BUCKET_B used in training or",
            "  calibration (verified programmatically against forbidden-eval allowlist)",
            "• Non-author automated grader selected SEALED_BUCKET_B post-seal for",
            "  single-shot evaluation with zero iterative tuning against outcomes",
        ],
        fc=BG_SOFT, ec=NAVY, title_color=NAVY, title_fs=8.3, body_fs=7.15, line_step=0.038
    )

    # Right top
    draw_box(
        ax, 0.520, 0.78, 0.465, 0.155,
        "eICU-CRD v2.0 (208 US Hospitals, 2014–2015)",
        [
            "• Pre-seal hospital-disjoint 3-way split (3,017 multi-hospital pts removed",
            "  from dev-shift split); adult ≥18y and ICU LOS ≥24h landmark criteria",
            "• Co-primary endpoints: 24h-landmark In-Hospital and ICU Mortality",
        ],
        fc=BG_SOFT, ec=TEAL, title_color=TEAL, line_step=0.035
    )

    draw_arrow(ax, 0.592, 0.772, 0.592, 0.715)
    draw_arrow(ax, 0.753, 0.772, 0.753, 0.715)
    draw_arrow(ax, 0.913, 0.772, 0.913, 0.715)

    # Right middle 3 buckets
    draw_box(
        ax, 0.520, 0.505, 0.144, 0.202,
        "EXT_DEV_SHIFT",
        [
            "• 82 hospitals",
            "• Feature shift",
            "  design & pre-",
            "  seal readiness",
        ],
        fc=BG_SOFT, ec=SLATE, title_color=SLATE, title_fs=7.4, body_fs=7.0, line_step=0.034
    )

    draw_box(
        ax, 0.678, 0.505, 0.150, 0.202,
        "Bucket B",
        [
            "• 62 unseen h.",
            "• 45,036 stays",
            "• 35,722 pts",
            "• Scored once",
        ],
        fc=BG_AMBER, ec=AMBER, title_color=AMBER,
        badge="BURNED", badge_fc=AMBER, title_fs=7.5, body_fs=7.0, line_step=0.034
    )

    draw_box(
        ax, 0.842, 0.505, 0.143, 0.202,
        "Bucket A",
        [
            "• 60,254 stays",
            "• 43,603 pts",
            "• h P7-masked",
            "• Zero access",
        ],
        fc=BG_GREEN, ec=GREEN, title_color=GREEN,
        badge="RESERVE", badge_fc=GREEN, title_fs=7.5, body_fs=7.0, line_step=0.034
    )

    # Dedicated transfer corridor between left-bottom top-right and Bucket B bottom (y=0.448)
    ax.plot([0.39, 0.39, 0.71, 0.71], [0.408, 0.455, 0.455, 0.497],
            color=NAVY, lw=1.45, ls="--", zorder=3)
    draw_arrow(ax, 0.71, 0.465, 0.71, 0.498, color=NAVY, lw=1.45)
    ax.text(0.55, 0.455, "Frozen Transfer (Zero Bucket B Labels)",
            fontsize=7.0, fontweight="bold", color=NAVY, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=NAVY, lw=0.85),
            zorder=5)

    draw_arrow(ax, 0.785, 0.497, 0.785, 0.415)

    # Right bottom
    draw_box(
        ax, 0.520, 0.035, 0.465, 0.372,
        "62-Hospital Audit (PASS 2 / FAIL 2)",
        [
            f"• Pooled PASS: InHosp AUROC {ih['parity_vs_sealed_S20261216_5355']['sealed_auroc']:.4f} "
            f"(ECE {ih['calibration_audit']['ece_15bin']:.4f}); ICU {ic['parity_vs_sealed_S20261216_5355']['sealed_auroc']:.4f} "
            f"(ECE {ic['calibration_audit']['ece_15bin']:.4f})",
            "• Continuous DCA PASS: +0.0060 to +0.0115 ΔNB vs APACHE IVa (pt=5–30%)",
            "• Regional FAIL: West InHosp rank reversal (−0.0169 vs APACHE IVa)",
            "  & calibration slope 0.7527 (<0.80); Midwest ICU O:E 0.6986 (<0.80)",
            "• Selective Prediction FAIL: ICU HOLD error enrichment 0.947×",
            "  (CI 0.806–1.099); HOLD=Act causes severe NB harm → claim WITHDRAWN",
            "• Governance verdict: HOLD (regional transportability unresolved)",
        ],
        fc=BG_AMBER, ec=AMBER, title_color=AMBER,
        badge="Track Verdict: HOLD", badge_fc=AMBER, title_fs=8.1, body_fs=7.15, line_step=0.041
    )

    fig.suptitle(
        "Figure 1. Cross-Institutional Cohort Partitioning, Leakage Isolation, and 62-Hospital Audit Verdict (MIMIC-IV → eICU-CRD)",
        fontsize=10.8, fontweight="bold", color=INK, y=1.01
    )
    OUT_P2.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_P2 / "fig1_multihospital_partition_flow.png")
    plt.close(fig)


def make_pack02_fig2(p2: dict) -> None:
    endpoints = p2["eicu_replay_p7_sanitized"]["endpoints"]
    pts = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    x = np.arange(len(pts))
    off = 0.14

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0), sharey=True)
    specs = [
        ("InHospital_Mortality_24h", "A. In-Hospital Mortality (24h Landmark)\nAPACHE IVa Matched Subset (n = 34,210; Prev 8.99%)"),
        ("ICU_Mortality_24h", "B. ICU Mortality (24h Landmark)\nAPACHE IVa Matched Subset (n = 36,675; Prev 5.04%)"),
    ]

    for ax, (ep_key, title) in zip(axes, specs):
        curve = {
            r["threshold_pt"]: r["delta_nb_vs_comparators"]["APACHE_IVa"]
            for r in endpoints[ep_key]["dca_apache4a_matched_subset"]["curve"]
        }
        c_y = [curve[p]["delta_continuous"] for p in pts]
        c_lo = [curve[p]["delta_continuous"] - curve[p]["ci95_continuous"][0] for p in pts]
        c_hi = [curve[p]["ci95_continuous"][1] - curve[p]["delta_continuous"] for p in pts]

        h_y = [curve[p]["delta_hold_eq_act"] for p in pts]
        h_lo = [curve[p]["delta_hold_eq_act"] - curve[p]["ci95_hold_eq_act"][0] for p in pts]
        h_hi = [curve[p]["ci95_hold_eq_act"][1] - curve[p]["delta_hold_eq_act"] for p in pts]

        ax.axhline(0, color=SLATE, lw=1.0, ls="--", zorder=1)
        ax.axhspan(-0.102, 0, color=BG_RED, alpha=0.40, zorder=0)
        ax.axhspan(0, 0.028, color=BG_GREEN, alpha=0.35, zorder=0)

        ax.errorbar(x - off, c_y, yerr=[c_lo, c_hi], fmt="o-", color=NAVY,
                    capsize=3.8, lw=1.9, markersize=5.8, label="GALENOS_v42 Continuous vs APACHE IVa", zorder=3)
        ax.errorbar(x + off, h_y, yerr=[h_lo, h_hi], fmt="s-", color=RED,
                    capsize=3.8, lw=1.9, markersize=5.8, label="Simulated HOLD = Act vs APACHE IVa", zorder=3)

        ax.text(x[0] - off, c_y[0] + c_hi[0] + 0.0028, f"{c_y[0]:+.4f}", fontsize=7.3, color=NAVY, fontweight="bold", ha="center")
        ax.text(x[4] - off, c_y[4] + c_hi[4] + 0.0028, f"{c_y[4]:+.4f}", fontsize=7.3, color=NAVY, fontweight="bold", ha="center")
        ax.text(x[1] + off, h_y[1] - h_lo[1] - 0.0040, f"{h_y[1]:+.4f}", fontsize=7.3, color=RED, fontweight="bold", ha="center", va="top")
        ax.text(x[5] + off - 0.14, h_y[5] - h_lo[5] - 0.0042, f"{h_y[5]:+.4f}", fontsize=7.3, color=RED, fontweight="bold", ha="center", va="top")

        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(p*100)}%" for p in pts])
        ax.set_xlabel("Decision Threshold Probability ($p_t$)")
        ax.set_title(title, pad=8)
        ax.set_ylim(-0.102, 0.028)
        ax.grid(axis="y", color=LIGHT_GRAY, lw=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY)

    axes[0].set_ylabel("Net-Benefit Difference ($\\Delta$NB vs APACHE IVa)")
    # Placed cleanly in completely empty lower-left-middle quadrant (zero line crossing!)
    axes[0].text(0.03, 0.42,
                 "Continuous calibrated probabilities\noutperform APACHE IVa across all $p_t$\n(entire 95% hospital-cluster CI > 0)",
                 transform=axes[0].transAxes, fontsize=7.4, color=NAVY, ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#93C5FD", lw=0.85))
    axes[1].text(0.03, 0.40,
                 "ICU HOLD error enrichment = 0.947×\n(95% CI 0.806–1.099): escalating\nabstentions causes severe NB harm;\nsafety-net claim WITHDRAWN",
                 transform=axes[1].transAxes, fontsize=7.4, color=RED, ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.32", facecolor=BG_RED, edgecolor="#FCA5A5", lw=0.9))

    fig.suptitle(
        "Figure 2. Hospital-Clustered Decision-Curve Utility vs APACHE IVa: Continuous Benefit vs Simulated HOLD = Act Harm (2,000 Draws)",
        fontsize=10.5, fontweight="bold", color=INK, y=1.02
    )
    plt.tight_layout()
    fig.savefig(OUT_P2 / "fig2_dca_continuous_vs_hold_act.png")
    plt.close(fig)


def make_pack02_fig3(p2: dict) -> None:
    ih = p2["eicu_replay_p7_sanitized"]["endpoints"]["InHospital_Mortality_24h"]
    ic = p2["eicu_replay_p7_sanitized"]["endpoints"]["ICU_Mortality_24h"]
    reg_ih = ih["regional_diagnostic_galenos_vs_apache4a"]
    reg_ic = ic["regional_diagnostic_galenos_vs_apache4a"]
    miss = ih["west_vs_non_west_top15_missingness_deltas"][:6]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.4), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Regional matched AUROC + Calibration Slope
    order = ["Northeast", "South", "Midwest", "Unknown", "West"]
    y = np.arange(len(order))
    h_labels = {
        "Northeast": "Northeast\n(<10 hosp; P7)",
        "South": "South\n(hosp masked; P7)",
        "Midwest": "Midwest\n(20 hospitals)",
        "Unknown": "Unknown\n(<10 hosp; P7)",
        "West": "West\n(13 hospitals)",
    }

    gal_auc = [reg_ih[r]["galenos_auroc_apache4a_subset"] for r in order]
    apa_auc = [reg_ih[r]["apache4a_auroc_same_subset"] for r in order]
    slopes = [reg_ih[r]["calibration"]["calibration_slope"] for r in order]
    deltas = [reg_ih[r]["delta_galenos_minus_apache4a"] for r in order]

    for yi, g, a, d, r in zip(y, gal_auc, apa_auc, deltas, order):
        line_c = RED if d < 0 else TEAL
        ax1.plot([a, g], [yi, yi], color=line_c, lw=2.6, zorder=2)
        if r == "West":
            ax1.axhspan(yi - 0.36, yi + 0.36, color=BG_RED, alpha=0.65, zorder=0)

    ax1.scatter(apa_auc, y, color=SLATE, s=64, marker="s", label="APACHE IVa (matched subset)", zorder=4)
    ax1.scatter(gal_auc, y, color=NAVY, s=72, marker="o", label="GALENOS_v42 (matched subset)", zorder=5)

    for yi, g, a, d, sl, r in zip(y, gal_auc, apa_auc, deltas, slopes, order):
        right_x = max(g, a) + 0.0045
        clr = RED if d < 0 else NAVY
        slope_tag = f"slope {sl:.2f} FAIL" if sl < 0.80 else f"slope {sl:.2f}"
        ax1.text(right_x, yi, f"{d:+.4f}  ({slope_tag})", fontsize=7.5,
                 fontweight="bold" if r == "West" else "normal", color=clr, va="center", ha="left")

    ax1.set_yticks(y)
    ax1.set_yticklabels([h_labels[r] for r in order], fontsize=8.0)
    ax1.set_ylim(5.05, -0.60)  # Extra bottom space strictly for Midwest ICU callout
    ax1.set_xlim(0.815, 0.966)
    ax1.set_xlabel("Matched-Subset In-Hospital Mortality AUROC")
    ax1.set_title("A. Regional Transportability (In-Hospital AUROC & Slope)\nWest Rank Reversal (−0.0169) & Calibration Collapse", pad=22)
    ax1.grid(axis="x", color=LIGHT_GRAY, lw=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=2, frameon=False, fontsize=7.6)

    mw_oe = reg_ic["Midwest"]["calibration"]["oe_ratio"]
    ax1.text(0.50, 0.045,
             f"Additional regional calibration FAIL: Midwest ICU O:E = {mw_oe:.4f} (<0.80 floor)",
             transform=ax1.transAxes, fontsize=7.2, color=AMBER, fontweight="bold", ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_AMBER, edgecolor="#F59E0B", lw=0.85))

    # Panel B: Top 6 West vs Non-West Missingness Shifts
    feat_names = {
        "gcs_motor_min": "GCS Motor (min)",
        "urine_24h_ml": "Urine Output (24h)",
        "urine_first6h_ml": "Urine Output (first 6h)",
        "gcs_min": "GCS Total (min)",
        "gcs_max": "GCS Total (max)",
        "gcs_last": "GCS Total (last)",
    }
    ym = np.arange(len(miss))
    w_rates = [m["west_missing_rate"] * 100 for m in miss]
    nw_rates = [m["non_west_missing_rate"] * 100 for m in miss]
    d_pp = [m["delta_west_minus_non_west"] * 100 for m in miss]
    f_lbl = [feat_names.get(m["feature"], m["feature"]) for m in miss]

    bh = 0.34
    ax2.barh(ym - bh / 2, w_rates, height=bh, color=RED, alpha=0.88, label="West Region (13 hospitals)", zorder=3)
    ax2.barh(ym + bh / 2, nw_rates, height=bh, color=SLATE, alpha=0.72, label="Non-West Regions (49 hospitals)", zorder=3)

    for yi, wr, dp in zip(ym, w_rates, d_pp):
        ax2.text(wr + 1.4, yi - bh / 2, f"{wr:.1f}% (+{dp:.1f} pp)",
                 fontsize=7.5, fontweight="bold", color=RED, va="center", ha="left")
    for yi, nwr in zip(ym, nw_rates):
        ax2.text(nwr + 1.4, yi + bh / 2, f"{nwr:.1f}%",
                 fontsize=7.2, color=SLATE, va="center", ha="left")

    ax2.set_yticks(ym)
    ax2.set_yticklabels(f_lbl, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Feature Missingness Rate (%)")
    ax2.set_title("B. Top 6 West vs Non-West Charting Missingness Shifts\n(Candidate Descriptive Mechanism — Not Proven Causation)", pad=22)
    ax2.grid(axis="x", color=LIGHT_GRAY, lw=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=2, frameon=False, fontsize=7.6)

    fig.suptitle(
        "Figure 3. Regional Transportability Breakdown and Co-Occurring Charting Missingness in eICU-CRD (62 Unseen Hospitals)",
        fontsize=10.6, fontweight="bold", color=INK, y=1.01
    )
    plt.tight_layout()
    fig.savefig(OUT_P2 / "fig3_regional_transportability_and_missingness.png")
    plt.close(fig)


def main() -> int:
    p1 = json.loads(P1_JSON.read_text(encoding="utf-8"))
    p2 = json.loads(P2_JSON.read_text(encoding="utf-8"))

    make_pack01_fig1(p1)
    make_pack01_fig2(p1)
    make_pack01_fig3(p1)

    make_pack02_fig1(p2)
    make_pack02_fig2(p2)
    make_pack02_fig3(p2)

    for p in sorted(list(OUT_P1.glob("*.png")) + list(OUT_P2.glob("*.png"))):
        print(f"FIGURE_OK {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
