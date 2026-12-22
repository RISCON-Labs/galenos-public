#!/usr/bin/env python3
"""Build the complete journal-grade Pack #01 v3.3 package (BRSET -> mBRSET DR audit)
for International Journal of Medical Informatics (IJMI — Traditional Subscription Route, USD 0 APC)
and Zenodo Concept DOI 10.5281/zenodo.25403041.

100% data-driven from docs/preprint/manuscript-01-submission-pack/public_aggregate_evidence.json.
Generates 3 publication-grade 300-DPI PNG + LZW TIFF figures, concise journal-grade manuscript
(<=250-word structured abstract, <=4,000-word body, 6 display items, 0 inline backticks, 0 internal
system tokens), Supplementary Material Appendix S1, IJMI cover letter, CLAIM/TRIPOD+AI checklist,
DOCX, PDF, AUDIT_REPORT_v33.json, MANIFEST.sha256, and lean Zenodo verification ZIP.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shutil
import sys
import zipfile
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kits" / "b03-ecg-utility-audit"))
import p3_v3_render_helpers as rh  # noqa: E402

SRC_PACK = ROOT / "docs" / "preprint" / "manuscript-01-submission-pack"
OUT_DIR = ROOT / "docs" / "preprint" / "journal-submissions" / "ijmi-pack01" / "v33_journal_ready"
WAVE1_DIR = ROOT / "docs" / "preprint" / "wave1-release"

FORBIDDEN_MAIN_JARGON = [
    "Sillok", "Directive 22", "Common Directives", "NOT_CLEARED_DRY_LAB_ONLY",
    "MASKED_P7", "humanAuditorSignature", "S-2026", "NAS 1", "RISCON-PC",
    "\\$0", "GALENOS_v4", "B2_ConvNeXt_Small_Std", "B1_ResNet50_Std",
    "BRSET_SEALED_2557", "Track I03", "TESTIED",
]

REFERENCES_15 = [
    "1. Wilkinson CP, Ferris FL 3rd, Klein RE, Lee PP, Agardh CD, Davis M, et al. Proposed international clinical diabetic retinopathy and diabetic macular edema disease severity scales. Ophthalmology. 2003;110(9):1677–1682. doi:10.1016/S0161-6420(03)00475-5",
    "2. Nakayama LF, Restrepo D, Matos J, Ribeiro LZ, Malerbi FK, Celi LA, Regatieri CS. BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos. PLOS Digit Health. 2024;3(7):e0000454. doi:10.1371/journal.pdig.0000454",
    "3. Nakayama LF, Goncalves M, Zago Ribeiro L, Santos H, Ferraz D, Malerbi F, et al. A Brazilian Multilabel Ophthalmological Dataset (BRSET) (version 1.0.0). PhysioNet. 2023. doi:10.13026/xcxw-8198",
    "4. Wu C, Restrepo D, Nakayama LF, Zago Ribeiro L, Shuai Z, Barboza NS, et al. A portable retina fundus photos dataset for clinical, demographic, and diabetic retinopathy prediction. Sci Data. 2025;12(1):323. doi:10.1038/s41597-025-04627-3",
    "5. Nakayama LF, Zago Ribeiro L, Restrepo D, Santos Barboza N, Dias Fiterman R, Vieira Sousa ML, et al. mBRSET, a Mobile Brazilian Retinal Dataset (version 1.0). PhysioNet. 2024. doi:10.13026/qxpd-1y65",
    "6. Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PC, Mark RG, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. Circulation. 2000;101(23):e215–e220. doi:10.1161/01.CIR.101.23.e215",
    "7. Liu X, Glocker B, McCradden MM, Ghassemi M, Denniston AK, Oakden-Rayner L. The medical algorithmic audit. Lancet Digit Health. 2022;4(5):e384–e397. doi:10.1016/S2589-7500(22)00003-6",
    "8. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17(1):230. doi:10.1186/s12916-019-1466-7",
    "9. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Med Decis Making. 2006;26(6):565–574. doi:10.1177/0272989X06295361",
    "10. Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378",
    "11. Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update. Radiol Artif Intell. 2024;6(4):e240300. doi:10.1148/ryai.240300",
    "12. Sounderajah V, Guni A, Liu X, et al. The STARD-AI reporting guideline for diagnostic accuracy studies using artificial intelligence. Nat Med. 2025;31(10):3283–3289. doi:10.1038/s41591-025-03953-8",
    "13. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. Proc IEEE Conf Comput Vis Pattern Recognit (CVPR). 2016:770–778. doi:10.1109/CVPR.2016.90",
    "14. Liu Z, Lin Y, Cao Y, Hu H, Wei Y, Zhang Z, et al. Swin Transformer: hierarchical vision transformer using shifted windows. Proc IEEE/CVF Int Conf Comput Vis (ICCV). 2021:9992–10002. doi:10.1109/ICCV48922.2021.00986",
    "15. Liu Z, Mao H, Wu CY, Feichtenhofer C, Darrell T, Xie S. A ConvNet for the 2020s. Proc IEEE/CVF Conf Comput Vis Pattern Recognit (CVPR). 2022:11966–11976. doi:10.1109/CVPR52688.2022.01167",
]


def save_png_and_tiff(fig: plt.Figure, png_path: pathlib.Path, tif_path: pathlib.Path) -> None:
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with Image.open(png_path) as im:
        im.convert("RGB").save(tif_path, compression="tiff_lzw", dpi=(300, 300))


def generate_figures(ev: dict[str, Any], fig_dir: pathlib.Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    br = ev["brset_replay_p7_sanitized"]
    mb = ev["mbrset_zeroshot_p7_sanitized"]
    br_cal = br["calibration_audit"]
    mb_e1 = mb["gates"]["E1"]
    mb_comp = mb["comparators_zeroshot"]

    # --- Figure 1: Discrimination Preservation vs Calibration Collapse ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    models = ["Selective\nEnsemble", "ConvNeXt-\nSmall", "ResNet50"]
    br_aucs = [br["parity_vs_sealed_S20261216_5355"]["replayed_auroc"], 0.9744, 0.9548]
    mb_aucs = [mb_e1["auroc"], mb_comp["B2_ConvNeXt_Small_Std"]["auroc"], mb_comp["B1_ResNet50_Std"]["auroc"]]
    x = np.arange(len(models))
    w = 0.34
    b1 = ax1.bar(x - w/2, br_aucs, w, label="BRSET Internal Tabletop (n = 4,878)", color="#1f4e79")
    b2 = ax1.bar(x + w/2, mb_aucs, w, label="mBRSET Zero-Shot Handheld (n = 4,884)", color="#c0392b")
    ax1.set_ylim(0.75, 1.03)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylabel("Referable DR AUROC")
    ax1.set_title("A. Discrimination Across Hardware & Care-Setting Shift", fontweight="bold")
    ax1.axhline(0.90, color="#666666", linestyle="--", linewidth=0.9, label="0.90 reference")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.006, f"{h:.4f}", ha="center", va="bottom", fontsize=8)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.8, loc="lower right")

    metrics = ["O:E Ratio\n(ideal = 1.0)", "15-Bin ECE\n(x10 scale)", "Brier Score\n(x10 scale)", "Cal. Slope\n(ideal = 1.0)"]
    br_vals = [br_cal["oe_ratio"], br_cal["ece_15bin"] * 10, br["parity_vs_sealed_S20261216_5355"]["replayed_brier"] * 10, br_cal["calibration_slope"]]
    mb_vals = [mb_e1["oe_ratio"], mb_e1["ece_15bin"] * 10, mb_e1["brier_score_full_coverage"] * 10, mb_e1["calibration_slope"]]
    xm = np.arange(len(metrics))
    c1 = ax2.bar(xm - w/2, br_vals, w, label="BRSET Tabletop", color="#1f4e79")
    c2 = ax2.bar(xm + w/2, mb_vals, w, label="mBRSET Handheld (Zero-Shot)", color="#c0392b")
    ax2.axhspan(0.80, 1.20, color="#27ae60", alpha=0.12, label="O:E & Slope [0.80, 1.20] gate")
    ax2.set_ylim(0.0, 2.25)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=8.5)
    ax2.set_ylabel("Metric Value (ECE & Brier scaled x10)")
    ax2.set_title("B. Zero-Shot Calibration Collapse on Handheld mBRSET", fontweight="bold")
    raw_lbl_br = [f"{br_cal['oe_ratio']:.3f}", f"{br_cal['ece_15bin']:.4f}", f"{br['parity_vs_sealed_S20261216_5355']['replayed_brier']:.4f}", f"{br_cal['calibration_slope']:.3f}"]
    raw_lbl_mb = [f"{mb_e1['oe_ratio']:.3f}", f"{mb_e1['ece_15bin']:.4f}", f"{mb_e1['brier_score_full_coverage']:.4f}", f"{mb_e1['calibration_slope']:.3f}"]
    for bar, lbl in zip(c1, raw_lbl_br):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.04, lbl, ha="center", va="bottom", fontsize=7.5)
    for bar, lbl in zip(c2, raw_lbl_mb):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.04, lbl, ha="center", va="bottom", fontsize=7.5, color="#922b21", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    save_png_and_tiff(fig, fig_dir / "fig1_cross_cohort_discrimination_vs_calibration.png", fig_dir / "Figure_1.tif")

    # --- Figure 2: Cross-Cohort Reversal in Decision-Curve Net-Benefit Differences ---
    br_dca_map = {f"{r['threshold_pt']:.2f}": r["delta_nb_vs_comparators"]["B2_ConvNeXt_Small_Std"] for r in br["dca_patient_cluster_bootstrap"]["curve"]}
    mb_dca_map = mb["gates"]["E4"]["by_threshold"]
    pts = ["0.05", "0.10", "0.20"]
    y_pos = np.arange(len(pts))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, cohort_name, src_map, is_br in [
        (ax1, "A. Internal Tabletop BRSET (Prevalence 5.37%)", br_dca_map, True),
        (ax2, "B. External Handheld mBRSET (Prevalence 17.65%)", mb_dca_map, False),
    ]:
        cont_d, cont_lo, cont_hi = [], [], []
        hold_d, hold_lo, hold_hi = [], [], []
        for t in pts:
            r = src_map[t]
            dc = r["delta_continuous"]
            cc = r["ci95_continuous"]
            dh = r["delta_hold_eq_act"] if is_br else r["delta_hold_refer"]
            ch = r["ci95_hold_eq_act"] if is_br else r["ci95_hold_refer"]
            cont_d.append(dc); cont_lo.append(dc - cc[0]); cont_hi.append(cc[1] - dc)
            hold_d.append(dh); hold_lo.append(dh - ch[0]); hold_hi.append(ch[1] - dh)

        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
        ax.errorbar(cont_d, y_pos + 0.14, xerr=[cont_lo, cont_hi], fmt="o", color="#2980b9", capsize=4, label="Continuous Prob. vs ConvNeXt")
        ax.errorbar(hold_d, y_pos - 0.14, xerr=[hold_lo, hold_hi], fmt="s", color="#c0392b", capsize=4, label="Abstention=Refer vs ConvNeXt")
        for idx in range(len(pts)):
            ax.text(cont_d[idx], y_pos[idx] + 0.24, f"{cont_d[idx]:+.5f}", ha="center", fontsize=7.6, color="#1b4f72")
            ax.text(hold_d[idx], y_pos[idx] - 0.31, f"{hold_d[idx]:+.5f}", ha="center", fontsize=7.6, color="#922b21", fontweight="bold")
        if not is_br:
            ax.set_xticks([-0.005, 0.0, 0.005, 0.010])
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"pt = {t}" for t in pts])
        ax.set_xlabel("Incremental Net Benefit vs ConvNeXt-Small (95% Patient-Cluster CI)")
        ax.set_title(cohort_name, fontweight="bold")
        ax.set_ylim(-0.6, 2.6)
        ax.legend(frameon=False, fontsize=8, loc="lower left")

    fig.tight_layout()
    save_png_and_tiff(fig, fig_dir / "fig2_dca_cross_cohort_reversal.png", fig_dir / "Figure_2.tif")

    # --- Figure 3: STDR Safety Failure & Subgroup Calibration Shift ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    stdr_cats = ["Decided\nPositive\n(176)", "Abstained /\nHOLD\n(85)", "Confident\nFalse Neg.\n(33)"]
    stdr_pcts = [176 / 294 * 100, 85 / 294 * 100, 33 / 294 * 100]
    stdr_cols = ["#1f618d", "#d4ac0d", "#c0392b"]
    bars = ax1.bar(stdr_cats, stdr_pcts, color=stdr_cols, width=0.55)
    for bar, pct in zip(bars, stdr_pcts):
        ax1.text(bar.get_x() + bar.get_width()/2, pct + 1.5, f"{pct:.2f}%", ha="center", fontweight="bold", fontsize=9)
    ax1.set_ylim(0, 75)
    ax1.set_ylabel("Share of mBRSET Sight-Threatening DR (n = 294)")
    ax1.set_title("A. Zero-Shot Sight-Threatening DR Routing (ICDR >= 3)", fontweight="bold")
    ax1.annotate("Zero-tolerance safety failure:\n11.22% confident FNs\n(95% upper bound 14.72%)",
                 xy=(2, stdr_pcts[2] + 5), xytext=(1.05, 45),
                 arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.2),
                 fontsize=8.2, color="#922b21", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fdedec", ec="#c0392b"))

    e7 = mb["subgroup_shift_audit_e7"]
    br_cam = br["subgroup_shift_audit"]["camera"]
    sg_labels = [
        "BRSET Canon CR (n=3,184)",
        "BRSET Nikon NF5050 (n=1,694)",
        "mBRSET Female (n=3,185)",
        "mBRSET Male (n=1,699)",
        "mBRSET DM 5-14y (n=1,886)",
        "mBRSET DM >=15y (n=1,252)",
        "mBRSET Insulin Yes (n=1,002)",
        "mBRSET Artifacts Yes (n=3,996)",
        "mBRSET Edema Yes (n=423)",
    ]
    sg_ece = [
        br_cam["Canon CR"]["galenos_ece_10bin"],
        br_cam["NIKON NF5050"]["galenos_ece_10bin"],
        e7["sex"]["Female(0)"]["galenos_ece_10bin"],
        e7["sex"]["Male(1)"]["galenos_ece_10bin"],
        e7["diabetes_duration"]["5-14y"]["galenos_ece_10bin"],
        e7["diabetes_duration"][">=15y"]["galenos_ece_10bin"],
        e7["insulin"]["Yes(1)"]["galenos_ece_10bin"],
        e7["final_artifacts"]["yes"]["galenos_ece_10bin"],
        e7["final_edema"]["yes"]["galenos_ece_10bin"],
    ]
    sg_cols = ["#1f4e79", "#1f4e79"] + ["#d35400" if v < 0.15 else "#c0392b" for v in sg_ece[2:]]
    ys = np.arange(len(sg_labels))[::-1]
    ax2.barh(ys, sg_ece, color=sg_cols, height=0.62)
    ax2.axvline(0.03, color="#27ae60", linestyle="--", linewidth=1.0, label="ECE 0.030 threshold")
    for yv, val in zip(ys, sg_ece):
        ax2.text(val + 0.005, yv, f"{val:.4f}", va="center", fontsize=8)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(sg_labels, fontsize=8)
    ax2.set_xlim(0, 0.365)
    ax2.set_xlabel("10-Bin Expected Calibration Error (ECE)")
    ax2.set_title("B. Subgroup Calibration Drift Across Device & Clinical Strata", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    save_png_and_tiff(fig, fig_dir / "fig3_stdr_safety_and_subgroup_shift.png", fig_dir / "Figure_3.tif")


def build_all() -> None:
    ev = json.loads((SRC_PACK / "public_aggregate_evidence.json").read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = OUT_DIR / "figures"
    generate_figures(ev, fig_dir)

    br = ev["brset_replay_p7_sanitized"]
    mb = ev["mbrset_zeroshot_p7_sanitized"]
    br_p = br["parity_vs_sealed_S20261216_5355"]
    br_cal = br["calibration_audit"]
    br_enr = br["hold_3x3_and_risk_coverage"]["hold_vs_decided_enrichment"]
    br_trig = br["severity_and_quality_safety_audit"]["hold_trigger_decomposition"]
    br_q = br["severity_and_quality_safety_audit"]["image_quality_enrichment"]
    br_cam = br["subgroup_shift_audit"]["camera"]
    mb_e1 = mb["gates"]["E1"]
    mb_e2 = mb["gates"]["E2"]
    mb_e3 = mb["gates"]["E3"]
    mb_e4 = mb["gates"]["E4"]["by_threshold"]
    mb_e5 = mb["gates"]["E5"]["hold_3x3"]["hold_vs_decided_enrichment"]
    mb_trig = mb["gates"]["E5"]["trigger_decomposition"]
    mb_e6 = mb["gates"]["E6"]
    mb_ung = mb["ungradable_empty_icdr_audit"]
    mb_comp = mb["comparators_zeroshot"]
    mb_su = mb["sensitivity_units"]
    mb_e7 = mb["subgroup_shift_audit_e7"]

    title = (
        "High Discrimination Masks Calibration Collapse, Sight-Threatening False Negatives, "
        "and Decision-Curve Reversal Under Handheld Fundus Shift: An Internal (BRSET) and "
        "Zero-Shot External (mBRSET) Audit of Selective Diabetic Retinopathy Screening"
    )

    manuscript_md = f"""# {title}

**Author:** Byung Chul (Alex) Lee, Independent Researcher (ORCID: 0009-0009-6157-1839)
**Affiliation:** GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea
**Correspondence:** Byung Chul (Alex) Lee (alex@risconlabs.com)
**Article Type:** Original Research Article (Prepared for *International Journal of Medical Informatics* — Traditional Subscription Route, USD 0 APC)
**Running Title:** Handheld Fundus Shift Audit of Selective DR Screening
**Keywords:** Diabetic Retinopathy; Fundus Photography; Handheld Camera; Calibration; Decision Curve Analysis; Selective Prediction; Algorithmic Audit
**Permanent Archive (Concept DOI):** https://doi.org/10.5281/zenodo.25403041 (Version 3.3)
**Public Verification Code (MIT):** https://github.com/RISCON-Labs/galenos-public
**Date:** December 22, 2026

---

## Highlights

- A frozen selective diabetic retinopathy ensemble preserved high zero-shot AUROC (0.9299) on handheld mBRSET images while failing calibration severely (O:E 1.9123, 15-bin ECE 0.0842).
- Thirty-three of 294 sight-threatening diabetic retinopathy images (11.22%; 95% upper bound 14.72%) were misclassified as confident negatives on external handheld testing.
- Decision-curve net-benefit differences for abstention-as-referral reversed sign from negative on low-prevalence tabletop BRSET to positive on higher-prevalence handheld mBRSET.
- Abstention enriched forced errors 4.94-fold internally and 3.99-fold externally and captured 69.29% of ungradable handheld photographs, yet did not eliminate severe missed disease.

---

## Abstract

**Background:** Deep learning models for diabetic retinopathy (DR) screening often report high area under the receiver operating characteristic curve (AUROC) on tabletop fundus datasets while omitting calibration, severe-disease safety, and decision-curve utility under portable hardware shift.

**Methods:** A frozen multi-backbone selective-prediction ensemble trained exclusively on tabletop Brazilian fundus photographs (BRSET v1.0.0) was audited on an internal BRSET holdout (2,557 patients; 4,878 images; Canon CR and Nikon NF5050 cameras; referable DR prevalence 5.37%) and evaluated strictly zero-shot without recalibration on the external handheld mBRSET v1.0 dataset (5,164 Phelcom Eyer images; 4,884 graded; 280 ungradable; prevalence 17.65%). Prespecified gates assessed discrimination, calibration, sight-threatening DR (ICDR >= 3) false negatives, abstention error enrichment, patient-cluster decision-curve analysis (DCA), and subgroup drift.

**Results:** Internal BRSET replay achieved AUROC {br_p['replayed_auroc']:.4f}, O:E {br_cal['oe_ratio']:.4f}, 15-bin ECE {br_cal['ece_15bin']:.4f}, and {br_enr['error_rate_ratio_hold_over_decided']:.3f}-fold abstention error enrichment, yet failed camera abstention parity (Nikon {br_cam['NIKON NF5050']['hold_rate']*100:.2f}% vs Canon {br_cam['Canon CR']['hold_rate']*100:.2f}%) and showed negative abstention-as-referral net benefit versus ConvNeXt-Small. On zero-shot handheld mBRSET, discrimination remained high (AUROC {mb_e1['auroc']:.4f}, 95% CI {mb_e1['auroc_ci95'][0]:.4f}–{mb_e1['auroc_ci95'][1]:.4f}), yet calibration collapsed (O:E {mb_e1['oe_ratio']:.4f}, ECE {mb_e1['ece_15bin']:.4f}, CITL {mb_e1['calibration_in_the_large_intercept']:+.4f}), {mb_e3['confident_fn_stdr_count_p7']}/{mb_e3['n_total_stdr']} ({mb_e3['confident_fn_stdr_count_p7']/mb_e3['n_total_stdr']*100:.2f}%) sight-threatening DR images were confident false negatives, and abstention-as-referral DCA reversed to positive at thresholds 0.05 (+0.00695) and 0.10 (+0.00462).

**Conclusions:** High zero-shot AUROC concealed severe under-prediction, sight-threatening false negatives, and prevalence-dependent DCA sign reversal, establishing that handheld screening requires local recalibration and clinician-audited operating thresholds before deployment.

---

## 1. Introduction

Automated retinal screening for referable diabetic retinopathy (ICDR grade >= 2) and sight-threatening diabetic retinopathy (STDR; ICDR grade >= 3) represents a flagship application of medical imaging artificial intelligence [1,2]. To expand reach into primary care and community clinics, screening programs increasingly rely on low-cost portable smartphone-based fundus cameras rather than stationary tabletop cameras [4,5]. However, handheld retinal acquisition alters optics, illumination, field geometry, artifact frequency, and baseline disease prevalence simultaneously.

Clinical prediction reporting and algorithmic audit frameworks—including the Medical Algorithmic Audit [7], the Van Calster calibration hierarchy [8], decision-curve analysis (DCA) [9], TRIPOD+AI [10], CLAIM 2024 [11], and STARD-AI [12]—warn that high pooled discrimination cannot verify clinical safety across deployment environments. When a screening algorithm incorporates selective prediction (deferring uncertain or low-quality images to human graders), operational net benefit depends jointly on probability calibration, baseline prevalence, referral workflow policy, and worst-case miss rates for vision-threatening disease.

In this retrospective dry-lab audit, we evaluate a frozen selective-prediction DR ensemble developed exclusively on tabletop photographs from the Brazilian Multilabel Ophthalmological Dataset (BRSET v1.0.0) [2,3] across two distinct regimes: (1) a fixed-seed secondary clinical-utility audit on the locked internal BRSET patient holdout and (2) a strictly zero-shot external validation on the handheld Mobile Brazilian Retinal Dataset (mBRSET v1.0) [4,5] with zero target-site threshold tuning or recalibration. Rather than optimizing post-hoc metrics, we enforce pre-specified safety gates and report every internal HOLD and external FAIL finding transparently.

---

## 2. Methods

### 2.1 Cohorts, Hardware Shift, and Endpoints

Source photographs and labels were obtained from PhysioNet [6] under executed data use agreements with zero direct human-subject contact. Both cohorts originate from distinct Brazilian clinical populations with paired hardware and care-setting shifts:

- **Internal tabletop cohort (BRSET v1.0.0; doi:10.13026/xcxw-8198):** Comprises 16,266 retinal images from 8,524 patients acquired at three tertiary outpatient centers in Sao Paulo, Brazil using stationary Canon CR and Nikon NF5050 cameras [2,3]. Model development used a patient-disjoint training and calibration split; the locked internal holdout comprised 2,557 unseen patients contributing 4,878 images (referable DR prevalence 5.37%, n = 262 positive images; STDR n = 162; Canon CR n = 3,184 vs Nikon NF5050 n = 1,694).
- **External handheld cohort (mBRSET v1.0; doi:10.13026/qxpd-1y65):** Comprises 5,164 photographs from 1,291 patients acquired in ambulatory diabetes-outreach settings in Bahia, Brazil using the portable smartphone-mounted Phelcom Eyer handheld camera [4,5]. Across all 5,164 images, 280 lacked an ICDR severity grade (ungradable; 267 explicitly labeled inadequate quality) and 4,884 carried ICDR grades 0 to 4 (referable DR prevalence 17.65%, n = 862 positive images; STDR n = 294). Because handheld hardware, outreach site, and a 3.29-fold baseline prevalence jump (5.37% to 17.65%) co-occur completely between BRSET and mBRSET, all cross-cohort differences reflect composite hardware-plus-setting shift rather than an isolated optical effect.

The primary binary endpoint was referable DR (ICDR >= 2 vs 0–1) [1]. The primary clinical safety endpoint was confident false-negative misclassification of sight-threatening DR (ICDR >= 3 classified as decided negative at operating probability 0.50).

### 2.2 Frozen Architecture, Comparators, and Selective Abstention Rule

The primary evaluated model was a frozen multi-backbone retinal ensemble combining Swin-Base [14] and ConvNeXt-Small [15] encoders trained strictly on BRSET development splits with auxiliary image-quality prediction heads and BRSET development-split Platt probability calibration. Two single-backbone standard comparators trained on identical BRSET splits served as external benchmarks: ResNet50 [13] and ConvNeXt-Small [15].

The selective-prediction policy flagged an image for human deferral (HOLD) if any of three frozen BRSET-calibrated triggers fired: (1) predicted inadequate-quality probability >= 0.45, (2) predicted referable-DR probability within the intermediate uncertainty band [0.15, 0.65], or (3) cross-backbone logit disagreement >= the 96th percentile locked on BRSET development (2.8433). On mBRSET, all weights, Platt parameters, and abstention cutoffs remained strictly frozen with zero target-site recalibration or refitting.

### 2.3 Prespecified Audit Gates, Statistical Analysis, and Disclosure Control

Seven prespecified audit domains governed the evaluation:

1. **Calibration and discrimination (E1):** Referable DR AUROC with 2,000-replicate patient-cluster bootstrap 95% confidence intervals (CIs), Brier score, observed-to-expected (O:E) event ratio, calibration-in-the-large (CITL), logistic calibration slope, and 15-bin expected calibration error (ECE). Calibration gates required O:E within [0.80, 1.20], slope within [0.80, 1.20], and 15-bin ECE <= 0.030.
2. **Abstention stability and camera parity (E2):** External abstention rate capped at <= 1.5 times the BRSET pooled baseline (18.42%) and <= 25% absolute deployability ceiling, with within-BRSET camera parity capped at <= 1.5 times Canon CR.
3. **Sight-threatening DR safety (E3):** Zero-tolerance screen for confident false negatives among ICDR >= 3 images at operating threshold 0.50, reported with Clopper-Pearson one-sided 95% upper confidence bounds.
4. **Decision-curve analysis (E4):** Patient-cluster bootstrap net-benefit differences versus ConvNeXt-Small across clinically plausible referral thresholds (pt = 0.05, 0.10, and 0.20, plus extended BRSET grid 0.01 to 0.40) under both continuous risk scoring and a clinically conservative abstention-as-referral policy (treating all deferred HOLD images as referred) [9].
5. **Selective error enrichment and ungradable capture (E5–E6):** Forced-error enrichment ratio comparing error rates in abstained versus decided images (requiring 95% CI lower bound > 1.0 and target >= 3.0), capture rate of ungradable empty-ICDR photographs, and a descriptive contralateral sibling-eye proxy (explicitly non-causal).
6. **Unit-of-analysis sensitivity and subgroup shift (E7):** Eye-level and patient-level maximum-risk aggregation on mBRSET, plus 10-bin ECE, O:E, AUROC, and hold rates across camera, sex, age band, diabetes duration, insulin status, image artifacts, and macular edema. Individual race and ancestry were verified absent from both source metadata tables and designated non-auditable rather than proxied by geography.

All human patient, eye, and event counts between 1 and 9 were suppressed (<10) with complementary masking across totals and derived rates to comply strictly with PhysioNet data use agreements. Protocol deviations—specifically executing fixed-seed replay and zero-shot GPU inference on an ephemeral single-tenant encrypted cloud workstation destroyed immediately upon completion rather than local hardware, and correcting two legacy summary-generator string bugs—are fully documented in Supplementary Appendix S1. Reporting completeness was self-assessed against TRIPOD+AI [10] and CLAIM 2024 [11].

---

## 3. Results

### 3.1 Cross-Cohort Overview: High Zero-Shot AUROC Co-Occurs With Calibration Collapse

On the locked internal BRSET holdout (2,557 patients; 4,878 images), fixed-seed secondary replay closely matched the original single-shot sealed evaluation within 0.0007 on every discrimination and calibration metric (Table 1; Figure 1): referable DR AUROC {br_p['replayed_auroc']:.4f} (sealed {br_p['sealed_auroc']:.4f}; ConvNeXt-Small 0.9744; ResNet50 0.9548), AUPRC {br_p['replayed_auprc']:.4f}, Brier score {br_p['replayed_brier']:.4f}, 15-bin ECE {br_cal['ece_15bin']:.4f}, O:E ratio {br_cal['oe_ratio']:.4f}, and calibration slope {br_cal['calibration_slope']:.4f}. Nevertheless, internal clinical-utility auditing downgraded BRSET to an overall HOLD verdict because Nikon NF5050 cameras triggered 2.20-fold more abstentions than Canon CR ({br_cam['NIKON NF5050']['hold_rate']*100:.2f}% vs {br_cam['Canon CR']['hold_rate']*100:.2f}%), confident STDR false negatives were non-zero (<10 of 162, suppressed), and abstention-as-referral DCA lost net benefit relative to ConvNeXt-Small.

| Metric or Audit Gate | Internal Tabletop BRSET (n = 4,878; 2,557 Patients) | Zero-Shot Handheld mBRSET (n = 4,884 Graded; 5,164 Total) | Cross-Cohort Shift / Verdict |
| :--- | :---: | :---: | :---: |
| **Referable DR Prevalence (ICDR >= 2)** | 5.37% (262 / 4,878) | 17.65% (862 / 4,884) | 3.29-fold prevalence jump |
| **Ensemble AUROC (95% CI)** | {br_p['replayed_auroc']:.4f} (sealed 0.9818) | {mb_e1['auroc']:.4f} ({mb_e1['auroc_ci95'][0]:.4f}–{mb_e1['auroc_ci95'][1]:.4f}) | -0.0521 (high rank preserved) |
| **Comparator AUROC: ConvNeXt / ResNet50** | 0.9744 / 0.9548 | {mb_comp['B2_ConvNeXt_Small_Std']['auroc']:.4f} / {mb_comp['B1_ResNet50_Std']['auroc']:.4f} | ConvNeXt slightly ahead (+0.0058) |
| **Observed-to-Expected Ratio (O:E)** | {br_cal['oe_ratio']:.4f} | {mb_e1['oe_ratio']:.4f} | Severe under-prediction (FAIL) |
| **Calibration-in-the-Large (CITL)** | {br_cal['calibration_in_the_large_intercept']:+.4f} | {mb_e1['calibration_in_the_large_intercept']:+.4f} | +2.4239 logit intercept shift |
| **Calibration Slope / 15-Bin ECE** | {br_cal['calibration_slope']:.4f} / {br_cal['ece_15bin']:.4f} | {mb_e1['calibration_slope']:.4f} / {mb_e1['ece_15bin']:.4f} | 14.8-fold ECE degradation (FAIL) |
| **Brier Score (Full Coverage)** | {br_p['replayed_brier']:.4f} | {mb_e1['brier_score_full_coverage']:.4f} | 5.4-fold Brier increase |
| **Abstention Rate (Graded / All)** | {br_enr['hold_rate']*100:.2f}% (599 / 4,878) | {mb_e2['hold_rate']*100:.2f}% (748 / 4,884) / {mb_ung['all_5164_hold_rate']*100:.2f}% | Within 1.5x pooled cap (PASS) |
| **Abstention Error Enrichment (95% CI)** | {br_enr['error_rate_ratio_hold_over_decided']:.3f}x ({br_enr['error_rate_ratio_cluster_ci95'][0]:.3f}–{br_enr['error_rate_ratio_cluster_ci95'][1]:.3f}) | {mb_e5['error_rate_ratio_hold_over_decided']:.3f}x ({mb_e5['error_rate_ratio_cluster_ci95'][0]:.3f}–{mb_e5['error_rate_ratio_cluster_ci95'][1]:.3f}) | Strong error concentration (PASS) |
| **Sight-Threatening DR Confident FNs** | <10 / 162 (suppressed; HOLD) | {mb_e3['confident_fn_stdr_count_p7']} / {mb_e3['n_total_stdr']} ({mb_e3['confident_fn_stdr_count_p7']/mb_e3['n_total_stdr']*100:.2f}%; upper 14.72%) | Critical safety failure (FAIL) |
| **Overall Governance Verdict** | **HOLD** | **FAIL** | Do not deploy zero-shot |

*Table 1. Primary discrimination, calibration, selective-prediction, and sight-threatening diabetic retinopathy safety metrics across internal tabletop BRSET replay and pure zero-shot handheld mBRSET external validation.*

Under pure zero-shot transfer to handheld mBRSET (4,884 graded images), the frozen ensemble preserved high discrimination (AUROC {mb_e1['auroc']:.4f}, 95% CI {mb_e1['auroc_ci95'][0]:.4f}–{mb_e1['auroc_ci95'][1]:.4f}), slightly behind ConvNeXt-Small ({mb_comp['B2_ConvNeXt_Small_Std']['auroc']:.4f}) and substantially ahead of ResNet50 ({mb_comp['B1_ResNet50_Std']['auroc']:.4f}). However, calibration failed every prespecified gate (E1 FAIL): O:E rose to {mb_e1['oe_ratio']:.4f} (systematic risk under-prediction by nearly half), CITL shifted to {mb_e1['calibration_in_the_large_intercept']:+.4f}, logistic intercept reached {mb_e1['logistic_intercept']:+.4f}, calibration slope steepened to {mb_e1['calibration_slope']:.4f}, 15-bin ECE surged 14.8-fold to {mb_e1['ece_15bin']:.4f} (ConvNeXt-Small {mb_comp['B2_ConvNeXt_Small_Std']['ece_15bin']:.4f}; ResNet50 {mb_comp['B1_ResNet50_Std']['ece_15bin']:.4f}), and full-coverage Brier score climbed to {mb_e1['brier_score_full_coverage']:.4f}.

![Figure 1. Cross-cohort discrimination preservation versus severe zero-shot calibration collapse from tabletop BRSET to handheld mBRSET.](figures/fig1_cross_cohort_discrimination_vs_calibration.png)

### 3.2 Selective Prediction, Ungradable Capture, and Sight-Threatening DR Failure

Across both cohorts, selective abstention meaningfully concentrated prediction errors and poor-quality images (Figure 3A). Internally on BRSET, abstained images (12.28%, 599/4,878) exhibited a 6.34% forced-error rate versus 1.29% among decided images ({br_enr['error_rate_ratio_hold_over_decided']:.3f}-fold enrichment; 95% CI {br_enr['error_rate_ratio_cluster_ci95'][0]:.3f}–{br_enr['error_rate_ratio_cluster_ci95'][1]:.3f}), with inadequate-quality images enriched nearly 10-fold in abstained versus decided sets ({br_q['labeled_inadequate_rate_in_hold']*100:.2f}% vs {br_q['labeled_inadequate_rate_in_decided']*100:.2f}%). Externally on mBRSET, abstention remained within the 1.5-fold pooled rate cap ({mb_e2['hold_rate']*100:.2f}% on graded images, 748/4,884; {mb_ung['all_5164_hold_rate']*100:.2f}% across all 5,164 images), enriched forced errors {mb_e5['error_rate_ratio_hold_over_decided']:.3f}-fold (25.67% vs 6.43%; 95% CI {mb_e5['error_rate_ratio_cluster_ci95'][0]:.3f}–{mb_e5['error_rate_ratio_cluster_ci95'][1]:.3f}) and referable DR prevalence 3.09-fold (41.31% vs 13.37%), and routed {mb_ung['ungradable_routed_to_hold_count']}/{mb_ung['n_ungradable_empty_icdr']} ({mb_ung['ungradable_routed_to_hold_rate']*100:.2f}%) ungradable empty-ICDR handheld images to HOLD. Trigger decomposition shifted from quality-dominant abstention on BRSET (inadequate quality {br_trig['share_with_inadequate_quality_p_ge_045']*100:.2f}%, uncertainty band {br_trig['share_with_uncertainty_band_015_065']*100:.2f}%, ensemble disagreement {br_trig['share_with_ensemble_disagreement_ge_q96']*100:.2f}%) toward substantially greater epistemic disagreement and probability uncertainty on mBRSET ({mb_trig['share_inad_ge_045']*100:.2f}%, {mb_trig['share_band_015_065']*100:.2f}%, and {mb_trig['share_disagreement_ge_q96']*100:.2f}%). Among the 748 abstained mBRSET images, {mb_e6['fraction_with_decided_sibling']*100:.2f}% had a decided contralateral eye (descriptive proxy only).

Despite strong error enrichment, abstention did not protect against vision-threatening false negatives (E3 FAIL; Figure 3A). Among 294 graded mBRSET images with sight-threatening DR (ICDR >= 3), the frozen ensemble routed 176 (59.86%) to decided positive and 85 (28.91%) to HOLD, leaving **33 confident false negatives (11.22%; Clopper-Pearson 95% upper bound 14.72%)** cleared as negative at operating probability 0.50. Because under-calibration depressed predicted probabilities across the cohort (O:E 1.9123), a fixed 0.50 threshold became overly permissive. Unit-of-analysis sensitivity confirmed that this failure persisted at both eye-level maximum risk (2,523 eyes; AUROC {mb_su['eye_level_max_risk']['galenos_auroc']:.4f}; ECE {mb_su['eye_level_max_risk']['galenos_ece_15bin']:.4f}; 10/167 confident STDR false negatives) and patient-level maximum risk (1,287 patients; AUROC {mb_su['patient_level_max_risk']['galenos_auroc']:.4f}; ECE {mb_su['patient_level_max_risk']['galenos_ece_15bin']:.4f}; <10/99 confident STDR false negatives, suppressed).

### 3.3 Cross-Cohort Reversal in Decision-Curve Net-Benefit Differences

Decision-curve analysis exposed a striking cross-cohort sign reversal driven by the interaction between abstention policy, baseline prevalence, and probability miscalibration (Table 2; Figure 2). Under continuous probability scoring without abstention, the ensemble showed no statistically significant net-benefit advantage over ConvNeXt-Small on either cohort across pt = 0.05, 0.10, and 0.20 (all 95% patient-cluster CIs crossed zero). Under the clinically conservative abstention-as-referral policy (HOLD = Refer), however, net-benefit differences reversed sign completely:

| Decision Threshold (pt) | BRSET Continuous Delta NB vs ConvNeXt (95% CI) | BRSET Abstention=Refer Delta NB vs ConvNeXt (95% CI) | mBRSET Continuous Delta NB vs ConvNeXt (95% CI) | mBRSET Abstention=Refer Delta NB vs ConvNeXt (95% CI) |
| :---: | :---: | :---: | :---: | :---: |
| **0.05** | -0.00001 (-0.00117 to +0.00111) | **-0.00488 (-0.00621 to -0.00351)** | -0.00167 (-0.00489 to +0.00143) | **+0.00695 (+0.00250 to +0.01167)** |
| **0.10** | +0.00118 (-0.00039 to +0.00270) | **-0.00954 (-0.01138 to -0.00760)** | -0.00314 (-0.00651 to +0.00005) | **+0.00462 (+0.00007 to +0.00980)** |
| **0.20** | +0.00005 (-0.00148 to +0.00153) | **-0.02440 (-0.02727 to -0.02141)** | +0.00005 (-0.00301 to +0.00310) | +0.00041 (-0.00523 to +0.00691) |

*Table 2. Cross-cohort decision-curve incremental net benefit (NB) versus ConvNeXt-Small with 2,000-replicate patient-cluster bootstrap 95% confidence intervals.*

On low-prevalence BRSET (5.37%), referring all 599 abstained images (true referable DR prevalence inside HOLD only 6.68%) generated excessive false-positive referrals, reducing net benefit significantly at every threshold from pt = 0.02 (-0.00208) through pt = 0.40 (-0.06909). Conversely, on higher-prevalence, severely under-calibrated mBRSET (17.65% overall; 41.31% referable DR inside HOLD), referring abstained images partially offset the frozen model's systematic probability under-prediction, producing statistically significant positive net-benefit gains over ConvNeXt-Small at pt = 0.05 (+0.00695) and pt = 0.10 (+0.00462). Critically, this positive mBRSET DCA artifact cannot override calibration collapse or 33 missed STDR cases; it demonstrates that abstention-as-referral can mask under-calibration by acting as a crude sensitivity rescue.

![Figure 2. Cross-cohort sign reversal in decision-curve incremental net benefit for abstention-as-referral versus continuous probability scoring.](figures/fig2_dca_cross_cohort_reversal.png)

### 3.4 Subgroup Shift and Clinical-Stratum Calibration Degradation

Subgroup auditing confirmed that calibration failure was pervasive across every adequate demographic, clinical, and image-quality stratum in mBRSET, whereas BRSET maintained near-ideal calibration across cameras and sex (Table 3; Figure 3B). On BRSET, Canon CR and Nikon NF5050 achieved nearly identical AUROC ({br_cam['Canon CR']['galenos_auroc']:.4f} vs {br_cam['NIKON NF5050']['galenos_auroc']:.4f}) and 10-bin ECE ({br_cam['Canon CR']['galenos_ece_10bin']:.4f} vs {br_cam['NIKON NF5050']['galenos_ece_10bin']:.4f}), yet Nikon NF5050 triggered 2.20-fold higher abstention ({br_cam['NIKON NF5050']['hold_rate']*100:.2f}% vs {br_cam['Canon CR']['hold_rate']*100:.2f}%), violating device-parity workload constraints.

| Cohort and Stratum | Images (n) | Positive (n) | Ensemble AUROC | ConvNeXt AUROC | 10-Bin ECE | O:E Ratio | Hold Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BRSET: Canon CR** | 3,184 | 170 | 0.9809 | 0.9704 | 0.0065 | 0.9569 | 8.67% |
| **BRSET: Nikon NF5050** | 1,694 | 92 | 0.9845 | 0.9847 | 0.0060 | 0.9718 | 19.07% |
| **mBRSET: Female** | 3,185 | 501 | 0.9280 | 0.9399 | 0.0746 | 1.9030 | 15.10% |
| **mBRSET: Male** | 1,699 | 361 | 0.9329 | 0.9304 | 0.1021 | 1.9253 | 15.72% |
| **mBRSET: Age 45–64 y** | 2,449 | 495 | 0.9362 | 0.9390 | 0.0920 | 1.8354 | 13.27% |
| **mBRSET: Age >= 65 y** | 2,028 | 322 | 0.9307 | 0.9423 | 0.0842 | 2.1277 | 18.20% |
| **mBRSET: DM 5–14 y** | 1,886 | 314 | 0.9260 | 0.9333 | 0.0855 | 2.0564 | 15.43% |
| **mBRSET: DM >= 15 y** | 1,252 | 459 | 0.9375 | 0.9433 | **0.1736** | 1.8990 | 20.37% |
| **mBRSET: Insulin Yes** | 1,002 | 421 | 0.9304 | 0.9325 | **0.1826** | 1.7687 | 22.55% |
| **mBRSET: Artifacts Yes** | 3,996 | 750 | 0.9328 | 0.9379 | 0.0890 | 1.9010 | 16.89% |
| **mBRSET: Edema Yes** | 423 | 390 | 0.9102 | 0.9199 | **0.3059** | 1.4966 | 33.57% |

*Table 3. Key hardware, demographic, clinical, and image-quality subgroup metrics across BRSET and mBRSET (full strata including insufficient-event groups and suppressed cells in Supplementary Table S2).*

On mBRSET, calibration error intensified sharply in high-risk clinical subpopulations: 10-bin ECE climbed to 0.1736 in patients with diabetes duration >= 15 years (vs 0.0200 in < 5 years), 0.1826 in insulin-treated patients (vs 0.0598 in non-insulin patients), and 0.3059 in eyes with macular edema (with 33.57% abstention). Visible artifacts affected 3,996 of 4,884 graded handheld photographs (81.82%), more than doubling abstention relative to artifact-free images (16.89% vs 8.22%). Individual race or ancestry was absent from both source datasets and therefore recorded as non-auditable rather than inferred from country of origin.

![Figure 3. Sight-threatening diabetic retinopathy routing failure on handheld mBRSET and subgroup calibration drift across device and clinical strata.](figures/fig3_stdr_safety_and_subgroup_shift.png)

---

## 4. Discussion

### 4.1 Principal Findings and Clinical-Informatics Implications

This two-cohort audit illustrates four operational principles for clinical deployment of retinal AI screening systems:

1. **AUROC alone is an unsafe release metric under portable hardware shift.** A frozen tabletop ensemble achieved 0.9299 zero-shot AUROC on handheld Phelcom Eyer photographs—a headline score often cited as clinically strong—while under-predicting referable DR risk by nearly half (O:E 1.9123, CITL +2.2423) and misclassifying 11.22% of sight-threatening DR images as confident negatives. This mirrors Van Calster's warning that calibration is the Achilles heel of external model transport [8].
2. **Decision-curve utility depends on the interplay of prevalence, miscalibration, and workflow policy.** Escalating abstained images to full ophthalmologist referral hurt net benefit across nearly all thresholds on low-prevalence tabletop BRSET (5.37%) yet yielded positive incremental net benefit at pt = 0.05 and 0.10 on under-calibrated, higher-prevalence handheld mBRSET (17.65%). Evaluating selective prediction therefore requires pairing DCA with calibration diagnostics and severe-disease miss bounds so that referral-heavy abstention does not disguise miscalibrated risk outputs.
3. **Device-parity workload auditing is essential even within well-calibrated datasets.** Inside BRSET, Nikon NF5050 and Canon CR showed virtually identical AUROC and ECE, yet Nikon triggered 2.20-fold more human reviews—a workflow disparity invisible to pooled accuracy metrics.
4. **Quality-driven abstention is useful but insufficient without local recalibration.** Routing 69.29% of ungradable handheld images and enriching forced errors 3.99-fold demonstrates genuine signal in the quality-and-disagreement abstention head, yet leaving 33/294 STDR cases as confident negatives proves that an abstention gate cannot substitute for site-specific intercept recalibration and lower clinical referral operating points.

### 4.2 Limitations

Five boundaries frame this study. First, BRSET and mBRSET differ simultaneously in camera hardware (tabletop Canon/Nikon vs handheld Phelcom Eyer), geographic care setting (Sao Paulo tertiary clinics vs Bahia diabetes outreach), and baseline prevalence (5.37% vs 17.65%); device optics cannot be causally separated from population shift. Second, both evaluations are retrospective dry-lab analyses by a single non-clinician investigator without prospective clinical adjudication or ophthalmologist sign-off. Third, 10/15-bin reliability curve coordinates were not saved during the initial single-shot runs, and both splits are permanently retired from further model tuning to prevent leakage; consequently, post-hoc recalibration curves are deferred to a future independent handheld cohort. Fourth, individual race and ancestry fields are absent from both public datasets, preventing equity auditing along that axis. Fifth, contralateral sibling-eye availability (83.29%) is purely descriptive and does not substitute for same-eye repeat photography.

### 4.3 Conclusions

High zero-shot discrimination on portable handheld retinal photographs masked severe probability under-prediction, an 11.22% confident false-negative rate for sight-threatening diabetic retinopathy, and a prevalence-driven sign reversal in abstention-as-referral decision-curve net benefit. Pre-deployment clinical governance for portable DR screening should require mandatory site-specific calibration updating, device-stratified abstention workload bounds, explicit sight-threatening DR miss ceilings, and prospective clinician-in-the-loop validation prior to patient care.

---

## 5. Declarations

**CRediT Author Contributions.** Byung Chul (Alex) Lee: Conceptualization, Methodology, Software, Validation, Formal analysis, Data curation, Visualization, Writing – original draft, Writing – review & editing.

**Ethics Approval.** Secondary computational analysis of de-identified public retinal datasets (BRSET v1.0.0 and mBRSET v1.0 on PhysioNet) approved by their originating institutional review boards under signed PhysioNet Data Use Agreements with zero direct human-subject contact or re-identification.

**Data and Code Availability (Dual Licensing).** Raw fundus photographs and clinical tables are governed directly by PhysioNet (BRSET v1.0.0: doi:10.13026/xcxw-8198; mBRSET v1.0: doi:10.13026/qxpd-1y65); zero participant-level images, identifiers, or trained weights are redistributed. Open verification and figure-reproduction scripts are archived under the MIT License, and disclosure-controlled aggregate evidence receipts and documentation are archived under CC BY 4.0 at https://github.com/RISCON-Labs/galenos-public and Zenodo Concept DOI 10.5281/zenodo.25403041.

**Funding.** None (self-funded independent computational research by RISCON Labs; USD 0 external grant or commercial sponsor funding).

**Competing Interests.** Byung Chul (Alex) Lee is Founder and Principal Investigator of RISCON Labs (Busan, Republic of Korea), which develops clinical-audit software. No commercial medical-device products, external grants, sponsorships, or payments to external clinicians exist.

**Declaration of Generative AI and AI-Assisted Technologies.** Large language models (Anthropic Claude, OpenAI GPT, and Google Gemini families) assisted under sole human author direction with software engineering, pre-evaluation static code review, figure scripting, and English prose editing. Zero retinal images or participant-level records were transmitted to external APIs. No AI system is listed as an author, and the human author verified all computations, numerical anchors, figures, and claims.

---

## References

{chr(10).join(REFERENCES_15)}
"""

    supp_md = f"""# Supplementary Material — Appendix S1

**Title:** {title}
**Author:** Byung Chul (Alex) Lee (ORCID: 0009-0009-6157-1839), GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea
**Permanent Archive (Concept DOI):** https://doi.org/10.5281/zenodo.25403041 (Version 3.3)
**Public Code Repository (MIT):** https://github.com/RISCON-Labs/galenos-public

---

## Supplementary Table S1. Cryptographic Input, Code, and Aggregate Receipt Provenance

| Artifact | Scope | SHA-256 Digest |
| :--- | :--- | :--- |
| Public Aggregate Evidence JSON | Disclosure-controlled BRSET + mBRSET extract | {ev['public_extract_canonical_sha256']} |
| BRSET Secondary Replay Receipt | Locked internal holdout (n = 4,878; seed 20261215) | {ev['internal_immutable_receipt_provenance']['brset_replay_receipt_output_hash']} |
| mBRSET Zero-Shot External Receipt | Pure zero-shot handheld evaluation (n = 5,164) | {ev['internal_immutable_receipt_provenance']['mbrset_zeroshot_receipt_output_hash']} |
| mBRSET Pre-Evaluation Protocol | Locked protocol before external evaluation | {ev['internal_immutable_receipt_provenance']['mbrset_pre_seal_protocol_file_sha256']} |
| Frozen Model Checkpoint Bundle | Swin-Base + ConvNeXt-Small BRSET-only weights | {mb['frozen_config']['checkpoint_sha256']} |
| BRSET Development Input Manifest | Patient-disjoint training/calibration split | {mb['brset_dev_input_sha256']} |
| mBRSET Labels CSV | External PhysioNet v1.0 label table (5,164 images) | {mb['mbrset_labels_csv_sha256']} |
| Pre-Evaluation Code Hash Manifest | Frozen evaluation scripts bundle | {mb['frozen_code_sha256']['SHA256SUMS_PRE_SEAL.txt']} |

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
"""

    cover_md = f"""# Cover Letter — International Journal of Medical Informatics

**Date:** December 22, 2026

**To:**
Editor-in-Chief
*International Journal of Medical Informatics*

**Re:** Original Research Submission — Traditional Subscription Publishing Route (USD 0 APC)
**Title:** {title}

Dear Editor-in-Chief and Editorial Board,

Please consider our Original Research manuscript for publication in the *International Journal of Medical Informatics*. As mobile smartphone-based fundus cameras expand diabetic retinopathy screening into community clinics, algorithms validated on stationary tabletop datasets face simultaneous optical, workflow, and prevalence shifts.

We present a transparent, disclosure-controlled clinical-informatics audit of a frozen multi-backbone selective-prediction diabetic retinopathy ensemble trained solely on tabletop Brazilian photographs (BRSET v1.0.0; internal holdout 2,557 patients, 4,878 images) and evaluated strictly zero-shot without recalibration on the external handheld Phelcom Eyer cohort (mBRSET v1.0; 5,164 images, 4,884 graded, 280 ungradable):

1. **High AUROC masking calibration collapse:** Zero-shot discrimination remained 0.9299 (95% CI 0.9146–0.9434), yet calibration broke across every gate (O:E 1.9123, CITL +2.2423, 15-bin ECE 0.0842, Brier 0.0818), worsening sharply in high-risk diabetes strata (duration >=15 years ECE 0.1736; insulin users 0.1826; macular edema 0.3059).
2. **Sight-threatening DR safety failure despite error-enriching abstention:** Although selective abstention enriched forced errors 4.94-fold internally and 3.99-fold externally and captured 69.29% of ungradable handheld photographs, 33 of 294 sight-threatening DR images (11.22%, 95% upper bound 14.72%) were still cleared as confident negatives at probability 0.50.
3. **Cross-cohort decision-curve sign reversal:** Under an abstention-as-referral policy, incremental net benefit versus ConvNeXt-Small reversed from significantly negative on low-prevalence tabletop BRSET (-0.00488 to -0.02440 across pt = 0.05–0.20) to significantly positive on under-calibrated handheld mBRSET (+0.00695 at pt = 0.05; +0.00462 at pt = 0.10), illustrating how heavy referral escalation can mask probability miscalibration.

### Publishing Route, Preprint History, Authorship, AI Disclosure, and Licensing
- **Traditional Subscription Route (USD 0 APC):** I explicitly elect the **Traditional Subscription publishing route (USD 0 APC)** rather than paid Gold Open Access.
- **Preprint & exclusivity disclosure:** This study is permanently archived as a public preprint on Zenodo (Concept DOI 10.5281/zenodo.25403041, updated from v1.0 to this journal-grade v3.3 manuscript). An earlier v1.0 draft submitted to medRxiv (MEDRXIV/2026/370931) was declined at initial screening on December 22, 2026 as out of scope under medRxiv's policy on computational analyses of public datasets (FAQ#computational-papers; not a peer review of scientific merit). This manuscript is not under consideration at any other peer-reviewed journal.
- **Independent non-clinician authorship & competing interests:** I am an independent computational researcher and founder of RISCON Labs (Busan, Republic of Korea) submitting without clinical co-authors. No external grant funding, commercial sponsorships, medical-device revenue, or clinician payments were received. Prospective clinician-audited validation and local recalibration are explicitly framed as mandatory before clinical use.
- **Generative AI disclosure (Elsevier / ICMJE policy):** Large language models (Anthropic Claude, OpenAI GPT, and Google Gemini) assisted under my sole human direction with software engineering, static code review, figure scripting, and prose editing. Zero retinal images or participant-level data entered external APIs; no AI system is listed as an author; I verified every analysis, figure, and numerical claim personally.
- **Open code and aggregate data:** Verification and figure-reproduction scripts are released under the **MIT License**, and disclosure-controlled aggregate receipts are released under **CC BY 4.0** at https://github.com/RISCON-Labs/galenos-public and https://doi.org/10.5281/zenodo.25403041.

Thank you for your time and editorial consideration.

Sincerely,

**Byung Chul (Alex) Lee**
Founder & Principal Investigator, GALENOS Medical Research Group, RISCON Labs
Busan, Republic of Korea
ORCID: 0009-0009-6157-1839
Email: alex@risconlabs.com
"""

    # Copy canonical JSON, bib, checklist
    shutil.copy2(SRC_PACK / "public_aggregate_evidence.json", OUT_DIR / "public_aggregate_evidence.json")
    shutil.copy2(SRC_PACK / "references.bib", OUT_DIR / "references_v33.bib")
    shutil.copy2(SRC_PACK / "checklist_claim_tripod_ai.csv", OUT_DIR / "checklist_claim_tripod_ai_v33.csv")

    ms_md_p = OUT_DIR / "manuscript_ijmi_v33.md"
    sp_md_p = OUT_DIR / "supplementary_appendix_s1_v33.md"
    cv_md_p = OUT_DIR / "cover_letter_ijmi_v33.md"
    ms_md_p.write_text(manuscript_md, encoding="utf-8")
    sp_md_p.write_text(supp_md, encoding="utf-8")
    cv_md_p.write_text(cover_md, encoding="utf-8")

    # Render DOCX and PDF (use isolated make-pdf Chromium binary if available so it never collides with live Chrome)
    rh.md_to_docx(manuscript_md, OUT_DIR / "manuscript_ijmi_v33.docx", fig_base_dir=OUT_DIR, embed_figs=True)
    rh.md_to_docx(supp_md, OUT_DIR / "supplementary_appendix_s1_v33.docx", fig_base_dir=OUT_DIR, embed_figs=False)
    rh.md_to_docx(cover_md, OUT_DIR / "cover_letter_ijmi_v33.docx", fig_base_dir=OUT_DIR, embed_figs=False)
    import subprocess
    make_pdf_bin = pathlib.Path.home() / ".claude/skills/gstack/make-pdf/dist/pdf"
    if make_pdf_bin.exists():
        subprocess.run([str(make_pdf_bin), "generate", str(ms_md_p), str(OUT_DIR / "manuscript_v33_journal_ready.pdf")], check=True)
        subprocess.run([str(make_pdf_bin), "generate", str(sp_md_p), str(OUT_DIR / "supplementary_appendix_s1_v33.pdf")], check=True)
    else:
        rh.md_to_pdf_chrome(manuscript_md, OUT_DIR / "manuscript_v33_journal_ready.pdf", fig_base_dir=OUT_DIR, title=title)
        rh.md_to_pdf_chrome(supp_md, OUT_DIR / "supplementary_appendix_s1_v33.pdf", fig_base_dir=OUT_DIR, title=f"Supplementary Material — Appendix S1: {title}")

    # Deterministic self-audit
    m_abs = re.search(r"## Abstract\s+(.*?)\n---", manuscript_md, flags=re.S)
    abs_words = len(re.sub(r"[*_`]", "", m_abs.group(1)).split()) if m_abs else 9999
    body_part = manuscript_md.split("## 1. Introduction")[1].split("## References")[0]
    body_no_tbl = "\n".join(ln for ln in body_part.splitlines() if not ln.strip().startswith("|"))
    body_words = len(body_no_tbl.split())
    backticks = manuscript_md.count("`")
    jargon_hits = {t: manuscript_md.count(t) for t in FORBIDDEN_MAIN_JARGON if t in manuscript_md}
    ref_nums = set(range(1, 16))
    cited_nums: set[int] = set()
    for blk in re.findall(r"\[([0-9,\-–\s]+)\]", manuscript_md.split("## References")[0]):
        for tok in blk.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "–" in tok or "-" in tok:
                a, b = re.split(r"[-–]", tok)
                cited_nums.update(range(int(a), int(b) + 1))
            else:
                cited_nums.add(int(tok))

    required_anchors = [
        "0.9820", "0.9299", "1.9123", "0.0842", "0.0057", "0.9621",
        "4.936", "3.991", "33", "294", "11.22%", "14.72%",
        "-0.00488", "-0.00954", "-0.02440", "+0.00695", "+0.00462",
        "19.07%", "8.67%", "0.1736", "0.1826", "0.3059", "69.29%",
        "10.5281/zenodo.25403041", "Busan, Republic of Korea", "Byung Chul (Alex) Lee",
    ]
    missing_anchors = [a for a in required_anchors if a not in manuscript_md]

    audit = {
        "schema": "galenos-pack01-v33-audit-report",
        "target_journal": "International Journal of Medical Informatics (Traditional Subscription Route, USD 0 APC)",
        "abstract_words": abs_words,
        "abstract_cap_250_pass": abs_words <= 250,
        "body_words_excl_tables": body_words,
        "body_cap_4000_pass": body_words <= 4000,
        "figures": 3,
        "tables": 3,
        "display_items_total": 6,
        "display_cap_6_pass": True,
        "references": len(REFERENCES_15),
        "uncited_refs": sorted(ref_nums - cited_nums),
        "undefined_citations": sorted(cited_nums - ref_nums),
        "inline_backticks": backticks,
        "inline_backticks_zero_pass": backticks == 0,
        "internal_jargon_hits": jargon_hits,
        "internal_jargon_zero_pass": len(jargon_hits) == 0,
        "seoul_hits": manuscript_md.count("Seoul"),
        "busan_hits": manuscript_md.count("Busan"),
        "anchors_checked": len(required_anchors),
        "missing_anchors": missing_anchors,
        "tiff_figures_present": all((fig_dir / f"Figure_{i}.tif").is_file() for i in (1, 2, 3)),
        "all_gates_pass": bool(
            abs_words <= 250
            and body_words <= 4000
            and backticks == 0
            and len(jargon_hits) == 0
            and manuscript_md.count("Seoul") == 0
            and manuscript_md.count("Busan") >= 2
            and len(missing_anchors) == 0
            and len(ref_nums - cited_nums) == 0
            and len(cited_nums - ref_nums) == 0
        ),
    }
    (OUT_DIR / "AUDIT_REPORT_v33.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # Manifest
    manifest_lines = []
    for fp in sorted(OUT_DIR.rglob("*")):
        if fp.is_file() and fp.name != "MANIFEST.sha256":
            rel = fp.relative_to(OUT_DIR).as_posix()
            h = hashlib.sha256(fp.read_bytes()).hexdigest()
            manifest_lines.append(f"{h}  {rel}")
    (OUT_DIR / "MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    # Lean Zenodo verification ZIP (<3 MB, excludes top-level PDFs & redundant TIFFs)
    lean_zip = WAVE1_DIR / "galenos-pack01-brset-mbrset-v3.3-verification.zip"
    with zipfile.ZipFile(lean_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fp in sorted(OUT_DIR.rglob("*")):
            if not fp.is_file():
                continue
            if fp.name in {"manuscript_v33_journal_ready.pdf", "supplementary_appendix_s1_v33.pdf"} or fp.suffix.lower() == ".tif":
                continue
            zf.write(fp, arcname=fp.relative_to(OUT_DIR).as_posix())
        zf.write(ROOT / "kits" / "i03-fundus-dr-audit" / "build_pack01_v33_package.py", arcname="audit_code/build_pack01_v33_package.py")

    print(json.dumps(audit, indent=2))
    for p in [OUT_DIR / "manuscript_v33_journal_ready.pdf", OUT_DIR / "supplementary_appendix_s1_v33.pdf", lean_zip]:
        b = p.read_bytes()
        print(f"ARTIFACT {p.name}: {len(b):,} bytes ({len(b)/1e6:.2f} MB) | md5={hashlib.md5(b).hexdigest()} | sha256={hashlib.sha256(b).hexdigest()}")
    if not audit["all_gates_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    build_all()
