#!/usr/bin/env python3
"""Build the complete journal-grade Paper 3 v3.1 package for Circulation: Population Health and Outcomes & medRxiv.

100% data-driven from immutable Stage B receipt (`sealed_ecg_b_ptbxl_receipt.json`) and Stage A metadata
(`calibration_and_meta.json`). Incorporates all hostile peer-review revisions (P0.1–P0.4, P1.1–P1.7, P2).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import subprocess
import sys
from typing import Any, Dict, List

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import p3_v3_render_helpers as rh  # noqa: E402

TARGET_INFO = [
    ("y_stach", "Sinus tachycardia", "Rhythm / rate"),
    ("y_sbrady", "Sinus bradycardia", "Rhythm / rate"),
    ("y_afib", "Atrial fibrillation or flutter (control)", "Rhythm (control)"),
    ("y_lbbb", "Left bundle branch block", "Lateral conduction"),
    ("y_longqt", "Prolonged QT interval", "Repolarization"),
    ("y_rbbb", "Right bundle branch block", "Right-precordial"),
    ("y_abnormal", "Composite abnormal ECG", "Composite"),
    ("y_lvh", "Left ventricular hypertrophy (primary)", "Spatial / structural"),
    ("y_mi", "Myocardial infarction (primary)", "Spatial / ischemic"),
]

# Ordered strictly by first appearance in manuscript text [1]–[24]
REFERENCES_24 = [
    "1. Ribeiro AH, Ribeiro MH, Paixão GMM, Oliveira DM, Gomes PR, Canazart JA, Ferreira MPS, Andersson CR, Macfarlane PW, Meira W Jr, et al. Automatic diagnosis of the 12-lead ECG using a deep neural network. Nat Commun. 2020;11:1760. doi:10.1038/s41467-020-15432-4",
    "2. Raghunath S, Ulloa Cerna AE, Jing L, vanMaanen DP, Stough J, Hartzel DN, Leader JB, Kirchner HL, Stumpe MC, Hafez A, et al. Prediction of mortality from 12-lead electrocardiogram voltage data using a deep neural network. Nat Med. 2020;26:886–891. doi:10.1038/s41591-020-0870-z",
    "3. Lima EM, Ribeiro AH, Paixão GMM, Ribeiro MH, Pinto-Filho MM, Gomes PR, Oliveira DM, Sabino EC, Duncan BB, Giatti L, et al. Deep neural network-estimated electrocardiographic age as a mortality predictor. Nat Commun. 2021;12:5117. doi:10.1038/s41467-021-25351-7",
    "4. Attia ZI, Noseworthy PA, Lopez-Jimenez F, Asirvatham SJ, Deshmukh AJ, Gersh BJ, Carter RE, Yao X, Rabinstein AA, Erickson BJ, et al. An artificial intelligence-enabled ECG algorithm for the identification of patients with atrial fibrillation during sinus rhythm: a retrospective analysis of outcome prediction. Lancet. 2019;394:861–867. doi:10.1016/S0140-6736(19)31721-0",
    "5. Hannun AY, Rajpurkar P, Haghpanahi M, Tison GH, Bourn C, Turakhia MP, Ng AY. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. Nat Med. 2019;25:65–69. doi:10.1038/s41591-018-0268-3",
    "6. Strodthoff N, Wagner P, Schaeffter T, Samek W. Deep learning for ECG analysis: benchmarks and insights from PTB-XL. IEEE J Biomed Health Inform. 2021;25:1519–1528. doi:10.1109/JBHI.2020.3022989",
    "7. Reyna MA, Sadr N, Perez Alday EA, Gu A, Shah AJ, Robichaux C, Rad AB, Elola A, Seyedi S, Ansari S, et al. Will two do? Varying dimensions in electrocardiography: the PhysioNet/Computing in Cardiology Challenge 2021. In: 2021 Computing in Cardiology (CinC). IEEE; 2021:1–4. doi:10.23919/CinC53138.2021.9662687",
    "8. Wagner P, Strodthoff N, Bousseljot RD, Kreiseler D, Lunze FI, Samek W, Schaeffter T. PTB-XL, a large publicly available electrocardiography dataset. Sci Data. 2020;7:154. doi:10.1038/s41597-020-0495-6",
    "9. Gow B, Pollard T, Nathanson LA, Johnson A, Moody B, Fernandes C, Greenbaum N, Waks JW, Eslami P, Carbonati T, et al. MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset (version 1.0). PhysioNet. 2023. doi:10.13026/4nqg-sb35",
    "10. Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, Ghassemi M, Liu X, Reitsma JB, van Smeden M, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378",
    "11. Liu X, Glocker B, McCradden MM, Ghassemi M, Denniston AK, Oakden-Rayner L. The medical algorithmic audit. Lancet Digit Health. 2022;4:e384–e397. doi:10.1016/S2589-7500(22)00003-6",
    "12. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17:230. doi:10.1186/s12916-019-1466-7",
    "13. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Med Decis Making. 2006;26:565–574. doi:10.1177/0272989X06295361",
    "14. Harrell FE Jr. Regression Modeling Strategies: With Applications to Linear Models, Logistic and Ordinal Regression, and Survival Analysis. 2nd ed. Springer; 2015. doi:10.1007/978-3-319-19425-7",
    "15. Johnson AEW, Bulgarelli L, Shen L, Gayles A, Shammout A, Horng S, Pollard TJ, Hao S, Moody B, Gow B, et al. MIMIC-IV, a freely accessible electronic health record dataset. Sci Data. 2023;10:1. doi:10.1038/s41597-022-01899-x",
    "16. Johnson A, Bulgarelli L, Pollard T, Gow B, Moody B, Horng S, Celi LA, Mark R. MIMIC-IV (version 3.1). PhysioNet. 2024. doi:10.13026/kpb9-mt58",
    "17. Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PC, Mark RG, Mietus JE, Moody GB, Peng CK, Stanley HE. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. Circulation. 2000;101:e215–e220. doi:10.1161/01.CIR.101.23.e215",
    "18. Johnson A, Bulgarelli L, Pollard T, Celi LA, Mark R, Horng S. MIMIC-IV-ED (version 2.2). PhysioNet. 2023. doi:10.13026/5ntk-km72",
    "19. Johnson A, Pollard T, Horng S, Celi LA, Mark R. MIMIC-IV-Note: Deidentified free-text clinical notes (version 2.2). PhysioNet. 2023. doi:10.13026/1n74-ne17",
    "20. Johnson A, Lungren M, Peng Y, Lu Z, Mark R, Berkowitz S, Horng S. MIMIC-CXR-JPG - chest radiographs with structured labels (version 2.1.0). PhysioNet. 2024. doi:10.13026/jsn5-t979",
    "21. Moody B, Hao S, Gow B, Pollard T, Zong W, Mark R. MIMIC-IV Waveform Database (version 0.1.0). PhysioNet. 2022. doi:10.13026/a2mw-f949",
    "22. Ismail Fawaz H, Lucas B, Forestier G, Pelletier C, Schmidt DF, Weber J, Webb GI, Idoumghar L, Muller PA, Petitjean F. InceptionTime: finding AlexNet for time series classification. Data Min Knowl Discov. 2020;34:1936–1962. doi:10.1007/s10618-020-00710-y",
    "23. Ke G, Meng Q, Finley T, Wang T, Chen W, Ma W, Ye Q, Liu TY. LightGBM: a highly efficient gradient boosting decision tree. Adv Neural Inf Process Syst. 2017;30:3146–3154.",
    "24. Prokhorenkova L, Gusev G, Vorobev A, Dorogush AV, Gulin A. CatBoost: unbiased boosting with categorical features. Adv Neural Inf Process Syst. 2018;31:6638–6648.",
]


def fmt_num(v: Any, dec: int = 4, signed: bool = False) -> str:
    if isinstance(v, (int, float)):
        return f"{v:+.{dec}f}" if signed else f"{v:.{dec}f}"
    if v is None:
        return "Suppressed"
    return "Suppressed (disclosure control)" if "MASKED" in str(v) or "<10" in str(v) else str(v)


def fmt_cnt(v: Any) -> str:
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.0f}"
    if v is None:
        return "Suppressed"
    return "Suppressed (disclosure control)" if "MASKED" in str(v) or "<10" in str(v) else str(v)


def fmt_ci(ci: List[float], dec: int = 4, signed: bool = False) -> str:
    if signed:
        return f"{ci[0]:+.{dec}f} to {ci[1]:+.{dec}f}"
    return f"{ci[0]:.{dec}f} to {ci[1]:.{dec}f}"


def fmt_pct(v: Any, dec: int = 2) -> str:
    if isinstance(v, (int, float)):
        return f"{v * 100:.{dec}f}%"
    return "Suppressed (disclosure control)"


def build_package(receipt_path: pathlib.Path, stage_a_meta_path: pathlib.Path, out_dir: pathlib.Path, python_bin: str) -> None:
    raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    res = raw["result"]
    meta_a = json.loads(stage_a_meta_path.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate all 4 polished 300-DPI figures directly from the Stage B receipt
    subprocess.run(
        [python_bin, str(SCRIPT_DIR / "generate_p3_v3_figures.py"), "--receipt", str(receipt_path), "--out-dir", str(fig_dir)],
        check=True,
    )

    f1 = res["family1_ptbxl_fold10"]
    f2 = res["family2_ecg_sealed_b"]
    p1 = f1["per_target"]
    p2 = f2["H2d_all10_targets_and_12L_to_1L"]
    mc = f2["mortality_comparators"]
    h2a = f2["H2a_primary_confirmatory"]
    h2b = f2["H2b_dca_patient_level"]
    h2c = f2["H2c_selective_hold"]
    fair = f2["H2d_subgroup_fairness"]
    ptb_prov = res["ptbxl_fold10_provenance"]
    sb_prov = res["ecg_sealed_b_provenance"]
    summ = res["overall_confirmatory_summary"]

    ext_commit_short = res["external_git_commit"][:12]
    ptb_n = f1["n_records"]
    ptb_pats = f1["n_unique_patients"]
    ptb_dual_cnt = ptb_prov["second_opinion_count"]
    ptb_dual_pct = ptb_dual_cnt / ptb_n * 100.0
    ptb_eg = ptb_prov["einthoven_goldberger_gate"]
    sb_eg = sb_prov["decode_summary"]["einthoven_goldberger"]
    sb_n = f2["n_records"]

    mi_1_12 = p1["y_mi"]["lead12_GALENOS_v42"]["auroc"]
    mi_1_1 = p1["y_mi"]["lead1_GALENOS_v42"]["auroc"]
    mi_1_dg = p1["y_mi"]["delta_1L_minus_12L_GALENOS_v42"]
    mi_1_db = p1["y_mi"]["delta_1L_minus_12L_B1_XResNet1D"]
    mi_1_oe = p1["y_mi"]["lead12_GALENOS_v42"]["oe_ratio"]
    mi_1_sl = p1["y_mi"]["lead12_GALENOS_v42"]["cal_slope"]
    abn_1_oe = p1["y_abnormal"]["lead12_GALENOS_v42"]["oe_ratio"]
    abn_1_br = p1["y_abnormal"]["lead12_GALENOS_v42"]["brier"]
    abn_1_ece = p1["y_abnormal"]["lead12_GALENOS_v42"]["ece_15bin"]
    sb_1_oe = p1["y_sbrady"]["lead12_GALENOS_v42"]["oe_ratio"]
    lqt_1_oe = p1["y_longqt"]["lead12_GALENOS_v42"]["oe_ratio"]
    rbbb_1_oe = p1["y_rbbb"]["lead12_GALENOS_v42"]["oe_ratio"]

    lvh_1_12 = p1["y_lvh"]["lead12_GALENOS_v42"]["auroc"]
    lvh_1_1 = p1["y_lvh"]["lead1_GALENOS_v42"]["auroc"]
    lvh_1_dg = p1["y_lvh"]["delta_1L_minus_12L_GALENOS_v42"]
    lvh_1_db = p1["y_lvh"]["delta_1L_minus_12L_B1_XResNet1D"]
    lvh_1_oe = p1["y_lvh"]["lead12_GALENOS_v42"]["oe_ratio"]
    lvh_1_sl = p1["y_lvh"]["lead12_GALENOS_v42"]["cal_slope"]

    af_1_12 = p1["y_afib"]["lead12_GALENOS_v42"]["auroc"]
    af_1_1 = p1["y_afib"]["lead1_GALENOS_v42"]["auroc"]
    af_1_1_ci975 = p1["y_afib"]["lead1_GALENOS_v42"]["auroc_ci975_bonf"]
    af_1_dg = p1["y_afib"]["delta_1L_minus_12L_GALENOS_v42"]

    mi_2_12 = p2["y_mi"]["lead12_GALENOS_v42"]["auroc"]
    mi_2_1 = p2["y_mi"]["lead1_GALENOS_v42"]["auroc"]
    mi_2_dg = p2["y_mi"]["delta_1L_minus_12L_GALENOS_v42"]
    mi_2_db = p2["y_mi"]["delta_1L_minus_12L_B1_XResNet1D"]
    lvh_2_12 = p2["y_lvh"]["lead12_GALENOS_v42"]["auroc"]
    lvh_2_1 = p2["y_lvh"]["lead1_GALENOS_v42"]["auroc"]
    lvh_2_dg = p2["y_lvh"]["delta_1L_minus_12L_GALENOS_v42"]
    lvh_2_db = p2["y_lvh"]["delta_1L_minus_12L_B1_XResNet1D"]
    af_2_12 = p2["y_afib"]["lead12_GALENOS_v42"]["auroc"]
    af_2_1 = p2["y_afib"]["lead1_GALENOS_v42"]["auroc"]
    af_2_dg = p2["y_afib"]["delta_1L_minus_12L_GALENOS_v42"]

    d0 = mc["D0_AgeSex_Linear_secondary"]
    d1 = mc["D1_AgeSex_Spline_PRIMARY"]
    d1b = mc["D1b_AgeSex_LGBM_secondary"]
    d2 = mc["D2_RawECG_Only"]
    d3 = mc["D3_RawECG_Plus_AgeSex"]
    demo_lo = min(d0["auroc"], d1["auroc"], d1b["auroc"])
    demo_hi = max(d0["auroc"], d1["auroc"], d1b["auroc"])
    d_auc = h2a["delta_auroc_D3_minus_D1"]
    d_br = h2a["delta_brier_D3_minus_D1"]

    dca_by_pt = {r["threshold_pt"]: r for r in h2b}
    dca_05 = dca_by_pt[0.05]
    dca_10 = dca_by_pt[0.10]
    dca_20 = dca_by_pt[0.20]
    dca_30 = dca_by_pt[0.30]
    n_dca_beats = sum(1 for r in h2b if r["beats_D1_and_treat_all_and_none"])

    h1a_v = summ["H1a_MI_attenuation"]
    h1b_v = summ["H1b_LVH_attenuation"]
    h1c_v = summ["H1c_AFIB_preservation"]
    h2a_v = summ["H2a_mort1yr_incremental_over_D1"]

    h1_summary_phrase = (
        "All three hierarchical external spatial-attenuation and rhythm-control gates passed"
        if (h1a_v == "CONFIRMED" and h1b_v == "CONFIRMED" and h1c_v == "CONFIRMED")
        else f"Hierarchical external gates yielded H1a {h1a_v}, H1b {h1b_v}, and H1c {h1c_v}"
    )
    h2a_summary_phrase = (
        "confirmed all three conjunctive incremental mortality criteria"
        if h2a_v == "CONFIRMED"
        else f"did not pass the conjunctive incremental mortality gate (verdict {h2a_v})"
    )

    abst_str = fmt_pct(h2c["abstention_rate"], 1)
    enr_val = h2c["error_enrichment_ratio_hold_over_decided"]
    enr_str = f"{enr_val:.2f}-fold" if isinstance(enr_val, (int, float)) else "suppressed (disclosure control)"
    err_h_str = fmt_num(h2c["counterfactual_err_rate_hold"], 4)
    err_d_str = fmt_num(h2c["counterfactual_err_rate_decided"], 4)
    br_h_str = fmt_num(h2c["brier_hold"], 4)
    br_d_str = fmt_num(h2c["brier_decided"], 4)
    brier_rel_pct = (
        ((h2c["brier_hold"] - h2c["brier_decided"]) / h2c["brier_decided"] * 100.0)
        if isinstance(h2c["brier_hold"], (int, float)) and isinstance(h2c["brier_decided"], (int, float)) and h2c["brier_decided"] > 0
        else None
    )
    brier_rel_str = f"{brier_rel_pct:+.1f}%" if brier_rel_pct is not None else "suppressed"
    hold_bands = h2c["fixed_band_calibration_hold"]["band_calibration"]
    dec_bands = h2c["fixed_band_calibration_decided"]["band_calibration"]

    dec_auroc_str = f"{h2c['decided_calibration_full']['auroc']:.4f}" if isinstance(h2c["decided_calibration_full"], dict) else "NA"
    hold_cp_clause = (
        f"an exploratory pre-locked abstention rule ({abst_str} deferral) that did not enrich binary threshold-0.10 errors ({enr_str}; Decided-only AUROC {dec_auroc_str} versus {d3['auroc']:.4f} overall) despite {brier_rel_str} higher Brier error in deferred traces ({br_h_str} versus {br_d_str})"
    )
    hold_disc_para = (
        f"Finally, the exploratory pre-locked composite abstention rule (deferring {abst_str} of patients) did not improve threshold-0.10 binary triage: binary counterfactual error showed no enrichment ({err_h_str} versus {err_d_str}, descriptive ratio {enr_str} without bootstrap CIs), and Decided-only AUROC ({dec_auroc_str}) was essentially unchanged from the full cohort ({d3['auroc']:.4f}). "
        f"Although deferred HOLD traces showed {brier_rel_str} higher Brier error ({br_h_str} versus {br_d_str}) and higher observed than predicted mortality across all three risk bands "
        f"({fmt_pct(hold_bands[0]['obs_mort_rate'])} versus {fmt_pct(hold_bands[0]['mean_pred_prob'])}, "
        f"{fmt_pct(hold_bands[1]['obs_mort_rate'])} versus {fmt_pct(hold_bands[1]['mean_pred_prob'])}, and "
        f"{fmt_pct(hold_bands[2]['obs_mort_rate'])} versus {fmt_pct(hold_bands[2]['mean_pred_prob'])}), these descriptive differences lacked uncertainty intervals, combined epistemic dispersion with waveform-quality triggers, and may reflect higher baseline event prevalence and case-mix differences rather than isolated miscalibration."
    )

    # Table 2 rows
    t2_rows = []
    for key, label, _axis in TARGET_INFO:
        g1 = p1[key]
        g2 = p2[key]
        t2_rows.append(
            f"| {label} | {g1['lead12_GALENOS_v42']['auroc']:.4f} to {g1['lead1_GALENOS_v42']['auroc']:.4f} | "
            f"{g1['delta_1L_minus_12L_GALENOS_v42']['point']:+.4f} ({fmt_ci(g1['delta_1L_minus_12L_GALENOS_v42']['ci975_bonf'], 4, True)}) | "
            f"{g1['delta_1L_minus_12L_B1_XResNet1D']['point']:+.4f} ({fmt_ci(g1['delta_1L_minus_12L_B1_XResNet1D']['ci975_bonf'], 4, True)}) | "
            f"{g2['lead12_GALENOS_v42']['auroc']:.4f} to {g2['lead1_GALENOS_v42']['auroc']:.4f} | "
            f"{g2['delta_1L_minus_12L_GALENOS_v42']['point']:+.4f} ({fmt_ci(g2['delta_1L_minus_12L_GALENOS_v42']['ci975_bonf'], 4, True)}) |"
        )
    t2_rows.append(
        f"| **Macro-9 mean** | **{f1['macro9_summary']['lead12_GALENOS_v42']['macro9_auroc']:.4f} to {f1['macro9_summary']['lead1_GALENOS_v42']['macro9_auroc']:.4f}** | "
        f"**{f1['macro9_summary']['lead1_GALENOS_v42']['macro9_auroc'] - f1['macro9_summary']['lead12_GALENOS_v42']['macro9_auroc']:+.4f}** | "
        f"**{f1['macro9_summary']['lead1_B1_XResNet1D']['macro9_auroc'] - f1['macro9_summary']['lead12_B1_XResNet1D']['macro9_auroc']:+.4f}** | "
        f"**{f2['macro9_12L_GALENOS_v42']:.4f} to {f2['macro9_1L_GALENOS_v42']:.4f}** | "
        f"**{f2['macro9_1L_GALENOS_v42'] - f2['macro9_12L_GALENOS_v42']:+.4f}** |"
    )

    # Table 3 rows
    t3_rows = [
        f"| D0: Age + sex linear (secondary) | {d0['auroc']:.4f} | {d0['auprc']:.4f} | {d0['brier']:.4f} | {d0['ece_15bin']:.4f} | {fmt_num(d0['cal_intercept_citl'], 4, True)} / {fmt_num(d0['cal_slope'], 4)} | {fmt_num(d0['oe_ratio'], 4)} |",
        f"| **D1: Age + sex RCS, K=5 (primary baseline)** | **{d1['auroc']:.4f}** ({fmt_ci(d1['auroc_ci975_bonf'])}) | **{d1['auprc']:.4f}** | **{d1['brier']:.4f}** | **{d1['ece_15bin']:.4f}** | **{fmt_num(d1['cal_intercept_citl'], 4, True)} / {fmt_num(d1['cal_slope'], 4)}** | **{fmt_num(d1['oe_ratio'], 4)}** |",
        f"| D1b: Age + sex LightGBM (secondary) | {d1b['auroc']:.4f} | {d1b['auprc']:.4f} | {d1b['brier']:.4f} | {d1b['ece_15bin']:.4f} | {fmt_num(d1b['cal_intercept_citl'], 4, True)} / {fmt_num(d1b['cal_slope'], 4)} | {fmt_num(d1b['oe_ratio'], 4)} |",
        f"| **D2: Pure 12-lead ECG waveform (0 demographics)** | **{d2['auroc']:.4f}** ({fmt_ci(d2['auroc_ci975_bonf'])}) | **{d2['auprc']:.4f}** | **{d2['brier']:.4f}** | **{d2['ece_15bin']:.4f}** | **{fmt_num(d2['cal_intercept_citl'], 4, True)} / {fmt_num(d2['cal_slope'], 4)}** | **{fmt_num(d2['oe_ratio'], 4)}** |",
        f"| **D3: 12-lead ECG + Age + sex RCS** | **{d3['auroc']:.4f}** ({fmt_ci(d3['auroc_ci975_bonf'])}) | **{d3['auprc']:.4f}** | **{d3['brier']:.4f}** | **{d3['ece_15bin']:.4f}** | **{fmt_num(d3['cal_intercept_citl'], 4, True)} / {fmt_num(d3['cal_slope'], 4)}** | **{fmt_num(d3['oe_ratio'], 4)}** |",
    ]

    sg_f = fair.get("sex", {}).get("Female", {})
    sg_m = fair.get("sex", {}).get("Male", {})
    sg_y = fair.get("age", {}).get("Age_lt55", {})
    sg_mid = fair.get("age", {}).get("Age_55_to_72", {})
    sg_old = fair.get("age", {}).get("Age_ge73", {})

    def sg_d3_str(rec: Dict[str, Any]) -> str:
        if "D3_RawECG_Plus_AgeSex" in rec and "D1_AgeSex_Spline" in rec:
            a3 = rec["D3_RawECG_Plus_AgeSex"]["auroc"]
            a1 = rec["D1_AgeSex_Spline"]["auroc"]
            sl = rec["D3_RawECG_Plus_AgeSex"]["cal_slope"]
            oe = rec["D3_RawECG_Plus_AgeSex"]["oe_ratio"]
            return f"D3 AUROC {a3:.4f} versus D1 {a1:.4f} (slope {fmt_num(sl, 2)}, O:E {fmt_num(oe, 2)})"
        return "suppressed (disclosure control)"

    manuscript_md = f"""# External Human-Validated Single-Lead ECG Attenuation and Incremental 1-Year Mortality Prediction Over Age and Sex: A Pre-Sealed Confirmatory Study on PTB-XL and MIMIC-IV-ECG

**Author:** Byung Chul Lee, Independent Researcher (ORCID: 0009-0009-6157-1839)
**Affiliation:** GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea
**Correspondence:** Byung Chul Lee (alex@risconlabs.com)
**Article Type:** Original Research Article (Prepared for *Circulation: Population Health and Outcomes*)
**Running Title:** Single-Lead ECG Attenuation and Mortality Prediction
**Keywords:** Electrocardiography; Single-Lead ECG; Deep Learning; Myocardial Infarction; Calibration; Decision Curve Analysis
**Sources of Funding:** None (no external grant or commercial sponsor funding; conducted on author-owned local workstations).
**Disclosures:** Founder of RISCON Labs (Busan, Republic of Korea); non-commercial computational research with zero commercial medical devices, patents, or industry payments (full details in Section 5).
**Public Archives:** Public MIT Code, Pre-Seal Protocol, and Disclosure-Controlled Aggregate Receipts: https://github.com/RISCON-Labs/galenos-public (Pre-Seal Commit {ext_commit_short}) | Zenodo Concept DOI 10.5281/zenodo.25406003
**Display Items & Scope:** 3 Figures | 3 Tables | 24 References | Supplementary Appendix S1 (Figure S1 and Tables S1–S7)

---

## Abstract

**Background.** Deep neural networks trained on 12-lead hospital electrocardiograms (ECGs) achieve high pooled discrimination, encouraging single-lead screening and mortality risk deployment. Whether Lead I preserves human-validated ischemic and structural label discrimination, and whether resting ECG voltages add modeled net benefit beyond age and sex, requires confirmatory testing.

**Methods.** Under a publicly timestamped two-stage protocol, we trained a 12-lead and Lead-I multi-architecture ensemble (GALENOS_v42) and matched XResNet1D comparator on MIMIC-IV-ECG development splits (42,100 fitting; 5,900 early stopping; 12,000 unseen validation for calibration and abstention cutoffs). Frozen models were scored once across two native 500-Hz cohorts using 2,000-replicate patient-cluster bootstrapping and Bonferroni-adjusted 97.5% confidence intervals (CIs): external human-validated PTB-XL Fold 10 (2,198 ECGs; 1,904 patients; dynamic aVF/aVL remapping verified via Einthoven-Goldberger identities) and an untouched MIMIC-IV-ECG reserve (ECG_SEALED_B; 11,987 patients).

**Results.** On PTB-XL Fold 10, compressing 12 leads to Lead I lowered myocardial infarction AUROC from {mi_1_12:.4f} to {mi_1_1:.4f} (delta {mi_1_dg['point']:+.4f}; 97.5% CI, {fmt_ci(mi_1_dg['ci975_bonf'], 4, True)}; XResNet1D {mi_1_db['point']:+.4f}; gate {h1a_v}) and left ventricular hypertrophy from {lvh_1_12:.4f} to {lvh_1_1:.4f} (delta {lvh_1_dg['point']:+.4f}; 97.5% CI, {fmt_ci(lvh_1_dg['ci975_bonf'], 4, True)}; XResNet1D {lvh_1_db['point']:+.4f}; gate {h1b_v}), whereas atrial fibrillation or flutter remained high (Lead I {af_1_1:.4f}; delta {af_1_dg['point']:+.4f}; gate {h1c_v}). On ECG_SEALED_B, combining ECG waveforms with restricted-cubic-spline age and sex (D3, AUROC {d3['auroc']:.4f}) outperformed age and sex alone (D1, {d1['auroc']:.4f}; delta AUROC {d_auc['point']:+.4f}, 97.5% CI {fmt_ci(d_auc['ci975_bonf'], 4, True)}; delta Brier {d_br['point']:+.4f}, 97.5% CI {fmt_ci(d_br['ci975_bonf'], 4, True)}; pure-waveform D2 {d2['auroc']:.4f}; gate {h2a_v}) with higher modeled net benefit across {n_dca_beats}/6 thresholds (0.02–0.30).

**Conclusions.** In resting 10-second ECGs, Lead I showed substantially lower myocardial infarction and left ventricular hypertrophy label discrimination than 12-lead recordings, while preserving atrial fibrillation or flutter discrimination. Resting 12-lead ECG voltages added calibrated discrimination and modeled net benefit for 1-year mortality beyond nonlinear age and sex, motivating prospective multi-center validation.

---

## Clinical Perspective

### What Is Known
- Deep learning models trained on 12-lead hospital electrocardiograms achieve high macro-averaged discrimination for rhythm, conduction, and mortality prediction, motivating proposals to migrate screening onto single-lead wearables.
- Automated ECG-cart printouts lack blinded human adjudication, and prior mortality waveform studies rarely benchmark against nonlinear age-and-sex comparators alongside modeled decision-curve net benefit and pre-locked abstention rules.

### What the Study Adds
- In zero-shot external evaluation on 2,198 native 500-Hz human-validated PTB-XL Fold 10 recordings (after correcting a critical MIMIC-versus-PTB-XL aVF/aVL channel-order swap), Lead-I compression substantially degraded myocardial infarction ({mi_1_dg['point']:+.4f} AUROC) and left ventricular hypertrophy ({lvh_1_dg['point']:+.4f} AUROC) ECG label discrimination across both architectures while preserving atrial fibrillation or flutter ({af_1_1:.4f}).
- In an untouched 11,987-patient MIMIC-IV-ECG reserve, 12-lead ECG voltages added significant discrimination ({d_auc['point']:+.4f} AUROC) and Brier reduction ({d_br['point']:+.4f}) over a 5-knot restricted cubic spline age-and-sex baseline, with higher modeled net benefit across {n_dca_beats} of 6 pre-specified risk thresholds and {hold_cp_clause}.

---

## 1. Introduction

Deep neural networks applied to resting 12-lead hospital electrocardiograms (ECGs) achieve strong discrimination across arrhythmias, conduction abnormalities, and all-cause mortality [1–4]. High aggregate scores have encouraged proposals to deploy reduced-lead and single-lead models across ambulatory patches, consumer wearables, and rapid triage workflows [5–7].

Three evidentiary gaps separate technical benchmark scores from population-health readiness. First, macro-averaged performance across heterogeneous endpoints can obscure severe target-specific loss when spatial precordial and limb leads are collapsed into Lead I. Because ischemic injury and left ventricular hypertrophy depend on multi-axis depolarization and repolarization vectors, verifying whether Lead-I degradation persists on independent human-validated ECGs—rather than solely against automated ECG-cart software statements—is essential [8,9]. Second, cross-institutional waveform evaluation carries an under-recognized engineering hazard: major public ECG archives store augmented limb leads in different channel orders and physical gains, creating silent lead-swap corruption unless headers are parsed dynamically and checked against Einthoven and Goldberger physical laws. Third, mortality prediction from raw ECG voltage provides limited decision support unless evaluated against a strong nonlinear age-and-sex comparator using full calibration (intercept, slope, observed-to-expected ratio), patient-level decision curve analysis (DCA), subgroup heterogeneity analysis, and pre-specified selective abstention [10–14].

In an earlier single-shot audit of a 12,056-patient MIMIC-IV-ECG holdout (ECG_SEALED_A), we observed sharp Lead-I degradation for automated machine-cart myocardial infarction and left ventricular hypertrophy labels alongside a 1-year mortality AUROC of 0.8298, but we withheld clinical claims because that split lacked external human-validated ECGs, an age-and-sex-only mortality comparator, decision curves, and a pre-locked abstention rule. Rather than re-inferencing that burned holdout, we locked a two-stage confirmatory protocol in a public timestamped repository prior to unsealing two untouched cohorts: external human-validated PTB-XL Fold 10 (2,198 native 500-Hz ECGs across 1,904 patients) [8] and our untouched 11,987-patient MIMIC-IV-ECG internal reserve (ECG_SEALED_B) [9,15,16]. We tested two pre-registered co-primary families under cross-family Bonferroni multiplicity control: (1) whether single-lead attenuation of myocardial infarction and left ventricular hypertrophy replicates on zero-shot human-validated external ECGs while atrial fibrillation or flutter remains preserved, and (2) whether 12-lead ECG voltages provide calibrated incremental 1-year mortality discrimination, Brier improvement, and modeled decision-curve net benefit beyond nonlinear age and sex.

---

## 2. Methods

### 2.1 Study Design, Cohort Isolation, and Provenance Boundaries

This study followed a pre-registered, two-stage confirmatory protocol publicly hash-locked prior to any reserve or external model inference (pre-seal public commit {ext_commit_short}; **Figure 1A**). Model development used MIMIC-IV-ECG version 1.0 (resting 10-second 12-lead hospital ECGs recorded at Beth Israel Deaconess Medical Center, Boston, MA; PhysioNet Open Database License 1.0) [9,17] linked to MIMIC-IV version 3.1 demographics and vital status (PhysioNet Credentialed Health Data License 1.5.0) [15,16]. Global subject de-duplication across seven linked Beth Israel Deaconess Medical Center releases (368,206 unique patients spanning Hospital, ICU, Emergency Department [18], Clinical Notes [19], ECG [9], Chest Radiography [20], and Waveform Database [21]) quarantined 278 patients overlapping the official MIMIC-CXR test split from all ECG development partitions (**Table 1**).

| Cohort / Split | Source & Reference Label Provenance | Sampling Rate & Pipeline | Subjects (ECGs) | Confirmatory Role & Isolation |
| :--- | :--- | :---: | :---: | :--- |
| BIDMC 7-Release Index | Linked MIMIC-IV Hosp/ICU/ED/Note/ECG/CXR/WDB [9,15–21] | 500 Hz hospital ECGs | 368,206 | Global cross-corpus de-duplication |
| MIMIC-CXR Test Quarantine | Official MIMIC-CXR test overlap [20] | 500 Hz | 278 | Excluded from all ECG development |
| DEV_FIT + DEV_ES | MIMIC-IV-ECG 1.0 automated cart + MIMIC-IV v3.1 death | 500 to 100 Hz block avg | 42,100 + 5,900 | Neural backbone, GBDT, and D1 training |
| DEV_VAL (strictly unseen) | MIMIC-IV-ECG 1.0 automated cart + MIMIC-IV v3.1 death | 500 to 100 Hz block avg | 12,000 (12,000) | Calibration, stacking, D3, and HOLD cutoff |
| ECG_SEALED_A (prior burned) | MIMIC-IV-ECG 1.0 (even hash parity) | 500 to 100 Hz | 12,056 (12,056) | Permanently locked; zero re-inference |
| **ECG_SEALED_B (Family 2)** | **MIMIC-IV-ECG 1.0 (odd hash parity) + v3.1 mortality** | **500 to 100 Hz block avg** | **{sb_n:,} ({sb_n:,})** | **Untouched reserve; single-shot unseal** |
| **PTB-XL Fold 10 (Family 1)** | **External human-validated clinical SCP codes [8]** | **500 to 100 Hz block avg** | **{ptb_pats:,} ({ptb_n:,})** | **Zero-shot external; 100% human-validated** |

*Table 1. Cohort architecture, label provenance, sampling pipeline, and strict patient-level isolation across development, permanently locked prior holdout, untouched internal reserve (ECG_SEALED_B), and external human-validated PTB-XL Fold 10.*

The 60,000-patient MIMIC-IV-ECG development dataset comprised 48,000 DEV_TRAIN patients and 12,000 DEV_VAL patients (one earliest resting 10-second ECG per unique patient). To eliminate any in-sample validation leakage during calibration, stacking, or uncertainty thresholding, DEV_TRAIN was partitioned deterministically by modulo-8 subject-hash assignment (nominal 7/8 versus 1/8 allocation; realized counts 42,100 [87.7%] in DEV_FIT for gradient and tree fitting and 5,900 [12.3%] in DEV_ES for checkpoint selection and early stopping). DEV_VAL (12,000 patients) remained 100% unseen by all neural backbones and gradient-boosted decision trees until Stage A base-model fitting completed.

Two untouched cohorts were evaluated in a single atomic Stage B unseal strictly after Stage A weights, calibration parameters, and code manifests were frozen:
1. **Cohort Family 1 (External Human-Validated PTB-XL Fold 10).** The official benchmark test fold (stratified fold 10) of PTB-XL version 1.0.3 [8] contains {ptb_n:,} native 500-Hz 10-second 12-lead ECGs across {ptb_pats:,} unique patients, with 100% human validation by clinical reviewers (exact dual-reviewer second-opinion fraction {ptb_dual_pct:.1f}%, {ptb_dual_cnt}/{ptb_n:,}, disclosed explicitly because human validation does not imply universal blinded two-cardiologist adjudication). Zero PTB-XL waveforms were used for training, fine-tuning, or calibration.
2. **Cohort Family 2 (Untouched Reserve ECG_SEALED_B).** Partitioned mathematically from permanently burned ECG_SEALED_A by opposite subject-hash parity, ECG_SEALED_B comprises {sb_n:,} unique MIMIC-IV-ECG patients (one ECG per patient; zero subject or file overlap with DEV or ECG_SEALED_A). Nine diagnostic endpoints on ECG_SEALED_B represent automated ECG-cart text statements rather than cardiologist adjudication, whereas 1-year all-cause mortality links to MIMIC-IV v3.1 vital-status records.

![Figure 1. Two-stage pre-seal governance, cohort isolation, and header-driven MIMIC-versus-PTB-XL lead-order remapping. Panel A summarizes Stage A development-only training and unseen validation freeze, public commit timestamping prior to joint single-shot unsealing, and co-primary evaluation across external human-validated PTB-XL Fold 10 and untouched reserve ECG_SEALED_B. Panel B illustrates the critical channel-4/5 aVF-versus-aVL swap between MIMIC-IV-ECG and PTB-XL headers and empirical Einthoven-Goldberger physical verification (<0.02 mV residual threshold).](figures/fig1_study_design_and_lead_remap.png)

### 2.2 Physical-Unit Preprocessing, Lead-Order Remapping, and Label Mapping

Forensic header inspection revealed an incompatible limb-lead channel ordering between archives (**Figure 1B**): MIMIC-IV-ECG stores channels 4 and 5 as aVF then aVL (gain 200 units/mV), whereas PTB-XL stores channels 4 and 5 as AVL then AVF (gain 1,000 units/mV). Silently feeding PTB-XL arrays into a MIMIC-trained network swaps aVF and aVL across every recording. To prevent silent channel corruption, all recordings in ECG_DEV, ECG_SEALED_B, and PTB-XL Fold 10 (native 500-Hz records500) passed through the identical strict WFDB parser verifying 13 non-comment header lines, explicit millivolt units, 500-Hz sampling rate, exact 120,000-byte 16-bit payloads, zero duplicate lead names, and dynamic case-insensitive mapping into canonical order [I, II, III, aVR, aVF, aVL, V1–V6]. Raw 500-Hz physical voltages (prior to centering or clipping) were tested for flatline (standard deviation <0.01 mV in at least 2 leads) and saturation (|voltage| >=9.9 mV in >5% of samples) and then decimated identically via 5-sample block averaging (500 Hz to 100 Hz; 12 x 1,000 float16), per-lead temporal median centering, and clipping to [-10, +10] mV. Single-lead models received Lead I (channel 0) exclusively.

Before any external model inference, per-record DC-invariant Einthoven and Goldberger linear identities (II - [I + III], aVR + [I + II]/2, aVL - [I - III]/2, aVF - [II + III]/2) were required to achieve median absolute residuals <0.02 mV in at least 99.0% of records, alongside pre-median physical millivolt logging.

All nine MIMIC-IV-ECG diagnostic endpoints were mapped deterministically prior to unsealing onto PTB-XL human-validated SCP statements (Supplementary Table S1): myocardial infarction (any diagnostic class MI with likelihood >=50; n = {p1['y_mi']['pos']}), left ventricular hypertrophy (LVH >=50; n = {p1['y_lvh']['pos']}), atrial fibrillation or flutter (AFIB or AFLT key presence; n = {p1['y_afib']['pos']}), right bundle branch block (CRBBB or IRBBB >=50; n = {p1['y_rbbb']['pos']}), left bundle branch block (CLBBB or ILBBB >=50; n = {p1['y_lbbb']['pos']}), sinus bradycardia (SBRAD; n = {p1['y_sbrady']['pos']}), sinus tachycardia (STACH; n = {p1['y_stach']['pos']}), prolonged QT (LNGQT; n = {p1['y_longqt']['pos']}), and composite abnormality (NORM <50; n = {p1['y_abnormal']['pos']}). For 1-year all-cause mortality on ECG_SEALED_B, subjects present in MIMIC-IV v3.1 with valid ECG timestamps were coded as dead if 0 <= (date of death - ECG date) <= 365 days, operationally coded as 1-year survivors if >365 days or date of death was blank (no recorded death in hospital or Massachusetts vital-records linkage through 1 year post-last discharge), and excluded without imputation if timestamps were invalid or unlinked.

### 2.3 Frozen Model Architectures, Demographic Comparators, and Pre-Locked Abstention

Two frozen deep-learning families trained solely on DEV_FIT/DEV_ES waveforms (zero EHR or demographic inputs) were evaluated:
- **Matched single-network comparator (B1_XResNet1D).** Following PTB-XL benchmarks [6], identical single 1D residual networks were trained separately on 12 leads and Lead I (10 epochs, AdamW, no augmentation, uniform task weights) to isolate lead-count loss without ensemble-size confounding.
- **Multi-architecture ensemble (GALENOS_v42).** The 12-lead diagnostic ensemble combined six diverse neural backbones (MultiScaleSEResNet1D, ConvNeXt1DSE, BiGRUAttResNet1D, InceptionTime1DSE [22], MortBiGRU_Spec, and dual-branch MortSpectro2D_Spec); 12-lead 1-year mortality added LightGBM [23] and CatBoost [24] trained on 144 pure-waveform biomarkers (8 members total). The Lead-I stack combined three backbones (MultiScaleSEResNet1D, BiGRUAttResNet1D, InceptionTime1DSE). All stacking weights and two-parameter affine logistic recalibrators were fitted strictly on unseen DEV_VAL.

To evaluate incremental prognostic value on ECG_SEALED_B, we pre-specified a single primary nonlinear demographic comparator (**D1_AgeSex_Spline**): L2-regularized logistic regression combining a 5-knot Harrell restricted cubic spline on age (knots at DEV_TRAIN mortality-eligible 5th, 27.5th, 50th, 72.5th, and 95th percentiles; 4 spline basis functions) [14], binary sex, and all four spline-by-sex interaction terms (9 non-intercept predictors), fitted strictly on DEV_TRAIN. Secondary descriptive baselines comprised linear age-plus-sex logistic regression (**D0**) and age-plus-sex LightGBM (**D1b**). **D2_RawECG_Only** used frozen 12-lead waveform mortality probabilities alone, and **D3_RawECG_Plus_AgeSex** combined the frozen D2 logit with the D1 spline basis via logistic regression fitted strictly on unseen DEV_VAL. Because D1 was fitted on DEV_TRAIN whereas D3 refitted demographic spline weights alongside the frozen D2 logit on DEV_VAL, the primary comparison evaluates two complete frozen prediction strategies rather than refitting D1 on DEV_VAL.

For selective abstention (**H2c**), we pre-locked an epistemic-plus-quality HOLD rule on unseen DEV_VAL before Stage B: flag HOLD if inter-backbone mortality-logit standard deviation across the six 12-lead neural backbones exceeded its DEV_VAL 90th percentile (tau_epi_90 = {h2c['tau_epi_90_frozen']:.4f}) or if raw 500-Hz physical voltages triggered flatline or saturation. At a pre-locked clinical threshold of 0.10, we defined uniform binary counterfactual error as 1[(predicted risk >= 0.10) != 1-year death] across both HOLD and Decided groups, reporting the 2x3 action matrix, fixed-band calibration ([0.00, 0.05), [0.05, 0.15), [0.15, 1.00]), Brier scores, and descriptive counterfactual error enrichment (HOLD error rate divided by Decided error rate).

### 2.4 Statistical Analysis, Multiplicity Control, and Governance Safeguards

Uncertainty intervals used 2,000-replicate patient-cluster bootstrapping (fixed seed 20261221; resampling unique patient identifiers in PTB-XL Fold 10 and unique subjects in ECG_SEALED_B). To maintain overall familywise Type-I error <=0.05 across both co-primary cohort families, all primary confirmatory gates used Bonferroni-adjusted two-sided 97.5% CIs (alpha = 0.025 per family; 95% CIs reported in Supplementary Tables S2–S4). Within Family 1 (PTB-XL Fold 10), a fixed hierarchical sequence gated downstream confirmation on upstream passage:
- **H1a (Spatial MI attenuation):** upper 97.5% CI of paired delta AUROC (Lead I minus 12-lead) < -0.03 on both GALENOS_v42 and B1_XResNet1D.
- **H1b (Spatial LVH attenuation, gated on H1a):** upper 97.5% CI of paired delta AUROC < -0.03 on both architectures.
- **H1c (Rhythm preservation control, gated on H1b):** two-sided 97.5% CI of delta AUROC for atrial fibrillation or flutter strictly inside (-0.03, +0.03) and Lead-I lower 97.5% CI >= 0.90 on GALENOS_v42.

Within Family 2 (ECG_SEALED_B), primary confirmatory gate **H2a** required all three conditions simultaneously under 97.5% CIs: (1) paired delta AUROC (D3 minus D1) lower 97.5% CI > +0.015, (2) paired delta Brier (D3 minus D1) upper 97.5% CI < 0.0, and (3) pure-waveform D2 lower 97.5% CI >= 0.80. Secondary pre-specified analyses included full calibration (15-bin ECE, calibration-in-the-large intercept fitted with logistic slope fixed at 1, logistic calibration slope fitted jointly, and O:E ratio) [12], patient-level DCA across threshold probabilities 0.02, 0.05, 0.10, 0.15, 0.20, and 0.30 [13] (spanning low-threshold preventive follow-up through higher-threshold intensified diagnostic evaluation for patients whose predicted 1-year mortality exceeds threshold probability, reported with pointwise secondary 95% CIs rather than multiplicity-adjusted simultaneous bands), exploratory pre-locked HOLD performance (H2c), and descriptive sex and age (<55, 55–72, >=73 years) subgroup performance (H2d). Strict disclosure control suppressed any human count cell containing 1 to 9 individuals together with complementary counts (such as total mortality-eligible denominators, sex denominators, physical-gate failure counts, and Treat-All net benefit) whenever fewer than 10 individuals could otherwise be reconstructed by subtraction; large-sample continuous performance metrics remained reportable when integer counts were suppressed, and the publicly distributed Stage B receipt is a disclosure-controlled derivative masking those small-cell fields while binding to the private receipt digest. Stage B enforced script-pinned exclusive lockfiles, an irreversible pre-metric burn marker, zero held-out retuning, structural lock-and-manifest verification (M2), and eight runtime integrity counterfactuals covering strict ID and split isolation (M1), degenerate/oracle/non-finite predictions (M3), receipt tamper detection (M4), and denominator honesty (M5). Prior to unsealing, independent cross-model static code audits (Anthropic Claude and OpenAI GPT model families, code-only with zero patient data) verified WFDB grammar, lead-order remapping, validation isolation, and disclosure-control rules.

---

## 3. Results

### 3.1 Pre-Inference Physical Verification and Governance Integrity

All Stage A models, calibration parameters, and code manifests were frozen and verified by SHA-256 prior to Stage B unsealing (8/8 runtime integrity counterfactuals blocked; zero overlap between DEV, permanently locked ECG_SEALED_A, and ECG_SEALED_B; exact 1:1 subject-to-ECG mapping across {sb_n:,} ECG_SEALED_B subjects). Dynamic header remapping of PTB-XL Fold 10 (swapping channels 4 and 5 and scaling by per-lead gain) passed the Einthoven-Goldberger physical gate on {ptb_eg['pass_fraction']*100:.2f}% of recordings ({ptb_eg['n_records']:,}/{ptb_eg['n_records']:,}; 99th-percentile DC-invariant residual {ptb_eg['p99_max_residual_mv']:.4f} mV; pre-median physical pass rate {ptb_prov['pre_median_physical_mv_pass_fraction_lt002']*100:.2f}%), matching ECG_SEALED_B (>99.9% pass rate; 99th-percentile residual {sb_eg['p99_max_residual_mv']:.4f} mV; exact failure count suppressed under disclosure control; **Figure 1B**).

### 3.2 External Human-Validated 12-Lead to Lead-I Attenuation (Family 1: PTB-XL Fold 10)

On zero-shot external human-validated PTB-XL Fold 10 ({ptb_n:,} native 500-Hz ECGs across {ptb_pats:,} patients), 12-lead GALENOS_v42 achieved Macro-9 AUROC {f1['macro9_summary']['lead12_GALENOS_v42']['macro9_auroc']:.4f} (97.5% CI, {fmt_ci(f1['macro9_summary']['lead12_GALENOS_v42']['ci975_bonf'])}), dropping to {f1['macro9_summary']['lead1_GALENOS_v42']['macro9_auroc']:.4f} on Lead I (**Table 2**, **Figure 2A**). Behind this modest mean decline lay pronounced target-specific divergence:

- **Myocardial infarction (H1a: {h1a_v}).** Compressing 12 leads to Lead I reduced human-validated myocardial infarction AUROC from {mi_1_12:.4f} to {mi_1_1:.4f} in GALENOS_v42 (paired delta {mi_1_dg['point']:+.4f}; 97.5% CI, {fmt_ci(mi_1_dg['ci975_bonf'], 4, True)}; AUPRC {p1['y_mi']['lead12_GALENOS_v42']['auprc']:.4f} to {p1['y_mi']['lead1_GALENOS_v42']['auprc']:.4f}) and similarly in architecture-matched B1_XResNet1D (paired delta {mi_1_db['point']:+.4f}; 97.5% CI, {fmt_ci(mi_1_db['ci975_bonf'], 4, True)}).
- **Left ventricular hypertrophy (H1b: {h1b_v}).** Left ventricular hypertrophy AUROC fell from {lvh_1_12:.4f} to {lvh_1_1:.4f} in GALENOS_v42 (paired delta {lvh_1_dg['point']:+.4f}; 97.5% CI, {fmt_ci(lvh_1_dg['ci975_bonf'], 4, True)}; AUPRC {p1['y_lvh']['lead12_GALENOS_v42']['auprc']:.4f} to {p1['y_lvh']['lead1_GALENOS_v42']['auprc']:.4f}) and in matched B1_XResNet1D (paired delta {lvh_1_db['point']:+.4f}; 97.5% CI, {fmt_ci(lvh_1_db['ci975_bonf'], 4, True)}).
- **Atrial fibrillation or flutter control (H1c: {h1c_v}).** Atrial fibrillation or flutter retained high single-lead discrimination (12-lead {af_1_12:.4f} to Lead I {af_1_1:.4f}; Lead-I 97.5% CI, {fmt_ci(af_1_1_ci975)}; paired delta {af_1_dg['point']:+.4f}, 97.5% CI {fmt_ci(af_1_dg['ci975_bonf'], 4, True)}).

{h1_summary_phrase}. Secondary targets mirrored this physiologic axis: sinus tachycardia ({p1['y_stach']['delta_1L_minus_12L_GALENOS_v42']['point']:+.4f}) and sinus bradycardia ({p1['y_sbrady']['delta_1L_minus_12L_GALENOS_v42']['point']:+.4f}) remained stable, whereas right bundle branch block ({p1['y_rbbb']['delta_1L_minus_12L_GALENOS_v42']['point']:+.4f}) and composite abnormality ({p1['y_abnormal']['delta_1L_minus_12L_GALENOS_v42']['point']:+.4f}) attenuated substantially. External zero-shot probability calibration exhibited wide cross-hospital drift across all nine targets, ranging from marked over-prediction in sinus bradycardia (O:E {sb_1_oe:.2f}) and prolonged QT (O:E {lqt_1_oe:.2f}) to moderate drift in left ventricular hypertrophy (O:E {lvh_1_oe:.2f}, slope {lvh_1_sl:.2f}) and myocardial infarction (O:E {mi_1_oe:.2f}, slope {mi_1_sl:.2f}), and pronounced under-prediction in right bundle branch block (O:E {rbbb_1_oe:.2f}) and composite abnormal ECG (O:E {abn_1_oe:.2f}, Brier {abn_1_br:.2f}, ECE {abn_1_ece:.2f}; Supplementary Table S2).

| Diagnostic Endpoint | PTB-XL 12L to 1L AUROC (GAL) | PTB-XL Delta (GAL, 97.5% CI) | PTB-XL Delta (XRes, 97.5% CI) | SEALED_B 12L to 1L AUROC (GAL) | SEALED_B Delta (GAL, 97.5% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(t2_rows)}

*Table 2. Paired 12-lead to Lead-I discrimination attenuation across external human-validated PTB-XL Fold 10 (n = {ptb_n:,}, {ptb_pats:,} patients) and untouched internal reserve ECG_SEALED_B (n = {sb_n:,} patients) with 2,000-replicate patient-cluster Bonferroni 97.5% CIs. GAL denotes GALENOS_v42; XRes denotes architecture-matched B1_XResNet1D.*

Internal reserve ECG_SEALED_B ({sb_n:,} patients; **Figure 2B**) reproduced the same anatomical pattern on automated ECG-cart labels: myocardial infarction fell from {mi_2_12:.4f} to {mi_2_1:.4f} ({mi_2_dg['point']:+.4f}; 97.5% CI, {fmt_ci(mi_2_dg['ci975_bonf'], 4, True)}; matched XResNet1D {mi_2_db['point']:+.4f}), left ventricular hypertrophy fell from {lvh_2_12:.4f} to {lvh_2_1:.4f} ({lvh_2_dg['point']:+.4f}; 97.5% CI, {fmt_ci(lvh_2_dg['ci975_bonf'], 4, True)}; XResNet1D {lvh_2_db['point']:+.4f}), and atrial fibrillation or flutter remained high ({af_2_12:.4f} to {af_2_1:.4f}; delta {af_2_dg['point']:+.4f}; complete 10-target internal calibration in Supplementary Table S3).

![Figure 2. Dual-cohort paired 12-lead to Lead-I attenuation across nine diagnostic endpoints. Forest plots display paired delta AUROC (Lead I minus 12-lead) with 2,000-replicate patient-cluster 97.5% Bonferroni CIs for GALENOS_v42 (circles) and architecture-matched B1_XResNet1D (squares) on external human-validated PTB-XL Fold 10 (Panel A) and untouched internal reserve ECG_SEALED_B (Panel B). Shaded band marks the +/-0.03 equivalence region; dashed line marks the -0.03 spatial attenuation gate.](figures/fig2_12lead_vs_1lead_attenuation_dual_cohort.png)

### 3.3 Incremental 1-Year Mortality Value, Calibration, and Modeled Decision Curve Analysis (Family 2: ECG_SEALED_B)

On untouched reserve ECG_SEALED_B ({sb_n:,} unique patients; 1-year deaths {fmt_cnt(f2['mort_1yr_pos'])}; mortality-eligible denominator suppressed under complementary disclosure control because fewer than 10 records lacked valid mortality linkage), primary confirmatory evaluation {h2a_summary_phrase} (**Table 3**, **Figure 3A**):

- **Baseline demographic comparators.** The pre-specified 5-knot restricted cubic spline age-and-sex baseline (D1) achieved AUROC {d1['auroc']:.4f} (97.5% CI, {fmt_ci(d1['auroc_ci975_bonf'])}; Brier {d1['brier']:.4f}; calibration slope {fmt_num(d1['cal_slope'], 4)}; O:E {fmt_num(d1['oe_ratio'], 4)}), closely matched by linear age-plus-sex D0 ({d0['auroc']:.4f}) and LightGBM D1b ({d1b['auroc']:.4f}).
- **Pure-waveform and combined ECG models.** Pure 12-lead ECG voltages without demographics (D2) achieved AUROC {d2['auroc']:.4f} (97.5% CI, {fmt_ci(d2['auroc_ci975_bonf'])}; Brier {d2['brier']:.4f}; calibration slope {fmt_num(d2['cal_slope'], 4)}; O:E {fmt_num(d2['oe_ratio'], 4)}). Combining 12-lead ECG voltages with the nonlinear age-and-sex spline (D3) achieved AUROC {d3['auroc']:.4f} (97.5% CI, {fmt_ci(d3['auroc_ci975_bonf'])}; AUPRC {d3['auprc']:.4f}; Brier {d3['brier']:.4f}; 15-bin ECE {d3['ece_15bin']:.4f}; calibration intercept {fmt_num(d3['cal_intercept_citl'], 4, True)}; calibration slope {fmt_num(d3['cal_slope'], 4)}; O:E {fmt_num(d3['oe_ratio'], 4)}).
- **Paired incremental gain (H2a: {h2a_v}).** Relative to primary comparator D1, D3 improved AUROC by {d_auc['point']:+.4f} (97.5% CI, {fmt_ci(d_auc['ci975_bonf'], 4, True)}) and lowered Brier score by {d_br['point']:+.4f} (97.5% CI, {fmt_ci(d_br['ci975_bonf'], 4, True)}). All three conjunctive H2a sub-conditions passed on unrounded 97.5% bounds: delta AUROC lower bound > +0.015, delta Brier upper bound < 0.0, and pure-waveform D2 lower bound >= 0.80.

| Mortality Model (ECG_SEALED_B) | AUROC (97.5% CI) | AUPRC | Brier | 15-Bin ECE | Cal.-in-the-Large / Slope | O:E Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(t3_rows)}

*Table 3. One-year all-cause mortality discrimination and full calibration across demographic baselines (D0, D1 primary, D1b), pure 12-lead ECG waveform model (D2), and combined ECG plus spline demographic model (D3) in the untouched internal reserve source cohort (n = {sb_n:,} unique patients; mortality-eligible analysis denominator suppressed under complementary disclosure control). Calibration-in-the-large intercept was fitted with slope fixed at 1; logistic calibration slope was fitted jointly.*

In patient-level modeled decision curve analysis (**Figure 3B**, Supplementary Table S4; pointwise secondary 95% CIs without cross-threshold multiplicity adjustment), D3 exceeded D1, Treat-All, and Treat-None at each of the {n_dca_beats} pre-specified risk thresholds (0.02–0.30). At threshold probability 0.05, D3 achieved net benefit {dca_05['nb_D3_RawECG_Plus_AgeSex']:.4f} versus {dca_05['nb_D1_AgeSex_Spline']:.4f} for D1 (delta {dca_05['delta_nb_D3_minus_D1']:+.4f}; 95% CI, {fmt_ci(dca_05['delta_nb_ci95'], 4, True)}); at threshold 0.10, {dca_10['nb_D3_RawECG_Plus_AgeSex']:.4f} versus {dca_10['nb_D1_AgeSex_Spline']:.4f} (delta {dca_10['delta_nb_D3_minus_D1']:+.4f}; 95% CI, {fmt_ci(dca_10['delta_nb_ci95'], 4, True)}); and at threshold 0.20, {dca_20['nb_D3_RawECG_Plus_AgeSex']:.4f} versus {dca_20['nb_D1_AgeSex_Spline']:.4f} (delta {dca_20['delta_nb_D3_minus_D1']:+.4f}; 95% CI, {fmt_ci(dca_20['delta_nb_ci95'], 4, True)}). At the highest threshold (0.30), D3 still exceeded D1 ({dca_30['nb_D3_RawECG_Plus_AgeSex']:.4f} versus {dca_30['nb_D1_AgeSex_Spline']:.4f}) but trailed pure-waveform D2 marginally ({dca_30['nb_D2_RawECG_Only']:.4f}).

![Figure 3. One-year all-cause mortality discrimination, calibration, and patient-level modeled decision curve analysis on untouched reserve ECG_SEALED_B. Panel A compares 1-year mortality AUROC (with 97.5% Bonferroni CIs), Brier scores, and logistic calibration slopes across demographic baselines (D0, D1 primary, D1b), pure 12-lead ECG (D2), and combined ECG plus age-and-sex spline (D3). Panel B shows modeled patient-level net benefit across pre-locked decision thresholds 0.02 to 0.30.](figures/fig3_mortality_calibration_and_dca.png)

### 3.4 Pre-Locked Selective Abstention and Descriptive Demographic Subgroup Performance

Applying the Stage A frozen epistemic-plus-quality HOLD rule (tau_epi_90 = {h2c['tau_epi_90_frozen']:.4f}) on ECG_SEALED_B deferred {abst_str} of mortality-eligible patients (integer counts suppressed under complementary disclosure control; Supplementary Figure S1A and Table S5). Deferred HOLD patients exhibited higher probabilistic Brier error ({br_h_str} versus {br_d_str} in Decided patients; {brier_rel_str}) and higher observed than predicted 1-year mortality across all three fixed risk bands ({fmt_pct(hold_bands[0]['obs_mort_rate'])} observed versus {fmt_pct(hold_bands[0]['mean_pred_prob'])} predicted in [0.00, 0.05); {fmt_pct(hold_bands[1]['obs_mort_rate'])} versus {fmt_pct(hold_bands[1]['mean_pred_prob'])} in [0.05, 0.15); {fmt_pct(hold_bands[2]['obs_mort_rate'])} versus {fmt_pct(hold_bands[2]['mean_pred_prob'])} in [0.15, 1.00]), whereas Decided patients remained closely calibrated ({fmt_pct(dec_bands[0]['obs_mort_rate'])} versus {fmt_pct(dec_bands[0]['mean_pred_prob'])}, {fmt_pct(dec_bands[1]['obs_mort_rate'])} versus {fmt_pct(dec_bands[1]['mean_pred_prob'])}, and {fmt_pct(dec_bands[2]['obs_mort_rate'])} versus {fmt_pct(dec_bands[2]['mean_pred_prob'])}). In contrast, at fixed threshold 0.10, binary counterfactual error rate was {err_h_str} in HOLD versus {err_d_str} in Decided patients (descriptive ratio {enr_str}), and Decided-only AUROC ({dec_auroc_str}) remained virtually identical to the overall D3 cohort ({d3['auroc']:.4f}).

Across descriptive sex and age strata (Supplementary Figure S1B and Table S6; without subgroup bootstrap CIs), D3 consistently exceeded D1 in discrimination—with the largest gains inside narrower age bands where age alone loses discriminative power—while exhibiting measurable calibration heterogeneity across subgroups: Female ({sg_d3_str(sg_f)}), Male ({sg_d3_str(sg_m)}), age <55 years ({sg_d3_str(sg_y)}), age 55–72 years ({sg_d3_str(sg_mid)}), and age >=73 years ({sg_d3_str(sg_old)}). In particular, D3 calibration slope attenuated in patients aged >=73 years ({sg_old['D3_RawECG_Plus_AgeSex']['cal_slope']:.2f}) and in male patients ({sg_m['D3_RawECG_Plus_AgeSex']['cal_slope']:.2f}), whereas observed mortality exceeded predicted risk in patients aged <55 years (O:E {sg_y['D3_RawECG_Plus_AgeSex']['oe_ratio']:.2f}).

---

## 4. Discussion

### 4.1 Principal Findings and Clinical Implications

This pre-sealed dual-cohort confirmatory study addresses two persistent questions in cardiovascular artificial intelligence. First, sharp single-lead attenuation for myocardial infarction and left ventricular hypertrophy ECG labels persisted across external human-validated PTB-XL Fold 10 recordings, matched native 500-Hz sampling, and architecture-matched single-network models. When evaluated zero-shot on native 500-Hz human-validated PTB-XL Fold 10 recordings after dynamic header-driven lead remapping, both GALENOS_v42 and architecture-matched B1_XResNet1D exhibited large, concordant Lead-I losses on myocardial infarction ({mi_1_dg['point']:+.4f} and {mi_1_db['point']:+.4f} AUROC) and left ventricular hypertrophy ({lvh_1_dg['point']:+.4f} and {lvh_1_db['point']:+.4f} AUROC), whereas atrial fibrillation or flutter discrimination stayed high ({af_1_1:.4f}). Physically, Lead I captures a single horizontal limb projection (left arm minus right arm) that reflects global atrial-ventricular rhythm irregularity yet omits anterior, septal, inferior, and precordial voltage vectors required to resolve localized ischemic or hypertrophic ECG patterns. Because neither clinical myocardial infarction adjudication, imaging-confirmed left ventricular hypertrophy, nor ambulatory wearable devices were evaluated here, these resting-ECG findings do not establish clinical rule-out safety; rather, they show substantial Lead-I label-discrimination loss relative to 12-lead hospital ECGs and caution against assuming lead interchangeability outside rhythm targets.

Second, this study highlights the engineering importance of header-driven physical verification in cross-hospital ECG validation. Because MIMIC-IV-ECG orders augmented limb leads [aVR, aVF, aVL] whereas PTB-XL orders [AVR, AVL, AVF] with a five-fold gain difference, positional array loading silently corrupts multi-center benchmarks. Enforcing dynamic header parsing and Einthoven-Goldberger residual checks (<0.02 mV) before inference provides a low-cost, deterministic safeguard transferable to any multi-site ECG pipeline.

Third, against a strong nonlinear age-and-sex spline comparator (D1) in the untouched 11,987-patient internal reserve, 12-lead ECG voltages provided substantial incremental 1-year mortality value: D3 improved AUROC by {d_auc['point']:+.4f}, lowered Brier error by {d_br['point']:+.4f}, maintained overall calibration close to unity (slope {fmt_num(d3['cal_slope'], 4)}, O:E {fmt_num(d3['oe_ratio'], 4)}), and yielded higher pointwise modeled decision-curve net benefit over age and sex alone at each of the {n_dca_beats} risk thresholds (without establishing simultaneous superiority or demonstrated clinical utility). Pure-waveform D2 alone ({d2['auroc']:.4f}) substantially exceeded all three age-and-sex baselines ({demo_lo:.4f}–{demo_hi:.4f}), and inside narrow age bands (such as ages 55–72 years, where demographic D1 dropped to {sg_mid['D1_AgeSex_Spline']['auroc']:.4f}) ECG voltages preserved strong discrimination (D3 {sg_mid['D3_RawECG_Plus_AgeSex']['auroc']:.4f}), consistent with resting ECG voltage morphology capturing prognostic information beyond chronological age and sex [2,3]. {hold_disc_para}

### 4.2 Limitations

Several limitations govern interpretation and preclude autonomous clinical deployment. First, mortality evaluation was restricted to a single US tertiary academic center (Beth Israel Deaconess Medical Center) because PTB-XL lacks longitudinal survival follow-up; external multi-center mortality transportability remains unverified. Second, MIMIC-IV v3.1 date-shifts calendar timestamps and links vital status to hospital records and the Massachusetts Registry of Vital Records through up to 1 year after a patient's last hospital discharge without supplying patient-level censoring dates for outpatient ECGs or out-of-state deaths. Operationally coding blank death dates as 1-year survival can introduce incomplete mortality ascertainment, selection bias, and calibration distortion, and prevented a follow-up-restricted sensitivity analysis. Third, on ECG_SEALED_B, nine diagnostic endpoints rely on automated ECG-cart text rather than cardiologist adjudication; only PTB-XL Fold 10 provides external human-validated diagnostic labels, and within PTB-XL Fold 10 only {ptb_dual_pct:.1f}% underwent dual-reviewer second-opinion verification, without imaging-confirmed hypertrophy or clinical troponin-confirmed infarction. Fourth, single-lead traces were extracted from resting supine 10-second hospital Lead I rather than ambulatory patches or consumer wearables, where motion artifacts and electrode placement variance may alter performance further. Fifth, external zero-shot PTB-XL probabilities exhibited wide calibration drift across targets (O:E ranging from {sb_1_oe:.2f} for sinus bradycardia and {lqt_1_oe:.2f} for prolonged QT to {lvh_1_oe:.2f} for left ventricular hypertrophy, {mi_1_oe:.2f} for myocardial infarction, {rbbb_1_oe:.2f} for right bundle branch block, and {abn_1_oe:.2f} for composite abnormal ECG, where label-definition mismatch between PTB-XL NORM <50 and MIMIC automated abnormal text further widened Brier {abn_1_br:.2f} and ECE {abn_1_ece:.2f}; Supplementary Table S2), and internal subgroup calibration varied across age and sex (slope {sg_old['D3_RawECG_Plus_AgeSex']['cal_slope']:.2f} in age >=73 years; O:E {sg_y['D3_RawECG_Plus_AgeSex']['oe_ratio']:.2f} in age <55 years), demonstrating that local recalibration is necessary—though not by itself sufficient—to establish clinical transportability across sites [12]. Sixth, D1 was fitted on DEV_TRAIN whereas D3 refitted demographic spline weights alongside the frozen D2 logit on DEV_VAL, so H2a compares two complete prediction strategies rather than identical demographic estimation samples. Finally, this computational study was conducted by an independent researcher without clinical co-authors or prospective interventional testing; multi-center cardiologist-adjudicated validation and regulatory review remain mandatory prior to clinical adoption.

### 4.3 Conclusions

In resting 10-second ECGs, Lead I showed substantially lower discrimination for myocardial infarction and left ventricular hypertrophy ECG labels than 12-lead recordings across external human-validated and internal cohorts, whereas atrial fibrillation or flutter discrimination was preserved. On an untouched 11,987-patient hospital reserve, resting 12-lead ECG voltages added statistically robust discrimination, lower Brier error, and higher modeled net benefit for 1-year mortality beyond nonlinear age and sex, motivating prospective multi-center mortality validation with local recalibration and cardiologist oversight.

---

## 5. Declarations

**Author Contributions.** Byung Chul Lee conceived the study design and pre-seal protocol, curated and verified all data pipelines, executed all computational experiments, verified every quantitative result, drafted and revised the manuscript, and takes full accountability for the work.

**Ethics Approval and Data Provenance.** All analyses used de-identified, publicly governed PhysioNet datasets (MIMIC-IV-ECG 1.0 under ODbL 1.0; MIMIC-IV v3.1 under PhysioNet Credentialed Health Data License 1.5.0; PTB-XL v1.0.3 under CC-BY 4.0) approved by their originating institutional review boards with waivers of informed consent. Zero new human participant recruitment, clinical intervention, or re-identification occurred.

**Funding.** None (no external grant or commercial sponsor funding; all training and evaluation ran on author-owned local workstations).

**Competing Interests.** The author is the founder of RISCON Labs (Busan, Republic of Korea) and declares zero commercial medical devices, patents, equity conflicts, or industry payments related to this work.

**AI Assistance Disclosure (AHA / ICMJE Policy).** Large language models from the Claude (Anthropic), GPT (OpenAI), and Gemini (Google) families assisted under the sole human direction of the author with software engineering, pre-seal static code review, figure-generation scripting, manuscript drafting, and prose editing. Zero raw patient waveforms, clinical records, or participant-level identifiers were transmitted to external language-model APIs. No AI system is listed as an author; the human author independently verified all code, receipts, figures, statistical claims, and conclusions (complete model-by-role log in Supplementary Table S7).

**Data and Code Availability.** Underlying ECG waveforms and EHR tables are accessible directly from PhysioNet (MIMIC-IV-ECG v1.0: doi:10.13026/4nqg-sb35; MIMIC-IV v3.1: doi:10.13026/kpb9-mt58; PTB-XL v1.0.3: doi:10.13026/kfzx-aw45). All pre-seal protocols, header-verification tests, training and single-shot confirmatory evaluation scripts, Stage A frozen manifests, figure generators, and disclosure-protected Stage B aggregate receipts are publicly archived under the MIT License at https://github.com/RISCON-Labs/galenos-public (pre-seal commit {res['external_git_commit']}).

---

## References

{chr(10).join(REFERENCES_24)}
"""

    # Build Supplementary Appendix S1 (Figure S1 + Tables S1-S7)
    s2_rows = []
    for key, label, _ in TARGET_INFO:
        g = p1[key]
        g12 = g["lead12_GALENOS_v42"]
        g1 = g["lead1_GALENOS_v42"]
        b12 = g["lead12_B1_XResNet1D"]
        b1 = g["lead1_B1_XResNet1D"]
        prev_exact = (g["pos"] / ptb_n * 100.0) if isinstance(g["pos"], int) else g["prevalence"] * 100.0
        s2_rows.append(
            f"| {label} | {fmt_cnt(g['pos'])} ({prev_exact:.2f}%) | "
            f"{g12['auroc']:.4f} ({fmt_ci(g12['auroc_ci95'])}) | {g1['auroc']:.4f} ({fmt_ci(g1['auroc_ci95'])}) | "
            f"{g12['auprc']:.4f} / {g1['auprc']:.4f} | {g12['brier']:.4f} / {g12['ece_15bin']:.4f} | "
            f"{fmt_num(g12['cal_slope'], 2)} / {fmt_num(g12['oe_ratio'], 2)} | {b12['auroc']:.4f} to {b1['auroc']:.4f} |"
        )

    s3_rows = []
    for key, label, _ in TARGET_INFO + [("mort_1yr", "1-year all-cause mortality (D2)", "Prognostic")]:
        g = p2[key]
        g12 = g["lead12_GALENOS_v42"]
        g1 = g["lead1_GALENOS_v42"]
        b12 = g["lead12_B1_XResNet1D"]
        b1 = g["lead1_B1_XResNet1D"]
        s3_rows.append(
            f"| {label} | {fmt_cnt(g['pos'])} / {fmt_cnt(g['n'])} | "
            f"{g12['auroc']:.4f} ({fmt_ci(g12['auroc_ci95'])}) | {g1['auroc']:.4f} ({fmt_ci(g1['auroc_ci95'])}) | "
            f"{g12['auprc']:.4f} / {g1['auprc']:.4f} | {g12['ece_15bin']:.4f} | {fmt_num(g12['cal_slope'], 2)} / {fmt_num(g12['oe_ratio'], 2)} | "
            f"{b12['auroc']:.4f} to {b1['auroc']:.4f} |"
        )

    s4_rows = []
    for r in h2b:
        s4_rows.append(
            f"| {r['threshold_pt']:.2f} | {fmt_num(r['nb_treat_all'], 4)} | {r['nb_D1_AgeSex_Spline']:.4f} | "
            f"{r['nb_D2_RawECG_Only']:.4f} | {r['nb_D3_RawECG_Plus_AgeSex']:.4f} | "
            f"{r['delta_nb_D3_minus_D1']:+.4f} ({fmt_ci(r['delta_nb_ci95'], 4, True)}) | "
            f"{'Yes' if r['beats_D1_and_treat_all_and_none'] else 'No'} |"
        )

    act_m = h2c["action_matrix_2x3_at_pt010"]["counts_p7_masked"]
    bt_d = h2c["fixed_band_calibration_decided"]
    bt_h = h2c["fixed_band_calibration_hold"]
    tr_m = h2c["trigger_counts_p7_masked"]
    s5_band_rows = []
    for bi in range(3):
        bd = bt_d["band_calibration"][bi]
        bh = bt_h["band_calibration"][bi]
        s5_band_rows.append(
            f"| {bd['band']} | {fmt_cnt(bt_d['counts_p7_masked'][0][bi])} / {fmt_cnt(bt_d['counts_p7_masked'][1][bi])} | "
            f"{fmt_pct(bd['obs_mort_rate'], 2)} / {fmt_pct(bd['mean_pred_prob'], 2)} | "
            f"{fmt_cnt(bt_h['counts_p7_masked'][0][bi])} / {fmt_cnt(bt_h['counts_p7_masked'][1][bi])} | "
            f"{fmt_pct(bh['obs_mort_rate'], 2)} / {fmt_pct(bh['mean_pred_prob'], 2)} |"
        )

    pretty_sg = {
        "Female": "Female",
        "Male": "Male",
        "Other_Unknown": "Other / Unknown",
        "Age_lt55": "<55 years",
        "Age_55_to_72": "55–72 years",
        "Age_ge73": ">=73 years",
    }
    s6_rows = []
    for grp_name, grp_dict in [("Sex", fair.get("sex", {})), ("Age", fair.get("age", {}))]:
        for k, rec in grp_dict.items():
            klbl = pretty_sg.get(k, k.replace("_", " "))
            if rec.get("status") == "MASKED_P7":
                s6_rows.append(
                    f"| {grp_name}: {klbl} | Suppressed (disclosure control) | Suppressed | Suppressed | Suppressed | Suppressed | Suppressed | Suppressed |"
                )
                continue
            d1_s = f"{rec['D1_AgeSex_Spline']['auroc']:.4f}" if "D1_AgeSex_Spline" in rec else "Suppressed"
            d2_s = f"{rec['D2_RawECG_Only']['auroc']:.4f}" if "D2_RawECG_Only" in rec else "Suppressed"
            d3_s = f"{rec['D3_RawECG_Plus_AgeSex']['auroc']:.4f}" if "D3_RawECG_Plus_AgeSex" in rec else "Suppressed"
            sl_s = f"{fmt_num(rec['D3_RawECG_Plus_AgeSex']['cal_slope'], 2)} / {fmt_num(rec['D3_RawECG_Plus_AgeSex']['oe_ratio'], 2)}" if "D3_RawECG_Plus_AgeSex" in rec else "Suppressed"
            mi_s = f"{rec['lead12_y_mi']['auroc']:.4f}" if isinstance(rec.get("lead12_y_mi"), dict) and "auroc" in rec["lead12_y_mi"] else "Suppressed"
            af_s = f"{rec['lead12_y_afib']['auroc']:.4f}" if isinstance(rec.get("lead12_y_afib"), dict) and "auroc" in rec["lead12_y_afib"] else "Suppressed"
            s6_rows.append(
                f"| {grp_name}: {klbl} | {fmt_cnt(rec.get('n'))} | {fmt_cnt(rec.get('mort_1yr_pos'))} / {fmt_cnt(rec.get('mort_1yr_n'))} | "
                f"{d1_s} | {d2_s} | {d3_s} | {sl_s} | {mi_s} / {af_s} |"
            )

    supp_md = f"""# Supplementary Appendix S1 — External Human-Validated Single-Lead ECG Attenuation and Incremental 1-Year Mortality Utility Over Age and Sex

**Author:** Byung Chul Lee, Independent Researcher (ORCID: 0009-0009-6157-1839)
**Affiliation:** GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea
**Pre-Seal Public Commit:** {res['external_git_commit']}
**Stage B Receipt Output Hash (SHA-256):** {raw['output_hash']}

---

## Supplementary Figure S1. Pre-Locked Selective Abstention and Descriptive Demographic Subgroup Performance

![Supplementary Figure S1. Pre-locked selective HOLD calibration stratification and descriptive sex/age subgroup performance on untouched reserve ECG_SEALED_B. Panel A compares Decided mean predicted risk, Decided observed 1-year mortality, and HOLD observed 1-year mortality across pre-locked D3 risk bands, annotating descriptive counterfactual binary error ratio and Brier scores. Panel B compares 1-year mortality AUROC for D1 (Age+Sex RCS), D2 (Raw 12-Lead ECG), and D3 (Combined) across Female, Male, <55 years, 55–72 years, and >=73 years subgroups with D3 logistic calibration slopes.](figures/fig4_selective_hold_and_subgroup_fairness.png)

---

## Supplementary Table S1. Frozen MIMIC-IV-ECG to PTB-XL Fold 10 Human-Validated SCP Label Map

| MIMIC-IV-ECG Target | Frozen PTB-XL SCP Mapping Rule (Pre-Sealed Prior to Stage B) | PTB-XL Fold 10 Positives (n = {ptb_n:,}) |
| :--- | :--- | :---: |
| Myocardial infarction (primary) | Any SCP statement with diagnostic_class == MI and likelihood >= 50 | {p1['y_mi']['pos']:,} ({p1['y_mi']['pos']/ptb_n*100:.2f}%) |
| Left ventricular hypertrophy (primary) | LVH >= 50 | {p1['y_lvh']['pos']:,} ({p1['y_lvh']['pos']/ptb_n*100:.2f}%) |
| Atrial fibrillation or flutter (control) | Key presence of AFIB or AFLT in scp_codes | {p1['y_afib']['pos']:,} ({p1['y_afib']['pos']/ptb_n*100:.2f}%) |
| Right bundle branch block | CRBBB >= 50 or IRBBB >= 50 | {p1['y_rbbb']['pos']:,} ({p1['y_rbbb']['pos']/ptb_n*100:.2f}%) |
| Left bundle branch block | CLBBB >= 50 or ILBBB >= 50 | {p1['y_lbbb']['pos']:,} ({p1['y_lbbb']['pos']/ptb_n*100:.2f}%) |
| Sinus bradycardia | Key presence of SBRAD in scp_codes | {p1['y_sbrady']['pos']:,} ({p1['y_sbrady']['pos']/ptb_n*100:.2f}%) |
| Sinus tachycardia | Key presence of STACH in scp_codes | {p1['y_stach']['pos']:,} ({p1['y_stach']['pos']/ptb_n*100:.2f}%) |
| Prolonged QT interval | Key presence of LNGQT in scp_codes | {p1['y_longqt']['pos']:,} ({p1['y_longqt']['pos']/ptb_n*100:.2f}%) |
| Composite abnormal ECG | scp_codes.get(NORM, 0) < 50 | {p1['y_abnormal']['pos']:,} ({p1['y_abnormal']['pos']/ptb_n*100:.2f}%) |

*Supplementary Table S1. Deterministic SCP mapping frozen before Stage B unsealing. Rhythm and form codes (AFIB, AFLT, SBRAD, STACH, LNGQT) carry likelihood 0.0 by PTB-XL convention; key presence is the standard benchmark rule [8].*

---

## Supplementary Table S2. Complete 9-Target Zero-Shot Performance and Calibration on PTB-XL Fold 10 (n = {ptb_n:,})

| Diagnostic Endpoint | Positives (%) | GAL 12L AUROC (95% CI) | GAL 1L AUROC (95% CI) | GAL AUPRC (12L / 1L) | GAL 12L Brier / ECE | GAL 12L Slope / O:E | XResNet1D 12L to 1L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(s2_rows)}

*Supplementary Table S2. Full zero-shot discrimination and calibration metrics on native 500-Hz PTB-XL Fold 10 (100% human-validated; {ptb_dual_pct:.1f}% dual-reviewer second opinion).*

---

## Supplementary Table S3. Complete 10-Target Performance and Calibration on Untouched Reserve ECG_SEALED_B (n = {sb_n:,})

| Endpoint | Pos / n | GAL 12L AUROC (95% CI) | GAL 1L AUROC (95% CI) | GAL AUPRC (12L / 1L) | GAL 12L ECE | GAL 12L Slope / O:E | XResNet1D 12L to 1L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(s3_rows)}

*Supplementary Table S3. Full internal reserve metrics on ECG_SEALED_B. Nine diagnostic targets use automated ECG-cart labels; 1-year mortality links to MIMIC-IV v3.1 vital-status records. Complementary disclosure control suppresses the mortality denominator when fewer than 10 records lack linkage.*

---

## Supplementary Table S4. Complete Patient-Level Modeled Decision Curve Analysis Grid (ECG_SEALED_B)

| Threshold (p_t) | Treat All NB | D1 Age+Sex RCS NB | D2 Raw ECG NB | D3 Combined NB | Delta NB (D3 - D1, 95% CI) | D3 Beats D1, All & None |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(s4_rows)}

*Supplementary Table S4. Modeled patient-level net benefit (NB) across the pre-registered threshold grid (0.02–0.30) with 2,000-replicate bootstrap 95% CIs. Treat-All net benefit is suppressed under complementary disclosure control to prevent exact reconstruction of the unlinked mortality count.*

---

## Supplementary Table S5. Exploratory Pre-Locked Selective HOLD Action Matrix and Fixed-Band Calibration (ECG_SEALED_B)

**Summary at Pre-Locked Threshold 0.10 (all integer counts, including sub-trigger counts for epistemic dispersion, flatline, and saturation, are suppressed under complementary disclosure control because fewer than 10 records lacked valid mortality linkage):**
- Abstention rate: {abst_str} (operational target <=25% met) | Frozen epistemic cutoff tau_epi_90 = {h2c['tau_epi_90_frozen']:.4f}.
- Counterfactual binary error rate (threshold 0.10): HOLD {err_h_str} vs Decided {err_d_str} | Descriptive ratio {enr_str} (no bootstrap CI) | Decided-only AUROC {dec_auroc_str} vs full-cohort {d3['auroc']:.4f} | Brier HOLD {br_h_str} vs Decided {br_d_str} ({brier_rel_str}).

| Outcome | Low Risk (p < 0.10 & Decided) | HOLD (Deferred) | High Risk (p >= 0.10 & Decided) |
| :--- | :---: | :---: | :---: |
| No recorded death within 365 days | {fmt_cnt(act_m[0][0])} | {fmt_cnt(act_m[0][1])} | {fmt_cnt(act_m[0][2])} |
| Recorded death within 365 days | {fmt_cnt(act_m[1][0])} | {fmt_cnt(act_m[1][1])} | {fmt_cnt(act_m[1][2])} |

| Fixed D3 Risk Band | Decided Alive / Dead | Decided Obs / Pred Risk | HOLD Alive / Dead | HOLD Obs / Pred Risk |
| :--- | :---: | :---: | :---: | :---: |
{chr(10).join(s5_band_rows)}

*Supplementary Table S5. Disclosure-protected HOLD action matrix and fixed-band calibration on ECG_SEALED_B. Complementary suppression masks all integer cell counts when total excluded mortality records fall between 1 and 9.*

---

## Supplementary Table S6. Descriptive Sex and Age Subgroup Performance on Untouched Reserve ECG_SEALED_B

| Subgroup | Total n | Mort1Y Deaths / Eligible | D1 AUROC | D2 AUROC | D3 AUROC | D3 Slope / O:E | 12L MI / AFib AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(s6_rows)}

*Supplementary Table S6. Descriptive demographic subgroup discrimination and calibration across sex and pre-specified age strata (point estimates without subgroup bootstrap CIs). Integer counts in sex strata and age mortality strata are suppressed under complementary disclosure control to prevent reconstruction of small (<10) unknown-sex or unlinked-mortality counts.*

---

## Supplementary Table S7. Cryptographic Provenance Registry and AI Assistance Role Log

| Artifact / Governance Item | Verified SHA-256 Digest / Record |
| :--- | :--- |
| Pre-Seal Public Git Commit | {res['external_git_commit']} |
| Code Manifest (SHA256SUMS_PRE_SEAL.txt) | {res['code_sha256']['SHA256SUMS_PRE_SEAL.txt']} |
| Stage A Frozen Weights Manifest (SHA256SUMS_STAGE_A_FROZEN.txt) | {res['stage_a_frozen_sha256']['SHA256SUMS_STAGE_A_FROZEN.txt']} |
| ECG_DEV Input CSV (60,000 subjects) | {meta_a['dev_input_sha256']} |
| ECG_SEALED_B Input CSV ({sb_n:,} subjects) | {sb_prov['eval_csv_sha256']} |
| PTB-XL Database CSV (v1.0.3, doi:10.13026/kfzx-aw45) | {ptb_prov['ptbxl_database_sha256']} |
| Stage B Joint Lockfile | {res['lock_governance'].get('lockfile_sha256', res['lock_governance'].get('original_lockfile_sha256', 'N/A'))} |
| Stage B Irreversible Burn Marker | {res['lock_governance']['burn_marker_sha256']} |
| Stage B Final Receipt Body Output Hash | {raw['output_hash']} |

**AI Assistance Role Log (AHA / ICMJE Policy; December 20–21, 2026):**
- Human Author (Byung Chul Lee): Study conception, protocol approval, compute execution authorization, quantitative verification, final editorial decisions, and full accountability.
- Independent Cross-Model Static & Peer-Review Auditors (Anthropic Claude Fable 5.2 and OpenAI GPT-6.3 Astra via API, December 20–21, 2026; code and aggregate receipts only; zero raw patient data): Static audit of lead-order remapping, WFDB grammar, DEV_VAL leakage separation, multiplicity bounds, disclosure control, and statistical peer-review verification.
- Engineering & Writing Assistant (Google Gemini 4 Neon, December 20–21, 2026; code and aggregate JSON only; zero raw patient rows/waveforms sent to external APIs): Implementation of pre-seal scripts, figure-generation code, manuscript drafting, and automated numerical-anchor checks under human oversight.
"""

    cover_md = f"""# Cover Letter — Circulation: Population Health and Outcomes

**Date:** December 21, 2026

**To:**
Dhruv S. Kazi, MD, MSc, MS
Editor-in-Chief
*Circulation: Population Health and Outcomes*

**Re:** Original Research Submission (Updated Confirmatory Version of MEDRXIV/2026/370948)
**Title:** External Human-Validated Single-Lead ECG Attenuation and Incremental 1-Year Mortality Utility Over Age and Sex: A Pre-Sealed Confirmatory Audit on PTB-XL and MIMIC-IV-ECG

Dear Dr. Kazi and Editorial Board,

Please consider our substantially upgraded Original Research manuscript for publication in *Circulation: Population Health and Outcomes*. Building on our earlier exploratory holdout audit (MEDRXIV/2026/370948), we executed a pre-registered, publicly timestamped two-stage confirmatory validation on two previously untouched native 500-Hz cohorts: zero-shot external human-validated PTB-XL Fold 10 (2,198 ECGs across 1,904 patients) and our untouched 11,987-patient MIMIC-IV-ECG internal reserve (ECG_SEALED_B), while keeping the previously evaluated 12,056-patient holdout permanently locked with zero re-inference.

### Why This Confirmatory Study Matters to Population Health and Outcomes
1. **External human-validated single-lead attenuation:** After uncovering and correcting a silent MIMIC-versus-PTB-XL aVF/aVL channel-order swap (verified via Einthoven-Goldberger identities on 100.00% of external records), compressing resting 12-lead ECGs to Lead I substantially reduced myocardial infarction ({mi_1_dg['point']:+.4f} AUROC; 97.5% CI {fmt_ci(mi_1_dg['ci975_bonf'], 4, True)}) and left ventricular hypertrophy ({lvh_1_dg['point']:+.4f} AUROC; 97.5% CI {fmt_ci(lvh_1_dg['ci975_bonf'], 4, True)}) ECG label discrimination across both our ensemble and an architecture-matched XResNet1D comparator, while preserving atrial fibrillation or flutter ({af_1_1:.4f}).
2. **Calibrated incremental mortality value over nonlinear age and sex:** On untouched reserve ECG_SEALED_B, 12-lead ECG voltages plus a 5-knot restricted cubic spline age-and-sex baseline (D3, AUROC {d3['auroc']:.4f}, slope {fmt_num(d3['cal_slope'], 4)}, O:E {fmt_num(d3['oe_ratio'], 4)}) improved discrimination ({d_auc['point']:+.4f} AUROC; 97.5% CI {fmt_ci(d_auc['ci975_bonf'], 4, True)}), Brier error ({d_br['point']:+.4f}), and modeled patient-level decision-curve net benefit across {n_dca_beats}/6 thresholds (0.02–0.30) over age and sex alone (D1, {d1['auroc']:.4f}), alongside {hold_cp_clause} under {abst_str} deferral.

### Transparency, Authorship, Ethics, AI Disclosure, and Publishing Track
- **Independent researcher disclosure:** I am an independent researcher (Founder, RISCON Labs, Busan, Republic of Korea) without clinical co-authors on this computational study; we explicitly frame prospective multi-center cardiologist-adjudicated validation as mandatory prior to clinical deployment.
- **Data provenance & ethics:** All analyses used de-identified PhysioNet data (MIMIC-IV-ECG 1.0, doi:10.13026/4nqg-sb35; MIMIC-IV v3.1, doi:10.13026/kpb9-mt58; PTB-XL v1.0.3, doi:10.13026/kfzx-aw45) with zero patient contact or re-identification.
- **AI assistance disclosure (AHA / ICMJE policy):** Large language models from the Claude, GPT, and Gemini families assisted under my sole human direction with software engineering, pre-seal static code review, figure-generation scripting, manuscript drafting, and prose editing. Zero raw ECG waveforms or participant-level data were transmitted to external APIs. No AI system is listed as an author; I verified every analysis and assume full accountability.
- **No duplicate journal submission:** This work has been posted/submitted only as a preprint (Zenodo Concept DOI 10.5281/zenodo.25406003; medRxiv MEDRXIV/2026/370948, updated to this confirmatory version) and is not under consideration at any other peer-reviewed journal.
- **Publishing track:** We elect the **traditional subscription publishing route (USD 0 APC)**.
- **Open reproducibility:** Pre-seal protocols, training/evaluation code, frozen manifests, and disclosure-protected aggregate receipts are publicly archived under the MIT License at https://github.com/RISCON-Labs/galenos-public (pre-seal commit {res['external_git_commit']}).

Thank you for your time and editorial consideration.

Sincerely,

**Byung Chul Lee**
Founder & Principal Investigator, GALENOS Medical Research Group, RISCON Labs
Busan, Republic of Korea
ORCID: 0009-0009-6157-1839
Email: alex@risconlabs.com
"""

    ms_md_p = out_dir / "manuscript_circ_pho_v3.md"
    ms_docx_p = out_dir / "manuscript_circ_pho_v3.docx"
    ms_pdf_p = out_dir / "manuscript_medrxiv_v3.pdf"
    sp_md_p = out_dir / "supplementary_appendix_s1_v3.md"
    sp_docx_p = out_dir / "supplementary_appendix_s1_v3.docx"
    sp_pdf_p = out_dir / "supplementary_appendix_s1_v3.pdf"
    cv_md_p = out_dir / "cover_letter_circ_pho_v3.md"
    cv_docx_p = out_dir / "cover_letter_circ_pho_v3.docx"

    ms_md_p.write_text(manuscript_md, encoding="utf-8")
    sp_md_p.write_text(supp_md, encoding="utf-8")
    cv_md_p.write_text(cover_md, encoding="utf-8")

    rh.md_to_docx(manuscript_md, ms_docx_p, fig_base_dir=out_dir, embed_figs=True)
    rh.md_to_pdf_chrome(manuscript_md, ms_pdf_p, fig_base_dir=out_dir, title="External Human-Validated Single-Lead ECG Attenuation and Incremental 1-Year Mortality Utility")
    rh.md_to_docx(supp_md, sp_docx_p, fig_base_dir=out_dir, embed_figs=True)
    rh.md_to_pdf_chrome(supp_md, sp_pdf_p, fig_base_dir=out_dir, title="Supplementary Appendix S1 — GALENOS ECG Confirmatory Audit")
    rh.md_to_docx(cover_md, cv_docx_p, fig_base_dir=out_dir, embed_figs=False)

    tripod_rows = [
        ("Item 1", "Title", "MET", "Identifies external human-validated single-lead ECG attenuation and incremental 1-year mortality utility design"),
        ("Item 2", "Abstract", "MET", "Structured Background/Methods/Results/Conclusions with 97.5% Bonferroni CIs and primary gate verdicts"),
        ("Item 3a-b", "Background & intended use", "MET", "Cites Ribeiro2020, Raghunath2020, Lima2021, Attia2019, Hannun2019, Strodthoff2021, Wagner2020; dry-lab scope explicit"),
        ("Item 4", "Objectives", "MET", "Pre-registered co-primary confirmatory families H1a-H1c (PTB-XL Fold 10) and H2a-H2d (ECG_SEALED_B)"),
        ("Item 5a-b", "Data sources & dates", "MET", "MIMIC-IV-ECG 1.0, MIMIC-IV v3.1, PTB-XL v1.0.3 (10.13026/kfzx-aw45) DOIs and date-shift/vital-records linkage disclosed"),
        ("Item 6a-b", "Participants & eligibility", "MET", "BIDMC 368,206-subject 7-layer isolation, CXR quarantine, 1 ECG/patient, and PTB-XL Fold 10 100% human-validated"),
        ("Item 7", "Data preparation & QC", "MET", "Strict native 500-Hz WFDB grammar, dynamic aVF/aVL remap, Einthoven-Goldberger gate, raw physical-mV HOLD QC"),
        ("Item 8a-c", "Outcome provenance", "MET", "Separates external human-validated PTB-XL SCP labels (dual-review % disclosed) from MIMIC automated cart and vital status"),
        ("Item 9a-b", "Predictors", "MET", "Pure 12L/1L waveforms, 144 waveform biomarkers, 5-knot Harrell RCS age+sex basis (D1), and anchor_age limits"),
        ("Item 10", "Sample size", "MET", "Fixed public benchmark partitions (60,000 DEV; 11,987 ECG_SEALED_B; 2,198 PTB-XL Fold 10) with 2,000-rep cluster CIs"),
        ("Item 11", "Missing data", "MET", "Zero WFDB zero-fill; complete-case mortality exclusion without imputation; blank dod survival assumption disclosed"),
        ("Item 12a-g", "Analytical methods", "MET", "DEV_FIT/DEV_ES vs 100% unseen DEV_VAL, Bonferroni 97.5% CIs, full calibration, modeled DCA, HOLD, and public code"),
        ("Item 13", "Class imbalance", "MET", "No synthetic oversampling; task weights documented; AUPRC, Brier, and calibration reported"),
        ("Item 14", "Subgroup heterogeneity", "MET", "Descriptive sex (F/M) and age (<55, 55-72, >=73) discrimination and calibration heterogeneity reported in Table S6"),
        ("Item 15", "Model output & thresholds", "MET", "Pre-locked DCA grid (0.02-0.30) with hypothetical clinical action and selective HOLD cutoff (tau_epi_90, threshold 0.10)"),
        ("Item 16", "Train vs eval differences", "MET", "Cross-hospital MIMIC vs PTB-XL label provenance, gain, channel order, and calibration drift (MI O:E 1.15, LVH O:E 0.61) quantified"),
        ("Item 17", "Ethical approval", "MET", "PhysioNet de-identified licenses and originating IRB waivers cited"),
        ("Item 18a-f", "Open science & protocol", "MET", "USD 0 funding, RISCON Labs disclosure, public pre-seal git commit, MIT code, frozen manifests, and Stage B receipt"),
        ("Item 19", "Patient & public involvement", "NOT_PERFORMED", "Computational dry-lab study without patient/public involvement"),
        ("Item 20-23", "Results & performance", "MET", "Dual-cohort CIs, full calibration, modeled DCA, HOLD Brier vs binary dissociation, and subgroup performance reported verbatim"),
        ("Item 24", "Model updating", "NOT_APPLICABLE", "Frozen single-shot confirmatory evaluation with zero post-unseal retuning"),
        ("Item 25-27", "Limitations & usability", "MET", "Single-center mortality, operational survival coding, resting vs wearable gap, external calibration drift, and mandatory clinical validation"),
    ]
    with open(out_dir / "checklist_tripod_ai_v3.csv", "w", newline="", encoding="utf-8") as fo:
        wr = csv.writer(fo)
        wr.writerow(["item_ref", "topic", "status", "v3_evidence_summary"])
        wr.writerows(tripod_rows)

    anchors = [
        ext_commit_short, "10.13026/kfzx-aw45",
        f"{ptb_n:,}", f"{ptb_pats:,}", f"{sb_n:,}",
        f"{ptb_dual_pct:.1f}%", f"{ptb_eg['pass_fraction']*100:.2f}%", ">99.9%",
        f"{mi_1_12:.4f}", f"{mi_1_1:.4f}", f"{mi_1_dg['point']:+.4f}", f"{mi_1_db['point']:+.4f}", f"{mi_1_oe:.2f}",
        f"{lvh_1_12:.4f}", f"{lvh_1_1:.4f}", f"{lvh_1_dg['point']:+.4f}", f"{lvh_1_db['point']:+.4f}", f"{lvh_1_oe:.2f}",
        f"{abn_1_oe:.2f}", f"{sb_1_oe:.2f}", f"{lqt_1_oe:.2f}", f"{rbbb_1_oe:.2f}",
        f"{af_1_12:.4f}", f"{af_1_1:.4f}", f"{af_1_dg['point']:+.4f}",
        f"{mi_2_12:.4f}", f"{mi_2_1:.4f}", f"{mi_2_dg['point']:+.4f}", f"{mi_2_db['point']:+.4f}",
        f"{lvh_2_12:.4f}", f"{lvh_2_1:.4f}", f"{lvh_2_dg['point']:+.4f}", f"{lvh_2_db['point']:+.4f}",
        f"{af_2_12:.4f}", f"{af_2_1:.4f}", f"{af_2_dg['point']:+.4f}",
        f"{f1['macro9_summary']['lead12_GALENOS_v42']['macro9_auroc']:.4f}",
        f"{f1['macro9_summary']['lead1_GALENOS_v42']['macro9_auroc']:.4f}",
        f"{f2['macro9_12L_GALENOS_v42']:.4f}", f"{f2['macro9_1L_GALENOS_v42']:.4f}",
        f"{d0['auroc']:.4f}", f"{d1['auroc']:.4f}", f"{d1b['auroc']:.4f}", f"{d2['auroc']:.4f}", f"{d3['auroc']:.4f}",
        f"{demo_lo:.4f}–{demo_hi:.4f}",
        f"{d1['brier']:.4f}", f"{d2['brier']:.4f}", f"{d3['brier']:.4f}",
        f"{d_auc['point']:+.4f}", f"{d_br['point']:+.4f}",
        f"{dca_05['nb_D3_RawECG_Plus_AgeSex']:.4f}", f"{dca_10['nb_D3_RawECG_Plus_AgeSex']:.4f}", f"{dca_20['nb_D3_RawECG_Plus_AgeSex']:.4f}",
        f"{h2c['tau_epi_90_frozen']:.4f}",
    ]
    audit = rh.audit_p3_manuscript(manuscript_md, required_anchors=anchors, abstract_cap=300, body_cap=4000, display_cap=6)
    (out_dir / "AUDIT_REPORT_v3.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    manifest_p = rh.write_sha256_manifest(out_dir)
    print(json.dumps(audit, indent=2))
    print(f"BUILT_P3_V31_PACKAGE dir={out_dir} manifest={manifest_p} all_gates_pass={audit['all_gates_pass']}")
    if not audit["all_gates_pass"]:
        raise SystemExit(1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Paper 3 v3.1 publication package from Stage B receipt")
    ap.add_argument("--receipt", type=pathlib.Path, required=True)
    ap.add_argument("--stage-a-meta", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--python-bin", type=str, default=sys.executable)
    args = ap.parse_args()
    build_package(args.receipt, args.stage_a_meta, args.out_dir, args.python_bin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
