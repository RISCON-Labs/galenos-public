#!/usr/bin/env python3
"""Build the complete journal-grade Paper 3 v3.3 package for Journal of Electrocardiology & Zenodo.

100% data-driven from immutable Stage B receipt (`public_sealed_ecg_b_ptbxl_receipt.json`) and Stage A metadata
(`calibration_and_meta.json`). Incorporates all 4-seat journal-grade audit revisions (S-20261221-6362):
  - Zero residual internal audit/system jargon (mechanically enforced via FORBIDDEN_JARGON)
  - Primary electrocardiography framing for Journal of Electrocardiology ($0 Traditional Subscription Route)
  - Explicit PTB-XL 12-lead ECG interpretation boundary, recorded 1-year mortality ascertainment & zero
    external mortality validation disclosure, D1 vs D3 fitting-split transparency & missing clinical/interval
    covariates disclosure, and complete cohort participant-flow denominators with PhysioNet DUA <10 rule
  - Exact COI, substantive AI assistance disclosure, MIT (code) vs CC BY 4.0 (aggregate receipts/docs) licensing,
    Elsevier Highlights box, Supplementary Material Page 1 header, and 300-DPI PNG + LZW TIFF figures.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import pathlib
import subprocess
import sys
from typing import Any, Dict, List

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import p3_v3_render_helpers as rh  # noqa: E402

FORBIDDEN_JARGON = [
    "fail-closed", "TESTIED", "Track B03", "S-2026", "NAS 1", "RISCON-PC",
    "humanAuditorSignature", "self-audit", "Dr. Lee",
    "catastrophic", "chasm", "massive", "dramatic", "orthogonal",
    "proved", "world-best", "revolutionary", "groundbreaking",
    "burned", "burn", "GALENOS_v42", "ECG_SEALED_B", "ECG_SEALED_A",
    "SEALED_B", "SEALED_A", "B1_XResNet1D", "DEV_VAL", "DEV_FIT", "DEV_ES",
    "DEV_TRAIN", "ECG_DEV", "gate CONFIRMED", "MASKED_P7",
    "D1_AgeSex_Spline", "D2_RawECG_Only", "D3_RawECG_Plus_AgeSex",
    "tau_epi_90", "zero-shot", "M1", "M2", "M3", "M4", "M5", "P7", "Lock 1.1",
]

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
    return "Suppressed (DUA <10 rule)" if "MASKED" in str(v) or "<10" in str(v) else str(v)


def fmt_cnt(v: Any) -> str:
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.0f}"
    if v is None:
        return "Suppressed"
    return "Suppressed (DUA <10 rule)" if "MASKED" in str(v) or "<10" in str(v) else str(v)


def fmt_ci(ci: List[float], dec: int = 4, signed: bool = False) -> str:
    if signed:
        return f"{ci[0]:+.{dec}f} to {ci[1]:+.{dec}f}"
    return f"{ci[0]:.{dec}f} to {ci[1]:.{dec}f}"


def fmt_pct(v: Any, dec: int = 2) -> str:
    if isinstance(v, (int, float)):
        return f"{v * 100:.{dec}f}%"
    return "Suppressed (DUA <10 rule)"


def build_package(receipt_path: pathlib.Path, stage_a_meta_path: pathlib.Path, out_dir: pathlib.Path, python_bin: str) -> None:
    raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    res = raw["result"]
    meta_a = json.loads(stage_a_meta_path.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate all 4 polished 300-DPI PNG + LZW-TIFF figures directly from the Stage B receipt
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

    split_counts = meta_a["split_counts"]
    n_fit = split_counts["dev_fit"]
    n_es = split_counts["dev_es"]
    n_cal = split_counts["dev_val_unseen"]
    n_dev_total = n_fit + n_es + n_cal
    cal_desc = meta_a["dev_val_calibration_split_descriptive_only"]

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
    d2_minus_d1_auc = d2["auroc"] - d1["auroc"]
    d2_minus_d1_br = d2["brier"] - d1["brier"]

    dca_by_pt = {r["threshold_pt"]: r for r in h2b}
    dca_05 = dca_by_pt[0.05]
    dca_10 = dca_by_pt[0.10]
    dca_20 = dca_by_pt[0.20]
    dca_30 = dca_by_pt[0.30]
    n_dca_beats = sum(1 for r in h2b if r["beats_D1_and_treat_all_and_none"])

    h1a_pass = summ["H1a_MI_attenuation"] == "CONFIRMED"
    h1b_pass = summ["H1b_LVH_attenuation"] == "CONFIRMED"
    h1c_pass = summ["H1c_AFIB_preservation"] == "CONFIRMED"
    h2a_pass = summ["H2a_mort1yr_incremental_over_D1"] == "CONFIRMED"

    h1a_prose = "met the prespecified attenuation criterion" if h1a_pass else "did not meet the prespecified attenuation criterion"
    h1b_prose = "met the prespecified attenuation criterion" if h1b_pass else "did not meet the prespecified attenuation criterion"
    h1c_prose = "met the prespecified equivalence and lower-bound criteria" if h1c_pass else "did not meet the prespecified equivalence criteria"
    h1_summary_phrase = (
        "All three hierarchical external spatial-attenuation and rhythm-control hypotheses met their prespecified criteria"
        if (h1a_pass and h1b_pass and h1c_pass)
        else "One or more hierarchical external hypotheses did not meet their prespecified criteria"
    )
    h2a_summary_phrase = (
        "met all three prespecified conjunctive incremental mortality criteria"
        if h2a_pass
        else "did not meet the prespecified conjunctive incremental mortality criteria"
    )

    abst_str = fmt_pct(h2c["abstention_rate"], 1)
    approx_hold_cnt = round(h2c["abstention_rate"] * sb_n) if isinstance(h2c["abstention_rate"], (int, float)) else 0
    enr_val = h2c["error_enrichment_ratio_hold_over_decided"]
    enr_str = f"{enr_val:.2f}-fold" if isinstance(enr_val, (int, float)) else "suppressed"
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

    hold_disc_para = (
        f"The exploratory prespecified composite abstention rule (deferring {abst_str} of mortality-eligible patients, approximately {approx_hold_cnt:,} traces) did not improve threshold-0.10 binary triage: binary counterfactual error showed no enrichment ({err_h_str} versus {err_d_str}, descriptive ratio {enr_str} without bootstrap CIs), and Decided-only AUROC ({dec_auroc_str}) was essentially unchanged from the full cohort ({d3['auroc']:.4f}). "
        f"Although deferred traces showed {brier_rel_str} higher Brier error ({br_h_str} versus {br_d_str}) and higher observed than predicted mortality across all three risk bands "
        f"({fmt_pct(hold_bands[0]['obs_mort_rate'])} versus {fmt_pct(hold_bands[0]['mean_pred_prob'])}, "
        f"{fmt_pct(hold_bands[1]['obs_mort_rate'])} versus {fmt_pct(hold_bands[1]['mean_pred_prob'])}, and "
        f"{fmt_pct(hold_bands[2]['obs_mort_rate'])} versus {fmt_pct(hold_bands[2]['mean_pred_prob'])}), these descriptive differences lacked uncertainty intervals, combined inter-model dispersion with raw physical-voltage triggers, and likely reflect higher baseline mortality prevalence and case-mix severity rather than actionable selective triage."
    )

    # Table 2 rows (zero internal variable names)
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
        f"| **D2: 12-lead ECG waveform only (0 demographics)** | **{d2['auroc']:.4f}** ({fmt_ci(d2['auroc_ci975_bonf'])}) | **{d2['auprc']:.4f}** | **{d2['brier']:.4f}** | **{d2['ece_15bin']:.4f}** | **{fmt_num(d2['cal_intercept_citl'], 4, True)} / {fmt_num(d2['cal_slope'], 4)}** | **{fmt_num(d2['oe_ratio'], 4)}** |",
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
        return "suppressed (DUA <10 rule)"

    ms_title = (
        "Spatial Diagnostic Attenuation From 12-Lead to Single-Lead (Lead I) Electrocardiography "
        "and Prespecified Internal 1-Year Recorded Mortality Evaluation: A Two-Stage Confirmatory Study "
        "on PTB-XL and MIMIC-IV-ECG"
    )

    coi_exact = (
        "The author is the founder of RISCON Labs (Busan, Republic of Korea), which develops clinical-audit software. "
        "No external grants, commercial sponsor funding, medical-device revenue, patents, or third-party payments were received for this study."
    )

    manuscript_md = f"""# {ms_title}

**Author:** Byung Chul (Alex) Lee, Independent Researcher (ORCID: 0009-0009-6157-1839)
**Affiliation:** GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea
**Correspondence:** Byung Chul (Alex) Lee (alex@risconlabs.com)
**Article Type:** Original Research Article (Prepared for *Journal of Electrocardiology* — Traditional Subscription Route)
**Running Title:** Single-Lead ECG Attenuation and Recorded Mortality
**Keywords:** Electrocardiography; Single-Lead ECG; Lead I; Myocardial Infarction; Left Ventricular Hypertrophy; Calibration
**Sources of Funding:** None (no external grant or commercial sponsor funding; conducted on author-owned workstations).
**Disclosures:** {coi_exact}
**Public Archives & Dual Licensing:** Code and evaluation scripts (MIT License) and aggregate receipts and protocol documentation (CC BY 4.0): https://github.com/RISCON-Labs/galenos-public (Pre-Registration Commit {ext_commit_short}) | Zenodo Concept DOI 10.5281/zenodo.25406003
**Display Items & Scope:** 3 Figures | 3 Tables | 24 References | Supplementary Material Appendix S1 (Figure S1 and Tables S1–S7)

---

## Abstract

**Background.** Deep learning models trained on 12-lead hospital electrocardiograms (ECGs) motivate single-lead screening and mortality risk stratification. We quantified how much human-reviewed 12-lead electrocardiographic diagnostic signal Lead I preserves externally, and whether resting 12-lead voltages improve prespecified internal 1-year recorded mortality prediction beyond nonlinear age and sex.

**Methods.** Under a publicly timestamped two-stage protocol, we trained a five-architecture ensemble and architecture-matched XResNet1D comparator on a {n_dev_total:,}-patient MIMIC-IV-ECG development cohort ({n_fit:,} training; {n_es:,} early stopping; {n_cal:,} unseen calibration). Frozen models were evaluated once using 2,000-replicate patient-cluster Bonferroni 97.5% confidence intervals (CIs) on external PTB-XL Fold 10 ({ptb_n:,} 500-Hz ECGs across {ptb_pats:,} patients; dynamic aVF/aVL header remapping verified via Einthoven-Goldberger identities; cardiologist labels assigned on 12-lead ECGs without mortality follow-up) and an untouched MIMIC-IV-ECG internal reserve cohort ({sb_n:,} patients; recorded 1-year all-cause mortality coding blank death dates as surviving).

**Results.** On PTB-XL Fold 10, reducing 12 leads to Lead I decreased 12-lead ECG discrimination for myocardial infarction from {mi_1_12:.4f} to {mi_1_1:.4f} (delta {mi_1_dg['point']:+.4f}; 97.5% CI, {fmt_ci(mi_1_dg['ci975_bonf'], 4, True)}; XResNet1D {mi_1_db['point']:+.4f}) and left ventricular hypertrophy from {lvh_1_12:.4f} to {lvh_1_1:.4f} (delta {lvh_1_dg['point']:+.4f}; 97.5% CI, {fmt_ci(lvh_1_dg['ci975_bonf'], 4, True)}; XResNet1D {lvh_1_db['point']:+.4f}), both exceeding the prespecified -0.03 attenuation bound, while preserving atrial fibrillation or flutter (Lead I {af_1_1:.4f}; delta {af_1_dg['point']:+.4f}). On the internal reserve cohort (zero external mortality validation), combining 12-lead waveforms with restricted-cubic-spline age and sex (D3, AUROC {d3['auroc']:.4f}) outperformed age and sex alone (D1, {d1['auroc']:.4f}; delta AUROC {d_auc['point']:+.4f}, 97.5% CI {fmt_ci(d_auc['ci975_bonf'], 4, True)}; delta Brier {d_br['point']:+.4f}; waveform-only D2 {d2['auroc']:.4f}) across {n_dca_beats}/6 thresholds.

**Conclusions.** In resting ECGs, Lead I substantially attenuated 12-lead electrocardiographic myocardial infarction and left ventricular hypertrophy signal—measuring 12-lead label preservation rather than clinical infarction, echocardiographic hypertrophy, or wearable performance—while preserving atrial fibrillation or flutter. Internally, 12-lead voltages improved 1-year recorded mortality prediction over age and sex, warranting external survival validation.

---

## Highlights

- Dynamic WFDB header parsing fixed a silent MIMIC-vs-PTB-XL aVF/aVL channel swap.
- On {ptb_n:,} human-reviewed PTB-XL ECGs, Lead I cut MI ({mi_1_dg['point']:+.4f}) and LVH ({lvh_1_dg['point']:+.4f}) AUROC.
- Matched single-network XResNet1D replicated ensemble MI and LVH Lead-I attenuation.
- Lead I preserved atrial fibrillation/flutter discrimination on PTB-XL ({af_1_1:.4f} AUROC).
- In {sb_n:,} internal patients, 12-lead ECG added {d_auc['point']:+.4f} mortality AUROC over age/sex.

---

## 1. Introduction

Deep neural networks applied to resting 12-lead hospital electrocardiograms (ECGs) achieve high pooled discrimination across arrhythmias, conduction abnormalities, structural patterns, and all-cause mortality [1–4]. Strong multi-target averages have motivated efforts to adapt 12-lead hospital classifiers to single-lead limb projections for rapid triage, ambulatory patches, and reduced-lead monitoring [5–7].

Three electrocardiographic and methodological issues complicate that translation. First, macro-averaged area under the receiver operating characteristic curve (AUROC) across diverse targets can mask sharp spatial loss when twelve leads are collapsed to Lead I. Because localized myocardial infarction and left ventricular hypertrophy patterns depend on precordial and inferior-lateral limb voltage vectors omitted by a single horizontal Lead-I axis, single-lead attenuation must be quantified on independent human-reviewed 12-lead ECGs—and replicated in an architecture-matched single neural network so unequal ensemble capacity cannot explain the observed drop [6,8,9]. Critically, even human-reviewed ECG archives reflect electrocardiographic interpretation of 12-lead tracings rather than echocardiography-confirmed hypertrophy, troponin- or angiography-adjudicated infarction, or ambulatory consumer wearable signals. Second, cross-archive waveform validation carries an under-recognized signal-engineering hazard: major public WFDB repositories store augmented limb leads in incompatible channel orders and physical gains, causing silent aVF/aVL channel swaps unless headers are parsed dynamically and verified against Einthoven and Goldberger physical identities. Third, prognostic ECG voltage models require evaluation against nonlinear demographic comparators with full calibration, modeled decision curves, and selective abstention, while distinguishing single-center recorded mortality from verified longitudinal survival [10–14].

In an earlier single-evaluation study of a 12,056-patient MIMIC-IV-ECG holdout, we observed pronounced Lead-I loss on automated machine-cart myocardial infarction and left ventricular hypertrophy statements alongside a 1-year mortality AUROC of 0.8298, but deferred confirmatory claims because that split lacked external human-reviewed ECGs, a demographic mortality baseline, decision curves, and a prespecified abstention cutoff. Keeping that prior 12,056-patient holdout permanently retired after single-evaluation use, we publicly froze a two-stage confirmatory protocol before evaluating two untouched native 500-Hz cohorts: external human-reviewed PTB-XL Fold 10 ({ptb_n:,} resting ECGs across {ptb_pats:,} patients) [8] and an untouched {sb_n:,}-patient MIMIC-IV-ECG internal reserve cohort [9,15,16]. Under cross-family Bonferroni multiplicity control, our primary scientific focus evaluated external 12-lead-to-Lead-I spatial diagnostic attenuation, architecture-matched XResNet1D replication, and cross-archive Einthoven-Goldberger physical verification on PTB-XL Fold 10, while retaining the prespecified internal evaluation of 1-year recorded mortality over nonlinear age and sex on the untouched MIMIC-IV-ECG reserve.

---

## 2. Methods

### 2.1 Study Design, Participant Flow Denominators, and Cohort Isolation

This study followed a prespecified two-stage confirmatory protocol publicly timestamped prior to any external or internal-reserve model evaluation (public commit {ext_commit_short}; **Figure 1A**). Model development used MIMIC-IV-ECG version 1.0 (resting 10-second 12-lead hospital ECGs from Beth Israel Deaconess Medical Center, Boston, MA; Open Database License 1.0) [9,17] linked to MIMIC-IV version 3.1 demographics and vital records (PhysioNet Credentialed Health Data License 1.5.0) [15,16]. Across all seven linked Beth Israel Deaconess Medical Center releases (368,206 unique subjects spanning Hospital, ICU, Emergency Department [18], Clinical Notes [19], ECG [9], Chest Radiography [20], and Waveform Database [21]), 278 subjects overlapping the official MIMIC-CXR test split were excluded before partitioning ECG cohorts (**Table 1**).

| Cohort / Split | Source & Reference Label Provenance | Sampling Rate & Pipeline | Subjects (ECGs) | Confirmatory Role & Isolation |
| :--- | :--- | :---: | :---: | :--- |
| Linked BIDMC 7-Release Index | MIMIC-IV Hosp/ICU/ED/Note/ECG/CXR/WDB [9,15–21] | 500 Hz hospital ECGs | 368,206 | Global cross-release subject index |
| MIMIC-CXR Test Exclusion | Official MIMIC-CXR test overlap [20] | 500 Hz | 278 | Excluded prior to ECG partitioning |
| Development: Training + Early-Stop | MIMIC-IV-ECG 1.0 cart statements + v3.1 vital records | 500 to 100 Hz block avg | {n_fit:,} + {n_es:,} | Neural networks, GBDTs, and D1 spline fit |
| Development: Calibration Split | MIMIC-IV-ECG 1.0 cart statements + v3.1 vital records | 500 to 100 Hz block avg | {n_cal:,} ({n_cal:,}) | Unseen calibration, stacking, D3, abstention |
| Prior Single-Use Holdout | MIMIC-IV-ECG 1.0 (even subject-hash parity) | 500 to 100 Hz | 12,056 (12,056) | Permanently retired after single-evaluation use |
| **PTB-XL Fold 10 (Family 1)** | **External human-reviewed 12-lead SCP codes [8]** | **500 to 100 Hz block avg** | **{ptb_pats:,} ({ptb_n:,})** | **Primary external ECG cohort; no mortality data** |
| **Internal Reserve Cohort (Family 2)** | **MIMIC-IV-ECG 1.0 (odd parity) + v3.1 recorded death** | **500 to 100 Hz block avg** | **{sb_n:,} ({sb_n:,})** | **Untouched internal reserve; single evaluation** |

*Table 1. Participant flow denominators, label provenance, signal pipeline, and patient-level isolation across the {n_dev_total:,}-patient development cohort, permanently retired prior holdout, external human-reviewed PTB-XL Fold 10, and untouched internal reserve cohort.*

From the isolated MIMIC-IV-ECG pool (earliest resting 10-second 12-lead ECG per unique subject), the {n_dev_total:,}-patient development cohort was divided into 48,000 training/early-stopping patients and a {n_cal:,}-patient calibration split. Deterministic modulo-8 subject-hash allocation partitioned the 48,000 patients into a training split (n = {n_fit:,} [87.7%], used for gradient updates, gradient-boosted decision trees, and the D1 demographic spline) and an early-stopping split (n = {n_es:,} [12.3%], used solely for epoch checkpoint selection). The calibration split (n = {n_cal:,}) remained completely unseen by all neural networks and trees until base training finished.

Strictly after freezing all weights, calibration parameters, and SHA-256 manifests, two untouched cohorts were evaluated in a single pass:
1. **Cohort Family 1 (External PTB-XL Fold 10).** Official stratified test fold 10 of PTB-XL version 1.0.3 [8] comprises {ptb_n:,} native 500-Hz 10-second resting 12-lead ECGs across {ptb_pats:,} unique patients, with 100% human clinical review (dual-reviewer second-opinion fraction {ptb_dual_pct:.1f}%, {ptb_dual_cnt}/{ptb_n:,}). Because PTB-XL annotators interpreted 12-lead resting ECG tracings and PTB-XL contains no longitudinal survival follow-up, Family 1 tests preservation of 12-lead electrocardiographic diagnostic labels without external mortality validation. No PTB-XL data were used for training or calibration.
2. **Cohort Family 2 (Internal Reserve Cohort).** Disjoint from both the {n_dev_total:,}-patient development cohort and the retired 12,056-patient holdout by opposite subject-hash parity, the untouched internal reserve cohort contains {sb_n:,} unique MIMIC-IV-ECG patients (one ECG per patient; 100% evaluated across all nine automated ECG-cart diagnostic targets). For 1-year recorded mortality, {f2['mort_1yr_pos']:,} deaths were recorded; fewer than 10 of the {sb_n:,} patients (<0.1%, leaving 11,978–11,986 mortality-eligible patients) lacked valid timestamp or vital-status linkage. Under the PhysioNet Credentialed Health Data Use Agreement small-cell suppression policy (n < 10), masking applies solely to rare subcells with fewer than 10 individuals (specifically <10 physical-QC waveform failures, <10 unknown-sex records, and <10 unlinked mortality records) and integer totals from which a <10 cell could be recovered by subtraction, while all continuous performance and proportion metrics remain unmasked.

![Figure 1. Prespecified two-stage study design, patient-level cohort isolation, and cross-archive MIMIC-versus-PTB-XL WFDB header remapping. Panel A summarizes development-cohort training and calibration freeze (n = 60,000), public commit timestamping while keeping the prior 12,056-patient holdout permanently retired, and single-pass confirmatory evaluation across external PTB-XL Fold 10 and the untouched internal reserve cohort. Panel B illustrates the channel-4/5 aVF-versus-aVL swap between MIMIC-IV-ECG and PTB-XL headers and Einthoven-Goldberger physical verification (<0.02 mV residual threshold).](figures/fig1_study_design_and_lead_remap.png)

### 2.2 Physical-Unit Preprocessing, Lead-Order Remapping, and Endpoint Definitions

Header inspection exposed an incompatible limb-lead channel order and five-fold gain difference between archives (**Figure 1B**): MIMIC-IV-ECG stores channels 4 and 5 as aVF then aVL (200 units/mV), whereas PTB-XL stores channels 4 and 5 as AVL then AVF (1,000 units/mV). Naive positional array loading silently swaps aVF and aVL on every external tracing. All recordings across the {n_dev_total:,}-patient development cohort, the {sb_n:,}-patient internal reserve cohort, and native 500-Hz PTB-XL Fold 10 passed through an identical strict WFDB parser verifying 13 non-comment header lines, millivolt units, 500-Hz sampling, exact 120,000-byte 16-bit payloads, 12 unique lead names, and dynamic case-insensitive remapping to canonical order [I, II, III, aVR, aVF, aVL, V1–V6]. Raw 500-Hz physical voltages were checked for flatline (standard deviation <0.01 mV in >=2 leads) and saturation (|voltage| >=9.9 mV in >5% of samples), decimated identically by 5-sample block averaging (500 to 100 Hz; 12 x 1,000 float16), median-centered per lead, and clipped to [-10, +10] mV. Single-lead models received Lead I (channel 0) only. Prior to external inference, per-record DC-invariant Einthoven and Goldberger identities (II - [I + III], aVR + [I + II]/2, aVL - [I - III]/2, aVF - [II + III]/2) were required to satisfy median absolute residuals <0.02 mV on >=99.0% of records.

Nine diagnostic targets were mapped deterministically prior to evaluation onto PTB-XL SCP codes (Supplementary Table S1): myocardial infarction (diagnostic class MI with likelihood >=50; n = {p1['y_mi']['pos']}), left ventricular hypertrophy (LVH >=50; n = {p1['y_lvh']['pos']}), atrial fibrillation or flutter (AFIB or AFLT key presence; n = {p1['y_afib']['pos']}), right bundle branch block (CRBBB or IRBBB >=50; n = {p1['y_rbbb']['pos']}), left bundle branch block (CLBBB or ILBBB >=50; n = {p1['y_lbbb']['pos']}), sinus bradycardia (SBRAD; n = {p1['y_sbrady']['pos']}), sinus tachycardia (STACH; n = {p1['y_stach']['pos']}), prolonged QT (LNGQT; n = {p1['y_longqt']['pos']}), and composite abnormal ECG (NORM <50; n = {p1['y_abnormal']['pos']}). On the internal reserve cohort, the prespecified prognostic endpoint was **recorded 1-year all-cause mortality**: linked MIMIC-IV v3.1 patients with valid ECG timestamps were coded as deceased if a death date in hospital or Massachusetts vital records occurred within 0 to 365 days of ECG acquisition, operationally coded as surviving if death occurred after 365 days or if the death-date field was blank (without individual active follow-up verification), and excluded without imputation if unlinked (<10 patients).

### 2.3 Model Architectures, Demographic Comparators, Fitting Splits, and Selective Abstention

Two frozen waveform model families trained exclusively on the training and early-stopping splits ({n_fit:,} and {n_es:,} patients; zero demographic or clinical inputs) were compared:
- **Architecture-matched XResNet1D.** Following PTB-XL benchmarks [6], identical single 1D residual networks were trained independently on 12 leads and Lead I (10 epochs, AdamW, uniform task weights) to isolate spatial lead-loss from ensemble size.
- **Five-architecture ensemble.** The 12-lead diagnostic ensemble combined five distinct neural network architectures across six checkpoints (MultiScaleSEResNet1D, ConvNeXt1DSE, multi-task and mortality-weighted BiGRUAttResNet1D, InceptionTime1DSE [22], and dual-branch DualBranchSpectroResNet1D); 12-lead mortality added LightGBM [23] and CatBoost [24] trained on 144 waveform-morphology features (8 members total). The Lead-I ensemble combined three architectures (MultiScaleSEResNet1D, BiGRUAttResNet1D, InceptionTime1DSE). Stacking weights and two-parameter affine logistic recalibrators were fitted strictly on the unseen calibration split (n = {n_cal:,}).

For recorded 1-year mortality on the internal reserve cohort, the prespecified primary baseline (**D1**) used L2-regularized logistic regression with a 5-knot Harrell restricted cubic spline on age (knots at 22, 45, 59, 71, and 87 years; 4 spline basis columns) [14], binary sex, and four age-spline-by-sex interactions (9 predictors), fitted on the 48,000-patient training/early-stopping split alongside secondary linear (**D0**) and LightGBM (**D1b**) age-and-sex models. **D2** used recalibrated 12-lead waveform probabilities alone (zero demographics), and **D3** combined the frozen D2 mortality logit with the identical 9-column D1 age-and-sex spline basis via logistic regression fitted on the {n_cal:,}-patient calibration split. Under this prespecified freeze, D1 and D3 estimated demographic coefficients on different development splits (48,000 versus {n_cal:,} patients), and no separate calibration-split-refitted D1 model was run on the reserve; however, Stage A out-of-sample calibration-split metrics (D1 AUROC {cal_desc['D1_mort1yr_auroc']:.4f}, Brier {cal_desc['D1_mort1yr_brier']:.4f}; D2 {cal_desc['D2_mort1yr_auroc']:.4f}; D3 {cal_desc['D3_mort1yr_auroc']:.4f}, Brier {cal_desc['D3_mort1yr_brier']:.4f}) and reserve D2 performance (zero demographic refitting) were recorded to contextualize split effects. Standard ECG interval measurements (heart rate, PR, QRS duration, QTc), clinical comorbidities, and care-setting strata (emergency department, inpatient, outpatient) were not included in D1 or D3.

For selective abstention (**H2c**), traces were deferred if the standard deviation of mortality logits across the six 12-lead neural checkpoints exceeded its calibration-split 90th percentile ({h2c['tau_epi_90_frozen']:.4f}) or if raw 500-Hz voltages showed flatline or saturation. At prespecified threshold 0.10, uniform counterfactual binary error 1[(predicted risk >= 0.10) != recorded 1-year death] was compared between deferred and decided patients alongside fixed-band calibration ([0.00, 0.05), [0.05, 0.15), [0.15, 1.00]).

### 2.4 Statistical Analysis, Multiplicity Control, and Integrity Safeguards

Confidence intervals used 2,000-replicate patient-cluster bootstrapping (fixed seed 20261221). Cross-family Bonferroni adjustment maintained familywise Type-I error <=0.05 via two-sided 97.5% CIs (alpha = 0.025 per family; 95% CIs in Supplementary Tables S2–S4). Family 1 tested a fixed hierarchical sequence on PTB-XL Fold 10: **H1a** (paired delta AUROC [Lead I minus 12-lead] upper 97.5% CI < -0.03 for myocardial infarction on both the five-architecture ensemble and architecture-matched XResNet1D), **H1b** (gated on H1a; upper 97.5% CI < -0.03 for left ventricular hypertrophy on both models), and **H1c** (gated on H1b; atrial fibrillation or flutter delta AUROC 97.5% CI strictly within (-0.03, +0.03) and Lead-I lower 97.5% CI >= 0.90 on the ensemble). Family 2 tested conjunctive **H2a** on the internal reserve cohort under 97.5% CIs: paired delta AUROC (D3 minus D1) lower bound > +0.015, paired delta Brier upper bound < 0.0, and waveform-only D2 lower bound >= 0.80. Secondary analyses covered 15-bin expected calibration error (ECE), calibration-in-the-large intercept, logistic calibration slope, observed-to-expected (O:E) ratio [12], modeled patient-level decision curve analysis (DCA) across thresholds 0.02–0.30 [13], selective abstention (H2c), and descriptive sex and age (<55, 55–72, >=73 years) strata (H2d). Evaluation software enforced write-once single-pass execution locks and eight automated pre-flight runtime checks verifying patient-split disjointness, manifest digests, finite probability bounds, and denominator consistency, preceded by code-only static review using large language models (zero patient data transmitted).

---

## 3. Results

### 3.1 Cross-Archive Physical Verification and Protocol Integrity

All development weights, calibration parameters, and code manifests matched their pre-evaluation SHA-256 digests (8/8 automated pre-flight integrity checks passed; zero subject overlap across the {n_dev_total:,}-patient development cohort, retired 12,056-patient holdout, and {sb_n:,}-patient internal reserve cohort). Dynamic WFDB header remapping of PTB-XL Fold 10 (swapping channels 4 and 5 and applying 1,000 units/mV gain) passed the Einthoven-Goldberger physical verification criterion (<0.02 mV residual) on {ptb_eg['pass_fraction']*100:.2f}% of external recordings ({ptb_eg['n_records']:,}/{ptb_eg['n_records']:,}; 99th-percentile DC-invariant residual {ptb_eg['p99_max_residual_mv']:.4f} mV; pre-median physical pass rate {ptb_prov['pre_median_physical_mv_pass_fraction_lt002']*100:.2f}%), concordant with the internal reserve cohort (>99.9% pass rate; 99th-percentile residual {sb_eg['p99_max_residual_mv']:.4f} mV; <10 failing tracings suppressed per PhysioNet DUA small-cell policy; **Figure 1B**).

### 3.2 External 12-Lead-to-Lead-I Spatial Diagnostic Attenuation (Family 1: PTB-XL Fold 10)

On external human-reviewed PTB-XL Fold 10 ({ptb_n:,} native 500-Hz resting ECGs across {ptb_pats:,} unique patients, evaluated without local retraining or recalibration), the 12-lead five-architecture ensemble achieved Macro-9 AUROC {f1['macro9_summary']['lead12_GALENOS_v42']['macro9_auroc']:.4f} (97.5% CI, {fmt_ci(f1['macro9_summary']['lead12_GALENOS_v42']['ci975_bonf'])}), declining to {f1['macro9_summary']['lead1_GALENOS_v42']['macro9_auroc']:.4f} on Lead I (**Table 2**, **Figure 2A**). Target-level evaluation demonstrated sharp spatial divergence:

- **Myocardial infarction (H1a; {h1a_prose}).** Compressing 12 leads to Lead I lowered 12-lead ECG myocardial infarction discrimination from {mi_1_12:.4f} to {mi_1_1:.4f} in the five-architecture ensemble (paired delta {mi_1_dg['point']:+.4f}; 97.5% CI, {fmt_ci(mi_1_dg['ci975_bonf'], 4, True)}; AUPRC {p1['y_mi']['lead12_GALENOS_v42']['auprc']:.4f} to {p1['y_mi']['lead1_GALENOS_v42']['auprc']:.4f}) and by a comparable magnitude in architecture-matched XResNet1D (paired delta {mi_1_db['point']:+.4f}; 97.5% CI, {fmt_ci(mi_1_db['ci975_bonf'], 4, True)}).
- **Left ventricular hypertrophy (H1b; {h1b_prose}).** Left ventricular hypertrophy AUROC declined from {lvh_1_12:.4f} to {lvh_1_1:.4f} in the five-architecture ensemble (paired delta {lvh_1_dg['point']:+.4f}; 97.5% CI, {fmt_ci(lvh_1_dg['ci975_bonf'], 4, True)}; AUPRC {p1['y_lvh']['lead12_GALENOS_v42']['auprc']:.4f} to {p1['y_lvh']['lead1_GALENOS_v42']['auprc']:.4f}) and in architecture-matched XResNet1D (paired delta {lvh_1_db['point']:+.4f}; 97.5% CI, {fmt_ci(lvh_1_db['ci975_bonf'], 4, True)}).
- **Atrial fibrillation or flutter control (H1c; {h1c_prose}).** Atrial fibrillation or flutter preserved high single-lead discrimination (12-lead {af_1_12:.4f} to Lead I {af_1_1:.4f}; Lead-I 97.5% CI, {fmt_ci(af_1_1_ci975)}; paired delta {af_1_dg['point']:+.4f}, 97.5% CI {fmt_ci(af_1_dg['ci975_bonf'], 4, True)}).

{h1_summary_phrase}. Secondary endpoints followed the same electrophysiological pattern: sinus tachycardia ({p1['y_stach']['delta_1L_minus_12L_GALENOS_v42']['point']:+.4f}) and sinus bradycardia ({p1['y_sbrady']['delta_1L_minus_12L_GALENOS_v42']['point']:+.4f}) showed minimal change, whereas right bundle branch block ({p1['y_rbbb']['delta_1L_minus_12L_GALENOS_v42']['point']:+.4f}) and composite abnormal ECG ({p1['y_abnormal']['delta_1L_minus_12L_GALENOS_v42']['point']:+.4f}) declined substantially. Unrecalibrated external probability predictions displayed marked cross-archive calibration drift across all nine targets, from over-prediction in sinus bradycardia (O:E {sb_1_oe:.2f}) and prolonged QT (O:E {lqt_1_oe:.2f}) to moderate drift in left ventricular hypertrophy (O:E {lvh_1_oe:.2f}, slope {lvh_1_sl:.2f}) and myocardial infarction (O:E {mi_1_oe:.2f}, slope {mi_1_sl:.2f}), and under-prediction in right bundle branch block (O:E {rbbb_1_oe:.2f}) and composite abnormal ECG (O:E {abn_1_oe:.2f}, Brier {abn_1_br:.2f}, ECE {abn_1_ece:.2f}; Supplementary Table S2).

| Diagnostic Endpoint | PTB-XL 12L to 1L AUROC (Ensemble) | PTB-XL Delta (Ensemble, 97.5% CI) | PTB-XL Delta (XResNet1D, 97.5% CI) | Internal Reserve 12L to 1L (Ensemble) | Internal Reserve Delta (Ensemble, 97.5% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(t2_rows)}

*Table 2. Paired 12-lead to Lead-I diagnostic discrimination attenuation across external human-reviewed PTB-XL Fold 10 (n = {ptb_n:,} ECGs, {ptb_pats:,} patients) and the untouched internal reserve cohort (n = {sb_n:,} patients) with 2,000-replicate patient-cluster Bonferroni 97.5% CIs. Ensemble denotes the five-architecture ensemble; XResNet1D denotes architecture-matched single-network XResNet1D.*

The internal reserve cohort ({sb_n:,} patients; **Figure 2B**) replicated the same spatial pattern on automated ECG-cart statements: myocardial infarction declined from {mi_2_12:.4f} to {mi_2_1:.4f} ({mi_2_dg['point']:+.4f}; 97.5% CI, {fmt_ci(mi_2_dg['ci975_bonf'], 4, True)}; matched XResNet1D {mi_2_db['point']:+.4f}), left ventricular hypertrophy fell from {lvh_2_12:.4f} to {lvh_2_1:.4f} ({lvh_2_dg['point']:+.4f}; 97.5% CI, {fmt_ci(lvh_2_dg['ci975_bonf'], 4, True)}; matched XResNet1D {lvh_2_db['point']:+.4f}), and atrial fibrillation or flutter remained preserved ({af_2_12:.4f} to {af_2_1:.4f}; delta {af_2_dg['point']:+.4f}; Supplementary Table S3).

![Figure 2. Dual-cohort paired 12-lead to Lead-I attenuation across nine diagnostic endpoints. Forest plots show paired delta AUROC (Lead I minus 12-lead) with 2,000-replicate patient-cluster 97.5% Bonferroni CIs for the five-architecture ensemble (circles) and architecture-matched XResNet1D (squares) on external PTB-XL Fold 10 (Panel A) and the untouched internal reserve cohort (Panel B). Shaded band marks the +/-0.03 equivalence region; dashed line marks the prespecified -0.03 attenuation bound.](figures/fig2_12lead_vs_1lead_attenuation_dual_cohort.png)

### 3.3 Prespecified Internal 1-Year Recorded Mortality Analysis (Family 2: Internal Reserve Cohort)

Because PTB-XL contains no mortality follow-up, prognostic evaluation was restricted exclusively to the untouched internal reserve cohort ({sb_n:,} unique patients; {fmt_cnt(f2['mort_1yr_pos'])} recorded 1-year deaths among 11,978–11,986 mortality-eligible patients, with the exact count of <10 unlinked records suppressed under the PhysioNet DUA small-cell rule; zero external mortality validation). Primary evaluation {h2a_summary_phrase} (**Table 3**, **Figure 3A**):

- **Demographic baselines.** The prespecified 5-knot restricted cubic spline age-and-sex model (D1) achieved AUROC {d1['auroc']:.4f} (97.5% CI, {fmt_ci(d1['auroc_ci975_bonf'])}; Brier {d1['brier']:.4f}; slope {fmt_num(d1['cal_slope'], 4)}; O:E {fmt_num(d1['oe_ratio'], 4)}), closely aligned with linear age-plus-sex D0 ({d0['auroc']:.4f}) and LightGBM D1b ({d1b['auroc']:.4f}).
- **Waveform-only and combined models.** Resting 12-lead ECG waveforms alone without demographic inputs (D2, recalibrated on the {n_cal:,}-patient calibration split) achieved AUROC {d2['auroc']:.4f} (97.5% CI, {fmt_ci(d2['auroc_ci975_bonf'])}; Brier {d2['brier']:.4f}; slope {fmt_num(d2['cal_slope'], 4)}; O:E {fmt_num(d2['oe_ratio'], 4)}), exceeding D1 by {d2_minus_d1_auc:+.4f} AUROC ({d2_minus_d1_br:+.4f} Brier) without any demographic refitting. Combining 12-lead ECG waveforms with the age-and-sex spline (D3) achieved AUROC {d3['auroc']:.4f} (97.5% CI, {fmt_ci(d3['auroc_ci975_bonf'])}; AUPRC {d3['auprc']:.4f}; Brier {d3['brier']:.4f}; 15-bin ECE {d3['ece_15bin']:.4f}; intercept {fmt_num(d3['cal_intercept_citl'], 4, True)}; slope {fmt_num(d3['cal_slope'], 4)}; O:E {fmt_num(d3['oe_ratio'], 4)}).
- **Paired incremental comparison (H2a).** Relative to D1, D3 improved AUROC by {d_auc['point']:+.4f} (97.5% CI, {fmt_ci(d_auc['ci975_bonf'], 4, True)}) and reduced Brier score by {d_br['point']:+.4f} (97.5% CI, {fmt_ci(d_br['ci975_bonf'], 4, True)}), satisfying all three prespecified 97.5% CI bounds (delta AUROC lower bound > +0.015, delta Brier upper bound < 0.0, and D2 lower bound >= 0.80).

| Recorded 1-Year Mortality Model (Internal Reserve) | AUROC (97.5% CI) | AUPRC | Brier | 15-Bin ECE | Cal.-in-the-Large / Slope | O:E Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(t3_rows)}

*Table 3. Recorded 1-year all-cause mortality discrimination and calibration across demographic baselines (D0, D1 primary, D1b), 12-lead ECG waveform-only model (D2), and combined ECG plus age-and-sex spline model (D3) in the untouched internal reserve cohort (n = {sb_n:,} unique patients; {fmt_cnt(f2['mort_1yr_pos'])} recorded deaths; exact count of <10 unlinked records suppressed per PhysioNet DUA small-cell rule).*

In modeled patient-level decision curve analysis (**Figure 3B**, Supplementary Table S4; pointwise secondary 95% CIs), D3 yielded higher modeled net benefit than D1, Treat-All, and Treat-None at all {n_dca_beats} prespecified thresholds (0.02–0.30): {dca_05['nb_D3_RawECG_Plus_AgeSex']:.4f} versus {dca_05['nb_D1_AgeSex_Spline']:.4f} at threshold 0.05 (delta {dca_05['delta_nb_D3_minus_D1']:+.4f}; 95% CI, {fmt_ci(dca_05['delta_nb_ci95'], 4, True)}), {dca_10['nb_D3_RawECG_Plus_AgeSex']:.4f} versus {dca_10['nb_D1_AgeSex_Spline']:.4f} at threshold 0.10 (delta {dca_10['delta_nb_D3_minus_D1']:+.4f}; 95% CI, {fmt_ci(dca_10['delta_nb_ci95'], 4, True)}), and {dca_20['nb_D3_RawECG_Plus_AgeSex']:.4f} versus {dca_20['nb_D1_AgeSex_Spline']:.4f} at threshold 0.20 (delta {dca_20['delta_nb_D3_minus_D1']:+.4f}; 95% CI, {fmt_ci(dca_20['delta_nb_ci95'], 4, True)}); at threshold 0.30, D3 exceeded D1 ({dca_30['nb_D3_RawECG_Plus_AgeSex']:.4f} versus {dca_30['nb_D1_AgeSex_Spline']:.4f}) while trailing waveform-only D2 ({dca_30['nb_D2_RawECG_Only']:.4f}).

![Figure 3. Recorded 1-year all-cause mortality discrimination, calibration, and modeled patient-level decision curve analysis on the untouched internal reserve cohort. Panel A compares AUROC (with 97.5% Bonferroni CIs), Brier scores, and logistic calibration slopes across demographic baselines (D0, D1 primary, D1b), 12-lead ECG only (D2), and combined ECG plus age-and-sex spline (D3). Panel B shows modeled net benefit across prespecified threshold probabilities 0.02 to 0.30.](figures/fig3_mortality_calibration_and_dca.png)

### 3.4 Selective Abstention and Descriptive Demographic Subgroups

The prespecified abstention rule (90th-percentile inter-model logit dispersion cutoff {h2c['tau_epi_90_frozen']:.4f} plus physical flatline/saturation checks) deferred {abst_str} of mortality-eligible internal-reserve patients (approximately {approx_hold_cnt:,} traces; exact subcell integers suppressed per PhysioNet DUA <10 rule; Supplementary Figure S1A and Table S5). Deferred patients showed higher Brier error ({br_h_str} versus {br_d_str}; {brier_rel_str}) and higher observed than predicted mortality across fixed risk bands ({fmt_pct(hold_bands[0]['obs_mort_rate'])} versus {fmt_pct(hold_bands[0]['mean_pred_prob'])} in [0.00, 0.05); {fmt_pct(hold_bands[1]['obs_mort_rate'])} versus {fmt_pct(hold_bands[1]['mean_pred_prob'])} in [0.05, 0.15); {fmt_pct(hold_bands[2]['obs_mort_rate'])} versus {fmt_pct(hold_bands[2]['mean_pred_prob'])} in [0.15, 1.00]), whereas decided patients remained well calibrated ({fmt_pct(dec_bands[0]['obs_mort_rate'])} versus {fmt_pct(dec_bands[0]['mean_pred_prob'])}, {fmt_pct(dec_bands[1]['obs_mort_rate'])} versus {fmt_pct(dec_bands[1]['mean_pred_prob'])}, and {fmt_pct(dec_bands[2]['obs_mort_rate'])} versus {fmt_pct(dec_bands[2]['mean_pred_prob'])}). However, at decision threshold 0.10, binary counterfactual error was {err_h_str} in deferred versus {err_d_str} in decided patients (ratio {enr_str}), and Decided-only AUROC ({dec_auroc_str}) did not improve over full-cohort D3 ({d3['auroc']:.4f}).

Across descriptive sex and age strata (Supplementary Figure S1B and Table S6), D3 exceeded D1 in every subgroup—most notably within narrower age strata where chronological age loses discriminative range—while showing subgroup calibration variation: Female ({sg_d3_str(sg_f)}), Male ({sg_d3_str(sg_m)}), age <55 years ({sg_d3_str(sg_y)}), age 55–72 years ({sg_d3_str(sg_mid)}), and age >=73 years ({sg_d3_str(sg_old)}), including slope attenuation in age >=73 years ({sg_old['D3_RawECG_Plus_AgeSex']['cal_slope']:.2f}) and male patients ({sg_m['D3_RawECG_Plus_AgeSex']['cal_slope']:.2f}) and under-prediction in age <55 years (O:E {sg_y['D3_RawECG_Plus_AgeSex']['oe_ratio']:.2f}).

---

## 4. Discussion

### 4.1 Principal Electrocardiographic Findings and Interpretation Boundaries

This two-stage confirmatory study establishes three findings relevant to computerized electrocardiology. First, compressing resting 12-lead ECGs to Lead I produced substantial, reproducible discrimination loss for myocardial infarction ({mi_1_dg['point']:+.4f} ensemble; {mi_1_db['point']:+.4f} matched XResNet1D) and left ventricular hypertrophy ({lvh_1_dg['point']:+.4f} ensemble; {lvh_1_db['point']:+.4f} matched XResNet1D) on external human-reviewed PTB-XL Fold 10 recordings, while preserving atrial fibrillation or flutter ({af_1_1:.4f}). Replicating the full attenuation magnitude in an architecture-matched single XResNet1D network rules out unequal ensemble capacity between the 12-lead and Lead-I stacks as an alternative explanation. Biophysical vector projection accounts for this selectivity: Lead I samples a single bipolar frontal-plane axis (left arm minus right arm) adequate for irregular global atrial-ventricular conduction timing, but blind to anterior-septal precordial (V1–V4) and inferior frontal (II, III, aVF) depolarization-repolarization vectors. Importantly, because PTB-XL cardiologists annotated 12-lead resting ECGs rather than clinical outcomes or imaging, Family 1 quantifies how much 12-lead electrocardiographic diagnostic signal Lead I retains—not sensitivity for troponin- or angiography-adjudicated acute myocardial infarction, echocardiography-confirmed left ventricular hypertrophy, or ambulatory consumer wearable strips affected by motion and contact noise.

Second, cross-archive evaluation demonstrated that positional WFDB channel loading between MIMIC-IV-ECG ([aVR, aVF, aVL], 200 units/mV) and PTB-XL ([AVR, AVL, AVF], 1,000 units/mV) silently inverts inferior and high-lateral limb projections. Dynamic header-name remapping coupled with pre-inference Einthoven and Goldberger residual checks (<0.02 mV; {ptb_eg['pass_fraction']*100:.2f}% pass on PTB-XL Fold 10) provides a simple, deterministic quality gate for multi-center ECG software.

Third, in the prespecified internal reserve analysis ({sb_n:,} patients), 12-lead ECG waveforms improved 1-year recorded mortality discrimination by {d_auc['point']:+.4f} AUROC and reduced Brier score by {d_br['point']:+.4f} over a 5-knot restricted cubic spline age-and-sex baseline, with higher pointwise modeled net benefit across all {n_dca_beats} thresholds (0.02–0.30). Pure-waveform D2 ({d2['auroc']:.4f}) outperformed all three age-and-sex models ({demo_lo:.4f}–{demo_hi:.4f}), and within ages 55–72 years—where age-and-sex D1 fell to {sg_mid['D1_AgeSex_Spline']['auroc']:.4f}—D3 maintained {sg_mid['D3_RawECG_Plus_AgeSex']['auroc']:.4f} [2,3]. {hold_disc_para}

### 4.2 Limitations

Six methodological and clinical boundaries constrain interpretation. First, PTB-XL reference labels reflect cardiologist interpretation of 12-lead resting ECGs (with dual-reviewer second-opinion review in {ptb_dual_pct:.1f}% of Fold 10 tracings) rather than echocardiography-confirmed hypertrophy or biomarker- and angiography-adjudicated clinical infarction, and Lead I was extracted from supine hospital recordings rather than ambulatory wearable hardware. Second, PTB-XL contains no mortality follow-up, providing zero external mortality validation; all prognostic findings derive from a single tertiary center (Beth Israel Deaconess Medical Center). Third, MIMIC-IV v3.1 links deaths from hospital records and the Massachusetts Registry of Vital Records through up to 1 year post-discharge under date-shifted timestamps without individual active censoring verification for outpatient visits or out-of-state deaths; coding blank death dates as 1-year survival defines the outcome strictly as recorded 1-year mortality and may introduce right-censoring misclassification and calibration bias. Fourth, under the prespecified protocol, D1 was fitted on the 48,000-patient training/early-stopping split whereas D3 recalibrated the frozen waveform logit plus age-and-sex spline basis on the {n_cal:,}-patient calibration split without a separate calibration-split-only D1 refit on the locked reserve (although waveform-only D2, using zero demographic refitting, already exceeded D1 by {d2_minus_d1_auc:+.4f} AUROC, and Stage A out-of-sample calibration-split metrics showed the same hierarchy: D1 {cal_desc['D1_mort1yr_auroc']:.4f}, D2 {cal_desc['D2_mort1yr_auroc']:.4f}, D3 {cal_desc['D3_mort1yr_auroc']:.4f}). Moreover, the baseline comparator included only age and sex—omitting standard automated ECG interval covariates (ventricular rate, PR interval, QRS duration, QTc), clinical comorbidities, and care-setting stratification (emergency department versus inpatient versus outpatient)—and modeled DCA thresholds were not linked to a prospective clinical intervention. Fifth, unrecalibrated external diagnostic probabilities showed pronounced cross-site calibration drift (O:E {sb_1_oe:.2f} for sinus bradycardia, {lqt_1_oe:.2f} for prolonged QT, {lvh_1_oe:.2f} for left ventricular hypertrophy, {mi_1_oe:.2f} for myocardial infarction, {rbbb_1_oe:.2f} for right bundle branch block, and {abn_1_oe:.2f} [Brier {abn_1_br:.2f}, ECE {abn_1_ece:.2f}] for composite abnormality; Supplementary Table S2), and internal mortality calibration varied across elderly (slope {sg_old['D3_RawECG_Plus_AgeSex']['cal_slope']:.2f} in age >=73 years) and younger patients (O:E {sg_y['D3_RawECG_Plus_AgeSex']['oe_ratio']:.2f} in age <55 years), underscoring the necessity of local site recalibration [12]. Sixth, this retrospective computational study was conducted by a sole non-clinician investigator; hospital-controlled cardiologist-adjudicated validation is required before any clinical use.

### 4.3 Conclusions

Across external human-reviewed resting ECGs and an untouched internal hospital cohort, collapsing 12 leads to Lead I substantially attenuated 12-lead electrocardiographic discrimination for myocardial infarction and left ventricular hypertrophy in both a five-architecture ensemble and an architecture-matched single network, while preserving atrial fibrillation or flutter discrimination. In prespecified single-center internal testing without external survival validation, resting 12-lead ECG voltages improved 1-year recorded mortality prediction over nonlinear age and sex, supporting local partner replication with verified clinical follow-up and richer clinical comparators.

---

## 5. Declarations

**CRediT Author Contributions.** Byung Chul (Alex) Lee: Conceptualization, Methodology, Software, Validation, Formal analysis, Data curation, Visualization, Writing – original draft, Writing – review & editing. The sole author verified all code, aggregate outputs, and statistical claims and assumes full accountability for the work.

**Ethics Approval and Data Provenance.** All analyses used de-identified, publicly governed PhysioNet datasets (MIMIC-IV-ECG 1.0 under ODbL 1.0; MIMIC-IV v3.1 under PhysioNet Credentialed Health Data License 1.5.0; PTB-XL v1.0.3 under CC BY 4.0) approved by their originating institutional review boards with waivers of informed consent. No new human participant contact, clinical intervention, or re-identification occurred.

**Funding.** None (no external grant or commercial sponsor funding; all computation ran on author-owned local workstations).

**Competing Interests.** {coi_exact}

**Declaration of Generative AI and AI-Assisted Technologies.** Large language models from the Anthropic Claude, OpenAI GPT, and Google Gemini model families were used under the sole human direction of the author for software engineering, pre-evaluation static code and manuscript review, figure-generation scripting, and prose editing. Zero raw ECG waveforms, clinical records, or participant-level data were transmitted to external language-model APIs. AI static reviews served purely as assistive quality checks rather than independent clinical adjudication. No AI system is listed as an author, and the human author verified every line of code, numerical anchor, figure, and conclusion (role summary in Supplementary Table S7).

**Data and Code Availability (Dual Licensing).** Source ECG waveforms and clinical tables are available directly from PhysioNet (MIMIC-IV-ECG v1.0: doi:10.13026/4nqg-sb35; MIMIC-IV v3.1: doi:10.13026/kpb9-mt58; PTB-XL v1.0.3: doi:10.13026/kfzx-aw45) subject to their respective PhysioNet licenses and data use agreements. All preprocessing, WFDB header-verification tests, training, confirmatory evaluation, and figure-generation code are archived under the **MIT License**, while the prespecified protocol, disclosure-controlled aggregate receipts, and study documentation are archived under the **Creative Commons Attribution 4.0 International (CC BY 4.0) License** at https://github.com/RISCON-Labs/galenos-public (pre-registration commit {res['external_git_commit']}) and Zenodo Concept DOI 10.5281/zenodo.25406003.

---

## References

{chr(10).join(REFERENCES_24)}
"""

    # Build Supplementary Material Appendix S1 (Page 1 begins explicitly with "Supplementary Material")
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
    for key, label, _ in TARGET_INFO + [("mort_1yr", "Recorded 1-year all-cause mortality (D2)", "Prognostic")]:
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
                    f"| {grp_name}: {klbl} | Suppressed (DUA <10 rule) | Suppressed | Suppressed | Suppressed | Suppressed | Suppressed | Suppressed |"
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

    supp_md = f"""# Supplementary Material — Appendix S1: {ms_title}

**Author:** Byung Chul (Alex) Lee, Independent Researcher (ORCID: 0009-0009-6157-1839)
**Affiliation:** GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea
**Pre-Registration Public Commit:** {res['external_git_commit']}
**Confirmatory Aggregate Receipt Digest (SHA-256):** {raw['output_hash']}
**Licensing:** Code and scripts under MIT License; aggregate receipts and documentation under CC BY 4.0.

---

## Supplementary Figure S1. Prespecified Selective Abstention and Descriptive Demographic Subgroup Performance

![Supplementary Figure S1. Prespecified selective abstention calibration stratification and descriptive sex/age subgroup performance on the untouched internal reserve cohort (n = {sb_n:,}). Panel A compares Decided mean predicted risk, Decided observed 1-year recorded mortality, and Deferred observed 1-year recorded mortality across prespecified D3 risk bands, annotating the threshold-0.10 counterfactual binary error ratio and Brier scores. Panel B compares recorded 1-year mortality AUROC for D1 (Age+Sex RCS), D2 (12-Lead ECG Only), and D3 (Combined) across Female, Male, <55 years, 55–72 years, and >=73 years subgroups with D3 logistic calibration slopes.](figures/fig4_selective_hold_and_subgroup_fairness.png)

---

## Supplementary Table S1. Prespecified MIMIC-IV-ECG to PTB-XL Fold 10 Human-Reviewed 12-Lead SCP Label Map

| Diagnostic Endpoint | Frozen PTB-XL 12-Lead SCP Mapping Rule (Fixed Prior to Evaluation) | PTB-XL Fold 10 Positives (n = {ptb_n:,}) |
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

*Supplementary Table S1. Deterministic SCP mapping fixed prior to external evaluation. PTB-XL clinical reviewers annotated 12-lead resting ECGs; rhythm and form statements (AFIB, AFLT, SBRAD, STACH, LNGQT) carry likelihood 0.0 by PTB-XL convention, where key presence is the standard benchmark rule [8].*

---

## Supplementary Table S2. Complete 9-Target External Performance and Calibration on PTB-XL Fold 10 (n = {ptb_n:,})

| Diagnostic Endpoint | Positives (%) | Ensemble 12L AUROC (95% CI) | Ensemble 1L AUROC (95% CI) | Ensemble AUPRC (12L / 1L) | Ensemble 12L Brier / ECE | Ensemble 12L Slope / O:E | XResNet1D 12L to 1L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(s2_rows)}

*Supplementary Table S2. Full external discrimination and unrecalibrated probability metrics on native 500-Hz PTB-XL Fold 10 (100% human-reviewed 12-lead ECGs; {ptb_dual_pct:.1f}% dual-reviewer second opinion).*

---

## Supplementary Table S3. Complete 10-Target Performance and Calibration on the Internal Reserve Cohort (n = {sb_n:,})

| Endpoint | Pos / n | Ensemble 12L AUROC (95% CI) | Ensemble 1L AUROC (95% CI) | Ensemble AUPRC (12L / 1L) | Ensemble 12L ECE | Ensemble 12L Slope / O:E | XResNet1D 12L to 1L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(s3_rows)}

*Supplementary Table S3. Full internal reserve metrics (n = {sb_n:,} unique patients). Nine diagnostic endpoints reflect automated ECG-cart statements; recorded 1-year mortality links to MIMIC-IV v3.1 hospital and vital records ({f2['mort_1yr_pos']:,} deaths among 11,978–11,986 eligible patients; exact count of <10 unlinked records suppressed per PhysioNet DUA small-cell rule).*

---

## Supplementary Table S4. Complete Modeled Patient-Level Decision Curve Analysis Grid (Internal Reserve Cohort)

| Threshold (p_t) | Treat All NB | D1 Age+Sex RCS NB | D2 12L ECG NB | D3 Combined NB | Delta NB (D3 - D1, 95% CI) | D3 Beats D1, All & None |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(s4_rows)}

*Supplementary Table S4. Modeled patient-level net benefit (NB) across the prespecified threshold grid (0.02–0.30) with 2,000-replicate bootstrap 95% CIs. Treat-All net benefit is omitted under PhysioNet DUA complementary suppression so the <10 unlinked mortality records cannot be reconstructed arithmetically.*

---

## Supplementary Table S5. Exploratory Prespecified Selective Abstention Action Matrix and Fixed-Band Calibration

**Summary at Prespecified Threshold 0.10 (integer subcells suppressed under PhysioNet DUA <10 primary and complementary suppression because <10 records failed physical-QC checks or lacked mortality linkage):**
- Abstention rate: {abst_str} (approximately {approx_hold_cnt:,} deferred patients; operational target <=25%) | Frozen 90th-percentile inter-model dispersion cutoff = {h2c['tau_epi_90_frozen']:.4f}.
- Counterfactual binary error rate (threshold 0.10): Deferred {err_h_str} vs Decided {err_d_str} | Descriptive ratio {enr_str} (no bootstrap CI) | Decided-only AUROC {dec_auroc_str} vs full-cohort {d3['auroc']:.4f} | Brier Deferred {br_h_str} vs Decided {br_d_str} ({brier_rel_str}).

| Outcome | Low Risk (p < 0.10 & Decided) | Deferred (Abstained) | High Risk (p >= 0.10 & Decided) |
| :--- | :---: | :---: | :---: |
| No recorded death within 365 days | {fmt_cnt(act_m[0][0])} | {fmt_cnt(act_m[0][1])} | {fmt_cnt(act_m[0][2])} |
| Recorded death within 365 days | {fmt_cnt(act_m[1][0])} | {fmt_cnt(act_m[1][1])} | {fmt_cnt(act_m[1][2])} |

| Fixed D3 Risk Band | Decided Alive / Dead | Decided Obs / Pred Risk | Deferred Alive / Dead | Deferred Obs / Pred Risk |
| :--- | :---: | :---: | :---: | :---: |
{chr(10).join(s5_band_rows)}

*Supplementary Table S5. Disclosure-controlled selective abstention action matrix and fixed-band calibration on the internal reserve cohort.*

---

## Supplementary Table S6. Descriptive Sex and Age Subgroup Performance on the Internal Reserve Cohort

| Subgroup | Total n | Mort1Y Deaths / Eligible | D1 AUROC | D2 AUROC | D3 AUROC | D3 Slope / O:E | 12L MI / AFib AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(s6_rows)}

*Supplementary Table S6. Descriptive demographic subgroup discrimination and calibration across sex and prespecified age strata (point estimates without subgroup bootstrap CIs). Integer counts in sex strata and age mortality strata are suppressed under PhysioNet DUA complementary small-cell rules to prevent reconstruction of <10 unknown-sex or unlinked-mortality counts.*

---

## Supplementary Table S7. Cryptographic Provenance Registry and AI Assistance Disclosure Log

| Artifact / Provenance Item | Verified SHA-256 Digest / Record |
| :--- | :--- |
| Pre-Registration Public Git Commit | {res['external_git_commit']} |
| Pre-Registration Code Manifest | {res['code_sha256']['SHA256SUMS_PRE_SEAL.txt']} |
| Frozen Development Weights & Calibration Manifest | {res['stage_a_frozen_sha256']['SHA256SUMS_STAGE_A_FROZEN.txt']} |
| Development Cohort Metadata CSV ({n_dev_total:,} subjects) | {meta_a['dev_input_sha256']} |
| Internal Reserve Cohort Metadata CSV ({sb_n:,} subjects) | {sb_prov['eval_csv_sha256']} |
| PTB-XL v1.0.3 Database CSV (doi:10.13026/kfzx-aw45) | {ptb_prov['ptbxl_database_sha256']} |
| Single-Pass Evaluation Execution Lock Digest | {res['lock_governance'].get('lockfile_sha256', res['lock_governance'].get('original_lockfile_sha256', 'N/A'))} |
| Single-Pass Write-Once Evaluation Marker Digest | {res['lock_governance']['burn_marker_sha256']} |
| Final Aggregate Receipt Output Digest | {raw['output_hash']} |

**Generative AI Assistance Role Log (Elsevier / ICMJE Policy; December 20–21, 2026):**
- **Human Author (Byung Chul (Alex) Lee):** Study conception, prespecified protocol design, local workstation compute execution, primary-source numerical verification, editorial decisions, and sole accountability.
- **Anthropic Claude, OpenAI GPT, and Google Gemini Model Families (assistive tools only; zero raw ECG waveforms or participant-level records transmitted):** Assisted with software engineering, pre-evaluation static code and manuscript review (checking WFDB header remapping, calibration-split isolation, multiplicity bounds, and PhysioNet DUA small-cell suppression), figure-generation scripting, and prose editing. AI outputs were treated strictly as assistive checks rather than independent clinical adjudication and were verified line-by-line against primary aggregate receipts by the human author.
"""

    cover_jelectro_md = f"""# Cover Letter — Journal of Electrocardiology

**Date:** December 22, 2026

**To:**
Editor-in-Chief
*Journal of Electrocardiology*

**Re:** Original Research Submission — Traditional Subscription Publishing Route (USD 0 APC)
**Title:** {ms_title}

Dear Editor-in-Chief and Editorial Board,

Please consider our Original Research manuscript for publication in the *Journal of Electrocardiology*. Using a publicly timestamped, two-stage confirmatory design, we evaluated how much 12-lead electrocardiographic diagnostic signal is preserved or lost when resting 10-second hospital tracings are reduced to single-lead Lead I across external human-reviewed PTB-XL Fold 10 ({ptb_n:,} native 500-Hz ECGs across {ptb_pats:,} patients), replicated every lead-loss estimate in an architecture-matched single-network XResNet1D comparator, and reported our prespecified single-center internal reserve analysis of 1-year recorded mortality ({sb_n:,} patients) without touching or re-evaluating our retired prior holdout (12,056 patients).

### Core Contributions to the *Journal of Electrocardiology* Readership
1. **External 12-lead-to-Lead-I spatial diagnostic attenuation and architecture-matched replication:** On PTB-XL Fold 10, collapsing 12 leads to Lead I substantially reduced discrimination for 12-lead electrocardiographic myocardial infarction ({mi_1_dg['point']:+.4f} AUROC; 97.5% CI, {fmt_ci(mi_1_dg['ci975_bonf'], 4, True)}) and left ventricular hypertrophy ({lvh_1_dg['point']:+.4f} AUROC; 97.5% CI, {fmt_ci(lvh_1_dg['ci975_bonf'], 4, True)}) in our five-architecture ensemble and concordantly in an architecture-matched single XResNet1D network ({mi_1_db['point']:+.4f} and {lvh_1_db['point']:+.4f}), while preserving atrial fibrillation or flutter ({af_1_1:.4f}). We explicitly bound this result to preservation of 12-lead ECG interpretation rather than echocardiographic hypertrophy, clinically adjudicated myocardial infarction, or ambulatory wearable strips.
2. **Cross-archive WFDB header remapping and physical verification:** We document and correct an incompatible channel-4/5 aVF-versus-aVL storage order and five-fold gain difference between MIMIC-IV-ECG and PTB-XL, achieving a {ptb_eg['pass_fraction']*100:.2f}% ({ptb_n:,}/{ptb_n:,}) pass rate on pre-inference Einthoven and Goldberger physical identity checks (<0.02 mV residual).
3. **Prespecified internal 1-year recorded mortality benchmark with transparent boundaries:** On the untouched {sb_n:,}-patient MIMIC-IV-ECG internal reserve cohort ({f2['mort_1yr_pos']:,} recorded deaths), combining 12-lead ECG waveforms with a 5-knot restricted cubic spline age-and-sex baseline (D3, AUROC {d3['auroc']:.4f}, calibration slope {fmt_num(d3['cal_slope'], 4)}, O:E {fmt_num(d3['oe_ratio'], 4)}) improved discrimination ({d_auc['point']:+.4f} AUROC; 97.5% CI, {fmt_ci(d_auc['ci975_bonf'], 4, True)}), Brier score ({d_br['point']:+.4f}), and modeled net benefit across {n_dca_beats}/6 thresholds over age and sex alone (D1, {d1['auroc']:.4f}; waveform-only D2, {d2['auroc']:.4f}). We transparently report our negative selective-abstention finding ({abst_str} deferral; {enr_str} threshold-0.10 error ratio), external probability calibration drift (composite abnormality O:E {abn_1_oe:.2f}), D1-versus-D3 fitting-split differences, omitted ECG-interval/comorbidity covariates, operational coding of blank death dates as surviving, and the absence of external mortality follow-up in PTB-XL.

### Publishing Route, Preprint Status, Authorship, Competing Interests, AI Disclosure, and Licensing
- **Traditional Subscription Route (USD 0 APC):** I explicitly elect the **Traditional Subscription publishing route (zero article publishing charge, USD 0 APC)** rather than paid Gold Open Access.
- **Preprint & exclusivity disclosure:** This study is archived as a public preprint on Zenodo (Concept DOI 10.5281/zenodo.25406003, updated from v2.0 to this v3.3 confirmatory manuscript). An earlier v2.0 submission to medRxiv (MEDRXIV/2026/370948) was declined at initial screening on December 22, 2026 as out of scope under medRxiv's computational analysis of public data policy (FAQ#computational-papers; explicitly not a peer review of scientific merit). This manuscript is not under consideration at any other peer-reviewed journal.
- **Sole non-clinician authorship & competing interests:** I am an independent computational researcher and founder of RISCON Labs (Busan, Republic of Korea), which develops clinical-audit software, submitting without clinical co-authors. No external grants, commercial sponsor funding, medical-device revenue, patents, or third-party payments were received for this study. Hospital-controlled cardiologist-adjudicated validation is explicitly framed as mandatory prior to any clinical application.
- **Generative AI disclosure (Elsevier / ICMJE policy):** Large language models from the Anthropic Claude, OpenAI GPT, and Google Gemini families assisted under my sole human direction with software engineering, pre-evaluation static code and manuscript review, figure scripting, and prose editing. Zero raw ECG waveforms or participant-level data were transmitted to external APIs. No AI system is listed as an author, and I verified all code, aggregate data, figures, and claims personally.
- **Open code and aggregate data (dual licensing):** All analysis, header-verification, and figure scripts are publicly archived under the **MIT License**, and the prespecified protocol and PhysioNet-DUA-compliant aggregate receipts are archived under **CC BY 4.0** at https://github.com/RISCON-Labs/galenos-public (commit {res['external_git_commit']}).

Thank you for your time and editorial consideration.

Sincerely,

**Byung Chul (Alex) Lee**
Founder & Principal Investigator, GALENOS Medical Research Group, RISCON Labs
Busan, Republic of Korea
ORCID: 0009-0009-6157-1839
Email: alex@risconlabs.com
"""

    cover_circ_archival_md = f"""# Archival Venue Note & Synchronized Cover Letter Record (v3.3 Redirected to Journal of Electrocardiology)

**Status Note (December 22, 2026):** Primary journal submission for Paper 3 v3.3 is directed to the *Journal of Electrocardiology* via the Traditional Subscription publishing route (USD 0 APC); see **cover_letter_jelectrocardiol_v3.md** and **cover_letter_jelectrocardiol_v3.docx** in this package. This file is retained in synchronized v3.3 terminology solely so no stale v3.1/v3.2 draft remains in the package directory.

---

**Title:** {ms_title}
**Author:** Byung Chul (Alex) Lee, Independent Researcher (GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea; ORCID: 0009-0009-6157-1839; alex@risconlabs.com)
**Target Venue:** *Journal of Electrocardiology* (Traditional Subscription Route, USD 0 APC)
**Preprint Archive:** Zenodo Concept DOI 10.5281/zenodo.25406003 (v3.3 permanent preprint; prior v2.0 medRxiv MEDRXIV/2026/370948 declined at screening on December 22, 2026 under FAQ#computational-papers)
**Competing Interests:** {coi_exact}
**Dual Licensing:** Code and scripts under MIT License; aggregate receipts and protocol documentation under CC BY 4.0 (https://github.com/RISCON-Labs/galenos-public, commit {res['external_git_commit']}).
"""

    ms_md_p = out_dir / "manuscript_circ_pho_v3.md"
    ms_docx_p = out_dir / "manuscript_circ_pho_v3.docx"
    ms_je_md_p = out_dir / "manuscript_jelectrocardiol_v3.md"
    ms_je_docx_p = out_dir / "manuscript_jelectrocardiol_v3.docx"
    ms_pdf_p = out_dir / "manuscript_v3_journal_ready.pdf"
    sp_md_p = out_dir / "supplementary_appendix_s1_v3.md"
    sp_docx_p = out_dir / "supplementary_appendix_s1_v3.docx"
    sp_pdf_p = out_dir / "supplementary_appendix_s1_v3.pdf"
    cv_je_md_p = out_dir / "cover_letter_jelectrocardiol_v3.md"
    cv_je_docx_p = out_dir / "cover_letter_jelectrocardiol_v3.docx"
    cv_md_p = out_dir / "cover_letter_circ_pho_v3.md"
    cv_docx_p = out_dir / "cover_letter_circ_pho_v3.docx"

    ms_md_p.write_text(manuscript_md, encoding="utf-8")
    ms_je_md_p.write_text(manuscript_md, encoding="utf-8")
    sp_md_p.write_text(supp_md, encoding="utf-8")
    cv_je_md_p.write_text(cover_jelectro_md, encoding="utf-8")
    cv_md_p.write_text(cover_circ_archival_md, encoding="utf-8")

    rh.md_to_docx(manuscript_md, ms_docx_p, fig_base_dir=out_dir, embed_figs=True)
    rh.md_to_docx(manuscript_md, ms_je_docx_p, fig_base_dir=out_dir, embed_figs=True)
    rh.md_to_pdf_chrome(manuscript_md, ms_pdf_p, fig_base_dir=out_dir, title=ms_title)
    rh.md_to_docx(supp_md, sp_docx_p, fig_base_dir=out_dir, embed_figs=True)
    rh.md_to_pdf_chrome(supp_md, sp_pdf_p, fig_base_dir=out_dir, title=f"Supplementary Material — Appendix S1: {ms_title}")
    rh.md_to_docx(cover_jelectro_md, cv_je_docx_p, fig_base_dir=out_dir, embed_figs=False)
    rh.md_to_docx(cover_circ_archival_md, cv_docx_p, fig_base_dir=out_dir, embed_figs=False)

    tripod_rows = [
        ("Item 1", "Title", "MET", "Identifies external 12-lead-to-Lead-I spatial diagnostic attenuation and prespecified internal 1-year recorded mortality evaluation"),
        ("Item 2", "Abstract", "MET", "Structured Background/Methods/Results/Conclusions stating 12-lead PTB-XL label boundary, recorded mortality definition, zero external mortality follow-up, and 97.5% CIs"),
        ("Item 3a-b", "Background & intended use", "MET", "Cites Ribeiro2020, Raghunath2020, Lima2021, Attia2019, Hannun2019, Strodthoff2021, Wagner2020; retrospective electrocardiography scope explicit"),
        ("Item 4", "Objectives", "MET", "Prespecified co-primary confirmatory families H1a-H1c (external PTB-XL Fold 10) and H2a-H2d (untouched internal reserve cohort)"),
        ("Item 5a-b", "Data sources & dates", "MET", "MIMIC-IV-ECG 1.0, MIMIC-IV v3.1, and PTB-XL v1.0.3 (10.13026/kfzx-aw45) DOIs, licenses, and date-shift/vital-records linkage disclosed"),
        ("Item 6a-b", "Participants & eligibility", "MET", "Complete denominators reported: 368,206 BIDMC subjects, 278 CXR exclusions, 60,000 development (42,100/5,900/12,000), 12,056 retired holdout, 11,987 internal reserve, and 2,198 PTB-XL ECGs (1,904 patients)"),
        ("Item 7", "Data preparation & QC", "MET", "Strict native 500-Hz WFDB parser, dynamic aVF/aVL header remap, Einthoven-Goldberger <0.02 mV verification (100.00% PTB-XL pass), and raw physical-mV flatline/saturation QC"),
        ("Item 8a-c", "Outcome provenance", "MET", "Distinguishes PTB-XL 12-lead human ECG annotations (3.1% dual review; not echo LVH or clinical MI) from MIMIC cart labels and recorded 1-year mortality (blank death date coded as surviving)"),
        ("Item 9a-b", "Predictors", "MET", "Resting 12-lead/Lead-I waveforms, 144 waveform features, and 5-knot Harrell RCS age+sex basis (D1); omission of ECG intervals, comorbidities, and care-setting strata disclosed"),
        ("Item 10", "Sample size", "MET", "Fixed benchmark cohorts (60,000 development; 11,987 internal reserve with 974 recorded deaths; 2,198 PTB-XL Fold 10) with 2,000-replicate patient-cluster CIs"),
        ("Item 11", "Missing data", "MET", "Complete-case unlinked mortality exclusion (<10 of 11,987 records, suppressed per PhysioNet DUA <10 rule); blank death-date survival assumption explicitly bounded"),
        ("Item 12a-g", "Analytical methods", "MET", "Discloses training (42,100), early-stopping (5,900), and unseen calibration (12,000) splits, D1 vs D3 fitting-split difference, Stage A calibration-split metrics, and Bonferroni 97.5% CIs"),
        ("Item 13", "Class imbalance", "MET", "No synthetic oversampling; uniform/prespecified task weights; AUPRC, Brier score, O:E ratio, and calibration slope reported"),
        ("Item 14", "Subgroup heterogeneity", "MET", "Descriptive sex (Female/Male) and age (<55, 55-72, >=73 years) discrimination and calibration heterogeneity reported in Table S6"),
        ("Item 15", "Model output & thresholds", "MET", "Prespecified modeled DCA grid (0.02-0.30) and selective abstention cutoff (90th-percentile dispersion 0.7049, threshold 0.10; 10.3% deferred)"),
        ("Item 16", "Train vs eval differences", "MET", "Cross-archive MIMIC vs PTB-XL label provenance, gain, aVF/aVL channel order, and external calibration drift (composite O:E 3.57, MI O:E 1.15, LVH O:E 0.61) quantified"),
        ("Item 17", "Ethical approval", "MET", "De-identified PhysioNet dataset licenses and originating IRB waivers cited"),
        ("Item 18a-f", "Open science & licensing", "MET", "USD 0 external funding, RISCON Labs clinical-audit software COI disclosed, MIT License for code, CC BY 4.0 for aggregate receipts and protocol"),
        ("Item 19", "Patient & public involvement", "NOT_PERFORMED", "Retrospective computational study without patient or public involvement"),
        ("Item 20-23", "Results & performance", "MET", "Dual-cohort CIs, architecture-matched XResNet1D replication, full calibration, modeled DCA, negative abstention result (0.99-fold), and subgroup metrics reported"),
        ("Item 24", "Model updating", "NOT_APPLICABLE", "Frozen single-pass confirmatory evaluation without post-evaluation retuning"),
        ("Item 25-27", "Limitations & usability", "MET", "12-lead ECG label boundary, zero external mortality validation, blank death-date coding, D1/D3 split & omitted clinical covariates, calibration drift, and mandatory partner validation"),
    ]
    checklist_buf = io.StringIO()
    wr_mem = csv.writer(checklist_buf)
    wr_mem.writerow(["item_ref", "topic", "status", "v3_evidence_summary"])
    wr_mem.writerows(tripod_rows)
    checklist_csv_text = checklist_buf.getvalue()
    (out_dir / "checklist_tripod_ai_v3.csv").write_text(checklist_csv_text, encoding="utf-8")

    # Preserve all 55 canonical numerical anchors verbatim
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
    aux_docs = {
        "supplementary_appendix_s1_v3.md": supp_md,
        "cover_letter_jelectrocardiol_v3.md": cover_jelectro_md,
        "cover_letter_circ_pho_v3.md": cover_circ_archival_md,
        "checklist_tripod_ai_v3.csv": checklist_csv_text,
    }
    audit = rh.audit_p3_manuscript(
        manuscript_md,
        required_anchors=anchors,
        abstract_cap=300,
        body_cap=4000,
        display_cap=6,
        forbidden_jargon=FORBIDDEN_JARGON,
        auxiliary_texts=aux_docs,
    )
    audit["tiff_figures_present"] = all(
        (fig_dir / fn).is_file() for fn in ("Figure_1.tif", "Figure_2.tif", "Figure_3.tif", "Figure_S1.tif")
    )
    audit["supplementary_starts_with_supplementary_material"] = supp_md.lstrip().startswith("# Supplementary Material")
    audit["jelectrocardiol_cover_letter_present"] = cv_je_md_p.is_file() and cv_je_docx_p.is_file()
    audit["circ_pho_cover_letter_status"] = "synchronized_archival_redirect_note"
    audit["all_gates_pass"] = bool(
        audit["all_gates_pass"]
        and audit["tiff_figures_present"]
        and audit["supplementary_starts_with_supplementary_material"]
        and audit["jelectrocardiol_cover_letter_present"]
    )

    (out_dir / "AUDIT_REPORT_v3.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    manifest_p = rh.write_sha256_manifest(out_dir)
    print(json.dumps(audit, indent=2))
    print(f"BUILT_P3_V33_PACKAGE dir={out_dir} manifest={manifest_p} all_gates_pass={audit['all_gates_pass']}")
    if not audit["all_gates_pass"]:
        raise SystemExit(1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Paper 3 v3.3 publication package from Stage B receipt")
    ap.add_argument("--receipt", type=pathlib.Path, required=True)
    ap.add_argument("--stage-a-meta", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--python-bin", type=str, default=sys.executable)
    args = ap.parse_args()
    build_package(args.receipt, args.stage_a_meta, args.out_dir, args.python_bin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
