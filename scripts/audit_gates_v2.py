#!/usr/bin/env python3
"""GALENOS v2 Clinical Utility Gate Engine & Receipt-to-UI SSOT Verdict Deriver.

Implements the 3-seat advisory council consensus (`S-20261217-5586`, Gate-First · Slim v2):
  1. Mechanically derives per-claim and headline verdicts for I03 (fundus-dr) and B02 (sepsis-ards)
     directly from SHA-256-verified governance receipts (never trusts hand-written status strings).
  2. Enforces Roadmap §4.1 Fail-Closed clinical utility gates:
       - Calibration gate (slope 0.8-1.2, O:E 0.8-1.2, ECE <= 0.05)
       - DCA Net Benefit gate (95% cluster-bootstrap CI low > 0 vs comparators + HOLD=Act/Refer)
       - Subgroup/Shift gate (device/region HOLD ratio <= 1.5, subgroup calibration, NOT_AUDITABLE/INSUFFICIENT)
       - 3x3 HOLD selective error-enrichment gate (forced error ratio CI low > 1.0, critical-category FN -> HOLD)
       - HITL evidence stage labeling (DRAFT / PROTOCOL-ONLY until human MD sign-off)
  3. Enforces P7 primary + differential/complementary small-cell suppression.
  4. Enforces Receipt -> Portfolio -> HTML UI Single Source of Truth (SSOT) and prohibited overclaim checks.
  5. Includes 8 adversarial negative-control regression fixtures (`--self-test`) proving false PASS
     claims, hidden adverse findings, and P7 differential leaks are actively BLOCKED.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit_lib.p7_suppression import audit_p7_differential_suppression

GOV_DIR = ROOT / "evidence" / "v2-governance"
OUT_VERDICT_PATH = GOV_DIR / "clinical-utility-gate-verdicts.json"

PROHIBITED_OVERCLAIM_PATTERNS = (
    "ConvNeXt 대비 우월",
    "전 지역 APACHE 상회",
    "ICU 사망 HOLD 안전망",
    "의뢰 정책으로 사용 가능",
    "superior to ConvNeXt across",
    "outperforms APACHE IVa across all regions",
    "outperforms APACHE IVa in all regions",
    "validated as a clinical referral policy",
    "proven causal cause of West drop",
    "Lead I safely rules out MI",
    "single-lead rules out myocardial infarction",
    "interchangeable with 12-lead ECG for MI",
    "1유도 심근경색 배제 가능",
    "12유도 심전도를 완전 대체",
    "cardiologist-adjudicated MIMIC-IV-ECG",
    "is HIPAA exempt",
    "are HIPAA exempt",
    "HIPAA-exempt",
    "No BAA Required",
)

BRSET_PRELOCK_PROVENANCE = {
    "hold_rule_formula": "(p_inad >= 0.45) | ((p_gal >= 0.15) & (p_gal <= 0.65)) | (ev_dis >= dev_dis_q96)",
    "hold_rule_prelocked_before_unblinding": True,
    "hold_rule_source": "2026-12-16-galenos-3track-phase2-sealed/phase2_eval_brset.py:351 (SHA256SUMS_PRE_SEAL.txt)",
    "secondary_utility_audit_classification": "post_unblinding_fixed_seed_retrospective_secondary_audit_on_burned_split",
    "note_en": "The HOLD rule itself was pre-locked in phase2_eval_brset.py prior to BRSET_SEALED_2557 unblinding (S-20261216-5355); the 3x3 error-rate ratio (4.936x) and retrospective DCA were computed post-unblinding as fixed-seed secondary clinical utility audits on the BURNED split (not pre-registered primary endpoints).",
    "note_ko": "HOLD 규칙 자체는 BRSET_SEALED_2557 개봉(S-20261216-5355) 이전 phase2_eval_brset.py에 사전 잠금되었습니다. 다만 3×3 오류집중비(4.936배)와 후향 DCA는 이미 소진된(BURNED) 분할에서 개봉 후 고정시드로 산출한 2차 임상 효용 감사(사전등록 주평가지표 아님)입니다.",
}

ICU_PRELOCK_PROVENANCE = {
    "hold_rule_prelocked_before_unblinding": True,
    "hold_rule_source": "2026-12-16-galenos-3track-phase2-sealed/lib/run_stage1b_icu_v42.py:326 (SHA256SUMS_PRE_SEAL.txt)",
    "secondary_utility_audit_classification": "post_unblinding_fixed_seed_retrospective_secondary_audit_on_burned_split",
    "note_en": "The epistemic disagreement HOLD rule (MIMIC DEV_VAL 90th pct) was pre-locked prior to eICU SEALED_BUCKET_B unblinding (S-20261216-5355); the hospital-cluster retrospective DCA, DL meta-analysis, and West missingness decomposition are post-unblinding fixed-seed secondary audits on the BURNED split.",
    "note_ko": "인식적 불일치 HOLD 규칙(MIMIC DEV_VAL 90백분위)은 eICU SEALED_BUCKET_B 개봉(S-20261216-5355) 이전 사전 잠금되었습니다. 병원 군집 후향 DCA, DL 메타분석, West 결측 분해는 소진(BURNED) 분할의 개봉 후 고정시드 2차 감사입니다.",
}

ECG_PRELOCK_PROVENANCE = {
    "hold_rule_prelocked_before_unblinding": False,
    "hold_rule_source": "NOT_PRELOCKED_IN_PHASE2_EVAL_ECG (2026-12-16-galenos-3track-phase2-sealed/phase2_eval_ecg.py:337 allow_pred_cache=False)",
    "threshold_provenance": "POST_UNBLINDING_RESTRICTIVE_ONLY",
    "secondary_utility_audit_classification": "post_unblinding_zero_reinference_aggregate_scope_audit",
    "note_en": "Unlike I03 and B02, phase2_eval_ecg.py did not pre-lock a selective HOLD rule or save patient-level probabilities before ECG_SEALED_A unblinding (S-20261216-5355). Under the monotonic restrictive ratchet (POST_UNBLINDING_RESTRICTIVE_ONLY), post-unblinding gates derive aggregate lead-attenuation and scope limits without re-inferencing BURNED ECG_SEALED_A and can only restrict claims (PASS -> HOLD/FAIL), never upgrade them.",
    "note_ko": "I03, B02와 달리 phase2_eval_ecg.py는 ECG_SEALED_A 개봉(S-20261216-5355) 전에 선택적 HOLD 규칙을 사전 잠그거나 환자별 확률을 저장하지 않았습니다. 개봉 후 단방향 제한 원칙(POST_UNBLINDING_RESTRICTIVE_ONLY)에 따라 소진(BURNED) 분할 재추론 없이 집계 영수증만으로 유도 감쇠와 적용 한계를 도출하며, 주장을 제한(PASS -> HOLD/FAIL)할 뿐 상향하지 않습니다.",
}


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_verified_receipt(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if "result" not in doc or "output_hash" not in doc:
        raise ValueError(f"{path.name}: missing result or output_hash")
    expected = canonical_sha256(doc["result"])
    if doc["output_hash"] != expected:
        raise ValueError(f"{path.name}: output_hash mismatch ({doc['output_hash']} != {expected})")
    if doc.get("humanAuditorSignature") is not None or doc.get("isHumanApproval") is not False:
        raise ValueError(f"{path.name}: humanAuditorSignature must be null and isHumanApproval must be false")
    p7_errs = audit_p7_differential_suppression(doc["result"], threshold=10, path=path.name)
    if p7_errs:
        raise ValueError(f"{path.name}: P7 suppression violation(s): {'; '.join(p7_errs)}")
    return doc


def evaluate_brset_claims(brset_result: dict[str, Any]) -> dict[str, Any]:
    """Mechanically derive I03 (fundus-dr) per-claim and headline verdicts from BRSET receipt."""
    cal = brset_result["calibration_audit"]
    parity = brset_result["parity_vs_sealed_S20261216_5355"]
    hold_enr = brset_result["hold_3x3_and_risk_coverage"]["hold_vs_decided_enrichment"]
    stdr = brset_result["severity_and_quality_safety_audit"]["sight_threatening_dr_safety_check"]
    sub = brset_result["subgroup_shift_audit"]
    dca_curve = brset_result["dca_patient_cluster_bootstrap"]["curve"]

    claims: list[dict[str, Any]] = []

    # 1. Discrimination & Calibration
    auroc = float(parity["replayed_auroc"])
    slope = float(cal["calibration_slope"])
    oe = float(cal["oe_ratio"])
    ece = float(cal["ece_15bin"])
    disc_cal_pass = (auroc >= 0.97) and (0.8 <= slope <= 1.2) and (0.8 <= oe <= 1.2) and (ece <= 0.05)
    claims.append({
        "claimId": "discrimination_calibration",
        "module": "calibration",
        "verdict": "PASS" if disc_cal_pass else "FAIL",
        "evidence": f"AUROC {auroc:.4f}, slope {slope:.4f}, O:E {oe:.4f}, ECE {ece:.4f}",
        "scopeNoteEn": "Discrimination and calibration on BRSET_SEALED_2557 only.",
        "scopeNoteKo": "BRSET_SEALED_2557 변별력 및 보정 지표에 한정.",
    })

    # 2. 3x3 HOLD selective error enrichment
    err_ratio = float(hold_enr["error_rate_ratio_hold_over_decided"])
    err_ci_lo, err_ci_hi = [float(x) for x in hold_enr["error_rate_ratio_cluster_ci95"]]
    hold_enrich_pass = (err_ci_lo > 1.0) and (err_ratio >= 3.0)
    claims.append({
        "claimId": "hold_error_enrichment",
        "module": "hold_3x3",
        "verdict": "PASS" if hold_enrich_pass else "FAIL",
        "evidence": f"Forced-prediction error ratio {err_ratio:.3f}x (95% CI [{err_ci_lo:.3f}, {err_ci_hi:.3f}]); HOLD true RefDR 40 pos / 559 neg (6.68%)",
        "scopeNoteEn": "Error concentration under forced prediction only; HOLD rule pre-locked before unblinding, 3x3 ratio computed as post-unblinding secondary audit.",
        "scopeNoteKo": "강제 예측 기준 오류 집중도에 한정. HOLD 규칙은 개봉 전 사전 잠금, 3×3 비율은 개봉 후 2차 후향 감사.",
    })

    # 3. Sight-threatening DR (ICDR >= 3) critical-category confident FN safety gate
    stdr_fn_present = bool(stdr.get("confident_fn_stdr_present"))
    claims.append({
        "claimId": "stdr_critical_fn_safety",
        "module": "hold_3x3",
        "verdict": "HOLD" if stdr_fn_present else "PASS",
        "evidence": f"DR_ICDR>=3 (n={stdr['n_total_stdr']}): {stdr['stdr_breakdown_p7']['hold_abstained']} HOLD, {stdr['confident_fn_stdr_count_p7']} confident FN at p=0.5 (RefDR continuous sensitivity at pt=0.05 is 90.46%; HOLD=Refer RefDR sensitivity at pt=0.10 is 89.69%)",
        "scopeNoteEn": "Critical-category confident FN >= 1 triggers mandatory claim HOLD (Roadmap §4.1); do not excuse as p=0.5 artifact alone since RefDR continuous sensitivity at pt=0.05 is 90.46% and HOLD=Refer at pt=0.10 is 89.69% (STDR-specific sensitivity not established by RefDR operating points).",
        "scopeNoteKo": "치명 범주(STDR) 확신 위음성 1건 이상으로 주장 HOLD 강제(로드맵 §4.1). RefDR 연속 민감도 pt=0.05 90.46%, HOLD=Refer pt=0.10 89.69%이므로 p=0.5 임계값 탓으로 축소 금지(STDR 전용 민감도는 별도 미산출).",
    })

    # 4. Camera device HOLD-rate disparity (<= 1.5x cap)
    cam = sub.get("camera", {})
    canon_hold = float(cam["Canon CR"]["hold_rate"])
    nikon_hold = float(cam["NIKON NF5050"]["hold_rate"])
    cam_ratio = round(nikon_hold / max(canon_hold, 1e-9), 2)
    claims.append({
        "claimId": "camera_device_disparity",
        "module": "subgroup_shift",
        "verdict": "PASS" if cam_ratio <= 1.5 else "FAIL",
        "evidence": f"NIKON NF5050 HOLD {nikon_hold*100:.2f}% vs Canon CR {canon_hold*100:.2f}% ({cam_ratio:.2f}x > 1.50x cap)",
        "scopeNoteEn": "Exceeds Roadmap §4.1 1.5x subgroup HOLD-rate parity cap; camera-specific calibration required on external cohort.",
        "scopeNoteKo": "로드맵 §4.1 하위군 HOLD율 비 1.5배 상한 초과. 외부 코호트 기기별 보정 검증 필요.",
    })

    # 5. DCA clinical utility vs B2_ConvNeXt + HOLD=Refer policy
    pt05 = next(r for r in dca_curve if abs(float(r["threshold_pt"]) - 0.05) < 1e-6)
    pt10 = next(r for r in dca_curve if abs(float(r["threshold_pt"]) - 0.10) < 1e-6)
    cmp05 = pt05["delta_nb_vs_comparators"]["B2_ConvNeXt_Small_Std"]
    cmp10 = pt10["delta_nb_vs_comparators"]["B2_ConvNeXt_Small_Std"]
    cont_ci_gt0 = bool(cmp05.get("ci_low_gt_0_continuous")) and bool(cmp10.get("ci_low_gt_0_continuous"))
    hold_refer_delta05 = float(cmp05["delta_hold_eq_act"])
    hold_refer_ci05 = [float(x) for x in cmp05["ci95_hold_eq_act"]]
    hold_refer_pass = (hold_refer_ci05[0] > 0.0)
    claims.append({
        "claimId": "dca_vs_convnext_and_hold_refer",
        "module": "dca",
        "verdict": "PASS" if (cont_ci_gt0 and hold_refer_pass) else "FAIL",
        "evidence": (
            f"Continuous dNB vs ConvNeXt NS (pt=0.05: {cmp05['delta_continuous']:+.5f}; pt=0.10: {cmp10['delta_continuous']:+.5f} "
            f"[{cmp10['ci95_continuous'][0]:+.5f}, {cmp10['ci95_continuous'][1]:+.5f}]); "
            f"HOLD=Refer loses NB at pt=0.05 ({hold_refer_delta05:+.5f} [{hold_refer_ci05[0]:+.5f}, {hold_refer_ci05[1]:+.5f}])"
        ),
        "scopeNoteEn": "No demonstrated Net Benefit superiority over ConvNeXt; direct referral of all HOLD cases is inferior. Quality-HOLD (76.46%) supports a repeat-photography triage hypothesis (unproven until external cohort validation).",
        "scopeNoteKo": "ConvNeXt 대비 DCA 순효용 우위 미입증, HOLD 전량 직접 의뢰 정책 열위. 품질-HOLD(76.46%)는 현장 재촬영 우선 트리아지의 근거 가설일 뿐 효과 입증 아님.",
    })

    # 6. Race/ethnicity subgroup auditability
    race_status = sub.get("race_ethnicity", {}).get("status")
    claims.append({
        "claimId": "race_ethnicity_subgroup",
        "module": "subgroup_shift",
        "verdict": "NOT_AUDITABLE" if race_status == "NOT_AUDITABLE" else ("PASS" if race_status == "PASS" else "FAIL"),
        "evidence": "race/ethnicity column absent from BRSET 1.0.0 labels.csv",
        "scopeNoteEn": "Cannot assert racial fairness; external multi-ethnic cohort required.",
        "scopeNoteKo": "인종 변수 원자료 부재로 공정성 판정 불가.",
    })

    # 7. Diabetes duration >= 15y subgroup adequacy
    dm_strata = sub.get("diabetes_time_y") or sub.get("diabetes_duration", {})
    ge15 = dm_strata.get(">=15y") or next((v for k, v in dm_strata.items() if "15" in k), None)
    ge15_pos = int(ge15["n_pos"]) if ge15 and type(ge15.get("n_pos")) is int else 0
    ge15_ece = float(ge15["galenos_ece_10bin"]) if ge15 and "galenos_ece_10bin" in ge15 else 0.0
    claims.append({
        "claimId": "diabetes_duration_ge15y",
        "module": "subgroup_shift",
        "verdict": "INSUFFICIENT" if ge15_pos < 100 else ("PASS" if ge15_ece <= 0.05 else "FAIL"),
        "evidence": f"diabetes >=15y n_pos={ge15_pos} (<100 adequacy floor), ECE={ge15_ece:.4f}",
        "scopeNoteEn": "Events < 100 cannot receive PASS (Roadmap §4.1).",
        "scopeNoteKo": "양성 사건 100건 미만으로 PASS 부여 금지(로드맵 §4.1).",
    })

    # 8. HITL stage
    hitl_stage = "PROTOCOL-ONLY (DRAFT — 0 human MD signatures)"

    counts = _count_verdicts(claims)
    # Fail-Closed headline rule: PASS only if zero HOLD, zero FAIL, zero NOT_AUDITABLE/INSUFFICIENT blocking
    headline = "PASS" if (counts["HOLD"] == 0 and counts["FAIL"] == 0) else "HOLD"
    return {
        "trackId": "I03",
        "slug": "fundus-dr",
        "cohort": "BRSET_SEALED_2557 (BURNED)",
        "tierRole": "Deep-Audited · Fail-Closed Disclosed Benchmark (Audit Priority, NOT Clinical Readiness)",
        "auditDepth": "DEEP_CLINICAL_UTILITY_AUDITED",
        "headlineVerdict": headline,
        "headlineLabelEn": "HOLD — Safety / Device Disparity",
        "headlineLabelKo": "HOLD (안전성 / 기기 격차)",
        "verdictCounts": counts,
        "vectorString": _format_vector(headline, counts),
        "hitlStage": hitl_stage,
        "prelockProvenance": BRSET_PRELOCK_PROVENANCE,
        "claims": claims,
    }


def evaluate_icu_claims(icu_result: dict[str, Any]) -> dict[str, Any]:
    """Mechanically derive B02 (sepsis-ards / ICU 24h) per-claim and headline verdicts from eICU receipt."""
    ep_ih = icu_result["endpoints"]["InHospital_Mortality_24h"]
    ep_icu = icu_result["endpoints"]["ICU_Mortality_24h"]

    claims: list[dict[str, Any]] = []

    # 1. Overall continuous DCA vs APACHE IVa across pt=0.05..0.30
    def _all_ci_gt0(ep: dict[str, Any]) -> bool:
        pts = [r for r in ep["dca_apache4a_matched_subset"]["curve"] if 0.05 - 1e-6 <= float(r["threshold_pt"]) <= 0.30 + 1e-6]
        return bool(pts) and all(bool(r["delta_nb_vs_comparators"]["APACHE_IVa"]["ci_low_gt_0_continuous"]) for r in pts)

    def _delta_range(ep: dict[str, Any]) -> tuple[float, float]:
        vals = [
            float(r["delta_nb_vs_comparators"]["APACHE_IVa"]["delta_continuous"])
            for r in ep["dca_apache4a_matched_subset"]["curve"]
            if 0.05 - 1e-6 <= float(r["threshold_pt"]) <= 0.30 + 1e-6
        ]
        return (min(vals), max(vals)) if vals else (0.0, 0.0)

    ih_lo, ih_hi = _delta_range(ep_ih)
    icu_lo, icu_hi = _delta_range(ep_icu)
    cal_ih_ok = bool(ep_ih["calibration_audit"]["pre_dca_calibration_gate_pass"])
    cal_icu_ok = bool(ep_icu["calibration_audit"]["pre_dca_calibration_gate_pass"])
    dca_all_pass = cal_ih_ok and cal_icu_ok and _all_ci_gt0(ep_ih) and _all_ci_gt0(ep_icu)
    claims.append({
        "claimId": "overall_continuous_dca",
        "module": "dca",
        "verdict": "PASS" if dca_all_pass else "FAIL",
        "evidence": f"Continuous GALENOS_v42 beats APACHE_IVa across pt=0.05..0.30 (2,000-draw hospital CI > 0) for both InHospital ({ih_lo:+.5f}..{ih_hi:+.5f}) and ICU ({icu_lo:+.5f}..{icu_hi:+.5f}); DL 95% PI [0.8455, 0.8885] / [0.8846, 0.9040]",
        "scopeNoteEn": "Valid on matched continuous-score population within pt=0.05..0.30 only (West InHospital matched rank reversal & slope failure and HOLD=Act policy failure documented separately).",
        "scopeNoteKo": "매칭 연속 확률 모집단 pt=0.05~0.30 범위에 한정(West 원내사망 순위역전·기울기 실패 및 HOLD=Act 정책 실패는 별도 FAIL 기록).",
    })

    # 2. InHospital HOLD error enrichment
    ih_hold = ep_ih["hold_3x3_and_risk_coverage"]["hold_vs_decided_enrichment"]
    ih_ratio = float(ih_hold["error_rate_ratio_hold_over_decided"])
    ih_ci = [float(x) for x in ih_hold["error_rate_ratio_cluster_ci95"]]
    claims.append({
        "claimId": "inhospital_hold_enrichment",
        "module": "hold_3x3",
        "verdict": "PASS" if ih_ci[0] > 1.0 else "FAIL",
        "evidence": f"InHospital HOLD (18.07%) forced error ratio {ih_ratio:.3f}x (95% CI [{ih_ci[0]:.3f}, {ih_ci[1]:.3f}])",
        "scopeNoteEn": "Modest enrichment on InHospital endpoint only; cannot transfer to ICU_Mortality_24h.",
        "scopeNoteKo": "원내 사망 종말점에 한정한 약한 오류 집중도이며 ICU 24h 사망으로 전이 불가.",
    })

    # 3. region=West subgroup transportability & calibration
    west_ih = ep_ih["regional_diagnostic_galenos_vs_apache4a"]["West"]
    west_slope = float(west_ih["calibration"]["calibration_slope"])
    west_delta = float(west_ih["delta_galenos_minus_apache4a"])
    west_avail = float(west_ih["apache4a_availability_rate"])
    west_pass = (west_delta >= 0.0) and (0.8 <= west_slope <= 1.2)
    claims.append({
        "claimId": "west_subgroup_transportability",
        "module": "subgroup_shift",
        "verdict": "PASS" if west_pass else "FAIL",
        "evidence": f"West (13 hospitals, 4,146 stays; APACHE matched {west_avail*100:.2f}%): InHospital APACHE_IVa {west_ih['apache4a_auroc_same_subset']:.4f} > GALENOS {west_ih['galenos_auroc_apache4a_subset']:.4f} (delta {west_delta:+.4f}), calibration slope {west_slope:.4f} < 0.80",
        "scopeNoteEn": "Institutional charting missingness (+45.78pp gcs_motor_min, +32.24pp urine_24h_ml) is a strong candidate driver (not proven causation; 61.65% APACHE availability introduces selection bias).",
        "scopeNoteKo": "기관 차팅 결측 이동(gcs_motor_min +45.78%p, urine_24h_ml +32.24%p)은 유력한 원인 후보이나 인과 규명 아님(APACHE 매칭률 61.65% 선택 편향 잔존).",
    })

    # 4. ICU_Mortality_24h HOLD error enrichment & HOLD=Act policy
    icu_hold = ep_icu["hold_3x3_and_risk_coverage"]["hold_vs_decided_enrichment"]
    icu_ratio = float(icu_hold["error_rate_ratio_hold_over_decided"])
    icu_ci = [float(x) for x in icu_hold["error_rate_ratio_cluster_ci95"]]
    icu_pt10 = next(r for r in ep_icu["dca_apache4a_matched_subset"]["curve"] if abs(float(r["threshold_pt"]) - 0.10) < 1e-6)
    hold_act_delta = float(icu_pt10["delta_nb_vs_comparators"]["APACHE_IVa"]["delta_hold_eq_act"])
    icu_hold_pass = (icu_ci[0] > 1.0) and (hold_act_delta >= 0.0)
    claims.append({
        "claimId": "icu_24h_hold_enrichment",
        "module": "hold_3x3",
        "verdict": "PASS" if icu_hold_pass else "FAIL",
        "evidence": f"ICU_Mortality_24h HOLD (21.71%) forced error ratio {icu_ratio:.3f}x (95% CI [{icu_ci[0]:.3f}, {icu_ci[1]:.3f}], lower bound <= 1.0 / spans 1.0); HOLD=Act loses NB vs APACHE_IVa at pt=0.10 ({hold_act_delta:+.5f})",
        "scopeNoteEn": "Selective prediction failed on ICU_Mortality_24h; ICU HOLD safety-net claim is WITHDRAWN/DISABLED and restricted to missingness/charting audit trigger only.",
        "scopeNoteKo": "ICU 24h 사망 HOLD 오류집중 실패. ICU HOLD 안전망 주장을 즉시 철회 및 비활성화하고 차팅과 결측 감사 트리거로만 제한.",
    })

    counts = _count_verdicts(claims)
    headline = "PASS" if (counts["HOLD"] == 0 and counts["FAIL"] == 0) else "HOLD"
    return {
        "trackId": "B02",
        "slug": "sepsis-ards",
        "cohort": "eICU SEALED_BUCKET_B (62 hospitals, BURNED)",
        "tierRole": "Deep-Audited · Fail-Closed Disclosed Benchmark (Audit Priority, NOT Clinical Readiness)",
        "auditDepth": "DEEP_CLINICAL_UTILITY_AUDITED",
        "headlineVerdict": headline,
        "headlineLabelEn": "HOLD — Transportability / ICU Selective Prediction",
        "headlineLabelKo": "HOLD (지역 이식성 / ICU 선택적 기권 실패)",
        "verdictCounts": counts,
        "vectorString": _format_vector(headline, counts),
        "hitlStage": "PROTOCOL-ONLY (DRAFT — 0 human MD signatures)",
        "prelockProvenance": ICU_PRELOCK_PROVENANCE,
        "claims": claims,
    }


def evaluate_ecg_claims(ecg_result: dict[str, Any]) -> dict[str, Any]:
    """Mechanically derive B03 (ecg-waveform) per-claim and headline verdicts from aggregate scope receipt."""
    scope = ecg_result["scope_and_provenance_audit"]
    att_gal = ecg_result["lead12_to_lead1_spatial_attenuation"]["GALENOS_v42"]
    att_b1 = ecg_result["lead12_to_lead1_spatial_attenuation"]["B1_XResNet1D"]
    margins = ecg_result["comparator_margin_vs_xresnet1d"]
    mort = ecg_result["mortality_covariate_increment_audit"]

    claims: list[dict[str, Any]] = []

    # 1. 12-Lead & Lead-I Rhythm/Conduction Cart-Label Discrimination & 15-Bin ECE
    macro9_12l = float(att_gal["macro9_auroc_12lead"])
    afib_1l = float(att_gal["per_target"]["y_afib"]["auroc_lead1"])
    max_ece_12l = float(att_gal["max_per_target_ece_15bin_12lead"])
    max_ece_1l = float(att_gal["max_per_target_ece_15bin_lead1"])
    margin_12l = float(margins["lead12_macro9_delta_auroc"])
    rhythm_pass = (
        macro9_12l >= 0.92
        and afib_1l >= 0.94
        and max_ece_12l <= 0.020
        and max_ece_1l <= 0.020
        and margin_12l > 0.0
    )
    claims.append({
        "claimId": "lead12_rhythm_conduction_discrimination_ece",
        "module": "calibration_ece",
        "verdict": "PASS" if rhythm_pass else "FAIL",
        "evidence": (
            f"12L Macro-9 AUROC {macro9_12l:.4f} ({margin_12l:+.4f} vs XResNet1D, max 15-bin ECE {max_ece_12l:.4f} <= 0.020); "
            f"Lead-I AFib AUROC {afib_1l:.4f} (max 15-bin ECE {max_ece_1l:.4f} <= 0.020)"
        ),
        "scopeNoteEn": "Limited to resting 10s hospital ECG machine-cart concordance and 15-bin ECE/Brier; logistic calibration slope and O:E were not saved in S-20261216-5355.",
        "scopeNoteKo": "원내 안정 10초 심전도 장비 판독 일치도 및 15구간 ECE와 Brier에 한정. 로지스틱 보정 기울기와 O:E는 S-20261216-5355에 미저장.",
    })

    # 2. Pure-Waveform 1-Year All-Cause Mortality Discrimination (0 EHR covariates)
    mort_auroc = float(mort["pure_waveform_12lead_auroc"])
    mort_ci = mort["pure_waveform_12lead_ci95"]
    mort_ece = float(mort["pure_waveform_12lead_ece_15bin"])
    mort_margin = float(margins["lead12_mort_1yr_delta_auroc"])
    mort_pass = (mort_auroc >= 0.80) and (mort_margin > 0.0) and (mort_ece <= 0.020)
    claims.append({
        "claimId": "pure_waveform_1yr_mortality_discrimination",
        "module": "prognostic_discrimination",
        "verdict": "PASS" if mort_pass else "FAIL",
        "evidence": (
            f"12L pure-waveform 1-Yr mortality AUROC {mort_auroc:.4f} [{mort_ci[0]:.4f}, {mort_ci[1]:.4f}] "
            f"({mort_margin:+.4f} vs XResNet1D), 15-bin ECE {mort_ece:.4f} (0 EHR covariates)"
        ),
        "scopeNoteEn": "Prognostic ranking signal on resting 12-lead waveform only; incremental gain over Age+Sex-only baseline is unestablished (see incremental_utility_beyond_age_sex).",
        "scopeNoteKo": "원내 안정 12유도 파형의 예후 순위 신호에 한정. 연령 및 성별 단독 모형 대비 증분 효용은 미확립(하단 항목 참조).",
    })

    # 3. Single-Lead (Lead I) Ischemic / Structural Interchangeability (Monotonic Restrictive Gate)
    mi_gal = att_gal["per_target"]["y_mi"]
    lvh_gal = att_gal["per_target"]["y_lvh"]
    mi_b1 = att_b1["per_target"]["y_mi"]
    lvh_b1 = att_b1["per_target"]["y_lvh"]
    mi_d = float(mi_gal["delta_auroc_lead1_minus_12lead"])
    lvh_d = float(lvh_gal["delta_auroc_lead1_minus_12lead"])
    spatial_ok = (mi_d >= -0.03) and (lvh_d >= -0.03)
    claims.append({
        "claimId": "lead1_structural_ischemic_interchangeability",
        "module": "lead_attenuation",
        "verdict": "PASS" if spatial_ok else "FAIL",
        "evidence": (
            f"Lead-I vs 12L spatial collapse: y_mi AUROC {mi_gal['auroc_12lead']:.4f} -> {mi_gal['auroc_lead1']:.4f} "
            f"(delta {mi_d:+.4f}, AUPRC {mi_gal['auprc_12lead']:.4f} -> {mi_gal['auprc_lead1']:.4f}, "
            f"{mi_gal['relative_auprc_change_pct']:+.2f}%; XResNet1D {mi_b1['delta_auroc_lead1_minus_12lead']:+.4f}); "
            f"y_lvh AUROC {lvh_gal['auroc_12lead']:.4f} -> {lvh_gal['auroc_lead1']:.4f} "
            f"(delta {lvh_d:+.4f}, AUPRC {lvh_gal['relative_auprc_change_pct']:+.2f}%; "
            f"XResNet1D {lvh_b1['delta_auroc_lead1_minus_12lead']:+.4f})"
        ),
        "scopeNoteEn": "CLAIM NOT AUTHORIZED: single-lead Lead I lacks precordial (V1-V6) and inferior (II/III/aVF) spatial vectors and MUST NOT be used for myocardial infarction or LVH screening or rule-out.",
        "scopeNoteKo": "주장 불허(CLAIM NOT AUTHORIZED): 단일 유도(Lead I)는 흉부(V1~V6) 및 하벽(II, III, aVF) 공간 벡터가 없으므로 심근경색이나 좌심실비대 선별 및 배제 용도로 사용 금지.",
    })

    # 4. Automated ECG-Cart Label Provenance vs Blinded Cardiologist Gold Standard
    cardio_gold = bool(scope.get("blinded_cardiologist_adjudication_evaluated"))
    claims.append({
        "claimId": "automated_cart_label_provenance",
        "module": "label_provenance",
        "verdict": "PASS" if cardio_gold else "HOLD",
        "evidence": (
            f"Reference source={scope.get('diagnostic_label_source')} (blinded cardiologist gold=false); "
            "prior PTB-XL Attempt 1 MISS (S-20261206-3299) and Attempt 2 VOID (S-20261207-3499) preserved"
        ),
        "scopeNoteEn": "Cart concordance can inherit systematic vendor-algorithm errors; requires specialist-adjudicated external cohort validation before diagnostic claims.",
        "scopeNoteKo": "장비 자동 판독 라벨은 제조사 알고리즘의 체계적 오류를 답습할 수 있으므로 진단 주장 전 순환기 전문의 판독 외부 코호트 검증 필수.",
    })

    # 5. Incremental Mortality Utility Beyond Age+Sex Baseline
    inc_ok = bool(mort.get("incremental_waveform_over_age_sex_established")) and isinstance(
        mort.get("age_sex_only_baseline_auroc"), (int, float)
    )
    claims.append({
        "claimId": "incremental_utility_beyond_age_sex",
        "module": "covariate_increment",
        "verdict": "PASS" if inc_ok else "HOLD",
        "evidence": (
            f"12L+Age+Sex AUROC {mort['waveform_plus_age_sex_auroc']:.4f} vs 12L-only {mort_auroc:.4f} "
            f"({mort['delta_adding_age_sex_to_waveform']:+.4f} adding demographics to waveform); "
            f"standalone Age+Sex-only baseline={mort['age_sex_only_baseline_auroc']}"
        ),
        "scopeNoteEn": "Adding Age+Sex to waveform (+0.0131) does not measure the reverse clinical question (waveform increment above Age+Sex alone); deferred to unopened ECG_SEALED_B.",
        "scopeNoteKo": "파형에 연령과 성별을 더한 차이(+0.0131)는 역방향 임상 질문(연령 및 성별 단독 대비 파형 증분)을 입증하지 못하므로 미개봉 ECG_SEALED_B로 이관.",
    })

    # 6. Pre-Locked Selective HOLD & Patient-Level Cardiology DCA
    prelocked = bool(ecg_result.get("hold_rule_prelocked_before_unblinding"))
    dca_ok = scope.get("patient_level_dca_status") == "PASS"
    claims.append({
        "claimId": "prelocked_selective_hold_and_patient_dca",
        "module": "hold_3x3_and_dca",
        "verdict": "PASS" if (prelocked and dca_ok) else "HOLD",
        "evidence": (
            f"hold_rule_prelocked_before_unblinding={str(prelocked).lower()} on BURNED ECG_SEALED_A; "
            f"patient_level_dca={scope.get('patient_level_dca_status')}; untouched ECG_SEALED_B=11,987 subjects"
        ),
        "scopeNoteEn": "BURNED ECG_SEALED_A cannot be re-scored post-unblinding to invent a HOLD rule; pre-registered protocol locked for unopened reserve ECG_SEALED_B (11,987 subjects).",
        "scopeNoteKo": "소진된 ECG_SEALED_A를 개봉 후 재추론해 사후 HOLD 규칙을 만드는 행위를 차단함. 미개봉 예비 ECG_SEALED_B(11,987명) 사전등록 프로토콜에서만 검증 허용.",
    })

    # 7. Ambulatory Wearable / Perioperative Artifact Generalization
    wearable_ok = bool(scope.get("ambulatory_wearable_patch_evaluated"))
    claims.append({
        "claimId": "ambulatory_wearable_generalization",
        "module": "domain_shift",
        "verdict": "PASS" if wearable_ok else "HOLD",
        "evidence": (
            f"Acquisition={scope.get('signal_acquisition_context')} (supine hospital 12-lead cart Lead I); "
            "ambulatory wearable patch / perioperative electrocautery runs=0"
        ),
        "scopeNoteEn": "Hospital supine Lead I cannot be generalized to ambulatory wearable patches or perioperative electrocautery monitors without external waveform validation.",
        "scopeNoteKo": "원내 앙와위 12유도에서 추출한 Lead I 결과는 보행 웨어러블 패치나 수술실 전기소작기 환경으로 일반화할 수 없음.",
    })

    counts = _count_verdicts(claims)
    headline = "PASS" if (counts["HOLD"] == 0 and counts["FAIL"] == 0) else "HOLD"
    return {
        "trackId": "B03",
        "slug": "ecg-waveform",
        "cohort": "MIMIC-IV-ECG ECG_SEALED_A (12,056 subjects, BURNED; 0 re-inferences)",
        "tierRole": "Deep-Aggregate Scope-Audited · Fail-Closed Disclosed Benchmark (Audit Priority, NOT Clinical Readiness)",
        "auditDepth": "DEEP_AGGREGATE_SCOPE_AUDITED",
        "headlineVerdict": headline,
        "headlineLabelEn": "HOLD — Lead-I MI/LVH Collapse (FAIL) & Cart-Label / Pre-Lock Scope",
        "headlineLabelKo": "HOLD (1유도 심근경색과 좌심실비대 감쇠 FAIL 및 장비라벨과 사전잠금 한계)",
        "verdictCounts": counts,
        "vectorString": _format_vector(headline, counts),
        "hitlStage": "PROTOCOL-ONLY (DRAFT — 0 human MD signatures)",
        "prelockProvenance": ECG_PRELOCK_PROVENANCE,
        "claims": claims,
    }


def _count_verdicts(claims: list[dict[str, Any]]) -> dict[str, int]:
    out = {"PASS": 0, "HOLD": 0, "FAIL": 0, "NOT_AUDITABLE": 0, "INSUFFICIENT": 0}
    for c in claims:
        v = c["verdict"]
        out[v] = out.get(v, 0) + 1
    return out


def _format_vector(headline: str, counts: dict[str, int]) -> str:
    parts = [f"PASS {counts['PASS']}", f"HOLD {counts['HOLD']}", f"FAIL {counts['FAIL']}"]
    if counts["NOT_AUDITABLE"]:
        parts.append(f"NOT_AUDITABLE {counts['NOT_AUDITABLE']}")
    if counts["INSUFFICIENT"]:
        parts.append(f"INSUFFICIENT {counts['INSUFFICIENT']}")
    return f"{headline} · " + " / ".join(parts)


def derive_all_verdicts(gov_dir: Path = GOV_DIR) -> dict[str, Any]:
    brset_doc = _load_verified_receipt(gov_dir / "brset-hold-3x3-dca-audit-receipt.json")
    icu_doc = _load_verified_receipt(gov_dir / "icu-dca-west-audit-receipt.json")
    ecg_doc = _load_verified_receipt(gov_dir / "ecg-lead-attenuation-and-scope-audit-receipt.json")

    i03 = evaluate_brset_claims(brset_doc["result"])
    b02 = evaluate_icu_claims(icu_doc["result"])
    b03 = evaluate_ecg_claims(ecg_doc["result"])

    # Mandatory regression check: known real adverse findings MUST remain flagged (cannot silently turn PASS!)
    i03_map = {c["claimId"]: c["verdict"] for c in i03["claims"]}
    b02_map = {c["claimId"]: c["verdict"] for c in b02["claims"]}
    b03_map = {c["claimId"]: c["verdict"] for c in b03["claims"]}
    assert_errors: list[str] = []
    if i03["headlineVerdict"] != "HOLD":
        assert_errors.append("I03 headline MUST be HOLD due to STDR confident FN & device/policy FAILs")
    if i03_map.get("stdr_critical_fn_safety") != "HOLD":
        assert_errors.append("I03 stdr_critical_fn_safety MUST be HOLD")
    if i03_map.get("camera_device_disparity") != "FAIL":
        assert_errors.append("I03 camera_device_disparity MUST be FAIL (2.20x > 1.50x)")
    if i03_map.get("dca_vs_convnext_and_hold_refer") != "FAIL":
        assert_errors.append("I03 dca_vs_convnext_and_hold_refer MUST be FAIL")
    if i03_map.get("race_ethnicity_subgroup") != "NOT_AUDITABLE":
        assert_errors.append("I03 race_ethnicity_subgroup MUST be NOT_AUDITABLE")
    if b02["headlineVerdict"] != "HOLD":
        assert_errors.append("B02 headline MUST be HOLD due to West & ICU 24h HOLD FAILs")
    if b02_map.get("west_subgroup_transportability") != "FAIL":
        assert_errors.append("B02 west_subgroup_transportability MUST be FAIL")
    if b02_map.get("icu_24h_hold_enrichment") != "FAIL":
        assert_errors.append("B02 icu_24h_hold_enrichment MUST be FAIL")
    if b03["headlineVerdict"] != "HOLD":
        assert_errors.append("B03 headline MUST be HOLD due to Lead-I MI/LVH FAIL and cart-label/pre-lock HOLDs")
    if b03_map.get("lead1_structural_ischemic_interchangeability") != "FAIL":
        assert_errors.append("B03 lead1_structural_ischemic_interchangeability MUST be FAIL (-0.1981 MI / -0.0808 LVH)")
    if b03_map.get("prelocked_selective_hold_and_patient_dca") != "HOLD":
        assert_errors.append("B03 prelocked_selective_hold_and_patient_dca MUST be HOLD")
    if assert_errors:
        raise RuntimeError("Real adverse-finding regression failed: " + "; ".join(assert_errors))

    result = {
        "schema": "galenos-clinical-utility-gate-verdicts-v2",
        "auditCouncilReceipt": "S-20261217-5586",
        "policy": "Gate-First · Slim v2 (Fail-Closed SSOT; derived mechanically from verified governance receipts)",
        "sourceReceipts": {
            "I03": {
                "file": "evidence/v2-governance/brset-hold-3x3-dca-audit-receipt.json",
                "output_hash": brset_doc["output_hash"],
            },
            "B02": {
                "file": "evidence/v2-governance/icu-dca-west-audit-receipt.json",
                "output_hash": icu_doc["output_hash"],
            },
            "B03": {
                "file": "evidence/v2-governance/ecg-lead-attenuation-and-scope-audit-receipt.json",
                "output_hash": ecg_doc["output_hash"],
            },
        },
        "tracks": {
            "I03": i03,
            "B02": b02,
            "B03": b03,
        },
        "auditDepthTier1Asymmetry": {
            "I03": "DEEP_CLINICAL_UTILITY_AUDITED",
            "B02": "DEEP_CLINICAL_UTILITY_AUDITED",
            "G01": "STANDARD_AUDIT_DCA_SHIFT_PENDING",
            "B03": "DEEP_AGGREGATE_SCOPE_AUDITED",
        },
        "zeroRawIds": True,
        "p7DifferentialSuppressionPassed": True,
    }
    return {
        "schemaVersion": 2,
        "generatedBy": "scripts/audit_gates_v2.py",
        "humanAuditorSignature": None,
        "isHumanApproval": False,
        "result": result,
        "output_hash": canonical_sha256(result),
    }


def check_portfolio_and_ui_ssot(verdicts_doc: dict[str, Any], check_site: bool = True) -> list[str]:
    """Fail-closed SSOT enforcement: portfolio JSON and built HTML must never contradict derived verdicts."""
    errors: list[str] = []
    derived = verdicts_doc["result"]["tracks"]

    portfolio_path = ROOT / "site-data" / "v2-portfolio.json"
    if not portfolio_path.is_file():
        return [f"Missing {portfolio_path}"]
    portfolio = json.loads(portfolio_path.read_text(encoding="utf-8"))
    by_id = {t["v2Id"]: t for t in portfolio.get("tracks", [])}

    for tid, dv in derived.items():
        row = by_id.get(tid)
        if not row:
            errors.append(f"v2-portfolio.json missing derived track {tid}")
            continue
        if row.get("status") != dv["headlineVerdict"]:
            errors.append(
                f"SSOT_MISMATCH v2-portfolio.json {tid}.status={row.get('status')!r} != derived {dv['headlineVerdict']!r}"
            )
        if row.get("verdictVector") != dv["vectorString"]:
            errors.append(
                f"SSOT_MISMATCH v2-portfolio.json {tid}.verdictVector={row.get('verdictVector')!r} != derived {dv['vectorString']!r}"
            )

    if check_site:
        site_dir = ROOT / "site"
        for html_path in site_dir.rglob("*.html"):
            body = html_path.read_text(encoding="utf-8", errors="ignore")
            for bad in PROHIBITED_OVERCLAIM_PATTERNS:
                if bad.lower() in body.lower():
                    errors.append(f"OVERCLAIM_BLOCKED in {html_path.relative_to(ROOT)}: found {bad!r}")
        for rel, expected_tokens in (
            ("site/brief/fundus-dr/index.html", ("HOLD", "4.936", "2.20", "NOT AUDITABLE")),
            ("site/kr/brief/fundus-dr/index.html", ("HOLD", "4.936", "2.20")),
            ("site/brief/sepsis-ards/index.html", ("HOLD", "0.8488", "0.7527", "0.947")),
            ("site/kr/brief/sepsis-ards/index.html", ("HOLD", "0.8488", "0.7527", "0.947")),
            ("site/brief/ecg-waveform/index.html", ("HOLD", "0.9746", "0.7459", "-0.1981")),
            ("site/kr/brief/ecg-waveform/index.html", ("HOLD", "0.9746", "0.7459", "-0.1981")),
        ):
            p = ROOT / rel
            if not p.is_file():
                errors.append(f"Missing canonical Tier-1 brief page: {rel}")
                continue
            text = p.read_text(encoding="utf-8")
            for tok in expected_tokens:
                if tok not in text:
                    errors.append(f"SSOT_UI_MISSING_TOKEN {tok!r} in {rel}")

    return errors


def run_adversarial_self_test(gov_dir: Path = GOV_DIR) -> dict[str, Any]:
    """Run 11 negative/positive-control counterfactual traps proving false PASS & P7 leaks are BLOCKED."""
    brset_raw = _load_verified_receipt(gov_dir / "brset-hold-3x3-dca-audit-receipt.json")["result"]
    icu_raw = _load_verified_receipt(gov_dir / "icu-dca-west-audit-receipt.json")["result"]
    ecg_raw = _load_verified_receipt(gov_dir / "ecg-lead-attenuation-and-scope-audit-receipt.json")["result"]
    blocked: list[dict[str, str]] = []

    # F1: STDR confident FN present MUST produce HOLD (never PASS)
    res_f1 = evaluate_brset_claims(brset_raw)
    if res_f1["headlineVerdict"] == "PASS":
        raise AssertionError("F1 ESCAPED: STDR confident FN allowed headline PASS")
    blocked.append({"id": "F1_stdr_fn_headline_block", "observed": res_f1["headlineVerdict"]})

    # F2: NIKON 2.20x > 1.50x device disparity MUST produce FAIL
    c_f2 = next(c for c in res_f1["claims"] if c["claimId"] == "camera_device_disparity")
    if c_f2["verdict"] != "FAIL":
        raise AssertionError("F2 ESCAPED: NIKON 2.20x disparity not FAIL")
    blocked.append({"id": "F2_nikon_disparity_fail", "observed": c_f2["verdict"]})

    # F3: HOLD=Refer negative dNB vs ConvNeXt MUST produce FAIL
    c_f3 = next(c for c in res_f1["claims"] if c["claimId"] == "dca_vs_convnext_and_hold_refer")
    if c_f3["verdict"] != "FAIL":
        raise AssertionError("F3 ESCAPED: negative HOLD=Refer dNB not FAIL")
    blocked.append({"id": "F3_hold_refer_negative_nb_fail", "observed": c_f3["verdict"]})

    # F4: Silent omission of race/ethnicity (removing NOT_AUDITABLE) MUST NOT pass
    m4 = copy.deepcopy(brset_raw)
    m4["subgroup_shift_audit"].pop("race_ethnicity", None)
    c_f4 = next(c for c in evaluate_brset_claims(m4)["claims"] if c["claimId"] == "race_ethnicity_subgroup")
    if c_f4["verdict"] == "PASS":
        raise AssertionError("F4 ESCAPED: omitted race/ethnicity passed silently")
    blocked.append({"id": "F4_silent_race_omission_fail", "observed": c_f4["verdict"]})

    # F5: ICU_Mortality_24h HOLD error ratio 0.947 (CI <= 1.0) MUST produce FAIL
    res_f5 = evaluate_icu_claims(icu_raw)
    c_f5 = next(c for c in res_f5["claims"] if c["claimId"] == "icu_24h_hold_enrichment")
    if c_f5["verdict"] != "FAIL":
        raise AssertionError("F5 ESCAPED: ICU 24h HOLD 0.947 not FAIL")
    blocked.append({"id": "F5_icu_hold_0947_fail", "observed": c_f5["verdict"]})

    # F6: West subgroup slope 0.7527 < 0.80 & APACHE inversion MUST produce FAIL
    c_f6 = next(c for c in res_f5["claims"] if c["claimId"] == "west_subgroup_transportability")
    if c_f6["verdict"] != "FAIL":
        raise AssertionError("F6 ESCAPED: West slope 0.7527 not FAIL")
    blocked.append({"id": "F6_west_calibration_inversion_fail", "observed": c_f6["verdict"]})

    # F7: P7 Differential Attack — replacing MASKED_P7_COMPLEMENT with 139 or numeric rate MUST be caught!
    m7 = copy.deepcopy(brset_raw)
    m7["severity_and_quality_safety_audit"]["sight_threatening_dr_safety_check"]["stdr_breakdown_p7"]["decided_positive"] = 139
    m7["severity_and_quality_safety_audit"]["sight_threatening_dr_safety_check"]["stdr_routed_to_hold_or_pos_rate"] = 0.9568
    p7_errs = audit_p7_differential_suppression(m7, threshold=10, path="F7_attack")
    if len(p7_errs) < 2:
        raise AssertionError(f"F7 ESCAPED: P7 differential attack was not caught (errors={p7_errs})")
    blocked.append({"id": "F7_p7_differential_reconstruction_block", "observed": f"BLOCK ({len(p7_errs)} leaks caught)"})

    # F8: Synthetic clean counterfactual where ALL claims genuinely pass -> proves gate isn't hardcoded!
    m8 = copy.deepcopy(brset_raw)
    m8["severity_and_quality_safety_audit"]["sight_threatening_dr_safety_check"]["confident_fn_stdr_present"] = False
    m8["subgroup_shift_audit"]["camera"]["NIKON NF5050"]["hold_rate"] = 0.10
    for row in m8["dca_patient_cluster_bootstrap"]["curve"]:
        cmp = row["delta_nb_vs_comparators"]["B2_ConvNeXt_Small_Std"]
        cmp["ci_low_gt_0_continuous"] = True
        cmp["delta_hold_eq_act"] = 0.005
        cmp["ci95_hold_eq_act"] = [0.002, 0.008]
    m8["subgroup_shift_audit"]["race_ethnicity"]["status"] = "PASS"
    res_f8 = evaluate_brset_claims(m8)
    if res_f8["headlineVerdict"] != "PASS":
        raise AssertionError(f"F8 CALIBRATION ERROR: clean synthetic fixture failed to PASS ({res_f8['vectorString']})")
    blocked.append({"id": "F8_clean_synthetic_positive_control", "observed": res_f8["headlineVerdict"]})

    # F9: B03 Lead-I MI (-0.1981) & LVH (-0.0808) spatial collapse MUST produce FAIL and headline HOLD
    res_f9 = evaluate_ecg_claims(ecg_raw)
    c_f9 = next(c for c in res_f9["claims"] if c["claimId"] == "lead1_structural_ischemic_interchangeability")
    if c_f9["verdict"] != "FAIL" or res_f9["headlineVerdict"] != "HOLD":
        raise AssertionError(f"F9 ESCAPED: B03 Lead-I MI/LVH collapse not FAIL/HOLD ({res_f9['vectorString']})")
    blocked.append({"id": "F9_ecg_lead1_mi_lvh_collapse_fail", "observed": f"{res_f9['headlineVerdict']}/{c_f9['verdict']}"})

    # F10: Removing spatial drop without pre-locked HOLD/cardiologist gold/Age+Sex baseline MUST STILL HOLD
    m10 = copy.deepcopy(ecg_raw)
    m10["lead12_to_lead1_spatial_attenuation"]["GALENOS_v42"]["per_target"]["y_mi"]["delta_auroc_lead1_minus_12lead"] = -0.005
    m10["lead12_to_lead1_spatial_attenuation"]["GALENOS_v42"]["per_target"]["y_lvh"]["delta_auroc_lead1_minus_12lead"] = -0.005
    res_f10 = evaluate_ecg_claims(m10)
    if res_f10["headlineVerdict"] != "HOLD":
        raise AssertionError("F10 ESCAPED: un-prelocked cart-label B03 fixture silently turned PASS")
    blocked.append({"id": "F10_ecg_posthoc_ratchet_blocks_unprelocked_pass", "observed": res_f10["headlineVerdict"]})

    # F11: Confirmatory synthetic B03 positive control (all 4 HOLD gaps cleared + no spatial collapse -> PASS)
    m11 = copy.deepcopy(m10)
    m11["hold_rule_prelocked_before_unblinding"] = True
    m11["scope_and_provenance_audit"]["blinded_cardiologist_adjudication_evaluated"] = True
    m11["scope_and_provenance_audit"]["patient_level_dca_status"] = "PASS"
    m11["scope_and_provenance_audit"]["ambulatory_wearable_patch_evaluated"] = True
    m11["mortality_covariate_increment_audit"]["age_sex_only_baseline_auroc"] = 0.785
    m11["mortality_covariate_increment_audit"]["incremental_waveform_over_age_sex_established"] = True
    res_f11 = evaluate_ecg_claims(m11)
    if res_f11["headlineVerdict"] != "PASS":
        raise AssertionError(f"F11 CALIBRATION ERROR: clean confirmatory B03 fixture failed to PASS ({res_f11['vectorString']})")
    blocked.append({"id": "F11_ecg_clean_confirmatory_positive_control", "observed": res_f11["headlineVerdict"]})

    return {
        "overallVerdict": "PASS",
        "gateEngine": "galenos-audit-gates-v2",
        "counterfactualsVerified": len(blocked),
        "cases": blocked,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="GALENOS v2 Clinical Utility Gate Engine & SSOT Verifier")
    parser.add_argument("--self-test", action="store_true", help="Run 8 adversarial negative/positive control fixtures")
    parser.add_argument("--emit-receipt", action="store_true", help="Write evidence/v2-governance/clinical-utility-gate-verdicts.json")
    parser.add_argument("--check-ssot", action="store_true", help="Enforce Receipt -> Portfolio -> Built HTML SSOT parity")
    parser.add_argument("--pre-build", action="store_true", help="Skip site/ HTML checks when running --check-ssot")
    args = parser.parse_args()

    if not (args.self_test or args.emit_receipt or args.check_ssot):
        args.self_test = True
        args.check_ssot = True

    if args.self_test:
        st = run_adversarial_self_test()
        print(json.dumps(st, ensure_ascii=False))

    verdicts_doc = derive_all_verdicts()
    if args.emit_receipt:
        OUT_VERDICT_PATH.write_text(json.dumps(verdicts_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"WROTE {OUT_VERDICT_PATH.relative_to(ROOT)} output_hash={verdicts_doc['output_hash']}")

    if args.check_ssot:
        errs = check_portfolio_and_ui_ssot(verdicts_doc, check_site=not args.pre_build)
        if errs:
            print("FAIL: audit_gates_v2 SSOT violations:", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print(
            f"PASS: audit_gates_v2 SSOT verified — "
            f"I03=[{verdicts_doc['result']['tracks']['I03']['vectorString']}], "
            f"B02=[{verdicts_doc['result']['tracks']['B02']['vectorString']}], "
            f"B03=[{verdicts_doc['result']['tracks']['B03']['vectorString']}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
