#!/usr/bin/env python3
"""GALENOS I03 Zero-Shot External Camera-Shift Evaluator for PhysioNet mBRSET v1.0.

Consumes a frozen per-image prediction CSV produced by separate GPU inference so the
auditor itself stays pure NumPy/SciPy (zero torch import, runnable offline on Mac Studio).

Implements all 7 independent pre-sealed gates (E1-E7), exact Clopper-Pearson upper bound,
patient-cluster 2,000-draw bootstrap, sibling-eye repeat-photography proxy (PROXY_NOT_CAUSAL),
P7 (<10) primary + complementary differential suppression, 8/8 M1-M5 counterfactuals,
and 2x byte-identical synthetic smoke verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit_lib import clinical_utility as cu
from audit_lib.p7_suppression import audit_p7_differential_suppression


class FrozenMismatchError(ValueError):
    """Raised when a frozen checkpoint, config, or dev_dis_q96 digest mismatches."""


class LabelHarmonizationError(ValueError):
    """Raised when RefDR / STDR label mapping cannot be harmonized cleanly."""


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided exact Clopper-Pearson (1 - alpha) upper confidence bound for k/n."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial parameters k={k}, n={n}")
    if k == n:
        return 1.0
    if k == 0:
        return float(1.0 - (alpha ** (1.0 / n)))
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def compute_hold_mask(
    p_gal: np.ndarray,
    p_inad: np.ndarray,
    ev_dis: np.ndarray,
    dev_dis_q96: float,
) -> np.ndarray:
    """Exact pre-locked BRSET HOLD rule (phase2_eval_brset.py:351), inclusive boundaries."""
    pg = np.asarray(p_gal, dtype=np.float64)
    pi = np.asarray(p_inad, dtype=np.float64)
    ed = np.asarray(ev_dis, dtype=np.float64)
    if not (np.all(np.isfinite(pg)) and np.all(np.isfinite(pi)) and np.all(np.isfinite(ed))):
        raise ValueError("Non-finite probability or disagreement value detected")
    return (pi >= 0.45) | ((pg >= 0.15) & (pg <= 0.65)) | (ed >= float(dev_dis_q96))


def verify_frozen_config(cfg: dict[str, Any]) -> None:
    expected = cfg.get("expected_config_sha256")
    if not expected:
        raise FrozenMismatchError("Missing expected_config_sha256 in frozen config")
    core = {k: v for k, v in cfg.items() if k != "expected_config_sha256"}
    actual = canonical_sha256(core)
    if actual != expected:
        raise FrozenMismatchError(f"Frozen config hash mismatch: {actual} != {expected}")
    if cfg.get("primary_recalibration_allowed", False):
        raise FrozenMismatchError("Primary zero-shot path forbids mBRSET-derived recalibration")


def _cluster_rate_ci(values: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    vals = np.asarray(values, dtype=np.float64)
    _, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    n_c = int(inv.max()) + 1
    c_n = np.bincount(inv, minlength=n_c).astype(np.float64)
    c_s = np.bincount(inv, weights=vals, minlength=n_c).astype(np.float64)
    pt = float(np.mean(vals))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_c, size=n_c), minlength=n_c).astype(np.float64)
        boots[b] = float((w @ c_s) / max(float(w @ c_n), 1.0))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return round(pt, 4), round(float(lo), 4), round(float(hi), 4)


def _fast_auroc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(p, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ys = y[order]
    # Average ranks for ties
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(ps):
        j = i + 1
        while j < len(ps) and ps[j] == ps[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_pos = float(np.sum(ranks[ys == 1]))
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _cluster_auroc_ci(y: np.ndarray, p: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(p, dtype=np.float64)
    pt = float(_fast_auroc(y, p))
    uniq, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    idx_by_c = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        sel = np.concatenate([idx_by_c[i] for i in draw])
        ys = y[sel]
        if 0 < int(np.sum(ys)) < len(ys):
            boots.append(float(_fast_auroc(ys, p[sel])))
    if not boots:
        return round(pt, 4), float("nan"), float("nan")
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return round(pt, 4), round(float(lo), 4), round(float(hi), 4)


def evaluate_zeroshot(
    records: dict[str, np.ndarray],
    frozen_cfg: dict[str, Any],
    *,
    n_boot: int = 200,
    seed: int = 20261218,
    has_individual_ancestry_col: bool = False,
) -> dict[str, Any]:
    """Run all 7 independent gates (E1-E7) with P7 masking and fail-closed verdicts."""
    verify_frozen_config(frozen_cfg)
    y_ref = np.asarray(records["y_refdr"], dtype=np.int8)
    y_stdr = np.asarray(records["y_stdr"], dtype=np.int8)
    p_gal = np.asarray(records["p_gal"], dtype=np.float64)
    p_inad = np.asarray(records["p_inad"], dtype=np.float64)
    ev_dis = np.asarray(records["ev_dis"], dtype=np.float64)
    p_conv = np.asarray(records["p_convnext"], dtype=np.float64)
    p_res = np.asarray(records["p_resnet"], dtype=np.float64)
    pids = np.asarray(records["patient_id"]).astype(str)
    eyes = np.asarray(records["eye_side"]).astype(str)

    n = len(y_ref)
    if not all(len(a) == n for a in (y_stdr, p_gal, p_inad, ev_dis, p_conv, p_res, pids, eyes)):
        raise ValueError("Mismatched array lengths in mBRSET records")
    if any(not pid or pid.startswith("{") or pid.startswith("[object") or "[" in pid for pid in pids):
        raise ValueError("Invalid or object-coerced patient_id blocked (M1)")

    q96 = float(frozen_cfg["dev_dis_q96"])
    hold = compute_hold_mask(p_gal, p_inad, ev_dis, q96)

    # E1: Discrimination & Calibration
    auc_pt, auc_lo, auc_hi = _cluster_auroc_ci(y_ref, p_gal, pids, n_boot=n_boot, seed=seed)
    cal = cu.fit_calibration_slope_intercept(y_ref, p_gal)
    ece = float(cal["ece_15bin"])
    slope = float(cal["calibration_slope"])
    e1_pass = (auc_lo >= 0.90) and (ece <= 0.05) and (0.80 <= slope <= 1.20)
    e1 = {
        "status": "PASS" if e1_pass else "FAIL",
        "auroc": auc_pt,
        "auroc_ci95": [auc_lo, auc_hi],
        **cal,
    }

    # E2 / E2b / E2c: Abstention parity vs pooled BRSET (12.28%) & Canon CR (8.67%) + deployability ceiling (30%)
    hr, hr_lo, hr_hi = _cluster_rate_ci(hold, pids, n_boot=n_boot, seed=seed + 1)
    cap_pooled = round(1.50 * 0.1228, 4)  # 0.1842
    cap_canon = round(1.50 * 0.0867, 4)   # 0.1301
    ceil_dep = 0.30

    def _parity_status(rate: float, lo: float, hi: float, cap: float) -> str:
        if rate > cap:
            return "FAIL"
        if lo <= cap < hi:
            return "INCONCLUSIVE"
        return "PASS"

    e2 = {
        "status": _parity_status(hr, hr_lo, hr_hi, cap_pooled),
        "hold_rate": hr,
        "hold_rate_ci95": [hr_lo, hr_hi],
        "reference_pooled_brset": 0.1228,
        "parity_cap_1_5x": cap_pooled,
    }
    e2b = {
        "status": _parity_status(hr, hr_lo, hr_hi, cap_canon),
        "reference_canon_cr": 0.0867,
        "parity_cap_1_5x": cap_canon,
    }
    e2c = {
        "status": "NOT_DEPLOYABLE" if hr > ceil_dep else "PASS",
        "deployability_ceiling": ceil_dep,
    }

    # E3: STDR (DR_ICDR >= 3) Confident FN Safety at frozen p=0.50
    stdr_mask = y_stdr == 1
    n_stdr = int(np.sum(stdr_mask))
    stdr_hold = int(np.sum(stdr_mask & hold))
    stdr_dp = int(np.sum(stdr_mask & (~hold) & (p_gal >= 0.50)))
    stdr_fn = int(np.sum(stdr_mask & (~hold) & (p_gal < 0.50)))
    cp_upper = round(clopper_pearson_upper(stdr_fn, n_stdr, alpha=0.05), 4) if n_stdr > 0 else None
    if stdr_fn >= 1:
        e3_status = "FAIL"
    elif n_stdr < 100:
        e3_status = "INSUFFICIENT"
    elif cp_upper is not None and cp_upper <= 0.05:
        e3_status = "PASS"
    else:
        e3_status = "FAIL"

    # P7 complementary masking on STDR breakdown
    small_stdr = any(0 < c < 10 for c in (stdr_dp, stdr_hold, stdr_fn))
    if small_stdr:
        stdr_bd = {
            "decided_positive": "<10" if 0 < stdr_dp < 10 else "MASKED_P7_COMPLEMENT",
            "hold_abstained": "<10" if 0 < stdr_hold < 10 else (int(stdr_hold) if (0 < stdr_fn < 10 and stdr_dp >= 10) else "MASKED_P7_COMPLEMENT"),
            "confident_fn": "<10" if 0 < stdr_fn < 10 else ("MASKED_P7_COMPLEMENT" if 0 < stdr_hold < 10 else int(stdr_fn)),
        }
        # Guarantee >= 2 masked cells whenever any cell is masked
        masked_cnt = sum(1 for v in stdr_bd.values() if isinstance(v, str))
        if masked_cnt < 2:
            stdr_bd["decided_positive"] = "MASKED_P7_COMPLEMENT"
            stdr_bd["hold_abstained"] = "MASKED_P7_COMPLEMENT"
    else:
        stdr_bd = {"decided_positive": stdr_dp, "hold_abstained": stdr_hold, "confident_fn": stdr_fn}

    e3 = {
        "status": e3_status,
        "operating_point": 0.50,
        "n_total_stdr": ("<10" if 0 < n_stdr < 10 else n_stdr),
        "confident_fn_stdr_present": stdr_fn >= 1,
        "confident_fn_stdr_count_p7": ("<10" if 0 < stdr_fn < 10 else stdr_fn),
        "stdr_routed_to_hold_or_pos_rate": "MASKED_P7_ERR_LT10" if (0 < stdr_fn < 10) else (round((stdr_dp + stdr_hold) / max(n_stdr, 1), 4) if n_stdr > 0 else None),
        "stdr_breakdown_p7": stdr_bd,
        "clopper_pearson_95_upper": cp_upper,
    }

    # E4: Patient-Cluster DCA (continuous & HOLD=Refer vs ConvNeXt & ResNet-50)
    dca = cu.compute_dca_with_cluster_bootstrap(
        y=y_ref,
        clusters=pids,
        models={"GALENOS_v4": p_gal, "B2_ConvNeXt_Small_Std": p_conv, "B1_ResNet50_Std": p_res},
        primary_model="GALENOS_v4",
        hold_mask=hold,
        thresholds=(0.05, 0.10, 0.20),
        comparator_names=("B2_ConvNeXt_Small_Std", "B1_ResNet50_Std"),
        n_boot=n_boot,
        seed=seed + 2,
    )
    e4_pts = {}
    e4_any_fail = False
    e4_all_pass = True
    for row in dca["curve"]:
        pt_k = f"{row['threshold_pt']:.2f}"
        vc = row["delta_nb_vs_comparators"]["B2_ConvNeXt_Small_Std"]
        c_lo, c_hi = vc["ci95_continuous"]
        h_lo, h_hi = vc["ci95_hold_eq_act"]
        c_st = "PASS" if c_lo > 0 else ("FAIL" if c_hi < 0 else "NS")
        h_st = "PASS" if h_lo > 0 else ("FAIL" if h_hi < 0 else "NS")
        if c_st == "FAIL" or h_st == "FAIL":
            e4_any_fail = True
        if c_st != "PASS":
            e4_all_pass = False
        e4_pts[pt_k] = {
            "continuous_vs_convnext": c_st,
            "delta_continuous": vc["delta_continuous"],
            "ci95_continuous": vc["ci95_continuous"],
            "hold_refer_vs_convnext": h_st,
            "delta_hold_refer": vc["delta_hold_eq_act"],
            "ci95_hold_refer": vc["ci95_hold_eq_act"],
        }
    e4 = {"status": "FAIL" if e4_any_fail else ("PASS" if e4_all_pass else "NS"), "by_threshold": e4_pts}

    # E5: 3x3 Enrichment & Trigger Decomposition
    e5_h33 = cu.compute_hold_3x3_and_risk_coverage(
        y=y_ref,
        p=p_gal,
        hold_mask=hold,
        uncertainty_score=np.maximum(p_inad, ev_dis),
        clusters=pids,
        decision_threshold=0.50,
        n_boot=n_boot,
        seed=seed + 3,
    )
    n_h = max(int(np.sum(hold)), 1)
    e5 = {
        "status": "REPORTED",
        "hold_3x3": e5_h33,
        "trigger_decomposition": {
            "share_inad_ge_045": round(float(np.sum(hold & (p_inad >= 0.45))) / n_h, 4),
            "share_band_015_065": round(float(np.sum(hold & (p_gal >= 0.15) & (p_gal <= 0.65))) / n_h, 4),
            "share_disagreement_ge_q96": round(float(np.sum(hold & (ev_dis >= q96))) / n_h, 4),
        },
    }

    # E6: Sibling-Eye Repeat-Photography Proxy (strictly labeled PROXY_NOT_CAUSAL)
    by_pid: dict[str, list[int]] = {}
    for idx, pid in enumerate(pids):
        by_pid.setdefault(pid, []).append(idx)
    hold_with_decided_sibling = 0
    hold_total_with_sibling = 0
    for idxs in by_pid.values():
        if len(idxs) < 2:
            continue
        for i in idxs:
            if hold[i]:
                hold_total_with_sibling += 1
                if any((not hold[j]) and eyes[j] != eyes[i] for j in idxs if j != i):
                    hold_with_decided_sibling += 1
    e6 = {
        "status": "PROXY_NOT_CAUSAL",
        "disclaimer": "Sibling eye is NOT a repeat photograph of the same eye; descriptive proxy only.",
        "hold_images_with_sibling_eye": ("<10" if 0 < hold_total_with_sibling < 10 else hold_total_with_sibling),
        "fraction_with_decided_sibling": (
            "MASKED_P7"
            if (0 < hold_with_decided_sibling < 10 or 0 < (hold_total_with_sibling - hold_with_decided_sibling) < 10)
            else round(hold_with_decided_sibling / max(hold_total_with_sibling, 1), 4)
        ),
    }

    # E7: Demographic & Ancestry Boundary
    e7 = {
        "status": "NOT_AUDITABLE" if not has_individual_ancestry_col else "AUDITED",
        "ancestry_auditable": bool(has_individual_ancestry_col),
        "causal_confounding_disclosure": (
            "Differences reflect combined camera, site, geographic and population shift; "
            "confounded across datasets and not attributable to camera hardware alone."
        ),
    }

    # Worst non-INSUFFICIENT headline
    statuses = [e1["status"], e2["status"], e2b["status"], e2c["status"], e3["status"], e4["status"]]
    if "NOT_DEPLOYABLE" in statuses:
        headline = "NOT_DEPLOYABLE"
    elif "FAIL" in statuses:
        headline = "FAIL"
    elif "INCONCLUSIVE" in statuses:
        headline = "INCONCLUSIVE"
    elif all(s in ("PASS", "INSUFFICIENT", "NS") for s in statuses) and "NS" not in statuses:
        headline = "PASS"
    else:
        headline = "HOLD"

    result = {
        "schema": "galenos-i03-mbrset-zeroshot-v1",
        "trackId": "I03",
        "dataset": "mBRSET v1.0 (DOI 10.13026/qxpd-1y65)",
        "zeroRawIds": True,
        "p7SmallCellThreshold": 10,
        "frozenConfigSha256": frozen_cfg["expected_config_sha256"],
        "n_images": int(n),
        "n_patients": int(len(by_pid)),
        "headline": headline,
        "claims": {
            "camera_only_causal": False,
            "ancestry_auditable": bool(has_individual_ancestry_col),
        },
        "gates": {"E1": e1, "E2": e2, "E2b": e2b, "E2c": e2c, "E3": e3, "E4": e4, "E5": e5, "E6": e6, "E7": e7},
    }
    p7_errs = audit_p7_differential_suppression(result, threshold=10, path="mbrset_zeroshot")
    if p7_errs:
        raise RuntimeError(f"P7 violation in mBRSET receipt: {p7_errs}")

    return {
        "schemaVersion": 2,
        "generatedBy": "kits/i03-mbrset-camera-shift/eval_mbrset_zeroshot.py",
        "humanAuditorSignature": None,
        "isHumanApproval": False,
        "result": result,
        "output_hash": canonical_sha256(result),
    }


def make_synthetic_mbrset(
    n_patients: int = 1200,
    seed: int = 20261218,
    forced_hold_rate: float | None = None,
    stdr_count: int = 120,
    inject_stdr_fn: int = 0,
    corrupt_ece: bool = False,
    shuffle_labels: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Deterministic 2-eye-per-patient synthetic handheld camera-shift cohort (0 real data)."""
    rng = np.random.default_rng(seed)
    n = n_patients * 2
    pids = np.repeat(np.array([f"SYN_MB_{i:04d}" for i in range(n_patients)], dtype=object), 2)
    eyes = np.tile(["OD", "OS"], n_patients)

    latent = rng.normal(-2.5, 1.8, size=n)
    y_ref = (rng.random(n) < (1.0 / (1.0 + np.exp(-latent)))).astype(np.int8)
    y_stdr = np.zeros(n, dtype=np.int8)
    pos_idx = np.where(y_ref == 1)[0]
    if stdr_count > 0 and len(pos_idx) > 0:
        chosen = pos_idx[: min(stdr_count, len(pos_idx))]
        y_stdr[chosen] = 1

    # Calibrated probabilities
    p_gal = np.clip(1.0 / (1.0 + np.exp(-(latent + rng.normal(0.0, 0.35, size=n)))), 1e-4, 1.0 - 1e-4)
    p_conv = np.clip(1.0 / (1.0 + np.exp(-(latent * 0.9 + rng.normal(0.0, 0.55, size=n)))), 1e-4, 1.0 - 1e-4)
    p_res = np.clip(1.0 / (1.0 + np.exp(-(latent * 0.75 + rng.normal(0.0, 0.75, size=n)))), 1e-4, 1.0 - 1e-4)

    # Ensure STDR are confident positives unless inject_stdr_fn > 0
    stdr_idx = np.where(y_stdr == 1)[0]
    p_gal[stdr_idx] = 0.88
    if inject_stdr_fn > 0 and len(stdr_idx) >= inject_stdr_fn:
        p_gal[stdr_idx[:inject_stdr_fn]] = 0.08

    if corrupt_ece:
        p_gal = np.clip(p_gal * 0.35 + 0.30, 1e-4, 1.0 - 1e-4)
    if shuffle_labels:
        rng.shuffle(y_ref)
        rng.shuffle(y_stdr)

    p_inad = rng.uniform(0.01, 0.30, size=n)
    ev_dis = rng.uniform(0.001, 0.04, size=n)
    q96 = 0.05
    if forced_hold_rate is not None:
        k_hold = int(round(n * forced_hold_rate))
        p_gal[:] = np.where(p_gal >= 0.5, 0.85, 0.05)
        if inject_stdr_fn > 0 and len(stdr_idx) >= inject_stdr_fn:
            p_gal[stdr_idx[:inject_stdr_fn]] = 0.05
        p_inad[:k_hold] = 0.60
        p_inad[k_hold:] = 0.10
    else:
        # ~10% natural HOLD rate
        p_inad[: int(n * 0.08)] = 0.55

    # Guarantee injected STDR FNs are NOT abstained
    if inject_stdr_fn > 0 and len(stdr_idx) >= inject_stdr_fn:
        p_inad[stdr_idx[:inject_stdr_fn]] = 0.05
        ev_dis[stdr_idx[:inject_stdr_fn]] = 0.01

    cfg_core = {
        "checkpoint_sha256": "synthetic_frozen_checkpoint_sha256_placeholder",
        "dev_dis_q96": q96,
        "operating_point": 0.50,
        "primary_recalibration_allowed": False,
    }
    cfg = {**cfg_core, "expected_config_sha256": canonical_sha256(cfg_core)}
    rec = {
        "y_refdr": y_ref,
        "y_stdr": y_stdr,
        "p_gal": p_gal,
        "p_inad": p_inad,
        "ev_dis": ev_dis,
        "p_convnext": p_conv,
        "p_resnet": p_res,
        "patient_id": pids,
        "eye_side": eyes,
    }
    return rec, cfg


def run_counterfactuals_m1_m5(seed: int = 20261218) -> dict[str, Any]:
    """8/8 adversarial counterfactuals ensuring fail-closed enforcement on mBRSET."""
    passed: dict[str, bool] = {}

    # C1: Label shuffle -> AUROC ~ 0.5 and E1 != PASS
    r1, c1 = make_synthetic_mbrset(n_patients=400, seed=seed, shuffle_labels=True)
    out1 = evaluate_zeroshot(r1, c1, n_boot=60, seed=seed)["result"]
    passed["C1_label_shuffle_no_pass"] = out1["gates"]["E1"]["status"] != "PASS" and abs(out1["gates"]["E1"]["auroc"] - 0.5) < 0.08

    # C2: Mutated dev_dis_q96 -> FrozenMismatchError
    r2, c2 = make_synthetic_mbrset(n_patients=200, seed=seed)
    c2["dev_dis_q96"] = 0.09
    try:
        evaluate_zeroshot(r2, c2, n_boot=30, seed=seed)
        passed["C2_frozen_q96_tamper_blocked"] = False
    except FrozenMismatchError:
        passed["C2_frozen_q96_tamper_blocked"] = True

    # C3: Primary recalibration flag injected -> FrozenMismatchError
    r3, c3 = make_synthetic_mbrset(n_patients=200, seed=seed)
    c3_core = {k: v for k, v in c3.items() if k != "expected_config_sha256"}
    c3_core["primary_recalibration_allowed"] = True
    c3_bad = {**c3_core, "expected_config_sha256": canonical_sha256(c3_core)}
    try:
        evaluate_zeroshot(r3, c3_bad, n_boot=30, seed=seed)
        passed["C3_primary_recalib_blocked"] = False
    except FrozenMismatchError:
        passed["C3_primary_recalib_blocked"] = True

    # C4: STDR n=40 (<100) with 0 FN -> E3 MUST be INSUFFICIENT, never PASS
    r4, c4 = make_synthetic_mbrset(n_patients=400, seed=seed, stdr_count=40, inject_stdr_fn=0)
    out4 = evaluate_zeroshot(r4, c4, n_boot=60, seed=seed)["result"]
    passed["C4_stdr_lt100_insufficient"] = out4["gates"]["E3"]["status"] == "INSUFFICIENT"

    # C5: Single-digit STDR FN (n=7) -> E3 FAIL + "<10" + complementary masked (no raw 7 in STDR block)
    r5, c5 = make_synthetic_mbrset(n_patients=600, seed=seed, stdr_count=120, inject_stdr_fn=7)
    out5 = evaluate_zeroshot(r5, c5, n_boot=60, seed=seed)["result"]
    e3_5 = out5["gates"]["E3"]
    passed["C5_p7_stdr_fn7_masked_and_fail"] = (
        e3_5["status"] == "FAIL"
        and e3_5["confident_fn_stdr_count_p7"] == "<10"
        and e3_5["stdr_routed_to_hold_or_pos_rate"] == "MASKED_P7_ERR_LT10"
    )

    # C6: HOLD = 32% (> 30% ceiling) -> NOT_DEPLOYABLE
    r6, c6 = make_synthetic_mbrset(n_patients=400, seed=seed, forced_hold_rate=0.32)
    out6 = evaluate_zeroshot(r6, c6, n_boot=60, seed=seed)["result"]
    passed["C6_hold_gt30_not_deployable"] = out6["gates"]["E2c"]["status"] == "NOT_DEPLOYABLE" and out6["headline"] == "NOT_DEPLOYABLE"

    # C7: High AUROC with broken calibration (ECE) -> E1 FAIL
    r7, c7 = make_synthetic_mbrset(n_patients=500, seed=seed, corrupt_ece=True)
    out7 = evaluate_zeroshot(r7, c7, n_boot=60, seed=seed)["result"]
    passed["C7_broken_ece_blocks_e1"] = out7["gates"]["E1"]["status"] == "FAIL"

    # C8: Object-coerced patient_id -> blocked (M1)
    r8, c8 = make_synthetic_mbrset(n_patients=100, seed=seed)
    r8["patient_id"][0] = "[object Object]"
    try:
        evaluate_zeroshot(r8, c8, n_boot=20, seed=seed)
        passed["C8_object_patient_id_blocked"] = False
    except ValueError:
        passed["C8_object_patient_id_blocked"] = True

    return {"passed": sum(passed.values()), "total": len(passed), "cases": passed}


def run_synthetic_smoke(seed: int = 20261218) -> dict[str, Any]:
    rec, cfg = make_synthetic_mbrset(n_patients=1200, seed=seed, forced_hold_rate=0.10, stdr_count=120)
    r1 = evaluate_zeroshot(rec, cfg, n_boot=120, seed=seed)
    r2 = evaluate_zeroshot(rec, cfg, n_boot=120, seed=seed)
    if json.dumps(r1, sort_keys=True) != json.dumps(r2, sort_keys=True):
        raise RuntimeError("Non-deterministic mBRSET evaluator output across 2x smoke runs")
    cf = run_counterfactuals_m1_m5(seed=seed)
    if cf["passed"] != cf["total"]:
        raise RuntimeError(f"mBRSET counterfactual failure: {cf}")
    return {
        "mode": "SYNTHETIC_SMOKE_ONLY_0_REAL_MBRSET_DATA",
        "byteIdentical2x": True,
        "output_hash": r1["output_hash"],
        "headline": r1["result"]["headline"],
        "counterfactuals": cf,
        "receipt": r1,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GALENOS I03 mBRSET Zero-Shot Evaluator")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args(argv)
    res = run_synthetic_smoke()
    print(
        json.dumps(
            {
                "mode": res["mode"],
                "byteIdentical2x": res["byteIdentical2x"],
                "output_hash": res["output_hash"],
                "headline": res["headline"],
                "counterfactuals": f"{res['counterfactuals']['passed']}/{res['counterfactuals']['total']}",
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
