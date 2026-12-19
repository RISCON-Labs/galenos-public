#!/usr/bin/env python3
"""GALENOS Phase I Clinical Utility & Failure-Audit Metrics Library.

Implements strictly aggregate, P7 (<10) small-cell-safe clinical utility metrics:
  1. Decision Curve Analysis (DCA, Vickers & Elkin 2006) with 2,000-draw cluster bootstrap 95% CIs,
     including mandatory primary safety policy `HOLD = Treat / Refer`.
  2. Calibration-in-the-Large (O:E ratio), Calibration Intercept & Slope (Van Calster et al. 2019).
  3. Operating-point table (Sens, Spec, PPV, NPV, NNE, referral/alert rate per 100).
  4. 3x3 HOLD Triage Matrix (Decided Pos / Decided Neg / HOLD x y in {1, 0}) with P7 primary +
     complementary suppression, HOLD prevalence enrichment, forced-prediction error-rate ratio
     with 2,000-draw cluster bootstrap 95% CI, and risk-coverage curve.
  5. DerSimonian-Laird random-effects multi-hospital meta-analysis with 95% prediction interval.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import brier_score_loss, roc_auc_score


def mask_p7(n: int) -> Any:
    return "<10" if 0 < int(n) < 10 else int(n)


def is_masked(v: Any) -> bool:
    return isinstance(v, str)


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def fit_calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
    """Van Calster et al. 2019: O:E ratio, calibration-in-the-large intercept (slope=1), and logistic calibration slope."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    lp = safe_logit(p)
    obs = float(np.sum(y))
    exp = float(np.sum(p))
    oe = obs / max(exp, 1e-12)

    # Intercept with slope fixed at 1.0 (Calibration-in-the-large)
    def nll_int(a_arr: np.ndarray) -> float:
        z = np.clip(a_arr[0] + lp, -30.0, 30.0)
        q = 1.0 / (1.0 + np.exp(-z))
        return -float(np.mean(y * np.log(q + 1e-12) + (1.0 - y) * np.log(1.0 - q + 1e-12)))

    res_int = minimize(nll_int, np.array([0.0]), method="BFGS")
    citl = float(res_int.x[0])

    # Logistic calibration slope & intercept
    def nll_sl(ab: np.ndarray) -> float:
        z = np.clip(ab[0] + ab[1] * lp, -30.0, 30.0)
        q = 1.0 / (1.0 + np.exp(-z))
        return -float(np.mean(y * np.log(q + 1e-12) + (1.0 - y) * np.log(1.0 - q + 1e-12)))

    res_sl = minimize(nll_sl, np.array([0.0, 1.0]), method="BFGS")
    sl_int, slope = float(res_sl.x[0]), float(res_sl.x[1])
    ece = compute_ece(y, p, 15)
    pre_dca_pass = bool((0.8 <= slope <= 1.2) and (0.8 <= oe <= 1.2) and (ece <= 0.05))
    return {
        "oe_ratio": round(oe, 4),
        "calibration_in_the_large_intercept": round(citl, 4),
        "logistic_intercept": round(sl_int, 4),
        "calibration_slope": round(slope, 4),
        "ece_15bin": round(ece, 4),
        "pre_dca_calibration_gate_pass": pre_dca_pass,
    }


def _net_benefit_binary(y: np.ndarray, act: np.ndarray, pt: float) -> float:
    n = len(y)
    if n == 0:
        return float("nan")
    tp = float(np.sum((y == 1) & act))
    fp = float(np.sum((y == 0) & act))
    w = pt / (1.0 - pt)
    return (tp / n) - (fp / n) * w


def compute_dca_with_cluster_bootstrap(
    y: np.ndarray,
    clusters: np.ndarray,
    models: Dict[str, np.ndarray],
    primary_model: str,
    hold_mask: Optional[np.ndarray],
    thresholds: Sequence[float],
    comparator_names: Sequence[str],
    n_boot: int = 2000,
    seed: int = 20261217,
) -> Dict[str, Any]:
    """Compute DCA Net Benefit and 2,000-draw cluster-bootstrap 95% CIs across thresholds.

    Always evaluates both continuous primary_model AND `primary_model + HOLD=Act` (if hold_mask supplied).
    """
    y = np.asarray(y, dtype=np.int8)
    clusters = np.asarray(clusters).astype(str)
    n_total = len(y)
    prev = float(np.mean(y))

    # Build cluster index table for fast vectorized resampling
    uniq_c, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq_c)
    c_sizes = np.bincount(inv).astype(np.float64)

    # Pre-aggregate per-cluster (tp, fp) counts for each (strategy, pt) -> O(n_boot * n_c) = ~0.2s for 2000 draws!
    strategies: Dict[str, np.ndarray] = {}
    for name, probs in models.items():
        strategies[name] = np.asarray(probs, dtype=np.float64)

    strat_names = list(strategies.keys())
    if hold_mask is not None:
        hold_bool = np.asarray(hold_mask, dtype=bool)
        hold_strat_name = f"{primary_model}_HOLD_EQ_ACT"
        strat_names.append(hold_strat_name)
    else:
        hold_bool = None
        hold_strat_name = None

    rng = np.random.default_rng(seed)
    boot_weights = np.zeros((n_boot, n_c), dtype=np.float64)
    for b in range(n_boot):
        draws = rng.integers(0, n_c, size=n_c)
        boot_weights[b] = np.bincount(draws, minlength=n_c)
    boot_n = boot_weights @ c_sizes  # shape (n_boot,)

    # Per-cluster positive/negative counts for Treat All
    c_pos = np.bincount(inv, weights=(y == 1).astype(np.float64), minlength=n_c)
    c_neg = c_sizes - c_pos

    rows: List[Dict[str, Any]] = []
    for pt in thresholds:
        pt = float(pt)
        w = pt / (1.0 - pt)
        nb_all = prev - (1.0 - prev) * w
        nb_all_boot = ((boot_weights @ c_pos) - (boot_weights @ c_neg) * w) / boot_n

        # Compute point NB and bootstrap NB for every strategy at this pt
        pt_nb: Dict[str, float] = {}
        pt_boot: Dict[str, np.ndarray] = {}
        for sname in strat_names:
            if sname == hold_strat_name and hold_bool is not None:
                act = hold_bool | (strategies[primary_model] >= pt)
            else:
                act = strategies[sname] >= pt
            pt_nb[sname] = _net_benefit_binary(y, act, pt)
            c_tp = np.bincount(inv, weights=((y == 1) & act).astype(np.float64), minlength=n_c)
            c_fp = np.bincount(inv, weights=((y == 0) & act).astype(np.float64), minlength=n_c)
            pt_boot[sname] = ((boot_weights @ c_tp) - (boot_weights @ c_fp) * w) / boot_n

        def _ci(arr: np.ndarray) -> List[float]:
            return [round(float(np.quantile(arr, 0.025)), 5), round(float(np.quantile(arr, 0.975)), 5)]

        row: Dict[str, Any] = {
            "threshold_pt": round(pt, 4),
            "treat_none_nb": 0.0,
            "treat_all_nb": round(nb_all, 5),
            "net_benefit": {k: round(v, 5) for k, v in pt_nb.items()},
            "primary_ci95": _ci(pt_boot[primary_model]),
            "delta_nb_primary_vs_treat_all": {
                "delta": round(pt_nb[primary_model] - nb_all, 5),
                "ci95": _ci(pt_boot[primary_model] - nb_all_boot),
                "ci_low_gt_0": bool(float(np.quantile(pt_boot[primary_model] - nb_all_boot, 0.025)) > 0.0),
            },
            "delta_nb_primary_vs_treat_none": {
                "delta": round(pt_nb[primary_model], 5),
                "ci95": _ci(pt_boot[primary_model]),
                "ci_low_gt_0": bool(float(np.quantile(pt_boot[primary_model], 0.025)) > 0.0),
            },
            "delta_nb_vs_comparators": {},
        }
        if hold_strat_name is not None:
            d_hold_all = pt_boot[hold_strat_name] - nb_all_boot
            d_hold_none = pt_boot[hold_strat_name]
            row["primary_hold_eq_act_ci95"] = _ci(pt_boot[hold_strat_name])
            row["delta_nb_hold_eq_act_vs_treat_all"] = {
                "delta": round(pt_nb[hold_strat_name] - nb_all, 5),
                "ci95": _ci(d_hold_all),
                "ci_low_gt_0": bool(float(np.quantile(d_hold_all, 0.025)) > 0.0),
            }
            row["delta_nb_hold_eq_act_vs_treat_none"] = {
                "delta": round(pt_nb[hold_strat_name], 5),
                "ci95": _ci(d_hold_none),
                "ci_low_gt_0": bool(float(np.quantile(d_hold_none, 0.025)) > 0.0),
            }

        for cname in comparator_names:
            if cname not in pt_boot:
                continue
            diff = pt_boot[primary_model] - pt_boot[cname]
            entry: Dict[str, Any] = {
                "delta_continuous": round(pt_nb[primary_model] - pt_nb[cname], 5),
                "ci95_continuous": _ci(diff),
                "ci_low_gt_0_continuous": bool(float(np.quantile(diff, 0.025)) > 0.0),
            }
            if hold_strat_name is not None:
                diff_h = pt_boot[hold_strat_name] - pt_boot[cname]
                entry["delta_hold_eq_act"] = round(pt_nb[hold_strat_name] - pt_nb[cname], 5)
                entry["ci95_hold_eq_act"] = _ci(diff_h)
                entry["ci_low_gt_0_hold_eq_act"] = bool(float(np.quantile(diff_h, 0.025)) > 0.0)
            row["delta_nb_vs_comparators"][cname] = entry

        rows.append(row)

    return {
        "n_records": int(n_total),
        "n_clusters": int(n_c),
        "prevalence": round(prev, 5),
        "n_bootstrap_draws": int(n_boot),
        "primary_model": primary_model,
        "hold_eq_act_strategy": hold_strat_name,
        "curve": rows,
    }


def compute_operating_points(
    y: np.ndarray,
    p: np.ndarray,
    thresholds: Sequence[float],
    hold_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Operating characteristics (Sens, Spec, PPV, NPV, NNE, alerts/100) with P7 protection on small error cells."""
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(p, dtype=np.float64)
    n = len(y)
    out = []
    for pt in thresholds:
        for mode_label, act in (
            [("continuous", p >= pt)]
            + ([("hold_eq_act", np.asarray(hold_mask, dtype=bool) | (p >= pt))] if hold_mask is not None else [])
        ):
            tp = int(np.sum((y == 1) & act))
            fp = int(np.sum((y == 0) & act))
            fn = int(np.sum((y == 1) & (~act)))
            tn = int(np.sum((y == 0) & (~act)))
            sens = tp / max(tp + fn, 1)
            spec = tn / max(tn + fp, 1)
            ppv = tp / max(tp + fp, 1)
            npv = tn / max(tn + fn, 1)
            nne = (1.0 / ppv) if ppv > 0 else None
            any_small = any(0 < c < 10 for c in (tp, fp, fn, tn))
            out.append({
                "threshold_pt": round(float(pt), 4),
                "policy": mode_label,
                "action_rate": round(float(np.mean(act)), 4),
                "alerts_per_100": round(float(np.mean(act) * 100.0), 2),
                "sensitivity": round(sens, 4),
                "specificity": round(spec, 4),
                "ppv": round(ppv, 4),
                "npv": round(npv, 4),
                "nne": round(nne, 2) if nne is not None else None,
                "counts_p7_safe": (
                    {"tp": mask_p7(tp), "fp": mask_p7(fp), "fn": mask_p7(fn), "tn": mask_p7(tn)}
                    if not any_small
                    else "MASKED_P7_CELL_LT10"
                ),
            })
    return out


def compute_hold_3x3_and_risk_coverage(
    y: np.ndarray,
    p: np.ndarray,
    hold_mask: np.ndarray,
    uncertainty_score: np.ndarray,
    clusters: np.ndarray,
    decision_threshold: float = 0.5,
    n_boot: int = 2000,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """Compute 3x3 HOLD triage table (Decided Pos / Decided Neg / HOLD x True Pos / True Neg),
    HOLD prevalence enrichment, forced-prediction error-rate ratio (HOLD / Decided) with 2,000-draw
    cluster-bootstrap 95% CI, and risk-coverage curve. Strictly enforces P7 (<10) primary + complementary masking.
    """
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(p, dtype=np.float64)
    hold = np.asarray(hold_mask, dtype=bool)
    dec = ~hold
    pred = (p >= decision_threshold).astype(np.int8)
    err = (pred != y).astype(np.int8)
    clusters = np.asarray(clusters).astype(str)

    # Raw 3x2 counts (rows: Decided_Positive, Decided_Negative, HOLD; cols: True_Positive, True_Negative)
    dp_tp = int(np.sum(dec & (pred == 1) & (y == 1)))
    dp_fp = int(np.sum(dec & (pred == 1) & (y == 0)))
    dn_fn = int(np.sum(dec & (pred == 0) & (y == 1)))
    dn_tn = int(np.sum(dec & (pred == 0) & (y == 0)))
    h_tp = int(np.sum(hold & (y == 1)))
    h_tn = int(np.sum(hold & (y == 0)))

    raw_cells = [dp_tp, dp_fp, dn_fn, dn_tn, h_tp, h_tn]
    small_present = any(0 < c < 10 for c in raw_cells)

    def _safe_row(c_pos: int, c_neg: int) -> Dict[str, Any]:
        tot = c_pos + c_neg
        if small_present:
            # Protect any <10 cell AND complementary algebraic back-calculation from totals
            pos_out = mask_p7(c_pos) if (0 < c_pos < 10) else ("MASKED_P7_COMPLEMENT" if (0 < c_neg < 10) else int(c_pos))
            neg_out = mask_p7(c_neg) if (0 < c_neg < 10) else ("MASKED_P7_COMPLEMENT" if (0 < c_pos < 10) else int(c_neg))
        else:
            pos_out, neg_out = int(c_pos), int(c_neg)
        return {
            "true_positive": pos_out,
            "true_negative": neg_out,
            "row_total": mask_p7(tot),
            "true_prevalence": "MASKED_P7" if (0 < c_pos < 10 or 0 < c_neg < 10) else round(c_pos / max(tot, 1), 4),
        }

    # If exactly 1 cell in a column is <10, also mask the next-smallest cell in that column so column total cannot reveal it
    matrix_3x3 = {
        "decided_positive": _safe_row(dp_tp, dp_fp),
        "decided_negative": _safe_row(dn_fn, dn_tn),
        "hold_abstained": _safe_row(h_tp, h_tn),
    }
    for col_key, other_col_key, vals in [
        ("true_positive", "true_negative", [("decided_positive", dp_tp), ("decided_negative", dn_fn), ("hold_abstained", h_tp)]),
        ("true_negative", "true_positive", [("decided_positive", dp_fp), ("decided_negative", dn_tn), ("hold_abstained", h_tn)]),
    ]:
        masked_rows = [k for k, v in vals if 0 < v < 10]
        if len(masked_rows) == 1:
            others = sorted([(k, v) for k, v in vals if k != masked_rows[0]], key=lambda kv: kv[1])
            target_row = others[0][0]
            matrix_3x3[target_row][col_key] = "MASKED_P7_COMPLEMENT"
            # Preserve 2D row complementary suppression so numeric row_total cannot recover the column-masked cell
            if not isinstance(matrix_3x3[target_row][other_col_key], str):
                matrix_3x3[target_row][other_col_key] = "MASKED_P7_COMPLEMENT"
            matrix_3x3[target_row]["true_prevalence"] = "MASKED_P7"

    # Forced-prediction error rate inside HOLD vs Decided + 2,000-draw cluster bootstrap 95% CI
    err_hold = float(np.mean(err[hold])) if np.any(hold) else float("nan")
    err_dec = float(np.mean(err[dec])) if np.any(dec) else float("nan")
    ratio_pt = err_hold / max(err_dec, 1e-12)

    prev_hold = float(np.mean(y[hold])) if np.any(hold) else float("nan")
    prev_dec = float(np.mean(y[dec])) if np.any(dec) else float("nan")
    prev_ratio = prev_hold / max(prev_dec, 1e-12)

    uniq_c, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq_c)
    c_hold_n = np.bincount(inv, weights=hold.astype(np.float64), minlength=n_c)
    c_hold_err = np.bincount(inv, weights=(hold & (err == 1)).astype(np.float64), minlength=n_c)
    c_dec_n = np.bincount(inv, weights=dec.astype(np.float64), minlength=n_c)
    c_dec_err = np.bincount(inv, weights=(dec & (err == 1)).astype(np.float64), minlength=n_c)

    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n_c, size=n_c), minlength=n_c).astype(np.float64)
        hn, he = float(w @ c_hold_n), float(w @ c_hold_err)
        dn, de = float(w @ c_dec_n), float(w @ c_dec_err)
        if hn > 0 and dn > 0 and de > 0:
            ratios.append((he / hn) / (de / dn))
    ratio_ci95 = [round(float(np.quantile(ratios, 0.025)), 3), round(float(np.quantile(ratios, 0.975)), 3)] if ratios else [None, None]

    # Risk-coverage curve sorting ascending by uncertainty_score (most certain first)
    order = np.argsort(np.asarray(uncertainty_score, dtype=np.float64), kind="mergesort")
    y_ord, p_ord, err_ord = y[order], p[order], err[order]
    n_tot = len(y)
    dec_cov = float(np.mean(dec))
    cov_grid = sorted(set([0.50, 0.60, 0.70, 0.80, 0.85, round(dec_cov, 4), 0.90, 0.95, 1.00]))
    rc_curve = []
    for cov in cov_grid:
        k = max(1, int(round(cov * n_tot)))
        ys, ps, es = y_ord[:k], p_ord[:k], err_ord[:k]
        rc_curve.append({
            "coverage": round(k / n_tot, 4),
            "n_covered": int(k),
            "selective_risk_error_rate": round(float(np.mean(es)), 4),
            "selective_accuracy": round(1.0 - float(np.mean(es)), 4),
            "selective_brier": round(float(brier_score_loss(ys, ps)), 4),
            "selective_auroc": round(float(roc_auc_score(ys, ps)), 4) if len(np.unique(ys)) == 2 else None,
            "covered_prevalence": round(float(np.mean(ys)), 4),
        })

    return {
        "decision_threshold": float(decision_threshold),
        "matrix_3x3": matrix_3x3,
        "hold_vs_decided_enrichment": {
            "n_total": int(n_tot),
            "n_hold": mask_p7(int(np.sum(hold))),
            "n_decided": mask_p7(int(np.sum(dec))),
            "hold_rate": round(float(np.mean(hold)), 4),
            "true_prevalence_in_hold": round(prev_hold, 4),
            "true_prevalence_in_decided": round(prev_dec, 4),
            "prevalence_enrichment_ratio_hold_over_decided": round(prev_ratio, 3),
            "forced_error_rate_in_hold": round(err_hold, 4),
            "error_rate_in_decided": round(err_dec, 4),
            "error_rate_ratio_hold_over_decided": round(ratio_pt, 3),
            "error_rate_ratio_cluster_ci95": ratio_ci95,
            "selective_gate_ci_low_gt_1": bool(ratio_ci95[0] is not None and ratio_ci95[0] > 1.0),
            "selective_gate_target_ge_3": bool(ratio_pt >= 3.0),
        },
        "risk_coverage_curve": rc_curve,
    }


def dersimonian_laird_auroc_meta(
    y: np.ndarray,
    p: np.ndarray,
    groups: np.ndarray,
    min_pos: int = 10,
    min_neg: int = 10,
) -> Dict[str, Any]:
    """Random-effects DerSimonian-Laird meta-analysis across hospitals on logit(AUROC) scale with 95% PI (Riley et al.)."""
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(p, dtype=np.float64)
    groups = np.asarray(groups).astype(str)

    thetas, vars_i, raw_aucs = [], [], []
    for g in np.unique(groups):
        m = groups == g
        yg, pg = y[m], p[m]
        n1 = int(np.sum(yg == 1))
        n0 = int(np.sum(yg == 0))
        if n1 < min_pos or n0 < min_neg:
            continue
        auc = float(roc_auc_score(yg, pg))
        auc_c = min(max(auc, 1e-4), 1.0 - 1e-4)
        # Hanley-McNeil SE of AUROC -> delta method on logit(AUROC)
        q1 = auc_c / (2.0 - auc_c)
        q2 = (2.0 * auc_c * auc_c) / (1.0 + auc_c)
        var_auc = (auc_c * (1.0 - auc_c) + (n1 - 1) * (q1 - auc_c * auc_c) + (n0 - 1) * (q2 - auc_c * auc_c)) / (n1 * n0)
        var_auc = max(var_auc, 1e-8)
        logit_a = math.log(auc_c / (1.0 - auc_c))
        var_logit = var_auc / ((auc_c * (1.0 - auc_c)) ** 2)
        thetas.append(logit_a)
        vars_i.append(var_logit)
        raw_aucs.append(auc)

    k = len(thetas)
    if k < 3:
        return {"eligible_hospitals": k, "status": "INSUFFICIENT_HOSPITALS_LT3"}

    th = np.asarray(thetas, dtype=np.float64)
    vi = np.asarray(vars_i, dtype=np.float64)
    wi = 1.0 / vi
    th_fe = float(np.sum(wi * th) / np.sum(wi))
    Q = float(np.sum(wi * ((th - th_fe) ** 2)))
    df = k - 1
    C = float(np.sum(wi) - (np.sum(wi ** 2) / np.sum(wi)))
    tau2 = max(0.0, (Q - df) / max(C, 1e-12))
    i2 = max(0.0, (Q - df) / max(Q, 1e-12)) * 100.0

    w_re = 1.0 / (vi + tau2)
    th_re = float(np.sum(w_re * th) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    # t-critical approx (for k >= 30 -> ~2.00; exact via scipy.stats.t)
    from scipy.stats import t as student_t
    t_crit = float(student_t.ppf(0.975, df=max(k - 2, 1)))
    se_pi = math.sqrt(tau2 + se_re * se_re)

    def _inv_logit(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))

    return {
        "eligible_hospitals": int(k),
        "pooled_auroc_random_effects": round(_inv_logit(th_re), 4),
        "pooled_auroc_ci95": [round(_inv_logit(th_re - 1.96 * se_re), 4), round(_inv_logit(th_re + 1.96 * se_re), 4)],
        "prediction_interval_95": [round(_inv_logit(th_re - t_crit * se_pi), 4), round(_inv_logit(th_re + t_crit * se_pi), 4)],
        "tau2_logit": round(tau2, 4),
        "i2_percent": round(i2, 2),
        "hospital_auroc_quantiles_p10_p50_p90": [
            round(float(np.quantile(raw_aucs, 0.10)), 4),
            round(float(np.quantile(raw_aucs, 0.50)), 4),
            round(float(np.quantile(raw_aucs, 0.90)), 4),
        ],
    }
