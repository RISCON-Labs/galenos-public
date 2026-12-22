#!/usr/bin/env python3
"""GALENOS P7-Safe Clinical Workload, Probability-Space Uncertainty & Calibration Bins Module.

Implements strictly aggregate, P7 (<10) small-cell-safe clinical-operations metrics required for
Phase 2a/2b remediation audits (B02 eICU v43 and reusable across GALENOS tracks):
  1. Normalized binary entropy H(p) in [0, 1] as the mandatory zero-cost uncertainty baseline.
  2. Bounded probability-space epistemic uncertainty u_v43 combining H(p), inter-family probability
     dispersion std(p_m), and risk-weighted missing-stream epistemic penalty (replacing unbounded
     logit-space std(L_m) that inverted ICU HOLD enrichment on low-risk survivors).
  3. Fixed-budget clinical workload table (5%, 10%, 20% clinician review budgets):
       - reviews_per_1000, automation_rate, error_capture_rate
       - missed_errors_per_1000_automated, missed_deaths_per_1000_automated
       - head-to-head incremental utility vs simple H(p) at identical review budget with
         hospital/patient-cluster bootstrap 95% CIs.
  4. Subgroup automation & residual-risk audit with P7 primary + complementary suppression.
  5. 15-bin reliability curve coordinates (cal_bins) with P7 cell masking so publication calibration
     plots never require re-inferring burned splits.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from audit_lib.p7_suppression import is_masked_p7


def mask_p7(n: int) -> Any:
    return "<10" if 0 < int(n) < 10 else int(n)


def binary_entropy(p: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Normalized binary entropy H(p) in [0, 1] (base 2)."""
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    h = -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))
    return np.clip(h, 0.0, 1.0)


def compute_probability_space_uncertainty(
    family_probs: np.ndarray,
    ensemble_prob: Optional[np.ndarray] = None,
    core_missing_frac: Optional[np.ndarray] = None,
    weights: Tuple[float, float, float] = (0.45, 0.45, 0.10),
    std_scale: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Compute bounded probability-space uncertainty components and legacy logit-space diagnostic.

    Parameters
    ----------
    family_probs : ndarray of shape (N, M)
        Calibrated probabilities from M heterogeneous model families.
    ensemble_prob : ndarray of shape (N,), optional
        Final calibrated ensemble probability; defaults to row mean of family_probs.
    core_missing_frac : ndarray of shape (N,), optional
        Fraction in [0, 1] of absent core physiological streams.
    weights : (w_ent, w_std, w_miss)
        Convex weights summing to 1.0 across H(p), scaled std(p_m), and risk-weighted missingness.
    std_scale : float
        Normalization scale for inter-family probability standard deviation (default 0.25).
    """
    fp = np.clip(np.asarray(family_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if fp.ndim != 2 or fp.shape[1] < 2:
        raise ValueError("family_probs must be 2D with at least 2 model families")
    p = np.clip(
        np.mean(fp, axis=1) if ensemble_prob is None else np.asarray(ensemble_prob, dtype=np.float64),
        1e-6,
        1.0 - 1e-6,
    )
    n = len(p)
    if core_missing_frac is None:
        m_frac = np.zeros(n, dtype=np.float64)
    else:
        m_frac = np.clip(np.asarray(core_missing_frac, dtype=np.float64), 0.0, 1.0)

    ent = binary_entropy(p)
    prob_std = np.std(fp, axis=1)
    prob_std_norm = np.clip(prob_std / max(std_scale, 1e-6), 0.0, 1.0)
    # Risk-weighted missing-stream epistemic penalty: 4*p*(1-p) peaks at p=0.5 and vanishes near p=0 or p=1,
    # ensuring missing streams never push near-certain survivors (p=0.001) into HOLD!
    miss_epistemic = m_frac * (4.0 * p * (1.0 - p))

    w_ent, w_std, w_miss = weights
    w_sum = w_ent + w_std + w_miss
    if w_sum <= 0:
        raise ValueError("uncertainty weights must sum to positive value")
    u_v43 = (w_ent * ent + w_std * prob_std_norm + w_miss * miss_epistemic) / w_sum

    # Legacy diagnostic: unbounded logit-space std (the v4.2 mechanism that inverted ICU HOLD)
    logits = np.log(fp / (1.0 - fp))
    legacy_logit_std = np.std(logits, axis=1)

    return {
        "u_v43_prob_space": u_v43,
        "baseline_entropy_hp": ent,
        "prob_std": prob_std,
        "miss_epistemic": miss_epistemic,
        "legacy_logit_std": legacy_logit_std,
    }


def _select_top_budget_mask(scores: np.ndarray, budget: float) -> np.ndarray:
    """Deterministic top-k selection for exact fixed clinician review budget."""
    n = len(scores)
    k = max(1, min(n - 1, int(round(float(budget) * n))))
    # Stable descending sort with deterministic tie-breaking by index
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def compute_fixed_budget_workload_table(
    y: np.ndarray,
    p: np.ndarray,
    candidate_uncertainty: np.ndarray,
    clusters: np.ndarray,
    budgets: Sequence[float] = (0.05, 0.10, 0.20),
    decision_threshold: float = 0.5,
    n_boot: int = 500,
    seed: int = 20261220,
    candidate_label: str = "u_v43_prob_space",
) -> Dict[str, Any]:
    """Compute fixed-budget clinical workload table comparing candidate uncertainty vs simple H(p).

    Reports reviews per 1,000 patients, automation rate, error-capture rate, residual missed errors
    and missed deaths per 1,000 automated/total patients, and cluster-bootstrap 95% CIs on both
    error-enrichment ratio and incremental capture over H(p) at equal review volume.
    """
    y = np.asarray(y, dtype=np.int8)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    u_cand = np.asarray(candidate_uncertainty, dtype=np.float64)
    u_hp = binary_entropy(p)
    clusters = np.asarray(clusters).astype(str)
    n = len(y)
    if n < 20:
        raise ValueError("need at least 20 observations for fixed-budget workload audit")

    pred = (p >= decision_threshold).astype(np.int8)
    err = (pred != y).astype(np.int8)
    fn_death = ((pred == 0) & (y == 1)).astype(np.int8)
    total_err = int(np.sum(err))
    total_fn = int(np.sum(fn_death))

    uniq_c, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq_c)
    rng = np.random.default_rng(seed)
    boot_w = np.zeros((n_boot, n_c), dtype=np.float64)
    for b in range(n_boot):
        boot_w[b] = np.bincount(rng.integers(0, n_c, size=n_c), minlength=n_c)

    c_n = np.bincount(inv, minlength=n_c).astype(np.float64)
    c_err = np.bincount(inv, weights=err.astype(np.float64), minlength=n_c)
    boot_tot_n = boot_w @ c_n
    boot_tot_err = boot_w @ c_err

    rows: List[Dict[str, Any]] = []
    for b_frac in budgets:
        b_frac = float(b_frac)
        m_cand = _select_top_budget_mask(u_cand, b_frac)
        m_hp = _select_top_budget_mask(u_hp, b_frac)
        d_cand = ~m_cand
        d_hp = ~m_hp

        n_rev = int(np.sum(m_cand))
        n_auto = int(np.sum(d_cand))
        err_cap_c = int(np.sum(err[m_cand]))
        err_res_c = int(np.sum(err[d_cand]))
        fn_res_c = int(np.sum(fn_death[d_cand]))

        err_cap_h = int(np.sum(err[m_hp]))
        fn_res_h = int(np.sum(fn_death[d_hp]))

        cap_rate_c = err_cap_c / max(total_err, 1)
        cap_rate_h = err_cap_h / max(total_err, 1)
        enrich_c = (err_cap_c / max(n_rev, 1)) / max(err_res_c / max(n_auto, 1), 1e-12)
        enrich_h = (err_cap_h / max(int(np.sum(m_hp)), 1)) / max(int(np.sum(err[d_hp])) / max(int(np.sum(d_hp)), 1), 1e-12)

        # Cluster-bootstrap 95% CIs for enrichment and incremental capture vs H(p)
        c_mc_n = np.bincount(inv, weights=m_cand.astype(np.float64), minlength=n_c)
        c_mc_err = np.bincount(inv, weights=(m_cand & (err == 1)).astype(np.float64), minlength=n_c)
        c_dc_n = c_n - c_mc_n
        c_dc_err = c_err - c_mc_err
        c_mh_err = np.bincount(inv, weights=(m_hp & (err == 1)).astype(np.float64), minlength=n_c)
        c_dc_fn = np.bincount(inv, weights=(d_cand & (fn_death == 1)).astype(np.float64), minlength=n_c)
        c_dh_fn = np.bincount(inv, weights=(d_hp & (fn_death == 1)).astype(np.float64), minlength=n_c)

        b_mc_n, b_mc_err = boot_w @ c_mc_n, boot_w @ c_mc_err
        b_dc_n, b_dc_err = boot_w @ c_dc_n, boot_w @ c_dc_err
        b_mh_err = boot_w @ c_mh_err
        b_dc_fn, b_dh_fn = boot_w @ c_dc_fn, boot_w @ c_dh_fn

        valid_enr = (b_mc_n > 0) & (b_dc_n > 0) & (b_dc_err > 0)
        enr_draws = (b_mc_err[valid_enr] / b_mc_n[valid_enr]) / (b_dc_err[valid_enr] / b_dc_n[valid_enr])
        valid_cap = boot_tot_err > 0
        dcap_draws = (b_mc_err[valid_cap] - b_mh_err[valid_cap]) / boot_tot_err[valid_cap]
        dfn_1k_draws = ((b_dc_fn - b_dh_fn) / np.maximum(boot_tot_n, 1.0)) * 1000.0

        def _qci(arr: np.ndarray, digits: int = 4) -> List[Optional[float]]:
            if len(arr) == 0:
                return [None, None]
            return [round(float(np.quantile(arr, 0.025)), digits), round(float(np.quantile(arr, 0.975)), digits)]

        # P7 protection on raw cell counts (mask if any small cell 1..9)
        small_cell = any(0 < c < 10 for c in (n_rev, n_auto, err_cap_c, err_res_c, fn_res_c, total_err - err_cap_c))

        rows.append({
            "review_budget_fraction": round(b_frac, 4),
            "reviews_per_1000_patients": round((n_rev / n) * 1000.0, 2),
            "automation_rate": round(n_auto / n, 4),
            "n_reviewed_p7": mask_p7(n_rev),
            "n_automated_p7": "MASKED_P7_COMPLEMENT" if is_masked_p7(mask_p7(n_rev)) else mask_p7(n_auto),
            "candidate_error_capture_rate": "MASKED_P7" if small_cell else round(cap_rate_c, 4),
            "baseline_Hp_error_capture_rate": "MASKED_P7" if small_cell else round(cap_rate_h, 4),
            "delta_error_capture_vs_Hp": round(cap_rate_c - cap_rate_h, 4),
            "delta_error_capture_vs_Hp_ci95": _qci(dcap_draws, 4),
            "candidate_error_enrichment_ratio": round(enrich_c, 3),
            "candidate_error_enrichment_ci95": _qci(enr_draws, 3),
            "baseline_Hp_error_enrichment_ratio": round(enrich_h, 3),
            "residual_errors_per_1000_patients": round((err_res_c / n) * 1000.0, 2),
            "residual_missed_deaths_per_1000_patients": round((fn_res_c / n) * 1000.0, 2),
            "baseline_Hp_missed_deaths_per_1000_patients": round((fn_res_h / n) * 1000.0, 2),
            "delta_missed_deaths_per_1000_vs_Hp": round(((fn_res_c - fn_res_h) / n) * 1000.0, 2),
            "delta_missed_deaths_per_1000_vs_Hp_ci95": _qci(dfn_1k_draws, 2),
        })

    return {
        "schema": "galenos-clinical-workload-table-v1",
        "candidate_uncertainty": candidate_label,
        "baseline_uncertainty": "binary_entropy_Hp",
        "decision_threshold": float(decision_threshold),
        "n_patients_stays": int(n),
        "n_clusters": int(n_c),
        "n_bootstrap_draws": int(n_boot),
        "baseline_all_automated_errors_per_1000": round((total_err / n) * 1000.0, 2),
        "baseline_all_automated_missed_deaths_per_1000": round((total_fn / n) * 1000.0, 2),
        "budgets": rows,
    }


def compute_subgroup_automation_audit(
    y: np.ndarray,
    p: np.ndarray,
    hold_mask: np.ndarray,
    subgroup_series: Sequence[Any],
    subgroup_col_name: str,
    decision_threshold: float = 0.5,
    min_n: int = 50,
) -> Dict[str, Any]:
    """Per-subgroup automation rate and residual risk under strict P7 primary + complementary masking."""
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(p, dtype=np.float64)
    hold = np.asarray(hold_mask, dtype=bool)
    sg_arr = np.asarray([str(x) for x in subgroup_series])
    pred = (p >= decision_threshold).astype(np.int8)
    err = (pred != y).astype(np.int8)
    fn_death = ((pred == 0) & (y == 1)).astype(np.int8)

    total_n = len(y)
    entries: Dict[str, Dict[str, Any]] = {}
    included_counts: List[Tuple[str, int]] = []
    for val in sorted(set(sg_arr.tolist())):
        idx = np.where(sg_arr == val)[0]
        if len(idx) < min_n:
            continue
        n_sg = int(len(idx))
        h_sg = hold[idx]
        d_sg = ~h_sg
        n_h = int(np.sum(h_sg))
        n_d = int(np.sum(d_sg))
        n_err_d = int(np.sum(err[idx][d_sg]))
        n_fn_d = int(np.sum(fn_death[idx][d_sg]))
        any_small = any(0 < c < 10 for c in (n_sg, n_h, n_d, n_err_d, n_fn_d))
        key = f"{subgroup_col_name}={val}"
        included_counts.append((key, n_sg))
        entries[key] = {
            "n_stays": mask_p7(n_sg),
            "automation_rate": "MASKED_P7" if (0 < n_h < 10 or 0 < n_d < 10) else round(n_d / max(n_sg, 1), 4),
            "reviews_per_1000_patients": "MASKED_P7" if (0 < n_h < 10 or 0 < n_d < 10) else round((n_h / max(n_sg, 1)) * 1000.0, 2),
            "residual_error_rate_automated": "MASKED_P7" if any_small else round(n_err_d / max(n_d, 1), 4),
            "missed_deaths_per_1000_patients": "MASKED_P7" if any_small else round((n_fn_d / max(n_sg, 1)) * 1000.0, 2),
        }

    # Complementary suppression if omitted residual stays fall in 1..9
    omitted = total_n - sum(c for _, c in included_counts)
    if 0 < omitted < 10 and included_counts:
        smallest_key = min(included_counts, key=lambda kv: kv[1])[0]
        entries[smallest_key]["n_stays"] = "MASKED_P7_COMPLEMENT"

    return entries


def compute_calibration_bins(
    y: np.ndarray,
    p: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute P7-safe reliability curve bin coordinates and exact aggregate ECE."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = len(y)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: List[Dict[str, Any]] = []
    raw_ns: List[int] = []

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(m))
        raw_ns.append(cnt)
        if cnt == 0:
            bins_out.append({
                "bin_index": i,
                "bin_lo": round(lo, 4),
                "bin_hi": round(hi, 4),
                "n_bin": 0,
                "mean_predicted_prob": None,
                "observed_event_rate": None,
            })
            continue
        pos = int(np.sum(y[m] >= 0.5))
        neg = cnt - pos
        mean_p = float(np.mean(p[m]))
        obs_r = float(np.mean(y[m]))
        ece += (cnt / n) * abs(obs_r - mean_p)
        # P7 protection: mask bin count & exact observed event rate when count, pos, or neg is in 1..9
        small_cnt = 0 < cnt < 10
        small_ev = (0 < pos < 10) or (0 < neg < 10)
        bins_out.append({
            "bin_index": i,
            "bin_lo": round(lo, 4),
            "bin_hi": round(hi, 4),
            "n_bin": "<10" if small_cnt else cnt,
            "mean_predicted_prob": "MASKED_P7" if small_cnt else round(mean_p, 5),
            "observed_event_rate": "MASKED_P7" if (small_cnt or small_ev) else round(obs_r, 5),
        })

    # Complementary bin-count suppression if exactly one bin has `<10` count so sum(n_bin) != n_total leaks it
    masked_cnt_idx = [i for i, b in enumerate(bins_out) if is_masked_p7(b["n_bin"])]
    if len(masked_cnt_idx) == 1:
        candidates = [(i, raw_ns[i]) for i in range(n_bins) if raw_ns[i] >= 10]
        if candidates:
            comp_i = min(candidates, key=lambda kv: kv[1])[0]
            bins_out[comp_i]["n_bin"] = "MASKED_P7_COMPLEMENT"

    return {
        "n_bins": int(n_bins),
        "n_total": int(n),
        "ece_exact": round(float(ece), 5),
        "bins": bins_out,
    }
