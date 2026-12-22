#!/usr/bin/env python3
"""GALENOS B02 Phase 2a Remediation & 4-Arm Clinical-Workload Harness (GALENOS_v43).

Strict Phase 2a Governance (Directive 18 / 22 & Pre-Locked Protocol):
  - Operates STRICTLY on MIMIC-IV v3.1 DEV + already-burned eICU Bucket B (62 hospitals / 45,036 stays)
    or synthetic zero-PHI smoke cohorts.
  - HARD FAIL-CLOSED BUCKET A GUARD: refuses any input path, holdout label, or hospital_hmac overlapping
    unopened SEALED_BUCKET_A (60,254 stays / 43,603 patients). Phase 2b requires a separate pre-sealed
    script after Phase 2a readiness >= 0.80, independent static audit, Sillok PREDICTION, and approval.
  - Fixes all 4 verified v4.2 root causes:
      1. Raw-before-feature West-pattern shift dropout (eliminates v4.2's log_urine_24h / sofa_* /
         age_x_lactate / log_bili_max masking leak during augmentation).
      2. Independent gcs_motor_min sub-score dropout (+45.78pp West gap).
      3. Zero-shot missingness-aware temperature scaling T(m) = exp(gamma * m_frac) fit strictly on
         MIMIC DEV_VAL (+ dropout-augmented DEV_VAL copies; 0 target-hospital labels).
      4. Probability-space uncertainty u_v43 replacing unbounded logit-space std(L_m), benchmarked
         head-to-head against simple binary entropy H(p) at fixed 5% / 10% / 20% review budgets.
  - Evaluates all 4 pre-locked positive-control arms simultaneously on identical Pack #02 gates:
      GALENOS_v43_ZeroShot | GALENOS_v42_Frozen | B1_LogReg_Recal | APACHE_IVa
  - Pure numpy/scipy/sklearn columnar tables (no pandas dependency for core & synthetic CI; lazy
    pandas/pyarrow load only when reading .parquet in --mode phase2a_bucket_b_cv).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audit_lib.clinical_utility import (
    compute_dca_with_cluster_bootstrap,
    compute_ece,
    compute_hold_3x3_and_risk_coverage,
    fit_calibration_slope_intercept,
    safe_logit,
)
from audit_lib.clinical_workload import (
    binary_entropy,
    compute_calibration_bins,
    compute_fixed_budget_workload_table,
    compute_probability_space_uncertainty,
    compute_subgroup_automation_audit,
    mask_p7,
)
from audit_lib.p7_suppression import audit_p7_differential_suppression, is_masked_p7

Table = Dict[str, np.ndarray]

SEED = 20261220
UNIT_CATS = ["MICU", "SICU", "CCU_CTICU", "NEURO", "MED_SURG", "OTHER"]

STR_COLS = {
    "subject_hmac",
    "split",
    "hospital_hmac",
    "uniquepid_hmac",
    "region",
    "teachingstatus",
    "numbedscategory",
    "unit_cat",
}

EXCLUDE_FEATURE_COLS = {
    "subject_hmac",
    "split",
    "hospital_hmac",
    "uniquepid_hmac",
    "region",
    "teachingstatus",
    "numbedscategory",
    "unit_cat",
    "hosp_mortality",
    "icu_mortality",
    "apache4_hosp_prob",
    "apache4a_hosp_prob",
    "apache4_icu_prob",
    "apache4a_icu_prob",
    "apache_score",
    "ag_max",
    "ag_alb_corr",
}

# Raw input streams masked BEFORE engineer_icu_features_v43() so derived indices never leak!
RAW_STREAM_COLS: Dict[str, List[str]] = {
    "abg": ["ph_min", "ph_max", "pao2_min", "paco2_max"],
    "lactate": ["lactate_max", "lactate_min", "lactate_last"],
    "liver": ["bili_max", "alb_min", "ast_max", "alt_max"],
    "coag": ["inr_max", "ptt_max"],
    "urine": ["urine_24h_ml", "urine_first6h_ml"],
    "gcs": ["gcs_min", "gcs_max", "gcs_last", "gcs_motor_min"],
    "resp": ["fio2_max", "fio2_mean", "peep_max", "vent_flag"],
    "temp": ["temp_min", "temp_max", "temp_mean", "temp_std", "temp_last"],
    "weight": ["weight_kg"],
}

# 6 clinically portable streams capturing West EHR charting gaps (used for T(m) & u_v43, NOT raw feature shortcuts)
CORE_SHIFT_STREAM_CHECKS: Dict[str, List[str]] = {
    "gcs_total": ["gcs_min", "gcs_max", "gcs_last"],
    "gcs_motor": ["gcs_motor_min"],
    "urine": ["urine_24h_ml", "urine_first6h_ml"],
    "abg": ["ph_min", "pao2_min", "paco2_max"],
    "lactate": ["lactate_max", "lactate_last"],
    "liver": ["bili_max", "alb_min", "ast_max", "alt_max"],
}

RAW_IDENTIFIER_BANLIST = (
    "subject_id",
    "hadm_id",
    "stay_id",
    "patientunitstayid",
    "hospitalid",
    "uniquepid",
)


class GateViolation(RuntimeError):
    """Fail-closed governance or integrity violation."""


def require_true(cond: bool, msg: str) -> None:
    if not cond:
        raise GateViolation(msg)


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def compute_receipt_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def logit_to_prob(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def table_len(tbl: Table) -> int:
    for v in tbl.values():
        return len(v)
    return 0


def table_slice(tbl: Table, idx: np.ndarray) -> Table:
    return {k: np.asarray(v)[idx].copy() for k, v in tbl.items()}


def table_concat(t1: Table, t2: Table) -> Table:
    cols = sorted(set(t1.keys()) & set(t2.keys()))
    return {c: np.concatenate([t1[c], t2[c]]) for c in cols}


def table_to_matrix(tbl: Table, feat_cols: Sequence[str]) -> np.ndarray:
    return np.column_stack([np.asarray(tbl[c], dtype=np.float32) for c in feat_cols]).astype(np.float32)


def _to_float_array(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind in ("f", "i", "u", "b"):
        return a.astype(np.float64)
    out = np.full(len(a), np.nan, dtype=np.float64)
    for i, v in enumerate(a):
        try:
            if v is not None and str(v).strip() not in ("", "nan", "NaN", "None"):
                out[i] = float(v)
        except (TypeError, ValueError):
            out[i] = np.nan
    return out


def _fillna(arr: np.ndarray, val: float) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return np.where(np.isnan(a), val, a)


def read_parquet_table(path: pathlib.Path) -> Table:
    """Lazy parquet reader (uses pyarrow or pandas strictly on LAN compute nodes)."""
    try:
        import pyarrow.parquet as pq

        t = pq.read_table(path)
        return {name: t[name].to_numpy(zero_copy_only=False) for name in t.column_names}
    except ImportError:
        import pandas as pd

        df = pd.read_parquet(path)
        return {c: df[c].to_numpy() for c in df.columns}


def verify_split_isolation(group_a: Sequence[str], group_b: Sequence[str], label: str) -> None:
    sa = {str(x) for x in group_a}
    sb = {str(x) for x in group_b}
    overlap = sa & sb
    require_true(len(overlap) == 0, f"M1 BLOCK: split overlap in {label} ({len(overlap)} shared IDs)")


def verify_predictions_non_degenerate(y_true: Sequence[int], y_prob: Sequence[float], label: str = "pred") -> None:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    require_true(len(yt) == len(yp) and len(yt) > 0, f"M3 BLOCK: empty or length mismatch in {label}")
    require_true(bool(np.all(np.isfinite(yp))), f"M3 BLOCK: NaN or Inf in {label}")
    require_true(float(np.std(yp)) > 1e-8, f"M3 BLOCK: zero-variance/constant collapse in {label}")
    require_true(not bool(np.allclose(yp, yt, atol=1e-6)), f"M3 BLOCK: oracle label copy detected in {label}")


def assert_bucket_a_untouched(
    eval_parquet_path: Optional[pathlib.Path],
    holdout_label: str,
    eval_hospital_hmacs: Sequence[str],
    forbidden_bucket_a_hospitals: Optional[Sequence[str]] = None,
) -> None:
    """Hard Fail-Closed Guard preventing Phase 2a code from ever reading SEALED_BUCKET_A."""
    label_l = holdout_label.lower()
    path_l = str(eval_parquet_path).lower() if eval_parquet_path is not None else ""
    for banned in ("bucket_a", "bucketa", "sealed_a", "phase2b"):
        require_true(banned not in label_l, f"M1 BLOCK: Phase 2a refuses forbidden holdout label '{holdout_label}'")
        require_true(banned not in path_l, f"M1 BLOCK: Phase 2a refuses forbidden parquet path '{eval_parquet_path}'")
    if forbidden_bucket_a_hospitals is not None:
        verify_split_isolation(eval_hospital_hmacs, forbidden_bucket_a_hospitals, "phase2a_vs_sealed_bucket_a")


def compute_core_stream_missing_frac(raw_tbl: Table) -> np.ndarray:
    """Fraction in [0, 1] of the 6 West-shift core physiological streams absent for each stay."""
    n = table_len(raw_tbl)
    miss_count = np.zeros(n, dtype=np.float64)
    n_checks = 0
    for cols in CORE_SHIFT_STREAM_CHECKS.values():
        present = [c for c in cols if c in raw_tbl]
        if not present:
            continue
        n_checks += 1
        vals = np.column_stack([_to_float_array(raw_tbl[c]) for c in present])
        stream_absent = np.all(np.isnan(vals), axis=1).astype(np.float64)
        miss_count += stream_absent
    return miss_count / max(n_checks, 1)


def engineer_icu_features_v43(raw_tbl: Table) -> Tuple[Table, List[str]]:
    """Compute harmonized 24h physiological features cleanly from raw columnar table (v4.3).

    Identical clinical physiology definitions to v4.2 (harmonized ag_calc / ag_calc_alb_corr,
    6-organ SOFA-proxy, 0-6h vs 6-24h vital deltas/ranges), guaranteed to run AFTER raw stream
    dropout so no derived column (log_urine_24h, sofa_*, age_x_lactate, log_bili_max) ever leaks!
    """
    n = table_len(raw_tbl)
    d: Table = {}
    for c, v in raw_tbl.items():
        if c in STR_COLS:
            d[c] = np.asarray(v).astype(str)
        else:
            d[c] = _to_float_array(v)

    unit_arr = d["unit_cat"] if "unit_cat" in d else np.full(n, "OTHER", dtype=str)
    for uc in UNIT_CATS:
        d[f"unit_{uc}"] = (unit_arr == uc).astype(np.float32)

    for v in ["hr", "rr", "spo2", "sbp", "map"]:
        if f"{v}_late" in d and f"{v}_early" in d:
            d[f"{v}_delta"] = d[f"{v}_late"] - d[f"{v}_early"]
        if f"{v}_max" in d and f"{v}_min" in d:
            d[f"{v}_range"] = d[f"{v}_max"] - d[f"{v}_min"]
    if "temp_max" in d and "temp_min" in d:
        d["temp_range"] = d["temp_max"] - d["temp_min"]
    if "gcs_last" in d and "gcs_min" in d:
        d["gcs_delta"] = d["gcs_last"] - d["gcs_min"]

    if "lactate_last" in d and "lactate_min" in d:
        d["lactate_delta"] = d["lactate_last"] - d["lactate_min"]
    if "creat_last" in d and "creat_min" in d:
        d["creat_delta"] = d["creat_last"] - d["creat_min"]
    if "bun_max" in d and "creat_max" in d:
        d["bun_cr_ratio"] = d["bun_max"] / np.clip(d["creat_max"], 0.2, None)
    if "pre_icu_los_hr" in d:
        d["log_pre_icu_los"] = np.log1p(np.clip(d["pre_icu_los_hr"], 0.0, 720.0))
    if "bili_max" in d:
        d["log_bili_max"] = np.log1p(np.clip(d["bili_max"], 0.0, 60.0))
    if "ast_max" in d:
        d["log_ast_max"] = np.log1p(np.clip(d["ast_max"], 0.0, 20000.0))
    if "alt_max" in d:
        d["log_alt_max"] = np.log1p(np.clip(d["alt_max"], 0.0, 20000.0))
    if "urine_24h_ml" in d:
        d["log_urine_24h"] = np.log1p(np.clip(d["urine_24h_ml"], 0.0, 20000.0))
        wt = _fillna(d["weight_kg"], 78.0) if "weight_kg" in d else np.full(n, 78.0)
        d["urine_ml_kg_hr"] = d["urine_24h_ml"] / (np.clip(wt, 35.0, 200.0) * 24.0)

    if {"na_max", "cl_max", "hco3_min"}.issubset(d.keys()):
        d["ag_calc"] = (d["na_max"] - (d["cl_max"] + d["hco3_min"])).astype(np.float32)
        if "alb_min" in d:
            d["ag_calc_alb_corr"] = (d["ag_calc"] + 2.5 * (4.0 - d["alb_min"])).astype(np.float32)

    if "pao2_min" in d and "fio2_max" in d:
        d["pf_ratio"] = d["pao2_min"] / (np.clip(_fillna(d["fio2_max"], 21.0), 21.0, 100.0) / 100.0)
    if "spo2_min" in d and "fio2_max" in d:
        d["sf_ratio"] = d["spo2_min"] / (np.clip(_fillna(d["fio2_max"], 21.0), 21.0, 100.0) / 100.0)
    for lab in ("na", "k", "glu"):
        if f"{lab}_max" in d and f"{lab}_min" in d:
            d[f"{lab}_span"] = d[f"{lab}_max"] - d[f"{lab}_min"]
    if "age" in d and "lactate_max" in d:
        d["age_x_lactate"] = d["age"] * np.log1p(np.clip(_fillna(d["lactate_max"], 1.2), 0.0, 35.0))
    if "age" in d and "vasopressor_flag" in d:
        d["age_x_vaso"] = d["age"] * d["vasopressor_flag"]

    # Deterministic 6-organ SOFA-proxy recomputed strictly from (possibly masked) raw columns
    pf = _fillna(d["pf_ratio"], 400.0) if "pf_ratio" in d else np.full(n, 400.0)
    sofa_resp = np.where(pf < 100, 4, np.where(pf < 200, 3, np.where(pf < 300, 2, np.where(pf < 400, 1, 0))))
    plt = _fillna(d["plt_min"], 200.0) if "plt_min" in d else np.full(n, 200.0)
    sofa_coag = np.where(plt < 20, 4, np.where(plt < 50, 3, np.where(plt < 100, 2, np.where(plt < 150, 1, 0))))
    bili = _fillna(d["bili_max"], 0.8) if "bili_max" in d else np.full(n, 0.8)
    sofa_liv = np.where(bili >= 12, 4, np.where(bili >= 6, 3, np.where(bili >= 2, 2, np.where(bili >= 1.2, 1, 0))))
    vaso_n = _fillna(d["vasopressor_n_agents"], 0.0) if "vasopressor_n_agents" in d else np.zeros(n)
    map_m = _fillna(d["map_min"], 75.0) if "map_min" in d else np.full(n, 75.0)
    sofa_cv = np.where(vaso_n >= 2, 4, np.where(vaso_n == 1, 3, np.where(map_m < 70, 1, 0)))
    gcs = _fillna(d["gcs_min"], 15.0) if "gcs_min" in d else np.full(n, 15.0)
    sofa_cns = np.where(gcs < 6, 4, np.where(gcs < 10, 3, np.where(gcs < 13, 2, np.where(gcs < 15, 1, 0))))
    cr = _fillna(d["creat_max"], 1.0) if "creat_max" in d else np.full(n, 1.0)
    ur = _fillna(d["urine_24h_ml"], 1500.0) if "urine_24h_ml" in d else np.full(n, 1500.0)
    sofa_ren = np.where(
        (cr >= 5.0) | (ur < 200),
        4,
        np.where((cr >= 3.5) | (ur < 500), 3, np.where(cr >= 2.0, 2, np.where(cr >= 1.2, 1, 0))),
    )
    d["sofa_resp"] = sofa_resp.astype(np.float32)
    d["sofa_coag"] = sofa_coag.astype(np.float32)
    d["sofa_liv"] = sofa_liv.astype(np.float32)
    d["sofa_cv"] = sofa_cv.astype(np.float32)
    d["sofa_cns"] = sofa_cns.astype(np.float32)
    d["sofa_ren"] = sofa_ren.astype(np.float32)
    d["sofa_proxy_total"] = (sofa_resp + sofa_coag + sofa_liv + sofa_cv + sofa_cns + sofa_ren).astype(np.float32)
    d["organ_fail_ge2_cnt"] = (
        (sofa_resp >= 2).astype(int)
        + (sofa_coag >= 2).astype(int)
        + (sofa_liv >= 2).astype(int)
        + (sofa_cv >= 2).astype(int)
        + (sofa_cns >= 2).astype(int)
        + (sofa_ren >= 2).astype(int)
    ).astype(np.float32)

    # v4.3.1 Clinically invariant missing-stream-resilient organ substitutes (zero hospital IDs / zero target labels):
    # 1) Rice/Pandharipande S/F respiratory SOFA (available even when ABG pao2_min is 67% absent in West hospitals)
    sf = _fillna(d["sf_ratio"], 450.0) if "sf_ratio" in d else np.full(n, 450.0)
    sofa_resp_sf = np.where(sf < 150, 4, np.where(sf < 235, 3, np.where(sf < 315, 2, np.where(sf < 400, 1, 0))))
    d["sofa_resp_sf"] = sofa_resp_sf.astype(np.float32)
    # 2) Creatinine-only renal SOFA (invariant when urine_24h_ml is 59% absent in West hospitals)
    sofa_ren_cr = np.where(cr >= 5.0, 4, np.where(cr >= 3.5, 3, np.where(cr >= 2.0, 2, np.where(cr >= 1.2, 1, 0))))
    d["sofa_ren_cr_only"] = sofa_ren_cr.astype(np.float32)
    # 3) Observed-organ-normalized SOFA summary (avoids artificially shrinking total SOFA when GCS/ABG/Urine are unrecorded)
    obs_resp = (~np.isnan(d["pf_ratio"])).astype(np.float32) if "pf_ratio" in d else np.zeros(n, dtype=np.float32)
    obs_coag = (~np.isnan(d["plt_min"])).astype(np.float32) if "plt_min" in d else np.zeros(n, dtype=np.float32)
    obs_liv = (~np.isnan(d["bili_max"])).astype(np.float32) if "bili_max" in d else np.zeros(n, dtype=np.float32)
    obs_cv = ((~np.isnan(d["map_min"])) | (vaso_n > 0)).astype(np.float32) if "map_min" in d else np.zeros(n, dtype=np.float32)
    obs_cns = (~np.isnan(d["gcs_min"])).astype(np.float32) if "gcs_min" in d else np.zeros(n, dtype=np.float32)
    obs_ren = ((~np.isnan(d["creat_max"])) | (~np.isnan(d["urine_24h_ml"]))).astype(np.float32) if {"creat_max", "urine_24h_ml"}.issubset(d.keys()) else np.ones(n, dtype=np.float32)
    obs_cnt = np.maximum(obs_resp + obs_coag + obs_liv + obs_cv + obs_cns + obs_ren, 1.0)
    d["sofa_obs_mean"] = (d["sofa_proxy_total"] / obs_cnt).astype(np.float32)
    d["sofa_obs_max"] = np.maximum.reduce([
        sofa_resp * obs_resp,
        sofa_coag * obs_coag,
        sofa_liv * obs_liv,
        sofa_cv * obs_cv,
        sofa_cns * obs_cns,
        sofa_ren * obs_ren,
    ]).astype(np.float32)
    d["sofa_obs_frac_ge2"] = (d["organ_fail_ge2_cnt"] / obs_cnt).astype(np.float32)

    feat_cols = sorted([c for c in d.keys() if c not in EXCLUDE_FEATURE_COLS])
    for c in feat_cols:
        d[c] = np.asarray(d[c], dtype=np.float32)
    return d, feat_cols


def make_raw_west_shift_augmented(
    raw_tbl: Table,
    y_arr: np.ndarray,
    aug_frac: float = 1.0,
    west_block_prob: float = 0.35,
    gcs_motor_only_prob: float = 0.25,
    med_surg_remap_prob: float = 0.50,
    seed: int = SEED,
) -> Tuple[Table, np.ndarray]:
    """Apply West-pattern EHR dropout on RAW columns BEFORE feature engineering (fixes v4.2 Bugs #1 & #2)."""
    rng = np.random.default_rng(seed)
    n = table_len(raw_tbl)
    n_aug = max(1, int(round(n * aug_frac)))
    replace = n_aug > n
    idx = rng.choice(n, size=n_aug, replace=replace)
    aug_tbl = table_slice(raw_tbl, idx)
    y_aug = np.asarray(y_arr, dtype=np.int8)[idx].copy()

    stream_names = list(RAW_STREAM_COLS.keys())
    extra_streams = [s for s in stream_names if s not in ("gcs", "urine", "abg")]
    present_map = {s: [c for c in cols if c in aug_tbl] for s, cols in RAW_STREAM_COLS.items()}

    is_west_block = rng.random(n_aug) < west_block_prob
    is_motor_only = rng.random(n_aug) < gcs_motor_only_prob
    is_med_surg = rng.random(n_aug) < med_surg_remap_prob

    stream_masks: Dict[str, np.ndarray] = {s: np.zeros(n_aug, dtype=bool) for s in stream_names}
    for s in ("gcs", "urine", "abg"):
        stream_masks[s] |= is_west_block

    for i in range(n_aug):
        if is_west_block[i]:
            k_extra = int(rng.integers(0, 3))
            if k_extra > 0:
                for s in rng.choice(extra_streams, size=k_extra, replace=False):
                    stream_masks[str(s)][i] = True
        else:
            k = int(rng.integers(1, 5))
            for s in rng.choice(stream_names, size=k, replace=False):
                stream_masks[str(s)][i] = True

    for s, mask in stream_masks.items():
        if not np.any(mask):
            continue
        for c in present_map[s]:
            col_arr = _to_float_array(aug_tbl[c])
            col_arr[mask] = np.nan
            aug_tbl[c] = col_arr

    # Independent gcs_motor_min sub-score dropout (leaving total gcs_min/max/last intact!)
    if "gcs_motor_min" in aug_tbl:
        gm = _to_float_array(aug_tbl["gcs_motor_min"])
        gm[is_motor_only] = np.nan
        aug_tbl["gcs_motor_min"] = gm

    if "unit_cat" in aug_tbl:
        uc = np.asarray(aug_tbl["unit_cat"], dtype=object).copy()
        uc[is_med_surg] = "MED_SURG"
        aug_tbl["unit_cat"] = uc.astype(str)

    comb_tbl = table_concat(raw_tbl, aug_tbl)
    y_comb = np.concatenate([np.asarray(y_arr, dtype=np.int8), y_aug])
    perm = rng.permutation(len(y_comb))
    return table_slice(comb_tbl, perm), y_comb[perm]


def fit_platt(raw_p: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    logits = safe_logit(raw_p)
    yf = np.asarray(y, dtype=np.float64)

    def nll(params: np.ndarray) -> float:
        q = logit_to_prob(params[0] * logits + params[1])
        return -float(np.mean(yf * np.log(q + 1e-12) + (1.0 - yf) * np.log(1.0 - q + 1e-12)))

    res = minimize(nll, np.array([1.0, 0.0]), bounds=[(0.3, 3.0), (-2.5, 2.5)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def apply_platt(raw_p: np.ndarray, a: float, b: float) -> np.ndarray:
    return logit_to_prob(a * safe_logit(raw_p) + b)


def fit_frozen_base_missingness_gamma(
    raw_p_aug: np.ndarray,
    y_aug: np.ndarray,
    miss_frac_aug: np.ndarray,
    a0: float,
    b0: float,
) -> float:
    """Fit ONLY scalar gamma >= 0 on dropout-augmented MIMIC DEV_VAL while keeping unaugmented (a0, b0) FROZEN.

    Prevents synthetic-dropout prevalence drift from shifting b0 upward (which degraded v4.3 ICU O:E to 0.7611).
    """
    logits = safe_logit(raw_p_aug)
    yf = np.asarray(y_aug, dtype=np.float64)
    mf = np.clip(np.asarray(miss_frac_aug, dtype=np.float64), 0.0, 1.0)
    z_base = a0 * logits + b0

    def nll(params: np.ndarray) -> float:
        q = logit_to_prob(z_base / np.exp(params[0] * mf))
        return -float(np.mean(yf * np.log(q + 1e-12) + (1.0 - yf) * np.log(1.0 - q + 1e-12)))

    res = minimize(nll, np.array([0.0]), bounds=[(0.0, 2.0)], method="L-BFGS-B")
    return float(res.x[0])


def fit_missingness_temperature_scaling(
    raw_p: np.ndarray,
    y: np.ndarray,
    miss_frac: np.ndarray,
) -> Tuple[float, float, float]:
    """Fit zero-shot missingness-aware temperature scaling strictly on MIMIC DEV_VAL (+ dropout copies):

        z_cal = (a0 * logit(p) + b0) / exp(gamma * m_frac),   gamma >= 0.
    """
    logits = safe_logit(raw_p)
    yf = np.asarray(y, dtype=np.float64)
    mf = np.clip(np.asarray(miss_frac, dtype=np.float64), 0.0, 1.0)

    def nll(params: np.ndarray) -> float:
        a0, b0, gamma = params[0], params[1], params[2]
        temp = np.exp(gamma * mf)
        q = logit_to_prob((a0 * logits + b0) / temp)
        return -float(np.mean(yf * np.log(q + 1e-12) + (1.0 - yf) * np.log(1.0 - q + 1e-12)))

    res = minimize(
        nll,
        np.array([1.0, 0.0, 0.25]),
        bounds=[(0.3, 3.0), (-2.5, 2.5), (0.0, 2.5)],
        method="L-BFGS-B",
    )
    return float(res.x[0]), float(res.x[1]), float(res.x[2])


def apply_missingness_temperature_scaling(
    raw_p: np.ndarray,
    miss_frac: np.ndarray,
    a0: float,
    b0: float,
    gamma: float,
) -> np.ndarray:
    logits = safe_logit(raw_p)
    mf = np.clip(np.asarray(miss_frac, dtype=np.float64), 0.0, 1.0)
    return logit_to_prob((a0 * logits + b0) / np.exp(gamma * mf))


def fit_oof_hospital_intercept_sensitivity(
    raw_p: np.ndarray,
    y: np.ndarray,
    hospitals: np.ndarray,
    n_splits: int = 5,
) -> np.ndarray:
    """Optional NON_ZERO_SHOT_SENSITIVITY arm: hospital-grouped OOF intercept shift (never mixed with Zero-Shot)."""
    logits = safe_logit(raw_p)
    y = np.asarray(y, dtype=np.float64)
    hospitals = np.asarray(hospitals).astype(str)
    uniq_h = np.unique(hospitals)
    k = min(n_splits, len(uniq_h))
    if k < 2:
        return logit_to_prob(logits)
    gkf = GroupKFold(n_splits=k)
    out = np.zeros_like(raw_p, dtype=np.float64)
    for itr, iva in gkf.split(logits.reshape(-1, 1), y, hospitals):
        z_tr, y_tr = logits[itr], y[itr]

        def obj(arr: np.ndarray) -> float:
            q = logit_to_prob(z_tr + arr[0])
            return -float(np.mean(y_tr * np.log(q + 1e-12) + (1.0 - y_tr) * np.log(1.0 - q + 1e-12)))

        res = minimize(obj, np.array([0.0]), bounds=[(-2.0, 2.0)], method="L-BFGS-B")
        out[iva] = logit_to_prob(logits[iva] + float(res.x[0]))
    return out


def _evaluate_single_arm_pack02_gates(
    arm_name: str,
    y_ex: np.ndarray,
    p_ex: np.ndarray,
    eval_tbl: Table,
    apache4a_col: str,
    best_gbdt_auroc: float,
    best_gbdt_brier: float,
    uncertainty_score: Optional[np.ndarray],
    hold_mask: Optional[np.ndarray],
    n_boot_dca: int = 200,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Evaluate any arm on the EXACT Pack #02 primary + Stage-2 remediation gates (zero gate-moving!)."""
    verify_predictions_non_degenerate(y_ex.tolist(), p_ex.tolist(), arm_name)
    auroc = float(roc_auc_score(y_ex, p_ex))
    auprc = float(average_precision_score(y_ex, p_ex))
    brier = float(brier_score_loss(y_ex, p_ex))
    cal = fit_calibration_slope_intercept(y_ex, p_ex)
    cal_bins = compute_calibration_bins(y_ex, p_ex, n_bins=15)
    ece = float(compute_ece(y_ex, p_ex, 15))

    ap4a_vals = _to_float_array(eval_tbl[apache4a_col])
    ap_mask = np.isfinite(ap4a_vals) & (ap4a_vals >= 0.0) & (ap4a_vals <= 1.0)
    idx_ap = np.where(ap_mask)[0]
    ap_p = np.clip(ap4a_vals[idx_ap], 1e-6, 1.0 - 1e-6)
    g_ap_auc = float(roc_auc_score(y_ex[idx_ap], p_ex[idx_ap]))
    ap_auc = float(roc_auc_score(y_ex[idx_ap], ap_p))
    g_ap_br = float(brier_score_loss(y_ex[idx_ap], p_ex[idx_ap]))
    ap_br = float(brier_score_loss(y_ex[idx_ap], ap_p))

    eligible_sgs: List[Tuple[str, float]] = []
    west_audit: Dict[str, Any] = {"status": "WEST_STRATUM_ABSENT"}
    subgroups: Dict[str, Any] = {}
    hosps_arr = np.asarray(eval_tbl["hospital_hmac"]).astype(str)
    total_hosps = int(len(np.unique(hosps_arr)))
    total_stays = int(len(y_ex))

    for col in ("region", "teachingstatus", "numbedscategory"):
        if col not in eval_tbl:
            continue
        col_vals = np.asarray(eval_tbl[col]).astype(str)
        col_keys: List[Tuple[str, int]] = []
        col_stays: Dict[str, int] = {}
        has_masked_hosp = False
        for val in sorted(set(col_vals.tolist())):
            idx = np.where(col_vals == val)[0]
            n_ev = int(y_ex[idx].sum())
            if len(idx) >= 50 and n_ev >= 10:
                auc_sg = float(roc_auc_score(y_ex[idx], p_ex[idx]))
                cal_sg = fit_calibration_slope_intercept(y_ex[idx], p_ex[idx])
                nh_raw = int(len(np.unique(hosps_arr[idx])))
                nh_m = mask_p7(nh_raw)
                if is_masked_p7(nh_m):
                    has_masked_hosp = True
                sg_key = f"{col}={val}"
                col_keys.append((sg_key, nh_raw))
                col_stays[sg_key] = int(len(idx))
                subgroups[sg_key] = {
                    "n_stays": mask_p7(len(idx)),
                    "n_hospitals": nh_m,
                    "auroc": round(auc_sg, 4),
                    "brier": round(float(brier_score_loss(y_ex[idx], p_ex[idx])), 4),
                    "calibration_slope": cal_sg["calibration_slope"],
                    "oe_ratio": cal_sg["oe_ratio"],
                }
                if col in ("region", "teachingstatus") and val not in ("Unknown", "nan", "") and len(idx) >= 150 and n_ev >= 15:
                    eligible_sgs.append((sg_key, auc_sg))
                if col == "region" and val == "West":
                    w_idx_ap = idx[ap_mask[idx]]
                    if len(w_idx_ap) >= 30 and len(np.unique(y_ex[w_idx_ap])) == 2:
                        w_g_auc = float(roc_auc_score(y_ex[w_idx_ap], p_ex[w_idx_ap]))
                        w_a_auc = float(roc_auc_score(y_ex[w_idx_ap], np.clip(ap4a_vals[w_idx_ap], 1e-6, 1.0 - 1e-6)))
                        delta_w = w_g_auc - w_a_auc
                    else:
                        w_g_auc, w_a_auc, delta_w = float("nan"), float("nan"), float("nan")
                    west_audit = {
                        "status": "AUDITED",
                        "n_stays": mask_p7(len(idx)),
                        "n_hospitals": nh_m,
                        "auroc_all_west": round(auc_sg, 4),
                        "matched_auroc_arm": round(w_g_auc, 4) if np.isfinite(w_g_auc) else None,
                        "matched_auroc_apache4a": round(w_a_auc, 4) if np.isfinite(w_a_auc) else None,
                        "matched_delta_auroc_vs_apache4a": round(delta_w, 4) if np.isfinite(delta_w) else None,
                        "calibration_slope": cal_sg["calibration_slope"],
                        "oe_ratio": cal_sg["oe_ratio"],
                        "r2_west_pass": bool(
                            np.isfinite(delta_w)
                            and delta_w >= 0.0
                            and (0.80 <= cal_sg["calibration_slope"] <= 1.20)
                        ),
                    }
        omitted_hosps = total_hosps - sum(n for _, n in col_keys)
        omitted_stays = total_stays - sum(col_stays.values())
        if has_masked_hosp or (0 < omitted_hosps < 10):
            unmasked = sorted([(k, n) for k, n in col_keys if not is_masked_p7(subgroups[k]["n_hospitals"])], key=lambda kv: kv[1])
            n_masked = sum(1 for k, _ in col_keys if is_masked_p7(subgroups[k]["n_hospitals"]))
            if ((n_masked == 1 and omitted_hosps == 0) or (n_masked == 0 and 0 < omitted_hosps < 10)) and unmasked:
                subgroups[unmasked[0][0]]["n_hospitals"] = "MASKED_P7_COMPLEMENT"
        if 0 < omitted_stays < 10 and col_keys:
            smallest_st = min(col_stays, key=lambda k: col_stays[k])
            subgroups[smallest_st]["n_stays"] = "MASKED_P7_COMPLEMENT"

    if eligible_sgs:
        worst_sg_name, worst_sg_auc = min(eligible_sgs, key=lambda kv: kv[1])
        g6_pass = bool(worst_sg_auc >= 0.82)
    else:
        worst_sg_name, worst_sg_auc = "NO_ELIGIBLE_SUBGROUP", float("nan")
        g6_pass = False

    clusters = hosps_arr
    if uncertainty_score is None:
        uncertainty_score = binary_entropy(p_ex)
    if hold_mask is None:
        q90 = float(np.quantile(uncertainty_score, 0.90))
        hold_mask = uncertainty_score >= q90

    hold_audit = compute_hold_3x3_and_risk_coverage(
        y=y_ex, p=p_ex, hold_mask=hold_mask, uncertainty_score=uncertainty_score,
        clusters=clusters, decision_threshold=0.5, n_boot=n_boot_dca, seed=seed + 17,
    )
    workload_table = compute_fixed_budget_workload_table(
        y=y_ex, p=p_ex, candidate_uncertainty=uncertainty_score, clusters=clusters,
        budgets=(0.05, 0.10, 0.20), decision_threshold=0.5, n_boot=n_boot_dca, seed=seed + 29,
        candidate_label=f"{arm_name}_uncertainty",
    )
    sg_automation: Dict[str, Any] = {}
    for col in ("region", "teachingstatus"):
        if col in eval_tbl:
            sg_automation.update(
                compute_subgroup_automation_audit(
                    y=y_ex, p=p_ex, hold_mask=hold_mask,
                    subgroup_series=eval_tbl[col].tolist(), subgroup_col_name=col,
                    decision_threshold=0.5, min_n=50,
                )
            )

    dca_ap = compute_dca_with_cluster_bootstrap(
        y=y_ex[idx_ap], clusters=clusters[idx_ap],
        models={arm_name: p_ex[idx_ap], "APACHE_IVa": ap_p},
        primary_model=arm_name, hold_mask=hold_mask[idx_ap],
        thresholds=(0.05, 0.10, 0.15, 0.20), comparator_names=("APACHE_IVa",),
        n_boot=n_boot_dca, seed=seed + 43,
    )
    r4_dca_pass = all(
        bool(row["delta_nb_vs_comparators"]["APACHE_IVa"]["ci_low_gt_0_continuous"])
        for row in dca_ap["curve"]
    )

    gate_checks = {
        "G1_ext_auroc_ge_085": bool(auroc >= 0.85),
        "G2_beats_apache4a_auroc": bool(g_ap_auc > ap_auc) if arm_name != "APACHE_IVa" else False,
        "G3_beats_apache4a_brier": bool(g_ap_br < ap_br) if arm_name != "APACHE_IVa" else False,
        "G4_beats_or_matches_best_single_gbdt": bool(auroc >= best_gbdt_auroc - 0.001 and brier <= best_gbdt_brier + 0.001),
        "G5_zero_shot_ece_le_003": bool(ece <= 0.030),
        "G6_subgroup_min_auroc_ge_082": g6_pass,
        "R1_global_slope_oe_08_to_12": bool((0.80 <= cal["calibration_slope"] <= 1.20) and (0.80 <= cal["oe_ratio"] <= 1.20)),
        "R2_west_matched_ge_apache_and_slope": bool(west_audit.get("r2_west_pass", False)),
        "R3_hold_enrichment_ci_low_gt_1": bool(hold_audit["hold_vs_decided_enrichment"]["selective_gate_ci_low_gt_1"]),
        "R4_continuous_dca_beats_apache4a": r4_dca_pass if arm_name != "APACHE_IVa" else False,
    }

    return {
        "arm": arm_name,
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "brier": round(brier, 4),
        "ece_15bin": round(ece, 4),
        "calibration": cal,
        "cal_bins_15": cal_bins,
        "apache4a_matched": {
            "arm_auroc": round(g_ap_auc, 4),
            "apache4a_auroc": round(ap_auc, 4),
            "delta_auroc": round(g_ap_auc - ap_auc, 4),
            "arm_brier": round(g_ap_br, 4),
            "apache4a_brier": round(ap_br, 4),
            "delta_brier": round(g_ap_br - ap_br, 4),
        },
        "west_subgroup_audit": west_audit,
        "worst_eligible_stratum": {"name": worst_sg_name, "auroc": round(worst_sg_auc, 4) if eligible_sgs else None},
        "subgroups": subgroups,
        "hold_3x3_and_risk_coverage": hold_audit,
        "clinical_workload_table": workload_table,
        "subgroup_automation_audit": sg_automation,
        "dca_vs_apache4a": dca_ap,
        "gates": gate_checks,
        "pack02_primary_6_pass": bool(all(gate_checks[k] for k in ("G1_ext_auroc_ge_085", "G2_beats_apache4a_auroc", "G3_beats_apache4a_brier", "G4_beats_or_matches_best_single_gbdt", "G5_zero_shot_ece_le_003", "G6_subgroup_min_auroc_ge_082"))),
        "all_10_remediation_gates_pass": bool(all(gate_checks.values())),
    }


def compute_d22_bucket_b_readiness(
    y_ex: np.ndarray,
    p_v43: np.ndarray,
    p_best_gbdt: np.ndarray,
    u_v43: np.ndarray,
    hold_thresh_v43: float,
    eval_tbl: Table,
    apache4a_col: str,
    n_draws: int = 500,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Directive 22 readiness simulation on Bucket B (k = n_hospitals cluster bootstrap draws)."""
    hosps_arr = np.asarray(eval_tbl["hospital_hmac"]).astype(str)
    all_hosps = sorted(set(hosps_arr.tolist()))
    hosp_groups = {h: np.where(hosps_arr == h)[0] for h in all_hosps}
    k_h = len(all_hosps)
    ap4a = _to_float_array(eval_tbl[apache4a_col])
    regions = np.asarray(eval_tbl["region"]).astype(str) if "region" in eval_tbl else np.full(len(y_ex), "Unknown")
    rng = np.random.default_rng(seed + 777)

    pass_primary = 0
    pass_full = 0
    valid_draws = 0
    for _ in range(n_draws):
        sampled = rng.choice(all_hosps, size=k_h, replace=True)
        idx = np.concatenate([hosp_groups[h] for h in sampled])
        yi, pi, bi = y_ex[idx], p_v43[idx], p_best_gbdt[idx]
        if len(np.unique(yi)) < 2:
            continue
        valid_draws += 1
        auc_g = float(roc_auc_score(yi, pi))
        br_g = float(brier_score_loss(yi, pi))
        ece_g = float(compute_ece(yi, pi, 15))
        auc_b = float(roc_auc_score(yi, bi))
        br_b = float(brier_score_loss(yi, bi))

        ap_m = np.isfinite(ap4a[idx]) & (ap4a[idx] >= 0.0) & (ap4a[idx] <= 1.0)
        if int(ap_m.sum()) < 30 or len(np.unique(yi[ap_m])) < 2:
            continue
        auc_g_ap = float(roc_auc_score(yi[ap_m], pi[ap_m]))
        auc_ap = float(roc_auc_score(yi[ap_m], np.clip(ap4a[idx[ap_m]], 1e-6, 1.0 - 1e-6)))
        br_g_ap = float(brier_score_loss(yi[ap_m], pi[ap_m]))
        br_ap = float(brier_score_loss(yi[ap_m], np.clip(ap4a[idx[ap_m]], 1e-6, 1.0 - 1e-6)))

        reg_i = regions[idx]
        sg_aucs = []
        west_ok = False
        for rv in sorted(set(reg_i.tolist())):
            if rv in ("Unknown", "nan", ""):
                continue
            rm = reg_i == rv
            if int(rm.sum()) >= 150 and int(yi[rm].sum()) >= 15 and len(np.unique(yi[rm])) == 2:
                sg_aucs.append(float(roc_auc_score(yi[rm], pi[rm])))
                if rv == "West":
                    w_ap = rm & ap_m
                    if int(w_ap.sum()) >= 30 and len(np.unique(yi[w_ap])) == 2:
                        w_dg = float(roc_auc_score(yi[w_ap], pi[w_ap])) - float(roc_auc_score(yi[w_ap], np.clip(ap4a[idx[w_ap]], 1e-6, 1.0 - 1e-6)))
                        w_cal = fit_calibration_slope_intercept(yi[rm], pi[rm])
                        west_ok = bool(w_dg >= 0.0 and 0.80 <= w_cal["calibration_slope"] <= 1.20)

        p6 = bool(
            auc_g >= 0.85
            and auc_g_ap > auc_ap
            and br_g_ap < br_ap
            and auc_g >= auc_b - 0.001
            and br_g <= br_b + 0.001
            and ece_g <= 0.030
            and len(sg_aucs) >= 1
            and min(sg_aucs) >= 0.82
        )
        if p6:
            pass_primary += 1

        cal_i = fit_calibration_slope_intercept(yi, pi)
        hm = u_v43[idx] >= hold_thresh_v43
        err_i = ((pi >= 0.5).astype(np.int8) != yi).astype(np.int8)
        if np.any(hm) and np.any(~hm) and float(np.mean(err_i[~hm])) > 0:
            enr_i = float(np.mean(err_i[hm])) / float(np.mean(err_i[~hm]))
        else:
            enr_i = 0.0
        if p6 and (0.80 <= cal_i["calibration_slope"] <= 1.20) and (0.80 <= cal_i["oe_ratio"] <= 1.20) and west_ok and (enr_i > 1.0):
            pass_full += 1

    rate_primary = pass_primary / max(valid_draws, 1)
    rate_full = pass_full / max(valid_draws, 1)
    return {
        "n_draws_valid": int(valid_draws),
        "n_hospitals_cluster_size": mask_p7(k_h),
        "d22_primary_6gate_pass_rate": round(rate_primary, 4),
        "d22_full_remediation_pass_rate": round(rate_full, 4),
        "d22_threshold": 0.80,
        "verdict": "READINESS_PASS_ELIGIBLE_FOR_2B_REVIEW" if rate_full >= 0.80 else "HOLD_DO_NOT_OPEN_BUCKET_A",
    }


def make_synthetic_icu_cohorts(
    n_mimic: int = 1200,
    n_eicu: int = 1400,
    n_hospitals: int = 24,
    seed: int = SEED,
) -> Tuple[Table, Table]:
    """Generate zero-PHI synthetic MIMIC DEV & eICU Bucket-B-like cohorts with realistic West EHR missingness."""
    rng = np.random.default_rng(seed)

    def _gen_base(n: int, is_eicu: bool) -> Table:
        severity = rng.normal(0.0, 1.0, size=n)
        age = np.clip(64.0 + 14.0 * rng.normal(0, 1, size=n) + 3.5 * severity, 18.0, 95.0)
        hr_early = np.clip(88.0 + 15.0 * severity + rng.normal(0, 10, size=n), 40.0, 180.0)
        hr_late = np.clip(hr_early + 4.0 * severity + rng.normal(0, 6, size=n), 40.0, 180.0)
        map_min = np.clip(66.0 - 11.0 * severity + rng.normal(0, 8, size=n), 30.0, 120.0)
        spo2_min = np.clip(95.0 - 3.5 * np.maximum(severity, 0) + rng.normal(0, 2, size=n), 60.0, 100.0)
        rr_max = np.clip(22.0 + 5.0 * severity + rng.normal(0, 3, size=n), 10.0, 50.0)
        sbp_min = np.clip(map_min + 26.0 + rng.normal(0, 6, size=n), 50.0, 180.0)
        temp_min = np.clip(36.4 - 0.3 * severity + rng.normal(0, 0.5, size=n), 33.0, 41.0)
        temp_max = np.clip(temp_min + 1.0 + np.abs(rng.normal(0, 0.5, size=n)), 34.0, 42.0)

        lactate_max = np.clip(np.exp(0.35 + 0.55 * severity + rng.normal(0, 0.35, size=n)), 0.4, 25.0)
        lactate_min = np.clip(lactate_max * rng.uniform(0.45, 0.9, size=n), 0.3, 20.0)
        lactate_last = np.clip(lactate_min + (lactate_max - lactate_min) * (0.4 + 0.2 * (severity > 0.5)), 0.3, 25.0)
        creat_max = np.clip(np.exp(0.15 + 0.40 * severity + rng.normal(0, 0.4, size=n)), 0.3, 14.0)
        creat_min = np.clip(creat_max * rng.uniform(0.6, 0.95, size=n), 0.2, 12.0)
        bun_max = np.clip(creat_max * 18.0 + rng.normal(0, 6, size=n), 5.0, 180.0)
        plt_min = np.clip(210.0 - 45.0 * severity + rng.normal(0, 40, size=n), 10.0, 600.0)
        bili_max = np.clip(np.exp(-0.1 + 0.45 * severity + rng.normal(0, 0.5, size=n)), 0.2, 30.0)
        alb_min = np.clip(3.4 - 0.35 * severity + rng.normal(0, 0.4, size=n), 1.4, 5.2)
        ast_max = np.clip(np.exp(3.4 + 0.5 * severity + rng.normal(0, 0.6, size=n)), 10.0, 8000.0)
        alt_max = np.clip(ast_max * rng.uniform(0.5, 1.1, size=n), 10.0, 8000.0)
        inr_max = np.clip(1.1 + 0.28 * np.maximum(severity, 0) + rng.normal(0, 0.15, size=n), 0.8, 8.0)
        ptt_max = np.clip(31.0 + 7.0 * np.maximum(severity, 0) + rng.normal(0, 5, size=n), 18.0, 150.0)
        na_max = np.clip(140.0 + rng.normal(0, 4, size=n), 120.0, 165.0)
        na_min = np.clip(na_max - np.abs(rng.normal(2.5, 1.5, size=n)), 115.0, 160.0)
        cl_max = np.clip(104.0 + rng.normal(0, 4, size=n), 85.0, 130.0)
        hco3_min = np.clip(23.0 - 2.6 * severity + rng.normal(0, 2.5, size=n), 6.0, 40.0)
        k_max = np.clip(4.3 + 0.25 * severity + rng.normal(0, 0.5, size=n), 2.5, 8.5)
        k_min = np.clip(k_max - np.abs(rng.normal(0.5, 0.3, size=n)), 2.0, 7.5)
        glu_max = np.clip(160.0 + 25.0 * severity + rng.normal(0, 35, size=n), 50.0, 600.0)
        glu_min = np.clip(glu_max - np.abs(rng.normal(40.0, 20.0, size=n)), 35.0, 400.0)

        gcs_min = np.clip(np.round(14.0 - 2.8 * np.maximum(severity + 0.3, 0) + rng.normal(0, 1.4, size=n)), 3.0, 15.0)
        gcs_max = np.clip(gcs_min + rng.integers(0, 4, size=n), 3.0, 15.0)
        gcs_last = np.clip(gcs_min + rng.integers(0, 3, size=n), 3.0, 15.0)
        gcs_motor_min = np.clip(np.round(gcs_min * 0.4), 1.0, 6.0)

        urine_24h = np.clip(1650.0 - 520.0 * severity + rng.normal(0, 450, size=n), 0.0, 7000.0)
        urine_6h = np.clip(urine_24h * rng.uniform(0.18, 0.35, size=n), 0.0, 2500.0)
        weight_kg = np.clip(79.0 + rng.normal(0, 16, size=n), 40.0, 180.0)
        fio2_max = np.clip(35.0 + 18.0 * np.maximum(severity, 0) + rng.normal(0, 10, size=n), 21.0, 100.0)
        fio2_mean = np.clip(fio2_max * rng.uniform(0.7, 0.98, size=n), 21.0, 100.0)
        peep_max = np.clip(5.0 + 3.0 * np.maximum(severity, 0) + rng.normal(0, 1.5, size=n), 0.0, 24.0)
        vent_flag = (severity + rng.normal(0, 0.7, size=n) > 0.35).astype(np.float64)
        vaso_flag = (severity + rng.normal(0, 0.7, size=n) > 0.55).astype(np.float64)
        vaso_n = np.where(vaso_flag > 0.5, 1.0 + (severity > 1.3).astype(float), 0.0)
        pao2_min = np.clip(115.0 - 22.0 * severity + rng.normal(0, 20, size=n), 35.0, 450.0)
        paco2_max = np.clip(41.0 + 5.0 * severity + rng.normal(0, 6, size=n), 18.0, 110.0)
        ph_min = np.clip(7.37 - 0.055 * severity + rng.normal(0, 0.04, size=n), 6.85, 7.60)
        ph_max = np.clip(ph_min + np.abs(rng.normal(0.06, 0.03, size=n)), 6.95, 7.68)

        z_hosp = -2.45 + 1.55 * severity + 0.025 * (age - 65.0) + 0.45 * vaso_flag + 0.25 * vent_flag
        z_icu = -3.05 + 1.75 * severity + 0.020 * (age - 65.0) + 0.55 * vaso_flag + 0.35 * vent_flag
        y_hosp = (rng.random(n) < logit_to_prob(z_hosp)).astype(np.int8)
        y_icu = np.minimum(y_hosp, (rng.random(n) < logit_to_prob(z_icu)).astype(np.int8))

        t: Table = {
            "age": age,
            "pre_icu_los_hr": np.clip(rng.exponential(12.0, size=n), 0.0, 300.0),
            "hr_early": hr_early, "hr_late": hr_late, "hr_max": np.maximum(hr_early, hr_late) + 8.0, "hr_min": np.minimum(hr_early, hr_late) - 8.0,
            "rr_early": rr_max - 4.0, "rr_late": rr_max - 1.0, "rr_max": rr_max, "rr_min": np.clip(rr_max - 8.0, 6.0, 40.0),
            "spo2_early": spo2_min + 2.0, "spo2_late": spo2_min + 1.5, "spo2_max": np.minimum(100.0, spo2_min + 4.0), "spo2_min": spo2_min,
            "sbp_early": sbp_min + 18.0, "sbp_late": sbp_min + 14.0, "sbp_max": sbp_min + 32.0, "sbp_min": sbp_min,
            "map_early": map_min + 10.0, "map_late": map_min + 8.0, "map_max": map_min + 20.0, "map_min": map_min,
            "temp_min": temp_min, "temp_max": temp_max, "temp_mean": 0.5 * (temp_min + temp_max), "temp_std": 0.35 * (temp_max - temp_min), "temp_last": temp_max - 0.3,
            "lactate_max": lactate_max, "lactate_min": lactate_min, "lactate_last": lactate_last,
            "creat_max": creat_max, "creat_min": creat_min, "creat_last": creat_max,
            "bun_max": bun_max, "plt_min": plt_min, "bili_max": bili_max, "alb_min": alb_min,
            "ast_max": ast_max, "alt_max": alt_max, "inr_max": inr_max, "ptt_max": ptt_max,
            "na_max": na_max, "na_min": na_min, "cl_max": cl_max, "hco3_min": hco3_min,
            "k_max": k_max, "k_min": k_min, "glu_max": glu_max, "glu_min": glu_min,
            "gcs_min": gcs_min, "gcs_max": gcs_max, "gcs_last": gcs_last, "gcs_motor_min": gcs_motor_min,
            "urine_24h_ml": urine_24h, "urine_first6h_ml": urine_6h, "weight_kg": weight_kg,
            "fio2_max": fio2_max, "fio2_mean": fio2_mean, "peep_max": peep_max, "vent_flag": vent_flag,
            "vasopressor_flag": vaso_flag, "vasopressor_n_agents": vaso_n,
            "pao2_min": pao2_min, "paco2_max": paco2_max, "ph_min": ph_min, "ph_max": ph_max,
            "hosp_mortality": y_hosp, "icu_mortality": y_icu,
        }
        if is_eicu:
            hosp_ids = [f"h_syn_{i:02d}" for i in range(n_hospitals)]
            reg_names = ["Midwest", "South", "Northeast", "West"]
            hosp_reg = {h: reg_names[i % 4] for i, h in enumerate(hosp_ids)}
            hosp_teach = {h: ("True" if i % 3 == 0 else "False") for i, h in enumerate(hosp_ids)}
            hosp_beds = {h: (">= 500" if i % 2 == 0 else "250 - 499") for i, h in enumerate(hosp_ids)}
            h_assign = rng.choice(hosp_ids, size=n)
            t["hospital_hmac"] = h_assign.astype(str)
            t["uniquepid_hmac"] = np.array([f"p_syn_{i:05d}" for i in range(n)], dtype=str)
            t["region"] = np.array([hosp_reg[h] for h in h_assign], dtype=str)
            t["teachingstatus"] = np.array([hosp_teach[h] for h in h_assign], dtype=str)
            t["numbedscategory"] = np.array([hosp_beds[h] for h in h_assign], dtype=str)
            t["unit_cat"] = rng.choice(UNIT_CATS, size=n, p=[0.12, 0.10, 0.12, 0.06, 0.55, 0.05]).astype(str)
            ap_noise = rng.normal(0.0, 0.55, size=n)
            t["apache4a_hosp_prob"] = np.clip(logit_to_prob(0.82 * z_hosp + ap_noise), 1e-4, 0.999)
            t["apache4a_icu_prob"] = np.clip(logit_to_prob(0.82 * z_icu + ap_noise), 1e-4, 0.999)
            t["apache4_hosp_prob"] = t["apache4a_hosp_prob"].copy()
            t["apache4_icu_prob"] = t["apache4a_icu_prob"].copy()
            is_west = t["region"] == "West"
            for col_group, p_w, p_nw in [
                (RAW_STREAM_COLS["gcs"], 0.49, 0.25),
                (RAW_STREAM_COLS["urine"], 0.59, 0.27),
                (RAW_STREAM_COLS["abg"], 0.67, 0.54),
                (RAW_STREAM_COLS["lactate"], 0.45, 0.35),
            ]:
                drop_m = np.where(is_west, rng.random(n) < p_w, rng.random(n) < p_nw)
                for c in col_group:
                    t[c] = t[c].astype(np.float64)
                    t[c][drop_m] = np.nan
            motor_extra = np.where(is_west, rng.random(n) < 0.45, rng.random(n) < 0.05)
            t["gcs_motor_min"][motor_extra] = np.nan
        else:
            t["subject_hmac"] = np.array([f"m_subj_{i:05d}" for i in range(n)], dtype=str)
            t["split"] = np.where(np.arange(n) < int(0.80 * n), "DEV_TRAIN", "DEV_VAL").astype(str)
            t["unit_cat"] = rng.choice(UNIT_CATS, size=n, p=[0.30, 0.25, 0.25, 0.10, 0.05, 0.05]).astype(str)
        return t

    return _gen_base(n_mimic, is_eicu=False), _gen_base(n_eicu, is_eicu=True)


def _train_fast_synthetic_family(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    X_ex: np.ndarray,
    seed: int,
    variant: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if variant == 0:
        m = HistGradientBoostingClassifier(max_iter=25, max_depth=3, learning_rate=0.08, random_state=seed)
        m.fit(X_tr, y_tr)
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_ex)[:, 1]
    if variant == 1:
        m = HistGradientBoostingClassifier(max_iter=30, max_depth=3, l2_regularization=4.0, learning_rate=0.07, random_state=seed + 11)
        m.fit(X_tr, y_tr)
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_ex)[:, 1]
    imp = SimpleImputer(strategy="median")
    sc = RobustScaler(quantile_range=(5.0, 95.0))
    Xtr_s = np.clip(sc.fit_transform(imp.fit_transform(X_tr)), -8.0, 8.0)
    Xva_s = np.clip(sc.transform(imp.transform(X_va)), -8.0, 8.0)
    Xex_s = np.clip(sc.transform(imp.transform(X_ex)), -8.0, 8.0)
    m = LogisticRegression(C=0.25, max_iter=250, random_state=seed + 23)
    m.fit(Xtr_s, y_tr)
    return m.predict_proba(Xva_s)[:, 1], m.predict_proba(Xex_s)[:, 1]


def _cuda_available() -> bool:
    """Detect NVIDIA CUDA without importing torch in the GBDT parent process (avoids macOS libomp deadlock)."""
    return shutil.which("nvidia-smi") is not None


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_v42_post_feature_augmented(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    feat_cols: Sequence[str],
    aug_frac: float = 0.85,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact frozen v4.2 post-feature-engineering shift augmentation (used strictly for Arm 2 control)."""
    rng = np.random.default_rng(seed)
    n = len(y_arr)
    n_aug = int(round(n * aug_frac))
    idx = rng.choice(n, size=n_aug, replace=False)
    X_aug = X_arr[idx].copy()
    y_aug = y_arr[idx].copy()

    v42_groups = {
        "abg": ["ph_min", "ph_max", "pao2_min", "paco2_max", "pf_ratio"],
        "lactate": ["lactate_max", "lactate_min", "lactate_last", "lactate_delta"],
        "liver": ["bili_max", "alb_min", "ast_max", "alt_max", "ag_alb_corr"],
        "coag": ["inr_max", "ptt_max"],
        "urine": ["urine_24h_ml", "urine_first6h_ml", "urine_ml_kg_hr"],
        "gcs": ["gcs_min", "gcs_max", "gcs_last", "gcs_motor_min", "gcs_delta"],
        "resp": ["fio2_max", "fio2_mean", "peep_max", "vent_flag", "sf_ratio", "pf_ratio"],
        "temp": ["temp_min", "temp_max", "temp_mean", "temp_std", "temp_last"],
        "weight": ["weight_kg", "urine_ml_kg_hr"],
    }
    col_to_i = {c: i for i, c in enumerate(feat_cols)}
    group_indices = [[col_to_i[c] for c in cols if c in col_to_i] for cols in v42_groups.values()]
    group_indices = [g for g in group_indices if g]
    n_groups = len(group_indices)
    unit_cols_idx = [col_to_i[f"unit_{u}"] for u in UNIT_CATS if f"unit_{u}" in col_to_i]
    med_surg_idx = col_to_i.get("unit_MED_SURG")

    for r in range(n_aug):
        k = int(rng.integers(1, 5))
        for g_idx in rng.choice(n_groups, size=k, replace=False):
            X_aug[r, group_indices[g_idx]] = np.nan
        if med_surg_idx is not None and rng.random() < 0.45:
            for ui in unit_cols_idx:
                X_aug[r, ui] = 0.0
            X_aug[r, med_surg_idx] = 1.0

    X_comb = np.vstack([X_arr, X_aug])
    y_comb = np.concatenate([y_arr, y_aug])
    perm = rng.permutation(len(y_comb))
    return X_comb[perm], y_comb[perm]


def _train_pytorch_tabular_resnet_fold(
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    X_va_fold_raw: np.ndarray,
    y_va_fold: np.ndarray,
    X_va_raw: np.ndarray,
    X_ex_raw: np.ndarray,
    seed: int,
    epochs: int = 16,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run PyTorch TabularResNet in an isolated subprocess (zero OpenMP libomp collision with LightGBM/XGBoost)."""
    helper = pathlib.Path(__file__).resolve().parent / "train_resnet_subproc.py"
    require_true(helper.exists(), f"M4 BLOCK: missing helper {helper}")
    with tempfile.TemporaryDirectory(prefix="b02_resnet_") as td:
        td_p = pathlib.Path(td)
        in_npz = td_p / "in.npz"
        out_npz = td_p / "out.npz"
        np.savez(
            in_npz,
            X_tr=X_tr_raw.astype(np.float32),
            y_tr=y_tr.astype(np.int8),
            X_vf=X_va_fold_raw.astype(np.float32),
            y_vf=y_va_fold.astype(np.int8),
            X_va=X_va_raw.astype(np.float32),
            X_ex=X_ex_raw.astype(np.float32),
        )
        subprocess.run(
            [
                sys.executable,
                str(helper),
                "--in-npz", str(in_npz),
                "--out-npz", str(out_npz),
                "--seed", str(seed),
                "--epochs", str(epochs),
                "--batch-size", str(batch_size),
            ],
            check=True,
        )
        res = np.load(out_npz)
        return res["p_vf"].astype(np.float64), res["p_va"].astype(np.float64), res["p_ex"].astype(np.float64)


def _train_full_lan_family(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va_fold: np.ndarray,
    y_va_fold: np.ndarray,
    X_va: np.ndarray,
    X_ex: np.ndarray,
    seed: int,
    variant: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostClassifier

    if variant == 0:
        m = lgb.LGBMClassifier(
            n_estimators=1600, learning_rate=0.025, num_leaves=41, max_depth=7,
            min_child_samples=55, subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            reg_lambda=12.0, reg_alpha=1.0, random_state=seed + 1, n_jobs=6, verbosity=-1,
        )
        m.fit(X_tr, y_tr, eval_set=[(X_va_fold, y_va_fold)], callbacks=[lgb.early_stopping(70, verbose=False)])
        return m.predict_proba(X_va_fold)[:, 1], m.predict_proba(X_va)[:, 1], m.predict_proba(X_ex)[:, 1]
    if variant == 1:
        use_cuda = _cuda_available()
        m = xgb.XGBClassifier(
            n_estimators=1600, learning_rate=0.025, max_depth=5, min_child_weight=30,
            subsample=0.8, colsample_bytree=0.65, reg_lambda=14.0, reg_alpha=1.0,
            tree_method="hist", device="cuda" if use_cuda else "cpu", n_jobs=6,
            eval_metric="logloss", early_stopping_rounds=70, random_state=seed + 2, verbosity=0,
        )
        m.fit(X_tr, y_tr, eval_set=[(X_va_fold, y_va_fold)], verbose=False)
        return m.predict_proba(X_va_fold)[:, 1], m.predict_proba(X_va)[:, 1], m.predict_proba(X_ex)[:, 1]
    if variant == 2:
        use_cuda = _cuda_available()
        m = CatBoostClassifier(
            iterations=2200, learning_rate=0.028, depth=6, l2_leaf_reg=14.0,
            task_type="GPU" if use_cuda else "CPU", thread_count=6,
            eval_metric="Logloss", random_seed=seed + 3, verbose=0,
        )
        m.fit(X_tr, y_tr, eval_set=(X_va_fold, y_va_fold), early_stopping_rounds=90, verbose=False)
        return m.predict_proba(X_va_fold)[:, 1], m.predict_proba(X_va)[:, 1], m.predict_proba(X_ex)[:, 1]
    return _train_pytorch_tabular_resnet_fold(X_tr, y_tr, X_va_fold, y_va_fold, X_va, X_ex, seed=seed + 4, epochs=16, batch_size=512)


def run_endpoint_phase2a(
    mimic_raw: Table,
    eval_raw: Table,
    target_col: str,
    apache4a_col: str,
    ep_name: str,
    fast_smoke: bool,
    include_intercept_sensitivity: bool = False,
) -> Dict[str, Any]:
    """Run full 4-arm Phase 2a remediation evaluation for one ICU mortality endpoint."""
    splits = np.asarray(mimic_raw["split"]).astype(str)
    m_tr_raw = table_slice(mimic_raw, np.where(splits == "DEV_TRAIN")[0])
    m_va_raw = table_slice(mimic_raw, np.where(splits == "DEV_VAL")[0])
    verify_split_isolation(
        m_tr_raw["subject_hmac"].astype(str).tolist(),
        m_va_raw["subject_hmac"].astype(str).tolist(),
        f"mimic_dev_tr_va_{ep_name}",
    )

    m_tr_tbl, feat_m = engineer_icu_features_v43(m_tr_raw)
    m_va_tbl, feat_va = engineer_icu_features_v43(m_va_raw)
    eval_tbl, feat_e = engineer_icu_features_v43(eval_raw)
    require_true(feat_m == feat_va == feat_e, f"M1 BLOCK: feature mismatch mimic={len(feat_m)} eval={len(feat_e)}")
    feat_cols = feat_m

    X_tr = table_to_matrix(m_tr_tbl, feat_cols)
    y_tr = np.asarray(m_tr_tbl[target_col], dtype=np.int8)
    g_tr = np.asarray(m_tr_raw["subject_hmac"]).astype(str)
    X_va = table_to_matrix(m_va_tbl, feat_cols)
    y_va = np.asarray(m_va_tbl[target_col], dtype=np.int8)
    X_ex = table_to_matrix(eval_tbl, feat_cols)
    y_ex = np.asarray(eval_tbl[target_col], dtype=np.int8)
    require_true(len(np.unique(y_ex)) == 2, f"M1 BLOCK: eval {ep_name} has <2 outcome classes")

    t_ep = time.time()
    if not fast_smoke:
        print(f"\n[Phase 2a / {ep_name}] MIMIC tr={len(y_tr)} va={len(y_va)} | EVAL={len(y_ex)} ({len(np.unique(eval_tbl['hospital_hmac']))} hosp) | feats={len(feat_cols)}", flush=True)

    # Arm 3: B1_LogReg_Recal (MIMIC-recalibrated linear positive control)
    imp = SimpleImputer(strategy="median")
    sc = RobustScaler(quantile_range=(5.0, 95.0))
    Xtr_lr = np.clip(sc.fit_transform(imp.fit_transform(X_tr)), -8.0, 8.0)
    Xva_lr = np.clip(sc.transform(imp.transform(X_va)), -8.0, 8.0)
    Xex_lr = np.clip(sc.transform(imp.transform(X_ex)), -8.0, 8.0)
    b1 = LogisticRegression(C=0.2, max_iter=800, random_state=SEED).fit(Xtr_lr, y_tr)
    va_b1_raw = b1.predict_proba(Xva_lr)[:, 1]
    ex_b1_raw = b1.predict_proba(Xex_lr)[:, 1]
    a_b1, b_b1 = fit_platt(va_b1_raw, y_va)
    ex_b1_recal = apply_platt(ex_b1_raw, a_b1, b_b1)

    if fast_smoke:
        gbdt_base = HistGradientBoostingClassifier(max_iter=25, max_depth=4, learning_rate=0.06, random_state=SEED)
        gbdt_base.fit(X_tr, y_tr)
        ex_best_gbdt = gbdt_base.predict_proba(X_ex)[:, 1]
        best_gbdt_name = "HistGBDT_smoke"
    else:
        import lightgbm as lgb
        import xgboost as xgb
        from catboost import CatBoostClassifier

        use_cuda = _cuda_available()
        b2 = lgb.LGBMClassifier(
            n_estimators=1200, learning_rate=0.03, num_leaves=47, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_lambda=5.0,
            random_state=SEED, verbosity=-1, n_jobs=6,
        )
        b2.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
        p_b2 = b2.predict_proba(X_ex)[:, 1]

        b3 = xgb.XGBClassifier(
            n_estimators=1200, learning_rate=0.03, max_depth=6, min_child_weight=20,
            subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0,
            tree_method="hist", device="cuda" if use_cuda else "cpu", n_jobs=6,
            eval_metric="logloss", early_stopping_rounds=60, random_state=SEED, verbosity=0,
        )
        b3.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        p_b3 = b3.predict_proba(X_ex)[:, 1]

        b4 = CatBoostClassifier(
            iterations=1800, learning_rate=0.035, depth=6, l2_leaf_reg=8.0,
            task_type="GPU" if use_cuda else "CPU", thread_count=6,
            eval_metric="Logloss", random_seed=SEED, verbose=0,
        )
        b4.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=80, verbose=False)
        p_b4 = b4.predict_proba(X_ex)[:, 1]

        single_gbdts = {"B2_LightGBM": p_b2, "B3_XGBoost": p_b3, "B4_CatBoost": p_b4}
        best_gbdt_name = max(single_gbdts.keys(), key=lambda k: float(roc_auc_score(y_ex, single_gbdts[k])))
        ex_best_gbdt = single_gbdts[best_gbdt_name]
        print(f"  [{ep_name}] Single GBDTs done ({time.time()-t_ep:.1f}s) best={best_gbdt_name} AUROC={roc_auc_score(y_ex, ex_best_gbdt):.4f}", flush=True)

    best_gbdt_auroc = float(roc_auc_score(y_ex, ex_best_gbdt))
    best_gbdt_brier = float(brier_score_loss(y_ex, ex_best_gbdt))

    # Arm 2: GALENOS_v42_Frozen control (apples-to-apples 5-fold post-feature-masked ensemble on real data!)
    n_splits = 2 if fast_smoke else 5
    n_fam = 3 if fast_smoke else 4
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    if fast_smoke:
        v42_va_f = np.zeros((len(y_va), 3), dtype=np.float64)
        v42_ex_f = np.zeros((len(y_ex), 3), dtype=np.float64)
        for j in range(3):
            vp, ep = _train_fast_synthetic_family(X_tr, y_tr, X_va, X_ex, SEED + 200 + j * 17, variant=j)
            v42_va_f[:, j] = vp
            v42_ex_f[:, j] = ep
        L_va_v42 = np.column_stack([safe_logit(v42_va_f[:, j]) for j in range(3)])
        L_ex_v42 = np.column_stack([safe_logit(v42_ex_f[:, j]) for j in range(3)])
        a_42, b_42 = fit_platt(logit_to_prob(np.mean(L_va_v42, axis=1)), y_va)
        ex_v42 = apply_platt(logit_to_prob(np.mean(L_ex_v42, axis=1)), a_42, b_42)
    else:
        v42_oof_f = np.zeros((len(y_tr), n_fam), dtype=np.float64)
        v42_va_f = np.zeros((len(y_va), n_fam), dtype=np.float64)
        v42_ex_f = np.zeros((len(y_ex), n_fam), dtype=np.float64)
        for fi, (itr, iva) in enumerate(sgkf.split(X_tr, y_tr, g_tr)):
            verify_split_isolation(g_tr[itr].tolist(), g_tr[iva].tolist(), f"v42_fold_{fi}_{ep_name}")
            f_seed = SEED + fi * 101
            X_aug42, y_aug42 = make_v42_post_feature_augmented(X_tr[itr], y_tr[itr], feat_cols, aug_frac=0.85, seed=f_seed)
            for j in range(n_fam):
                vo, vv, ve = _train_full_lan_family(X_aug42, y_aug42, X_tr[iva], y_tr[iva], X_va, X_ex, f_seed + j * 13, variant=j)
                v42_oof_f[iva, j] = vo
                v42_va_f[:, j] += vv / n_splits
                v42_ex_f[:, j] += ve / n_splits
            print(f"  [{ep_name}] Arm2 v4.2 fold {fi+1}/{n_splits} done ({time.time()-t_ep:.1f}s)", flush=True)
            gc.collect()
        L_oof_v42 = np.zeros_like(v42_oof_f)
        L_va_v42 = np.zeros_like(v42_va_f)
        L_ex_v42 = np.zeros_like(v42_ex_f)
        for j in range(n_fam):
            aj, bj = fit_platt(v42_oof_f[:, j], y_tr)
            L_oof_v42[:, j] = aj * safe_logit(v42_oof_f[:, j]) + bj
            L_va_v42[:, j] = aj * safe_logit(v42_va_f[:, j]) + bj
            L_ex_v42[:, j] = aj * safe_logit(v42_ex_f[:, j]) + bj

        def stack_obj_v42(raw_w: np.ndarray) -> float:
            ww = np.exp(raw_w - np.max(raw_w))
            ww = ww / np.sum(ww)
            p = logit_to_prob(L_oof_v42 @ ww)
            nll = -float(np.mean(y_tr * np.log(p + 1e-12) + (1.0 - y_tr) * np.log(1.0 - p + 1e-12)))
            br = float(np.mean((p - y_tr) ** 2))
            return 0.6 * nll + 0.4 * br

        res_w42 = minimize(stack_obj_v42, np.zeros(n_fam), method="Nelder-Mead")
        w42 = np.exp(res_w42.x - np.max(res_w42.x))
        w42 = w42 / np.sum(w42)
        a_42, b_42 = fit_platt(logit_to_prob(L_va_v42 @ w42), y_va)
        ex_v42 = apply_platt(logit_to_prob(L_ex_v42 @ w42), a_42, b_42)
        print(f"  [{ep_name}] Arm2 v4.2 complete ({time.time()-t_ep:.1f}s) AUROC={roc_auc_score(y_ex, ex_v42):.4f}", flush=True)

    u_v42_logit = np.std(L_ex_v42, axis=1)
    hold_thresh_v42 = float(np.quantile(np.std(L_va_v42, axis=1), 0.90))
    hold_mask_v42 = u_v42_logit >= hold_thresh_v42

    # Arm 1: GALENOS_v43_ZeroShot — RAW-BEFORE-FEATURE West dropout + T(m) + Probability-space u_v43

    m_va_aug_raw, y_va_aug = make_raw_west_shift_augmented(
        m_va_raw, y_va, aug_frac=0.80, west_block_prob=0.45, gcs_motor_only_prob=0.30, seed=SEED + 999
    )
    m_va_aug_tbl, _ = engineer_icu_features_v43(m_va_aug_raw)
    X_va_aug = table_to_matrix(m_va_aug_tbl, feat_cols)
    mfrac_va_aug = compute_core_stream_missing_frac(m_va_aug_raw)
    mfrac_va = compute_core_stream_missing_frac(m_va_raw)
    mfrac_ex = compute_core_stream_missing_frac(eval_raw)

    oof_f = np.zeros((len(y_tr), n_fam), dtype=np.float64)
    va_f = np.zeros((len(y_va), n_fam), dtype=np.float64)
    va_aug_f = np.zeros((len(y_va_aug), n_fam), dtype=np.float64)
    ex_f = np.zeros((len(y_ex), n_fam), dtype=np.float64)

    for fi, (itr, iva) in enumerate(sgkf.split(X_tr, y_tr, g_tr)):
        verify_split_isolation(g_tr[itr].tolist(), g_tr[iva].tolist(), f"v43_fold_{fi}_{ep_name}")
        f_seed = SEED + fi * 101
        raw_aug_tbl, y_aug = make_raw_west_shift_augmented(
            table_slice(m_tr_raw, itr), y_tr[itr],
            aug_frac=0.85 if fast_smoke else 1.20,
            west_block_prob=0.35 if fast_smoke else 0.50,
            gcs_motor_only_prob=0.25 if fast_smoke else 0.45,
            seed=f_seed,
        )
        aug_feat_tbl, _ = engineer_icu_features_v43(raw_aug_tbl)
        X_aug = table_to_matrix(aug_feat_tbl, feat_cols)

        X_va_stack = np.vstack([X_va, X_va_aug])
        for j in range(n_fam):
            if fast_smoke:
                vp_comb, ep = _train_fast_synthetic_family(X_aug, y_aug, X_va_stack, X_ex, f_seed + j * 13, variant=j)
                vp_oof, _ = _train_fast_synthetic_family(X_aug, y_aug, X_tr[iva], X_tr[iva][:2], f_seed + j * 13, variant=j)
            else:
                vp_oof, vp_comb, ep = _train_full_lan_family(X_aug, y_aug, X_tr[iva], y_tr[iva], X_va_stack, X_ex, f_seed + j * 13, variant=j)
            oof_f[iva, j] = vp_oof
            va_f[:, j] += vp_comb[:len(y_va)] / n_splits
            va_aug_f[:, j] += vp_comb[len(y_va):] / n_splits
            ex_f[:, j] += ep / n_splits
        if not fast_smoke:
            print(f"  [{ep_name}] Arm1 v4.3 fold {fi+1}/{n_splits} done ({time.time()-t_ep:.1f}s)", flush=True)
            gc.collect()

    L_oof = np.zeros_like(oof_f)
    L_va = np.zeros_like(va_f)
    L_va_aug = np.zeros_like(va_aug_f)
    L_ex = np.zeros_like(ex_f)
    P_va_cal = np.zeros_like(va_f)
    P_ex_cal = np.zeros_like(ex_f)
    for j in range(n_fam):
        aj, bj = fit_platt(oof_f[:, j], y_tr)
        L_oof[:, j] = aj * safe_logit(oof_f[:, j]) + bj
        L_va[:, j] = aj * safe_logit(va_f[:, j]) + bj
        L_va_aug[:, j] = aj * safe_logit(va_aug_f[:, j]) + bj
        L_ex[:, j] = aj * safe_logit(ex_f[:, j]) + bj
        P_va_cal[:, j] = logit_to_prob(L_va[:, j])
        P_ex_cal[:, j] = logit_to_prob(L_ex[:, j])

    def stack_obj(raw_w: np.ndarray) -> float:
        ww = np.exp(raw_w - np.max(raw_w))
        ww = ww / np.sum(ww)
        p = logit_to_prob(L_oof @ ww)
        nll = -float(np.mean(y_tr * np.log(p + 1e-12) + (1.0 - y_tr) * np.log(1.0 - p + 1e-12)))
        br = float(np.mean((p - y_tr) ** 2))
        return 0.6 * nll + 0.4 * br

    res_w = minimize(stack_obj, np.zeros(n_fam), method="Nelder-Mead")
    w = np.exp(res_w.x - np.max(res_w.x))
    w = w / np.sum(w)

    va_blend = logit_to_prob(L_va @ w)
    va_aug_blend = logit_to_prob(L_va_aug @ w)
    ex_blend = logit_to_prob(L_ex @ w)

    # v4.3.1: Fit (a0, b0) strictly on UNAUGMENTED MIMIC DEV_VAL (prevents synthetic-dropout b0 upward drift),
    # then fit scalar gamma >= 0 on dropout-augmented DEV_VAL with (a0, b0) FROZEN!
    a0, b0 = fit_platt(va_blend, y_va)
    gamma = fit_frozen_base_missingness_gamma(va_aug_blend, y_va_aug, mfrac_va_aug, a0, b0)
    va_v43 = apply_missingness_temperature_scaling(va_blend, mfrac_va, a0, b0, gamma)
    ex_v43 = apply_missingness_temperature_scaling(ex_blend, mfrac_ex, a0, b0, gamma)

    # v4.3.1 Primary HOLD triage: pure calibrated binary entropy H(p) (proven empirically superior/parsimonious vs u_v43
    # at fixed 5%/10%/20% clinician review budgets in S-20261221-6338), while keeping u_v43_prob_space logged as diagnostic!
    u_va_dict = compute_probability_space_uncertainty(P_va_cal, ensemble_prob=va_v43, core_missing_frac=mfrac_va)
    u_ex_dict = compute_probability_space_uncertainty(P_ex_cal, ensemble_prob=ex_v43, core_missing_frac=mfrac_ex)
    hold_thresh_v43 = float(np.quantile(u_va_dict["baseline_entropy_hp"], 0.90))
    hold_mask_v43 = u_ex_dict["baseline_entropy_hp"] >= hold_thresh_v43

    ap4a_full = _to_float_array(eval_tbl[apache4a_col])
    ap4a_valid = ap4a_full[np.isfinite(ap4a_full) & (ap4a_full >= 0.0) & (ap4a_full <= 1.0)]
    ap4a_med = float(np.median(ap4a_valid)) if len(ap4a_valid) else 0.1
    ap4a_filled = np.clip(np.where(np.isfinite(ap4a_full) & (ap4a_full >= 0.0) & (ap4a_full <= 1.0), ap4a_full, ap4a_med), 1e-6, 1.0 - 1e-6)

    n_boot_dca = 30 if fast_smoke else 500
    arms_out = {
        "GALENOS_v43_ZeroShot": _evaluate_single_arm_pack02_gates(
            "GALENOS_v43_ZeroShot", y_ex, ex_v43, eval_tbl, apache4a_col, best_gbdt_auroc, best_gbdt_brier,
            uncertainty_score=u_ex_dict["baseline_entropy_hp"], hold_mask=hold_mask_v43, n_boot_dca=n_boot_dca, seed=SEED,
        ),
        "GALENOS_v42_Frozen": _evaluate_single_arm_pack02_gates(
            "GALENOS_v42_Frozen", y_ex, ex_v42, eval_tbl, apache4a_col, best_gbdt_auroc, best_gbdt_brier,
            uncertainty_score=u_v42_logit, hold_mask=hold_mask_v42, n_boot_dca=n_boot_dca, seed=SEED + 1,
        ),
        "B1_LogReg_Recal": _evaluate_single_arm_pack02_gates(
            "B1_LogReg_Recal", y_ex, ex_b1_recal, eval_tbl, apache4a_col, best_gbdt_auroc, best_gbdt_brier,
            uncertainty_score=binary_entropy(ex_b1_recal), hold_mask=None, n_boot_dca=n_boot_dca, seed=SEED + 2,
        ),
        "APACHE_IVa": _evaluate_single_arm_pack02_gates(
            "APACHE_IVa", y_ex, ap4a_filled, eval_tbl, apache4a_col, best_gbdt_auroc, best_gbdt_brier,
            uncertainty_score=binary_entropy(ap4a_filled), hold_mask=None, n_boot_dca=n_boot_dca, seed=SEED + 3,
        ),
    }

    sensitivity_arm: Optional[Dict[str, Any]] = None
    if include_intercept_sensitivity:
        ex_v43_adapt = fit_oof_hospital_intercept_sensitivity(ex_v43, y_ex, eval_tbl["hospital_hmac"])
        sensitivity_arm = {
            "classification": "NON_ZERO_SHOT_SENSITIVITY_EXCLUDED_FROM_HEADLINE",
            "evaluation": _evaluate_single_arm_pack02_gates(
                "GALENOS_v43_HospInterceptAdapted", y_ex, ex_v43_adapt, eval_tbl, apache4a_col, best_gbdt_auroc, best_gbdt_brier,
                uncertainty_score=u_ex_dict["baseline_entropy_hp"], hold_mask=hold_mask_v43, n_boot_dca=n_boot_dca, seed=SEED + 4,
            ),
        }

    d22_readiness = compute_d22_bucket_b_readiness(
        y_ex=y_ex, p_v43=ex_v43, p_best_gbdt=ex_best_gbdt, u_v43=u_ex_dict["baseline_entropy_hp"],
        hold_thresh_v43=hold_thresh_v43, eval_tbl=eval_tbl, apache4a_col=apache4a_col,
        n_draws=15 if fast_smoke else 500, seed=SEED,
    )

    u_v43_diag_workload = compute_fixed_budget_workload_table(
        y=y_ex, p=ex_v43, candidate_uncertainty=u_ex_dict["u_v43_prob_space"],
        clusters=np.asarray(eval_tbl["hospital_hmac"]).astype(str),
        budgets=(0.05, 0.10, 0.20), decision_threshold=0.5, n_boot=n_boot_dca, seed=SEED + 31,
        candidate_label="u_v43_composite_diagnostic",
    )

    if not fast_smoke:
        print(
            f"  [{ep_name}] DONE in {time.time()-t_ep:.1f}s | v43.1 AUROC={arms_out['GALENOS_v43_ZeroShot']['auroc']:.4f} "
            f"O:E={arms_out['GALENOS_v43_ZeroShot']['calibration']['oe_ratio']:.4f} "
            f"West_dAP={arms_out['GALENOS_v43_ZeroShot']['west_subgroup_audit'].get('matched_delta_auroc_vs_apache4a')} "
            f"West_slope={arms_out['GALENOS_v43_ZeroShot']['west_subgroup_audit'].get('calibration_slope')} "
            f"HOLD_enr={arms_out['GALENOS_v43_ZeroShot']['hold_3x3_and_risk_coverage']['hold_vs_decided_enrichment']['error_rate_ratio_hold_over_decided']} "
            f"D22_full={d22_readiness['d22_full_remediation_pass_rate']}",
            flush=True,
        )
        gc.collect()

    return {
        "endpoint": ep_name,
        "engine_revision": "v4.3.1",
        "strongest_single_gbdt": best_gbdt_name,
        "v43_missingness_temp_params_mimic_only": {"a0": round(a0, 4), "b0": round(b0, 4), "gamma": round(gamma, 4)},
        "v43_stack_weights_lgb_xgb_cb_resnet": [round(float(x), 4) for x in w],
        "v43_primary_hold_metric": "binary_entropy_Hp",
        "v43_prob_space_hold_threshold_mimic_q90": round(hold_thresh_v43, 5),
        "v43_composite_uncertainty_diagnostic_workload": u_v43_diag_workload,
        "arms": arms_out,
        "non_zero_shot_sensitivity_arm": sensitivity_arm,
        "directive22_bucket_b_readiness": d22_readiness,
    }


def run_counterfactual_suite() -> Dict[str, str]:
    cf: Dict[str, str] = {}
    checks = [
        ("M1_bucket_a_label_blocked", lambda: assert_bucket_a_untouched(None, "SEALED_BUCKET_A", ["h1"])),
        ("M1_bucket_a_path_blocked", lambda: assert_bucket_a_untouched(pathlib.Path("eicu_bucket_a_24h.parquet"), "BUCKET_B_CV", ["h1"])),
        ("M1_hospital_overlap_blocked", lambda: assert_bucket_a_untouched(None, "BUCKET_B_CV", ["h1", "h2"], ["h2", "h3"])),
        ("M3_oracle_copy_blocked", lambda: verify_predictions_non_degenerate([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0], "cf")),
        ("M3_constant_collapse_blocked", lambda: verify_predictions_non_degenerate([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5], "cf")),
        ("M3_nan_blocked", lambda: verify_predictions_non_degenerate([0, 1, 0, 1], [0.2, float("nan"), 0.8, 0.1], "cf")),
    ]
    for name, fn in checks:
        try:
            fn()
            cf[name] = "FAIL_NOT_BLOCKED"
        except GateViolation:
            cf[name] = "BLOCK_CONFIRMED"
    require_true(all(v == "BLOCK_CONFIRMED" for v in cf.values()), f"M4 BLOCK: counterfactual failure {cf}")
    return cf


def run_phase2a_pipeline(
    mode: str,
    mimic_parquet: Optional[pathlib.Path] = None,
    eval_parquet: Optional[pathlib.Path] = None,
    holdout_label: str = "SYNTHETIC_SMOKE_2A",
    forbidden_bucket_a_hospitals: Optional[Sequence[str]] = None,
    include_intercept_sensitivity: bool = False,
) -> Dict[str, Any]:
    require_true(mode in ("synthetic_smoke", "phase2a_bucket_b_cv"), f"M1 BLOCK: unsupported mode {mode}")
    if mode == "synthetic_smoke":
        mimic_raw, eval_raw = make_synthetic_icu_cohorts(n_mimic=500, n_eicu=640, n_hospitals=16)
        fast_smoke = True
    else:
        require_true(mimic_parquet is not None and mimic_parquet.exists(), "M1 BLOCK: missing --mimic-parquet")
        require_true(eval_parquet is not None and eval_parquet.exists(), "M1 BLOCK: missing --eval-parquet")
        mimic_raw = read_parquet_table(mimic_parquet)
        eval_raw = read_parquet_table(eval_parquet)
        for bad in RAW_IDENTIFIER_BANLIST:
            require_true(bad not in mimic_raw, f"M1 BLOCK: raw ID {bad} present in mimic parquet")
            require_true(bad not in eval_raw, f"M1 BLOCK: raw ID {bad} present in eval parquet")
        fast_smoke = False

    assert_bucket_a_untouched(
        eval_parquet,
        holdout_label,
        np.unique(np.asarray(eval_raw["hospital_hmac"]).astype(str)).tolist(),
        forbidden_bucket_a_hospitals=forbidden_bucket_a_hospitals,
    )

    ep_hosp = run_endpoint_phase2a(
        mimic_raw, eval_raw, "hosp_mortality", "apache4a_hosp_prob", "InHospital_Mortality_24h",
        fast_smoke=fast_smoke, include_intercept_sensitivity=include_intercept_sensitivity,
    )
    ep_icu = run_endpoint_phase2a(
        mimic_raw, eval_raw, "icu_mortality", "apache4a_icu_prob", "ICU_Mortality_24h",
        fast_smoke=fast_smoke, include_intercept_sensitivity=include_intercept_sensitivity,
    )
    cf = run_counterfactual_suite()

    payload: Dict[str, Any] = {
        "schema_version": "galenos-b02-eicu-v43.1-phase2a-v1",
        "mode": mode,
        "holdout_label": holdout_label,
        "sealed_bucket_a_rows_read": 0,
        "forbidden_bucket_a_hospitals_checked": len(forbidden_bucket_a_hospitals) if forbidden_bucket_a_hospitals is not None else 0,
        "mimic_input_sha256": _sha256_file(mimic_parquet) if mimic_parquet is not None else None,
        "eval_input_sha256": _sha256_file(eval_parquet) if eval_parquet is not None else None,
        "execution_host": platform.node(),
        "pre_locked_claim_scope": "pre-sealed hospital-disjoint remediation confirmation within the eICU-CRD multicenter network (NOT an independent new external validation cohort)",
        "regulatory_status": "NOT_CLEARED_DRY_LAB_ONLY",
        "human_auditor_signature": None,
        "is_human_approval": False,
        "seed": SEED,
        "endpoints": {
            "InHospital_Mortality_24h": ep_hosp,
            "ICU_Mortality_24h": ep_icu,
        },
        "counterfactual_audit": cf,
    }
    p7_errs = audit_p7_differential_suppression(payload)
    require_true(len(p7_errs) == 0, f"P7 BLOCK: small-cell leakage detected: {p7_errs[:3]}")
    h = compute_receipt_hash(payload)
    return {"result": payload, "p7_audit_violations": 0, "output_hash": h}


def main() -> int:
    ap = argparse.ArgumentParser(description="GALENOS B02 eICU v43 Phase 2a Remediation Harness")
    ap.add_argument("--mode", choices=["synthetic_smoke", "phase2a_bucket_b_cv"], required=True)
    ap.add_argument("--mimic-parquet", type=pathlib.Path, default=None)
    ap.add_argument("--eval-parquet", type=pathlib.Path, default=None)
    ap.add_argument("--holdout-label", type=str, default="BUCKET_B_PHASE2A_CV")
    ap.add_argument("--forbidden-bucket-a-hospitals-json", type=pathlib.Path, default=None)
    ap.add_argument("--include-intercept-sensitivity", action="store_true")
    ap.add_argument("--out-json", type=pathlib.Path, required=True)
    args = ap.parse_args()

    forb_h: Optional[List[str]] = None
    if args.forbidden_bucket_a_hospitals_json is not None:
        raw_forb = json.loads(args.forbidden_bucket_a_hospitals_json.read_text(encoding="utf-8"))
        forb_h = [str(x) for x in raw_forb]

    rec = run_phase2a_pipeline(
        mode=args.mode,
        mimic_parquet=args.mimic_parquet,
        eval_parquet=args.eval_parquet,
        holdout_label=args.holdout_label,
        forbidden_bucket_a_hospitals=forb_h,
        include_intercept_sensitivity=args.include_intercept_sensitivity,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(canonical_json_bytes(rec))
    print(f"[B02 eICU v43 Phase 2a {args.mode}] DONE output_hash={rec['output_hash']} p7=0", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
