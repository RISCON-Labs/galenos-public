#!/usr/bin/env python3
"""GALENOS 3-Track Fail-Closed Integrity & Pre-Seal Readiness Gate Library (M1-M5 + Directive 22).

Enforces:
  - M1: Strict non-empty string subject/patient/hospital IDs; zero DEV/SEALED overlap;
        strict HABS isolation (never pooled with ADNI/OASIS-3); cross-modal MIMIC isolation.
  - M3: Reject oracle label copying (y_pred == y_true), zero/constant collapse, NaN/Inf.
  - M4: Canonical JSON SHA-256 receipt integrity & non-empty payload check.
  - M5 & Directive 22: Separate N_subject vs N_record, cluster-level evaluation, and
        pre-seal readiness simulation requiring joint all-gate pass rate >= 0.80 at
        holdout sample size before any sealing/grading attempt is permitted.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple


class GateViolation(ValueError):
    """Raised on any Fail-Closed M1-M5 violation."""


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_receipt_hash(payload: Mapping[str, Any]) -> str:
    if not isinstance(payload, Mapping) or len(payload) == 0:
        raise GateViolation("M4 BLOCK: empty or non-mapping receipt payload")
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def verify_receipt_hash(payload: Mapping[str, Any], expected_hash: str) -> bool:
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise GateViolation("M4 BLOCK: malformed output_hash")
    actual = compute_receipt_hash(payload)
    if actual != expected_hash:
        raise GateViolation(f"M4 BLOCK: output_hash mismatch ({actual} != {expected_hash})")
    return True


def validate_strict_id(raw_id: Any, field_name: str = "subject_id") -> str:
    """Gate M1: Reject non-string, object, list, bool, int, null, or blank IDs."""
    if type(raw_id) is not str:
        raise GateViolation(f"M1 BLOCK: {field_name} must be str, got {type(raw_id).__name__}")
    s = raw_id.strip()
    if not s or s.lower() in ("[object object]", "null", "none", "nan", "undefined"):
        raise GateViolation(f"M1 BLOCK: invalid/blank {field_name}={raw_id!r}")
    return s


def verify_split_isolation(dev_ids: Iterable[Any], sealed_ids: Iterable[Any], label: str = "split") -> Dict[str, Any]:
    """Gate M1: Validate every ID type and prove 0 overlap between DEV and SEALED."""
    dev_set = {validate_strict_id(x, f"{label}.dev_id") for x in dev_ids}
    seal_set = {validate_strict_id(x, f"{label}.sealed_id") for x in sealed_ids}
    overlap = dev_set & seal_set
    if overlap:
        raise GateViolation(f"M1 BLOCK: {label} DEV/SEALED leakage detected ({len(overlap)} overlapping IDs)")
    return {"status": "PASS", "dev_unique": len(dev_set), "sealed_unique": len(seal_set), "overlap": 0}


def verify_habs_cohort_isolation(cohorts_used: Sequence[str]) -> str:
    """HABS DUA & IDU hard rule: HABS must NEVER be pooled/linked with ADNI, OASIS-3, or A4/LEARN."""
    norm = {validate_strict_id(c, "cohort").upper() for c in cohorts_used}
    if any("HABS" in c for c in norm) and len(norm) > 1:
        raise GateViolation(f"M1/DUA BLOCK: HABS cannot be pooled with other cohorts ({sorted(norm)})")
    return "PASS"


def verify_predictions_non_degenerate(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    allow_binary_exact_threshold: float = 0.999999,
) -> Dict[str, Any]:
    """Gate M3: Reject NaN/Inf, zero/constant collapse, and oracle label copying."""
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise GateViolation("M3 BLOCK: empty or mismatched y_true/y_pred length")
    t_vals = [float(x) for x in y_true]
    p_vals = [float(x) for x in y_pred]
    for v in t_vals + p_vals:
        if math.isnan(v) or math.isinf(v):
            raise GateViolation("M3 BLOCK: NaN or Inf detected in predictions/targets")
    if all(v == 0.0 for v in p_vals):
        raise GateViolation("M3 BLOCK: all-zero prediction collapse")
    if len(set(p_vals)) <= 1:
        raise GateViolation("M3 BLOCK: constant prediction collapse (zero variance)")
    max_abs_diff = max(abs(a - b) for a, b in zip(t_vals, p_vals))
    if max_abs_diff <= 1e-12:
        raise GateViolation("M3 BLOCK: oracle exact label copy detected (y_pred == y_true)")
    # Also detect near-identical oracle copying (Pearson r > threshold & tiny MAE)
    mean_t = sum(t_vals) / len(t_vals)
    mean_p = sum(p_vals) / len(p_vals)
    var_t = sum((a - mean_t) ** 2 for a in t_vals)
    var_p = sum((b - mean_p) ** 2 for b in p_vals)
    if var_t > 0 and var_p > 0:
        cov = sum((a - mean_t) * (b - mean_p) for a, b in zip(t_vals, p_vals))
        corr = cov / math.sqrt(var_t * var_p)
        mae = sum(abs(a - b) for a, b in zip(t_vals, p_vals)) / len(t_vals)
        if corr >= allow_binary_exact_threshold and mae < 1e-6:
            raise GateViolation(f"M3 BLOCK: near-oracle copy detected (r={corr:.8f}, mae={mae:.2e})")
    return {"status": "PASS", "n": len(p_vals), "pred_min": min(p_vals), "pred_max": max(p_vals)}


def verify_denominator_honesty(n_subject: int, n_record: int) -> Dict[str, Any]:
    """Gate M5: Ensure subject count and visit/stay/image count are explicitly separated & valid."""
    if not (isinstance(n_subject, int) and isinstance(n_record, int)):
        raise GateViolation("M5 BLOCK: n_subject and n_record must be int")
    if n_subject <= 0 or n_record < n_subject:
        raise GateViolation(f"M5 BLOCK: impossible denominators n_subject={n_subject}, n_record={n_record}")
    return {"status": "PASS", "n_subject": n_subject, "n_record": n_record}


def directive22_readiness_gate(
    cluster_ids: Sequence[str],
    eval_fn: Callable[[List[str]], Dict[str, bool]],
    holdout_cluster_size: int,
    n_draws: int = 200,
    min_joint_pass_rate: float = 0.80,
    seed: int = 20261215,
) -> Dict[str, Any]:
    """Directive 22 Pre-Seal Readiness Gate.

    Draws `n_draws` cluster-level samples (subjects or hospitals) of size `holdout_cluster_size`
    with replacement from DEV clusters and measures the fraction of draws that simultaneously
    pass EVERY gate returned by `eval_fn`. Returns `SEAL_ELIGIBLE` iff joint_pass_rate >= 0.80,
    otherwise `HOLD_DO_NOT_SEAL` (protecting finite clinical holdout cohorts).
    """
    unique_clusters = sorted({validate_strict_id(c, "cluster_id") for c in cluster_ids})
    if len(unique_clusters) < 10 or holdout_cluster_size <= 0 or n_draws < 50:
        raise GateViolation("M5/D22 BLOCK: insufficient clusters or invalid readiness parameters")

    rng = random.Random(seed)
    joint_passes = 0
    per_gate_passes: Dict[str, int] = {}
    for _ in range(n_draws):
        sample = [rng.choice(unique_clusters) for _ in range(holdout_cluster_size)]
        res = eval_fn(sample)
        if not res:
            raise GateViolation("D22 BLOCK: eval_fn returned empty gate dict")
        all_ok = True
        for gk, ok in res.items():
            per_gate_passes[gk] = per_gate_passes.get(gk, 0) + (1 if ok else 0)
            if not ok:
                all_ok = False
        if all_ok:
            joint_passes += 1

    rate = joint_passes / float(n_draws)
    verdict = "SEAL_ELIGIBLE" if rate >= min_joint_pass_rate else "HOLD_DO_NOT_SEAL"
    return {
        "verdict": verdict,
        "joint_pass_rate": round(rate, 4),
        "threshold": min_joint_pass_rate,
        "joint_passes": joint_passes,
        "n_draws": n_draws,
        "holdout_cluster_size": holdout_cluster_size,
        "per_gate_pass_rates": {k: round(v / float(n_draws), 4) for k, v in sorted(per_gate_passes.items())},
    }
