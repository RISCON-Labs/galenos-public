"""Pure-stdlib P7 (<10) small-cell and differential/complementary suppression auditor.

Prevents both:
  1. Direct small-cell publication (0 < count < 10 in any published cell/breakdown).
  2. Differential / algebraic reconstruction attacks where a published total plus
     remaining unmasked sibling cells or derived exact rates reconstruct a masked `<10` cell.
"""
from __future__ import annotations

from typing import Any


MASKED_SENTINELS = (
    "<10",
    "MASKED_P7",
    "MASKED_P7_COMPLEMENT",
    "MASKED_P7_ERR_LT10",
    "MASKED_P7_RATE_ERR_LT10",
)

COUNT_KEY_HINTS = (
    "true_positive",
    "true_negative",
    "false_positive",
    "false_negative",
    "decided_positive",
    "decided_negative",
    "hold_abstained",
    "confident_fn",
    "confident_fp",
    "n_pos",
    "n_neg",
    "n_events",
    "n_deaths",
    "n_hold",
    "n_decided",
    "n_images",
    "n_stays",
    "n_patients",
    "row_total",
    "n_total_stdr",
)


def is_masked_p7(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    u = val.strip()
    return u == "<10" or u.startswith("MASKED_P7")


def _is_raw_small_cell(val: Any, threshold: int = 10) -> bool:
    return type(val) is int and 0 < val < threshold


def audit_p7_differential_suppression(doc: Any, threshold: int = 10, path: str = "$") -> list[str]:
    """Recursively audit a JSON document for P7 primary and differential reconstruction leaks."""
    errors: list[str] = []

    if isinstance(doc, list):
        for idx, item in enumerate(doc):
            errors.extend(audit_p7_differential_suppression(item, threshold=threshold, path=f"{path}[{idx}]"))
        return errors

    if not isinstance(doc, dict):
        return errors

    # 1. Direct primary small-cell check on count-like keys
    for k, v in doc.items():
        kl = k.lower()
        if any(h == kl or kl.endswith("_" + h) for h in COUNT_KEY_HINTS):
            if _is_raw_small_cell(v, threshold):
                errors.append(f"P7_PRIMARY_LEAK at {path}.{k}: raw integer {v} violates 0 < n < {threshold}")

    # 2. Breakdown partition complementary suppression check:
    #    If a dict representing a partition (e.g. stdr_breakdown_p7 or matrix row) has a masked `<10` cell
    #    AND at most ONE cell is masked while a parent/sibling total exists, then knowing total + unmasked siblings
    #    algebraically reconstructs the exact `<10` cell!
    partition_values = {k: v for k, v in doc.items() if isinstance(v, (int, str)) and not isinstance(v, bool)}
    masked_keys = [k for k, v in partition_values.items() if is_masked_p7(v)]
    if masked_keys:
        # Check breakdown dictionaries specifically (3+ mutually exclusive partition buckets)
        if path.endswith("_breakdown_p7") or path.endswith("matrix_3x3") or "breakdown" in path.lower():
            if len(masked_keys) < 2 and len(partition_values) >= 2:
                errors.append(
                    f"P7_COMPLEMENTARY_LEAK at {path}: only {len(masked_keys)} cell masked ({masked_keys}) "
                    f"in partition {sorted(partition_values.keys())}; complementary suppression required"
                )

    # 3. Sight-threatening DR (STDR) specific differential attack guard:
    #    If `confident_fn_stdr_present` is True and `confident_fn_stdr_count_p7 == '<10'` while `n_total_stdr` is numeric,
    #    then `stdr_routed_to_hold_or_pos_rate` MUST be masked AND `stdr_breakdown_p7` MUST mask >= 2 cells
    #    so neither (total - decided_pos - hold) nor round(total * (1 - rate)) can recover the `<10` FN count.
    if "confident_fn_stdr_present" in doc:
        if doc.get("confident_fn_stdr_present") is True:
            fn_val = doc.get("confident_fn_stdr_count_p7")
            if _is_raw_small_cell(fn_val, threshold):
                errors.append(f"P7_STDR_PRIMARY_LEAK at {path}.confident_fn_stdr_count_p7={fn_val}")
            if is_masked_p7(fn_val):
                rate_val = doc.get("stdr_routed_to_hold_or_pos_rate")
                if isinstance(rate_val, (int, float)) and not isinstance(rate_val, bool):
                    errors.append(
                        f"P7_DIFFERENTIAL_RATE_LEAK at {path}.stdr_routed_to_hold_or_pos_rate={rate_val}: "
                        f"exact rate alongside n_total_stdr={doc.get('n_total_stdr')} algebraically recovers <10 FN cell"
                    )
                bd = doc.get("stdr_breakdown_p7")
                if isinstance(bd, dict):
                    bd_masked = [k for k, v in bd.items() if is_masked_p7(v)]
                    if len(bd_masked) < 2:
                        errors.append(
                            f"P7_STDR_COMPLEMENT_LEAK at {path}.stdr_breakdown_p7: "
                            f"expected >=2 masked cells for complementary suppression, got {bd_masked}"
                        )
                else:
                    errors.append(f"P7_STDR_MISSING_BREAKDOWN at {path}: stdr_breakdown_p7 must be present")

    # 4. Matrix row differential check: if a row has row_total (int) and exactly one of true_positive/true_negative masked
    if "row_total" in doc and type(doc["row_total"]) is int:
        row_cells = [k for k in ("true_positive", "true_negative") if k in doc]
        row_masked = [k for k in row_cells if is_masked_p7(doc[k])]
        if len(row_masked) == 1 and len(row_cells) == 2:
            errors.append(
                f"P7_ROW_DIFFERENTIAL_LEAK at {path}: numeric row_total={doc['row_total']} with single masked cell "
                f"{row_masked} allows exact subtraction recovery"
            )

    for k, v in doc.items():
        errors.extend(audit_p7_differential_suppression(v, threshold=threshold, path=f"{path}.{k}"))

    return errors
