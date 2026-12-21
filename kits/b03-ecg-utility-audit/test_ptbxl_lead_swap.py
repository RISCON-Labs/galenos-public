#!/usr/bin/env python3
"""GALENOS B03 (Paper 3) Canonical 12-Lead 500 Hz WFDB Decoder, Lead-Order Swap Gate & Unit Tests (v3.5).

Enforces Lock 1.1 & 1.2 of PROTOCOL_v3_preseal.md (remediating all v3.4 static audit P0/P1/P2 findings):
  - Canonical MIMIC-IV-ECG training channel order (0-indexed):
      [0: I, 1: II, 2: III, 3: aVR, 4: aVF, 5: aVL, 6: V1, 7: V2, 8: V3, 9: V4, 10: V5, 11: V6]
  - PTB-XL storage order swaps indices 4 <-> 5 (ch4=AVL, ch5=AVF) and uses gain=1000/mV vs 200/mV.
  - Strict WFDB format-16 grammar: exact fs == 500 Hz, n_sig == 12, n_samples == 5000, exact payload
    length == 120,000 bytes (zero truncation, zero excess bytes, zero silent zero-padding),
    exact format token == "16" (no unsupported offsets/skew), finite gain > 0, finite baseline,
    required physical unit "mV", exact 12 unique canonical lead names, and exact -32768 missing sentinel
    (preserving valid -32767 samples).
  - Computes raw 500 Hz physical-mV quality flags (flatline: std < 0.01 mV in >=2 leads; saturation:
    |x| >= 9.9 mV in >5% samples) AND 4-identity pre-median physical Einthoven/Goldberger residuals
    BEFORE temporal median centering, clipping, or float16 casting.
  - CLI accepts ONLY `--stage-a` (zero held-out/reserve file access from standalone helper).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
LIB_DIR = SCRIPT_DIR / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import galenos_3track_gates as gates  # noqa: E402
import phase2_integrity as integ  # noqa: E402

CANONICAL_MIMIC_LEADS: Tuple[str, ...] = (
    "I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"
)
CANONICAL_LEAD_TO_IDX: Dict[str, int] = {name.upper(): i for i, name in enumerate(CANONICAL_MIMIC_LEADS)}
EXPECTED_FS_HZ = 500
EXPECTED_N_SAMPLES = 5000
EXPECTED_DAT_BYTES = EXPECTED_N_SAMPLES * 12 * 2  # 120,000 bytes exact


def parse_wfdb_header_12lead(hea_text: str) -> Dict[str, Any]:
    """Strictly parse 500 Hz 12-lead format-16 WFDB .hea header (exact 13 lines, explicit /mV, matching .dat)."""
    lines = [ln.strip() for ln in hea_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    integ.require_true(len(lines) == 13, f"L1 BLOCK: .hea must have exactly 13 non-comment lines, got {len(lines)}")

    hdr_parts = lines[0].split()
    integ.require_true(len(hdr_parts) >= 4, f"L1 BLOCK: malformed WFDB header line: {lines[0]!r}")
    rec_name = hdr_parts[0]
    expected_dat_name = f"{rec_name}.dat"
    integ.require_true(hdr_parts[1].isdigit(), f"L1 BLOCK: non-integer n_sig {hdr_parts[1]!r}")
    n_sig = int(hdr_parts[1])
    fs_str = hdr_parts[2]
    integ.require_true(fs_str == "500", f"L1 BLOCK: exact fs='500' required, got {fs_str!r}")
    fs = 500
    integ.require_true(hdr_parts[3].isdigit(), f"L1 BLOCK: non-integer n_samples {hdr_parts[3]!r}")
    n_samples = int(hdr_parts[3])
    integ.require_true(n_sig == 12, f"L1 BLOCK: expected 12 signals in .hea, got {n_sig}")
    integ.require_true(n_samples == EXPECTED_N_SAMPLES, f"L1 BLOCK: expected exact {EXPECTED_N_SAMPLES} samples, got {n_samples}")

    gains: List[float] = []
    baselines: List[float] = []
    raw_names: List[str] = []
    canon_indices: List[int] = []

    for idx, ln in enumerate(lines[1:13]):
        parts = ln.split()
        integ.require_true(len(parts) >= 5, f"L1 BLOCK: malformed signal line {idx+1}: {ln!r}")
        integ.require_true(parts[0] == expected_dat_name, f"L1 BLOCK: signal file {parts[0]!r} != expected {expected_dat_name!r}")
        fmt_tok = parts[1]
        integ.require_true(fmt_tok == "16", f"L1 BLOCK: exact format '16' required (no offset/skew), got {fmt_tok!r}")

        gain_field = parts[2]
        integ.require_true("/" in gain_field, f"L1 BLOCK: explicit physical unit /mV required on line {idx+1}, got {gain_field!r}")
        g_left, units = gain_field.split("/", 1)
        integ.require_true(units == "mV", f"L1 BLOCK: unsupported physical unit /{units} on line {idx+1} (expected /mV)")

        if "(" in g_left or ")" in g_left:
            integ.require_true("(" in g_left and g_left.endswith(")"), f"L1 BLOCK: malformed gain(baseline) {gain_field!r}")
            g_tok, b_tok = g_left.split("(", 1)
            b_tok = b_tok[:-1]
            try:
                b = float(b_tok)
            except Exception as exc:
                raise gates.GateViolation(f"L1 BLOCK: unparseable baseline {gain_field!r} on line {idx+1}") from exc
        else:
            g_tok = g_left
            try:
                b = float(parts[4])
            except Exception as exc:
                raise gates.GateViolation(f"L1 BLOCK: unparseable adc_zero {parts[4]!r} on line {idx+1}") from exc

        try:
            g = float(g_tok)
        except Exception as exc:
            raise gates.GateViolation(f"L1 BLOCK: unparseable gain {gain_field!r} on line {idx+1}") from exc

        integ.require_true(math.isfinite(g) and g > 0.0, f"L1 BLOCK: non-positive/non-finite gain={g} on line {idx+1}")
        integ.require_true(math.isfinite(b), f"L1 BLOCK: non-finite baseline={b} on line {idx+1}")

        lead_name = parts[-1].strip()
        lead_key = lead_name.upper()
        integ.require_true(
            lead_key in CANONICAL_LEAD_TO_IDX,
            f"L1 BLOCK: unknown ECG lead name {lead_name!r} on line {idx+1}",
        )
        gains.append(g)
        baselines.append(b)
        raw_names.append(lead_name)
        canon_indices.append(CANONICAL_LEAD_TO_IDX[lead_key])

    integ.require_true(
        len(canon_indices) == 12 and len(set(canon_indices)) == 12,
        f"L1 BLOCK: duplicate or missing lead names in .hea: {raw_names}",
    )
    return {
        "record_name": hdr_parts[0],
        "n_sig": n_sig,
        "fs": fs,
        "n_samples": n_samples,
        "gains": gains,
        "baselines": baselines,
        "raw_names": raw_names,
        "canon_indices": canon_indices,
    }


def parse_wfdb_canonical_12lead_to_100hz(
    dat_bytes: bytes,
    hea_text: str,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode strict 500 Hz 5,000-sample format-16 12-lead ECG into canonical MIMIC order (12, 1000) float16 mV."""
    meta = parse_wfdb_header_12lead(hea_text)
    integ.require_true(
        len(dat_bytes) == EXPECTED_DAT_BYTES,
        f"L1 BLOCK: exact .dat byte length {EXPECTED_DAT_BYTES} required, got {len(dat_bytes)}",
    )

    raw_i16 = np.frombuffer(dat_bytes, dtype="<i2").reshape(EXPECTED_N_SAMPLES, 12)
    missing_mask = raw_i16 == -32768  # Exact WFDB format-16 missing sentinel ONLY (preserves -32767!)
    sig = raw_i16.astype(np.float32)

    g_arr = np.asarray(meta["gains"], dtype=np.float32)[None, :]
    b_arr = np.asarray(meta["baselines"], dtype=np.float32)[None, :]
    integ.require_true(bool(np.all(np.isfinite(g_arr)) and np.all(g_arr > 0.0) and np.all(np.isfinite(b_arr))), "L1 BLOCK: float32 gain/baseline underflow or overflow")
    mv = (sig - b_arr) / g_arr
    if bool(missing_mask.any()):
        mv[missing_mask] = 0.0
    integ.require_true(bool(np.all(np.isfinite(mv))), "L1 BLOCK: non-finite decoded physical mV waveform")

    # Explicit remap by canonical lead name into MIMIC order [I, II, III, aVR, aVF, aVL, V1..V6]
    mv_canon = np.empty_like(mv)
    for src_col, dst_col in enumerate(meta["canon_indices"]):
        mv_canon[:, dst_col] = mv[:, src_col]

    # Raw 500 Hz physical-mV waveform quality flags BEFORE temporal median centering / clipping / float16 (closes P1-06)
    raw_flatline = bool((mv_canon.std(axis=0) < 0.01).sum() >= 2)
    raw_saturation = bool((np.abs(mv_canon) >= 9.9).mean() > 0.05)

    # Identical 5-sample anti-aliased block average (500 Hz -> 100 Hz)
    dec_pre = mv_canon.reshape(1000, 5, 12).mean(axis=1).T  # (12, 1000) physical mV before DC centering

    # Exact pre-median physical-mV 4-identity Einthoven/Goldberger per-record median abs residuals
    cI, cII, cIII = dec_pre[0], dec_pre[1], dec_pre[2]
    caVR, caVF, caVL = dec_pre[3], dec_pre[4], dec_pre[5]
    pre_eg = {
        "einthoven": float(np.median(np.abs(cII - (cI + cIII)))),
        "aVR": float(np.median(np.abs(caVR + 0.5 * (cI + cII)))),
        "aVL": float(np.median(np.abs(caVL - 0.5 * (cI - cIII)))),
        "aVF": float(np.median(np.abs(caVF - 0.5 * (cII + cIII)))),
    }
    meta["n_missing_sentinel_samples"] = int(missing_mask.sum())
    meta["raw_flatline"] = raw_flatline
    meta["raw_saturation"] = raw_saturation
    meta["pre_median_einthoven_goldberger_mv"] = pre_eg
    meta["pre_median_max_residual_mv"] = max(pre_eg.values())

    dec = dec_pre - np.median(dec_pre, axis=1, keepdims=True)
    dec = np.clip(dec, -10.0, 10.0)
    return dec.astype(np.float16), meta


def verify_einthoven_goldberger_array(
    X_f16: np.ndarray,
    tol_mv: float = 0.02,
    min_pass_fraction: float = 0.99,
    cohort_label: str = "ECG",
) -> Dict[str, Any]:
    """Verify Einthoven & Goldberger physical identities on canonical MIMIC-order (N, 12, 1000) waveforms."""
    integ.require_true(
        X_f16.ndim == 3 and X_f16.shape[1] == 12 and X_f16.shape[2] == 1000,
        f"L1 BLOCK: invalid ECG tensor shape {X_f16.shape} for {cohort_label}",
    )
    N = X_f16.shape[0]
    bs = 2000
    max_mad_all = np.zeros(N, dtype=np.float32)
    mad_e = np.zeros(N, dtype=np.float32)
    mad_avr = np.zeros(N, dtype=np.float32)
    mad_avl = np.zeros(N, dtype=np.float32)
    mad_avf = np.zeros(N, dtype=np.float32)
    raw_med_all = np.zeros(N, dtype=np.float32)

    def _mad(res: np.ndarray) -> np.ndarray:
        return np.median(np.abs(res - np.median(res, axis=1, keepdims=True)), axis=1)

    for s in range(0, N, bs):
        xb = X_f16[s : s + bs].astype(np.float32)
        cI, cII, cIII = xb[:, 0, :], xb[:, 1, :], xb[:, 2, :]
        caVR, caVF, caVL = xb[:, 3, :], xb[:, 4, :], xb[:, 5, :]
        re = cII - (cI + cIII)
        ravr = caVR + 0.5 * (cI + cII)
        ravl = caVL - 0.5 * (cI - cIII)
        ravf = caVF - 0.5 * (cII + cIII)

        me, mavr, mavl, mavf = _mad(re), _mad(ravr), _mad(ravl), _mad(ravf)
        e_idx = s + len(xb)
        mad_e[s:e_idx] = me
        mad_avr[s:e_idx] = mavr
        mad_avl[s:e_idx] = mavl
        mad_avf[s:e_idx] = mavf
        max_mad_all[s:e_idx] = np.maximum.reduce([me, mavr, mavl, mavf])
        raw_med_all[s:e_idx] = np.maximum.reduce([
            np.median(np.abs(re), axis=1),
            np.median(np.abs(ravr), axis=1),
            np.median(np.abs(ravl), axis=1),
            np.median(np.abs(ravf), axis=1),
        ])

    ok_mask = max_mad_all < tol_mv
    n_pass = int(ok_mask.sum())
    n_fail = int(N - n_pass)
    pass_frac = float(n_pass / max(N, 1))
    raw_pass_frac = float((raw_med_all < tol_mv).mean())
    summary = {
        "cohort": cohort_label,
        "n_records": N,
        "tol_mv": tol_mv,
        "min_pass_fraction": min_pass_fraction,
        "n_pass": n_pass,
        "n_fail": n_fail,
        "pass_fraction": round(pass_frac, 6),
        "raw_uncentered_pass_fraction": round(raw_pass_frac, 6),
        "median_residual_mv": {
            "einthoven_II_minus_I_plus_III": round(float(np.median(mad_e)), 6),
            "goldberger_aVR": round(float(np.median(mad_avr)), 6),
            "goldberger_aVL": round(float(np.median(mad_avl)), 6),
            "goldberger_aVF": round(float(np.median(mad_avf)), 6),
        },
        "p99_max_residual_mv": round(float(np.quantile(max_mad_all, 0.99)), 6),
        "status": "PASS" if pass_frac >= min_pass_fraction else "FAIL",
    }
    integ.require_true(
        pass_frac >= min_pass_fraction,
        f"L1 BLOCK ({cohort_label}): Einthoven/Goldberger pass_fraction={pass_frac:.5f} < {min_pass_fraction} "
        f"(n_fail={n_fail}/{N}, p99={summary['p99_max_residual_mv']} mV)",
    )
    return summary


# ---------------------------------------------------------------------------
# Shared Mathematical Primitives (Harrell RCS K=5 df=4, fast_auroc, P7 mask)
# ---------------------------------------------------------------------------
def fit_harrell_rcs_knots(age_train: np.ndarray) -> np.ndarray:
    a = np.asarray(age_train, dtype=np.float64)
    a = a[np.isfinite(a)]
    knots = np.quantile(a, [0.05, 0.275, 0.50, 0.725, 0.95]).astype(np.float64)
    integ.require_true(len(knots) == 5 and bool(np.all(np.diff(knots) > 0)), f"L2 BLOCK: degenerate RCS knots {knots}")
    return knots


def transform_harrell_rcs_k5(age: np.ndarray, knots: Sequence[float]) -> np.ndarray:
    t = np.asarray(knots, dtype=np.float64)
    integ.require_true(t.shape == (5,) and bool(np.all(np.diff(t) > 0)), "L2 BLOCK: invalid K=5 knots")
    x = np.asarray(age, dtype=np.float64)
    span = t[4] - t[0]
    b0 = (x - t[2]) / span
    cols = [b0]
    for j in range(3):
        c1 = np.maximum(x - t[j], 0.0) ** 3
        c2 = np.maximum(x - t[3], 0.0) ** 3 * ((t[4] - t[j]) / (t[4] - t[3]))
        c3 = np.maximum(x - t[4], 0.0) ** 3 * ((t[3] - t[j]) / (t[4] - t[3]))
        cols.append((c1 - c2 + c3) / (span ** 2))
    return np.column_stack(cols)


def build_d1_agesex_spline_matrix(age: np.ndarray, sex_female: np.ndarray, knots: Sequence[float]) -> np.ndarray:
    sp = transform_harrell_rcs_k5(age, knots)
    sx = np.asarray(sex_female, dtype=np.float64).reshape(-1, 1)
    X = np.hstack([sp, sx, sp * sx])
    integ.require_true(X.shape[1] == 9, f"L2 BLOCK: D1 matrix expected 9 cols, got {X.shape[1]}")
    return X


def fast_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64)
    pos = yt > 0.5
    n1 = int(pos.sum())
    n0 = len(yt) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(ys, method="average")
    u = float(ranks[pos].sum() - n1 * (n1 + 1) / 2.0)
    return float(u / (n1 * n0))


def mask_p7_count_with_complement(count: int, total: int) -> Any:
    c, t = int(count), int(total)
    if 0 < c < 10:
        return "<10"
    if 0 < (t - c) < 10:
        return "MASKED_P7_COMPLEMENT"
    return c


def mask_p7_partition_1d(counts: Dict[str, int]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    masked_keys: List[str] = []
    for k, v in counts.items():
        iv = int(v)
        if 0 < iv < 10:
            out[k] = "<10"
            masked_keys.append(k)
        else:
            out[k] = iv
    if len(masked_keys) == 1:
        cands = [(int(v), k) for k, v in counts.items() if k not in masked_keys and int(v) > 0]
        if cands:
            _, k_comp = min(cands)
            out[k_comp] = "MASKED_P7_COMPLEMENT"
    return out


def mask_p7_2d_table(mat: np.ndarray) -> List[List[Any]]:
    arr = np.asarray(mat, dtype=int)
    R, C = arr.shape
    out: List[List[Any]] = [[int(arr[r, c]) for c in range(C)] for r in range(R)]
    masked = np.zeros((R, C), dtype=bool)
    for r in range(R):
        for c in range(C):
            if 0 < arr[r, c] < 10:
                out[r][c] = "<10"
                masked[r, c] = True
    changed = True
    while changed:
        changed = False
        for r in range(R):
            if int(masked[r, :].sum()) == 1:
                cands = [(arr[r, c], c) for c in range(C) if not masked[r, c] and arr[r, c] > 0]
                if not cands:
                    cands = [(arr[r, c], c) for c in range(C) if not masked[r, c]]
                if cands:
                    _, c_best = min(cands)
                    out[r][c_best] = "MASKED_P7_COMPLEMENT"
                    masked[r, c_best] = True
                    changed = True
        for c in range(C):
            if int(masked[:, c].sum()) == 1:
                cands = [(arr[r, c], r) for r in range(R) if not masked[r, c] and arr[r, c] > 0]
                if not cands:
                    cands = [(arr[r, c], r) for r in range(R) if not masked[r, c]]
                if cands:
                    _, r_best = min(cands)
                    out[r_best][c] = "MASKED_P7_COMPLEMENT"
                    masked[r_best, c] = True
                    changed = True
    return out


# ---------------------------------------------------------------------------
# Stage A Synthetic & Authenticated ECG_DEV Unit Tests (0 Holdout Access)
# ---------------------------------------------------------------------------
def _make_synthetic_hea(
    lead_names: Sequence[str],
    fs: str = "500",
    n_s: int = 5000,
    gains: Optional[Sequence[float]] = None,
    baselines: Optional[Sequence[float]] = None,
    units: str = "mV",
) -> str:
    g_list = list(gains) if gains is not None else [1000.0] * len(lead_names)
    b_list = list(baselines) if baselines is not None else [0.0] * len(lead_names)
    lines = [f"syn_rec 12 {fs} {n_s}"]
    for nm, g, b in zip(lead_names, g_list, b_list):
        lines.append(f"syn_rec.dat 16 {g:.1f}({b:.1f})/{units} 16 0 0 0 0 {nm}")
    return "\n".join(lines) + "\n"


def run_stage_a_unit_tests(ecg_dev_npy: Optional[pathlib.Path] = None, ecg_dev_prov: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    ptbxl_leads = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    t = np.linspace(0.0, 10.0, 5000, endpoint=False, dtype=np.float32)

    cI = 0.60 * np.sin(2.0 * np.pi * 1.2 * t) + 0.15 * np.cos(2.0 * np.pi * 4.0 * t)
    cII = 0.85 * np.sin(2.0 * np.pi * 1.2 * t + 0.4) - 0.10 * np.sin(2.0 * np.pi * 3.0 * t)
    cIII = cII - cI
    caVR = -0.5 * (cI + cII)
    caVL = 0.5 * (cI - cIII)
    caVF = 0.5 * (cII + cIII)
    prec = [0.40 * np.sin(2.0 * np.pi * (1.2 + 0.1 * k) * t) for k in range(6)]
    sig_ptb = np.column_stack([cI, cII, cIII, caVR, caVL, caVF, *prec])

    # 1. Heterogeneous gains (200 & 1000/mV) + nonzero baselines + PTB-XL ch4/ch5 swap
    gains_het = [200.0, 1000.0, 500.0, 1000.0, 1000.0, 200.0, 200.0, 500.0, 1000.0, 200.0, 1000.0, 500.0]
    bases_het = [10.0, -25.0, 5.0, 0.0, 12.0, -8.0, 3.0, -4.0, 7.0, 0.0, -11.0, 6.0]
    raw_i16 = np.round(sig_ptb * np.asarray(gains_het)[None, :] + np.asarray(bases_het)[None, :]).astype("<i2")
    hea_ptb = _make_synthetic_hea(ptbxl_leads, gains=gains_het, baselines=bases_het)
    dec_ptb, meta_ptb = parse_wfdb_canonical_12lead_to_100hz(raw_i16.tobytes(), hea_ptb)

    exp_avf = caVF.reshape(1000, 5).mean(axis=1); exp_avf -= np.median(exp_avf)
    exp_avl = caVL.reshape(1000, 5).mean(axis=1); exp_avl -= np.median(exp_avl)
    err_avf = float(np.max(np.abs(dec_ptb[4].astype(np.float32) - exp_avf)))
    err_avl = float(np.max(np.abs(dec_ptb[5].astype(np.float32) - exp_avl)))
    integ.require_true(err_avf < 0.005 and err_avl < 0.005, f"Heterogeneous gain/baseline swap failed: {err_avf}, {err_avl}")
    integ.require_true(meta_ptb["pre_median_max_residual_mv"] < 0.004, f"Pre-median physical residual failed: {meta_ptb['pre_median_max_residual_mv']}")
    integ.require_true(not meta_ptb["raw_flatline"] and not meta_ptb["raw_saturation"], "Clean synthetic flagged as flat/sat")

    eg_syn = verify_einthoven_goldberger_array(dec_ptb[None, :, :], tol_mv=0.02, min_pass_fraction=1.0, cohort_label="SYNTH_PTBXL")
    swapped_bad = dec_ptb.copy(); swapped_bad[[4, 5]] = swapped_bad[[5, 4]]
    unswapped_blocked = False
    try:
        verify_einthoven_goldberger_array(swapped_bad[None, :, :], tol_mv=0.02, min_pass_fraction=1.0, cohort_label="SYNTH_BAD_SWAP")
    except gates.GateViolation:
        unswapped_blocked = True
    integ.require_true(unswapped_blocked, "Einthoven/Goldberger gate failed to catch unswapped aVF/aVL")

    # Verify -32767 preserved vs -32768 sentinel zeroed
    raw_sent = np.zeros((5000, 12), dtype="<i2")
    raw_sent[0, 0] = -32767
    raw_sent[1, 0] = -32768
    _, meta_sent = parse_wfdb_canonical_12lead_to_100hz(raw_sent.tobytes(), _make_synthetic_hea(ptbxl_leads, gains=[200.0]*12))
    integ.require_true(meta_sent["n_missing_sentinel_samples"] == 1, f"Expected 1 sentinel (-32768), got {meta_sent['n_missing_sentinel_samples']}")
    integ.require_true(meta_sent["raw_flatline"] is True, "All-zero flatline not detected on raw physical mV")

    # 2. Fail-closed header & payload grammar checks
    def _expect_block(fn, label: str) -> bool:
        try:
            fn()
            raise AssertionError(f"Expected GateViolation for {label}")
        except gates.GateViolation:
            return True

    blocks = {
        "dup_lead": _expect_block(lambda: parse_wfdb_header_12lead(_make_synthetic_hea(["I","II","III","AVR","AVL","AVL","V1","V2","V3","V4","V5","V6"])), "dup"),
        "zero_gain": _expect_block(lambda: parse_wfdb_header_12lead(_make_synthetic_hea(ptbxl_leads, gains=[0.0]*12)), "zero_gain"),
        "unk_lead": _expect_block(lambda: parse_wfdb_header_12lead(_make_synthetic_hea(["I","II","III","AVR","AVL","AVF","V1","V2","V3","V4","V5","V7"])), "unk"),
        "bad_unit_uV": _expect_block(lambda: parse_wfdb_header_12lead(_make_synthetic_hea(ptbxl_leads, units="uV")), "uV"),
        "bad_fs_100": _expect_block(lambda: parse_wfdb_header_12lead(_make_synthetic_hea(ptbxl_leads, fs="100", n_s=1000)), "fs100"),
        "truncated_dat": _expect_block(lambda: parse_wfdb_canonical_12lead_to_100hz(raw_i16.tobytes()[:-24], hea_ptb), "trunc"),
        "excess_dat": _expect_block(lambda: parse_wfdb_canonical_12lead_to_100hz(raw_i16.tobytes() + b"\x00\x00", hea_ptb), "excess"),
    }
    results["synthetic_wfdb_and_grammar"] = {
        "status": "PASS", "err_avf_mv": round(err_avf, 6), "err_avl_mv": round(err_avl, 6),
        "pre_median_max_mv": round(meta_ptb["pre_median_max_residual_mv"], 6),
        "unswapped_blocked": True, "sentinel_exact_neg32768": True, "blocks": blocks, "eg": eg_syn,
    }

    # 3. Harrell RCS K=5 linearity & 9 predictors
    knots = fit_harrell_rcs_knots(np.linspace(18.0, 92.0, 1000))
    xg = np.linspace(5.0, 110.0, 1051)
    B = transform_harrell_rcs_k5(xg, knots)
    d2_l = float(np.max(np.abs(np.diff(B[xg < knots[0] - 1.0], n=2, axis=0))))
    d2_r = float(np.max(np.abs(np.diff(B[xg > knots[4] + 1.0], n=2, axis=0))))
    integ.require_true(B.shape == (len(xg), 4) and d2_l < 1e-10 and d2_r < 1e-10, "RCS check failed")
    integ.require_true(build_d1_agesex_spline_matrix(xg, (np.arange(len(xg)) % 2).astype(float), knots).shape[1] == 9, "D1 != 9 cols")
    results["harrell_rcs_k5"] = {"status": "PASS", "df_spline": 4, "d1_predictors": 9, "d2_left": d2_l, "d2_right": d2_r}

    # 4. fast_auroc equivalence to sklearn (with ties)
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(20261221)
    yt = rng.integers(0, 2, size=500)
    ys = np.round(rng.uniform(0.0, 1.0, size=500), 2)
    diff_auc = abs(fast_auroc(yt, ys) - float(roc_auc_score(yt, ys)))
    integ.require_true(diff_auc < 1e-12, f"fast_auroc mismatch: {diff_auc}")
    results["fast_auroc_exact"] = {"status": "PASS", "max_abs_diff": diff_auc}

    # 5. P7 2D & 1D suppression check
    m_test = np.array([[500, 3, 200], [40, 15, 100]])
    mt = mask_p7_2d_table(m_test)
    integ.require_true(mt[0][1] == "<10" and mt[0][2] == "MASKED_P7_COMPLEMENT" and mt[1][1] == "MASKED_P7_COMPLEMENT", f"P7 2D failed: {mt}")
    p1d = mask_p7_partition_1d({"Female": 5900, "Male": 6084, "Other": 3})
    integ.require_true(p1d["Other"] == "<10" and p1d["Female"] == "MASKED_P7_COMPLEMENT", f"P7 1D failed: {p1d}")
    results["p7_masking"] = {"status": "PASS"}

    # 6. Optional authenticated ECG_DEV physical gate (strict provenance & exact 60,000 records required!)
    if ecg_dev_npy is not None:
        integ.require_true(ecg_dev_npy.exists(), f"L1 BLOCK: missing --ecg-dev-npy {ecg_dev_npy}")
        integ.require_true(ecg_dev_prov is not None and ecg_dev_prov.exists(), "L1 BLOCK: --ecg-dev-prov is mandatory for official Stage A ECG_DEV gate")
        prov = json.loads(ecg_dev_prov.read_text(encoding="utf-8"))
        npy_sha = integ.sha256_file(ecg_dev_npy)
        integ.require_true(prov.get("npy_sha256") == npy_sha, "L1 BLOCK: ECG_DEV npy provenance mismatch")
        X_dev = np.load(ecg_dev_npy, mmap_mode="r")
        integ.require_true(X_dev.shape == (60000, 12, 1000) and X_dev.dtype == np.float16, f"L1 BLOCK: unexpected ECG_DEV shape/dtype {X_dev.shape}/{X_dev.dtype}")
        results["ecg_dev_npy_sha256"] = npy_sha
        results["ecg_dev_csv_sha256"] = prov.get("csv_sha256")
        results["ecg_dev_einthoven_goldberger"] = verify_einthoven_goldberger_array(
            X_dev, tol_mv=0.02, min_pass_fraction=0.99, cohort_label="ECG_DEV_60K"
        )
        results["mode"] = "stage_a_full_with_ecg_dev"
        results["stage_a_official_dev_gate_passed"] = True
    else:
        results["mode"] = "synthetic_only"
        results["stage_a_official_dev_gate_passed"] = False

    results["all_pass"] = True
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="GALENOS B03 Stage A Lead-Order Swap & Grammar Unit Tests (0 Holdout Access)")
    ap.add_argument("--stage-a", action="store_true", required=True, help="Run Stage A synthetic + optional authenticated ECG_DEV gate")
    ap.add_argument("--ecg-dev-npy", type=pathlib.Path, default=None)
    ap.add_argument("--ecg-dev-prov", type=pathlib.Path, default=None)
    ap.add_argument("--out-json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    res = run_stage_a_unit_tests(args.ecg_dev_npy, args.ecg_dev_prov)
    out_txt = json.dumps(res, indent=2, sort_keys=True)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(out_txt + "\n", encoding="utf-8")
    print(out_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
