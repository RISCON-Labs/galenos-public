#!/usr/bin/env python3
"""GALENOS B03 (ecg-waveform) Zero-Egress Offline Transfer Kit for VitalDB Arrhythmia DB.

Designed to execute STRICTLY inside a partner hospital's isolated environment on their
own authorized copy of VitalDB Arrhythmia DB (or any cardiologist-adjudicated 1-lead ECG
cohort). Zero raw waveforms or patient IDs leave the institution.

CRITICAL DISCLOSURES:
  - Prior VitalDB performance claims: ZERO (0 runs executed on real VitalDB data).
  - Source training domain (MIMIC-IV-ECG): resting hospital 10s ECG with automated
    ECG-cart machine labels (NOT blinded cardiologist gold adjudication; NOT ambulatory).
  - Lead-mismatch disclosure: intraoperative monitors typically capture Lead II whereas
    MIMIC-IV-ECG 1-lead model was trained on Lead I; lead source is logged explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit_lib import clinical_utility as cu
from audit_lib.p7_suppression import audit_p7_differential_suppression


TARGET_FS_HZ = 500
TARGET_DURATION_SEC = 10
TARGET_SAMPLES = TARGET_FS_HZ * TARGET_DURATION_SEC


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resample_1d_deterministic(signal: np.ndarray, fs_in: float, fs_out: float = TARGET_FS_HZ) -> np.ndarray:
    """Deterministic linear-grid resampler to exact 10s @ 500 Hz (5,000 samples)."""
    sig = np.asarray(signal, dtype=np.float64).ravel()
    if fs_in <= 0 or sig.size == 0:
        raise ValueError("Invalid sampling rate or empty waveform")
    if not np.all(np.isfinite(sig)):
        raise ValueError("Non-finite sample detected in raw waveform")
    dur = sig.size / float(fs_in)
    if dur < 9.5:
        raise ValueError(f"Waveform duration {dur:.2f}s shorter than 9.5s minimum window")
    # Take centered 10s window if longer than 10s
    n_win = int(round(TARGET_DURATION_SEC * fs_in))
    if sig.size > n_win:
        start = (sig.size - n_win) // 2
        sig = sig[start : start + n_win]
    t_in = np.linspace(0.0, 1.0, sig.size, dtype=np.float64)
    t_out = np.linspace(0.0, 1.0, TARGET_SAMPLES, dtype=np.float64)
    return np.interp(t_out, t_in, sig)


def evaluate_signal_quality_hold(sig_500hz: np.ndarray) -> dict[str, Any]:
    """Fail-closed perioperative signal-quality HOLD gate (flatline, clipping, electrocautery HF noise)."""
    x = np.asarray(sig_500hz, dtype=np.float64).ravel()
    if x.size != TARGET_SAMPLES or not np.all(np.isfinite(x)):
        return {"hold": True, "reasons": ["non_finite_or_wrong_length"]}

    reasons: list[str] = []
    std = float(np.std(x))
    ptp = float(np.ptp(x))
    if std < 0.02 or ptp < 0.08:
        reasons.append("flatline_low_amplitude")

    # Rail clipping check (>2% of samples stuck at exact min/max extremes)
    lo, hi = float(np.min(x)), float(np.max(x))
    if ptp > 0:
        clipped_frac = float(np.mean((x <= lo + 1e-6 * ptp) | (x >= hi - 1e-6 * ptp)))
        if clipped_frac > 0.02:
            reasons.append("rail_clipping_artifact")

    # High-frequency perioperative electrocautery / muscle noise (>45 Hz power ratio)
    xc = x - float(np.mean(x))
    spec = np.abs(np.fft.rfft(xc)) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / TARGET_FS_HZ)
    total_pow = float(np.sum(spec[freqs >= 0.5]))
    hf_pow = float(np.sum(spec[freqs >= 45.0]))
    hf_ratio = hf_pow / max(total_pow, 1e-12)
    if "flatline_low_amplitude" not in reasons and hf_ratio > 0.35:
        reasons.append("high_frequency_cautery_or_emg_noise")

    return {
        "hold": len(reasons) > 0,
        "reasons": reasons,
        "std": round(std, 5),
        "hf_power_ratio": round(hf_ratio, 4),
    }


def run_transfer_audit(
    waveforms: np.ndarray,
    fs_in: float,
    y_specialist: np.ndarray,
    p_model: np.ndarray,
    p_age_sex_baseline: np.ndarray,
    patient_ids: np.ndarray,
    lead_source: str,
    n_boot: int = 200,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Run P7-safe, patient-clustered transfer audit inside partner environment."""
    n = len(y_specialist)
    if not (len(waveforms) == n == len(p_model) == len(p_age_sex_baseline) == len(patient_ids)):
        raise ValueError("Mismatched array lengths in transfer audit")

    hold_flags = np.zeros(n, dtype=bool)
    reason_counts: dict[str, int] = {}
    for i in range(n):
        try:
            rs = resample_1d_deterministic(waveforms[i], fs_in=fs_in)
            q = evaluate_signal_quality_hold(rs)
        except ValueError:
            q = {"hold": True, "reasons": ["invalid_or_nonfinite_waveform"]}
        hold_flags[i] = bool(q["hold"])
        for r in q["reasons"]:
            reason_counts[r] = reason_counts.get(r, 0) + 1

    y = np.asarray(y_specialist, dtype=np.int8)
    pm = np.clip(np.asarray(p_model, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pb = np.clip(np.asarray(p_age_sex_baseline, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    clusters = np.asarray(patient_ids).astype(str)

    cal = cu.fit_calibration_slope_intercept(y, pm)
    dca = cu.compute_dca_with_cluster_bootstrap(
        y=y,
        clusters=clusters,
        models={"B03_FROZEN_1L": pm, "AGE_SEX_BASELINE": pb},
        primary_model="B03_FROZEN_1L",
        hold_mask=hold_flags,
        thresholds=(0.05, 0.10, 0.20),
        comparator_names=("AGE_SEX_BASELINE",),
        n_boot=n_boot,
        seed=seed,
    )
    h33 = cu.compute_hold_3x3_and_risk_coverage(
        y=y,
        p=pm,
        hold_mask=hold_flags,
        uncertainty_score=hold_flags.astype(np.float64) * 0.5 + (1.0 - np.abs(pm - 0.5)),
        clusters=clusters,
        decision_threshold=0.5,
        n_boot=n_boot,
        seed=seed,
    )
    masked_reasons = {k: ("<10" if 0 < v < 10 else int(v)) for k, v in sorted(reason_counts.items())}
    result = {
        "schema": "galenos-b03-vitaldb-transfer-audit-v1",
        "trackId": "B03",
        "leadSource": lead_source,
        "leadMismatchFlag": lead_source.upper() != "LEAD_I",
        "zeroRawWaveformsExported": True,
        "priorVitaldbResultsClaimed": 0,
        "n_records": int(n),
        "n_unique_patients": int(len(np.unique(clusters))),
        "quality_hold_rate": round(float(np.mean(hold_flags)), 4),
        "quality_hold_reason_counts_p7": masked_reasons,
        "calibration_audit": cal,
        "dca_vs_age_sex_baseline": dca,
        "hold_3x3_audit": h33,
    }
    p7_errs = audit_p7_differential_suppression(result, threshold=10, path="b03_transfer")
    if p7_errs:
        raise RuntimeError(f"P7 violation in B03 transfer output: {p7_errs}")
    return result


def run_synthetic_smoke(seed: int = 20261218) -> dict[str, Any]:
    """2x consecutive byte-identical synthetic smoke test (0 real clinical ECGs)."""
    rng = np.random.default_rng(seed)
    n = 300
    t = np.linspace(0.0, 10.0, TARGET_SAMPLES, dtype=np.float64)
    waves = np.zeros((n, TARGET_SAMPLES), dtype=np.float64)
    for i in range(n):
        hr_hz = rng.uniform(0.95, 1.8)
        base = 0.6 * np.sin(2.0 * np.pi * hr_hz * t) + 0.35 * np.sin(2.0 * np.pi * 2.0 * hr_hz * t)
        waves[i] = base + rng.normal(0.0, 0.05, size=TARGET_SAMPLES)
    # Inject 36 realistic perioperative quality faults (12 flatline, 12 rail-clipped, 12 60Hz/cautery HF)
    waves[0:12] = rng.normal(0.0, 0.005, size=(12, TARGET_SAMPLES))
    waves[12:24] = np.clip(waves[12:24] * 4.0, -1.0, 1.0)
    waves[24:36] += 1.8 * np.sin(2.0 * np.pi * 95.0 * t)

    latent = rng.normal(-1.5, 1.4, size=n)
    y = (rng.random(n) < (1.0 / (1.0 + np.exp(-latent)))).astype(np.int8)
    pm = np.clip(1.0 / (1.0 + np.exp(-(latent + rng.normal(0.0, 0.3, size=n)))), 1e-4, 1.0 - 1e-4)
    pb = np.clip(1.0 / (1.0 + np.exp(-(latent * 0.6 + rng.normal(0.0, 0.6, size=n)))), 1e-4, 1.0 - 1e-4)
    pids = np.array([f"SYN_OR_{i % 150:03d}" for i in range(n)])

    r1 = run_transfer_audit(waves, 500.0, y, pm, pb, pids, lead_source="LEAD_II", n_boot=200, seed=seed)
    r2 = run_transfer_audit(waves, 500.0, y, pm, pb, pids, lead_source="LEAD_II", n_boot=200, seed=seed)
    h1, h2 = canonical_sha256(r1), canonical_sha256(r2)
    if h1 != h2:
        raise RuntimeError(f"Non-deterministic transfer kit output: {h1} != {h2}")
    return {
        "mode": "SYNTHETIC_SMOKE_ONLY_0_REAL_VITALDB_DATA",
        "byteIdentical2x": True,
        "sha256": h1,
        "quality_hold_rate": r1["quality_hold_rate"],
        "leadMismatchFlag": r1["leadMismatchFlag"],
        "quality_hold_reason_counts_p7": r1["quality_hold_reason_counts_p7"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="GALENOS B03 VitalDB Zero-Egress Transfer Kit")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run 2x byte-identical synthetic smoke test (0 clinical data)")
    args = parser.parse_args()
    if args.synthetic_smoke or len(sys.argv) == 1:
        res = run_synthetic_smoke()
        print(json.dumps(res, ensure_ascii=False))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
