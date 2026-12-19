#!/usr/bin/env python3
"""GALENOS Zero-PHI Offline Reproducibility & Determinism Kit (Batch B).

Scope boundary (strictly honors 3-seat advisory council S-20261217-5586):
  - Contains ZERO raw clinical data (0 bytes PHI, 0 patient rows, 0 model weights).
  - NEVER touches or re-scores any BURNED clinical holdout split.
  - Verifies:
      1. Canonical SHA-256 integrity and P7 primary+differential suppression across all
         published governance receipts (`evidence/v2-governance/*.json`).
      2. Mechanical Fail-Closed verdict derivation (`scripts/audit_gates_v2.py`) and
         5-state standards evidence hash linkage (`site-data/standards/*.json`).
      3. Two consecutive independent runs (`run_1 == run_2` byte-identical SHA-256) of
         the `audit_lib/clinical_utility.py` metrics stack (Calibration, DCA + cluster
         bootstrap, 3x3 HOLD matrix, DerSimonian-Laird meta-analysis) on a deterministic
         synthetic fixture (`N=400`, 0 clinical data).
  - Explicitly labeled as aggregate receipt verification and synthetic fixture code
    determinism ONLY — NOT independent clinical model reproduction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit_lib import clinical_utility as cu
from audit_lib.p7_suppression import audit_p7_differential_suppression
from scripts import audit_gates_v2 as gates_v2

GOV_DIR = ROOT / "evidence" / "v2-governance"
STANDARDS_DIR = ROOT / "site-data" / "standards"
OUT_RECEIPT = GOV_DIR / "offline-kit-determinism-receipt.json"


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_synthetic_utility_fixture(seed: int = 20261218) -> dict[str, Any]:
    """Deterministic synthetic clinical utility fixture (0 clinical records) for 2x byte-identical verification."""
    rng = np.random.default_rng(seed)
    n_patients = 200
    n_records = 400
    clusters = np.array([f"SYN_P{i % n_patients:03d}" for i in range(n_records)])
    latent = rng.normal(-1.4, 1.35, size=n_records)
    true_p = 1.0 / (1.0 + np.exp(-latent))
    y = (rng.random(n_records) < true_p).astype(np.int8)

    p_primary = np.clip(1.0 / (1.0 + np.exp(-(latent + rng.normal(0.0, 0.25, size=n_records)))), 1e-4, 1.0 - 1e-4)
    p_comp = np.clip(1.0 / (1.0 + np.exp(-(latent * 0.85 + rng.normal(0.0, 0.55, size=n_records)))), 1e-4, 1.0 - 1e-4)
    hold_mask = (np.abs(p_primary - 0.35) < 0.09)

    cal = cu.fit_calibration_slope_intercept(y, p_primary)
    dca = cu.compute_dca_with_cluster_bootstrap(
        y=y,
        clusters=clusters,
        models={"SYN_PRIMARY": p_primary, "SYN_COMPARATOR": p_comp},
        primary_model="SYN_PRIMARY",
        hold_mask=hold_mask,
        thresholds=(0.05, 0.10, 0.20),
        comparator_names=("SYN_COMPARATOR",),
        n_boot=200,
        seed=seed,
    )
    uncertainty = np.abs(p_primary - 0.5)
    h33 = cu.compute_hold_3x3_and_risk_coverage(
        y=y,
        p=p_primary,
        hold_mask=hold_mask,
        uncertainty_score=1.0 - uncertainty,
        clusters=clusters,
        decision_threshold=0.5,
        n_boot=200,
        seed=seed,
    )
    # 6 synthetic hospital clusters for DerSimonian-Laird random-effects meta-analysis
    h_ids = np.array([f"SYN_H{i % 6}" for i in range(n_records)])
    dl = cu.dersimonian_laird_auroc_meta(y=y, p=p_primary, groups=h_ids, min_pos=3, min_neg=10)
    return {
        "fixtureType": "SYNTHETIC_ZERO_PHI_DETERMINISM_ONLY",
        "seed": seed,
        "n_records": n_records,
        "n_clusters": n_patients,
        "calibration": cal,
        "dca": dca,
        "hold_3x3": h33,
        "dl_meta": dl,
    }


def verify_standards_files(standards_dir: Path = STANDARDS_DIR) -> tuple[list[str], dict[str, dict[str, Any]]]:
    errors: list[str] = []
    summary: dict[str, dict[str, Any]] = {}
    allowed = {"MET", "PARTIAL", "PERFORMED_ZERO", "NOT_PERFORMED", "NOT_APPLICABLE"}
    files = sorted(standards_dir.glob("*.json"))
    if len(files) < 3:
        errors.append(f"Expected >= 3 standard mapping JSON files in {standards_dir}, found {len(files)}")
    for path in files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("selfAuditOnly") is not True or doc.get("humanAuditorSignature") is not None:
            errors.append(f"{path.name}: must declare selfAuditOnly=true and humanAuditorSignature=null")
        counts = {k: 0 for k in allowed}
        for item in doc.get("items", []):
            st = item.get("state")
            if st not in allowed:
                errors.append(f"{path.name}/{item.get('itemId')}: invalid state {st!r}")
                continue
            counts[st] += 1
            if st == "MET":
                ep = item.get("evidencePath")
                eh = item.get("evidenceSha256")
                if not ep or not eh:
                    errors.append(f"{path.name}/{item.get('itemId')}: MET item requires evidencePath and evidenceSha256")
                else:
                    target = ROOT / ep
                    if not target.is_file():
                        errors.append(f"{path.name}/{item.get('itemId')}: evidencePath missing on disk ({ep})")
                    else:
                        actual = hashlib.sha256(target.read_bytes()).hexdigest()
                        if actual != eh:
                            errors.append(
                                f"{path.name}/{item.get('itemId')}: evidenceSha256 mismatch for {ep} ({eh} != {actual})"
                            )
            elif st in ("PARTIAL", "PERFORMED_ZERO", "NOT_PERFORMED"):
                if not item.get("gapEn") or not item.get("gapKo"):
                    errors.append(f"{path.name}/{item.get('itemId')}: {st} requires gapEn and gapKo")
            elif st == "NOT_APPLICABLE":
                if not item.get("reasonEn") or not item.get("reasonKo"):
                    errors.append(f"{path.name}/{item.get('itemId')}: NOT_APPLICABLE requires reasonEn and reasonKo")
        summary[path.name] = {
            "standardId": doc.get("standardId"),
            "fileSha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "stateCounts": counts,
        }
    return errors, summary


def run_kit(emit_receipt: bool = False) -> dict[str, Any]:
    # 1. Verify all existing governance receipts (excluding self output if regenerating)
    verified_receipts: dict[str, dict[str, Any]] = {}
    receipt_errors: list[str] = []
    for p in sorted(GOV_DIR.glob("*.json")):
        if p.name == OUT_RECEIPT.name:
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        expected = canonical_sha256(doc["result"])
        if doc.get("output_hash") != expected:
            receipt_errors.append(f"{p.name}: output_hash mismatch")
        if doc.get("humanAuditorSignature") is not None:
            receipt_errors.append(f"{p.name}: humanAuditorSignature must be null")
        p7_errs = audit_p7_differential_suppression(doc["result"], threshold=10, path=p.name)
        receipt_errors.extend(p7_errs)
        verified_receipts[p.name] = {
            "output_hash": doc["output_hash"],
            "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "p7_clean": len(p7_errs) == 0,
        }
    if receipt_errors:
        raise RuntimeError("Offline kit receipt audit failed: " + "; ".join(receipt_errors))

    # 2. Verify 5-state standards evidence links
    std_errors, std_summary = verify_standards_files()
    if std_errors:
        raise RuntimeError("Standards 5-state hash audit failed: " + "; ".join(std_errors))

    # 3. Verify 8 adversarial gate fixtures
    gate_st = gates_v2.run_adversarial_self_test(GOV_DIR)

    # 4. Run 2x consecutive independent synthetic utility determinism checks
    run1 = run_synthetic_utility_fixture(seed=20261218)
    run2 = run_synthetic_utility_fixture(seed=20261218)
    run1_sha = canonical_sha256(run1)
    run2_sha = canonical_sha256(run2)
    if run1_sha != run2_sha:
        raise RuntimeError(f"Determinism check FAILED: {run1_sha} != {run2_sha}")

    # Verify synthetic output itself obeys P7
    syn_p7 = audit_p7_differential_suppression(run1, threshold=10, path="synthetic_fixture")
    if syn_p7:
        raise RuntimeError(f"Synthetic fixture violated P7 suppression: {syn_p7}")

    result = {
        "schema": "galenos-offline-utility-kit-determinism-v1",
        "scopeDisclosureEn": "Aggregate receipt SHA-256/P7 verification, 5-state standards hash audit, and 2x byte-identical synthetic fixture code determinism ONLY. Contains 0 bytes raw clinical data and NEVER touches or re-scores BURNED splits. NOT independent clinical model reproduction.",
        "scopeDisclosureKo": "집계 영수증 SHA-256·P7 검증, 5상태 국제표준 해시 감사 및 합성 픽스처 기반 2회 바이트 동일 코드 결정론 검증에 한정합니다. 원시 임상 데이터 0바이트이며 소진(BURNED) 분할에 일절 접촉하지 않습니다. 임상 모델 독립 재현이 아닙니다.",
        "zeroRawClinicalData": True,
        "burnedSplitTouched": False,
        "verifiedGovernanceReceiptsCount": len(verified_receipts),
        "verifiedGovernanceReceipts": verified_receipts,
        "standardsMappingFilesCount": len(std_summary),
        "standardsMappingSummary": std_summary,
        "auditGatesV2SelfTest": gate_st,
        "syntheticDeterminism2x": {
            "seed": 20261218,
            "n_records": 400,
            "n_clusters": 200,
            "run1_sha256": run1_sha,
            "run2_sha256": run2_sha,
            "byteIdentical2x": True,
            "p7SuppressionClean": True,
        },
    }
    envelope = {
        "schemaVersion": 2,
        "generatedBy": "scripts/offline_utility_kit.py",
        "humanAuditorSignature": None,
        "isHumanApproval": False,
        "result": result,
        "output_hash": canonical_sha256(result),
    }
    if emit_receipt:
        OUT_RECEIPT.write_text(json.dumps(envelope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return envelope


def main() -> int:
    parser = argparse.ArgumentParser(description="GALENOS Zero-PHI Offline Reproducibility & Determinism Kit")
    parser.add_argument("--emit-receipt", action="store_true", help="Write evidence/v2-governance/offline-kit-determinism-receipt.json")
    args = parser.parse_args()
    env = run_kit(emit_receipt=args.emit_receipt)
    sd = env["result"]["syntheticDeterminism2x"]
    print(
        f"PASS: offline_utility_kit — receipts={env['result']['verifiedGovernanceReceiptsCount']}, "
        f"standards={env['result']['standardsMappingFilesCount']}, "
        f"gates_v2={env['result']['auditGatesV2SelfTest']['counterfactualsVerified']}/11, "
        f"2x_byte_identical={sd['byteIdentical2x']} ({sd['run1_sha256'][:16]}), "
        f"output_hash={env['output_hash'][:16]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
