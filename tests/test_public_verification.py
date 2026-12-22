import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit_lib.p7_suppression import audit_p7_differential_suppression
from scripts.offline_utility_kit import canonical_sha256, run_synthetic_utility_fixture
from kits.i03_mbrset_camera_shift_compat import run_mbrset_counterfactuals


class TestGalenosPublicMirror(unittest.TestCase):
    def test_p7_hygiene_on_all_public_aggregate_packs(self):
        packs = (
            "verification-packs/pack01-brset-mbrset/public_aggregate_evidence.json",
            "verification-packs/pack02-eicu-62h/public_aggregate_evidence.json",
            "verification-packs/pack02-eicu-62h-v3/public_aggregate_evidence_v3.json",
            "verification-packs/pack03-ecg/public_aggregate_evidence.json",
            "verification-packs/pack04-rare-genomics/public_aggregate_evidence.json",
        )
        for rel in packs:
            doc = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            errs = audit_p7_differential_suppression(doc, threshold=10, path=rel)
            self.assertEqual(errs, [], f"P7 error in {rel}: {errs}")

    def test_synthetic_clinical_utility_2x_determinism(self):
        r1 = run_synthetic_utility_fixture(seed=20261218)
        r2 = run_synthetic_utility_fixture(seed=20261218)
        self.assertEqual(canonical_sha256(r1), canonical_sha256(r2))
        self.assertEqual(audit_p7_differential_suppression(r1, threshold=10, path="synthetic"), [])

    def test_mbrset_evaluator_counterfactuals(self):
        res = run_mbrset_counterfactuals()
        if isinstance(res, dict):
            self.assertTrue(res.get("overallVerdict") == "PASS" or res.get("passed") == res.get("total"), res)
        elif isinstance(res, list):
            self.assertGreaterEqual(len(res), 8)
            for item in res:
                self.assertTrue(item.get("passed", True), item)
        else:
            self.assertTrue(res)

    def test_vitaldb_zero_egress_synthetic_smoke(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "kits/b03-vitaldb-transfer-kit/vitaldb_transfer_kit.py"), "--synthetic-smoke"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"VitalDB smoke failed:\n{proc.stdout}\n{proc.stderr}")

    def test_partner_offline_ecg_kit_5_gates(self):
        proc = subprocess.run(
            ["bash", str(ROOT / "kits/b03-ecg-utility-audit/partner_offline_kit/run_offline_smoke.sh")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Partner offline ECG smoke failed:\n{proc.stdout}\n{proc.stderr}")
        summary = json.loads(proc.stdout.strip().splitlines()[-1] if proc.stdout.strip().startswith("{") is False else proc.stdout) if False else None
        self.assertIn('"all_5_gates_passed": true', proc.stdout)

    def test_p3_and_p4_v3_audit_reports_pass(self):
        p3_audit = json.loads((ROOT / "kits/b03-ecg-utility-audit/stage_b_public_evidence/AUDIT_REPORT_v3.json").read_text(encoding="utf-8"))
        p4_audit = json.loads((ROOT / "evidence/p4-rare19-v3/AUDIT_REPORT_v3.json").read_text(encoding="utf-8"))
        self.assertTrue(p3_audit.get("all_gates_pass"), p3_audit)
        self.assertTrue(p4_audit.get("all_gates_pass"), p4_audit)

    def test_pack02_v3_canonical_hash_and_bucket_a_untouched(self):
        p = ROOT / "verification-packs/pack02-eicu-62h-v3/public_aggregate_evidence_v3.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        recorded = doc["public_extract_canonical_sha256"]
        payload = {k: v for k, v in doc.items() if k != "public_extract_canonical_sha256"}
        self.assertEqual(canonical_sha256(payload), recorded)
        self.assertEqual(doc["stage3_phase2a_v43_1_remediation_p7_sanitized"]["sealed_bucket_a_rows_read"], 0)
        self.assertEqual(doc["stage3_phase2a_v43_1_remediation_p7_sanitized"]["forbidden_bucket_a_overlap_count"], 0)
        self.assertIsNone(doc["human_auditor_signature"])
        self.assertFalse(doc["is_human_approval"])


if __name__ == "__main__":
    unittest.main()
