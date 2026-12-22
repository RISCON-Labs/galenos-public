#!/usr/bin/env python3
"""Unit & counterfactual tests for GALENOS B02 eICU v43 Phase 2a remediation and clinical workload audit."""
from __future__ import annotations

import os
import pathlib
import sys
import unittest

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "kits" / "b02-eicu-v43-remediation"))

from audit_lib.clinical_utility import fit_calibration_slope_intercept
from audit_lib.clinical_workload import (
    binary_entropy,
    compute_calibration_bins,
    compute_fixed_budget_workload_table,
    compute_probability_space_uncertainty,
    compute_subgroup_automation_audit,
)
from audit_lib.p7_suppression import audit_p7_differential_suppression
import run_eicu_v43_phase2a as v43


class TestB02EicuV43Phase2a(unittest.TestCase):
    def test_raw_before_feature_dropout_eliminates_v42_derived_leaks(self) -> None:
        mimic_raw, _ = v43.make_synthetic_icu_cohorts(n_mimic=120, n_eicu=60, n_hospitals=8, seed=7)
        # Force deterministic extreme urine, GCS, lactate, bili so SOFA/log leaks would be obvious
        raw = v43.table_slice(mimic_raw, np.arange(40))
        raw["urine_24h_ml"] = np.full(40, 100.0)  # sofa_ren = 4
        raw["creat_max"] = np.full(40, 0.9)
        raw["gcs_min"] = np.full(40, 4.0)         # sofa_cns = 4
        raw["gcs_max"] = np.full(40, 5.0)
        raw["gcs_last"] = np.full(40, 4.0)
        raw["gcs_motor_min"] = np.full(40, 1.0)
        raw["lactate_max"] = np.full(40, 10.0)
        raw["bili_max"] = np.full(40, 15.0)       # sofa_liv = 4

        # Mask all raw urine, gcs, lactate, liver BEFORE feature engineering
        masked = {k: v.copy() for k, v in raw.items()}
        for s in ("urine", "gcs", "lactate", "liver"):
            for c in v43.RAW_STREAM_COLS[s]:
                masked[c] = np.full(40, np.nan)

        feat_orig, _ = v43.engineer_icu_features_v43(raw)
        feat_masked, _ = v43.engineer_icu_features_v43(masked)

        # v4.2 Bug #1 check: derived logs MUST become NaN and SOFA components MUST drop to default 0
        self.assertTrue(bool(np.isnan(feat_masked["log_urine_24h"]).all()))
        self.assertTrue(bool(np.isnan(feat_masked["log_bili_max"]).all()))
        self.assertTrue(bool(np.isnan(feat_masked["ag_calc_alb_corr"]).all()))
        self.assertTrue(bool((feat_orig["sofa_ren"] == 4).all()))
        self.assertTrue(bool((feat_masked["sofa_ren"] == 0).all()))
        self.assertTrue(bool((feat_orig["sofa_cns"] == 4).all()))
        self.assertTrue(bool((feat_masked["sofa_cns"] == 0).all()))
        self.assertTrue(bool((feat_masked["sofa_proxy_total"] < feat_orig["sofa_proxy_total"]).all()))

        # v4.2 Bug #2 check: independent gcs_motor_min dropout leaves gcs_min intact
        aug_raw, _ = v43.make_raw_west_shift_augmented(
            raw, raw["hosp_mortality"], aug_frac=1.0, west_block_prob=0.0, gcs_motor_only_prob=1.0, seed=11
        )
        gcs_intact = ~np.isnan(aug_raw["gcs_min"])
        self.assertGreater(int(np.sum(gcs_intact)), 10)
        self.assertGreater(int(np.sum(np.isnan(aug_raw["gcs_motor_min"][gcs_intact]))), 0)

    def test_missingness_temperature_scaling_damps_overconfident_logits(self) -> None:
        rng = np.random.default_rng(42)
        n = 3000
        m_frac = rng.choice([0.0, 0.5, 0.83], size=n, p=[0.4, 0.3, 0.3])
        true_z = rng.normal(-1.5, 1.4, size=n)
        y = (rng.random(n) < v43.logit_to_prob(true_z)).astype(np.int8)
        # Simulate overconfident raw model under heavy missingness (true slope drops to ~0.55 when m_frac=0.83)
        raw_z = true_z * np.exp(0.70 * m_frac)
        raw_p = v43.logit_to_prob(raw_z)

        slope_before = fit_calibration_slope_intercept(y[m_frac > 0.7], raw_p[m_frac > 0.7])["calibration_slope"]
        a0, b0, gamma = v43.fit_missingness_temperature_scaling(raw_p, y, m_frac)
        cal_p = v43.apply_missingness_temperature_scaling(raw_p, m_frac, a0, b0, gamma)
        slope_after = fit_calibration_slope_intercept(y[m_frac > 0.7], cal_p[m_frac > 0.7])["calibration_slope"]

        self.assertLess(slope_before, 0.70)
        self.assertGreater(gamma, 0.35)
        self.assertGreater(slope_after, 0.85)
        self.assertLess(slope_after, 1.15)

    def test_probability_space_uncertainty_fixes_logit_space_hold_inversion(self) -> None:
        rng = np.random.default_rng(101)
        n = 4000
        # 75% ultra-low-risk certain survivors where family logits jitter wildly (p=0.0005 vs 0.006 -> logit std ~1.0!)
        n_low = int(0.75 * n)
        n_mid = n - n_low
        p_true = np.concatenate([rng.uniform(0.001, 0.005, size=n_low), rng.uniform(0.25, 0.75, size=n_mid)])
        y = (rng.random(n) < p_true).astype(np.int8)

        # Construct 4 model families with huge logit noise at p->0 (mimicking ResNet vs GBDT tail divergence)
        # and modest probability spread near decision boundary p~0.5
        fp = np.zeros((n, 4), dtype=np.float64)
        for j, shift in enumerate((-1.1, -0.4, 0.4, 1.1)):
            low_z = np.log(p_true[:n_low] / (1.0 - p_true[:n_low])) + shift
            mid_z = np.log(p_true[n_low:] / (1.0 - p_true[n_low:])) + 0.18 * shift
            fp[:n_low, j] = v43.logit_to_prob(low_z)
            fp[n_low:, j] = v43.logit_to_prob(mid_z)

        p_ens = np.mean(fp, axis=1)
        u_dict = compute_probability_space_uncertainty(fp, ensemble_prob=p_ens)
        clusters = np.array([f"h_{i % 20:02d}" for i in range(n)])

        wt_legacy = compute_fixed_budget_workload_table(
            y, p_ens, u_dict["legacy_logit_std"], clusters, budgets=(0.10,), n_boot=100, seed=11,
        )
        wt_v43 = compute_fixed_budget_workload_table(
            y, p_ens, u_dict["u_v43_prob_space"], clusters, budgets=(0.10,), n_boot=100, seed=11,
        )
        enr_legacy = wt_legacy["budgets"][0]["candidate_error_enrichment_ratio"]
        enr_v43 = wt_v43["budgets"][0]["candidate_error_enrichment_ratio"]

        # Legacy logit-space MUST invert (< 1.0x), while probability-space u_v43 MUST strongly enrich (> 3.0x)!
        self.assertLess(enr_legacy, 1.0)
        self.assertGreater(enr_v43, 3.0)
        self.assertEqual(audit_p7_differential_suppression(wt_v43), [])

    def test_p7_suppression_on_small_cell_bins_and_subgroups(self) -> None:
        rng = np.random.default_rng(77)
        n = 300
        p = np.clip(rng.beta(1.2, 6.0, size=n), 0.001, 0.999)
        # Put exactly 4 cases in highest probability bin to trigger P7 primary + complementary masking
        p[:4] = 0.97
        y = (rng.random(n) < p).astype(np.int8)
        bins = compute_calibration_bins(y, p, n_bins=15)
        self.assertEqual(audit_p7_differential_suppression(bins), [])
        masked_bins = [b["n_bin"] for b in bins["bins"] if isinstance(b["n_bin"], str)]
        self.assertGreaterEqual(len(masked_bins), 2)

        sg = ["West"] * 120 + ["Midwest"] * 175 + ["Tiny"] * 5  # omitted = 5 -> triggers complementary masking
        hold = p > 0.35
        sg_audit = compute_subgroup_automation_audit(y, p, hold, sg, "region", min_n=50)
        self.assertEqual(audit_p7_differential_suppression(sg_audit), [])
        self.assertEqual(sg_audit["region=West"]["n_stays"], "MASKED_P7_COMPLEMENT")

    def test_fail_closed_bucket_a_guard_and_2x_determinism(self) -> None:
        with self.assertRaises(v43.GateViolation):
            v43.assert_bucket_a_untouched(pathlib.Path("/data/eicu_bucket_a_24h.parquet"), "BUCKET_B", ["h1"])
        with self.assertRaises(v43.GateViolation):
            v43.assert_bucket_a_untouched(None, "SEALED_BUCKET_A_SHOT", ["h1"])
        with self.assertRaises(v43.GateViolation):
            v43.assert_bucket_a_untouched(None, "BUCKET_B_CV", ["h1", "h2"], ["h2", "h9"])

        r1 = v43.run_phase2a_pipeline(mode="synthetic_smoke", holdout_label="SYNTHETIC_SMOKE_2A", include_intercept_sensitivity=True)
        r2 = v43.run_phase2a_pipeline(mode="synthetic_smoke", holdout_label="SYNTHETIC_SMOKE_2A", include_intercept_sensitivity=True)
        self.assertEqual(r1["output_hash"], r2["output_hash"])
        self.assertEqual(r1["result"]["sealed_bucket_a_rows_read"], 0)
        self.assertEqual(r1["p7_audit_violations"], 0)
        self.assertEqual(audit_p7_differential_suppression(r1), [])
        # Verify all 4 positive-control arms + non-zero-shot sensitivity arm are present
        arms = r1["result"]["endpoints"]["ICU_Mortality_24h"]["arms"]
        self.assertEqual(set(arms.keys()), {"GALENOS_v43_ZeroShot", "GALENOS_v42_Frozen", "B1_LogReg_Recal", "APACHE_IVa"})
        self.assertIn("cal_bins_15", arms["GALENOS_v43_ZeroShot"])
        self.assertIn("clinical_workload_table", arms["GALENOS_v43_ZeroShot"])
        self.assertEqual(
            r1["result"]["endpoints"]["ICU_Mortality_24h"]["non_zero_shot_sensitivity_arm"]["classification"],
            "NON_ZERO_SHOT_SENSITIVITY_EXCLUDED_FROM_HEADLINE",
        )


if __name__ == "__main__":
    unittest.main()
