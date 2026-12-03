#!/usr/bin/env python3
"""Unit tests for Chapter 21 Online Experimentation, CUPED, mSPRT & Counterfactual OPE Lab."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from online_causal_lab import (
    cuped_adjust,
    msprt_evalue,
    run_online_causal_experiments,
    srm_chi2_test,
)


class TestOnlineCausalLab(unittest.TestCase):
    def test_srm_passes_balanced_and_flags_skewed(self):
        self.assertFalse(srm_chi2_test(5010, 4990)["srm_alert"])
        self.assertTrue(srm_chi2_test(5250, 4750)["srm_alert"])

    def test_cuped_exact_r_squared_variance_reduction(self):
        rng = np.random.default_rng(11)
        x = rng.normal(0.0, 1.0, size=5000)
        y = 0.8 * x + rng.normal(0.0, 0.6, size=5000)
        _, theta, vr = cuped_adjust(y, x)
        # Theoretical R^2 = 0.8^2 / (0.8^2 + 0.6^2) = 64%
        self.assertAlmostEqual(theta, 0.8, delta=0.05)
        self.assertAlmostEqual(vr, 64.0, delta=3.5)

    def test_msprt_controls_peeking_and_dr_beats_ips_and_dm(self):
        res = run_online_causal_experiments([17, 29, 43])
        st = res["sequential_testing"]
        self.assertGreater(st["naive_peeking_fp_rate"], 0.18)
        self.assertLessEqual(st["msprt_always_valid_fp_rate"], 0.05)
        self.assertGreater(st["msprt_power_at_020"], 0.90)
        ope = res["counterfactual_ope_rmse"]
        self.assertLess(ope["dr"], ope["ips"])
        self.assertLess(ope["dr"], ope["dm"])


if __name__ == "__main__":
    unittest.main()
