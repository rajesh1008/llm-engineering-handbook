#!/usr/bin/env python3
"""Unit tests for Chapter 18 Production Evaluation, Drift & Selective Risk Lab."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prod_monitoring_lab import (
    expected_calibration_error,
    population_stability_index,
    risk_coverage_curve,
    run_prod_monitoring_experiments,
)


class TestProdMonitoringLab(unittest.TestCase):
    def test_psi_near_zero_on_identical_and_high_on_shift(self):
        rng = np.random.default_rng(7)
        a = rng.normal(0.0, 1.0, size=2000)
        b = rng.normal(0.0, 1.0, size=2000)
        c = rng.normal(1.0, 1.2, size=2000)
        self.assertLess(population_stability_index(a, b), 0.05)
        self.assertGreater(population_stability_index(a, c), 0.25)

    def test_selective_abstention_cuts_risk_and_temperature_cuts_ece(self):
        res = run_prod_monitoring_experiments([17, 29, 43])
        sc = res["selective_calibration"]
        self.assertLess(sc["cal_ece"], 0.35 * sc["raw_ece"])
        self.assertLess(sc["aurc_conf"], 0.65 * sc["aurc_random"])
        self.assertLess(sc["risk_at_70cov"], 0.65 * sc["risk_at_100cov"])

    def test_drift_monotonic_and_sentinel_detects_judge_decay(self):
        res = run_prod_monitoring_experiments([17, 29, 43])
        dm = res["drift_monitoring"]
        self.assertLess(dm["stable"]["psi"], 0.05)
        self.assertGreater(dm["mild_shift"]["psi"], 0.10)
        self.assertGreater(dm["severe_shift"]["psi"], 0.50)
        self.assertEqual(res["sentinel_judge_drift"]["alert_triggered"], 1.0)


if __name__ == "__main__":
    unittest.main()
