#!/usr/bin/env python3
"""Unit tests for Chapter 16 Track A IRT & Contamination Lab."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_irt_lab import (
    exchangeability_contamination_test,
    irt_fisher_info,
    run_contamination_and_perturbation_experiment,
    run_irt_compression_experiment,
)


class TestBenchmarkIRTLab(unittest.TestCase):
    def test_fisher_information_peaks_at_item_difficulty(self):
        theta = np.linspace(-3.0, 3.0, 61)
        a = np.array([1.5])
        b = np.array([1.0])
        info = irt_fisher_info(theta, a, b)[:, 0]
        peak_theta = theta[int(np.argmax(info))]
        self.assertAlmostEqual(peak_theta, 1.0, places=5)
        # Saturated item (b = -2.5) gives tiny info for frontier model (theta = 2.0)
        sat_info = irt_fisher_info(np.array([2.0]), np.array([1.5]), np.array([-2.5]))[0, 0]
        self.assertLess(sat_info, 0.01)

    def test_irt_anchor_compression_beats_random_subset(self):
        res = run_irt_compression_experiment([17, 29, 43], n_items=400, k_anchor=40)
        self.assertLess(res["irt_mae_mean"], res["random_mae_mean"])
        self.assertGreater(res["irt_spearman_mean"], 0.94)
        self.assertLess(res["saturated_to_frontier_info_ratio"], 0.05)

    def test_exchangeability_contamination_test_controls_fp_and_detects_leakage(self):
        res = run_contamination_and_perturbation_experiment([17, 29, 43])
        self.assertLess(res["clean_false_positive_rate"], 0.025)
        self.assertGreater(res["mild_contamination_detection_power"], 0.55)
        self.assertGreater(res["heavy_contamination_detection_power"], 0.99)
        self.assertGreater(res["perturbation_audit"]["memorised_model"]["drop_pp"], 20.0)
        self.assertLess(res["perturbation_audit"]["clean_model"]["drop_pp"], 6.0)

    def test_exchangeability_symmetry_on_identical_nlls(self):
        arr = np.array([2.1, 2.2, 2.3, 2.4, 2.5, 2.6])
        # Slight symmetric jitter around 0 should not trigger p < 0.01
        res = exchangeability_contamination_test(arr, arr + np.array([0.01, -0.01, 0.01, -0.01, 0.01, -0.01]))
        self.assertFalse(res["detected_at_001"])


if __name__ == "__main__":
    unittest.main()
