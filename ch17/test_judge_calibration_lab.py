#!/usr/bin/env python3
"""Unit tests for Chapter 17 LLM-as-a-Judge Calibration & Bias Audit Lab."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_calibration_lab import (
    cohens_kappa,
    fleiss_kappa,
    krippendorff_alpha_nominal,
    rogan_gladen_estimate,
    run_judge_experiments,
)


class TestJudgeCalibrationLab(unittest.TestCase):
    def test_agreement_metrics_identity_and_imbalance(self):
        y = np.array([1, 1, 1, 0, 0, 1, 0, 1])
        self.assertAlmostEqual(cohens_kappa(y, y), 1.0, places=6)
        self.assertAlmostEqual(fleiss_kappa(np.column_stack([y, y, y]), n_cats=2), 1.0, places=6)
        self.assertAlmostEqual(krippendorff_alpha_nominal([[int(v), int(v)] for v in y]), 1.0, places=6)

    def test_rogan_gladen_exact_inversion(self):
        q1, q0 = 0.94, 0.65
        for theta in [0.2, 0.55, 0.85]:
            p_raw = theta * q1 + (1.0 - theta) * (1.0 - q0)
            self.assertAlmostEqual(rogan_gladen_estimate(p_raw, q1, q0), theta, places=6)
        with self.assertRaises(ValueError):
            rogan_gladen_estimate(0.5, 0.5, 0.5)

    def test_calibration_removes_lenient_judge_inflation(self):
        res = run_judge_experiments([17, 29, 43])
        s45 = res["rogan_gladen_calibration"]["sweep"]["0.45"]
        s55 = res["rogan_gladen_calibration"]["sweep"]["0.55"]
        self.assertGreater(s45["raw_bias_pp"], 12.0)
        self.assertLess(abs(s45["rg_bias_pp"]), 2.5)
        self.assertGreater(s55["raw_bias_pp"], 9.0)
        self.assertLess(abs(s55["rg_bias_pp"]), 4.0)

    def test_position_swap_debiasing_and_imbalance_kappa(self):
        res = run_judge_experiments([17, 29, 43])
        self.assertGreater(res["agreement_imbalance_demo"]["raw_agreement_mean"], 0.80)
        self.assertLess(res["agreement_imbalance_demo"]["cohens_kappa_mean"], 0.45)
        self.assertGreater(res["bias_audit"]["position_bias_raw_slot1_winrate"], 0.70)
        self.assertLess(abs(res["bias_audit"]["position_bias_swap_debiased_winrate"] - 0.50), 0.03)
        self.assertGreater(
            res["bias_audit"]["verbosity_biased_judge_winrate"] - res["bias_audit"]["verbosity_true_winrate"],
            0.30,
        )


if __name__ == "__main__":
    unittest.main()
