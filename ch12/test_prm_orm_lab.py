"""Automated tests for ch12/prm_orm_lab.py."""
import unittest
import numpy as np
from prm_orm_lab import (
    aggregate_prm_scores,
    fit_logistic_l2,
    math_shepherd_mc_labels,
    run_experiment,
    simulate_reasoning_dataset,
)


class TestPRMORMLab(unittest.TestCase):
    def test_prm_aggregations(self):
        arr = np.array([[[0.9, 0.8, 0.5, 0.9]]])
        self.assertAlmostEqual(float(aggregate_prm_scores(arr, "prod")[0, 0]), 0.9 * 0.8 * 0.5 * 0.9, places=12)
        self.assertAlmostEqual(float(aggregate_prm_scores(arr, "min")[0, 0]), 0.5, places=12)
        self.assertAlmostEqual(float(aggregate_prm_scores(arr, "last")[0, 0]), 0.9, places=12)

    def test_math_shepherd_mc_bounds(self):
        rng = np.random.default_rng(7)
        steps = np.array([[[1.0, 1.0, 0.0, 0.0]]])
        mc = math_shepherd_mc_labels(steps, rng, k_rollouts=16)
        self.assertTrue(np.all((mc >= 0.0) & (mc <= 1.0)))

    def test_logistic_fit_separable(self):
        X = np.array([[2.0, 1.0], [1.5, 1.0], [-2.0, 1.0], [-1.5, 1.0]])
        y = np.array([1.0, 1.0, 0.0, 0.0])
        w = fit_logistic_l2(X, y, l2=1e-2)
        self.assertGreater(w[0], 0.5)

    def test_prm_beats_orm_on_sound_trace_at_n16(self):
        res = run_experiment(seeds=(17, 29))
        s = res["summary"]
        self.assertGreater(s["prm_gold_prod"]["16"]["sound_trace_mean"], s["orm_bon"]["16"]["sound_trace_mean"])
        self.assertGreater(s["prm_weighted_vote"]["16"]["final_acc_mean"], s["majority_vote"]["16"]["final_acc_mean"])


if __name__ == "__main__":
    unittest.main()
