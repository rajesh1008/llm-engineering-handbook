"""Automated tests for ch12/test_time_compute_lab.py."""
import unittest
from test_time_compute_lab import run_compute_optimal_experiment


class TestTTC(unittest.TestCase):
    def test_matched_budget_ordering_and_cost_equality(self):
        res = run_compute_optimal_experiment(seeds=(17, 29, 43))
        m = res["matched_budget_comparison"]
        # Exact matched budget (32.0 step evals/problem) across the three 8x methods
        self.assertAlmostEqual(m["uniform_BoN_N8"]["mean_step_evals"], 32.0, places=6)
        self.assertAlmostEqual(m["uniform_Beam_B2_M4"]["mean_step_evals"], 32.0, places=6)
        self.assertAlmostEqual(m["compute_optimal_adaptive"]["mean_step_evals"], 32.0, places=6)
        # Beam search and compute-optimal adaptive both beat uniform Best-of-N at matched compute
        self.assertGreater(m["uniform_Beam_B2_M4"]["acc_mean"], m["uniform_BoN_N8"]["acc_mean"])
        self.assertGreater(m["compute_optimal_adaptive"]["acc_mean"], m["uniform_BoN_N8"]["acc_mean"])

    def test_budget_forcing_diminishing_returns(self):
        res = run_compute_optimal_experiment(seeds=(17,))
        bf = res["budget_forcing_curve"]
        self.assertGreater(bf[2]["accuracy"], bf[0]["accuracy"])
        # Marginal gain shrinks with extra Wait rounds
        gain1 = bf[1]["accuracy"] - bf[0]["accuracy"]
        gain4 = bf[4]["accuracy"] - bf[3]["accuracy"]
        self.assertGreater(gain1, gain4)


if __name__ == "__main__":
    unittest.main()
