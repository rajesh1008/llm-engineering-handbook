"""Automated tests for ch14/eval_design_lab.py."""
import unittest
from eval_design_lab import (
    mcnemar_exact_or_chi2_p,
    required_sample_size_paired,
    required_sample_size_unpaired,
    simulate_cluster_bootstrap_coverage,
    simulate_paired_vs_unpaired_power,
)


class TestEvalDesignLab(unittest.TestCase):
    def test_sample_size_paired_far_smaller_than_unpaired(self):
        n_unp = required_sample_size_unpaired(0.75, 0.05)
        n_pair = required_sample_size_paired(0.15, 0.05)
        self.assertLess(n_pair, n_unp / 2)
        self.assertGreater(n_unp, 1000)

    def test_mcnemar_symmetry_and_zero_discordant(self):
        self.assertEqual(mcnemar_exact_or_chi2_p(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact_or_chi2_p(5, 20), mcnemar_exact_or_chi2_p(20, 5), places=12)
        self.assertLess(mcnemar_exact_or_chi2_p(2, 22), 0.001)

    def test_paired_beats_unpaired_power_and_cluster_beats_naive_coverage(self):
        p = simulate_paired_vs_unpaired_power(seeds=(17, 29), n_trials=200)
        self.assertGreater(p["paired_power_mean"], p["unpaired_power_mean"] + 0.15)
        c = simulate_cluster_bootstrap_coverage(seeds=(17, 29), n_mc=100, n_boot=150)
        self.assertGreater(c["cluster_boot_coverage_mean"], c["naive_iid_coverage_mean"] + 0.10)


if __name__ == "__main__":
    unittest.main()
