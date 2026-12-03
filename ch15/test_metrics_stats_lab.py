"""Automated tests for ch15/metrics_stats_lab.py."""
import unittest
from metrics_stats_lab import (
    bayesian_beta_binomial_compare,
    benjamini_hochberg,
    clopper_pearson_ci,
    rouge_l_f1,
    run_all_experiments,
    token_f1,
    wald_ci,
    wilson_ci,
)


class TestMetricsStatsLab(unittest.TestCase):
    def test_lexical_metrics_and_negation_blindness(self):
        self.assertAlmostEqual(rouge_l_f1("a b c d", "a b c d"), 1.0)
        self.assertAlmostEqual(token_f1("a b c", "d e f"), 0.0)
        res = run_all_experiments(seeds=(17,))
        # Factually inverted claim scores HIGHER on ROUGE-L than a correct concise paraphrase!
        self.assertGreater(res["lexical_blindness"]["factually_inverted"]["rouge_l"],
                           res["lexical_blindness"]["valid_paraphrase"]["rouge_l"])

    def test_zero_error_ci_wald_collapses_wilson_and_cp_non_zero(self):
        self.assertEqual(wald_ci(0, 30), (0.0, 0.0))
        self.assertGreater(wilson_ci(0, 30)[1], 0.08)
        self.assertGreater(clopper_pearson_ci(0, 30)[1], 0.10)

    def test_benjamini_hochberg_controls_fdr_with_higher_power_than_bonferroni(self):
        rej = benjamini_hochberg([0.001, 0.01, 0.4, 0.8], q=0.05)
        self.assertEqual(rej, [True, True, False, False])
        res = run_all_experiments(seeds=(17, 29))
        mc = res["multiple_comparisons_20_slices"]
        self.assertGreater(mc["uncorrected"]["fdr"], 0.25)
        self.assertLessEqual(mc["bh_fdr"]["fdr"], 0.06)
        self.assertGreater(mc["bh_fdr"]["true_slice_power"], mc["bonferroni"]["true_slice_power"])

    def test_bayesian_beta_binomial_direction(self):
        b = bayesian_beta_binomial_compare(152, 200, 164, 200, seed=17)
        self.assertGreater(b["prob_b_gt_a"], 0.90)
        self.assertGreater(b["delta_mean"], 0.05)


if __name__ == "__main__":
    unittest.main()
