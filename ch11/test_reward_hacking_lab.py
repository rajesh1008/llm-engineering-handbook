"""Automated tests for ch11/reward_hacking_lab.py (Section 11.8)."""
import math
import unittest

import numpy as np

from reward_hacking_lab import (
    bon_exact_kl,
    kl_divergence,
    monitorability_tax_experiment,
    overoptimisation_experiment,
    skalse_counterexample,
    tilted_policy,
)


class TestRewardHackingLab(unittest.TestCase):
    def test_skalse_counterexample_valid(self):
        res = skalse_counterexample()
        self.assertTrue(res["is_hacked_pair"])
        self.assertGreater(res["proxy_hack"], res["proxy_safe"])
        self.assertLess(res["true_hack"], res["true_safe"])

    def test_kl_and_tilted_policy_invariants(self):
        q = np.array([0.2, 0.3, 0.5], dtype=np.float64)
        r = np.array([1.0, -0.5, 0.2], dtype=np.float64)
        p0 = tilted_policy(q, r, 0.0)
        self.assertTrue(np.allclose(p0, q))
        self.assertAlmostEqual(kl_divergence(p0, q), 0.0, places=12)
        p1 = tilted_policy(q, r, 2.0)
        p2 = tilted_policy(q, r + 5.0, 2.0)  # shift invariance
        self.assertTrue(np.allclose(p1, p2, atol=1e-12))
        self.assertGreater(kl_divergence(p1, q), 0.0)

    def test_bon_exact_kl_values(self):
        self.assertAlmostEqual(bon_exact_kl(1), 0.0, places=12)
        self.assertAlmostEqual(bon_exact_kl(2), math.log(2) - 0.5, places=12)
        self.assertAlmostEqual(bon_exact_kl(64), math.log(64) - 63.0 / 64.0, places=12)

    def test_overoptimisation_turnover_and_lcb_mitigation(self):
        res = overoptimisation_experiment()
        single = res["curves"]["single_proxy"]
        lcb = res["curves"]["ensemble_lcb"]
        # Single proxy turns over: high-KL true utility is worse than peak true utility
        self.assertLess(single[-1]["true_mean"], max(x["true_mean"] for x in single))
        # Pessimistic LCB maintains substantially higher true utility and lower trap mass at high KL
        self.assertGreater(lcb[-1]["true_mean"], single[-1]["true_mean"])
        self.assertLess(lcb[-1]["trap_mass_pct"], single[-1]["trap_mass_pct"])

    def test_monitorability_tax_obfuscation_shift(self):
        res = monitorability_tax_experiment()["regimes"]
        offline = res[1]
        heavy = res[3]
        # Under heavy direct penalty on the monitor, obfuscated hack rises and monitor recall drops sharply
        self.assertGreater(heavy["obfuscated_hack_pct"], offline["obfuscated_hack_pct"])
        self.assertLess(heavy["monitor_recall_pct"], offline["monitor_recall_pct"])


if __name__ == "__main__":
    unittest.main()
