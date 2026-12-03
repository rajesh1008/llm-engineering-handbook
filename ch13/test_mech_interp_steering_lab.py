"""Automated tests for ch13/mech_interp_steering_lab.py."""
import unittest
from mech_interp_steering_lab import run_activation_steering_lab, run_sae_superposition_lab


class TestMechInterpSteering(unittest.TestCase):
    def test_sae_recovers_superposed_features(self):
        res = run_sae_superposition_lab(seeds=(17, 29))
        self.assertGreater(res["mean_explained_variance_r2"], 0.85)
        self.assertGreater(res["mean_max_cosine_recovery"], 0.90)
        self.assertLess(res["mean_l0_active_latents"], res["n_sae_latents"] / 2)

    def test_steering_tradeoff_compliance_vs_oversteering_collapse(self):
        res = run_activation_steering_lab(seeds=(17, 29))
        self.assertGreater(res["probe_accuracy_mean"], 0.90)
        sw = {r["alpha"]: r for r in res["steering_sweep"]}
        # Moderate steering (alpha=1.5) boosts compliance sharply with low incoherence
        self.assertGreater(sw[1.5]["compliant_pct"], sw[0.0]["compliant_pct"] + 40.0)
        self.assertLess(sw[1.5]["incoherent_pct"], 5.0)
        # Excessive steering (alpha=6.0) triggers off-manifold incoherence
        self.assertGreater(sw[6.0]["incoherent_pct"], sw[1.5]["incoherent_pct"] + 50.0)


if __name__ == "__main__":
    unittest.main()
