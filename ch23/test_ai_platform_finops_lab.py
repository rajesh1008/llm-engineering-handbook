#!/usr/bin/env python3
"""Unit tests for Chapter 23 Enterprise AI Platform, SRE & FinOps Lab."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ai_platform_finops_lab import (
    cost_per_successful_task,
    lineage_digest,
    managed_vs_self_hosted_breakeven,
    run_platform_finops_experiments,
    sre_burn_rate_alert,
)


class TestAIPlatformFinOpsLab(unittest.TestCase):
    def test_lineage_digest_deterministic_and_sensitive(self):
        d1 = lineage_digest("p1", "m1", "d1", "g1")
        d2 = lineage_digest("p1", "m1", "d1", "g1")
        d3 = lineage_digest("p2", "m1", "d1", "g1")
        self.assertEqual(d1, d2)
        self.assertNotEqual(d1, d3)

    def test_sre_burn_rate_alerts_correctly(self):
        ok = sre_burn_rate_alert(0.999, 0.0005, 0.0005)
        bad = sre_burn_rate_alert(0.999, 0.020, 0.009)
        self.assertFalse(ok["page_sev1"])
        self.assertTrue(bad["page_sev1"])
        self.assertAlmostEqual(ok["monthly_error_budget_mins"], 43.2, places=1)

    def test_finops_cpst_exposes_false_economy_of_cheap_uncalibrated_model(self):
        res = run_platform_finops_experiments([17, 29, 43])
        cp = res["finops_cpst"]
        # Cheap uncalibrated model has dramatically WORSE CPST due to error liability!
        self.assertGreater(
            cp["cheap_uncalibrated"]["cost_per_successful_task_gbp"],
            5.0 * cp["calibrated_hybrid_router"]["cost_per_successful_task_gbp"],
        )
        # Tight semantic cache threshold (0.94) cuts false hits far below loose 0.85
        sc = res["semantic_cache_sweep"]
        self.assertLess(sc["0.94"]["false_hit_rate"], 0.15)
        self.assertGreater(sc["0.85"]["false_hit_rate"], 0.40)

    def test_managed_vs_self_hosted_breakeven_reasonable(self):
        be = managed_vs_self_hosted_breakeven(2.80, 4, 4500.0, 1.40, 1.25)
        self.assertGreater(be["breakeven_utilisation_pct"], 40.0)
        self.assertLess(be["breakeven_utilisation_pct"], 80.0)


if __name__ == "__main__":
    unittest.main()
