#!/usr/bin/env python3
"""Unit tests for Chapter 28 Privacy, Differential Privacy & Fairness Lab."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from privacy_fairness_lab import (
    gaussian_dp_sigma,
    redact_pii,
    run_privacy_fairness_experiments,
)


class TestPrivacyFairnessLab(unittest.TestCase):
    def test_pii_redaction_removes_all_four_uk_entity_types(self):
        s = "Contact j.smith@kestrel.uk NI AB 12 34 56 C phone 07700 900456 acct 10-20-30 87654321"
        red, vault = redact_pii(s)
        self.assertEqual(len(vault), 4)
        for v in vault.values():
            self.assertNotIn(v, red)

    def test_dp_sigma_monotone_and_fairness_mitigation_cuts_eo_gap(self):
        self.assertGreater(gaussian_dp_sigma(1.0, 0.5), gaussian_dp_sigma(1.0, 2.0))
        res = run_privacy_fairness_experiments([17, 29, 43])
        fa = res["fairness_audit"]
        self.assertGreater(fa["unmitigated_equalised_odds_gap_pp"], 10.0)
        self.assertLess(fa["mitigated_equalised_odds_gap_pp"], 5.0)
        self.assertGreaterEqual(fa["mitigated_accuracy_pct"], fa["unmitigated_accuracy_pct"])


if __name__ == "__main__":
    unittest.main()
