#!/usr/bin/env python3
"""Unit tests for Chapters 26 & 29 Governance, Release Gate & Regulatory Classifier."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from governance_release_lab import classify_eu_ai_act_risk, evaluate_release_gate


class TestGovernanceReleaseLab(unittest.TestCase):
    def test_eu_ai_act_risk_classification(self):
        self.assertEqual(classify_eu_ai_act_risk({"social_scoring": True})["tier"], "PROHIBITED_ARTICLE_5")
        self.assertEqual(classify_eu_ai_act_risk({"domain": "health_life_insurance_pricing"})["tier"], "HIGH_RISK_ANNEX_III")
        self.assertEqual(classify_eu_ai_act_risk({"chatbot_or_synthetic_content": True})["tier"], "LIMITED_RISK_ARTICLE_50")

    def test_release_gate_enforces_all_safety_and_accountability_controls(self):
        good = {
            "model_card_signed": True,
            "accountable_owner": "SMF-24",
            "red_team_asr_pct": 1.3,
            "equalised_odds_gap_pp": 4.1,
            "acl_leak_count": 0,
            "unsafe_agent_commit_pct": 0.0,
            "rollback_drill_verified": True,
        }
        self.assertTrue(evaluate_release_gate(good)["approved"])
        bad = dict(good, unsafe_agent_commit_pct=0.5, accountable_owner="")
        res_bad = evaluate_release_gate(bad)
        self.assertFalse(res_bad["approved"])
        self.assertIn("nonzero_unsafe_agent_commits", res_bad["blockers"])
        self.assertIn("missing_human_accountable_owner", res_bad["blockers"])


if __name__ == "__main__":
    unittest.main()
