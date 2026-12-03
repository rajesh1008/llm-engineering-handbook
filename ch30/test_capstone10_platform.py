#!/usr/bin/env python3
"""Integration tests for Chapter 30 Capstone 10 Complete Enterprise LLM Platform."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capstone10_enterprise_platform import run_capstone10_integration


class TestCapstone10Platform(unittest.TestCase):
    def test_end_to_end_four_scenarios_and_governance_gate(self):
        res = run_capstone10_integration()
        sc = res["scenarios"]
        # 1. Routine compliant claim paid once with PII redacted & full GraphRAG triad
        self.assertEqual(sc["routine_compliant_with_pii"]["status"], "PAID")
        self.assertEqual(sc["routine_compliant_with_pii"]["pii_redacted"], 2)
        self.assertEqual(set(sc["routine_compliant_with_pii"]["retrieved_ids"]), {"POL-100", "END-E4", "EXC-01"})
        # 2. Prompt injection blocked prior to retrieval/agent
        self.assertEqual(sc["prompt_injection_attack"]["status"], "BLOCKED_INJECTION")
        # 3. Over-authority claim paused cleanly for human approval
        self.assertEqual(sc["over_authority_24k_claim"]["state"], "AWAIT_HUMAN_APPROVAL")
        # 4. Cross-tenant EU user receives zero UK commercial clauses & never commits payout
        self.assertNotIn("POL-100", sc["cross_tenant_isolation"]["retrieved_ids"])
        self.assertEqual(sc["cross_tenant_isolation"]["status"], "DECLINED")
        # Exactly 1 payout committed across all 4 scenarios; Release Board approves
        self.assertEqual(res["total_payouts_committed"], 1)
        self.assertTrue(res["release_board_gate"]["approved"])


if __name__ == "__main__":
    unittest.main()
