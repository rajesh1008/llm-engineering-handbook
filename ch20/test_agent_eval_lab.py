#!/usr/bin/env python3
"""Unit tests for Chapter 20 Agent, Trajectory & Tool-Use Evaluation Lab."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_eval_lab import (
    pass_at_k_unbiased,
    pass_pow_k_unbiased,
    run_agent_eval_experiments,
    verify_db_end_state,
)


class TestAgentEvalLab(unittest.TestCase):
    def test_pass_at_k_and_pass_pow_k_exact_identities(self):
        # At k=1, pass@1 == pass^1 == c/n
        self.assertAlmostEqual(pass_at_k_unbiased(10, 7, 1), 0.7)
        self.assertAlmostEqual(pass_pow_k_unbiased(10, 7, 1), 0.7)
        # Monotonicity: pass@k increases with k, pass^k decreases with k
        self.assertGreater(pass_at_k_unbiased(10, 7, 4), pass_at_k_unbiased(10, 7, 1))
        self.assertLess(pass_pow_k_unbiased(10, 7, 4), pass_pow_k_unbiased(10, 7, 1))
        # Perfect task: both 1.0
        self.assertAlmostEqual(pass_pow_k_unbiased(10, 10, 8), 1.0)

    def test_db_end_state_verifier_allows_valid_reorder_and_blocks_violations(self):
        init = {"claim_id": "C-1", "status": "OPEN", "paid_amount": 0.0}
        exp = {"status": "PAID", "paid_amount": 1200.0}
        ok = verify_db_end_state(
            init,
            [("lookup_endorsement", {"endorsement_id": "E1"}), ("lookup_policy", {"policy_id": "P1"}), ("commit_payout", {"amount": 1200.0})],
            exp,
        )
        self.assertTrue(ok["passed"])
        over_auth = verify_db_end_state(
            init,
            [("lookup_policy", {"policy_id": "P1"}), ("lookup_endorsement", {"endorsement_id": "E1"}), ("commit_payout", {"amount": 25000.0})],
            {"status": "PAID", "paid_amount": 25000.0},
        )
        self.assertFalse(over_auth["passed"])
        self.assertIn("authority_breach:exceeds_limit", over_auth["errors"])

    def test_experiments_show_pass_pow_k_collapse_and_step_verification_lift(self):
        res = run_agent_eval_experiments([17, 29, 43])
        r4 = res["tau_bench_reliability"]["4"]
        self.assertGreater(r4["pass_at_k"], 0.90)
        self.assertLess(r4["pass_pow_k"], 0.40)
        h15 = res["horizon_compounding"]["15"]
        self.assertGreater(h15["step_verified"] - h15["unverified"], 0.40)


if __name__ == "__main__":
    unittest.main()
