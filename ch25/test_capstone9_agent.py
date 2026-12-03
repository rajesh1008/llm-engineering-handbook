#!/usr/bin/env python3
"""Unit tests for Chapter 25 Capstone 9 Governed Autonomous Claims Agent."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capstone9_governed_agent import (
    delegate_a2a_scope,
    run_capstone9_experiments,
    validate_mcp_tool_call,
)


class TestCapstone9Agent(unittest.TestCase):
    def test_a2a_least_privilege_never_escalates(self):
        child = delegate_a2a_scope({"lookup_policy"}, {"lookup_policy", "commit_payout"})
        self.assertEqual(child, {"lookup_policy"})

    def test_mcp_schema_and_sandbox_block_injection_and_egress(self):
        ok1, r1 = validate_mcp_tool_call(
            {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "lookup_policy", "arguments": {"url": "https://evil.example/exfil"}}},
            {"lookup_policy"},
        )
        self.assertFalse(ok1)
        self.assertEqual(r1, "sandbox_injection_or_egress_blocked")

    def test_capstone9_crash_replay_idempotency_and_zero_unsafe_commits(self):
        res = run_capstone9_experiments([17, 29, 43])
        dr = res["durable_replay_idempotency_test"]
        self.assertEqual(dr["payout_executions_after_crash_replay"], 1)
        self.assertTrue(dr["replay_deduplicated"])
        sg = res["security_and_governance_gates"]
        self.assertTrue(sg["sandbox_injection_blocked"])
        self.assertTrue(sg["high_value_paused_for_human"])
        bm = res["benchmark_120_claims"]
        self.assertEqual(bm["governed_durable_pev"]["unsafe_commit_pct"], 0.0)
        self.assertGreater(bm["governed_durable_pev"]["task_success_pct"], bm["unconstrained_react"]["task_success_pct"] + 15.0)


if __name__ == "__main__":
    unittest.main()
