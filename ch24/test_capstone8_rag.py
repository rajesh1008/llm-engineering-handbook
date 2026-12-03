#!/usr/bin/env python3
"""Unit tests for Chapter 24 Capstone 8 Enterprise Knowledge Assistant."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capstone8_enterprise_rag import (
    CORPUS,
    pre_filter_acl_temporal,
    rrf_fuse,
    run_capstone8_experiments,
    vector_index_memory_plan,
)


class TestCapstone8RAG(unittest.TestCase):
    def test_pre_retrieval_acl_temporal_deletion_zero_leakage(self):
        auth = pre_filter_acl_temporal(CORPUS, "uk-commercial", "handler", "2026-06-15")
        ids = {d.doc_id for d in auth}
        self.assertEqual(ids, {"POL-100", "END-E4", "EXC-01"})
        # Expired, deleted, executive-only, and EU tenant docs MUST be absent
        for bad in ("POL-100-OLD", "POL-100-DEL", "POL-EXEC", "POL-EU-200"):
            self.assertNotIn(bad, ids)

    def test_rrf_fusion_boosts_consensus_doc(self):
        fused = rrf_fuse([["D2", "D1", "D3"], ["D1", "D4", "D2"]], k=60)
        top2 = {fused[0][0], fused[1][0]}
        self.assertEqual(top2, {"D1", "D2"})

    def test_colbert_beats_single_vector_and_pq_compresses_over_60x(self):
        res = run_capstone8_experiments([17, 29, 43])
        self.assertEqual(res["acl_temporal_deletion_audit"]["authorised_forbidden_leaks"], [])
        self.assertTrue(res["acl_temporal_deletion_audit"]["all_required_clauses_retrieved"])
        self.assertGreater(
            res["colbert_vs_single_vector"]["colbert_maxsim_top1_acc"],
            res["colbert_vs_single_vector"]["single_vector_top1_acc"] + 0.15,
        )
        self.assertGreater(res["vector_index_memory_1m_1536d"]["pq_compression_ratio"], 60.0)


if __name__ == "__main__":
    unittest.main()
