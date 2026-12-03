#!/usr/bin/env python3
"""Unit tests for Chapter 19 Hallucination, FActScore & RAG/GraphRAG Evaluation Lab."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_factscore_lab import (
    citation_metrics,
    factscore,
    mrr_score,
    ndcg_at_k,
    recall_at_k,
    run_rag_factscore_experiments,
)


class TestRAGFactScoreLab(unittest.TestCase):
    def test_ranking_metrics_exact_identities(self):
        ranked = ["D1", "D2", "D3", "D4"]
        self.assertAlmostEqual(recall_at_k(ranked, {"D1", "D3"}, 2), 0.5)
        self.assertAlmostEqual(mrr_score(ranked, {"D3"}), 1.0 / 3.0)
        self.assertAlmostEqual(ndcg_at_k(ranked, {"D1": 2.0, "D2": 1.0}, 2), 1.0)
        self.assertLess(ndcg_at_k(["D2", "D1"], {"D1": 2.0, "D2": 1.0}, 2), 1.0)

    def test_factscore_penalises_trivial_one_fact_gaming(self):
        g = factscore([1], gamma=6.0)
        full = factscore([1, 1, 1, 1, 1, 1], gamma=6.0)
        self.assertAlmostEqual(g["raw_precision"], 1.0)
        self.assertLess(g["factscore"], 0.05)
        self.assertAlmostEqual(full["factscore"], 1.0)

    def test_citation_precision_and_recall(self):
        cm = citation_metrics(
            claims_supported=[True, True, False],
            citations_given=[{"P1", "P9"}, {"P2"}, {"P9"}],
            true_evidence=[{"P1"}, {"P2"}, set()],
        )
        # 2 valid cites out of 4 total cites -> precision 0.5; 2 of 3 claims supported+cited -> recall 2/3
        self.assertAlmostEqual(cm["citation_precision"], 0.5)
        self.assertAlmostEqual(cm["citation_recall"], 2.0 / 3.0)

    def test_graphrag_beats_flat_retrievers_on_multihop_and_grounding_cuts_hallucination(self):
        res = run_rag_factscore_experiments([17, 29, 43])
        rc = res["retrieval_comparison"]
        self.assertGreater(rc["graphrag_multihop"]["all_hops_5"], rc["hybrid_rerank"]["all_hops_5"])
        self.assertGreater(rc["hybrid_rerank"]["ndcg_5"], rc["bm25"]["ndcg_5"])
        fa = res["failure_attribution"]
        self.assertLess(
            fa["citation_verified_rag"]["faithfulness_hallucination"],
            0.30 * fa["unconstrained_rag"]["faithfulness_hallucination"],
        )


if __name__ == "__main__":
    unittest.main()
