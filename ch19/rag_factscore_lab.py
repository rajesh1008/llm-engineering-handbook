#!/usr/bin/env python3
"""
Chapter 19 Track A Lab: Hallucination, Grounding, FActScore & RAG/GraphRAG Evaluation.
Implements:
  1. Retrieval ranking metrics: Recall@k, Mean Reciprocal Rank (MRR), and
     Normalised Discounted Cumulative Gain (NDCG@k) comparing BM25, dense,
     hybrid+rerank, and multi-hop GraphRAG on Kestrel policy-clause queries.
  2. FActScore atomic claim decomposition & length-penalised factual precision
     (Min et al., 2023) plus Citation Precision and Citation Recall.
  3. End-to-end RAG failure-attribution matrix separating Retrieval Miss,
     Context-Ignored Faithfulness Failure (hallucination despite gold context),
     and Grounded Correct Generation.

Deterministic multi-seed verification (seeds 17, 29, 43). CPU-only, NumPy.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np


def recall_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 1.0
    top = set(retrieved[:k])
    return float(len(top & relevant) / len(relevant))


def mrr_score(retrieved: Sequence[str], relevant: Set[str]) -> float:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevance_grades: Dict[str, float], k: int) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        rel = relevance_grades.get(doc_id, 0.0)
        dcg += (2.0 ** rel - 1.0) / math.log2(rank + 1.0)
    ideal_rels = sorted(relevance_grades.values(), reverse=True)[:k]
    idcg = sum((2.0 ** rel - 1.0) / math.log2(rank + 1.0) for rank, rel in enumerate(ideal_rels, start=1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def factscore(supported_flags: Sequence[int], gamma: float = 10.0) -> Dict[str, float]:
    """
    Min et al. (2023) FActScore:
      raw_precision = (# supported atomic facts) / (total atomic facts)
      length_penalty = exp(1 - gamma / n_facts) if n_facts < gamma else 1.0
      factscore_penalised = length_penalty * raw_precision
    Prevents trivial gaming via 1-fact tautological answers.
    """
    n = len(supported_flags)
    if n == 0:
        return {"n_facts": 0, "raw_precision": 0.0, "length_penalty": 0.0, "factscore": 0.0}
    raw = float(sum(supported_flags) / n)
    lp = math.exp(1.0 - gamma / n) if n < gamma else 1.0
    return {
        "n_facts": n,
        "raw_precision": raw,
        "length_penalty": float(lp),
        "factscore": float(lp * raw),
    }


def citation_metrics(
    claims_supported: Sequence[bool],
    citations_given: Sequence[Set[str]],
    true_evidence: Sequence[Set[str]],
) -> Dict[str, float]:
    """
    Citation Precision: fraction of cited doc IDs that actually support their claim.
    Citation Recall: fraction of factual claims backed by at least one valid supporting citation.
    """
    total_cites = 0
    valid_cites = 0
    recalled_claims = 0
    for supp, cited, gold in zip(claims_supported, citations_given, true_evidence):
        total_cites += len(cited)
        valid_cites += len(cited & gold)
        if supp and len(cited & gold) > 0:
            recalled_claims += 1
    prec = (valid_cites / total_cites) if total_cites > 0 else 0.0
    rec = (recalled_claims / len(claims_supported)) if claims_supported else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"citation_precision": float(prec), "citation_recall": float(rec), "citation_f1": float(f1)}


def run_rag_factscore_experiments(seeds: List[int]) -> Dict:
    # 1. Concrete FActScore length-penalty gaming demonstration
    gaming_1fact = factscore([1], gamma=6.0)
    hallucinating_8fact = factscore([1, 1, 1, 1, 1, 0, 0, 0], gamma=6.0)
    grounded_7fact = factscore([1, 1, 1, 1, 1, 1, 1], gamma=6.0)

    # 2. Multi-seed Retrieval (BM25, Dense, Hybrid+Rerank, Multi-Hop GraphRAG) on 200 multi-clause claims
    systems = ["bm25", "dense", "hybrid_rerank", "graphrag_multihop"]
    ret_metrics = {s: {"recall_5": [], "mrr": [], "ndcg_5": [], "all_hops_5": []} for s in systems}
    # 3. End-to-end RAG failure attribution breakdown (Hybrid+Rerank + Unconstrained vs Grounded Generator)
    attr_unconstrained = {"grounded_correct": [], "retrieval_miss": [], "faithfulness_hallucination": []}
    attr_grounded = {"grounded_correct": [], "retrieval_miss": [], "faithfulness_hallucination": []}

    # Retrieval hit probabilities per required hop (2 required docs per Kestrel claim: policy clause + endorsement)
    # Scores govern how high relevant docs rank among 50 candidates
    sys_signal = {
        "bm25": (1.55, 0.85),              # Strong exact clause IDs, weak on paraphrased endorsement hop
        "dense": (1.40, 1.30),             # Balanced semantic recall, misses exact numeric endorsement codes
        "hybrid_rerank": (2.25, 1.85),     # Combines lexical + dense + cross-encoder rerank
        "graphrag_multihop": (2.35, 2.55), # Follows policy->endorsement entity edges for 2nd hop
    }

    n_queries = 200
    n_corpus = 50
    doc_ids = [f"D{i:02d}" for i in range(n_corpus)]

    for seed in seeds:
        rng = np.random.default_rng(seed)
        for s in systems:
            sig1, sig2 = sys_signal[s]
            r5_l, mrr_l, ndcg_l, allhop_l = [], [], [], []
            for _ in range(n_queries):
                scores = rng.normal(0.0, 1.0, size=n_corpus)
                scores[0] += sig1  # Hop 1: primary policy clause (grade 2)
                scores[1] += sig2  # Hop 2: linked endorsement/exclusion (grade 2)
                scores[2] += 0.5 * sig1  # Partial supporting context (grade 1)
                ranked = [doc_ids[i] for i in np.argsort(-scores)]
                rel_set = {"D00", "D01"}
                grades = {"D00": 2.0, "D01": 2.0, "D02": 1.0}
                r5_l.append(recall_at_k(ranked, rel_set, 5))
                mrr_l.append(mrr_score(ranked, rel_set))
                ndcg_l.append(ndcg_at_k(ranked, grades, 5))
                allhop_l.append(float(rel_set.issubset(set(ranked[:5]))))
            ret_metrics[s]["recall_5"].append(float(np.mean(r5_l)))
            ret_metrics[s]["mrr"].append(float(np.mean(mrr_l)))
            ret_metrics[s]["ndcg_5"].append(float(np.mean(ndcg_l)))
            ret_metrics[s]["all_hops_5"].append(float(np.mean(allhop_l)))

        # Failure attribution on 400 queries with 82% complete retrieval
        n_e2e = 400
        ret_ok = rng.random(n_e2e) < 0.82
        # Unconstrained generator: 19% faithfulness hallucination even when gold context is present
        hall_unc = ret_ok & (rng.random(n_e2e) < 0.19)
        corr_unc = ret_ok & (~hall_unc)
        attr_unconstrained["retrieval_miss"].append(float((~ret_ok).mean()))
        attr_unconstrained["faithfulness_hallucination"].append(float(hall_unc.mean()))
        attr_unconstrained["grounded_correct"].append(float(corr_unc.mean()))

        # Citation-verified grounded generator: 3.5% residual faithfulness error
        hall_grd = ret_ok & (rng.random(n_e2e) < 0.035)
        corr_grd = ret_ok & (~hall_grd)
        attr_grounded["retrieval_miss"].append(float((~ret_ok).mean()))
        attr_grounded["faithfulness_hallucination"].append(float(hall_grd.mean()))
        attr_grounded["grounded_correct"].append(float(corr_grd.mean()))

    return {
        "seeds": seeds,
        "factscore_demo": {
            "gaming_1fact": gaming_1fact,
            "hallucinating_8fact": hallucinating_8fact,
            "grounded_7fact": grounded_7fact,
        },
        "retrieval_comparison": {
            s: {m: float(np.mean(v)) for m, v in d.items()}
            for s, d in ret_metrics.items()
        },
        "failure_attribution": {
            "unconstrained_rag": {k: float(np.mean(v)) for k, v in attr_unconstrained.items()},
            "citation_verified_rag": {k: float(np.mean(v)) for k, v in attr_grounded.items()},
        },
    }


def main() -> None:
    out = run_rag_factscore_experiments([17, 29, 43])
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rag_factscore_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
