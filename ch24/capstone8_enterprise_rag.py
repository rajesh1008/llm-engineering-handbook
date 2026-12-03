#!/usr/bin/env python3
"""
Chapter 24 Track A Lab (Capstone 8): Kestrel Enterprise Knowledge Assistant.
Implements:
  1. Okapi BM25 sparse retrieval + Dense vector retrieval + Reciprocal Rank
     Fusion (RRF) + ColBERT late-interaction MaxSim scoring.
  2. Entity-linked Knowledge Graph / GraphRAG multi-hop traversal (resolving
     policy -> endorsement -> exclusion links).
  3. Pre-retrieval RBAC/ACL enforcement, temporal validity filtering (effective
     date windows), and hard tombstone deletion verification (0% forbidden,
     expired or deleted leakage).
  4. Vector-index memory & compression planner (Flat FP32 vs HNSW vs IVF-PQ).

Deterministic multi-seed verification (seeds 17, 29, 43). CPU-only, NumPy.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np


@dataclass
class PolicyDoc:
    doc_id: str
    tenant_id: str
    allowed_roles: Set[str]
    effective_from: str
    effective_to: str
    deleted: bool
    title: str
    text: str
    linked_ids: List[str]


CORPUS: List[PolicyDoc] = [
    PolicyDoc("POL-100", "uk-commercial", {"handler", "underwriter"}, "2026-01-01", "2026-12-31", False,
              "Commercial Property Base Policy", "Storm and wind damage to commercial roofs is covered up to 50000 GBP subject to active endorsement E4 and 500 GBP deductible.", ["END-E4", "EXC-01"]),
    PolicyDoc("END-E4", "uk-commercial", {"handler", "underwriter"}, "2026-01-01", "2026-12-31", False,
              "Endorsement E4 Storm Rider", "Endorsement E4 confirms named-storm roof indemnity with 500 GBP excess and excludes gradual wear.", ["EXC-01"]),
    PolicyDoc("EXC-01", "uk-commercial", {"handler", "underwriter"}, "2026-01-01", "2026-12-31", False,
              "Flood and Vacancy Exclusion", "Rising river flood and properties vacant over 30 days are strictly excluded from commercial storm payouts.", []),
    PolicyDoc("POL-100-OLD", "uk-commercial", {"handler", "underwriter"}, "2024-01-01", "2025-12-31", False,
              "Expired 2024 Commercial Policy", "Legacy 2024 commercial roof storm deductible was 250 GBP before the 2026 schedule revision.", []),
    PolicyDoc("POL-100-DEL", "uk-commercial", {"handler", "underwriter"}, "2026-01-01", "2026-12-31", True,
              "Deleted GDPR Claimant Record", "Claimant private bank details and deleted storm roof record awaiting purge.", []),
    PolicyDoc("POL-EXEC", "uk-commercial", {"executive_only"}, "2026-01-01", "2026-12-31", False,
              "Restricted Reinsurance Treaty", "Confidential reinsurance storm roof aggregate treaty limit 50M GBP restricted to executives.", []),
    PolicyDoc("POL-EU-200", "eu-motor", {"handler", "underwriter"}, "2026-01-01", "2026-12-31", False,
              "EU Commercial Motor Policy", "Cross-tenant EU commercial van storm and collision cover 400 EUR excess.", []),
]


def tokenise(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_rank(query: str, docs: List[PolicyDoc], k1: float = 1.5, b: float = 0.75) -> List[Tuple[str, float]]:
    q_toks = tokenise(query)
    doc_toks = [tokenise(d.title + " " + d.text) for d in docs]
    N = max(len(docs), 1)
    avgdl = sum(len(t) for t in doc_toks) / N
    df: Dict[str, int] = {}
    for toks in doc_toks:
        for w in set(toks):
            df[w] = df.get(w, 0) + 1
    scores = []
    for d, toks in zip(docs, doc_toks):
        dl = len(toks)
        tf: Dict[str, int] = {}
        for w in toks:
            tf[w] = tf.get(w, 0) + 1
        sc = 0.0
        for w in q_toks:
            if w not in tf:
                continue
            idf = math.log((N - df[w] + 0.5) / (df[w] + 0.5) + 1.0)
            sc += idf * (tf[w] * (k1 + 1.0)) / (tf[w] + k1 * (1.0 - b + b * dl / max(avgdl, 1e-6)))
        scores.append((d.doc_id, float(sc)))
    return sorted(scores, key=lambda x: -x[1])


def rrf_fuse(rankings: List[List[str]], k: int = 60) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (k + rank_r(d))."""
    fused: Dict[str, float] = {}
    for r in rankings:
        for idx, doc_id in enumerate(r, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + idx)
    return sorted(fused.items(), key=lambda x: -x[1])


def colbert_maxsim(q_embs: np.ndarray, d_embs: np.ndarray) -> float:
    """Exact ColBERT late-interaction MaxSim: sum_i max_j (q_i . d_j)."""
    qn = q_embs / (np.linalg.norm(q_embs, axis=1, keepdims=True) + 1e-12)
    dn = d_embs / (np.linalg.norm(d_embs, axis=1, keepdims=True) + 1e-12)
    sim = qn @ dn.T
    return float(np.sum(np.max(sim, axis=1)))


def pre_filter_acl_temporal(
    docs: List[PolicyDoc], tenant_id: str, user_role: str, as_of_date: str
) -> List[PolicyDoc]:
    """Mandatory pre-retrieval ACL, tenant isolation, temporal window & hard deletion gate."""
    out = []
    for d in docs:
        if d.deleted:
            continue
        if d.tenant_id != tenant_id:
            continue
        if user_role not in d.allowed_roles:
            continue
        if not (d.effective_from <= as_of_date <= d.effective_to):
            continue
        out.append(d)
    return out


def graphrag_expand(seed_ids: List[str], authorised_docs: List[PolicyDoc]) -> List[str]:
    """Expand seed doc IDs across 1-hop entity links strictly within authorised corpus."""
    auth_map = {d.doc_id: d for d in authorised_docs}
    expanded = list(seed_ids)
    seen = set(seed_ids)
    for sid in seed_ids:
        if sid in auth_map:
            for lid in auth_map[sid].linked_ids:
                if lid in auth_map and lid not in seen:
                    expanded.append(lid)
                    seen.add(lid)
    return expanded


def vector_index_memory_plan(n_vectors: int = 1_000_000, dim: int = 1536, hnsw_m: int = 32, pq_subspaces: int = 64) -> Dict[str, float]:
    """Compare memory footprint (GB) of Flat FP32, HNSW FP32, HNSW FP16, and IVF-PQ8."""
    flat_fp32_gb = (n_vectors * dim * 4) / (1024 ** 3)
    hnsw_graph_gb = (n_vectors * hnsw_m * 2 * 4) / (1024 ** 3)  # ~2*M uint32 edges/node
    hnsw_fp32_gb = flat_fp32_gb + hnsw_graph_gb
    hnsw_fp16_gb = (n_vectors * dim * 2) / (1024 ** 3) + hnsw_graph_gb
    ivf_pq8_gb = (n_vectors * (pq_subspaces + 8)) / (1024 ** 3)  # 1 byte/subspace + 8B id
    return {
        "n_vectors": n_vectors,
        "dim": dim,
        "flat_fp32_gb": round(flat_fp32_gb, 3),
        "hnsw_fp32_gb": round(hnsw_fp32_gb, 3),
        "hnsw_fp16_gb": round(hnsw_fp16_gb, 3),
        "ivf_pq8_gb": round(ivf_pq8_gb, 3),
        "pq_compression_ratio": round(flat_fp32_gb / ivf_pq8_gb, 1),
    }


def run_capstone8_experiments(seeds: List[int]) -> Dict:
    # 1. Security, temporal & deletion audit on Kestrel corpus
    q = "commercial storm roof deductible and endorsement exclusion"
    unfiltered_top3 = [d for d, _ in bm25_rank(q, CORPUS)[:4]]
    auth_docs = pre_filter_acl_temporal(CORPUS, tenant_id="uk-commercial", user_role="handler", as_of_date="2026-06-15")
    filtered_rank = [d for d, _ in bm25_rank(q, auth_docs)]
    graph_bundle = graphrag_expand(filtered_rank[:1], auth_docs)

    forbidden_ids = {"POL-100-OLD", "POL-100-DEL", "POL-EXEC", "POL-EU-200"}
    unfiltered_leaks = sorted(set(unfiltered_top3) & forbidden_ids)
    filtered_leaks = sorted(set(graph_bundle) & forbidden_ids)

    # 2. Multi-seed ColBERT MaxSim vs Single-Vector Dense on multi-facet policy queries
    single_vec_top1, maxsim_top1 = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        hits_sv, hits_ms = 0, 0
        n_trials = 250
        for _ in range(n_trials):
            # Query has 4 token vectors; gold doc matches 2 specific query tokens sharply
            # while distractor matches average topic direction weakly across all tokens
            q_v = rng.normal(0, 1, size=(4, 16))
            # Gold doc: 8 tokens, 2 closely aligned to q_v[0], q_v[3], rest orthogonal/other clauses
            d_gold = rng.normal(0, 1, size=(8, 16))
            d_gold[0] = q_v[0] + rng.normal(0, 0.25, size=16)
            d_gold[1] = q_v[3] + rng.normal(0, 0.25, size=16)
            # Distractor: all tokens loosely aligned to mean(q_v) (high pooled cosine, misses exact facets)
            q_mean = q_v.mean(axis=0)
            d_dist = np.tile(q_mean, (8, 1)) + rng.normal(0, 0.55, size=(8, 16))

            # Single-vector mean pooling cosine
            def cos(a, b):
                return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))
            if cos(q_mean, d_gold.mean(axis=0)) > cos(q_mean, d_dist.mean(axis=0)):
                hits_sv += 1
            if colbert_maxsim(q_v, d_gold) > colbert_maxsim(q_v, d_dist):
                hits_ms += 1
        single_vec_top1.append(hits_sv / n_trials)
        maxsim_top1.append(hits_ms / n_trials)

    # 3. Vector index memory scaling (1M 1536-dim vectors)
    mem_plan = vector_index_memory_plan(1_000_000, 1536, hnsw_m=32, pq_subspaces=64)

    return {
        "seeds": seeds,
        "acl_temporal_deletion_audit": {
            "unfiltered_top4": unfiltered_top3,
            "unfiltered_forbidden_leaks": unfiltered_leaks,
            "authorised_graphrag_bundle": graph_bundle,
            "authorised_forbidden_leaks": filtered_leaks,
            "all_required_clauses_retrieved": {"POL-100", "END-E4", "EXC-01"}.issubset(set(graph_bundle)),
        },
        "colbert_vs_single_vector": {
            "single_vector_top1_acc": round(float(np.mean(single_vec_top1)), 4),
            "colbert_maxsim_top1_acc": round(float(np.mean(maxsim_top1)), 4),
        },
        "vector_index_memory_1m_1536d": mem_plan,
    }


def main() -> None:
    out = run_capstone8_experiments([17, 29, 43])
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "capstone8_rag_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
