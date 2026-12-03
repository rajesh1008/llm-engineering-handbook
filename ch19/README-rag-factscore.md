# Chapter 19 — Hallucination, Grounding, FActScore & RAG/GraphRAG Evaluation Lab

Runnable Track A (CPU) companion lab for Chapter 19:

- `rag_factscore_lab.py`: Exact Recall@k, MRR, NDCG@k and multi-hop completeness across BM25, dense, hybrid+rerank and GraphRAG; Min et al. (2023) length-penalised FActScore atomic factual precision; Citation Precision/Recall; end-to-end RAG retrieval-vs-faithfulness failure attribution.
- `test_rag_factscore_lab.py`: 4 deterministic unit tests.

## Run
```bash
python3 -m ch19.rag_factscore_lab
pytest -v ch19/test_rag_factscore_lab.py
```
