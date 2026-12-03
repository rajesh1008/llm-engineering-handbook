# Chapter 22 — Inference Engineering, Edge & Capstone 7 Labs

Dual-track companion labs for Chapter 22:

- **Track A (`inference_cluster_lab.py`, Capstone 7):** Exact GPU/sovereign KV-cache memory planner, PagedAttention block allocator vs static contiguous reservation, discrete-event scheduler comparing static batching vs continuous monolithic prefill vs chunked/disaggregated prefill-decode, and Leviathan et al. speculative decoding speedup + exact rejection-sampling distribution verification.
- **Track B (`mps_inference_bench.py`, Apple M5 MPS):** Live `Qwen/Qwen2.5-0.5B-Instruct` (`bfloat16`) prefill TTFT, decode TPOT, aggregate throughput (tok/s) and allocated Metal memory across batch sizes $B \in \{1, 4, 8, 16\}$.
- **Tests (`test_inference_cluster_lab.py`):** 4 deterministic unit tests.

## Run
```bash
python3 -m ch22.inference_cluster_lab
python3 ch22/mps_inference_bench.py
pytest -v ch22/test_inference_cluster_lab.py
```
