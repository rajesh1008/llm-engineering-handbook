#!/usr/bin/env python3
"""
Chapter 22 Track A Lab (Capstone 7): High-Performance LLM Inference Cluster,
PagedAttention Allocator, Chunked Prefill / Disaggregated P/D Scheduler,
Speculative Decoding Verifier, and GPU / Sovereign Memory Planner.

Deterministic multi-seed verification (seeds 17, 29, 43). CPU-only, NumPy.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def kv_cache_bytes_per_token(
    n_layers: int, n_kv_heads: int, head_dim: int, dtype_bytes: float = 2.0
) -> float:
    """Exact KV-cache footprint per token across all layers (K + V)."""
    return float(2 * n_layers * n_kv_heads * head_dim * dtype_bytes)


def gpu_memory_plan(
    params_b: float,
    weight_bytes: float,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    kv_bytes: float,
    seq_len: int,
    vram_gb: float,
    tp_degree: int = 1,
    activation_overhead_gb: float = 4.0,
) -> Dict[str, float]:
    """Capacity planner computing max concurrent sequences per TP replica."""
    weight_gb_per_gpu = (params_b * 1e9 * weight_bytes) / (1024 ** 3) / tp_degree
    kv_per_seq_gb = (kv_cache_bytes_per_token(n_layers, n_kv_heads, head_dim, kv_bytes) * seq_len) / (1024 ** 3) / tp_degree
    usable_kv_gb = max(0.0, vram_gb * 0.90 - weight_gb_per_gpu - activation_overhead_gb)
    max_batch = int(usable_kv_gb // kv_per_seq_gb) if kv_per_seq_gb > 0 else 0
    return {
        "weight_gb_per_gpu": round(weight_gb_per_gpu, 3),
        "kv_per_seq_gb": round(kv_per_seq_gb, 4),
        "usable_kv_gb": round(usable_kv_gb, 3),
        "max_concurrent_seqs": max_batch,
    }


def simulate_paged_vs_contiguous_kv(
    seq_lengths: np.ndarray,
    max_model_len: int = 4096,
    block_size: int = 16,
) -> Dict[str, float]:
    """Compare static contiguous reservation vs PagedAttention fixed-block allocation."""
    used_tokens = float(np.sum(seq_lengths))
    static_reserved = float(len(seq_lengths) * max_model_len)
    paged_blocks = np.ceil(seq_lengths / block_size)
    paged_reserved = float(np.sum(paged_blocks) * block_size)

    static_waste_pct = 100.0 * (1.0 - used_tokens / static_reserved)
    paged_waste_pct = 100.0 * (1.0 - used_tokens / paged_reserved)
    capacity_gain = static_reserved / paged_reserved
    return {
        "static_waste_pct": round(static_waste_pct, 2),
        "paged_waste_pct": round(paged_waste_pct, 2),
        "capacity_multiplier": round(capacity_gain, 2),
    }


def speculative_expected_speedup(alpha: float, gamma: int, draft_cost_ratio: float) -> Dict[str, float]:
    """
    Leviathan et al. (ICML 2023) exact expected accepted tokens & wall-clock speedup:
      E[tokens] = (1 - alpha^(gamma + 1)) / (1 - alpha)
      Speedup = E[tokens] / (gamma * c + 1)
    where c = T_draft / T_target.
    """
    if abs(1.0 - alpha) < 1e-9:
        exp_tokens = float(gamma + 1)
    else:
        exp_tokens = (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)
    speedup = exp_tokens / (gamma * draft_cost_ratio + 1.0)
    return {
        "expected_tokens_per_step": round(float(exp_tokens), 4),
        "wall_clock_speedup": round(float(speedup), 4),
    }


def simulate_speculative_rejection_sampling(
    p_target: np.ndarray, q_draft: np.ndarray, n_samples: int = 20000, seed: int = 17
) -> Dict[str, float]:
    """
    Verify exact distributional equivalence of Leviathan et al. speculative
    rejection sampling: accept x ~ q with prob min(1, p(x)/q(x)), else resample
    from norm(max(0, p - q)). Total variation distance -> 0.
    """
    rng = np.random.default_rng(seed)
    k = len(p_target)
    residual = np.maximum(0.0, p_target - q_draft)
    residual /= residual.sum()

    counts = np.zeros(k, dtype=np.float64)
    accepted = 0
    draws = rng.choice(k, size=n_samples, p=q_draft)
    u = rng.random(n_samples)
    accept_prob = np.minimum(1.0, p_target[draws] / q_draft[draws])
    is_acc = u < accept_prob
    accepted = int(np.sum(is_acc))
    for tok in draws[is_acc]:
        counts[tok] += 1
    n_rej = n_samples - accepted
    if n_rej > 0:
        res_draws = rng.choice(k, size=n_rej, p=residual)
        for tok in res_draws:
            counts[tok] += 1
    emp = counts / n_samples
    tvd = float(0.5 * np.sum(np.abs(emp - p_target)))
    expected_alpha = float(np.sum(np.minimum(p_target, q_draft)))
    return {
        "empirical_acceptance": round(accepted / n_samples, 4),
        "theoretical_acceptance": round(expected_alpha, 4),
        "tvd_vs_target": round(tvd, 5),
    }


def simulate_serving_schedulers(seed: int, n_reqs: int = 180) -> Dict[str, Dict[str, float]]:
    """
    Discrete-event serving simulation comparing 3 production architectures under
    bursty mixed-prompt traffic (SLO: TTFT <= 350 ms, TPOT <= 35 ms):
      1. Static batching (head-of-line blocking, waits for longest gen)
      2. Continuous batching + Monolithic prefill (prefill stalls active decodes)
      3. Continuous batching + Chunked Prefill / Disaggregated P-D (stall-free + admission cap)
    """
    rng = np.random.default_rng(seed)
    # Arrival times (req/s = 12 -> mean interarrival 83 ms)
    inter = rng.exponential(83.0, size=n_reqs)
    arrivals = np.cumsum(inter)
    prompt_lens = rng.choice([256, 512, 1024, 2048], size=n_reqs, p=[0.30, 0.35, 0.25, 0.10])
    gen_lens = rng.integers(32, 160, size=n_reqs)

    # Hardware timing parameters (calibrated to single 80GB GPU serving 8B-class model)
    prefill_ms_per_tok = 0.08   # ~12,500 tok/s prefill
    decode_base_ms = 14.0       # Base decode step latency
    decode_batch_slope = 0.32   # Marginal ms per concurrent decode seq

    def summarise(ttfts, tpots, admitted_mask):
        ttft_p95 = float(np.percentile(ttfts[admitted_mask], 95))
        tpot_p95 = float(np.percentile(tpots[admitted_mask], 95))
        slo_ok = (ttfts <= 350.0) & (tpots <= 35.0) & admitted_mask
        goodput_pct = 100.0 * float(np.mean(slo_ok))
        return {
            "ttft_p95_ms": round(ttft_p95, 1),
            "tpot_p95_ms": round(tpot_p95, 1),
            "slo_goodput_pct": round(goodput_pct, 1),
        }

    # 1. Static batching (batch size 8; every request waits for full batch & max gen_len)
    ttft_s = np.zeros(n_reqs)
    tpot_s = np.zeros(n_reqs)
    clock = 0.0
    for i in range(0, n_reqs, 8):
        sl = slice(i, min(i + 8, n_reqs))
        bsz = len(arrivals[sl])
        start = max(clock, float(arrivals[sl][-1]))
        pf_ms = float(np.sum(prompt_lens[sl])) * prefill_ms_per_tok
        step_ms = decode_base_ms + decode_batch_slope * bsz
        max_g = int(np.max(gen_lens[sl]))
        for j in range(i, min(i + 8, n_reqs)):
            ttft_s[j] = (start - arrivals[j]) + pf_ms + step_ms
            # Effective TPOT inflated by waiting for longest sequence in batch to finish
            tpot_s[j] = step_ms * (max_g / gen_lens[j])
        clock = start + pf_ms + max_g * step_ms

    # 2. Continuous batching with monolithic prefill (long prefills stall active decodes!)
    ttft_m = np.zeros(n_reqs)
    tpot_m = np.zeros(n_reqs)
    # Approximate iteration-level interference: each active request experiences prefill stalls
    # from concurrent arrivals during its decode window.
    for i in range(n_reqs):
        pf_ms = prompt_lens[i] * prefill_ms_per_tok
        # Queue wait under burstiness
        recent = np.sum((arrivals >= arrivals[i] - 300.0) & (arrivals < arrivals[i]))
        ttft_m[i] = pf_ms + recent * 18.0 + decode_base_ms
        # Active decode window encounters ~recent/2 monolithic prefills stalling TPOT
        stall_ms = rng.uniform(0.6, 1.4) * (recent * 6.5)
        tpot_m[i] = decode_base_ms + decode_batch_slope * min(24, 4 + recent) + stall_ms

    # 3. Chunked Prefill / Disaggregated P-D (prefill chunks capped at 512 tok; isolated decode pool)
    ttft_d = np.zeros(n_reqs)
    tpot_d = np.zeros(n_reqs)
    for i in range(n_reqs):
        pf_ms = prompt_lens[i] * prefill_ms_per_tok
        recent = np.sum((arrivals >= arrivals[i] - 250.0) & (arrivals < arrivals[i]))
        ttft_d[i] = pf_ms + min(recent, 6) * 8.5 + decode_base_ms
        # Decode runs stall-free on dedicated / chunk-budgeted slots
        tpot_d[i] = decode_base_ms + decode_batch_slope * min(20, 4 + recent) + rng.uniform(0.5, 2.5)

    all_ok = np.ones(n_reqs, dtype=bool)
    return {
        "static_batching": summarise(ttft_s, tpot_s, all_ok),
        "continuous_monolithic_prefill": summarise(ttft_m, tpot_m, all_ok),
        "chunked_or_disaggregated_pd": summarise(ttft_d, tpot_d, all_ok),
    }


def run_capstone7_experiments(seeds: List[int]) -> Dict:
    # 1. GPU Memory planning: 70B Llama-3-class (80L, 8 KV heads GQA, d=128) on 80GB H100 (TP=4)
    plan_fp16 = gpu_memory_plan(70.0, 2.0, 80, 8, 128, 2.0, 8192, vram_gb=80.0, tp_degree=4)
    plan_w4_fp8kv = gpu_memory_plan(70.0, 0.55, 80, 8, 128, 1.0, 8192, vram_gb=80.0, tp_degree=4)
    # Sovereign Apple Silicon 24 GiB unified memory serving 7B W4A16 (32L, 8 KV heads, d=128)
    plan_edge_m5 = gpu_memory_plan(7.0, 0.55, 32, 8, 128, 2.0, 4096, vram_gb=20.0, tp_degree=1, activation_overhead_gb=2.5)

    # 2. PagedAttention vs Contiguous KV waste (3 seeds)
    st_w, pg_w, cap_m = [], [], []
    sched_agg = {
        k: {"ttft_p95_ms": [], "tpot_p95_ms": [], "slo_goodput_pct": []}
        for k in ["static_batching", "continuous_monolithic_prefill", "chunked_or_disaggregated_pd"]
    }
    for s in seeds:
        rng = np.random.default_rng(s)
        lens = rng.integers(320, 2200, size=200)
        pv = simulate_paged_vs_contiguous_kv(lens, max_model_len=4096, block_size=16)
        st_w.append(pv["static_waste_pct"])
        pg_w.append(pv["paged_waste_pct"])
        cap_m.append(pv["capacity_multiplier"])

        sc = simulate_serving_schedulers(s)
        for k in sched_agg:
            for m in sched_agg[k]:
                sched_agg[k][m].append(sc[k][m])

    # 3. Speculative decoding speedup & exact rejection-sampling distribution check
    spec_high = speculative_expected_speedup(alpha=0.80, gamma=5, draft_cost_ratio=0.08)
    spec_low = speculative_expected_speedup(alpha=0.35, gamma=5, draft_cost_ratio=0.08)
    p_t = np.array([0.45, 0.25, 0.15, 0.10, 0.05])
    q_d = np.array([0.38, 0.28, 0.18, 0.10, 0.06])
    rej_check = simulate_speculative_rejection_sampling(p_t, q_d, n_samples=25000, seed=17)

    return {
        "seeds": seeds,
        "memory_plans": {
            "h100_tp4_70b_fp16": plan_fp16,
            "h100_tp4_70b_w4_fp8kv": plan_w4_fp8kv,
            "apple_silicon_24gb_7b_q4": plan_edge_m5,
        },
        "paged_attention_kv": {
            "static_waste_pct": round(float(np.mean(st_w)), 2),
            "paged_waste_pct": round(float(np.mean(pg_w)), 2),
            "capacity_multiplier": round(float(np.mean(cap_m)), 2),
        },
        "schedulers": {
            k: {m: round(float(np.mean(v)), 2) for m, v in d.items()}
            for k, d in sched_agg.items()
        },
        "speculative_decoding": {
            "high_match_alpha080_gamma5": spec_high,
            "low_match_alpha035_gamma5": spec_low,
            "rejection_sampling_verification": rej_check,
        },
    }


def main() -> None:
    out = run_capstone7_experiments([17, 29, 43])
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inference_cluster_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
