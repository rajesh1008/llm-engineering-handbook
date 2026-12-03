#!/usr/bin/env python3
"""Unit tests for Chapter 22 Capstone 7 Inference Cluster & Capacity Planner Lab."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_cluster_lab import (
    gpu_memory_plan,
    kv_cache_bytes_per_token,
    run_capstone7_experiments,
    simulate_paged_vs_contiguous_kv,
    simulate_speculative_rejection_sampling,
    speculative_expected_speedup,
)


class TestInferenceClusterLab(unittest.TestCase):
    def test_kv_cache_exact_formula_and_quantisation_headroom(self):
        # 80 layers * 2 (K+V) * 8 kv_heads * 128 head_dim * 2 bytes = 327,680 B/tok
        self.assertEqual(kv_cache_bytes_per_token(80, 8, 128, 2.0), 327680.0)
        p_fp16 = gpu_memory_plan(70.0, 2.0, 80, 8, 128, 2.0, 8192, 80.0, tp_degree=4)
        p_q = gpu_memory_plan(70.0, 0.55, 80, 8, 128, 1.0, 8192, 80.0, tp_degree=4)
        self.assertGreater(p_q["max_concurrent_seqs"], 3 * p_fp16["max_concurrent_seqs"])

    def test_paged_attention_slashes_waste_below_2_percent(self):
        lens = np.array([300, 510, 1200, 2000])
        res = simulate_paged_vs_contiguous_kv(lens, max_model_len=4096, block_size=16)
        self.assertGreater(res["static_waste_pct"], 70.0)
        self.assertLess(res["paged_waste_pct"], 2.0)
        self.assertGreater(res["capacity_multiplier"], 3.5)

    def test_speculative_rejection_sampling_preserves_exact_target_distribution(self):
        p = np.array([0.45, 0.25, 0.15, 0.10, 0.05])
        q = np.array([0.38, 0.28, 0.18, 0.10, 0.06])
        res = simulate_speculative_rejection_sampling(p, q, n_samples=30000, seed=17)
        self.assertLess(res["tvd_vs_target"], 0.01)
        self.assertAlmostEqual(res["empirical_acceptance"], res["theoretical_acceptance"], delta=0.015)

    def test_speculative_speedup_and_scheduler_slo_ordering(self):
        sp = speculative_expected_speedup(0.80, 5, 0.08)
        self.assertGreater(sp["wall_clock_speedup"], 2.4)
        res = run_capstone7_experiments([17, 29, 43])
        sc = res["schedulers"]
        self.assertGreater(
            sc["chunked_or_disaggregated_pd"]["slo_goodput_pct"],
            sc["continuous_monolithic_prefill"]["slo_goodput_pct"],
        )
        self.assertGreater(
            sc["chunked_or_disaggregated_pd"]["slo_goodput_pct"],
            sc["static_batching"]["slo_goodput_pct"],
        )


if __name__ == "__main__":
    unittest.main()
