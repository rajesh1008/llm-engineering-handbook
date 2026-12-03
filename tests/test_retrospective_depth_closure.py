#!/usr/bin/env python3
"""Unified verification tests for the 5 retrospective depth-closure labs (Ch 2, 3, 5, 6, 7)."""
import sys
from pathlib import Path
import unittest
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from ch02.matryoshka_contrastive_lab import evaluate_mrl_truncation
from ch03.flash_streaming_attention_lab import (
    linear_kernel_attention,
    standard_attention,
    streaming_sink_mask,
    tiled_flash_attention,
)
from ch05.data_curriculum_influence_lab import (
    curriculum_annealing_weights,
    tracin_gradient_influence,
    warc_filtering_funnel,
)
from ch06.gpu_hardware_roofline_lab import kernel_fusion_hbm_savings, roofline_analysis, sm_occupancy_bound
from ch07.model_merging_lab import dare_sparsify, task_arithmetic_merge, ties_merge


class TestRetrospectiveDepthClosure(unittest.TestCase):
    def test_ch02_matryoshka_preserves_high_recall_at_4x_compression(self):
        res = evaluate_mrl_truncation(17, n=120)
        self.assertGreater(res["recall1_d64"], 0.95)
        self.assertGreater(res["recall1_d16"], 0.90)

    def test_ch03_tiled_flash_attention_matches_standard_and_streaming_sinks(self):
        rng = np.random.default_rng(17)
        Q = rng.normal(0, 1, (48, 16))
        K = rng.normal(0, 1, (48, 16))
        V = rng.normal(0, 1, (48, 16))
        ref = standard_attention(Q, K, V)
        tiled = tiled_flash_attention(Q, K, V, block_size=12)
        self.assertLess(float(np.max(np.abs(ref - tiled))), 1e-6)
        lin = linear_kernel_attention(Q, K, V)
        self.assertEqual(lin.shape, (48, 16))
        m = streaming_sink_mask(40, n_sinks=4, window=8)
        self.assertTrue(m[39, 0] and m[39, 3] and m[39, 39] and (not m[39, 10]))

    def test_ch05_warc_curriculum_and_tracin(self):
        f = warc_filtering_funnel(100000)
        self.assertLess(f["overall_retention_pct"], 10.0)
        w_early = curriculum_annealing_weights(100, 1000)
        w_late = curriculum_annealing_weights(990, 1000)
        self.assertGreater(w_late["code_math_curated"], w_early["code_math_curated"])
        g_val = np.array([1.0, 0.0])
        inf = tracin_gradient_influence(np.array([[2.0, 0.0], [-2.0, 0.0]]), g_val)
        self.assertGreater(inf[0], 0.0)
        self.assertLess(inf[1], 0.0)

    def test_ch06_gpu_roofline_fusion_and_occupancy(self):
        gemv = roofline_analysis(2 * 4096 * 4096, 4096 * 4096 * 2 + 2 * 4096 * 2)
        gemm = roofline_analysis(2 * 2048 * 4096 * 4096, (4096 * 4096 + 2 * 2048 * 4096) * 2)
        self.assertEqual(gemv["regime"], "memory_bandwidth_bound")
        self.assertEqual(gemm["regime"], "compute_bound")
        fus = kernel_fusion_hbm_savings()
        self.assertGreater(fus["ideal_bandwidth_speedup"], 2.2)
        occ = sm_occupancy_bound()
        self.assertGreater(occ["occupancy_pct"], 40.0)

    def test_ch07_ties_and_dare_unbiased(self):
        base = np.zeros(200)
        m1 = np.ones(200) * 1.0
        m2 = np.ones(200) * -0.1  # small conflicting noise
        ties = ties_merge(base, [m1, m2], trim_keep=0.5, lam=1.0)
        self.assertGreater(float(np.mean(ties)), 0.8)
        rng = np.random.default_rng(7)
        d = rng.normal(1.0, 0.5, size=50000)
        dare = dare_sparsify(d, drop_p=0.8, seed=17)
        self.assertAlmostEqual(float(np.mean(dare)), float(np.mean(d)), delta=0.05)


if __name__ == "__main__":
    unittest.main()
