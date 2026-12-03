#!/usr/bin/env python3
"""
Ch 6 Lab: GPU Architecture & Hardware-Aware Engineering (SMs, Warps, Tensor Cores,
Roofline Analysis, Kernel Fusion, Occupancy & PyTorch Profiler Metrics).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def roofline_analysis(
    flops: float,
    bytes_moved: float,
    peak_tflops: float = 989.0,    # NVIDIA H100 SXM5 BF16 Tensor Core peak
    hbm_bw_tb_s: float = 3.35,     # NVIDIA H100 SXM5 HBM3 bandwidth
) -> dict:
    """Exact GPU roofline latency, arithmetic intensity, ridge point & regime."""
    ai = flops / max(bytes_moved, 1.0)
    ridge = (peak_tflops * 1e12) / (hbm_bw_tb_s * 1e12)
    t_compute_us = (flops / (peak_tflops * 1e12)) * 1e6
    t_mem_us = (bytes_moved / (hbm_bw_tb_s * 1e12)) * 1e6
    t_bound_us = max(t_compute_us, t_mem_us)
    achieved_tflops = (flops / (t_bound_us * 1e-6)) / 1e12
    return {
        "arithmetic_intensity": round(ai, 2),
        "ridge_point": round(ridge, 2),
        "regime": "compute_bound" if ai >= ridge else "memory_bandwidth_bound",
        "bound_time_us": round(t_bound_us, 3),
        "achieved_tflops": round(achieved_tflops, 2),
        "mfu_upper_bound_pct": round(100.0 * achieved_tflops / peak_tflops, 2),
    }


def kernel_fusion_hbm_savings(n_tokens: int = 4096, d_model: int = 4096, dtype_bytes: int = 2) -> dict:
    """
    Compare unfused (Residual Add -> RMSNorm -> Linear Gate) vs fused Triton kernel:
    unfused writes/reads intermediate tensors to HBM 3x; fused keeps intermediates in SRAM.
    """
    tensor_bytes = n_tokens * d_model * dtype_bytes
    # Unfused: Add(2R+1W) + RMSNorm(1R+1W) + Scale/Act(1R+1W) = 7 tensor trips
    unfused_bytes = 7 * tensor_bytes
    # Fused Triton kernel: 2 inputs read + 1 output written = 3 tensor trips
    fused_bytes = 3 * tensor_bytes
    speedup = unfused_bytes / fused_bytes
    return {
        "unfused_hbm_mb": round(unfused_bytes / (1024 ** 2), 2),
        "fused_hbm_mb": round(fused_bytes / (1024 ** 2), 2),
        "memory_traffic_reduction_pct": round(100.0 * (1.0 - fused_bytes / unfused_bytes), 2),
        "ideal_bandwidth_speedup": round(speedup, 2),
    }


def sm_occupancy_bound(
    threads_per_block: int = 256,
    regs_per_thread: int = 64,
    smem_per_block_kb: float = 48.0,
    max_warps_per_sm: int = 64,
    max_regs_per_sm: int = 65536,
    max_smem_per_sm_kb: float = 228.0,
) -> dict:
    """Compute theoretical GPU SM warp occupancy limited by registers, shared memory & threads."""
    warps_per_block = threads_per_block // 32
    by_warps = max_warps_per_sm // warps_per_block
    by_regs = max_regs_per_sm // (threads_per_block * regs_per_thread)
    by_smem = int(max_smem_per_sm_kb // max(smem_per_block_kb, 1e-6))
    active_blocks = max(1, min(by_warps, by_regs, by_smem))
    active_warps = min(max_warps_per_sm, active_blocks * warps_per_block)
    return {
        "active_blocks_per_sm": active_blocks,
        "active_warps_per_sm": active_warps,
        "occupancy_pct": round(100.0 * active_warps / max_warps_per_sm, 2),
        "limiting_resource": (
            "registers" if by_regs <= min(by_warps, by_smem)
            else ("shared_memory" if by_smem <= by_warps else "warp_slots")
        ),
    }


def main() -> None:
    # 1. Decode GEMV (B=1, d=4096->4096) vs Prefill GEMM (B*S=2048, d=4096->4096)
    gemv = roofline_analysis(2 * 1 * 4096 * 4096, 4096 * 4096 * 2 + 2 * 4096 * 2)
    gemm = roofline_analysis(2 * 2048 * 4096 * 4096, (4096 * 4096 + 2 * 2048 * 4096) * 2)
    fusion = kernel_fusion_hbm_savings()
    occ = sm_occupancy_bound(threads_per_block=256, regs_per_thread=64, smem_per_block_kb=48.0)
    out = {"decode_gemv": gemv, "prefill_gemm": gemm, "triton_fusion": fusion, "h100_sm_occupancy": occ}
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gpu_hardware_roofline_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
