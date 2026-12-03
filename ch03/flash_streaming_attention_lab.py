#!/usr/bin/env python3
"""Ch 3 Lab: GPU-Aware Tiled Online-Softmax Attention (FlashAttention), Linear Attention & Attention Sinks."""
from __future__ import annotations
import math
import numpy as np


def standard_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    d = Q.shape[-1]
    S = (Q @ K.T) / math.sqrt(d)
    S -= S.max(axis=-1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=-1, keepdims=True)
    return P @ V


def tiled_flash_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, block_size: int = 16) -> np.ndarray:
    """Exact FlashAttention-style online-softmax tiled forward pass without N x N HBM matrix."""
    N, d = Q.shape
    scale = 1.0 / math.sqrt(d)
    O = np.zeros_like(Q)
    for i in range(0, N, block_size):
        q_blk = Q[i:i + block_size]
        bq = q_blk.shape[0]
        m_i = np.full((bq, 1), -np.inf)
        l_i = np.zeros((bq, 1))
        o_i = np.zeros((bq, d))
        for j in range(0, N, block_size):
            k_blk = K[j:j + block_size]
            v_blk = V[j:j + block_size]
            s_ij = (q_blk @ k_blk.T) * scale
            m_new = np.maximum(m_i, s_ij.max(axis=-1, keepdims=True))
            alpha = np.exp(m_i - m_new)
            p_ij = np.exp(s_ij - m_new)
            l_new = alpha * l_i + p_ij.sum(axis=-1, keepdims=True)
            o_i = (o_i * (alpha * l_i) + p_ij @ v_blk) / l_new
            m_i, l_i = m_new, l_new
        O[i:i + block_size] = o_i
    return O


def linear_kernel_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """O(N d^2) linear attention via positive feature map phi(x) = elu(x) + 1."""
    phi = lambda x: np.where(x > 0, x + 1.0, np.exp(np.clip(x, -10, 0)))
    Qp, Kp = phi(Q), phi(K)
    kv = Kp.T @ V  # (d, d)
    z = 1.0 / (Qp @ Kp.sum(axis=0, keepdims=True).T + 1e-6)
    return (Qp @ kv) * z


def streaming_sink_mask(seq_len: int, n_sinks: int = 4, window: int = 16) -> np.ndarray:
    """StreamingLLM mask keeping initial sink tokens + sliding recent window."""
    mask = np.zeros((seq_len, seq_len), dtype=bool)
    for t in range(seq_len):
        mask[t, :min(n_sinks, t + 1)] = True
        mask[t, max(0, t - window + 1):t + 1] = True
    return mask
