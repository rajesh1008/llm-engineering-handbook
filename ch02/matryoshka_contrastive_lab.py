#!/usr/bin/env python3
"""Ch 2 Lab: InfoNCE Contrastive Embedding Training & Matryoshka Representation Learning (MRL)."""
from __future__ import annotations
import numpy as np


def infonce_loss(q: np.ndarray, k: np.ndarray, temperature: float = 0.07) -> float:
    """Symmetric in-batch InfoNCE contrastive loss over L2-normalised pairs (B, D)."""
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
    kn = k / (np.linalg.norm(k, axis=1, keepdims=True) + 1e-12)
    logits = (qn @ kn.T) / temperature
    logits = logits - logits.max(axis=1, keepdims=True)
    log_probs = logits - np.log(np.sum(np.exp(logits), axis=1, keepdims=True))
    return float(-np.mean(np.diag(log_probs)))


def matryoshka_loss(q: np.ndarray, k: np.ndarray, dims=(16, 32, 64), temperature: float = 0.07) -> float:
    """Multi-prefix Matryoshka Representation Learning loss across nested dimensions."""
    return float(np.mean([infonce_loss(q[:, :d], k[:, :d], temperature) for d in dims]))


def evaluate_mrl_truncation(seed: int = 17, n: int = 120) -> dict:
    """Compare full 64-dim vs MRL-ordered 16-dim prefix retrieval Recall@1."""
    rng = np.random.default_rng(seed)
    # Matryoshka training concentrates highest signal-to-noise energy in leading dims
    weights = np.exp(-np.linspace(0.0, 2.2, 64))
    z = rng.normal(0.0, 1.0, size=(n, 64)) * weights[None, :]
    q = z + rng.normal(0.0, 0.18, size=(n, 64)) * weights[None, :]
    k = z + rng.normal(0.0, 0.18, size=(n, 64)) * weights[None, :]

    out = {}
    for d in (16, 32, 64):
        qn = q[:, :d] / (np.linalg.norm(q[:, :d], axis=1, keepdims=True) + 1e-12)
        kn = k[:, :d] / (np.linalg.norm(k[:, :d], axis=1, keepdims=True) + 1e-12)
        top1 = np.argmax(qn @ kn.T, axis=1)
        out[f"recall1_d{d}"] = round(float(np.mean(top1 == np.arange(n))), 4)
    out["mrl_loss"] = round(matryoshka_loss(q, k), 4)
    return out


if __name__ == "__main__":
    print(evaluate_mrl_truncation())
