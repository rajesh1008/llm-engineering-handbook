#!/usr/bin/env python3
"""Ch 7 Lab: Model Merging — Task Arithmetic, TIES-Merging & DARE."""
from __future__ import annotations
import numpy as np


def task_arithmetic_merge(base: np.ndarray, models: list[np.ndarray], lam: float = 0.5) -> np.ndarray:
    deltas = [m - base for m in models]
    return base + lam * np.sum(deltas, axis=0)


def ties_merge(base: np.ndarray, models: list[np.ndarray], trim_keep: float = 0.25, lam: float = 1.0) -> np.ndarray:
    """Yadav et al. (NeurIPS 2023) TIES: Trim small magnitudes -> Elect majority sign -> Disjoint mean."""
    deltas = np.stack([m - base for m in models], axis=0)
    # 1. Trim per task
    trimmed = np.zeros_like(deltas)
    for i in range(deltas.shape[0]):
        thresh = np.quantile(np.abs(deltas[i]), 1.0 - trim_keep)
        trimmed[i] = np.where(np.abs(deltas[i]) >= thresh, deltas[i], 0.0)
    # 2. Elect sign by total magnitude sum
    elected_sign = np.sign(np.sum(trimmed, axis=0))
    # 3. Disjoint merge: average only values agreeing with elected sign
    agree = (np.sign(trimmed) == elected_sign) & (trimmed != 0.0)
    denom = np.maximum(np.sum(agree, axis=0), 1)
    merged_delta = np.sum(np.where(agree, trimmed, 0.0), axis=0) / denom
    return base + lam * merged_delta


def dare_sparsify(delta: np.ndarray, drop_p: float = 0.8, seed: int = 17) -> np.ndarray:
    """Yu et al. (ICML 2024) DARE: random drop p and rescale by 1/(1-p) for unbiased expectation."""
    rng = np.random.default_rng(seed)
    mask = (rng.random(delta.shape) >= drop_p).astype(np.float64)
    return (delta * mask) / (1.0 - drop_p)
