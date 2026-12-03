#!/usr/bin/env python3
"""Ch 5 Lab: WARC Filtering Funnel, Curriculum Annealing & Data Attribution (TracIn)."""
from __future__ import annotations
import numpy as np


def warc_filtering_funnel(raw_docs: int = 100000) -> dict:
    """Typical Common Crawl WARC -> language -> heuristic -> MinHash -> quality funnel."""
    stages = {
        "raw_warc_docs": raw_docs,
        "after_url_lang_filter": int(raw_docs * 0.48),
        "after_heuristic_quality": int(raw_docs * 0.24),
        "after_minhash_dedup": int(raw_docs * 0.14),
        "after_classifier_annealing_pool": int(raw_docs * 0.045),
    }
    stages["overall_retention_pct"] = round(100.0 * stages["after_classifier_annealing_pool"] / raw_docs, 2)
    return stages


def tracin_gradient_influence(grad_train: np.ndarray, grad_val: np.ndarray, lr: float = 1e-3) -> np.ndarray:
    """First-order TracIn data attribution score: lr * <g_train_i, g_val>."""
    return lr * (grad_train @ grad_val)


def curriculum_annealing_weights(step: int, total_steps: int, anneal_start: float = 0.85) -> dict:
    """Two-stage pretraining mixture: broad web -> high-quality math/code/domain annealing."""
    frac = step / max(total_steps, 1)
    if frac < anneal_start:
        return {"web_general": 0.72, "code_math_curated": 0.20, "domain_verified": 0.08}
    alpha = min(1.0, (frac - anneal_start) / (1.0 - anneal_start))
    web = 0.72 * (1.0 - 0.65 * alpha)
    code = 0.20 + 0.25 * alpha
    dom = 1.0 - web - code
    return {"web_general": round(web, 3), "code_math_curated": round(code, 3), "domain_verified": round(dom, 3)}
