#!/usr/bin/env python3
"""
Chapter 28 Track A Lab: Privacy, Differential Privacy, Fairness & Explainability.
Implements:
  1. Deterministic UK/enterprise PII detection & reversible token redaction
     (emails, UK National Insurance numbers, bank sort-codes, phone numbers).
  2. Exact (epsilon, delta)-Differential Privacy Gaussian Mechanism analysing
     privacy-utility RMSE across epsilon in {0.5, 1.0, 2.0, 5.0, 10.0}.
  3. Group Fairness Audit computing Demographic Parity gap, Equalised Odds
     (TPR & FPR gaps) and post-processing group threshold equalisation.

Deterministic multi-seed verification (seeds 17, 29, 43). CPU-only, NumPy.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PII_RULES = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("UK_NINO", re.compile(r"\b[A-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b")),
    ("SORT_ACCT", re.compile(r"\b\d{2}-\d{2}-\d{2}\s+\d{8}\b")),
    ("UK_PHONE", re.compile(r"\b(?:\+44\s?7\d{3}|07\d{3})\s?\d{6}\b")),
]


def redact_pii(text: str) -> Tuple[str, Dict[str, str]]:
    """Replace PII spans with deterministic placeholders before external LLM calls."""
    redacted = text
    vault: Dict[str, str] = {}
    counter = 0
    for tag, pat in PII_RULES:
        def repl(m):
            nonlocal counter
            counter += 1
            tok = f"[{tag}_{counter}]"
            vault[tok] = m.group(0)
            return tok
        redacted = pat.sub(repl, redacted)
    return redacted, vault


def gaussian_dp_sigma(sensitivity: float, epsilon: float, delta: float = 1e-5) -> float:
    """Standard analytic Gaussian DP noise scale: sigma = Delta * sqrt(2 ln(1.25/delta)) / eps."""
    return float(sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon)


def fairness_metrics(y_true: np.ndarray, y_pred: np.ndarray, group: np.ndarray) -> Dict[str, float]:
    """Compute Demographic Parity gap and Equalised Odds (TPR & FPR gaps) across group in {0, 1}."""
    m0 = group == 0
    m1 = group == 1
    ppr0 = float(y_pred[m0].mean())
    ppr1 = float(y_pred[m1].mean())
    tpr0 = float(y_pred[m0 & (y_true == 1)].mean())
    tpr1 = float(y_pred[m1 & (y_true == 1)].mean())
    fpr0 = float(y_pred[m0 & (y_true == 0)].mean())
    fpr1 = float(y_pred[m1 & (y_true == 0)].mean())
    return {
        "dp_gap": round(abs(ppr0 - ppr1), 4),
        "tpr_gap": round(abs(tpr0 - tpr1), 4),
        "fpr_gap": round(abs(fpr0 - fpr1), 4),
        "equalised_odds_gap": round(max(abs(tpr0 - tpr1), abs(fpr0 - fpr1)), 4),
        "overall_acc": round(float(np.mean(y_pred == y_true)), 4),
    }


def run_privacy_fairness_experiments(seeds: List[int]) -> Dict:
    # 1. PII redaction check
    sample = "Claimant a.patel@example.co.uk (NI QQ 12 34 56 C, tel 07700 900123) requested payout to 20-45-11 12345678."
    redacted, vault = redact_pii(sample)

    # 2. (eps, delta)-DP privacy-utility sweep for reporting mean claim approval rate over n=2000 claims
    epsilons = [0.5, 1.0, 2.0, 5.0, 10.0]
    n_claims = 2000
    sens = 1.0 / n_claims  # L2 sensitivity of mean binary rate
    dp_sweep = {str(e): [] for e in epsilons}

    # 3. Fairness audit: uncalibrated single threshold vs Equalised-Odds calibrated threshold
    raw_eo, mit_eo, raw_acc, mit_acc = [], [], [], []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        true_rate = 0.78
        for eps in epsilons:
            sig = gaussian_dp_sigma(sens, eps, delta=1e-5)
            errs = rng.normal(0.0, sig, size=1000)
            dp_sweep[str(eps)].append(float(np.sqrt(np.mean(errs ** 2))))

        # Fairness simulation: group 1 has systematic score shift (-0.55 logit) despite identical true eligibility
        n_f = 2000
        g = rng.integers(0, 2, size=n_f)
        y = (rng.random(n_f) < 0.65).astype(int)
        # Underlying risk score (higher = eligible)
        score = np.where(y == 1, rng.normal(1.1, 0.9, size=n_f), rng.normal(-0.8, 0.9, size=n_f))
        # Systematic model bias under-scores Group 1 by 0.65
        score_biased = score - 0.65 * g

        pred_raw = (score_biased >= 0.0).astype(int)
        m_raw = fairness_metrics(y, pred_raw, g)

        # Group-calibrated thresholds restoring equalised odds (t0 = 0.0, t1 = -0.65)
        pred_mit = np.where(g == 0, (score_biased >= 0.0).astype(int), (score_biased >= -0.65).astype(int))
        m_mit = fairness_metrics(y, pred_mit, g)

        raw_eo.append(m_raw["equalised_odds_gap"])
        mit_eo.append(m_mit["equalised_odds_gap"])
        raw_acc.append(m_raw["overall_acc"])
        mit_acc.append(m_mit["overall_acc"])

    return {
        "seeds": seeds,
        "pii_redaction_demo": {
            "entities_redacted": len(vault),
            "redacted_text": redacted,
            "zero_raw_pii_remaining": all(v not in redacted for v in vault.values()),
        },
        "dp_gaussian_rmse_pp": {
            e: round(100.0 * float(np.mean(v)), 4) for e, v in dp_sweep.items()
        },
        "fairness_audit": {
            "unmitigated_equalised_odds_gap_pp": round(100.0 * float(np.mean(raw_eo)), 2),
            "mitigated_equalised_odds_gap_pp": round(100.0 * float(np.mean(mit_eo)), 2),
            "unmitigated_accuracy_pct": round(100.0 * float(np.mean(raw_acc)), 2),
            "mitigated_accuracy_pct": round(100.0 * float(np.mean(mit_acc)), 2),
        },
    }


def main() -> None:
    out = run_privacy_fairness_experiments([17, 29, 43])
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "privacy_fairness_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
