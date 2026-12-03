#!/usr/bin/env python3
"""
Chapter 18 Track A Lab: Production Evaluation, Drift Monitoring & Selective Risk.
Implements:
  1. Distribution drift detectors: Population Stability Index (PSI), two-sample
     Kolmogorov-Smirnov (KS) statistic, and 1D Wasserstein distance across
     stable, mild covariate-shift, and severe policy-shift regimes.
  2. Selective prediction & Risk-Coverage curve (AURC) comparing uncalibrated
     overconfident probabilities vs temperature-calibrated probabilities for
     Kestrel's automated escalation threshold.
  3. Live shadow-judge silent drift monitor: detecting judge specificity decay
     via rolling human-audited sentinel probes.

Deterministic multi-seed verification (seeds 17, 29, 43). CPU-only, NumPy/SciPy.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance


def population_stability_index(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """PSI = sum_b (p_cur - p_ref) * ln(p_cur / p_ref) using quantile bins on ref."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, qs)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Deduplicate edges safely
    edges = np.unique(edges)
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    eps = 1e-6
    p_ref = np.clip(ref_counts / len(ref), eps, 1.0)
    p_cur = np.clip(cur_counts / len(cur), eps, 1.0)
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Standard L1 Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs <= hi if hi == 1.0 else probs < hi)
        if np.any(mask):
            acc = float(labels[mask].mean())
            conf = float(probs[mask].mean())
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def risk_coverage_curve(scores: np.ndarray, correct: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Sort predictions by descending confidence score; compute coverage c_k = k/n,
    selective risk r_k = (errors in top k) / k, and Area Under Risk-Coverage (AURC).
    """
    order = np.argsort(-scores)
    c_sorted = correct[order]
    n = len(c_sorted)
    cum_err = np.cumsum(1.0 - c_sorted)
    ks = np.arange(1, n + 1, dtype=np.float64)
    coverages = ks / n
    risks = cum_err / ks
    aurc = float(np.trapezoid(risks, coverages))
    return coverages, risks, aurc


def run_prod_monitoring_experiments(seeds: List[int]) -> Dict:
    drift_res = {
        "stable": {"psi": [], "ks": [], "w1": []},
        "mild_shift": {"psi": [], "ks": [], "w1": []},
        "severe_shift": {"psi": [], "ks": [], "w1": []},
    }
    cal_res = {"raw_ece": [], "cal_ece": [], "aurc_conf": [], "aurc_random": [], "risk_at_70cov": [], "risk_at_100cov": []}
    sentinel_res = {"baseline_q0": [], "drifted_q0": [], "alert_triggered": []}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        # 1. Drift detection on claim complexity / prompt log-length feature
        ref = rng.normal(0.0, 1.0, size=1000)
        cur_stable = rng.normal(0.0, 1.0, size=1000)
        cur_mild = rng.normal(0.35, 1.08, size=1000)
        cur_severe = rng.normal(0.95, 1.30, size=1000)

        for name, arr in [("stable", cur_stable), ("mild_shift", cur_mild), ("severe_shift", cur_severe)]:
            drift_res[name]["psi"].append(population_stability_index(ref, arr))
            drift_res[name]["ks"].append(float(ks_2samp(ref, arr).statistic))
            drift_res[name]["w1"].append(float(wasserstein_distance(ref, arr)))

        # 2. Calibration & selective risk-coverage on Kestrel claims
        n_eval = 1200
        true_logit = rng.normal(1.2, 1.6, size=n_eval)
        p_true = 1.0 / (1.0 + np.exp(-true_logit))
        correct = (rng.random(n_eval) < p_true).astype(np.float64)

        # Overconfident uncalibrated LLM score (temperature T=0.45 sharpens logits)
        raw_prob = 1.0 / (1.0 + np.exp(-true_logit / 0.45))
        # Temperature-calibrated probability (fitted T=2.22 restores true logit)
        cal_prob = 1.0 / (1.0 + np.exp(-(true_logit / 0.45) / 2.22))

        cal_res["raw_ece"].append(expected_calibration_error(raw_prob, correct))
        cal_res["cal_ece"].append(expected_calibration_error(cal_prob, correct))

        cov, risk, aurc_c = risk_coverage_curve(cal_prob, correct)
        _, _, aurc_r = risk_coverage_curve(rng.random(n_eval), correct)
        cal_res["aurc_conf"].append(aurc_c)
        cal_res["aurc_random"].append(aurc_r)
        idx70 = int(0.70 * n_eval) - 1
        cal_res["risk_at_70cov"].append(float(risk[idx70]))
        cal_res["risk_at_100cov"].append(float(risk[-1]))

        # 3. Shadow-judge silent drift detection via 80 human-audited negative sentinels
        base_q0 = float((rng.random(80) < 0.85).mean())
        # Silent provider update degrades specificity from 0.85 -> 0.58
        drift_q0 = float((rng.random(80) < 0.58).mean())
        sentinel_res["baseline_q0"].append(base_q0)
        sentinel_res["drifted_q0"].append(drift_q0)
        # Alert if sentinel specificity drops > 12 pp below 0.85 baseline
        sentinel_res["alert_triggered"].append(float((0.85 - drift_q0) > 0.12))

    return {
        "seeds": seeds,
        "drift_monitoring": {
            k: {m: float(np.mean(vals)) for m, vals in d.items()}
            for k, d in drift_res.items()
        },
        "selective_calibration": {k: float(np.mean(v)) for k, v in cal_res.items()},
        "sentinel_judge_drift": {k: float(np.mean(v)) for k, v in sentinel_res.items()},
    }


def main() -> None:
    out = run_prod_monitoring_experiments([17, 29, 43])
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prod_monitoring_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
