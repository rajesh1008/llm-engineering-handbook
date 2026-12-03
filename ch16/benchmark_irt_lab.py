#!/usr/bin/env python3
"""
Chapter 16 Track A Lab: Benchmarks, Contamination and Capability Measurement.
Implements:
  1. 2-Parameter Logistic (2PL) Item Response Theory (IRT) fitting, Fisher
     item information analysis (benchmark saturation), and tinyBenchmarks-style
     anchor compression (K=40 items predicting 400-item accuracy vs random K=40).
  2. Black-box test-set contamination detection via Oren et al. (ICLR 2024)
     order-exchangeability sharded rank test (clean vs contaminated models).
  3. Isomorphic perturbation-invariance gap (memorisation vs reasoning).

Deterministic multi-seed verification (seeds 17, 29, 43). CPU-only, NumPy/SciPy.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr, wilcoxon


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def irt_fisher_info(theta: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fisher information I_j(theta) = a_j^2 * p * (1 - p)."""
    p = sigmoid(a[None, :] * (theta[:, None] - b[None, :]))
    return (a[None, :] ** 2) * p * (1.0 - p)


def fit_2pl_irt(
    Y: np.ndarray,
    n_iters: int = 12,
    l2_theta: float = 0.25,
    l2_item: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Alternating MAP estimation of 2PL IRT parameters (theta, a, b)."""
    n_models, n_items = Y.shape
    # Initial abilities from logit empirical accuracy
    acc = np.clip(Y.mean(axis=1), 0.05, 0.95)
    theta = np.log(acc / (1.0 - acc))
    theta = (theta - theta.mean()) / (theta.std() + 1e-8)

    p_item = np.clip(Y.mean(axis=0), 0.05, 0.95)
    b = -np.log(p_item / (1.0 - p_item))
    a = np.ones(n_items, dtype=np.float64)

    for _ in range(n_iters):
        # Update items (a_j, b_j) given theta
        for j in range(n_items):
            yj = Y[:, j]
            def item_nll(params):
                aj, bj = params[0], params[1]
                z = aj * (theta - bj)
                p = sigmoid(z)
                nll = -np.sum(yj * np.log(p + 1e-12) + (1.0 - yj) * np.log(1.0 - p + 1e-12))
                reg = 0.5 * l2_item * ((aj - 1.2) ** 2 + bj ** 2)
                return nll + reg

            res = minimize(
                item_nll,
                x0=np.array([a[j], b[j]]),
                bounds=[(0.15, 4.0), (-4.0, 4.0)],
                method="L-BFGS-B",
            )
            a[j], b[j] = res.x[0], res.x[1]

        # Update abilities theta_i given (a, b)
        for i in range(n_models):
            yi = Y[i, :]
            def theta_nll(t_arr):
                t = t_arr[0]
                z = a * (t - b)
                p = sigmoid(z)
                nll = -np.sum(yi * np.log(p + 1e-12) + (1.0 - yi) * np.log(1.0 - p + 1e-12))
                return nll + 0.5 * l2_theta * (t ** 2)

            res = minimize(theta_nll, x0=np.array([theta[i]]), bounds=[(-4.0, 4.0)], method="L-BFGS-B")
            theta[i] = res.x[0]

        # Re-standardise theta scale to prevent drift
        mu, sd = theta.mean(), theta.std() + 1e-8
        theta = (theta - mu) / sd
        b = (b - mu) / sd
        a = np.clip(a * sd, 0.15, 4.0)

    return theta, a, b


def estimate_ability_from_subset(
    y_sub: np.ndarray, a_sub: np.ndarray, b_sub: np.ndarray, l2_theta: float = 0.25
) -> float:
    """Estimate single model's ability theta from responses on anchor subset."""
    def nll(t_arr):
        t = t_arr[0]
        p = sigmoid(a_sub * (t - b_sub))
        loss = -np.sum(y_sub * np.log(p + 1e-12) + (1.0 - y_sub) * np.log(1.0 - p + 1e-12))
        return loss + 0.5 * l2_theta * (t ** 2)

    res = minimize(nll, x0=np.array([0.0]), bounds=[(-4.0, 4.0)], method="L-BFGS-B")
    return float(res.x[0])


def select_irt_anchors(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """Stratified difficulty quantiles selecting highest-discrimination items."""
    order = np.argsort(b)
    bins = np.array_split(order, k)
    chosen = []
    for bn in bins:
        # Pick highest discrimination item in each difficulty stratum
        best = bn[int(np.argmax(a[bn]))]
        chosen.append(int(best))
    return np.array(chosen, dtype=int)


def run_irt_compression_experiment(seeds: List[int], n_items: int = 400, k_anchor: int = 40) -> Dict:
    """Evaluate 10% benchmark compression (K=40 of 400) via IRT anchors vs random."""
    rand_maes, irt_maes = [], []
    rand_rhos, irt_rhos = [], []
    sat_info_ratios = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        n_train_models = 35
        n_test_models = 20
        n_total = n_train_models + n_test_models

        theta_true = rng.normal(0.0, 1.15, size=n_total)
        # Item difficulties spanning easy/saturated (-2.8) to frontier (+2.5)
        b_true = rng.uniform(-2.8, 2.5, size=n_items)
        a_true = rng.uniform(0.35, 2.4, size=n_items)

        P = sigmoid(a_true[None, :] * (theta_true[:, None] - b_true[None, :]))
        Y = (rng.random(P.shape) < P).astype(np.float64)

        Y_train, Y_test = Y[:n_train_models], Y[n_train_models:]
        true_scores_test = Y_test.mean(axis=1)

        # Fit 2PL IRT on historical benchmark models
        _, a_hat, b_hat = fit_2pl_irt(Y_train, n_iters=8)

        # Benchmark saturation demonstration: compare Fisher info at frontier theta=+2.0
        easy_mask = b_hat < -1.5
        frontier_mask = (b_hat >= 1.0) & (b_hat <= 2.5)
        info_frontier = irt_fisher_info(np.array([2.0]), a_hat, b_hat)[0]
        sat_ratio = float(info_frontier[easy_mask].mean() / (info_frontier[frontier_mask].mean() + 1e-12))
        sat_info_ratios.append(sat_ratio)

        # Compare K=40 random subset vs K=40 IRT-anchor predicted full score
        rand_idx = rng.choice(n_items, size=k_anchor, replace=False)
        anchor_idx = select_irt_anchors(a_hat, b_hat, k_anchor)

        pred_rand = Y_test[:, rand_idx].mean(axis=1)
        pred_irt = np.zeros(n_test_models)
        for i in range(n_test_models):
            th_i = estimate_ability_from_subset(Y_test[i, anchor_idx], a_hat[anchor_idx], b_hat[anchor_idx])
            pred_irt[i] = float(sigmoid(a_hat * (th_i - b_hat)).mean())

        rand_maes.append(float(np.mean(np.abs(pred_rand - true_scores_test))))
        irt_maes.append(float(np.mean(np.abs(pred_irt - true_scores_test))))
        rand_rhos.append(float(spearmanr(pred_rand, true_scores_test).statistic))
        irt_rhos.append(float(spearmanr(pred_irt, true_scores_test).statistic))

    return {
        "n_items": n_items,
        "k_anchor": k_anchor,
        "random_mae_mean": float(np.mean(rand_maes)),
        "random_mae_std": float(np.std(rand_maes)),
        "irt_mae_mean": float(np.mean(irt_maes)),
        "irt_mae_std": float(np.std(irt_maes)),
        "random_spearman_mean": float(np.mean(rand_rhos)),
        "irt_spearman_mean": float(np.mean(irt_rhos)),
        "saturated_to_frontier_info_ratio": float(np.mean(sat_info_ratios)),
    }


def exchangeability_contamination_test(
    canonical_shard_nll: np.ndarray,
    shuffled_shard_nll: np.ndarray,
) -> Dict[str, float]:
    """
    Oren et al. (ICLR 2024) sharded order-exchangeability test.
    Under H0 (uncontaminated), canonical order NLL == shuffled order NLL.
    Under H1 (contaminated on canonical file order), canonical NLL < shuffled NLL
    (i.e. delta = shuffled - canonical > 0).
    """
    deltas = shuffled_shard_nll - canonical_shard_nll
    stat, p_val = wilcoxon(deltas, alternative="greater")
    return {
        "mean_nll_advantage": float(np.mean(deltas)),
        "wilcoxon_stat": float(stat),
        "p_value": float(p_val),
        "detected_at_001": bool(p_val < 0.01),
    }


def run_contamination_and_perturbation_experiment(seeds: List[int]) -> Dict:
    """Verify exchangeability contamination test Type-I error, power & perturbation gap."""
    clean_fp_rates = []
    mild_detect_rates = []
    heavy_detect_rates = []
    perturb_summary = {"clean_model": [], "memorised_model": []}

    n_shards = 24
    n_trials = 200

    for seed in seeds:
        rng = np.random.default_rng(seed + 100)
        clean_fp, mild_tp, heavy_tp = 0, 0, 0
        for _ in range(n_trials):
            base = rng.normal(2.40, 0.15, size=n_shards)
            # Clean model: zero systematic advantage for canonical file order
            c_clean = base + rng.normal(0.0, 0.04, size=n_shards)
            s_clean = base + rng.normal(0.0, 0.04, size=n_shards)
            if exchangeability_contamination_test(c_clean, s_clean)["p_value"] < 0.01:
                clean_fp += 1

            # Mild contamination: 0.035 nat canonical order preference
            c_mild = base - 0.035 + rng.normal(0.0, 0.04, size=n_shards)
            s_mild = base + rng.normal(0.0, 0.04, size=n_shards)
            if exchangeability_contamination_test(c_mild, s_mild)["p_value"] < 0.01:
                mild_tp += 1

            # Heavy contamination: 0.12 nat canonical order preference
            c_heavy = base - 0.12 + rng.normal(0.0, 0.04, size=n_shards)
            s_heavy = base + rng.normal(0.0, 0.04, size=n_shards)
            if exchangeability_contamination_test(c_heavy, s_heavy)["p_value"] < 0.01:
                heavy_tp += 1

        clean_fp_rates.append(clean_fp / n_trials)
        mild_detect_rates.append(mild_tp / n_trials)
        heavy_detect_rates.append(heavy_tp / n_trials)

        # Isomorphic numeric perturbation audit (200 Kestrel arithmetic claims)
        n_q = 200
        # Clean generalising model: 78% static, 76.5% perturbed
        clean_static = float((rng.random(n_q) < 0.78).mean())
        clean_pert = float((rng.random(n_q) < 0.765).mean())
        perturb_summary["clean_model"].append((clean_static, clean_pert, clean_static - clean_pert))

        # Memorised / contaminated model: 91% static, 58% perturbed (-33 pp collapse)
        mem_static = float((rng.random(n_q) < 0.91).mean())
        mem_pert = float((rng.random(n_q) < 0.58).mean())
        perturb_summary["memorised_model"].append((mem_static, mem_pert, mem_static - mem_pert))

    return {
        "n_shards": n_shards,
        "alpha": 0.01,
        "clean_false_positive_rate": float(np.mean(clean_fp_rates)),
        "mild_contamination_detection_power": float(np.mean(mild_detect_rates)),
        "heavy_contamination_detection_power": float(np.mean(heavy_detect_rates)),
        "perturbation_audit": {
            k: {
                "static_acc": float(np.mean([x[0] for x in v])),
                "perturbed_acc": float(np.mean([x[1] for x in v])),
                "drop_pp": float(100.0 * np.mean([x[2] for x in v])),
            }
            for k, v in perturb_summary.items()
        },
    }


def main() -> None:
    seeds = [17, 29, 43]
    out = {
        "seeds": seeds,
        "irt_compression": run_irt_compression_experiment(seeds),
        "contamination_and_perturbation": run_contamination_and_perturbation_experiment(seeds),
    }
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "benchmark_irt_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
