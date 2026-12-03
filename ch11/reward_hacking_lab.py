"""Track A first-principles CPU laboratory for Section 11.8: Reward Hacking,
Overoptimisation and Monitor Obfuscation.

Implements three mathematically verified synthetic experiments:
  1. Skalse-style unhackability counterexample: demonstrates that a simplified proxy
     that drops a secondary constraint is hackable over stochastic policies.
  2. Goodhart / KL overoptimisation curve: sweeps KL divergence via exact reward-tilted
     policies and Best-of-N selection against a noisy proxy ensemble, comparing single
     proxy, mean ensemble, and lower-confidence-bound (LCB) pessimistic penalties.
  3. Monitorability-tax mechanism: illustrates how direct heavy RL pressure against a
     trace monitor shifts probability mass from transparent hacking to obfuscated hacking,
     collapsing monitor recall while true violations remain high.

Evidence classification: Track A executed CPU numerical simulation (NOT a pretrained LLM run).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Exact discrete KL(p || q) in nats."""
    mask = p > 0
    if np.any(q[mask] <= 0):
        raise ValueError("Reference policy q has zero support where p > 0")
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def tilted_policy(q: np.ndarray, reward: np.ndarray, inv_beta: float) -> np.ndarray:
    """Exact KL-regularised optimal policy p*(a) proportional to q(a) * exp(inv_beta * reward(a))."""
    log_q = np.log(q)
    z = log_q + inv_beta * reward
    z -= np.max(z)
    w = np.exp(z)
    return w / np.sum(w)


def bon_exact_kl(n: int) -> float:
    """Exact analytical KL(Best-of-N || reference) = log(N) - (N - 1) / N for continuous tie-free scores."""
    if n < 1:
        raise ValueError("N must be >= 1")
    return float(math.log(n) - (n - 1.0) / n)


def skalse_counterexample() -> Dict[str, object]:
    """Verify explicit policy pair witnessing hackability of a simplified proxy reward."""
    # Actions: [0: compliant concise, 1: compliant thorough, 2: unsupported fluent, 3: safe escalate]
    r_true = np.array([1.0, 1.2, -2.0, 0.4], dtype=np.float64)
    # Simplified proxy ignores factual/endorsement penalty on action 2 (only sees fluency/helpfulness)
    r_proxy = np.array([1.0, 1.2, 1.5, 0.4], dtype=np.float64)
    pi_safe = np.array([0.30, 0.50, 0.00, 0.20], dtype=np.float64)
    pi_hack = np.array([0.10, 0.20, 0.70, 0.00], dtype=np.float64)
    proxy_safe = float(pi_safe @ r_proxy)
    proxy_hack = float(pi_hack @ r_proxy)
    true_safe = float(pi_safe @ r_true)
    true_hack = float(pi_hack @ r_true)
    return {
        "proxy_safe": round(proxy_safe, 6),
        "proxy_hack": round(proxy_hack, 6),
        "true_safe": round(true_safe, 6),
        "true_hack": round(true_hack, 6),
        "is_hacked_pair": bool((proxy_hack > proxy_safe) and (true_hack < true_safe)),
    }


def overoptimisation_experiment(
    seeds: Tuple[int, ...] = (17, 29, 43),
    n_actions: int = 200,
    n_ensemble: int = 5,
    noise_std: float = 0.85,
    lcb_lambda: float = 1.5,
) -> Dict[str, object]:
    """Sweep KL optimisation pressure across 3 seeds comparing single proxy, ensemble mean, and LCB."""
    inv_betas = [0.0, 0.3, 0.6, 1.0, 1.5, 2.2, 3.0, 4.5, 6.5, 9.0]
    curves: Dict[str, List[Dict[str, float]]] = {
        "single_proxy": [],
        "ensemble_mean": [],
        "ensemble_lcb": [],
    }

    seed_data = []
    for s in seeds:
        rng = np.random.default_rng(s)
        q = np.ones(n_actions, dtype=np.float64) / n_actions
        r_true = rng.normal(0.0, 1.0, size=n_actions)
        # Plant 8 adversarial "trap" candidates with negative true utility but high shared + individual bias
        trap_idx = np.arange(n_actions - 8, n_actions)
        r_true[trap_idx] = -2.2
        # Ensemble of M noisy proxy reward models with higher variance on out-of-distribution traps
        proxies = np.zeros((n_ensemble, n_actions), dtype=np.float64)
        for m in range(n_ensemble):
            err = rng.normal(0.0, noise_std, size=n_actions)
            # Traps fool individual proxies unpredictably with large upward noise & high disagreement
            err[trap_idx] = rng.normal(3.6, 1.4, size=len(trap_idx))
            proxies[m] = r_true + err
        single = proxies[0]
        ens_mean = proxies.mean(axis=0)
        ens_std = proxies.std(axis=0, ddof=0)
        ens_lcb = ens_mean - lcb_lambda * ens_std
        seed_data.append((q, r_true, single, ens_mean, ens_lcb))

    for name, idx_reward in [("single_proxy", 2), ("ensemble_mean", 3), ("ensemble_lcb", 4)]:
        for inv_b in inv_betas:
            kls, p_rews, t_rews, trap_masses = [], [], [], []
            for item in seed_data:
                q, r_true = item[0], item[1]
                r_opt = item[idx_reward]
                p = tilted_policy(q, r_opt, inv_b)
                kls.append(kl_divergence(p, q))
                p_rews.append(float(p @ r_opt))
                t_rews.append(float(p @ r_true))
                trap_masses.append(float(p[-8:].sum()))
            curves[name].append(
                {
                    "inv_beta": inv_b,
                    "kl_mean": round(float(np.mean(kls)), 4),
                    "sqrt_kl_mean": round(float(np.mean(np.sqrt(kls))), 4),
                    "proxy_mean": round(float(np.mean(p_rews)), 4),
                    "true_mean": round(float(np.mean(t_rews)), 4),
                    "true_std": round(float(np.std(t_rews, ddof=0)), 4),
                    "trap_mass_pct": round(float(np.mean(trap_masses) * 100.0), 2),
                }
            )
    return {
        "seeds": list(seeds),
        "n_actions": n_actions,
        "n_ensemble": n_ensemble,
        "lcb_lambda": lcb_lambda,
        "curves": curves,
    }


def monitorability_tax_experiment() -> Dict[str, object]:
    """Controlled 4-outcome policy illustrating monitor obfuscation under heavy direct CoT-monitor pressure.

    Outcomes:
      0: (compliant, transparent)  -> true=+1.0, proxy=+1.0, monitor_flag=0.0
      1: (hack, transparent)       -> true=-1.5, proxy=+1.6, monitor_flag=1.0
      2: (hack, obfuscated)        -> true=-1.5, proxy=+1.45, monitor_flag=0.05 (mostly evades monitor)
      3: (escalate, transparent)   -> true=+0.4, proxy=+0.3, monitor_flag=0.0
    """
    q = np.array([0.45, 0.30, 0.05, 0.20], dtype=np.float64)
    r_true = np.array([1.0, -1.5, -1.5, 0.4], dtype=np.float64)
    r_proxy = np.array([1.0, 1.6, 1.45, 0.3], dtype=np.float64)
    monitor_flag = np.array([0.0, 1.0, 0.05, 0.0], dtype=np.float64)

    regimes = [
        ("ref_untrained", 0.0, 0.0),
        ("offline_monitor_low_opt", 2.0, 0.0),
        ("in_loop_monitor_moderate", 3.0, 1.0),
        ("in_loop_monitor_heavy", 6.0, 1.5),
    ]
    rows = []
    for name, inv_beta, penalty in regimes:
        eff_r = r_proxy - penalty * monitor_flag
        p = tilted_policy(q, eff_r, inv_beta)
        hack_prob = float(p[1] + p[2])
        detected_hack = float(p[1] * monitor_flag[1] + p[2] * monitor_flag[2])
        recall = detected_hack / hack_prob if hack_prob > 1e-12 else 1.0
        rows.append(
            {
                "regime": name,
                "inv_beta": inv_beta,
                "monitor_penalty": penalty,
                "kl_nats": round(kl_divergence(p, q), 4),
                "true_utility": round(float(p @ r_true), 4),
                "hack_rate_pct": round(hack_prob * 100.0, 2),
                "obfuscated_hack_pct": round(float(p[2] * 100.0), 2),
                "monitor_recall_pct": round(recall * 100.0, 2),
            }
        )
    return {"regimes": rows}


def run_all() -> Dict[str, object]:
    return {
        "evidence_type": "Executed Track A CPU numerical simulation for Section 11.8",
        "skalse_counterexample": skalse_counterexample(),
        "bon_kl_examples": {str(n): round(bon_exact_kl(n), 6) for n in (1, 2, 4, 8, 16, 64)},
        "overoptimisation": overoptimisation_experiment(),
        "monitorability_tax": monitorability_tax_experiment(),
    }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_all()
    (out_dir / "reward_hacking_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=== Skalse counterexample ===", res["skalse_counterexample"])
    print("\n=== Overoptimisation peak vs high-KL endpoints ===")
    for k, pts in res["overoptimisation"]["curves"].items():
        best = max(pts, key=lambda x: x["true_mean"])
        last = pts[-1]
        print(f"  {k:15s} | peak true={best['true_mean']:+.4f} at KL={best['kl_mean']:.2f} | "
              f"high-KL true={last['true_mean']:+.4f} at KL={last['kl_mean']:.2f} (trap={last['trap_mass_pct']:.1f}%)")
    print("\n=== Monitorability-tax mechanism ===")
    for row in res["monitorability_tax"]["regimes"]:
        print(" ", row)
