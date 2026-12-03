"""Track A first-principles CPU laboratory for Chapter 12, Sections 12.2–12.4:
Test-Time Compute Scaling, Verifier-Guided Beam Search, Compute-Optimal Difficulty Allocation,
and Sequential Budget Forcing (s1-style) with Cost-per-Successful-Task Analysis.

Evidence classification: Track A executed CPU numerical experiment (not a pretrained LLM).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def simulate_best_of_n(
    rng: np.random.Generator,
    n_problems: int,
    step_p: float,
    n_steps: int,
    budget_n: int,
    verifier_auc_noise: float = 0.25,
) -> Tuple[float, float]:
    """Simulate Best-of-N sampling with imperfect verifier scoring.

    Returns (accuracy, mean_step_evaluations_per_problem).
    """
    # Each candidate succeeds on all n_steps with probability step_p^n_steps
    traj_ok = (rng.random((n_problems, budget_n, n_steps)) < step_p).all(axis=-1)
    # Verifier scores: valid trajectories have mean 1.0, invalid have mean 0.0, plus Gaussian noise
    scores = traj_ok.astype(np.float64) + rng.normal(0.0, verifier_auc_noise, size=(n_problems, budget_n))
    chosen = np.argmax(scores, axis=1)
    acc = float(np.mean(traj_ok[np.arange(n_problems), chosen]))
    cost_steps = float(budget_n * n_steps)
    return acc, cost_steps


def simulate_beam_search(
    rng: np.random.Generator,
    n_problems: int,
    step_p: float,
    n_steps: int,
    beam_width: int,
    branch_factor: int,
    step_verifier_noise: float = 0.28,
) -> Tuple[float, float]:
    """Simulate PRM-guided step-level beam search with matched step-evaluation accounting.

    At step 0, expand beam_width * branch_factor initial steps; at each subsequent step,
    expand each of the beam_width surviving beams by branch_factor children and keep top beam_width.
    Total step expansions per problem = n_steps * beam_width * branch_factor.
    """
    successes = 0
    for _ in range(n_problems):
        # Track (all_steps_valid_so_far, cumulative_score) for active beams
        beams_valid = np.ones(beam_width, dtype=bool)
        beams_score = np.zeros(beam_width, dtype=np.float64)
        for s in range(n_steps):
            cand_valid = []
            cand_score = []
            for b in range(beam_width):
                for _ in range(branch_factor):
                    step_ok = bool(rng.random() < step_p) if beams_valid[b] else False
                    v_score = (1.0 if step_ok else 0.0) + float(rng.normal(0.0, step_verifier_noise))
                    cand_valid.append(step_ok)
                    cand_score.append(beams_score[b] + v_score)
            cand_valid_arr = np.array(cand_valid, dtype=bool)
            cand_score_arr = np.array(cand_score, dtype=np.float64)
            top_idx = np.argsort(cand_score_arr)[-beam_width:]
            beams_valid = cand_valid_arr[top_idx]
            beams_score = cand_score_arr[top_idx]
        best = int(np.argmax(beams_score))
        if beams_valid[best]:
            successes += 1
    acc = successes / float(n_problems)
    cost_steps = float(n_steps * beam_width * branch_factor)
    return acc, cost_steps


def run_compute_optimal_experiment(seeds: Tuple[int, ...] = (17, 29, 43)) -> Dict[str, object]:
    """Compare uniform Best-of-N, uniform Beam Search, and difficulty-adaptive Compute-Optimal
    allocation at matched total step-evaluation budget (average 8x base cost = 32 step evals/problem)."""
    n_steps = 4
    # Three equal difficulty strata (200 problems each -> 600 per seed)
    strata = [
        ("easy", 0.90),    # base 4-step pass@1 = 0.656
        ("medium", 0.65),  # base 4-step pass@1 = 0.179
        ("hard", 0.42),    # base 4-step pass@1 = 0.031
    ]
    n_per_stratum = 200
    methods_runs: Dict[str, List[Dict[str, float]]] = {
        "greedy_N1": [],
        "uniform_BoN_N8": [],
        "uniform_Beam_B2_M4": [],
        "compute_optimal_adaptive": [],
    }

    for s in seeds:
        rng = np.random.default_rng(s)
        # 1. Greedy N=1 (cost = 4 steps)
        accs, costs = [], []
        for _, p in strata:
            a, c = simulate_best_of_n(rng, n_per_stratum, p, n_steps, budget_n=1)
            accs.append(a)
            costs.append(c)
        methods_runs["greedy_N1"].append({"acc": float(np.mean(accs)), "cost_steps": float(np.mean(costs))})

        # 2. Uniform Best-of-8 (cost = 32 steps across all strata)
        accs, costs = [], []
        for _, p in strata:
            a, c = simulate_best_of_n(rng, n_per_stratum, p, n_steps, budget_n=8)
            accs.append(a)
            costs.append(c)
        methods_runs["uniform_BoN_N8"].append({"acc": float(np.mean(accs)), "cost_steps": float(np.mean(costs))})

        # 3. Uniform Beam Search B=2, M=4 (cost = 4 * 2 * 4 = 32 steps across all strata)
        accs, costs = [], []
        for _, p in strata:
            a, c = simulate_beam_search(rng, n_per_stratum, p, n_steps, beam_width=2, branch_factor=4)
            accs.append(a)
            costs.append(c)
        methods_runs["uniform_Beam_B2_M4"].append({"acc": float(np.mean(accs)), "cost_steps": float(np.mean(costs))})

        # 4. Compute-Optimal Adaptive (matched mean cost = (8 + 32 + 56)/3 = 32 steps!):
        #    Easy: BoN N=2 (8 steps); Medium: Beam B=2, M=4 (32 steps); Hard: Beam B=2, M=7 (56 steps)
        a_e, c_e = simulate_best_of_n(rng, n_per_stratum, 0.90, n_steps, budget_n=2)
        a_m, c_m = simulate_beam_search(rng, n_per_stratum, 0.65, n_steps, beam_width=2, branch_factor=4)
        a_h, c_h = simulate_beam_search(rng, n_per_stratum, 0.42, n_steps, beam_width=2, branch_factor=7)
        methods_runs["compute_optimal_adaptive"].append(
            {
                "acc": float(np.mean([a_e, a_m, a_h])),
                "cost_steps": float(np.mean([c_e, c_m, c_h])),
                "easy_acc": a_e,
                "medium_acc": a_m,
                "hard_acc": a_h,
            }
        )

    summary = {}
    for m, rows in methods_runs.items():
        accs = [r["acc"] for r in rows]
        cost = float(np.mean([r["cost_steps"] for r in rows]))
        mean_acc = float(np.mean(accs))
        summary[m] = {
            "acc_mean": round(mean_acc, 4),
            "acc_std": round(float(np.std(accs, ddof=0)), 4),
            "mean_step_evals": round(cost, 2),
            "cost_per_success_steps": round(cost / max(mean_acc, 1e-9), 2),
        }

    # Sequential budget-forcing curve (s1-style: base 256 tokens + k * 256 'Wait' self-correction rounds)
    # Probability of recovering from wrong initial draft decays geometrically per revision round
    p_init = 0.42
    p_fix_base = 0.30
    p_reg = 0.03  # small risk of overwriting a right answer during forced extra thinking
    budget_forcing = []
    p_cur = p_init
    for k in range(5):
        tokens = 256 * (k + 1)
        budget_forcing.append(
            {
                "wait_extensions": k,
                "thinking_tokens": tokens,
                "accuracy": round(p_cur, 4),
                "tokens_per_success": round(tokens / p_cur, 1),
            }
        )
        p_fix_k = p_fix_base * (0.65 ** k)
        p_cur = p_cur * (1.0 - p_reg) + (1.0 - p_cur) * p_fix_k

    return {
        "evidence_type": "Executed Track A CPU test-time compute & budget-forcing simulation",
        "seeds": list(seeds),
        "matched_budget_comparison": summary,
        "budget_forcing_curve": budget_forcing,
    }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_compute_optimal_experiment()
    (out_dir / "test_time_compute_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=== Matched-Budget Test-Time Compute Comparison (3 seeds) ===")
    for m, s in res["matched_budget_comparison"].items():
        print(f"  {m:26s} | acc={s['acc_mean']:.4f} ± {s['acc_std']:.4f} | steps={s['mean_step_evals']:5.1f} | steps/success={s['cost_per_success_steps']:6.2f}")
    print("\n=== Sequential Budget Forcing (s1-style) ===")
    for row in res["budget_forcing_curve"]:
        print(" ", row)
