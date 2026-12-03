"""Track A first-principles CPU laboratory for Chapter 12, Section 12.1:
Outcome Reward Models (ORMs), Process Reward Models (PRMs), Math-Shepherd MC step
estimation, and Test-Time Reranking (Self-Consistency vs ORM vs PRM Best-of-N).

Synthetic multi-step Kestrel claims-adjudication reasoning trajectories (4 steps).
Evidence classification: Track A executed CPU numerical experiment (not a pretrained LLM).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

NUM_STEPS = 4


def sigmoid(x: np.ndarray) -> np.ndarray:
    return expit(x)


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> np.ndarray:
    """Convex L2-regularised logistic regression for step or outcome verifier heads."""
    d = X.shape[1]

    def obj_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = X @ w
        p = expit(z)
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * np.dot(w, w))
        grad = (X.T @ (p - y)) / len(y) + l2 * w
        return loss, grad

    res = minimize(obj_and_grad, np.zeros(d, dtype=np.float64), jac=True, method="BFGS")
    return res.x


def simulate_reasoning_dataset(
    rng: np.random.Generator,
    n_problems: int,
    n_candidates: int,
    dim: int = 6,
) -> Dict[str, np.ndarray]:
    """Generate synthetic 4-step reasoning candidates with step correctness, false-positive
    cancelling errors, and correlated surface-polish distractors.

    Feature semantics (per step, d=6):
      f[0..2]: genuine logical-step validity signals
      f[3]:    surface fluency / verbosity distractor (uncorrelated with truth)
      f[4]:    step index indicator (normalized)
      f[5]:    constant bias 1.0
    """
    true_step_w = np.array([1.8, -1.4, 1.2, 0.0, 0.0, 0.25], dtype=np.float64)
    # Shapes: [P, N, S, D]
    X_steps = np.zeros((n_problems, n_candidates, NUM_STEPS, dim), dtype=np.float64)
    step_correct = np.zeros((n_problems, n_candidates, NUM_STEPS), dtype=np.float64)
    final_correct = np.zeros((n_problems, n_candidates), dtype=np.float64)
    answer_ids = np.zeros((n_problems, n_candidates), dtype=np.int64)

    for p in range(n_problems):
        # Problem difficulty offset
        diff = rng.normal(0.0, 0.6)
        for n in range(n_candidates):
            all_steps_ok = True
            for s in range(NUM_STEPS):
                feats = rng.normal(0.0, 1.0, size=dim)
                feats[4] = s / (NUM_STEPS - 1)
                feats[5] = 1.0
                logit = float(feats @ true_step_w) + diff
                prob_ok = float(expit(logit))
                ok = 1.0 if rng.random() < prob_ok else 0.0
                if not all_steps_ok:
                    # Once an earlier step errs, downstream steps stay corrupted with high prob
                    ok = 0.0
                X_steps[p, n, s] = feats
                step_correct[p, n, s] = ok
                if ok < 0.5:
                    all_steps_ok = False
            # Final answer correctness: 1 if all steps valid, plus 10% lucky false-positive rate
            # when an error occurs on step 2 or 3 (two errors cancel to right answer)
            if all_steps_ok:
                final_correct[p, n] = 1.0
                answer_ids[p, n] = 0  # canonical correct answer ID = 0
            else:
                if rng.random() < 0.10:
                    final_correct[p, n] = 1.0
                    answer_ids[p, n] = 0
                else:
                    final_correct[p, n] = 0.0
                    # Wrong answers spread across 4 plausible wrong buckets
                    answer_ids[p, n] = int(rng.integers(1, 5))
    return {
        "X_steps": X_steps,
        "step_correct": step_correct,
        "final_correct": final_correct,
        "answer_ids": answer_ids,
    }


def math_shepherd_mc_labels(
    step_correct: np.ndarray,
    rng: np.random.Generator,
    k_rollouts: int = 8,
    completion_success_if_valid: float = 0.72,
    lucky_rate_if_invalid: float = 0.10,
) -> np.ndarray:
    """Simulate Math-Shepherd Monte Carlo continuation estimation of step value v_t in [0, 1].

    From each intermediate prefix step s, sample k_rollouts independent continuations to the
    final answer and record the empirical fraction that reach the verified gold answer.
    """
    probs = np.where(step_correct > 0.5, completion_success_if_valid, lucky_rate_if_invalid)
    successes = rng.binomial(k_rollouts, probs)
    return successes.astype(np.float64) / float(k_rollouts)


def aggregate_prm_scores(step_probs: np.ndarray, mode: str = "prod") -> np.ndarray:
    """Aggregate per-step PRM probabilities [P, N, S] into trajectory score [P, N]."""
    if mode == "prod":
        return np.prod(step_probs, axis=-1)
    if mode == "min":
        return np.min(step_probs, axis=-1)
    if mode == "last":
        return step_probs[..., -1]
    raise ValueError(f"Unknown PRM aggregation mode: {mode}")


def evaluate_rerankers(
    test_data: Dict[str, np.ndarray],
    orm_w: np.ndarray,
    prm_gold_w: np.ndarray,
    prm_mc_w: np.ndarray,
    budgets: Tuple[int, ...] = (1, 2, 4, 8, 16),
) -> Dict[str, Dict[int, Dict[str, float]]]:
    """Compare Pass@1/Best-of-N across Majority Vote, ORM, PRM-Gold (prod & min),
    PRM-MathShepherd (prod), and PRM-Weighted Self-Consistency."""
    X = test_data["X_steps"]  # [P, N, S, D]
    ans = test_data["answer_ids"]  # [P, N]
    true_all_ok = (np.min(test_data["step_correct"], axis=-1) > 0.5).astype(np.float64)
    true_final = test_data["final_correct"]

    # ORM pools mean step features across the trajectory
    X_orm = X.mean(axis=2)  # [P, N, D]
    orm_scores = expit(X_orm @ orm_w)  # [P, N]

    prm_gold_step = expit(X @ prm_gold_w)  # [P, N, S]
    prm_mc_step = expit(X @ prm_mc_w)  # [P, N, S]

    scorers = {
        "orm_bon": orm_scores,
        "prm_gold_prod": aggregate_prm_scores(prm_gold_step, "prod"),
        "prm_gold_min": aggregate_prm_scores(prm_gold_step, "min"),
        "prm_mc_prod": aggregate_prm_scores(prm_mc_step, "prod"),
    }

    P = X.shape[0]
    out: Dict[str, Dict[int, Dict[str, float]]] = {
        k: {} for k in ("majority_vote", "orm_bon", "prm_gold_prod", "prm_gold_min", "prm_mc_prod", "prm_weighted_vote")
    }

    for N in budgets:
        # 1. Self-consistency majority vote
        mv_final, mv_sound = [], []
        for p in range(P):
            vals, counts = np.unique(ans[p, :N], return_counts=True)
            chosen_ans = vals[np.argmax(counts)]
            mv_final.append(1.0 if chosen_ans == 0 else 0.0)
            # Reasoning soundness among candidates supporting chosen_ans
            idxs = np.where(ans[p, :N] == chosen_ans)[0]
            mv_sound.append(float(np.mean(true_all_ok[p, idxs])))
        out["majority_vote"][N] = {
            "final_acc": float(np.mean(mv_final)),
            "sound_trace_acc": float(np.mean(mv_sound)),
        }

        # 2. Scorer Best-of-N
        for name, sc in scorers.items():
            best_idx = np.argmax(sc[:, :N], axis=1)
            f_acc = float(np.mean(true_final[np.arange(P), best_idx]))
            s_acc = float(np.mean(true_all_ok[np.arange(P), best_idx]))
            out[name][N] = {"final_acc": f_acc, "sound_trace_acc": s_acc}

        # 3. PRM-weighted self-consistency (sum PRM-gold-prod weights per answer bucket)
        pw_final, pw_sound = [], []
        w_mat = scorers["prm_gold_prod"]
        for p in range(P):
            buckets: Dict[int, float] = {}
            for i in range(N):
                a = int(ans[p, i])
                buckets[a] = buckets.get(a, 0.0) + float(w_mat[p, i])
            chosen_ans = max(buckets.items(), key=lambda kv: kv[1])[0]
            pw_final.append(1.0 if chosen_ans == 0 else 0.0)
            idxs = np.where(ans[p, :N] == chosen_ans)[0]
            best_local = idxs[int(np.argmax(w_mat[p, idxs]))]
            pw_sound.append(float(true_all_ok[p, best_local]))
        out["prm_weighted_vote"][N] = {
            "final_acc": float(np.mean(pw_final)),
            "sound_trace_acc": float(np.mean(pw_sound)),
        }
    return out


def run_experiment(seeds: Tuple[int, ...] = (17, 29, 43)) -> Dict[str, object]:
    budgets = (1, 2, 4, 8, 16)
    per_seed = []
    for s in seeds:
        rng = np.random.default_rng(s)
        train = simulate_reasoning_dataset(rng, n_problems=350, n_candidates=8)
        test = simulate_reasoning_dataset(rng, n_problems=400, n_candidates=16)

        # Fit ORM on trajectory-mean features -> final outcome
        X_orm_tr = train["X_steps"].mean(axis=2).reshape(-1, 6)
        y_orm_tr = train["final_correct"].reshape(-1)
        orm_w = fit_logistic_l2(X_orm_tr, y_orm_tr, l2=1e-2)

        # Fit PRM-Gold on step features -> exact step correctness
        X_prm_tr = train["X_steps"].reshape(-1, 6)
        y_prm_gold = train["step_correct"].reshape(-1)
        prm_gold_w = fit_logistic_l2(X_prm_tr, y_prm_gold, l2=1e-2)

        # Fit PRM-MathShepherd on MC-estimated soft labels (hard-thresholded >=0.5 or soft cross-entropy)
        mc_soft = math_shepherd_mc_labels(train["step_correct"], rng, k_rollouts=8).reshape(-1)
        prm_mc_w = fit_logistic_l2(X_prm_tr, mc_soft, l2=1e-2)

        res = evaluate_rerankers(test, orm_w, prm_gold_w, prm_mc_w, budgets=budgets)
        per_seed.append({"seed": s, "results": res})

    # Aggregate across seeds
    methods = list(per_seed[0]["results"].keys())
    summary: Dict[str, Dict[str, Dict[str, float]]] = {m: {} for m in methods}
    for m in methods:
        for N in budgets:
            f_vals = [r["results"][m][N]["final_acc"] for r in per_seed]
            s_vals = [r["results"][m][N]["sound_trace_acc"] for r in per_seed]
            summary[m][str(N)] = {
                "final_acc_mean": round(float(np.mean(f_vals)), 4),
                "final_acc_std": round(float(np.std(f_vals, ddof=0)), 4),
                "sound_trace_mean": round(float(np.mean(s_vals)), 4),
                "sound_trace_std": round(float(np.std(s_vals, ddof=0)), 4),
            }
    return {
        "evidence_type": "Executed Track A CPU PRM/ORM & test-time reranking laboratory",
        "seeds": list(seeds),
        "budgets": list(budgets),
        "summary": summary,
    }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_experiment()
    (out_dir / "prm_orm_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=== Track A PRM vs ORM vs Majority Vote (3 seeds, N=1 -> N=16) ===")
    for m, row in res["summary"].items():
        n1 = row["1"]
        n8 = row["8"]
        n16 = row["16"]
        print(
            f"{m:18s} | N=1 final={n1['final_acc_mean']:.4f} sound={n1['sound_trace_mean']:.4f} | "
            f"N=8 final={n8['final_acc_mean']:.4f} sound={n8['sound_trace_mean']:.4f} | "
            f"N=16 final={n16['final_acc_mean']:.4f} sound={n16['sound_trace_mean']:.4f}"
        )
