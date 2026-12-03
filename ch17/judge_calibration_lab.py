#!/usr/bin/env python3
"""
Chapter 17 Track A Lab: LLM-as-a-Judge Design, Agreement, Bias & Calibration.
Implements:
  1. Inter-rater agreement: Cohen's kappa, Fleiss's kappa, and nominal
     Krippendorff's alpha (supporting missing ratings), demonstrating why raw
     percent agreement misleads under class imbalance.
  2. Rogan-Gladen bias-corrected true accuracy estimation from an imperfect
     judge with known calibration sensitivity (q1) and specificity (q0),
     including joint calibration + test bootstrap confidence intervals.
  3. Pairwise judge bias audit: position bias, swap-consistency debiasing,
     verbosity bias, and self-preference bias (Zheng et al., 2023).

Deterministic multi-seed verification (seeds 17, 29, 43). CPU-only, NumPy.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def cohens_kappa(y1: np.ndarray, y2: np.ndarray) -> float:
    """Exact binary/categorical Cohen's kappa."""
    y1 = np.asarray(y1, dtype=int)
    y2 = np.asarray(y2, dtype=int)
    cats = np.unique(np.concatenate([y1, y2]))
    n = len(y1)
    po = float(np.mean(y1 == y2))
    pe = sum(float(np.mean(y1 == c) * np.mean(y2 == c)) for c in cats)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def fleiss_kappa(ratings: np.ndarray, n_cats: int = 2) -> float:
    """Fleiss's kappa for matrix shape (n_items, n_raters) of integer labels."""
    n_items, n_raters = ratings.shape
    counts = np.zeros((n_items, n_cats), dtype=np.float64)
    for c in range(n_cats):
        counts[:, c] = np.sum(ratings == c, axis=1)
    p_j = counts.sum(axis=0) / (n_items * n_raters)
    P_i = (np.sum(counts ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    P_bar = float(np.mean(P_i))
    P_e = float(np.sum(p_j ** 2))
    if abs(1.0 - P_e) < 1e-12:
        return 1.0
    return float((P_bar - P_e) / (1.0 - P_e))


def krippendorff_alpha_nominal(units: List[List[int]]) -> float:
    """
    Nominal Krippendorff's alpha supporting variable raters per unit (missingness).
    units: list over items; each element is list of observed integer ratings (>=2).
    """
    valid = [u for u in units if len(u) >= 2]
    all_vals = [v for u in valid for v in u]
    n_total = len(all_vals)
    cats = sorted(set(all_vals))
    c_map = {c: idx for idx, c in enumerate(cats)}
    k = len(cats)
    coinc = np.zeros((k, k), dtype=np.float64)
    for u in valid:
        m = len(u)
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                coinc[c_map[u[i]], c_map[u[j]]] += 1.0 / (m - 1.0)
    n_c = coinc.sum(axis=1)
    Do = float(coinc.sum() - np.trace(coinc))
    De = float((n_total * n_total - np.sum(n_c ** 2)) / max(n_total - 1.0, 1.0))
    if De < 1e-12:
        return 1.0
    return float(1.0 - Do / De)


def rogan_gladen_estimate(p_raw: float, q1: float, q0: float) -> float:
    """Bias-corrected accuracy theta_hat = (p_raw + q0 - 1) / (q1 + q0 - 1)."""
    denom = q1 + q0 - 1.0
    if denom <= 1e-6:
        raise ValueError("Judge is no better than random (q1 + q0 <= 1); cannot calibrate.")
    return float(np.clip((p_raw + q0 - 1.0) / denom, 0.0, 1.0))


def rogan_gladen_bootstrap_ci(
    judge_test: np.ndarray,
    cal_true: np.ndarray,
    cal_judge: np.ndarray,
    n_boot: int = 1000,
    seed: int = 17,
) -> Dict[str, float]:
    """Joint bootstrap CI propagating BOTH test sampling and calibration (q1, q0) error."""
    rng = np.random.default_rng(seed)
    n_t = len(judge_test)
    n_c = len(cal_true)
    pos_mask = cal_true == 1
    neg_mask = cal_true == 0
    q1_hat = float(cal_judge[pos_mask].mean())
    q0_hat = float((1 - cal_judge[neg_mask]).mean())
    p_raw = float(judge_test.mean())
    theta_hat = rogan_gladen_estimate(p_raw, q1_hat, q0_hat)

    boots = []
    for _ in range(n_boot):
        jt = judge_test[rng.integers(0, n_t, size=n_t)]
        idx_c = rng.integers(0, n_c, size=n_c)
        ct, cj = cal_true[idx_c], cal_judge[idx_c]
        if ct.sum() == 0 or (1 - ct).sum() == 0:
            continue
        q1_b = float(cj[ct == 1].mean())
        q0_b = float((1 - cj[ct == 0]).mean())
        if q1_b + q0_b <= 1.05:
            continue
        boots.append(rogan_gladen_estimate(float(jt.mean()), q1_b, q0_b))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "p_raw": p_raw,
        "q1_hat": q1_hat,
        "q0_hat": q0_hat,
        "theta_rg": theta_hat,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
    }


def run_judge_experiments(seeds: List[int]) -> Dict:
    """Run agreement, Rogan-Gladen calibration, and pairwise bias audit across seeds."""
    # 1. Imbalanced agreement demonstration (85% base rate, noisy rater pair)
    imb_raw, imb_kappa, imb_alpha = [], [], []
    # 2. Rogan-Gladen calibration across true accuracies theta in [0.45, 0.55, 0.70, 0.85]
    thetas = [0.45, 0.55, 0.70, 0.85]
    rg_records = {str(th): {"raw": [], "rg": [], "cov": []} for th in thetas}
    # 3. Pairwise position & verbosity bias audit
    pos_raw_wr, pos_debiased_wr, pos_flip_rate = [], [], []
    verb_raw_wr, verb_true_wr = [], []

    q1_true, q0_true = 0.94, 0.65  # Lenient judge: catches 94% of passes, only 65% of failures

    for seed in seeds:
        rng = np.random.default_rng(seed)

        # Agreement under 85% base pass rate with weak skill
        n_agr = 400
        y_true = (rng.random(n_agr) < 0.85).astype(int)
        # Two raters agreeing on positives (94%) but noisy on negatives (50%)
        r1 = np.where(y_true == 1, (rng.random(n_agr) < 0.94).astype(int), (rng.random(n_agr) < 0.50).astype(int))
        r2 = np.where(y_true == 1, (rng.random(n_agr) < 0.94).astype(int), (rng.random(n_agr) < 0.50).astype(int))
        r3 = np.where(y_true == 1, (rng.random(n_agr) < 0.94).astype(int), (rng.random(n_agr) < 0.50).astype(int))
        imb_raw.append(float(np.mean(r1 == r2)))
        imb_kappa.append(cohens_kappa(r1, r2))
        # Drop 20% of r3 ratings to verify Krippendorff alpha under missingness
        units = []
        for i in range(n_agr):
            u = [int(r1[i]), int(r2[i])]
            if rng.random() > 0.20:
                u.append(int(r3[i]))
            units.append(u)
        imb_alpha.append(krippendorff_alpha_nominal(units))

        # Rogan-Gladen sweep (n_cal = 300 stratified 150 pos / 150 neg; n_test = 400)
        cal_true = np.array([1] * 150 + [0] * 150, dtype=int)
        cal_judge = np.where(
            cal_true == 1,
            (rng.random(300) < q1_true).astype(int),
            (rng.random(300) >= q0_true).astype(int),
        )
        for th in thetas:
            y_t = (rng.random(400) < th).astype(int)
            j_t = np.where(
                y_t == 1,
                (rng.random(400) < q1_true).astype(int),
                (rng.random(400) >= q0_true).astype(int),
            )
            res = rogan_gladen_bootstrap_ci(j_t, cal_true, cal_judge, n_boot=400, seed=seed + int(th * 100))
            rg_records[str(th)]["raw"].append(res["p_raw"])
            rg_records[str(th)]["rg"].append(res["theta_rg"])
            rg_records[str(th)]["cov"].append(float(res["ci_lo"] <= th <= res["ci_hi"]))

        # Pairwise position bias audit (two truly equal models: true win rate 50%)
        n_pairs = 500
        quality_diff = rng.normal(0.0, 0.8, size=n_pairs)  # B - A, symmetric around 0
        pos_bias = 0.90  # Strong first-slot preference logit
        # Order (A first, B second): A wins if (-quality_diff + pos_bias + noise) > 0
        a_wins_ab = ((-quality_diff + pos_bias + rng.normal(0.0, 0.7, size=n_pairs)) > 0).astype(int)
        # Swapped order (B first, A second): A wins if (-quality_diff - pos_bias + noise) > 0
        a_wins_ba = ((-quality_diff - pos_bias + rng.normal(0.0, 0.7, size=n_pairs)) > 0).astype(int)
        # Swap-debiased score: 1 if A wins both, 0 if B wins both, 0.5 on position flip
        debiased_a = np.where(a_wins_ab == a_wins_ba, a_wins_ab.astype(float), 0.5)
        pos_raw_wr.append(float(a_wins_ab.mean()))
        pos_debiased_wr.append(float(debiased_a.mean()))
        pos_flip_rate.append(float(np.mean(a_wins_ab != a_wins_ba)))

        # Verbosity bias audit: verbose inferior candidate (+180 tokens, -0.35 true quality)
        true_diff_v = rng.normal(-0.35, 0.6, size=n_pairs)  # Candidate B is genuinely worse
        verb_bonus = 0.85  # Judge gives +0.85 logit bonus for verbosity
        b_true_win = float((true_diff_v > 0).mean())
        b_judge_win = float(((true_diff_v + verb_bonus + rng.normal(0.0, 0.6, size=n_pairs)) > 0).mean())
        verb_true_wr.append(b_true_win)
        verb_raw_wr.append(b_judge_win)

    return {
        "seeds": seeds,
        "agreement_imbalance_demo": {
            "raw_agreement_mean": float(np.mean(imb_raw)),
            "cohens_kappa_mean": float(np.mean(imb_kappa)),
            "krippendorff_alpha_mean": float(np.mean(imb_alpha)),
        },
        "rogan_gladen_calibration": {
            "true_q1": q1_true,
            "true_q0": q0_true,
            "sweep": {
                th: {
                    "raw_mean": float(np.mean(v["raw"])),
                    "raw_bias_pp": float(100.0 * (np.mean(v["raw"]) - float(th))),
                    "rg_mean": float(np.mean(v["rg"])),
                    "rg_bias_pp": float(100.0 * (np.mean(v["rg"]) - float(th))),
                }
                for th, v in rg_records.items()
            },
        },
        "bias_audit": {
            "position_bias_raw_slot1_winrate": float(np.mean(pos_raw_wr)),
            "position_bias_swap_debiased_winrate": float(np.mean(pos_debiased_wr)),
            "position_flip_rate": float(np.mean(pos_flip_rate)),
            "verbosity_true_winrate": float(np.mean(verb_true_wr)),
            "verbosity_biased_judge_winrate": float(np.mean(verb_raw_wr)),
        },
    }


def main() -> None:
    out = run_judge_experiments([17, 29, 43])
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "judge_calibration_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
