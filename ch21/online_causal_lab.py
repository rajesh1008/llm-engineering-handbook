#!/usr/bin/env python3
"""
Chapter 21 Track A Lab: Online Evaluation, Causal Inference & Continuous Experimentation.
Implements:
  1. Sample Ratio Mismatch (SRM) chi-squared guardrail catching traffic-splitting
     bugs before any treatment metric is read.
  2. CUPED (Controlled-experiment Using Pre-Experiment Data; Deng et al., 2013):
     exact optimal covariate coefficient theta* = Cov(Y, X) / Var(X) demonstrating
     massive variance reduction and shorter A/B test durations.
  3. Always-valid Sequential Testing via mixture Sequential Probability Ratio Test
     (mSPRT; Johari et al., 2017): comparing naive daily peeking Type-I error
     inflation (~25%+) against mSPRT strict <= 5% anytime-valid false-positive control.
  4. Counterfactual Off-Policy Evaluation (OPE): Inverse Propensity Scoring (IPS),
     Self-Normalised IPS (SNIPS), and Doubly Robust (DR) estimators comparing
     bias and variance under logged bandit routing policies.

Deterministic multi-seed verification (seeds 17, 29, 43). CPU-only, NumPy/SciPy.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import chi2, norm


def srm_chi2_test(n_control: int, n_treat: int, expected_p: float = 0.5) -> Dict[str, float]:
    """Chi-squared goodness-of-fit test for Sample Ratio Mismatch (SRM)."""
    n_tot = n_control + n_treat
    e_c = n_tot * (1.0 - expected_p)
    e_t = n_tot * expected_p
    stat = ((n_control - e_c) ** 2) / e_c + ((n_treat - e_t) ** 2) / e_t
    p_val = float(1.0 - chi2.cdf(stat, df=1))
    return {"chi2_stat": float(stat), "p_value": p_val, "srm_alert": bool(p_val < 0.001)}


def cuped_adjust(y: np.ndarray, x_pre: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """
    Exact CUPED adjustment: Y_cuped = Y - theta * (X - mean(X)),
    where theta = Cov(Y, X) / Var(X). Returns (y_cuped, theta, var_reduction_pct).
    """
    x_c = x_pre - np.mean(x_pre)
    var_x = float(np.var(x_c, ddof=1))
    cov_yx = float(np.cov(y, x_c, ddof=1)[0, 1])
    theta = cov_yx / var_x if var_x > 1e-12 else 0.0
    y_cuped = y - theta * x_c
    vr = 100.0 * (1.0 - float(np.var(y_cuped, ddof=1)) / float(np.var(y, ddof=1)))
    return y_cuped, float(theta), float(vr)


def msprt_evalue(diff_mean: float, se2: float, tau2: float = 0.04) -> float:
    """
    Normal mixture SPRT (Johari et al., 2017) Bayes factor / e-value for H0: delta = 0
    under Gaussian prior N(0, tau2) on treatment effect:
      Lambda_n = sqrt(se2 / (se2 + tau2)) * exp(0.5 * tau2 * diff_mean^2 / (se2 * (se2 + tau2))).
    Reject H0 anytime Lambda_n >= 1 / alpha (exact anytime-valid Type-I <= alpha).
    """
    return float(
        math.sqrt(se2 / (se2 + tau2))
        * math.exp(min(50.0, 0.5 * tau2 * (diff_mean ** 2) / (se2 * (se2 + tau2))))
    )


def ope_estimators(
    rewards: np.ndarray,
    propensities: np.ndarray,
    target_probs: np.ndarray,
    reward_hat: np.ndarray,
    target_reward_hat: np.ndarray,
) -> Dict[str, float]:
    """Compute Direct Method (DM), IPS, SNIPS, and Doubly Robust (DR) policy value."""
    w = target_probs / np.clip(propensities, 1e-6, 1.0)
    dm = float(np.mean(target_reward_hat))
    ips = float(np.mean(w * rewards))
    snips = float(np.sum(w * rewards) / np.sum(w))
    dr = float(np.mean(target_reward_hat + w * (rewards - reward_hat)))
    return {"dm": dm, "ips": ips, "snips": snips, "dr": dr}


def run_online_causal_experiments(seeds: List[int]) -> Dict:
    # 1. CUPED variance reduction (rho = 0.78 between pre-experiment & experiment claim handling metric)
    cuped_vr_list, raw_se_list, cuped_se_list = [], [], []
    # 2. Naive peeking vs mSPRT always-valid Type-I error under H0 (20 daily peeks, n=50..1000 per arm)
    naive_fp_list, msprt_fp_list, msprt_power_list = [], [], []
    # 3. Off-policy counterfactual evaluation (DM biased vs IPS high-var vs DR unbiased low-var)
    ope_rmse = {"dm": [], "ips": [], "snips": [], "dr": []}

    for seed in seeds:
        rng = np.random.default_rng(seed)

        # CUPED experiment (n = 800 per arm, true lift = +0.06, pre-post correlation rho = 0.78)
        n_arm = 800
        x_pre = rng.normal(0.0, 1.0, size=2 * n_arm)
        treat = np.array([0] * n_arm + [1] * n_arm)
        noise = rng.normal(0.0, math.sqrt(1.0 - 0.78 ** 2), size=2 * n_arm)
        y = 0.78 * x_pre + noise + 0.06 * treat
        y_c, _, vr = cuped_adjust(y, x_pre)
        raw_se = math.sqrt(np.var(y[treat == 0], ddof=1) / n_arm + np.var(y[treat == 1], ddof=1) / n_arm)
        cuped_se = math.sqrt(np.var(y_c[treat == 0], ddof=1) / n_arm + np.var(y_c[treat == 1], ddof=1) / n_arm)
        cuped_vr_list.append(vr)
        raw_se_list.append(raw_se)
        cuped_se_list.append(cuped_se)

        # Sequential peeking vs mSPRT (400 experiments, 20 peeks of 50 users/arm each)
        n_exp = 400
        n_peeks = 20
        batch = 50
        alpha = 0.05
        naive_fp, msprt_fp, msprt_tp = 0, 0, 0
        for _ in range(n_exp):
            # H0: zero true lift
            c_s = rng.normal(0.0, 1.0, size=(n_peeks, batch))
            t_s = rng.normal(0.0, 1.0, size=(n_peeks, batch))
            hit_naive, hit_msprt = False, False
            c_sum, t_sum = 0.0, 0.0
            for p_idx in range(n_peeks):
                c_sum += float(c_s[p_idx].sum())
                t_sum += float(t_s[p_idx].sum())
                n_cur = (p_idx + 1) * batch
                diff = (t_sum - c_sum) / n_cur
                se2 = 2.0 / n_cur  # Known variance = 1 per arm
                z = abs(diff) / math.sqrt(se2)
                if z > norm.ppf(1.0 - alpha / 2.0):
                    hit_naive = True
                if msprt_evalue(diff, se2, tau2=0.04) >= (1.0 / alpha):
                    hit_msprt = True
            naive_fp += int(hit_naive)
            msprt_fp += int(hit_msprt)

            # H1: real lift delta = +0.20 (verify mSPRT retains high power)
            c_1 = rng.normal(0.0, 1.0, size=(n_peeks, batch))
            t_1 = rng.normal(0.20, 1.0, size=(n_peeks, batch))
            hit_tp = False
            c_sum, t_sum = 0.0, 0.0
            for p_idx in range(n_peeks):
                c_sum += float(c_1[p_idx].sum())
                t_sum += float(t_1[p_idx].sum())
                n_cur = (p_idx + 1) * batch
                diff = (t_sum - c_sum) / n_cur
                se2 = 2.0 / n_cur
                if msprt_evalue(diff, se2, tau2=0.04) >= (1.0 / alpha):
                    hit_tp = True
                    break
            msprt_tp += int(hit_tp)

        naive_fp_list.append(naive_fp / n_exp)
        msprt_fp_list.append(msprt_fp / n_exp)
        msprt_power_list.append(msprt_tp / n_exp)

        # Off-Policy Evaluation (200 trials of n=500 logged routing decisions, 2 actions: fast vs frontier)
        # True reward E[R | x, a]: fast model good on easy x<0, frontier good on complex x>0
        sq_err = {k: [] for k in ope_rmse}
        for _ in range(200):
            n_log = 500
            x = rng.normal(0.0, 1.0, size=n_log)
            r0_true = 1.0 / (1.0 + np.exp(1.2 * x))        # Action 0 (small model)
            r1_true = 1.0 / (1.0 + np.exp(-0.8 * x - 0.6)) # Action 1 (frontier model)
            # Target policy pi_e: route complex (x > 0) to action 1 with prob 0.90, else 0.10
            pi_e_1 = np.where(x > 0, 0.90, 0.10)
            true_val = float(np.mean((1.0 - pi_e_1) * r0_true + pi_e_1 * r1_true))

            # Logging policy pi_0: biased toward action 0 (prob 0.25 of action 1 when x>0, 0.20 when x<=0)
            pi_0_1 = np.where(x > 0, 0.25, 0.20)
            a = (rng.random(n_log) < pi_0_1).astype(int)
            prop = np.where(a == 1, pi_0_1, 1.0 - pi_0_1)
            targ = np.where(a == 1, pi_e_1, 1.0 - pi_e_1)
            p_r = np.where(a == 1, r1_true, r0_true)
            rew = (rng.random(n_log) < p_r).astype(np.float64)

            # Imperfect reward model (systematically biased by -0.08 on action 1)
            r0_hat = np.clip(r0_true + 0.02, 0.05, 0.95)
            r1_hat = np.clip(r1_true - 0.10, 0.05, 0.95)
            r_hat_obs = np.where(a == 1, r1_hat, r0_hat)
            r_hat_targ = (1.0 - pi_e_1) * r0_hat + pi_e_1 * r1_hat

            est = ope_estimators(rew, prop, targ, r_hat_obs, r_hat_targ)
            for k in sq_err:
                sq_err[k].append((est[k] - true_val) ** 2)

        for k in ope_rmse:
            ope_rmse[k].append(math.sqrt(float(np.mean(sq_err[k]))))

    srm_ok = srm_chi2_test(5012, 4988)
    srm_bad = srm_chi2_test(5240, 4760)

    return {
        "seeds": seeds,
        "srm_guardrail": {"healthy_split": srm_ok, "broken_split": srm_bad},
        "cuped": {
            "variance_reduction_pct": float(np.mean(cuped_vr_list)),
            "raw_se": float(np.mean(raw_se_list)),
            "cuped_se": float(np.mean(cuped_se_list)),
            "equivalent_sample_saving_pct": float(np.mean(cuped_vr_list)),
        },
        "sequential_testing": {
            "alpha": 0.05,
            "n_peeks": 20,
            "naive_peeking_fp_rate": float(np.mean(naive_fp_list)),
            "msprt_always_valid_fp_rate": float(np.mean(msprt_fp_list)),
            "msprt_power_at_020": float(np.mean(msprt_power_list)),
        },
        "counterfactual_ope_rmse": {k: float(np.mean(v)) for k, v in ope_rmse.items()},
    }


def main() -> None:
    out = run_online_causal_experiments([17, 29, 43])
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "online_causal_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
