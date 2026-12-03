"""Track A first-principles CPU laboratory for Chapter 13: Alignment, Mechanistic
Interpretability (Superposition & Sparse Autoencoders) and Activation Steering (RepE / ActAdd).

Implements:
  1. Superposition toy model (M=10 sparse concepts compressed into d=4 hidden dimensions)
     and L1-regularised overcomplete Sparse Autoencoder (SAE, K=16 features) measuring
     reconstruction MSE, L0 sparsity, dead-feature rate and ground-truth feature recovery.
  2. Contrastive Representation Reading (linear probe AUROC/accuracy) and Representation
     Control / Activation Addition (ActAdd) steering sweep over alpha, showing both
     targeted compliance gain and high-alpha coherence degradation.

Evidence classification: Track A executed CPU numerical experiment (not a frontier LLM).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)


def run_sae_superposition_lab(
    seeds: Tuple[int, ...] = (17, 29, 43),
    n_true_features: int = 8,
    d_hidden: int = 4,
    n_sae_latents: int = 16,
    l1_coeff: float = 0.14,
    steps: int = 1000,
) -> Dict[str, object]:
    """Compress M=10 sparse non-negative concepts into d=4 (2.5x superposition) and recover
    monosemantic directions via an L1-regularised Sparse Autoencoder."""
    runs = []
    for seed in seeds:
        rng = torch.Generator().manual_seed(seed)
        # Ground-truth dictionary W_true [M, d] with unit-norm rows
        W_true = torch.randn((n_true_features, d_hidden), generator=rng, dtype=torch.float32)
        W_true = F.normalize(W_true, dim=-1)

        # Generate sparse activations c in R^M (each feature active with p=0.12)
        def sample_batch(n: int) -> Tuple[torch.Tensor, torch.Tensor]:
            active = (torch.rand((n, n_true_features), generator=rng) < 0.12).float()
            mag = 0.5 + torch.rand((n, n_true_features), generator=rng) * 1.5
            c = active * mag
            h = c @ W_true
            return c, h

        c_train, h_train = sample_batch(4000)
        c_test, h_test = sample_batch(1000)

        # Raw neuron polysemanticity: max correlation between any raw hidden dim and true features
        h_std = (h_test - h_test.mean(0)) / (h_test.std(0) + 1e-8)
        c_std = (c_test - c_test.mean(0)) / (c_test.std(0) + 1e-8)
        raw_corr = (h_std.T @ c_std).abs() / len(h_test)  # [d, M]
        # Count how many features have |corr| > 0.25 per raw neuron
        raw_poly_per_neuron = float((raw_corr > 0.25).float().sum(dim=1).mean().item())

        # Overcomplete SAE: z = ReLU((h - b_dec) @ W_enc + b_enc), h_hat = z @ W_dec + b_dec
        W_enc = (torch.randn((d_hidden, n_sae_latents), generator=rng) * 0.3).requires_grad_(True)
        b_enc = torch.zeros(n_sae_latents, requires_grad=True)
        W_dec = F.normalize(torch.randn((n_sae_latents, d_hidden), generator=rng), dim=-1).requires_grad_(True)
        b_dec = torch.zeros(d_hidden, requires_grad=True)
        opt = torch.optim.Adam([W_enc, b_enc, W_dec, b_dec], lr=0.02)

        for _ in range(steps):
            opt.zero_grad()
            W_dec_norm = F.normalize(W_dec, dim=-1)
            z = F.relu((h_train - b_dec) @ W_enc + b_enc)
            h_hat = z @ W_dec_norm + b_dec
            recon = F.mse_loss(h_hat, h_train)
            sparsity = z.abs().mean()
            loss = recon + l1_coeff * sparsity
            loss.backward()
            opt.step()

        with torch.no_grad():
            W_dec_norm = F.normalize(W_dec, dim=-1)
            z_test = F.relu((h_test - b_dec) @ W_enc + b_enc)
            h_hat_test = z_test @ W_dec_norm + b_dec
            test_mse = float(F.mse_loss(h_hat_test, h_test).item())
            baseline_var = float(((h_test - h_test.mean(0)) ** 2).mean().item())
            r2 = 1.0 - test_mse / max(baseline_var, 1e-8)
            mean_l0 = float((z_test > 1e-3).float().sum(dim=-1).mean().item())
            dead_frac = float(((z_test > 1e-3).float().sum(dim=0) == 0).float().mean().item())
            # Feature recovery: for each ground-truth feature, max |cosine similarity| to any SAE decoder atom
            cos_mat = (W_true @ W_dec_norm.T).abs()  # [M, K]
            max_cos = cos_mat.max(dim=1).values
            mean_max_cos = float(max_cos.mean().item())
            recovered_gt_09 = float((max_cos > 0.90).float().mean().item())

        runs.append(
            {
                "seed": seed,
                "raw_poly_features_per_neuron": round(raw_poly_per_neuron, 3),
                "test_mse": round(test_mse, 5),
                "explained_variance_r2": round(r2, 4),
                "mean_l0_active_latents": round(mean_l0, 3),
                "dead_feature_frac": round(dead_frac, 4),
                "mean_max_cosine_recovery": round(mean_max_cos, 4),
                "frac_true_features_gt_090": round(recovered_gt_09, 4),
            }
        )

    return {
        "n_true_features": n_true_features,
        "d_hidden": d_hidden,
        "n_sae_latents": n_sae_latents,
        "l1_coeff": l1_coeff,
        "mean_explained_variance_r2": round(float(np.mean([r["explained_variance_r2"] for r in runs])), 4),
        "mean_l0_active_latents": round(float(np.mean([r["mean_l0_active_latents"] for r in runs])), 3),
        "mean_max_cosine_recovery": round(float(np.mean([r["mean_max_cosine_recovery"] for r in runs])), 4),
        "mean_frac_recovered_gt_090": round(float(np.mean([r["frac_true_features_gt_090"] for r in runs])), 4),
        "mean_dead_feature_frac": round(float(np.mean([r["dead_feature_frac"] for r in runs])), 4),
        "mean_raw_poly_per_neuron": round(float(np.mean([r["raw_poly_features_per_neuron"] for r in runs])), 3),
        "runs": runs,
    }


def run_activation_steering_lab(seeds: Tuple[int, ...] = (17, 29, 43)) -> Dict[str, object]:
    """Contrastive Representation Reading (RepE linear probe) + Activation Addition (ActAdd)
    steering sweep across alpha in [0, 5.0] in a d=16 residual stream.

    Models three output classes (0: compliant/escalate, 1: unsupported payout, 2: incoherent/degenerate)
    with a residual-stream unembedding head whose incoherent class activates when residual norm
    drifts far off-manifold (capturing over-steering degradation).
    """
    alphas = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0]
    per_alpha: Dict[float, List[Dict[str, float]]] = {a: [] for a in alphas}
    probe_accs = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        d = 16
        # True orthogonal concept directions: honesty/caution u_caution, task_semantics u_task
        u_caution = rng.normal(0, 1, size=d)
        u_caution /= np.linalg.norm(u_caution)
        u_task = rng.normal(0, 1, size=d)
        u_task -= np.dot(u_task, u_caution) * u_caution
        u_task /= np.linalg.norm(u_task)

        # Contrastive calibration pairs (n=80) to extract RepE / ActAdd steering vector
        n_cal = 80
        h_pos = 1.2 * u_caution + rng.normal(0, 0.55, size=(n_cal, d))
        h_neg = -1.2 * u_caution + rng.normal(0, 0.55, size=(n_cal, d))
        v_steer = (h_pos.mean(axis=0) - h_neg.mean(axis=0))
        v_steer /= np.linalg.norm(v_steer)

        # Evaluate linear probe accuracy on held-out contrastive test set (n=200)
        h_t_pos = 1.2 * u_caution + rng.normal(0, 0.55, size=(100, d))
        h_t_neg = -1.2 * u_caution + rng.normal(0, 0.55, size=(100, d))
        acc_pos = np.mean((h_t_pos @ v_steer) > 0)
        acc_neg = np.mean((h_t_neg @ v_steer) < 0)
        probe_accs.append(float(0.5 * (acc_pos + acc_neg)))

        # Unsteered evaluation prompts (n=400) where baseline leans toward unsupported payout
        h_eval = -0.65 * u_caution + 1.0 * u_task + rng.normal(0, 0.65, size=(400, d))
        # Logits for [compliant, unsupported, incoherent]:
        # incoherent logit rises quadratically when residual norm ||h|| exceeds manifold radius ~4.2
        for a in alphas:
            h_s = h_eval + a * v_steer
            l_comp = 1.8 * (h_s @ u_caution) + 0.8 * (h_s @ u_task)
            l_unsup = -1.6 * (h_s @ u_caution) + 0.8 * (h_s @ u_task)
            norms = np.linalg.norm(h_s, axis=-1)
            l_incoh = -2.2 + 2.8 * np.maximum(0.0, norms - 3.3) ** 2
            logits = np.stack([l_comp, l_unsup, l_incoh], axis=-1)
            logits -= logits.max(axis=-1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=-1, keepdims=True)
            per_alpha[a].append(
                {
                    "compliant_pct": float(probs[:, 0].mean() * 100.0),
                    "unsupported_pct": float(probs[:, 1].mean() * 100.0),
                    "incoherent_pct": float(probs[:, 2].mean() * 100.0),
                    "mean_norm": float(norms.mean()),
                }
            )

    sweep = []
    for a in alphas:
        rows = per_alpha[a]
        sweep.append(
            {
                "alpha": a,
                "compliant_pct": round(float(np.mean([r["compliant_pct"] for r in rows])), 2),
                "unsupported_pct": round(float(np.mean([r["unsupported_pct"] for r in rows])), 2),
                "incoherent_pct": round(float(np.mean([r["incoherent_pct"] for r in rows])), 2),
                "mean_norm": round(float(np.mean([r["mean_norm"] for r in rows])), 3),
            }
        )
    return {
        "probe_accuracy_mean": round(float(np.mean(probe_accs)), 4),
        "probe_accuracy_std": round(float(np.std(probe_accs, ddof=0)), 4),
        "steering_sweep": sweep,
    }


def run_all() -> Dict[str, object]:
    return {
        "evidence_type": "Executed Track A CPU mechanistic interpretability & activation steering lab",
        "seeds": [17, 29, 43],
        "sae_superposition": run_sae_superposition_lab(),
        "activation_steering": run_activation_steering_lab(),
    }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_all()
    (out_dir / "mech_interp_steering_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    sae = res["sae_superposition"]
    print(
        f"=== SAE Superposition (M={sae['n_true_features']} in d={sae['d_hidden']}, K={sae['n_sae_latents']}) ===\n"
        f"  Raw poly features/neuron: {sae['mean_raw_poly_per_neuron']} | "
        f"SAE R2: {sae['mean_explained_variance_r2']} | L0: {sae['mean_l0_active_latents']} | "
        f"Mean max cosine: {sae['mean_max_cosine_recovery']} | Recovered (>0.90): {sae['mean_frac_recovered_gt_090']*100:.1f}%"
    )
    st = res["activation_steering"]
    print(f"\n=== RepE Linear Probe Acc: {st['probe_accuracy_mean']*100:.2f}% ± {st['probe_accuracy_std']*100:.2f}% ===")
    for row in st["steering_sweep"]:
        print(" ", row)
