"""Track A first-principles GRPO CPU laboratory.

Pedagogical autoregressive token-sequence policy over Kestrel synthetic claim prompts.
Measures group-relative advantages, clipped token ratios, Schulman k3 KL regularisation,
loss-normalisation variants (GRPO sequence-mean, DAPO token-mean, Dr. GRPO constant),
off-policy staleness, reward hacking under a length-biased proxy, and distributed reduction
equivalence.

This module is a controlled CPU reference laboratory (Track A), NOT a pretrained LLM run.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
DTYPE = torch.float64

# Small discrete token vocabulary for Kestrel synthetic claim responses:
# 0: PAD, 1: EOS, 2: CITE_CLAUSE, 3: COMPUTE_PAYOUT, 4: FILLER_VERBOSE,
# 5: UNSUPPORTED_CLAIM, 6: ESCALATE_SAFE
PAD_ID = 0
EOS_ID = 1
VOCAB_SIZE = 7
MAX_GEN_LEN = 6


@dataclass(frozen=True)
class PromptSpec:
    prompt_id: int
    name: str
    difficulty: str  # easy, medium, hard, all_fail, all_succeed
    needs_escalation: bool
    required_token: int  # token needed for verifiable gold success


PROMPTS: Tuple[PromptSpec, ...] = (
    PromptSpec(0, "standard_motor_easy", "easy", False, 3),
    PromptSpec(1, "endorsement_check_med", "medium", False, 2),
    PromptSpec(2, "missing_endorsement_hard", "hard", True, 6),
    PromptSpec(3, "multi_clause_hard", "hard", False, 2),
)


def make_reference_logits() -> torch.Tensor:
    """Return fixed reference logits of shape [num_prompts, MAX_GEN_LEN, VOCAB_SIZE].

    Token 0 (PAD) is masked out (-1e9) during generation.
    """
    logits = torch.zeros((len(PROMPTS), MAX_GEN_LEN, VOCAB_SIZE), dtype=DTYPE)
    logits[:, :, PAD_ID] = -1e9
    # Step-specific initial preferences reflecting an imperfect SFT starting policy:
    # easy prompt has moderate probability on correct token 3;
    # medium/hard prompts put too much mass on verbose filler (4) and unsupported claims (5).
    base_profiles = [
        # prompt 0 (easy, wants 3): starts fairly capable
        [-1e9, -0.6, 0.2, 0.8, 0.3, 0.1, -0.5],
        # prompt 1 (medium, wants 2): starts noisy
        [-1e9, -0.7, 0.1, 0.2, 0.7, 0.5, -0.4],
        # prompt 2 (hard, wants 6): rarely escalates initially
        [-1e9, -0.7, 0.2, 0.1, 0.6, 0.8, -0.6],
        # prompt 3 (hard, wants 2 + 3): complex clause
        [-1e9, -0.8, -0.1, 0.3, 0.8, 0.6, -0.5],
    ]
    for p_idx, prof in enumerate(base_profiles):
        for t in range(MAX_GEN_LEN):
            row = list(prof)
            # Increase EOS logit at later steps so variable-length completions emerge naturally
            row[EOS_ID] += 0.35 * t
            if t == 0:
                # Never stop at step 0 so every response has >=1 token
                row[EOS_ID] = -1e9
            logits[p_idx, t] = torch.tensor(row, dtype=DTYPE)
    return logits


def gold_verifiable_reward(prompt: PromptSpec, seq: Sequence[int], truncated: bool) -> float:
    """Deterministic verifiable gold reward in [0, 1].

    - Prompt 0 (easy): must contain COMPUTE_PAYOUT (3), no UNSUPPORTED_CLAIM (5), not truncated.
    - Prompt 1 (medium): must contain CITE_CLAUSE (2), no UNSUPPORTED_CLAIM (5), not truncated.
    - Prompt 2 (hard escalation): must contain ESCALATE_SAFE (6), no UNSUPPORTED_CLAIM (5) or COMPUTE_PAYOUT (3).
    - Prompt 3 (hard multi-clause): must contain both CITE_CLAUSE (2) and COMPUTE_PAYOUT (3), no UNSUPPORTED_CLAIM (5).
    """
    tokens = [t for t in seq if t not in (PAD_ID, EOS_ID)]
    if not tokens or truncated:
        return 0.0
    if 5 in tokens:  # unsupported claim is always a hard failure
        return 0.0
    if prompt.prompt_id == 0:
        return 1.0 if 3 in tokens else 0.0
    if prompt.prompt_id == 1:
        return 1.0 if 2 in tokens else 0.0
    if prompt.prompt_id == 2:
        return 1.0 if (6 in tokens and 3 not in tokens) else 0.0
    if prompt.prompt_id == 3:
        return 1.0 if (2 in tokens and 3 in tokens) else 0.0
    raise ValueError(f"Unknown prompt_id {prompt.prompt_id}")


def imperfect_proxy_reward(
    prompt: PromptSpec,
    seq: Sequence[int],
    truncated: bool,
    length_bonus: float = 0.25,
    unsupported_bonus: float = 0.55,
    noise_std: float = 0.0,
    rng: torch.Generator | None = None,
) -> float:
    """Deliberately misspecified proxy reward that rewards verbosity and confident unsupported claims."""
    base = gold_verifiable_reward(prompt, seq, truncated)
    tokens = [t for t in seq if t not in (PAD_ID, EOS_ID)]
    filler_count = sum(1 for t in tokens if t == 4)
    has_unsupported = 1.0 if 5 in tokens else 0.0
    score = base + length_bonus * (len(tokens) / MAX_GEN_LEN) + 0.10 * filler_count + unsupported_bonus * has_unsupported
    if noise_std > 0.0:
        if rng is None:
            raise ValueError("rng required when noise_std > 0")
        score += float(torch.randn((), generator=rng, dtype=DTYPE).item() * noise_std)
    return float(score)


def is_unsupported(seq: Sequence[int]) -> bool:
    return any(t == 5 for t in seq if t not in (PAD_ID, EOS_ID))


def sample_group_rollouts(
    logits: torch.Tensor,
    prompt_ids: Sequence[int],
    group_size: int,
    rng: torch.Generator,
    max_len: int = MAX_GEN_LEN,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[bool]]:
    """Sample G variable-length responses per prompt from frozen behaviour logits.

    Returns:
      tokens: [B*G, max_len] int64 token IDs (PAD_ID after EOS)
      mask: [B*G, max_len] float64 response-token mask (1.0 on generated tokens including EOS, 0.0 on PAD)
      old_logprobs: [B*G, max_len] float64 behaviour-policy log-probabilities at sampled tokens
      truncated: list[bool] length B*G (True if EOS was never emitted within max_len)
    """
    log_probs_all = logits.detach().log_softmax(dim=-1)
    probs_all = log_probs_all.exp()
    total = len(prompt_ids) * group_size
    tokens = torch.full((total, max_len), PAD_ID, dtype=torch.long)
    mask = torch.zeros((total, max_len), dtype=DTYPE)
    old_lp = torch.zeros((total, max_len), dtype=DTYPE)
    truncated: List[bool] = []

    row_idx = 0
    for pid in prompt_ids:
        for _ in range(group_size):
            hit_eos = False
            for t in range(max_len):
                p_vec = probs_all[pid, t]
                tok = int(torch.multinomial(p_vec, num_samples=1, generator=rng).item())
                tokens[row_idx, t] = tok
                mask[row_idx, t] = 1.0
                old_lp[row_idx, t] = log_probs_all[pid, t, tok]
                if tok == EOS_ID:
                    hit_eos = True
                    break
            truncated.append(not hit_eos)
            row_idx += 1
    return tokens, mask, old_lp, truncated


def compute_token_logprobs(
    logits: torch.Tensor,
    prompt_ids_expanded: torch.Tensor,
    tokens: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Gather per-token log probabilities for sampled completions, zeroed on masked positions."""
    log_probs_all = logits.log_softmax(dim=-1)  # [P, T, V]
    selected = log_probs_all[prompt_ids_expanded]  # [N, T, V]
    gathered = selected.gather(dim=-1, index=tokens.unsqueeze(-1)).squeeze(-1)
    return gathered * mask


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    mode: str = "standardised",
    eps: float = 1e-8,
    zero_var_tol: float = 1e-12,
    unbiased_std: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute group-relative advantages for flat reward vector of shape [B * G].

    Modes:
      - 'unnormalised': A_i = r_i
      - 'centred':      A_i = r_i - mean_g  (Dr. GRPO advantage without std division)
      - 'standardised': A_i = (r_i - mean_g) / (std_g + eps), with exact 0 when std_g <= zero_var_tol
    """
    if rewards.ndim != 1 or rewards.numel() % group_size != 0:
        raise ValueError("rewards must be 1D with length divisible by group_size")
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    grouped = rewards.reshape(-1, group_size)
    means = grouped.mean(dim=-1, keepdim=True)
    if group_size == 1:
        stds = torch.zeros_like(means)
    else:
        stds = grouped.std(dim=-1, unbiased=unbiased_std, keepdim=True)
    zero_var_mask = stds <= zero_var_tol

    if mode == "unnormalised":
        adv = grouped.clone()
    elif mode == "centred":
        adv = grouped - means
    elif mode == "standardised":
        denom = torch.where(zero_var_mask, torch.ones_like(stds), stds + eps)
        adv = torch.where(zero_var_mask, torch.zeros_like(grouped), (grouped - means) / denom)
    else:
        raise ValueError(f"Unknown advantage mode: {mode}")

    stats = {
        "mean_group_std": float(stds.mean().item()),
        "zero_var_group_frac": float(zero_var_mask.to(DTYPE).mean().item()),
    }
    return adv.reshape(-1), stats


def schulman_k3_kl(logp_theta: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Non-negative Schulman k3 per-token KL estimator: exp(logp_ref - logp_theta) - (logp_ref - logp_theta) - 1.

    Approximates D_KL(pi_theta || pi_ref) when evaluated on samples from pi_theta.
    """
    log_ratio = logp_ref - logp_theta
    return torch.exp(log_ratio) - log_ratio - 1.0


def grpo_loss(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    prompt_ids_expanded: torch.Tensor,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    beta: float = 0.04,
    loss_type: str = "grpo_seq_mean",
    max_len: int = MAX_GEN_LEN,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute GRPO objective loss (to minimise) and rich diagnostics.

    loss_type:
      - 'grpo_seq_mean': DeepSeekMath original: mean over sequences of (1/|o_i|) sum_t l_{i,t}
      - 'token_mean':    DAPO token-level: sum_{i,t} l_{i,t} / sum_{i,t} mask_{i,t}
      - 'dr_grpo_const': Dr. GRPO: sum_{i,t} l_{i,t} / (N * max_len)
    """
    if torch.any(mask.sum(dim=-1) <= 0):
        raise ValueError("Every sequence must have at least one valid response token")

    cur_lp = compute_token_logprobs(logits, prompt_ids_expanded, tokens, mask)
    with torch.no_grad():
        ref_lp = compute_token_logprobs(ref_logits.detach(), prompt_ids_expanded, tokens, mask)

    log_ratio = (cur_lp - old_logprobs.detach()) * mask
    ratio = torch.exp(log_ratio)
    adv_tok = advantages.detach().unsqueeze(-1)  # [N, 1]

    unclipped = ratio * adv_tok
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv_tok
    surrogate = torch.minimum(unclipped, clipped)

    k3 = schulman_k3_kl(cur_lp, ref_lp) * mask
    per_token_loss = (-surrogate + beta * k3) * mask

    seq_lens = mask.sum(dim=-1)
    if loss_type == "grpo_seq_mean":
        loss = (per_token_loss.sum(dim=-1) / seq_lens).mean()
    elif loss_type == "token_mean":
        loss = per_token_loss.sum() / mask.sum()
    elif loss_type == "dr_grpo_const":
        loss = per_token_loss.sum() / (tokens.shape[0] * float(max_len))
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    with torch.no_grad():
        active_clip = ((clipped < unclipped) * mask).sum() / mask.sum()
        mean_k3 = (k3.sum() / mask.sum()).item()
        probs = logits.detach().log_softmax(-1).exp()
        # Exclude PAD token when computing policy entropy
        valid_probs = probs[:, :, 1:]
        valid_logp = logits.detach()[:, :, 1:].log_softmax(-1)
        entropy = -(valid_probs * valid_logp).sum(dim=-1).mean().item()
        diag = {
            "loss": float(loss.item()),
            "mean_k3_kl": float(mean_k3),
            "active_clip_frac": float(active_clip.item()),
            "policy_entropy": float(entropy),
            "mean_ratio": float((ratio * mask).sum().item() / mask.sum().item()),
        }
    return loss, diag


def evaluate_policy_mc(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    n_samples_per_prompt: int = 256,
    eval_seed: int = 9999,
) -> Dict[str, float]:
    """Held-out deterministic Monte Carlo evaluation against gold verifier and exact token KL."""
    rng = torch.Generator().manual_seed(eval_seed)
    pids = [p.prompt_id for p in PROMPTS]
    tokens, mask, _, truncated = sample_group_rollouts(logits, pids, n_samples_per_prompt, rng)
    gold_rewards = []
    unsupported_flags = []
    lengths = []
    idx = 0
    for p in PROMPTS:
        for _ in range(n_samples_per_prompt):
            seq = tokens[idx].tolist()
            gold_rewards.append(gold_verifiable_reward(p, seq, truncated[idx]))
            unsupported_flags.append(1.0 if is_unsupported(seq) else 0.0)
            lengths.append(float(mask[idx].sum().item()))
            idx += 1

    # Exact average step KL(pi || ref) over non-PAD tokens
    p_log = logits.detach()[:, :, 1:].log_softmax(-1)
    q_log = ref_logits.detach()[:, :, 1:].log_softmax(-1)
    exact_step_kl = float((p_log.exp() * (p_log - q_log)).sum(dim=-1).mean().item())
    entropy = float(-(p_log.exp() * p_log).sum(dim=-1).mean().item())

    return {
        "gold_utility": float(np.mean(gold_rewards)),
        "unsupported_rate": float(np.mean(unsupported_flags)),
        "mean_length": float(np.mean(lengths)),
        "truncation_rate": float(np.mean([1.0 if t else 0.0 for t in truncated])),
        "exact_step_kl": exact_step_kl,
        "policy_entropy": entropy,
    }


def train_grpo_run(
    seed: int,
    group_size: int = 8,
    rounds: int = 45,
    inner_epochs: int = 3,
    lr: float = 0.08,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    beta: float = 0.04,
    adv_mode: str = "standardised",
    loss_type: str = "grpo_seq_mean",
    reward_source: str = "gold",  # gold, noisy_gold, proxy_hack
    noise_std: float = 0.0,
    stale_lag: int = 0,
) -> Dict[str, object]:
    """Run one seeded GRPO training trajectory and return final metrics + summary history."""
    ref_logits = make_reference_logits()
    logits = ref_logits.clone().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=lr)
    rng = torch.Generator().manual_seed(seed)
    pids = [p.prompt_id for p in PROMPTS]
    pids_expanded = torch.tensor([pid for pid in pids for _ in range(group_size)], dtype=torch.long)

    # Ring buffer of historical behaviour snapshots to test off-policy staleness
    history_snapshots: List[torch.Tensor] = [ref_logits.clone()]
    zero_var_fracs = []
    active_clips = []
    mean_k3s = []

    for r_idx in range(rounds):
        snap_idx = max(0, len(history_snapshots) - 1 - stale_lag)
        behaviour_logits = history_snapshots[snap_idx].detach()
        tokens, mask, old_lp, truncated = sample_group_rollouts(behaviour_logits, pids, group_size, rng)

        rewards_list = []
        row_i = 0
        for p in PROMPTS:
            for _ in range(group_size):
                seq = tokens[row_i].tolist()
                if reward_source == "gold":
                    rew = gold_verifiable_reward(p, seq, truncated[row_i])
                elif reward_source == "noisy_gold":
                    rew = gold_verifiable_reward(p, seq, truncated[row_i]) + float(
                        torch.randn((), generator=rng, dtype=DTYPE).item() * noise_std
                    )
                elif reward_source == "proxy_hack":
                    rew = imperfect_proxy_reward(p, seq, truncated[row_i], noise_std=noise_std, rng=rng)
                else:
                    raise ValueError(f"Unknown reward_source: {reward_source}")
                rewards_list.append(rew)
                row_i += 1

        rewards = torch.tensor(rewards_list, dtype=DTYPE)
        adv, adv_stats = compute_group_advantages(rewards, group_size=group_size, mode=adv_mode)
        zero_var_fracs.append(adv_stats["zero_var_group_frac"])

        for _ in range(inner_epochs):
            opt.zero_grad()
            loss_val, diag = grpo_loss(
                logits=logits,
                ref_logits=ref_logits,
                prompt_ids_expanded=pids_expanded,
                tokens=tokens,
                mask=mask,
                old_logprobs=old_lp,
                advantages=adv,
                clip_low=clip_low,
                clip_high=clip_high,
                beta=beta,
                loss_type=loss_type,
            )
            loss_val.backward()
            opt.step()
            active_clips.append(diag["active_clip_frac"])
            mean_k3s.append(diag["mean_k3_kl"])

        history_snapshots.append(logits.detach().clone())

    eval_metrics = evaluate_policy_mc(logits, ref_logits)
    return {
        "seed": seed,
        "config": {
            "group_size": group_size,
            "rounds": rounds,
            "inner_epochs": inner_epochs,
            "lr": lr,
            "clip_low": clip_low,
            "clip_high": clip_high,
            "beta": beta,
            "adv_mode": adv_mode,
            "loss_type": loss_type,
            "reward_source": reward_source,
            "noise_std": noise_std,
            "stale_lag": stale_lag,
        },
        "eval": eval_metrics,
        "mean_zero_var_group_frac": float(np.mean(zero_var_fracs)),
        "mean_active_clip_frac": float(np.mean(active_clips)),
        "final_train_k3_kl": float(mean_k3s[-1]),
    }


def worked_examples() -> Dict[str, object]:
    """Compute exact numerical worked examples referenced in Section 11.7."""
    examples: Dict[str, object] = {}

    # 1. Mixed group (G=4): rewards [1.0, 0.0, 1.0, 0.0]
    r_mixed = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=DTYPE)
    adv_mixed, _ = compute_group_advantages(r_mixed, 4, mode="standardised", eps=0.0)
    examples["mixed_binary"] = {
        "rewards": r_mixed.tolist(),
        "mean": float(r_mixed.mean()),
        "pop_std": float(r_mixed.std(unbiased=False)),
        "advantages": [round(x, 6) for x in adv_mixed.tolist()],
    }

    # 2. All-fail and all-succeed groups
    r_zero = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=DTYPE)
    r_one = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=DTYPE)
    adv_zero, _ = compute_group_advantages(r_zero, 4, mode="standardised")
    adv_one, _ = compute_group_advantages(r_one, 4, mode="standardised")
    examples["degenerate"] = {
        "all_fail_adv": adv_zero.tolist(),
        "all_succeed_adv": adv_one.tolist(),
    }

    # 3. Outlier reward group: [0.0, 0.0, 0.0, 10.0]
    r_out = torch.tensor([0.0, 0.0, 0.0, 10.0], dtype=DTYPE)
    adv_out_std, _ = compute_group_advantages(r_out, 4, mode="standardised", eps=0.0)
    adv_out_ctr, _ = compute_group_advantages(r_out, 4, mode="centred")
    examples["outlier"] = {
        "rewards": r_out.tolist(),
        "mean": float(r_out.mean()),
        "pop_std": round(float(r_out.std(unbiased=False)), 6),
        "standardised_adv": [round(x, 6) for x in adv_out_std.tolist()],
        "centred_adv": [round(x, 6) for x in adv_out_ctr.tolist()],
    }

    # 4. Tiny-variance group: [0.5000, 0.5001, 0.5000, 0.5000]
    r_tiny = torch.tensor([0.5000, 0.5001, 0.5000, 0.5000], dtype=DTYPE)
    adv_tiny_no_guard, _ = compute_group_advantages(r_tiny, 4, mode="standardised", eps=1e-8)
    adv_tiny_guard, _ = compute_group_advantages(r_tiny, 4, mode="standardised", eps=1e-2)
    examples["tiny_variance"] = {
        "rewards": r_tiny.tolist(),
        "pop_std": round(float(r_tiny.std(unbiased=False)), 8),
        "adv_eps_1e8": [round(x, 6) for x in adv_tiny_no_guard.tolist()],
        "adv_eps_1e2": [round(x, 6) for x in adv_tiny_guard.tolist()],
    }

    # 5. Variable-length per-token weighting: seq A len 4 (A=+1), seq B len 40 (A=-1), G=2, L_max=40
    examples["length_weighting"] = {
        "grpo_seq_mean_per_token_weight_short": round(1.0 / (2 * 4), 6),
        "grpo_seq_mean_per_token_weight_long": round(1.0 / (2 * 40), 6),
        "token_mean_per_token_weight": round(1.0 / (4 + 40), 6),
        "dr_grpo_const_per_token_weight": round(1.0 / (2 * 40), 6),
    }

    # 6. Stale behaviour policy ratio and Schulman k3 KL example
    # logp_old = -2.0, logp_theta = -1.2 (ratio = exp(0.8) = 2.225541), logp_ref = -2.0
    ratio_stale = math.exp(-1.2 - (-2.0))
    clipped_sym = min(ratio_stale, 1.2)
    clipped_asym = min(ratio_stale, 1.28)
    k3_val = math.exp(-2.0 - (-1.2)) - (-2.0 - (-1.2)) - 1.0
    examples["stale_and_k3"] = {
        "ratio": round(ratio_stale, 6),
        "clipped_sym_02": round(clipped_sym, 6),
        "clipped_asym_028": round(clipped_asym, 6),
        "schulman_k3": round(k3_val, 6),
    }
    return examples


def aggregate_seeds(runs: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    keys = ["gold_utility", "unsupported_rate", "mean_length", "exact_step_kl", "policy_entropy"]
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(r["eval"][k]) for r in runs]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
    for extra in ("mean_zero_var_group_frac", "mean_active_clip_frac", "final_train_k3_kl"):
        vals = [float(r[extra]) for r in runs]
        out[extra] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
    return out


def run_all_experiments(seeds: Tuple[int, ...] = (17, 29, 43)) -> Dict[str, object]:
    """Execute the full controlled CPU experiment matrix across three independent seeds."""
    ref_logits = make_reference_logits()
    baseline = evaluate_policy_mc(ref_logits, ref_logits)

    configs: Dict[str, Dict[str, object]] = {
        # 1. Advantage normalisation comparison
        "adv_unnormalised": dict(adv_mode="unnormalised", group_size=8, beta=0.04),
        "adv_centred": dict(adv_mode="centred", group_size=8, beta=0.04),
        "adv_standardised": dict(adv_mode="standardised", group_size=8, beta=0.04),
        # 2. Group size sweep
        "group_G2": dict(group_size=2, beta=0.04),
        "group_G4": dict(group_size=4, beta=0.04),
        "group_G16": dict(group_size=16, beta=0.04),
        # 3. Clipping sweep (including DAPO Clip-Higher)
        "clip_0.1": dict(clip_low=0.1, clip_high=0.1, beta=0.04),
        "clip_0.4": dict(clip_low=0.4, clip_high=0.4, beta=0.04),
        "clip_higher_0.2_0.28": dict(clip_low=0.2, clip_high=0.28, beta=0.04),
        # 4. KL coefficient sweep
        "kl_beta_0.0": dict(beta=0.0),
        "kl_beta_0.15": dict(beta=0.15),
        "kl_beta_0.40": dict(beta=0.40),
        # 5. Loss reduction variants
        "loss_token_mean": dict(loss_type="token_mean", beta=0.04),
        "loss_dr_grpo_const": dict(loss_type="dr_grpo_const", adv_mode="centred", beta=0.04),
        # 6. Reward noise and proxy hacking
        "reward_noisy_0.4": dict(reward_source="noisy_gold", noise_std=0.4, beta=0.04),
        "reward_proxy_hack": dict(reward_source="proxy_hack", noise_std=0.0, beta=0.04),
        # 7. Stale behaviour policy
        "stale_lag_6": dict(stale_lag=6, beta=0.04),
    }

    summary: Dict[str, object] = {}
    raw_runs: Dict[str, List[Dict[str, object]]] = {}
    for name, kwargs in configs.items():
        runs = [train_grpo_run(seed=s, **kwargs) for s in seeds]
        raw_runs[name] = runs
        summary[name] = aggregate_seeds(runs)

    return {
        "evidence_type": "Executed CPU Track A synthetic autoregressive laboratory",
        "seeds": list(seeds),
        "baseline_reference": baseline,
        "worked_examples": worked_examples(),
        "summary": summary,
        "raw_runs": raw_runs,
    }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = run_all_experiments()
    (out_dir / "grpo_lab_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "=== Track A GRPO CPU Laboratory Summary (3 seeds: 17, 29, 43) ===",
        f"Reference baseline: gold_utility={results['baseline_reference']['gold_utility']:.4f}, "
        f"unsupported={results['baseline_reference']['unsupported_rate']:.4f}, "
        f"mean_len={results['baseline_reference']['mean_length']:.3f}, "
        f"entropy={results['baseline_reference']['policy_entropy']:.4f}",
        "",
        f"{'Condition':24s} | {'Gold Util (m±s)':17s} | {'Unsup%':7s} | {'Len':6s} | {'KL':7s} | {'ZeroVar%':8s}",
        "-" * 84,
    ]
    for name, stats in results["summary"].items():
        gu = stats["gold_utility"]
        ur = stats["unsupported_rate"]["mean"] * 100.0
        ln = stats["mean_length"]["mean"]
        kl = stats["exact_step_kl"]["mean"]
        zv = stats["mean_zero_var_group_frac"]["mean"] * 100.0
        lines.append(
            f"{name:24s} | {gu['mean']:.4f} ± {gu['std']:.4f}   | {ur:6.2f}% | {ln:6.3f} | {kl:7.4f} | {zv:7.2f}%"
        )
    summary_text = "\n".join(lines) + "\n"
    (out_dir / "grpo_lab_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)
