"""Automated numerical, structural, and reproducibility tests for ch11/grpo_lab.py."""
import math
import unittest

import torch

from grpo_lab import (
    DTYPE,
    EOS_ID,
    MAX_GEN_LEN,
    PAD_ID,
    PROMPTS,
    compute_group_advantages,
    compute_token_logprobs,
    gold_verifiable_reward,
    grpo_loss,
    make_reference_logits,
    sample_group_rollouts,
    schulman_k3_kl,
    train_grpo_run,
    worked_examples,
)


class TestGRPOLab(unittest.TestCase):
    def test_group_membership_and_isolation(self):
        # Two groups of 4: altering group 2 rewards must not change group 1 advantages.
        r1 = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.2, 0.8, 0.2, 0.8], dtype=DTYPE)
        r2 = torch.tensor([1.0, 0.0, 1.0, 0.0, 10.0, -5.0, 3.0, 0.0], dtype=DTYPE)
        a1, _ = compute_group_advantages(r1, group_size=4, mode="standardised")
        a2, _ = compute_group_advantages(r2, group_size=4, mode="standardised")
        self.assertTrue(torch.allclose(a1[:4], a2[:4], atol=1e-12))

    def test_group_mean_and_variance_accuracy(self):
        r = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=DTYPE)
        adv, stats = compute_group_advantages(r, group_size=4, mode="standardised", eps=0.0)
        self.assertAlmostEqual(stats["mean_group_std"], 0.5, places=12)
        self.assertTrue(torch.allclose(adv, torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=DTYPE), atol=1e-12))
        self.assertAlmostEqual(float(adv.mean().item()), 0.0, places=12)

    def test_zero_variance_groups_all_fail_and_all_succeed(self):
        r = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=DTYPE)
        adv, stats = compute_group_advantages(r, group_size=4, mode="standardised")
        self.assertTrue(torch.all(adv == 0.0))
        self.assertAlmostEqual(stats["zero_var_group_frac"], 1.0, places=12)

    def test_centred_vs_standardised_outlier_sensitivity(self):
        r = torch.tensor([0.0, 0.0, 0.0, 10.0], dtype=DTYPE)
        a_std, _ = compute_group_advantages(r, group_size=4, mode="standardised", eps=0.0)
        a_ctr, _ = compute_group_advantages(r, group_size=4, mode="centred")
        # Population std of [0,0,0,10] is sqrt(18.75) = 4.330127...
        self.assertAlmostEqual(float(a_std[3].item()), 7.5 / math.sqrt(18.75), places=10)
        self.assertAlmostEqual(float(a_ctr[3].item()), 7.5, places=10)
        self.assertLess(float(a_std[0].item()), 0.0)
        self.assertGreater(float(a_std[3].item()), 0.0)

    def test_clipping_boundaries_symmetric_and_clip_higher(self):
        ref = make_reference_logits()
        # Single sequence, single valid token at t=0
        tokens = torch.tensor([[3, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID]], dtype=torch.long)
        mask = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=DTYPE)
        pids = torch.tensor([0], dtype=torch.long)
        cur_lp = compute_token_logprobs(ref, pids, tokens, mask)

        # Case 1: Positive advantage, ratio = exp(0.5) ~ 1.6487 > 1 + 0.28 > 1 + 0.20
        old_lp_low = cur_lp - 0.5
        loss_sym, _ = grpo_loss(
            ref, ref, pids, tokens, mask, old_lp_low, torch.tensor([2.0], dtype=DTYPE),
            clip_low=0.2, clip_high=0.2, beta=0.0, loss_type="grpo_seq_mean",
        )
        loss_asym, _ = grpo_loss(
            ref, ref, pids, tokens, mask, old_lp_low, torch.tensor([2.0], dtype=DTYPE),
            clip_low=0.2, clip_high=0.28, beta=0.0, loss_type="grpo_seq_mean",
        )
        self.assertAlmostEqual(float(loss_sym.item()), -2.0 * 1.2, places=10)
        self.assertAlmostEqual(float(loss_asym.item()), -2.0 * 1.28, places=10)

        # Case 2: Negative advantage, ratio > 1+eps must NOT be clipped (penalises bad drift)
        loss_neg_up, _ = grpo_loss(
            ref, ref, pids, tokens, mask, old_lp_low, torch.tensor([-2.0], dtype=DTYPE),
            clip_low=0.2, clip_high=0.2, beta=0.0, loss_type="grpo_seq_mean",
        )
        self.assertAlmostEqual(float(loss_neg_up.item()), 2.0 * math.exp(0.5), places=10)

        # Case 3: Negative advantage, ratio < 1-eps IS clipped at 1-eps
        old_lp_high = cur_lp + 0.5  # ratio = exp(-0.5) ~ 0.6065 < 0.8
        loss_neg_dn, _ = grpo_loss(
            ref, ref, pids, tokens, mask, old_lp_high, torch.tensor([-2.0], dtype=DTYPE),
            clip_low=0.2, clip_high=0.2, beta=0.0, loss_type="grpo_seq_mean",
        )
        self.assertAlmostEqual(float(loss_neg_dn.item()), 2.0 * 0.8, places=10)

    def test_response_masking_and_eos_truncation(self):
        ref = make_reference_logits()
        rng = torch.Generator().manual_seed(11)
        tokens, mask, old_lp, truncated = sample_group_rollouts(ref, [0, 1], group_size=6, rng=rng)
        for i in range(tokens.shape[0]):
            seq = tokens[i].tolist()
            m = mask[i].tolist()
            if not truncated[i]:
                eos_pos = seq.index(EOS_ID)
                self.assertTrue(all(x == 1.0 for x in m[: eos_pos + 1]))
                self.assertTrue(all(x == 0.0 for x in m[eos_pos + 1 :]))
                self.assertTrue(all(tok == PAD_ID for tok in seq[eos_pos + 1 :]))
            else:
                self.assertNotIn(EOS_ID, seq)
                self.assertTrue(all(x == 1.0 for x in m))
        # Truncated sequence must get 0.0 verifiable gold reward even if correct token appears
        self.assertEqual(gold_verifiable_reward(PROMPTS[0], [3, 4, 4, 4, 4, 4], truncated=True), 0.0)
        self.assertEqual(gold_verifiable_reward(PROMPTS[0], [3, EOS_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID], truncated=False), 1.0)
        # Masked-out positions cannot affect gradients
        logits = ref.clone().requires_grad_(True)
        tokens_pad = torch.tensor([[3, EOS_ID, 5, 4, 2, 6]], dtype=torch.long)
        mask_pad = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=DTYPE)
        pids = torch.tensor([0], dtype=torch.long)
        old_p = compute_token_logprobs(ref, pids, tokens_pad, mask_pad).detach()
        loss_val, _ = grpo_loss(logits, ref, pids, tokens_pad, mask_pad, old_p, torch.tensor([1.0], dtype=DTYPE), beta=0.05)
        loss_val.backward()
        self.assertTrue(torch.all(logits.grad[0, 2:, :] == 0.0))

    def test_reference_logprob_invariance_and_zero_grad(self):
        ref = make_reference_logits().requires_grad_(True)
        logits = (ref.detach() + 0.1).requires_grad_(True)
        pids = torch.tensor([0, 0], dtype=torch.long)
        tokens = torch.tensor([[3, EOS_ID, 0, 0, 0, 0], [4, 5, EOS_ID, 0, 0, 0]], dtype=torch.long)
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]], dtype=DTYPE)
        old_lp = compute_token_logprobs(logits.detach(), pids, tokens, mask)
        loss_val, _ = grpo_loss(logits, ref, pids, tokens, mask, old_lp, torch.tensor([1.0, -1.0], dtype=DTYPE), beta=0.1)
        loss_val.backward()
        self.assertIsNone(ref.grad)
        self.assertIsNotNone(logits.grad)

    def test_schulman_k3_nonnegative_and_zero_at_identity(self):
        x = torch.linspace(-5.0, -0.05, 50, dtype=DTYPE)
        y = torch.linspace(-4.5, -0.1, 50, dtype=DTYPE)
        self.assertTrue(torch.allclose(schulman_k3_kl(x, x), torch.zeros_like(x), atol=1e-14))
        self.assertTrue(torch.all(schulman_k3_kl(x, y) >= -1e-14))

    def test_finite_difference_gradient_verification(self):
        ref = make_reference_logits()
        rng = torch.Generator().manual_seed(77)
        logits = (ref + 0.05 * torch.randn(ref.shape, generator=rng, dtype=DTYPE)).requires_grad_(True)
        pids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        tokens, mask, old_lp, _ = sample_group_rollouts(ref, [0, 1], group_size=2, rng=rng)
        adv = torch.tensor([0.8, -0.8, -0.5, 0.5], dtype=DTYPE)

        for loss_type in ("grpo_seq_mean", "token_mean", "dr_grpo_const"):
            x = logits.detach().clone().requires_grad_(True)
            val, _ = grpo_loss(x, ref, pids, tokens, mask, old_lp, adv, beta=0.05, loss_type=loss_type)
            val.backward()
            grad_analytic = x.grad.clone()

            # Central finite differences on 12 active coordinates
            eps = 1e-6
            for p_idx in (0, 1):
                for t in (0, 1):
                    for v in (1, 2, 3):
                        x_plus = x.detach().clone()
                        x_minus = x.detach().clone()
                        x_plus[p_idx, t, v] += eps
                        x_minus[p_idx, t, v] -= eps
                        l_plus, _ = grpo_loss(x_plus, ref, pids, tokens, mask, old_lp, adv, beta=0.05, loss_type=loss_type)
                        l_minus, _ = grpo_loss(x_minus, ref, pids, tokens, mask, old_lp, adv, beta=0.05, loss_type=loss_type)
                        fd = float((l_plus - l_minus).item() / (2 * eps))
                        self.assertAlmostEqual(fd, float(grad_analytic[p_idx, t, v].item()), places=6)

    def test_length_normalisation_variants_differ_on_unequal_lengths(self):
        ref = make_reference_logits()
        logits = ref.clone()
        pids = torch.tensor([0, 0], dtype=torch.long)
        # Seq 0 length 1 (adv=+1), Seq 1 length 5 (adv=-1)
        tokens = torch.tensor([[3, 0, 0, 0, 0, 0], [4, 4, 4, 4, 1, 0]], dtype=torch.long)
        mask = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]], dtype=DTYPE)
        old_lp = compute_token_logprobs(ref, pids, tokens, mask)
        adv = torch.tensor([1.0, -1.0], dtype=DTYPE)
        l_seq, _ = grpo_loss(logits, ref, pids, tokens, mask, old_lp, adv, beta=0.0, loss_type="grpo_seq_mean")
        l_tok, _ = grpo_loss(logits, ref, pids, tokens, mask, old_lp, adv, beta=0.0, loss_type="token_mean")
        l_dr, _ = grpo_loss(logits, ref, pids, tokens, mask, old_lp, adv, beta=0.0, loss_type="dr_grpo_const")
        # At ratio=1, beta=0:
        # grpo_seq_mean: (-1/1 + +5/5)/2 = 0.0
        # token_mean:    (-1 + 5) / 6 = +4/6
        # dr_grpo_const: (-1 + 5) / (2*6) = +4/12
        self.assertAlmostEqual(float(l_seq.item()), 0.0, places=12)
        self.assertAlmostEqual(float(l_tok.item()), 4.0 / 6.0, places=12)
        self.assertAlmostEqual(float(l_dr.item()), 4.0 / 12.0, places=12)

    def test_distributed_global_reduction_equivalence(self):
        """Verify that 2-rank distributed token-sum reduction matches single-process global token_mean,
        whereas naive mean-of-rank-means fails when ranks hold unequal valid token counts."""
        ref = make_reference_logits()
        rng = torch.Generator().manual_seed(101)
        logits = (ref + 0.08 * torch.randn(ref.shape, generator=rng, dtype=DTYPE)).requires_grad_(True)
        # Rank 0 has short responses (len 2), Rank 1 has long responses (len 5)
        pids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        tokens = torch.tensor([
            [3, 1, 0, 0, 0, 0],
            [4, 1, 0, 0, 0, 0],
            [2, 4, 4, 4, 1, 0],
            [5, 4, 4, 4, 1, 0],
        ], dtype=torch.long)
        mask = torch.tensor([
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        ], dtype=DTYPE)
        old_lp = compute_token_logprobs(ref, pids, tokens, mask)
        adv = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=DTYPE)

        # Single-process global token_mean gradient
        l_global, _ = grpo_loss(logits, ref, pids, tokens, mask, old_lp, adv, beta=0.05, loss_type="token_mean")
        l_global.backward()
        g_global = logits.grad.clone()

        # Two-rank exact global reduction: sum local token-weighted losses, divide by sum of valid tokens
        total_valid_tokens = float(mask.sum().item())
        g_accum = torch.zeros_like(logits)
        naive_accum = torch.zeros_like(logits)
        for sl in (slice(0, 2), slice(2, 4)):
            x = logits.detach().clone().requires_grad_(True)
            l_local, _ = grpo_loss(
                x, ref, pids[sl], tokens[sl], mask[sl], old_lp[sl], adv[sl], beta=0.05, loss_type="token_mean"
            )
            local_toks = float(mask[sl].sum().item())
            (l_local * (local_toks / total_valid_tokens)).backward()
            g_accum += x.grad

            x2 = logits.detach().clone().requires_grad_(True)
            l_local2, _ = grpo_loss(
                x2, ref, pids[sl], tokens[sl], mask[sl], old_lp[sl], adv[sl], beta=0.05, loss_type="token_mean"
            )
            (l_local2 * 0.5).backward()
            naive_accum += x2.grad

        self.assertTrue(torch.allclose(g_global, g_accum, atol=1e-12))
        self.assertFalse(torch.allclose(g_global, naive_accum, atol=1e-4))

    def test_deterministic_seeded_replay_and_worked_examples(self):
        r1 = train_grpo_run(seed=17, rounds=10, group_size=4)
        r2 = train_grpo_run(seed=17, rounds=10, group_size=4)
        self.assertEqual(r1["eval"], r2["eval"])
        ex = worked_examples()
        self.assertEqual(ex["degenerate"]["all_fail_adv"], [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(ex["degenerate"]["all_succeed_adv"], [0.0, 0.0, 0.0, 0.0])
        self.assertGreater(ex["stale_and_k3"]["schulman_k3"], 0.0)


if __name__ == "__main__":
    unittest.main()
