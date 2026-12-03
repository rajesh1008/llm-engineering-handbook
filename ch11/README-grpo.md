# Chapter 11, Section 11.7 — Group Relative Policy Optimisation (GRPO)

This directory contains both Track A (first-principles CPU reference) and Track B (actual pretrained LLM on Apple Silicon MPS / CUDA) implementations for **Section 11.7**.

## Track A — First-Principles CPU Reference Laboratory

- **Script:** `ch11/grpo_lab.py`
- **Tests:** `ch11/test_grpo_lab.py` (12 automated unit, numerical, finite-difference gradient, masking, EOS/truncation, and 2-rank distributed reduction tests)
- **Outputs:** `ch11/outputs/grpo_lab_results.json`, `ch11/outputs/grpo_lab_summary.txt`, `ch11/outputs/grpo_tests.txt`

Run from `ch11/`:
```bash
python -m unittest -v test_grpo_lab
python grpo_lab.py
```

### What Track A verifies
- Group-relative advantage modes: unnormalised, centred (Dr. GRPO), and standardised (DeepSeekMath GRPO), including zero-variance degenerate groups and outlier sensitivity.
- Token-level probability ratios with symmetric PPO/GRPO clipping and asymmetric DAPO Clip-Higher (`clip_low=0.2, clip_high=0.28`).
- Non-negative Schulman `k3` KL regularisation directly in the objective.
- Loss-reduction comparison: `grpo_seq_mean` (per-sequence mean), `token_mean` (DAPO global token average), and `dr_grpo_const` (Dr. GRPO constant denominator).
- Multi-seed sweeps (seeds `17, 29, 43`) across group sizes `G ∈ {2, 4, 8, 16}`, KL penalties, clipping radii, reward noise, deliberately misspecified length/unsupported-claim proxy rewards, and stale behaviour policies.
- Exact 2-rank distributed global token-sum reduction equivalence against single-process training.

**Evidence boundary:** Track A uses a synthetic 7-token autoregressive categorical policy; it verifies mathematical behaviour and failure modes, not pretrained LLM capabilities.

## Track B — Actual Pretrained LLM GRPO (RLVR) Experiment

- **Script:** `ch11/grpo_llm_mps.py`
- **Frozen dataset:** `ch11/data/kestrel_grpo_claims_v1.json` (train=36, val=12, held-out test=24 over disjoint Kestrel peril families)
- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0) with LoRA (`r=8, alpha=16`) so frozen reference log-probabilities are computed via `model.disable_adapter()` without duplicating weights in memory.
- **Outputs:** `ch11/outputs/grpo_llm_mps_results.json`, `ch11/outputs/grpo_llm_mps.log`

Run from `ch11/`:
```bash
python grpo_llm_mps.py
```

### Hardware requirements
- Verified on Apple M5 (24 GiB unified memory, PyTorch `mps`, `bfloat16`); automatically uses CUDA if available or falls back to CPU.
- Peak memory budget: ~2–4 GiB for `G=4` rollouts at `max_new_tokens=112`.
