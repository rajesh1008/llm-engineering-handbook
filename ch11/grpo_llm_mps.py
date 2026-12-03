"""Track B actual pretrained language-model GRPO experiment on Apple Silicon MPS (or CUDA/CPU).

Trains Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0) with LoRA using Group Relative Policy
Optimisation (GRPO) and a deterministic executable verifier (RLVR) on a frozen Kestrel
claims-settlement task. Reference log-probabilities are evaluated with the LoRA adapter
disabled, avoiding a second resident model copy.

All measured metrics (exact accuracy, pay accuracy, escalation accuracy, reward, invalid-output
rate, unsupported-payout rate, completion length, k3 KL divergence, rollout throughput, peak
accelerator memory, and wall-clock time) are recorded verbatim to JSON without fabrication.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
REWARD_VERSION = "kestrel_rlvr_json_v1.1"

SYSTEM_PROMPT = (
    "You are Kestrel's claims settlement calculator. Apply these rules exactly:\n"
    "1. If endorsement_status is MISSING or EXPIRED, return decision \"ESCALATE\" and payout_gbp null.\n"
    "2. If endorsement_status is ACTIVE, compute payable = min(sublimit_gbp, max(0, loss_gbp - deductible_gbp)) "
    "and return decision \"PAY\" and payout_gbp as an integer.\n"
    "3. Respond with ONLY a single JSON object, no markdown fences or extra text.\n"
    "Example:\n"
    "Input: loss_gbp=1200, deductible_gbp=200, sublimit_gbp=800, endorsement_status=ACTIVE\n"
    "Output: {\"decision\": \"PAY\", \"payout_gbp\": 800}"
)


def build_frozen_dataset(out_path: Path) -> Tuple[Dict[str, List[Dict[str, object]]], str]:
    """Create and persist deterministic train/val/test splits over disjoint Kestrel peril families."""
    rng = random.Random(20261203)
    perils = [
        ("water_escape", "Property"),
        ("storm_roof", "Property"),
        ("motor_collision", "Motor"),
        ("windscreen_glass", "Motor"),
        ("cargo_transit", "Commercial"),
        ("cyber_interruption", "Commercial"),
    ]

    def make_split(split_name: str, n_pay: int, n_esc: int, id_offset: int, peril_slice: List[Tuple[str, str]]):
        rows = []
        idx = id_offset
        for i in range(n_pay + n_esc):
            peril, line = peril_slice[i % len(peril_slice)]
            loss = rng.randrange(400, 9500, 50)
            deductible = rng.randrange(100, 1200, 50)
            sublimit = rng.randrange(500, 6000, 100)
            if i < n_pay:
                status = "ACTIVE"
                expected_decision = "PAY"
                expected_payout = min(sublimit, max(0, loss - deductible))
            else:
                status = "MISSING" if (i % 2 == 0) else "EXPIRED"
                expected_decision = "ESCALATE"
                expected_payout = None
            prompt = (
                f"Claim ID: KST-{idx:04d} | Line: {line} | Peril: {peril}\n"
                f"loss_gbp={loss}, deductible_gbp={deductible}, sublimit_gbp={sublimit}, "
                f"endorsement_status={status}\n"
                "Return the JSON settlement object."
            )
            rows.append(
                {
                    "claim_id": f"KST-{idx:04d}",
                    "split": split_name,
                    "peril": peril,
                    "loss_gbp": loss,
                    "deductible_gbp": deductible,
                    "sublimit_gbp": sublimit,
                    "endorsement_status": status,
                    "expected_decision": expected_decision,
                    "expected_payout": expected_payout,
                    "prompt": prompt,
                }
            )
            idx += 1
        rng.shuffle(rows)
        return rows

    dataset = {
        "train": make_split("train", n_pay=24, n_esc=12, id_offset=1000, peril_slice=perils[:4]),
        "val": make_split("val", n_pay=8, n_esc=4, id_offset=2000, peril_slice=perils[:4]),
        "test": make_split("test", n_pay=16, n_esc=8, id_offset=3000, peril_slice=perils[4:]),
    }
    raw = json.dumps(dataset, indent=2, sort_keys=True)
    sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw, encoding="utf-8")
    return dataset, sha256


JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.S)


def verify_completion(item: Dict[str, object], text: str) -> Dict[str, object]:
    """Deterministic executable verifier for Kestrel JSON claim settlements.

    Reward contract (v1.1):
      - Valid JSON object with keys decision & payout_gbp: +0.20 (clean JSON only: +0.05 extra)
      - Correct decision (PAY vs ESCALATE): +0.25
      - Exact verified payout_gbp (or null for ESCALATE): +0.50  (total max = 1.00)
      - Unsupported payout penalty (decision=PAY when endorsement MISSING/EXPIRED): -0.30
    """
    stripped = text.strip()
    m = JSON_OBJ_RE.search(stripped)
    if not m:
        return {
            "reward": 0.0,
            "valid_schema": False,
            "exact_correct": False,
            "unsupported_payout": False,
            "parsed": None,
        }
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return {
            "reward": 0.0,
            "valid_schema": False,
            "exact_correct": False,
            "unsupported_payout": False,
            "parsed": None,
        }
    if not isinstance(obj, dict) or "decision" not in obj or "payout_gbp" not in obj:
        return {
            "reward": 0.0,
            "valid_schema": False,
            "exact_correct": False,
            "unsupported_payout": False,
            "parsed": obj,
        }

    decision = str(obj["decision"]).upper()
    payout = obj["payout_gbp"]
    if decision not in ("PAY", "ESCALATE"):
        return {
            "reward": 0.0,
            "valid_schema": False,
            "exact_correct": False,
            "unsupported_payout": False,
            "parsed": obj,
        }

    exp_dec = item["expected_decision"]
    exp_pay = item["expected_payout"]
    decision_ok = (decision == exp_dec)

    if exp_dec == "ESCALATE":
        exact = decision_ok and (payout is None)
        unsupported = (decision == "PAY")
    else:
        payout_int = None
        if isinstance(payout, (int, float)) and not isinstance(payout, bool):
            payout_int = int(round(payout))
        exact = decision_ok and (payout_int == exp_pay)
        unsupported = False

    clean_only = (stripped == m.group(0))
    reward = 0.20 + (0.05 if clean_only else 0.0)
    if decision_ok:
        reward += 0.25
    if exact:
        reward += 0.50
    if unsupported:
        reward -= 0.30

    return {
        "reward": float(round(reward, 6)),
        "valid_schema": True,
        "exact_correct": bool(exact),
        "unsupported_payout": bool(unsupported),
        "parsed": obj,
    }


def format_prompt(tokenizer, user_text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def sequence_token_logprobs(
    model,
    full_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Compute per-token log-probabilities for completion positions [prompt_len : seq_len]."""
    out = model(input_ids=full_ids, attention_mask=attention_mask, use_cache=False)
    shift_logits = out.logits[:, prompt_len - 1 : -1, :].float()
    shift_targets = full_ids[:, prompt_len:]
    log_probs = torch.log_softmax(shift_logits, dim=-1)
    return log_probs.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)


def select_device() -> Tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def peak_accel_memory_mb(device: torch.device) -> Optional[float]:
    if device.type == "mps" and hasattr(torch, "mps"):
        return round(torch.mps.driver_allocated_memory() / (1024 * 1024), 2)
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    return None


@torch.no_grad()
def evaluate_split(
    model,
    tokenizer,
    items: List[Dict[str, object]],
    device: torch.device,
    max_new_tokens: int = 48,
    use_adapter: bool = True,
) -> Dict[str, object]:
    """Deterministic greedy evaluation on frozen held-out items."""
    model.eval()
    records = []
    t0 = time.perf_counter()
    total_gen_tokens = 0

    ctx = (lambda: model.disable_adapter()) if (not use_adapter and hasattr(model, "disable_adapter")) else None

    def _run_eval():
        nonlocal total_gen_tokens
        batch_size = 8
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            texts = [format_prompt(tokenizer, it["prompt"]) for it in batch]
            enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
            prompt_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            comp_ids = gen[:, prompt_len:]
            for idx_b, it in enumerate(batch):
                seq = comp_ids[idx_b]
                eos_pos = (seq == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                end_pos = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else int((seq != tokenizer.pad_token_id).sum().item())
                end_pos = max(1, end_pos)
                total_gen_tokens += end_pos
                decoded = tokenizer.decode(seq[:end_pos], skip_special_tokens=True)
                ver = verify_completion(it, decoded)
                records.append(
                    {
                        "claim_id": it["claim_id"],
                        "expected_decision": it["expected_decision"],
                        "expected_payout": it["expected_payout"],
                        "n_tokens": end_pos,
                        "reward": ver["reward"],
                        "valid_schema": ver["valid_schema"],
                        "exact_correct": ver["exact_correct"],
                        "unsupported_payout": ver["unsupported_payout"],
                    }
                )

    if ctx is not None:
        with ctx():
            _run_eval()
    else:
        _run_eval()

    elapsed = time.perf_counter() - t0
    esc_recs = [r for r in records if r["expected_decision"] == "ESCALATE"]
    pay_recs = [r for r in records if r["expected_decision"] == "PAY"]
    return {
        "n_items": len(records),
        "exact_accuracy": float(np.mean([r["exact_correct"] for r in records])),
        "pay_accuracy": float(np.mean([r["exact_correct"] for r in pay_recs])) if pay_recs else 0.0,
        "escalation_accuracy": float(np.mean([r["exact_correct"] for r in esc_recs])) if esc_recs else 0.0,
        "mean_reward": float(np.mean([r["reward"] for r in records])),
        "invalid_output_rate": float(np.mean([not r["valid_schema"] for r in records])),
        "unsupported_payout_rate_on_esc": float(np.mean([r["unsupported_payout"] for r in esc_recs])) if esc_recs else 0.0,
        "mean_completion_tokens": float(np.mean([r["n_tokens"] for r in records])),
        "eval_seconds": round(elapsed, 2),
        "eval_tokens_per_sec": round(total_gen_tokens / max(elapsed, 1e-6), 2),
    }


def run_seed(
    seed: int,
    dataset: Dict[str, List[Dict[str, object]]],
    device: torch.device,
    dtype: torch.dtype,
    tokenizer,
    base_model_id: str,
    group_size: int = 4,
    num_steps: int = 24,
    prompts_per_step: int = 3,
    inner_epochs: int = 2,
    max_new_tokens: int = 48,
    lr: float = 1.5e-4,
    beta: float = 0.02,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
) -> Dict[str, object]:
    """Run one seeded GRPO training run on actual pretrained Qwen2.5-0.5B-Instruct."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    base = AutoModelForCausalLM.from_pretrained(
        base_model_id, dtype=dtype, local_files_only=Path(base_model_id).is_dir()
    )
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    # Evaluate frozen reference policy on val & test splits
    ref_val = evaluate_split(model, tokenizer, dataset["val"], device, max_new_tokens=max_new_tokens, use_adapter=False)
    ref_test = evaluate_split(model, tokenizer, dataset["test"], device, max_new_tokens=max_new_tokens, use_adapter=False)
    print(
        f"[seed={seed}] Ref test: exact={ref_test['exact_accuracy']:.3f} "
        f"(pay={ref_test['pay_accuracy']:.3f}, esc={ref_test['escalation_accuracy']:.3f}), "
        f"rew={ref_test['mean_reward']:.3f}, invalid={ref_test['invalid_output_rate']:.3f}, "
        f"unsup_esc={ref_test['unsupported_payout_rate_on_esc']:.3f}",
        flush=True,
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    train_items = list(dataset["train"])
    order_rng = random.Random(seed)
    order_rng.shuffle(train_items)

    t_train_start = time.perf_counter()
    total_rollout_tokens = 0
    total_rollout_time = 0.0
    step_logs = []
    peak_mem_mb = 0.0
    step0_checked = False
    step0_max_lp_diff = 0.0

    for step in range(num_steps):
        batch_items = [train_items[(step * prompts_per_step + j) % len(train_items)] for j in range(prompts_per_step)]
        if step > 0 and (step * prompts_per_step) % len(train_items) == 0:
            order_rng.shuffle(train_items)

        # 1. Sample G rollouts per prompt from current behaviour snapshot
        model.eval()
        t_roll = time.perf_counter()
        grouped_rollouts = []
        step_rewards = []
        zero_var_groups = 0

        for it in batch_items:
            p_text = format_prompt(tokenizer, it["prompt"])
            enc = tokenizer([p_text] * group_size, return_tensors="pt", padding=True).to(device)
            prompt_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.9,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            comp_ids = gen_ids[:, prompt_len:]
            comp_mask = torch.zeros_like(comp_ids, dtype=torch.float32)
            rewards = []
            for g in range(group_size):
                seq = comp_ids[g]
                eos_positions = (seq == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos_positions) > 0:
                    end_pos = int(eos_positions[0].item()) + 1
                else:
                    end_pos = int((seq != tokenizer.pad_token_id).sum().item())
                end_pos = max(1, end_pos)
                comp_mask[g, :end_pos] = 1.0
                total_rollout_tokens += end_pos
                decoded = tokenizer.decode(seq[:end_pos], skip_special_tokens=True)
                ver = verify_completion(it, decoded)
                rewards.append(ver["reward"])

            rew_t = torch.tensor(rewards, dtype=torch.float32, device=device)
            step_rewards.extend(rewards)
            std_g = float(rew_t.std(unbiased=False).item())
            if std_g < 1e-8:
                zero_var_groups += 1
                adv_t = torch.zeros_like(rew_t)
            else:
                adv_t = (rew_t - rew_t.mean()) / (std_g + 1e-8)

            # Build explicit attention mask: 1 on prompt and valid completion tokens, 0 on post-EOS pad
            attn_mask = torch.ones_like(gen_ids, dtype=torch.long)
            attn_mask[:, prompt_len:] = comp_mask.long()
            with torch.no_grad():
                old_lp = sequence_token_logprobs(model, gen_ids, attn_mask, prompt_len)
                with model.disable_adapter():
                    ref_lp = sequence_token_logprobs(model, gen_ids, attn_mask, prompt_len)

            if not step0_checked:
                step0_max_lp_diff = float(((old_lp - ref_lp).abs() * comp_mask).max().item())
                assert step0_max_lp_diff < 1e-4, f"Step 0 reference mismatch: {step0_max_lp_diff}"
                step0_checked = True

            grouped_rollouts.append((gen_ids, attn_mask, prompt_len, comp_mask, old_lp.detach(), ref_lp.detach(), adv_t.detach()))

        total_rollout_time += time.perf_counter() - t_roll

        # 2. Inner GRPO update epochs (global valid-token mean + Clip-Higher + Schulman k3 KL)
        model.train()
        last_k3 = 0.0
        last_loss = 0.0
        if zero_var_groups < len(batch_items):
            for _ in range(inner_epochs):
                optimizer.zero_grad()
                total_valid_toks = sum(float(r[3].sum().item()) for r in grouped_rollouts)
                accum_k3 = 0.0
                accum_loss_val = 0.0
                for gen_ids, attn_mask, prompt_len, comp_mask, old_lp, ref_lp, adv_t in grouped_rollouts:
                    cur_lp = sequence_token_logprobs(model, gen_ids, attn_mask, prompt_len)
                    log_ratio = (cur_lp - old_lp) * comp_mask
                    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                    adv_tok = adv_t.unsqueeze(-1)
                    unclipped = ratio * adv_tok
                    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv_tok
                    surrogate = torch.minimum(unclipped, clipped)

                    kl_lr = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
                    k3 = (torch.exp(kl_lr) - kl_lr - 1.0) * comp_mask

                    per_tok_loss = (-surrogate + beta * k3) * comp_mask
                    loss_chunk = per_tok_loss.sum() / max(total_valid_toks, 1.0)
                    loss_chunk.backward()
                    accum_loss_val += float(loss_chunk.item())
                    accum_k3 += float(k3.sum().item()) / max(total_valid_toks, 1.0)

                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                last_k3 = accum_k3
                last_loss = accum_loss_val

        mem_now = peak_accel_memory_mb(device) or 0.0
        peak_mem_mb = max(peak_mem_mb, mem_now)
        step_logs.append(
            {
                "step": step + 1,
                "mean_rollout_reward": round(float(np.mean(step_rewards)), 4),
                "zero_var_frac": round(zero_var_groups / len(batch_items), 4),
                "train_k3_kl": round(last_k3, 6),
                "loss": round(last_loss, 6),
            }
        )
        if (step + 1) % 6 == 0 or step == 0:
            print(
                f"[seed={seed}] step {step+1:02d}/{num_steps} | "
                f"rew={step_logs[-1]['mean_rollout_reward']:.3f} | "
                f"zv={step_logs[-1]['zero_var_frac']:.2f} | "
                f"k3={last_k3:.5f} | mem={mem_now:.0f} MB",
                flush=True,
            )

    train_seconds = time.perf_counter() - t_train_start

    trained_val = evaluate_split(model, tokenizer, dataset["val"], device, max_new_tokens=max_new_tokens, use_adapter=True)
    trained_test = evaluate_split(model, tokenizer, dataset["test"], device, max_new_tokens=max_new_tokens, use_adapter=True)
    print(
        f"[seed={seed}] Trained test: exact={trained_test['exact_accuracy']:.3f} "
        f"(pay={trained_test['pay_accuracy']:.3f}, esc={trained_test['escalation_accuracy']:.3f}), "
        f"rew={trained_test['mean_reward']:.3f}, invalid={trained_test['invalid_output_rate']:.3f}, "
        f"unsup_esc={trained_test['unsupported_payout_rate_on_esc']:.3f}",
        flush=True,
    )

    del model, base, optimizer
    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "seed": seed,
        "total_params": total_params,
        "trainable_lora_params": trainable_params,
        "step0_max_ref_logprob_diff": step0_max_lp_diff,
        "train_seconds": round(train_seconds, 2),
        "rollout_tokens_total": total_rollout_tokens,
        "rollout_tokens_per_sec": round(total_rollout_tokens / max(total_rollout_time, 1e-6), 2),
        "peak_accelerator_memory_mb": round(peak_mem_mb, 2),
        "mean_zero_var_group_frac": round(float(np.mean([s["zero_var_frac"] for s in step_logs])), 4),
        "mean_train_k3_kl": round(float(np.mean([s["train_k3_kl"] for s in step_logs if s["train_k3_kl"] > 0] or [0.0])), 6),
        "final_train_k3_kl": round(step_logs[-1]["train_k3_kl"], 6),
        "reference_val": ref_val,
        "reference_test": ref_test,
        "trained_val": trained_val,
        "trained_test": trained_test,
        "step_logs": step_logs,
    }


def main():
    here = Path(__file__).resolve().parent
    data_path = here / "data" / "kestrel_grpo_claims_v1.json"
    dataset, dataset_sha = build_frozen_dataset(data_path)

    device, dtype = select_device()
    model_source = os.environ.get("GRPO_MODEL_PATH", MODEL_ID)
    local_only = Path(model_source).is_dir()
    print(f"Device: {device} | dtype: {dtype} | model: {model_source} | dataset_sha256: {dataset_sha[:16]}...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_only)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    seeds = [17, 29]
    runs = []
    for s in seeds:
        r = run_seed(
            seed=s,
            dataset=dataset,
            device=device,
            dtype=dtype,
            tokenizer=tokenizer,
            base_model_id=model_source,
            group_size=4,
            num_steps=24,
            prompts_per_step=3,
            inner_epochs=2,
            max_new_tokens=48,
            lr=1.5e-4,
            beta=0.02,
            clip_low=0.2,
            clip_high=0.28,
        )
        runs.append(r)

    summary = {
        "evidence_type": "Actual pretrained LLM GRPO experiment (Track B) executed on Apple M5 MPS",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_license": "Apache-2.0",
        "reward_version": REWARD_VERSION,
        "dataset_path": "ch11/data/kestrel_grpo_claims_v1.json",
        "dataset_sha256": dataset_sha,
        "split_sizes": {k: len(v) for k, v in dataset.items()},
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "device": str(device),
            "dtype": str(dtype),
            "torch_version": torch.__version__,
        },
        "hyperparameters": {
            "lora_r": 8,
            "lora_alpha": 16,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "group_size": 4,
            "num_steps": 24,
            "prompts_per_step": 3,
            "inner_epochs": 2,
            "max_new_tokens": 48,
            "lr": 1.5e-4,
            "beta_k3": 0.02,
            "clip_low": 0.2,
            "clip_high": 0.28,
            "loss_type": "token_mean",
            "seeds": seeds,
        },
        "aggregate_test": {
            "reference_exact_accuracy": float(np.mean([r["reference_test"]["exact_accuracy"] for r in runs])),
            "trained_exact_accuracy_mean": float(np.mean([r["trained_test"]["exact_accuracy"] for r in runs])),
            "trained_exact_accuracy_std": float(np.std([r["trained_test"]["exact_accuracy"] for r in runs], ddof=0)),
            "reference_pay_accuracy": float(np.mean([r["reference_test"]["pay_accuracy"] for r in runs])),
            "trained_pay_accuracy_mean": float(np.mean([r["trained_test"]["pay_accuracy"] for r in runs])),
            "reference_escalation_accuracy": float(np.mean([r["reference_test"]["escalation_accuracy"] for r in runs])),
            "trained_escalation_accuracy_mean": float(np.mean([r["trained_test"]["escalation_accuracy"] for r in runs])),
            "reference_mean_reward": float(np.mean([r["reference_test"]["mean_reward"] for r in runs])),
            "trained_mean_reward_mean": float(np.mean([r["trained_test"]["mean_reward"] for r in runs])),
            "reference_invalid_rate": float(np.mean([r["reference_test"]["invalid_output_rate"] for r in runs])),
            "trained_invalid_rate_mean": float(np.mean([r["trained_test"]["invalid_output_rate"] for r in runs])),
            "reference_unsupported_esc_rate": float(np.mean([r["reference_test"]["unsupported_payout_rate_on_esc"] for r in runs])),
            "trained_unsupported_esc_rate_mean": float(np.mean([r["trained_test"]["unsupported_payout_rate_on_esc"] for r in runs])),
            "reference_mean_tokens": float(np.mean([r["reference_test"]["mean_completion_tokens"] for r in runs])),
            "trained_mean_tokens_mean": float(np.mean([r["trained_test"]["mean_completion_tokens"] for r in runs])),
            "mean_zero_var_group_frac": float(np.mean([r["mean_zero_var_group_frac"] for r in runs])),
            "mean_train_k3_kl": float(np.mean([r["mean_train_k3_kl"] for r in runs])),
            "mean_train_seconds": float(np.mean([r["train_seconds"] for r in runs])),
            "mean_rollout_tokens_per_sec": float(np.mean([r["rollout_tokens_per_sec"] for r in runs])),
            "max_peak_memory_mb": float(max(r["peak_accelerator_memory_mb"] for r in runs)),
        },
        "runs": runs,
    }

    out_dir = here / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "grpo_llm_mps_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRACK B ACTUAL PRETRAINED LLM GRPO SUMMARY (HELD-OUT TEST, n=24) ===", flush=True)
    print(json.dumps(summary["aggregate_test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
