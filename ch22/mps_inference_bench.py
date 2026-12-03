#!/usr/bin/env python3
"""
Chapter 22 Track B Lab (Apple M5 MPS — Real Pretrained LLM Serving Benchmark):
Benchmarks Qwen/Qwen2.5-0.5B-Instruct (bfloat16, pinned local cache) across
batch sizes B in {1, 4, 8, 16} with 256-token prefill + 32-token autoregressive
decode using exact torch.mps.synchronize() timing to measure real:
  - Time To First Token (TTFT, ms)
  - Time Per Output Token (TPOT, ms/tok)
  - Aggregate decode throughput (tokens/s)
  - Peak allocated MPS memory (MB)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = (
    Path(__file__).resolve().parents[3]
    / "07-experiments/hf_cache/Qwen2.5-0.5B-Instruct"
)


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), local_files_only=True, dtype=dtype
    ).to(device)
    model.eval()

    prompt_len = 256
    decode_steps = 32
    vocab = model.config.vocab_size
    base_ids = torch.randint(100, min(vocab, 20000), (1, prompt_len), device=device, dtype=torch.long)

    # Warmup
    with torch.no_grad():
        _ = model(base_ids, use_cache=True)
    sync(device)

    results = []
    for bsz in [1, 4, 8, 16]:
        inp = base_ids.repeat(bsz, 1)
        if device == "mps":
            torch.mps.empty_cache()
        sync(device)

        with torch.no_grad():
            # Measure Prefill (TTFT)
            t0 = time.perf_counter()
            out = model(inp, use_cache=True)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            past = out.past_key_values
            sync(device)
            ttft_ms = 1000.0 * (time.perf_counter() - t0)

            # Measure Autoregressive Decode (31 additional tokens using KV cache)
            t1 = time.perf_counter()
            for _ in range(decode_steps - 1):
                out = model(next_tok, past_key_values=past, use_cache=True)
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                past = out.past_key_values
            sync(device)
            dec_s = time.perf_counter() - t1

        tpot_ms = 1000.0 * dec_s / (decode_steps - 1)
        decode_tps = (bsz * (decode_steps - 1)) / dec_s
        mem_mb = (torch.mps.current_allocated_memory() / (1024 ** 2)) if device == "mps" else 0.0

        results.append({
            "batch_size": bsz,
            "prompt_len": prompt_len,
            "decode_tokens": decode_steps,
            "ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round(tpot_ms, 2),
            "decode_throughput_tok_s": round(decode_tps, 1),
            "mps_allocated_mb": round(mem_mb, 1),
        })

    payload = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "device": device,
        "dtype": str(dtype),
        "benchmarks": results,
    }
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mps_inference_bench_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
