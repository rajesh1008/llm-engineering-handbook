"""Section 7.1: why decoding is limited by bytes, not FLOPs. (1) The arithmetic for a Llama-3.1-8B-shaped model:
weight and KV-cache bytes per generated token and the memory-bound floor on latency, for three weight formats.
(2) Measured on the box CPU: tokens per second for SmolLM2-135M and Qwen2.5-0.5B at batch 1 and larger, in float32
and bfloat16, against the bytes each step must read."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 why_compress.py")
import torch
from transformers import AutoModelForCausalLM
torch.set_num_threads(8)

# 1. Arithmetic. Llama-3.1-8B shapes from its config.json (Listing 6.1): 32 layers, 8 KV heads, head dim 128.
L, KV, HD, N = 32, 8, 128, 8.03e9
BW = 3.0e12          # ASSUMED accelerator memory bandwidth, bytes/s: an assumption, replace with your device's figure
print("1. Llama-3.1-8B-shaped model: bytes read per decoding step and the memory-bandwidth floor on time per token")
print(f"   (assumed memory bandwidth {BW / 1e12:.0f} TB/s; one step reads every weight once plus the whole KV cache of every sequence in the batch)")
kv_tok = 2 * L * KV * HD * 2
print(f"   KV cache per token in bf16: 2 x {L} layers x {KV} heads x {HD} x 2 bytes = {kv_tok / 1024:.0f} KiB")
print(f"   {'weights':>8} | {'weight GB':>9} | {'batch':>5} | {'context':>7} | {'KV GB':>6} | {'bytes/step GB':>13} | {'floor ms/token':>14} | {'floor tokens/s/seq':>18} | {'floor tokens/s total':>20}")
for fmt, bpp in (("bf16", 2.0), ("int8", 1.0), ("int4", 0.5)):
    for batch, ctx in ((1, 2048), (32, 2048), (32, 16384)):
        w = N * bpp / 1e9
        kv = batch * ctx * kv_tok / 1e9
        t = (w + kv) * 1e9 / BW
        print(f"   {fmt:>8} | {w:9.1f} | {batch:5d} | {ctx:7d} | {kv:6.1f} | {w + kv:13.1f} | {t * 1e3:14.2f} | {1 / t:18.0f} | {batch / t:20.0f}")

# 2. Measured. Greedy decoding with a KV cache; time per step after a warm-up, best of several runs.
def bench(name, dtype, batch, steps=24, prompt=64):
    m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).eval()
    nbytes = sum(p.numel() * p.element_size() for p in m.parameters())
    ids = torch.randint(100, 5000, (batch, prompt))
    best = 1e9
    with torch.no_grad():
        for _ in range(3):
            out = m(ids, use_cache=True); past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            for _ in range(2):                                   # warm-up steps
                out = m(nxt, past_key_values=past, use_cache=True); past = out.past_key_values; nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            t0 = time.perf_counter()
            for _ in range(steps):
                out = m(nxt, past_key_values=past, use_cache=True); past = out.past_key_values; nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            best = min(best, (time.perf_counter() - t0) / steps)
    return nbytes, best

print("\n2. Measured on the box CPU (8 threads): greedy decoding steps with a KV cache, prompt 64 tokens, best of 3")
print(f"   {'model':>14} | {'dtype':>8} | {'weights MB':>10} | {'batch':>5} | {'ms/step':>8} | {'tokens/s total':>14} | {'implied GB/s (weights / step time)':>34}")
for name in ("HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B"):
    for dt, dn in ((torch.float32, "float32"), (torch.bfloat16, "bfloat16")):
        for batch in (1, 4, 16, 64):
            nb, t = bench(name, dt, batch)
            print(f"   {name.split('/')[1]:>14} | {dn:>8} | {nb / 1e6:10.0f} | {batch:5d} | {t * 1e3:8.1f} | {batch / t:14.1f} | {nb / t / 1e9:34.1f}")
