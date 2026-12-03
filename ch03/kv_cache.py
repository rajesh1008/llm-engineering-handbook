"""The KV cache: same tokens, far less work, and a memory bill that grows with every token."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch03 kv_cache.py")
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(8)

class CachedAttention(nn.Module):
    def __init__(self, d, H):
        super().__init__()
        self.H, self.hd = H, d // H
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.rows_projected = 0                      # how many token positions went through W_qkv
    def forward(self, x, cache=None):
        B, T, d = x.shape
        self.rows_projected += B * T
        q, k, v = (t.view(B, T, self.H, self.hd).transpose(1, 2) for t in self.qkv(x).split(d, -1))
        if cache is not None:                        # append new keys/values to the stored ones
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2); v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        # a single new query may see every cached key, so causal masking is only needed in prefill
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        return self.o(y.transpose(1, 2).reshape(B, T, d))

class TinyDecoder(nn.Module):
    def __init__(self, V=500, d=128, H=4, L=4):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, d), nn.Embedding(1024, d)
        self.layers = nn.ModuleList(CachedAttention(d, H) for _ in range(L))
        self.head = nn.Linear(d, V, bias=False)
    def forward(self, ids, caches=None, start=0):
        x = self.emb(ids) + self.pos(torch.arange(start, start + ids.shape[1]))
        for i, layer in enumerate(self.layers):
            x = x + layer(x, None if caches is None else caches[i])
        return self.head(x)

@torch.no_grad()
def generate(m, prompt, n, use_cache):
    ids = prompt.clone()
    if not use_cache:
        for _ in range(n):
            nxt = m(ids)[:, -1].argmax(-1, keepdim=True); ids = torch.cat([ids, nxt], 1)
        return ids
    caches = [dict() for _ in m.layers]
    logits = m(ids, caches)                          # prefill: whole prompt at once
    for _ in range(n):
        nxt = logits[:, -1].argmax(-1, keepdim=True); ids = torch.cat([ids, nxt], 1)
        logits = m(nxt, caches, start=ids.shape[1] - 1)   # decode: one new token per step
    return ids

m = TinyDecoder().eval()
prompt = torch.randint(0, 500, (1, 20))
for use_cache in [False, True]:
    for l in m.layers: l.rows_projected = 0
    t = time.perf_counter(); out = generate(m, prompt, 200, use_cache); dt = time.perf_counter() - t
    print(f"tiny decoder, use_cache={use_cache!s:5}: {dt*1000:7.1f} ms, rows through W_qkv per layer = {m.layers[0].rows_projected:,}")
    if use_cache: same = torch.equal(out, ref)
    ref = out
print("identical generated tokens with and without cache:", same)

from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tok("Kestrel claim note: water entered the ground floor after heavy rain and", return_tensors="pt")
print()
outs = {}
for use_cache in [False, True]:
    t = time.perf_counter()
    with torch.no_grad():
        outs[use_cache] = gpt2.generate(**ids, max_new_tokens=300, do_sample=False, use_cache=use_cache,
                                        pad_token_id=tok.eos_token_id)
    print(f"GPT-2 small, 300 new tokens, use_cache={use_cache!s:5}: {time.perf_counter() - t:6.2f} s")
print("same text:", torch.equal(outs[False], outs[True]))

# Memory: bytes of cache per token = 2 (K and V) x layers x kv_heads x head_dim x bytes per number
print("\nKV cache size, 16-bit, one sequence:")
cfgs = {"GPT-2 small (12 L, 12 KV heads x 64)": (12, 12, 64),
        "Llama-3.2-1B (16 L, 8 KV heads x 64)": (16, 8, 64),
        "Qwen3-0.6B (28 L, 8 KV heads x 128)": (28, 8, 128)}
lens = [1_024, 8_192, 32_768, 131_072]
print(f"{'model':38}" + "".join(f"{n:>11,}" for n in lens))
for name, (L, kv, hd) in cfgs.items():
    per_tok = 2 * L * kv * hd * 2
    print(f"{name:38}" + "".join(f"{per_tok * n / 2**30:>9.2f}Gi" for n in lens))

# Why decode is memory-bound: arithmetic per byte moved, Llama-3.2-1B-like shapes, batch 1
P, L, H, kv, hd = 1.24e9, 16, 32, 8, 64
print("\none decode step, batch 1, 16-bit (Llama-3.2-1B shapes):")
print(f"{'context':>8} | {'weights read':>12} | {'cache read':>10} | {'FLOPs':>9} | FLOPs per byte")
for T in [1_000, 8_000, 32_000, 128_000]:
    w_bytes, c_bytes = 2 * P, 2 * L * kv * hd * T * 2
    flops = 2 * P + 4 * L * H * hd * T            # matmuls with weights + QK^T and AV
    print(f"{T:>8,} | {w_bytes/1e9:9.2f} GB | {c_bytes/1e9:7.2f} GB | {flops/1e9:6.1f} G | {flops/(w_bytes+c_bytes):6.2f}")

# Decode-step latency on this CPU grows with the cache, even though only one token is new
layer = CachedAttention(1024, 16).eval()
print("\none attention layer (d=1024, 16 heads), time per decode step vs cache length on this CPU:")
for T in [512, 2048, 8192, 32768]:
    cache = {"k": torch.randn(1, 16, T, 64), "v": torch.randn(1, 16, T, 64)}
    x = torch.randn(1, 1, 1024)
    with torch.no_grad():
        for _ in range(3): layer(x, dict(cache))
        t = time.perf_counter()
        for _ in range(20): layer(x, dict(cache))
    print(f"  cache {T:>6,} tokens: {(time.perf_counter() - t) / 20 * 1000:6.2f} ms")
