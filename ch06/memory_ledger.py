"""Section 6.1: why one accelerator is never enough. A memory ledger for model states, activation memory
measured on the CPU with saved-tensor hooks (with and without recomputation), and the time arithmetic."""
import sys, os, time, json, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch06 memory_ledger.py")
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from kgpt import Config, GPT
torch.set_num_threads(8)
torch.manual_seed(0)

# 1. Model states. Shapes from each repository's config.json (405B from Table 3 of the Llama 3 report).
def n_params(h, L, heads, kv, ff, V, tie):
    hd = h // heads
    attn = h * h + 2 * h * kv * hd + h * h           # q, k, v, o
    mlp = 3 * h * ff                                  # gate, up, down
    return V * h * (1 if tie else 2) + L * (attn + mlp + 2 * h) + h

models = {}
from huggingface_hub import hf_hub_download
for name, repo in [("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M"), ("Llama-3.2-1B", "unsloth/Llama-3.2-1B"),
                   ("Llama-3.1-8B", "unsloth/Meta-Llama-3.1-8B"), ("Llama-3.1-70B", "unsloth/Meta-Llama-3.1-70B")]:
    c = json.load(open(hf_hub_download(repo, "config.json")))
    models[name] = (c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"],
                    c["intermediate_size"], c["vocab_size"], c.get("tie_word_embeddings", False))
models["Llama-3.1-405B"] = (16384, 126, 128, 8, 53248, 128000, False)

GB = 1e9
print("1. Model states for training with AdamW in mixed precision (bytes per parameter: bf16 weights 2,")
print("   bf16 gradients 2, fp32 master weights 4, fp32 Adam moments 4 + 4 = 16), against an 80 GB accelerator")
print(f"   {'model':<15} | {'params':>8} | {'bf16 weights':>12} | {'gradients':>9} | {'optimizer':>9} | {'total states':>12} | {'80 GB devices':>13}")
for name, cfg in models.items():
    N = n_params(*cfg)
    w, g, o = 2 * N, 2 * N, 12 * N
    print(f"   {name:<15} | {N / 1e9:7.2f}B | {w / GB:9.1f} GB | {g / GB:6.1f} GB | {o / GB:6.0f} GB | {(w + g + o) / GB:9.0f} GB | {math.ceil((w + g + o) / (80 * GB)):13d}")

# 2. Activation memory, measured: bytes of every tensor autograd saves for the backward pass (unique storages).
def saved_bytes(model, x, y):
    seen = {}
    def pack(t):
        s = t.untyped_storage()
        seen[s.data_ptr()] = s.nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    loss.backward()
    return sum(seen.values())

class Recompute(nn.Module):
    """Wrap a block so that only its input is kept; everything inside is recomputed during backward."""
    def __init__(self, b):
        super().__init__(); self.b = b
    def forward(self, x, rope=None, cache=None):
        return checkpoint(self.b, x, rope, cache, use_reentrant=False)

def make(L, recompute=False):
    torch.manual_seed(0)
    m = GPT(Config(vocab=8192, d=256, n_layers=L, n_heads=4, n_kv=2, d_ff=688, ctx=4096))
    if recompute:
        m.blocks = nn.ModuleList([Recompute(b) for b in m.blocks])
    return m

h = 256
print("\n2. Activation memory measured on this CPU (float32, batch 1, d=256, 4 heads, SwiGLU 688, vocab 8,192)")
print("   per layer = (saved bytes with 6 layers - with 2 layers) / 4; 'sbh units' = bytes / (seq x batch x hidden x 4 bytes)")
print(f"   {'seq':>5} | {'per layer':>10} | {'sbh units':>9} | {'outside layers':>14} | {'per layer, recompute':>20} | {'fwd+bwd':>8} | {'with recompute':>14}")
for T in [256, 512, 1024, 2048]:
    x = torch.randint(0, 8192, (1, T)); y = torch.randint(0, 8192, (1, T))
    a2, a6 = saved_bytes(make(2), x, y), saved_bytes(make(6), x, y)
    r2, r6 = saved_bytes(make(2, True), x, y), saved_bytes(make(6, True), x, y)
    per, per_r = (a6 - a2) / 4, (r6 - r2) / 4
    times = {}
    for lab, rc in [("plain", False), ("recompute", True)]:
        m = make(6, rc); best = 1e9
        for _ in range(3):
            t = time.perf_counter()
            F.cross_entropy(m(x).flatten(0, 1), y.flatten()).backward()
            best = min(best, time.perf_counter() - t)
        times[lab] = best
    print(f"   {T:5d} | {per / 1e6:7.2f} MB | {per / (T * h * 4):9.1f} | {(a2 - 2 * per) / 1e6:11.1f} MB | {per_r / 1e6:17.2f} MB |"
          f" {times['plain']:6.3f} s | {times['recompute']:7.3f} s ({times['recompute'] / times['plain'] - 1:+.0%})")

# 3. The same arithmetic at scale, with the Korthikanti et al. (2022) count in 16-bit: sbh(34 + 5as/h) bytes per layer.
print("\n3. Activations for one 8,192-token sequence in 16-bit, from the per-layer formula sbh(34 + 5as/h)")
print(f"   {'model':<15} | {'layers':>6} | {'formula, scores stored':>22} | {'fused attention (no s^2 term)':>29} | {'full recompute (2sbh kept)':>26}")
s, b = 8192, 1
for name in ["Llama-3.2-1B", "Llama-3.1-8B", "Llama-3.1-70B"]:
    hh, L, a = models[name][0], models[name][1], models[name][2]
    full = L * s * b * hh * (34 + 5 * a * s / hh)
    fused = L * s * b * hh * 34
    rec = L * 2 * s * b * hh
    print(f"   {name:<15} | {L:6d} | {full / GB:19.0f} GB | {fused / GB:26.1f} GB | {rec / GB:23.2f} GB")

# 4. Time. Measure this CPU on a training step of the 5M-parameter Chapter 5 model, then scale.
torch.manual_seed(0)
m = GPT(Config(vocab=8192, d=256, n_layers=4, n_heads=4, n_kv=2, d_ff=688, ctx=256))
opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
x = torch.randint(0, 8192, (16, 256)); y = torch.randint(0, 8192, (16, 256))
best = 1e9
for i in range(8):
    t = time.perf_counter()
    F.cross_entropy(m(x).flatten(0, 1), y.flatten()).backward(); opt.step(); opt.zero_grad()
    if i >= 2:
        best = min(best, time.perf_counter() - t)
cpu = 6 * m.n_params() * x.numel() / best
print(f"\n4. Time to train, at C = 6ND FLOPs. This CPU, measured: {cpu / 1e9:.0f} GFLOP/s on a 5M-parameter model")
print("   (best of 6 steps). Accelerator: 400 TFLOP/s achieved, the middle of the 380-430 per GPU in the Llama 3 report.")
runs = [("SmolLM2-135M, 2T tokens", 6 * n_params(*models["SmolLM2-135M"]) * 2e12),
        ("Llama-3.1-8B, 15T tokens", 6 * n_params(*models["Llama-3.1-8B"]) * 15e12),
        ("Llama 3 405B (reported)", 3.8e25)]
def dur(sec):
    return f"{sec / 3.15e7:,.0f} years" if sec > 3.15e7 * 2 else (f"{sec / 86400:,.1f} days" if sec > 86400 else f"{sec / 3600:,.1f} hours")
print(f"   {'run':<26} | {'FLOPs':>8} | {'this CPU':>14} | {'1 accelerator':>14} | {'1,024 of them':>14} | {'16,384 of them':>14}")
for lab, C in runs:
    print(f"   {lab:<26} | {C:8.1e} | {dur(C / cpu):>14} | {dur(C / 4e14):>14} | {dur(C / 4e14 / 1024):>14} | {dur(C / 4e14 / 16384):>14}")
