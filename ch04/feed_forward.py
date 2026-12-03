"""Section 4.3: feed-forward networks. Activations, gated variants, parameter matching and expansion ratios."""
import sys, os, json, math, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from env_header import header
header("ch04 feed_forward.py")
import functools
import torch, torch.nn.functional as F
from kgpt import Config, FeedForward, train, wikitext_bytes
print = functools.partial(print, flush=True)
torch.manual_seed(0)
torch.set_num_threads(8)

tr, va = wikitext_bytes()
p = torch.bincount(tr, minlength=256).float(); p /= p.sum()
q = torch.bincount(va, minlength=256).float(); q /= q.sum()
print(f"unigram baseline (predict each byte from its training frequency): val loss {-(q * p.clamp_min(1e-12).log()).sum().item():.4f}\n")

# 1. The activation functions, at a few points.
xs = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
acts = {"ReLU": F.relu, "GELU (exact)": F.gelu, "GELU (tanh)": lambda t: F.gelu(t, approximate="tanh"), "SiLU / Swish": F.silu}
print(f"{'x':>14} " + " ".join(f"{v:>7.1f}" for v in xs.tolist()))
for n, f in acts.items():
    print(f"{n:>14} " + " ".join(f"{v:>7.3f}" for v in f(xs).tolist()))
grid = torch.linspace(-6, 6, 10001)
print(f"max |GELU exact - GELU tanh| on [-6, 6]: {(F.gelu(grid) - F.gelu(grid, approximate='tanh')).abs().max().item():.2e}")
print(f"most negative output: GELU {F.gelu(grid).min().item():.4f} at x={grid[F.gelu(grid).argmin()].item():.2f}, "
      f"SiLU {F.silu(grid).min().item():.4f} at x={grid[F.silu(grid).argmin()].item():.2f}\n")

# 2. Parameter matching: a gated FFN has three matrices, so it gets 2/3 of the hidden width.
d = 192
for name, kind, dff in [("classic, 4d", "gelu", 4 * d), ("SwiGLU, 4d", "swiglu", 4 * d), ("SwiGLU, 8d/3", "swiglu", 8 * d // 3)]:
    ff = FeedForward(Config(d=d, d_ff=dff, ffn=kind))
    print(f"{name:<14} hidden {dff:>4}: {sum(t.numel() for t in ff.parameters()):>8,} parameters, "
          f"{2 * sum(t.numel() for t in ff.parameters()):>8,} multiply-adds x2 per token")
print()

# 3. Train the same 6-layer model with each feed-forward design.
print("400 steps x 32 sequences of 128 bytes, 6 layers, d=192, pre-norm RMSNorm, lr 1e-3")
print(f"{'feed-forward':>22} | {'hidden':>6} | {'params':>9} | {'val loss':>8} | {'bits/byte':>9} | {'secs':>5}")
runs = [("ReLU, 2 matrices", "relu", 768), ("GELU, 2 matrices", "gelu", 768),
        ("GeGLU, 3 matrices", "geglu", 512), ("SwiGLU, 3 matrices", "swiglu", 512),
        ("SwiGLU, wide (more params)", "swiglu", 768), ("GELU, narrow (1d)", "gelu", 192)]
for name, kind, dff in runs:
    c = Config(d=d, n_layers=6, n_heads=6, d_ff=dff, ffn=kind)
    r = train(c, steps=400, lr=1e-3, warmup=50)
    print(f"{name:>22} | {dff:>6} | {r['params']:>9,} | {r['val']:8.4f} | {r['bpb']:9.3f} | {r['secs']:5.0f}")
print()

# 4. Expansion ratios and FFN share in published configs.
MODELS = ["gpt2", "HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen3-0.6B", "unsloth/gemma-3-1b-pt",
          "unsloth/Llama-3.2-1B-Instruct", "allenai/OLMo-2-0425-1B"]
print(f"{'model':<30} {'d':>5} {'ffn width':>9} {'ratio':>6} {'activation':>18} {'FFN share of block':>19}")
for m in MODELS:
    c = json.load(urllib.request.urlopen(f"https://huggingface.co/{m}/resolve/main/config.json", timeout=30))
    if c["model_type"] == "gpt2":
        dm, f, act, gated = c["n_embd"], c.get("n_inner") or 4 * c["n_embd"], c["activation_function"], False
        H = KV = c["n_head"]; hd = dm // H
    else:
        dm, f, gated = c["hidden_size"], c["intermediate_size"], True
        act = c.get("hidden_activation") or c.get("hidden_act")
        H, KV = c["num_attention_heads"], c["num_key_value_heads"]; hd = c.get("head_dim") or dm // H
    ffn = (3 if gated else 2) * dm * f
    attn = 2 * dm * H * hd + 2 * dm * KV * hd
    print(f"{m:<30} {dm:>5} {f:>9} {f / dm:>6.2f} {act + (' (gated)' if gated else ''):>18} {100 * ffn / (ffn + attn):>18.1f}%")
