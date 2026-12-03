"""Section 4.8: refinements that matter most for small models.
1. Tied embeddings: what share of real small models the embedding table is (configs and checkpoint metadata).
2. Block sharing (MobileLLM-LS style): reuse each block twice for depth without parameters.
3. Sliding-window attention with interleaved global layers: quality by position, and cache size."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from env_header import header
header("ch04 small_refinements.py")
import functools
from dataclasses import replace
import torch, torch.nn.functional as F
from huggingface_hub import get_safetensors_metadata
from transformers import AutoConfig
from kgpt import Config, train, wikitext_bytes, batch
print = functools.partial(print, flush=True)
torch.set_num_threads(8)

# 1. Embeddings as a share of the model.
repos = ["HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen3-0.6B", "unsloth/gemma-3-1b-pt",
         "unsloth/Llama-3.2-1B", "HuggingFaceTB/SmolLM3-3B", "mistralai/Mistral-7B-v0.1"]
print("== 1. The embedding table in published checkpoints (unique parameters, from the safetensors header)")
print(f"{'model':>16} | {'vocab':>7} | {'width':>5} | {'tied':>5} | {'one table':>11} | {'unique params':>13} | {'table share':>11} | {'table = blocks':>14}")
for r in repos:
    c = AutoConfig.from_pretrained(r)              # resolved config: library defaults filled in
    sm = get_safetensors_metadata(r)
    tensors = {n: t for fm in sm.files_metadata.values() for n, t in fm.tensors.items()}
    total = sum(sm.parameter_count.values())
    V, d, tied, L = c.vocab_size, c.hidden_size, c.tie_word_embeddings, c.num_hidden_layers
    if tied and "lm_head.weight" in tensors:       # some tied checkpoints still store a copy of the head
        total -= V * d
    per_block = (total - V * d * (1 if tied else 2) - d) / L
    print(f"{r.split('/')[1]:>16} | {V:>7,} | {d:>5,} | {str(tied):>5} | {V * d:>11,} | {total:>13,} | {100 * V * d / total:10.1f}% | {V * d / per_block:14.1f}")

# 2. Depth from repetition. Same width; compare unique blocks with blocks applied twice in a row.
print("\n== 2. Block sharing: each block applied twice in a row (400 steps, d=192, lr 1e-3)")
print(f"{'design':>34} | {'params':>9} | {'block applications':>18} | {'val loss':>8} | {'secs':>5}")
base = Config(d=192, n_layers=3, n_heads=6, d_ff=512)
for label, c in [("3 unique blocks", base), ("3 blocks, each applied twice", replace(base, share_blocks=2)),
                 ("6 unique blocks", replace(base, n_layers=6))]:
    r = train(c, steps=400, lr=1e-3, warmup=50)
    print(f"{label:>34} | {r['params']:>9,} | {c.n_layers * c.share_blocks:>18} | {r['val']:8.4f} | {r['secs']:5.0f}")

# 3. Sliding windows. Train on 256-byte windows (batch 16, so the same bytes per step as before).
_, val = wikitext_bytes()

@torch.no_grad()
def by_position(m, T=256, n=20, B=16):
    g = torch.Generator().manual_seed(99)
    m.eval()
    tot = torch.zeros(T)
    for _ in range(n):
        x, y = batch(val, B, T, g)
        tot += F.cross_entropy(m(x).flatten(0, 1), y.flatten(), reduction="none").view(B, T).mean(0)
    tot /= n
    return [tot[a:b].mean().item() for a, b in [(0, 32), (32, 128), (128, 256)]], tot.mean().item()

def cache_entries(c, T):                       # cached key-value positions summed over layers, one sequence of T tokens
    tot = 0
    for i in range(c.n_layers):
        local = c.window and not (c.local_every and (i + 1) % c.local_every == 0)
        tot += min(T, c.window) if local else T
    return tot

print("\n== 3. Sliding-window attention, 6 layers, trained on 256-byte windows (400 steps x 16 sequences)")
print(f"{'attention pattern':>36} | {'pos 0-31':>8} | {'pos 32-127':>10} | {'pos 128-255':>11} | {'all':>6} | {'cache at 256':>12} | {'cache at 32k':>12}")
full = Config(d=192, n_layers=6, n_heads=6, d_ff=512, ctx=256)
for label, c in [("full causal, every layer", full), ("window 32, every layer", replace(full, window=32)),
                 ("window 32, layer 6 global (5:1)", replace(full, window=32, local_every=6)),
                 ("window 32, layers 3, 6 global (2:1)", replace(full, window=32, local_every=3))]:
    r = train(c, steps=400, B=16, lr=1e-3, warmup=50)
    parts, allpos = by_position(r["model"])
    rel = lambda T: f"{100 * cache_entries(c, T) / cache_entries(full, T):.0f}%"
    print(f"{label:>36} | {parts[0]:8.4f} | {parts[1]:10.4f} | {parts[2]:11.4f} | {allpos:6.4f} | {rel(256):>12} | {rel(32768):>12}")

# What the same pattern means for a real checkpoint: Gemma 3 1B's own config.
g = AutoConfig.from_pretrained("unsloth/gemma-3-1b-pt")
types = g.layer_types
n_local = sum(t == "sliding_attention" for t in types)
print(f"\nGemma 3 1B config: {g.num_hidden_layers} layers, layer_types {n_local} sliding + {len(types) - n_local} full, "
      f"sliding_window {g.sliding_window}, {g.num_key_value_heads} KV head(s) of width {g.head_dim}")
per_pos = 2 * g.num_key_value_heads * g.head_dim * 2          # bf16 K and V, one layer, one position
for T in [4096, 32768, 131072]:
    full_b = len(types) * T * per_pos
    mixed_b = (n_local * min(T, g.sliding_window) + (len(types) - n_local) * T) * per_pos
    print(f"  KV cache for one {T:>7,}-token sequence: all layers global {full_b / 2**20:8.1f} MiB | as configured {mixed_b / 2**20:7.1f} MiB "
          f"({100 * mixed_b / full_b:.0f}%)")
