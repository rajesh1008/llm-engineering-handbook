"""Section 4.7: from the GPT-2 recipe to a 2026-style block, one change at a time, at matched size.
Then: what each position scheme does when the text is longer than anything seen in training."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from env_header import header
header("ch04 then_and_now.py")
import functools
from dataclasses import replace
import torch, torch.nn.functional as F
from kgpt import Config, train, wikitext_bytes, batch
print = functools.partial(print, flush=True)
torch.set_num_threads(8)

# The ladder. Each rung keeps every earlier change and adds one more. d=192, 6 layers, 6 heads of width 32.
gpt2 = Config(d=192, n_layers=6, n_heads=6, d_ff=768, ctx=128, norm="layer", ffn="gelu", pos="learned", bias=True)
ladder = [("GPT-2 recipe (LayerNorm, GELU 4d, learned pos, biases)", gpt2)]
ladder.append(("+ RMSNorm instead of LayerNorm", replace(ladder[-1][1], norm="rms")))
ladder.append(("+ SwiGLU at 8/3 d (same FFN parameters)", replace(ladder[-1][1], ffn="swiglu", d_ff=512)))
ladder.append(("+ RoPE instead of a learned position table", replace(ladder[-1][1], pos="rope")))
ladder.append(("+ no bias terms", replace(ladder[-1][1], bias=False)))
ladder.append(("+ GQA, 2 KV heads for 6 query heads", replace(ladder[-1][1], n_kv=2)))
ladder.append(("+ QK-norm", replace(ladder[-1][1], qk_norm=True)))

def kv_bytes_per_token(c):                     # bf16 keys and values, every layer
    return 2 * c.n_layers * (c.n_kv or c.n_heads) * c.hd * 2

print("400 steps x 32 x 128 bytes of WikiText-103, lr 1e-3, 50-step warm-up, cosine decay, clipping 1.0")
print(f"{'rung':>56} | {'params':>9} | {'KV B/token':>10} | {'val loss':>8} | {'bits/byte':>9} | {'secs':>5}")
models = {}
for name, c in ladder:
    r = train(c, steps=400, lr=1e-3, warmup=50, seed=0)
    models[name] = r["model"]
    print(f"{name:>56} | {r['params']:>9,} | {kv_bytes_per_token(c):>10,} | {r['val']:8.4f} | {r['bpb']:9.3f} | {r['secs']:5.0f}")

# Longer than training: every model saw 128-byte windows. Score 256-byte windows, split by position.
_, val = wikitext_bytes()
nope = train(replace(ladder[-1][1], pos="none"), steps=400, lr=1e-3, warmup=50, seed=0)
print(f"\n(extra model for the next table: the last rung with no position information at all, val loss {nope['val']:.4f})")

@torch.no_grad()
def by_position(m, T=256, n=20, B=16):
    g = torch.Generator().manual_seed(99)
    m.eval()
    tot = torch.zeros(T)
    for _ in range(n):
        x, y = batch(val, B, T, g)
        tot += F.cross_entropy(m(x).flatten(0, 1), y.flatten(), reduction="none").view(B, T).mean(0)
    tot /= n
    return tot[:128].mean().item(), tot[128:].mean().item()

print("\nloss on 256-byte windows, trained on 128 (positions 0-127 seen in training, 128-255 never seen)")
print(f"{'position scheme':>30} | {'pos 0-127':>9} | {'pos 128-255':>11}")
for label, m in [("learned table (GPT-2 recipe)", models[ladder[0][0]]), ("RoPE, base 10,000 (last rung)", models[ladder[-1][0]]),
                 ("none (NoPE)", nope["model"])]:
    try:
        a, b = by_position(m)
        print(f"{label:>30} | {a:9.4f} | {b:11.4f}")
    except Exception as e:
        print(f"{label:>30} | cannot run: {type(e).__name__}: {str(e)[:60]}")
