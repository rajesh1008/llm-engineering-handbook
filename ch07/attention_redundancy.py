"""Section 7.7: removing redundant attention. (1) For every block of SmolLM2-135M, how much the attention sublayer and
the feed-forward sublayer each change the residual stream (1 - cosine of the stream before and after), on calibration
text. (2) Remove the k least important attention sublayers, or the k least important feed-forward sublayers, or k whole
blocks, and compare quality. (3) A copying test that needs attention: random token strings shown twice, scored on the
second copy. (4) What removing attention saves in the KV cache."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 attention_redundancy.py")
import torch, torch.nn as nn, copy
import evalkit as E
torch.manual_seed(0); torch.set_num_threads(8)

base, tok = E.load(E.SMOL)
sets = E.eval_sets(tok)
ref = E.ref_logprobs(base, sets["kl"])
L = len(base.model.layers)

acc = {"attn": [0.0] * L, "mlp": [0.0] * L, "block": [0.0] * L}; cnt = [0] * L
cur = {}
def cos_gap(a, b):
    return (1 - nn.functional.cosine_similarity(a.reshape(-1, a.size(-1)), b.reshape(-1, b.size(-1)), dim=-1)).sum().item()
hooks = []
for i, blk in enumerate(base.model.layers):
    def pre(mod, args, kwargs, i=i):
        cur["h"] = args[0] if args else kwargs["hidden_states"]
    def at(mod, args, kwargs, out, i=i):
        cur["a"] = out[0]
    def ml(mod, args, out, i=i):
        h, a = cur["h"], cur["a"]; h1 = h + a; h2 = h1 + out
        acc["attn"][i] += cos_gap(h, h1); acc["mlp"][i] += cos_gap(h1, h2); acc["block"][i] += cos_gap(h, h2)
        cnt[i] += h.shape[0] * h.shape[1]
    hooks += [blk.register_forward_pre_hook(pre, with_kwargs=True), blk.self_attn.register_forward_hook(at, with_kwargs=True),
              blk.mlp.register_forward_hook(ml)]
with torch.no_grad():
    for j in range(0, len(sets["calib"]), 4): base(sets["calib"][j:j + 4], use_cache=False)
for h in hooks: h.remove()
imp = {k: [v[i] / cnt[i] for i in range(L)] for k, v in acc.items()}

print("1. How much each sublayer changes the residual stream: mean (1 - cosine) before vs after, calibration text")
print(f"   {'block':>5} | {'attention':>9} | {'feed-forward':>12} | {'whole block':>11}")
for i in range(L):
    print(f"   {i:5d} | {imp['attn'][i]:9.4f} | {imp['mlp'][i]:12.4f} | {imp['block'][i]:11.4f}")
print(f"   mean    | {sum(imp['attn']) / L:9.4f} | {sum(imp['mlp']) / L:12.4f} | {sum(imp['block']) / L:11.4f}")


class ZeroAttn(nn.Module):
    def forward(self, hidden_states, *a, **k):
        return torch.zeros_like(hidden_states), None

class ZeroMLP(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)

def lowest(kind, k):
    return sorted(sorted(range(L), key=lambda i: imp[kind][i])[:k])

def variant(kind, k):
    m = copy.deepcopy(base); idx = lowest(kind, k)
    if kind == "block": E.drop_blocks(m, idx)
    for i in (idx if kind != "block" else []):
        if kind == "attn": m.model.layers[i].self_attn = ZeroAttn()
        else: m.model.layers[i].mlp = ZeroMLP()
    return m, idx

# A copying test. 48 random token ids from the common part of the vocabulary, then the same 48 again.
g = torch.Generator().manual_seed(0)
seq = torch.randint(1000, 20000, (32, 48), generator=g)
copy_x = torch.cat([seq, seq], 1)
@torch.no_grad()
def copy_acc(m):
    pred = m(copy_x, use_cache=False).logits.argmax(-1)[:, 48:-1]
    return (pred == copy_x[:, 49:]).float().mean().item()

print("\n2. Remove the k lowest-scoring attention sublayers, feed-forward sublayers, or whole blocks (no recovery)")
print("   " + E.HEAD + " | copy acc | removed")
print("   " + E.row("baseline", base, E.measure(base, tok, ref, sets)) + f" | {copy_acc(base):8.1%} |")
for k in (4, 8, 12):
    for kind, label in (("attn", "attention"), ("mlp", "feed-forward"), ("block", "whole blocks")):
        m, idx = variant(kind, k)
        print("   " + E.row(f"k={k:2d} {label}", m, E.measure(m, tok, ref, sets)) + f" | {copy_acc(m):8.1%} | {idx}", flush=True)
        del m

kv = 2 * 3 * 64 * 2
print(f"\n3. KV cache: {kv * L} bytes per token in bf16 with attention in all {L} blocks; "
      f"{kv * (L - 8)} ({(L - 8) / L:.0%}) with 8 attention sublayers removed; at 2,048 tokens x 32 sequences: "
      f"{kv * L * 2048 * 32 / 1e6:.0f} MB vs {kv * (L - 8) * 2048 * 32 / 1e6:.0f} MB")
