"""Grouped-query attention: fewer key/value heads, a smaller cache, and what it costs a trained model."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch03 gqa.py")
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(8)

class GroupedQueryAttention(nn.Module):
    def __init__(self, d, n_heads, n_kv_heads):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.H, self.KV, self.hd = n_heads, n_kv_heads, d // n_heads
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * n_kv_heads * self.hd, bias=False)   # smaller than d x 2d
        self.o = nn.Linear(d, d, bias=False)
    def forward(self, x, cache=None):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.H, self.hd).transpose(1, 2)
        k, v = (t.view(B, T, self.KV, self.hd).transpose(1, 2) for t in self.kv(x).chunk(2, -1))
        if cache is not None:
            if "k" in cache: k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v                   # the cache holds only KV heads
        rep = self.H // self.KV                             # each KV head serves `rep` query heads
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        return self.o(y.transpose(1, 2).reshape(B, T, -1))

def decode_attend(q, k, v, grouped):
    """One new query per head against a cache of KV heads. q: (1, H, 1, hd); k, v: (1, KV, T, hd)."""
    H, KV = q.shape[1], k.shape[1]
    if not grouped:                                  # naive: copy each KV head rep times, then attend
        k, v = k.repeat_interleave(H // KV, 1), v.repeat_interleave(H // KV, 1)
        return F.scaled_dot_product_attention(q, k, v)
    qg = q.view(1, KV, H // KV, -1)                  # grouped: the rep query heads of a group share one K/V read
    return F.scaled_dot_product_attention(qg, k, v).view(1, H, 1, -1)

def bench(fn, n=30):
    for _ in range(3): fn()
    t = time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter() - t) / n * 1000

d, H, T = 1024, 16, 32_768
print(f"d_model={d}, {H} query heads, head dim {d // H}; decode attention over a {T:,}-token cache")
print(f"{'KV heads':>8} | {'name':>4} | {'attn params':>11} | {'cache bytes/token/layer':>23} | {'naive repeat':>12} | {'grouped read':>12}")
q = torch.randn(1, H, 1, d // H)
for kv in [16, 8, 4, 2, 1]:
    m = GroupedQueryAttention(d, H, kv)
    name = "MHA" if kv == H else ("MQA" if kv == 1 else "GQA")
    k, v = torch.randn(1, kv, T, d // H), torch.randn(1, kv, T, d // H)
    assert torch.allclose(decode_attend(q, k, v, False), decode_attend(q, k, v, True), atol=1e-5)
    with torch.no_grad():
        t_naive, t_group = bench(lambda: decode_attend(q, k, v, False)), bench(lambda: decode_attend(q, k, v, True))
    print(f"{kv:>8} | {name:>4} | {sum(p.numel() for p in m.parameters()):>11,} | {2 * kv * (d // H) * 2:>23,} | {t_naive:9.2f} ms | {t_group:9.2f} ms")
print("(naive and grouped paths give identical outputs; checked with allclose)")

# Converting a trained multi-head model: mean-pool GPT-2's key and value heads into groups
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("gpt2")
text = open(os.path.join(os.path.dirname(__file__), "data", "eval_text.txt")).read()
ids = tok(text, return_tensors="pt").input_ids[:, :1024]

def perplexity(model):
    with torch.no_grad():
        return torch.exp(model(ids, labels=ids).loss).item()

def to_groups(model, groups, how="mean"):
    """Make every group of KV heads identical (mean or first head): mathematically GQA with `groups` KV heads."""
    for blk in model.transformer.h:
        W, b = blk.attn.c_attn.weight.data, blk.attn.c_attn.bias.data     # (768, 2304): q | k | v columns
        for off in (768, 1536):                                            # key block, value block
            w = W[:, off:off + 768].view(768, groups, 12 // groups, 64)
            bb = b[off:off + 768].view(groups, 12 // groups, 64)
            if how == "mean":
                w[:] = w.mean(2, keepdim=True); bb[:] = bb.mean(1, keepdim=True)
            else:
                w[:] = w[:, :, :1]; bb[:] = bb[:, :1]
    return model

print(f"\nGPT-2 small (12 heads per layer) on {ids.shape[1]} tokens of Kestrel text, no retraining:")
base = AutoModelForCausalLM.from_pretrained("gpt2").eval()
print(f"  12 KV heads (original MHA): perplexity {perplexity(base):8.2f}  cache x1")
for g in [6, 4, 3, 2, 1]:
    pm = perplexity(to_groups(AutoModelForCausalLM.from_pretrained("gpt2").eval(), g, "mean"))
    pf = perplexity(to_groups(AutoModelForCausalLM.from_pretrained("gpt2").eval(), g, "first"))
    print(f"  {g:>2} KV heads: mean-pooled {pm:8.2f} | keep-first-head {pf:9.2f}  cache x{g/12:.2f}")
