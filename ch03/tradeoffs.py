"""Measuring MHA, GQA, MQA and MLA on a laptop: quality after equal training, cache size, decode speed."""
import sys, os, time, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch03 tradeoffs.py")
import torch, torch.nn as nn, torch.nn.functional as F, functools
print = functools.partial(print, flush=True)
torch.set_num_threads(8)

class Attn(nn.Module):
    """One class, four designs. kind in {mha, gqa, mqa, mla}."""
    def __init__(self, d, H, kind, n_kv=None, r=None):
        super().__init__()
        self.kind, self.H, self.hd = kind, H, d // H
        self.KV = {"mha": H, "gqa": n_kv, "mqa": 1, "mla": H}[kind]
        self.q = nn.Linear(d, d, bias=False)
        if kind == "mla":
            self.down = nn.Linear(d, r, bias=False)                       # cached
            self.up = nn.Linear(r, 2 * d, bias=False)                     # rebuilds K and V for all heads
        else:
            self.kv = nn.Linear(d, 2 * self.KV * self.hd, bias=False)    # cached
        self.o = nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, T, d = x.shape
        q = self.q(x).view(B, T, self.H, self.hd).transpose(1, 2)
        kv = self.up(self.down(x)) if self.kind == "mla" else self.kv(x)
        k, v = (t.view(B, T, self.KV, self.hd).transpose(1, 2) for t in kv.chunk(2, -1))
        if self.KV != self.H:
            k, v = k.repeat_interleave(self.H // self.KV, 1), v.repeat_interleave(self.H // self.KV, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, d))
    def cache_numbers(self):
        return self.down.out_features if self.kind == "mla" else 2 * self.KV * self.hd

class Block(nn.Module):
    def __init__(self, d, H, **kw):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attn(d, H, **kw)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))

class ByteLM(nn.Module):
    def __init__(self, d=256, H=8, L=4, T=128, **kw):
        super().__init__()
        self.emb, self.pos = nn.Embedding(256, d), nn.Embedding(T, d)
        self.blocks = nn.Sequential(*[Block(d, H, **kw) for _ in range(L)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 256, bias=False)
    def forward(self, ids):
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1]))
        return self.head(self.norm(self.blocks(x)))

# Data: WikiText-103 test split as raw bytes; last 10% held out
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
p = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
data = torch.tensor(list("".join(pq.read_table(p).column("text").to_pylist()).encode("utf8")), dtype=torch.long)
split = int(0.9 * len(data)); train, val = data[:split], data[split:]
T, BS, STEPS = 128, 32, 800
def get(src, g, bs=BS):
    ix = torch.randint(0, len(src) - T - 1, (bs,), generator=g)
    return torch.stack([src[i:i + T] for i in ix]), torch.stack([src[i + 1:i + T + 1] for i in ix])

variants = {"MHA (8 KV heads)": dict(kind="mha"), "GQA (2 KV heads)": dict(kind="gqa", n_kv=2),
            "MQA (1 KV head)": dict(kind="mqa"), "MLA (latent r=64)": dict(kind="mla", r=64),
            "MLA (latent r=32)": dict(kind="mla", r=32)}
print(f"byte-level LM, 4 layers, d=256, 8 heads x 32, context {T}; {STEPS} steps x {BS} sequences; "
      f"{len(train):,} train / {len(val):,} val bytes of WikiText-103 test")
print(f"{'variant':>18} | {'params':>9} | {'cache/token/layer':>17} | {'val loss':>8} | {'bits/byte':>9} | train time")
rows = []
for name, kw in variants.items():
    torch.manual_seed(0); g = torch.Generator().manual_seed(0)
    m = ByteLM(**kw); opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=STEPS, pct_start=0.1)
    t = time.time()
    for _ in range(STEPS):
        x, y = get(train, g)
        loss = F.cross_entropy(m(x).view(-1, 256), y.view(-1))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    tt = time.time() - t
    m.eval(); gv = torch.Generator().manual_seed(123)
    with torch.no_grad():
        vl = sum(F.cross_entropy(m(x).view(-1, 256), y.view(-1)).item() for x, y in (get(val, gv, 64) for _ in range(20))) / 20
    cn = m.blocks[0].attn.cache_numbers()
    print(f"{name:>18} | {sum(q.numel() for q in m.parameters()):>9,} | {cn:>17} | {vl:8.4f} | {vl / math.log(2):9.3f} | {tt:5.0f} s")

# Decode-step attention cost for one layer with realistic width, efficient paths only
def decode_mha_like(q, k, v):                      # q (1,H,1,hd), k/v (1,KV,T,hd), grouped read without copies
    H, KV = q.shape[1], k.shape[1]
    return F.scaled_dot_product_attention(q.view(1, KV, H // KV, -1), k, v)
def decode_mla(q_lat, c):                          # q_lat (1,H,1,r) already absorbed; c (1,1,T,r) shared by all heads
    return torch.softmax(q_lat @ c.transpose(-2, -1) / 8.0, -1) @ c         # keys and values are both c
def bench(fn, n=20):
    for _ in range(3): fn()
    t = time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter() - t) / n * 1000
d, H, hd = 2048, 32, 64
print(f"\ndecode attention for one layer, d={d}, {H} query heads x {hd}, batch 1 (ms per step on this CPU)")
designs = {"MHA": 32, "GQA-8": 8, "GQA-4": 4, "MQA": 1, "MLA r=512": "mla512", "MLA r=256": "mla256"}
ctxs = [4_096, 16_384, 65_536]
print(f"{'design':>10} | {'numbers cached/token':>20} | " + " | ".join(f"{c:>8,}" for c in ctxs))
torch.manual_seed(0)
for name, kv in designs.items():
    times = []
    for Tc in ctxs:
        if isinstance(kv, int):
            q = torch.randn(1, H, 1, hd); k = torch.randn(1, kv, Tc, hd); v = torch.randn(1, kv, Tc, hd)
            times.append(bench(lambda: decode_mha_like(q, k, v))); n = 2 * kv * hd
        else:
            r = int(kv[3:]); ql = torch.randn(1, H, 1, r); c = torch.randn(1, 1, Tc, r)
            times.append(bench(lambda: decode_mla(ql, c))); n = r
    print(f"{name:>10} | {n:>20,} | " + " | ".join(f"{t:8.2f}" for t in times))

# Capacity planning: 16 layers, 80 GB accelerator, 2.5 GB of weights, 16-bit cache, 32k-token conversations
print("\nconcurrent 32,768-token conversations that fit in 80 GB minus 2.5 GB weights, 16 layers, 16-bit cache:")
for name, n in [("MHA 32x64", 2 * 32 * 64), ("GQA-8", 2 * 8 * 64), ("GQA-4", 2 * 4 * 64), ("MQA", 2 * 64),
                ("MLA r=512+64", 576), ("MLA r=256+32", 288)]:
    per_conv = 16 * n * 2 * 32_768
    print(f"  {name:>13}: {per_conv / 2**30:6.2f} GiB per conversation -> {int((80e9 - 2.5e9) // per_conv):>4} conversations")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "..", "figures", "ch03"), exist_ok=True)
lens = [2 ** i for i in range(10, 18)]
plt.figure(figsize=(7, 4.2))
for name, n in [("MHA (32 KV heads)", 4096), ("GQA-8", 1024), ("GQA-4", 512), ("MLA (512+64)", 576), ("MQA", 128)]:
    plt.plot(lens, [16 * n * 2 * L / 2**30 for L in lens], marker="o", label=name)
plt.xscale("log", base=2); plt.yscale("log"); plt.xlabel("context length (tokens)"); plt.ylabel("KV cache per sequence (GiB)")
plt.title("Cache size by attention design, 16 layers, 16-bit"); plt.grid(alpha=0.3, which="both"); plt.legend()
out = os.path.join(os.path.dirname(__file__), "..", "..", "figures", "ch03", "cache_by_design.png")
plt.tight_layout(); plt.savefig(out, dpi=150)
print("\nsaved figures/ch03/cache_by_design.png")
