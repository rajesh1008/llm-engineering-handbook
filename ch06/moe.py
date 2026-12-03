"""Section 6.6: a mixture-of-experts feed-forward layer for kgpt, trained on the Chapter 5 corpus. Top-k routing
with no balancing, with the Switch-style auxiliary loss, and with DeepSeek-V3-style bias balancing (no loss),
plus fine-grained experts with a shared expert; dense baselines at matched active compute."""
import sys, os, time, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
import torch, torch.nn as nn, torch.nn.functional as F
from kgpt import Config, GPT, FeedForward
from corpus import get_corpus
from loop import get_batch, evaluate, lr_at, param_groups

header("ch06 moe.py")
torch.set_num_threads(8)
tok, tr, va = get_corpus()
STEPS, B = 400, 16


class MoE(nn.Module):
    """Top-k routed SwiGLU experts, optional always-on shared experts, three balancing modes."""
    def __init__(self, d, n_exp, d_exp, k, n_shared=0, balance="none", alpha=0.01, gamma=0.01):
        super().__init__()
        c = Config(d=d, d_ff=d_exp)
        self.experts = nn.ModuleList([FeedForward(c) for _ in range(n_exp)])
        self.shared = nn.ModuleList([FeedForward(c) for _ in range(n_shared)])
        self.router = nn.Linear(d, n_exp, bias=False)
        self.register_buffer("bias", torch.zeros(n_exp))       # used only to choose experts, never trained by SGD
        self.E, self.k, self.balance, self.alpha, self.gamma = n_exp, k, balance, alpha, gamma
        self.aux, self.load = torch.tensor(0.0), torch.zeros(n_exp)

    def forward(self, x):
        shp = x.shape
        x = x.reshape(-1, shp[-1])
        probs = self.router(x).softmax(-1)                                   # (N, E)
        choose = probs + self.bias if self.balance == "bias" else probs
        idx = choose.topk(self.k, -1).indices                                # (N, k)
        gates = probs.gather(1, idx); gates = gates / gates.sum(-1, keepdim=True)   # weights from the true scores
        counts = torch.bincount(idx.flatten(), minlength=self.E).float()
        self.load = counts / counts.sum()                                    # share of routed slots per expert
        if self.balance == "aux":                                            # Switch: alpha * E * sum_i f_i * P_i
            self.aux = self.alpha * self.E * (self.load.detach() * probs.mean(0)).sum()
        out = torch.zeros_like(x)
        for e in range(self.E):
            rows, slot = (idx == e).nonzero(as_tuple=True)
            if len(rows):
                out.index_add_(0, rows, gates[rows, slot, None] * self.experts[e](x[rows]))
        for s in self.shared:
            out = out + s(x)
        self.last_idx = idx.detach()
        return out.reshape(shp)

    @torch.no_grad()
    def update_bias(self):                                                   # DeepSeek-V3: +-gamma by over/underload
        self.bias -= self.gamma * torch.sign(self.load - 1.0 / self.E)


def build(spec):
    cfg = Config(vocab=8192, d=192, n_layers=4, n_heads=4, n_kv=2, d_ff=spec.get("d_ff", 512), ctx=128)
    torch.manual_seed(0)
    m = GPT(cfg)
    if "moe" in spec:
        for b in m.blocks:
            b.ffn = MoE(cfg.d, **spec["moe"])
        m.apply(GPT._init)
        if cfg.tie:
            m.head.weight = m.tok.weight
    return m, cfg


def active_params(m):
    total = sum(p.numel() for p in m.parameters())
    idle = 0
    for b in m.blocks:
        if isinstance(b.ffn, MoE):
            per = sum(p.numel() for p in b.ffn.experts[0].parameters())
            idle += (b.ffn.E - b.ffn.k) * per
    return total, total - idle


def run(name, spec):
    m, cfg = build(spec)
    opt = torch.optim.AdamW(param_groups(m, 0.1), lr=3e-3, betas=(0.9, 0.95))
    g = torch.Generator().manual_seed(0)
    moes = [b.ffn for b in m.blocks if isinstance(b.ffn, MoE)]
    loads, t0 = [], time.perf_counter()
    for s in range(STEPS):
        for gr in opt.param_groups:
            gr["lr"] = lr_at(s, 3e-3, STEPS, 40)
        x, y = get_batch(tr, B, cfg.ctx, g)
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
        aux = sum(mo.aux for mo in moes) if moes and moes[0].balance == "aux" else 0.0
        (loss + aux).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        for mo in moes:
            if mo.balance == "bias":
                mo.update_bias()
        if s >= STEPS - 50:
            loads.append(torch.stack([mo.load for mo in moes]) if moes else None)
    secs = time.perf_counter() - t0
    val = evaluate(m, va, cfg.ctx)
    total, act = active_params(m)
    res = {"name": name, "val": val, "secs": secs, "total": total, "active": act}
    if moes:
        L = torch.stack(loads).mean(0) * moes[0].E                          # load / mean, per layer and expert
        res.update(maxload=L.max(1).values.tolist(), starved=(L < 0.1).sum().item(), layer1=L[1].tolist())
    res["model"] = m
    return res


specs = [("dense, d_ff 512", {"d_ff": 512}),
         ("dense, d_ff 1024", {"d_ff": 1024}),
         ("8 x 512, top-2, no balancing", {"moe": dict(n_exp=8, d_exp=512, k=2, balance="none")}),
         ("8 x 512, top-2, aux loss 0.01", {"moe": dict(n_exp=8, d_exp=512, k=2, balance="aux")}),
         ("8 x 512, top-2, bias balancing", {"moe": dict(n_exp=8, d_exp=512, k=2, balance="bias")}),
         ("16 x 256, top-3 + 1 shared, bias", {"moe": dict(n_exp=16, d_exp=256, k=3, n_shared=1, balance="bias")})]
print(f"1. kgpt d=192, 4 layers, every FFN dense or MoE; {STEPS} steps of {B} x 128 tokens, peak lr 3e-3, same data order")
print(f"   {'model':>33} | {'params':>6} | {'active':>6} | {'val loss':>8} | {'secs':>4} | busiest expert / mean, layers 0-3 | starved")
out = {}
for name, spec in specs:
    r = run(name, spec); out[name] = r
    ml = "  ".join(f"{v:.2f}" for v in r["maxload"]) if "maxload" in r else "-"
    st = str(r["starved"]) if "starved" in r else "-"
    print(f"   {name:>33} | {r['total'] / 1e6:5.2f}M | {r['active'] / 1e6:5.2f}M | {r['val']:8.3f} | {r['secs']:4.0f} | {ml:>33} | {st:>7}")
print("   (starved = expert-layer pairs receiving under 10% of the mean load over the last 50 steps)")
print("\n2. Load per expert in layer 1 (share of routed slots / mean), last 50 steps")
for name in specs[2:5]:
    print(f"   {name[0]:>33}: " + " ".join(f"{v:.2f}" for v in out[name[0]]["layer1"]))

# 3. What the experts in layer 1 of the bias-balanced 8-expert model receive: the tokens most over-represented.
m = out["8 x 512, top-2, bias balancing"]["model"].eval()
moe1 = m.blocks[1].ffn
g = torch.Generator().manual_seed(7)
ids, ch = [], []
with torch.no_grad():
    for _ in range(20):
        x, _ = get_batch(va, 16, 128, g); m(x)
        ids.append(x.flatten()); ch.append(moe1.last_idx[:, 0])          # first choice per token
ids, ch = torch.cat(ids), torch.cat(ch)
base = torch.bincount(ids, minlength=8192).float()
print(f"\n3. Layer 1 of the bias-balanced model on {len(ids):,} validation tokens: tokens most over-represented in each "
      f"expert's first choices (seen at least 20 times)")
for e in range(8):
    sel = ids[ch == e]
    cnt = torch.bincount(sel, minlength=8192).float()
    ratio = torch.where(base >= 20, cnt / base.clamp(min=1), torch.zeros_like(base))
    top = ratio.topk(6).indices.tolist()
    words = ", ".join(repr(tok.decode([t]))[1:-1].strip() or "\\s" for t in top)
    print(f"   expert {e} ({len(sel) / len(ids):4.0%} of tokens): {words}")
