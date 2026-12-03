"""Section 6.7: multi-token prediction on kgpt. A DeepSeek-V3-style sequential MTP module (depth 1) that predicts
token t+2 from the main model's last hidden state and the embedding of token t+1, sharing the embedding and
output head; trained against a next-token-only baseline; then used as a draft for self-speculative decoding."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
import torch, torch.nn as nn, torch.nn.functional as F
from kgpt import Config, GPT, Block, RMSNorm, rope_tables
from corpus import get_corpus
from loop import get_batch, lr_at, param_groups

header("ch06 mtp.py")
torch.set_num_threads(8)
tok, tr, va = get_corpus()
cfg = Config(vocab=8192, d=192, n_layers=4, n_heads=4, n_kv=2, d_ff=512, ctx=128)
STEPS, B = 600, 16


class MTP(nn.Module):
    """h'_i = M [RMSNorm(h_i); RMSNorm(Emb(t_{i+1}))], one transformer block, then the shared head."""
    def __init__(self, c):
        super().__init__()
        self.nh, self.ne, self.nf = RMSNorm(c.d), RMSNorm(c.d), RMSNorm(c.d)
        self.proj = nn.Linear(2 * c.d, c.d, bias=False)
        self.block = Block(c)

    def forward(self, main, h, next_ids):
        z = self.proj(torch.cat([self.nh(h), self.ne(main.tok(next_ids))], -1))
        rope = rope_tables(main.c.hd, z.shape[1], main.c.rope_theta, 0)
        return main.head(self.nf(self.block(z, rope)))


def train(lam):
    torch.manual_seed(0)
    m = GPT(cfg); mtp = MTP(cfg) if lam else None
    params = list(m.parameters()) + (list(mtp.parameters()) if mtp else [])
    opt = torch.optim.AdamW(param_groups(nn.ModuleList([m] + ([mtp] if mtp else [])), 0.1), lr=3e-3, betas=(0.9, 0.95))
    g = torch.Generator().manual_seed(0)
    t0 = time.perf_counter()
    for s in range(STEPS):
        for gr in opt.param_groups:
            gr["lr"] = lr_at(s, 3e-3, STEPS, 60)
        x, y = get_batch(tr, B, cfg.ctx, g)
        logits, hid = m(x, return_hidden=True)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        if mtp:                                                # position i predicts token i+2 = y[:, i+1]
            l2 = mtp(m, hid[-1][:, :-1], y[:, :-1])
            loss = loss + lam * F.cross_entropy(l2.flatten(0, 1), y[:, 1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
    return m, mtp, (time.perf_counter() - t0) / STEPS


@torch.no_grad()
def scores(m, mtp):
    """Validation loss and top-1 accuracy for token t+1 (main head) and t+2 (MTP head), on fixed windows."""
    m.eval(); g = torch.Generator().manual_seed(1234); r = {"l1": 0, "a1": 0, "l2": 0, "a2": 0}
    for _ in range(20):
        x, y = get_batch(va, 16, cfg.ctx, g)
        logits, hid = m(x, return_hidden=True)
        r["l1"] += F.cross_entropy(logits.flatten(0, 1), y.flatten()).item() / 20
        r["a1"] += (logits.argmax(-1) == y).float().mean().item() / 20
        if mtp:
            l2 = mtp(m, hid[-1][:, :-1], y[:, :-1])
            r["l2"] += F.cross_entropy(l2.flatten(0, 1), y[:, 1:].flatten()).item() / 20
            r["a2"] += (l2.argmax(-1) == y[:, 1:]).float().mean().item() / 20
    return r


@torch.no_grad()
def speculative(m, mtp, n_prompts=16, prompt=32, new=48):
    """Greedy decoding where the MTP head drafts the token after next; count how often the main model agrees,
    and how many forward passes of the main model a draft-and-verify decoder would need."""
    g = torch.Generator().manual_seed(99)
    acc = tried = passes = 0
    for _ in range(n_prompts):
        seq, _ = get_batch(va, 1, prompt, g)
        n = 0
        while n < new:
            logits, hid = m(seq, return_hidden=True)
            g1 = logits[:, -1].argmax(-1, keepdim=True)              # the main model's next token
            nxt = torch.cat([seq[:, 1:], g1], 1)
            d2 = mtp(m, hid[-1], nxt)[:, -1].argmax(-1, keepdim=True)   # draft for the token after it
            seq = torch.cat([seq, g1], 1); n += 1; passes += 1
            if n >= new:
                break
            g2 = m(seq)[:, -1].argmax(-1, keepdim=True)              # verify (in a real decoder: same pass as next step)
            tried += 1
            if g2.item() == d2.item():
                acc += 1; seq = torch.cat([seq, g2], 1); n += 1
    return acc / tried, n_prompts * new / passes


print(f"1. kgpt d=192, 4 layers, {STEPS} steps of {B} x 128 tokens, peak lr 3e-3, same data order")
print(f"   {'objective':>28} | {'extra params':>12} | {'ms/step':>7} | {'val loss t+1':>12} | {'acc t+1':>7} | {'val loss t+2':>12} | {'acc t+2':>7}")
res = {}
for lam in (0.0, 0.3, 1.0):
    m, mtp, sp = train(lam)
    r = scores(m, mtp); res[lam] = (m, mtp)
    extra = sum(p.numel() for p in mtp.parameters()) if mtp else 0
    name = "next token only" if not lam else f"next token + {lam} x MTP (D=1)"
    t2 = f"{r['l2']:12.3f} | {r['a2']:7.1%}" if mtp else f"{'-':>12} | {'-':>7}"
    print(f"   {name:>28} | {extra:12,} | {sp * 1e3:7.0f} | {r['l1']:12.3f} | {r['a1']:7.1%} | {t2}")

print("\n2. Self-speculative greedy decoding with the MTP head as the draft (16 validation prompts, 48 new tokens)")
for lam in (0.3, 1.0):
    a, tpp = speculative(*res[lam])
    print(f"   lambda {lam}: draft accepted {a:.0%} of the time; {tpp:.2f} tokens per main-model pass (1.00 without drafts)")
