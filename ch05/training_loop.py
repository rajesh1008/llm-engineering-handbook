"""Section 5.4: the training loop in full, and three tests every loop should pass."""
import sys, os, math, time, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch05 training_loop.py")
import torch, torch.nn.functional as F
from kgpt import Config, GPT
from corpus import get_corpus
from loop import train, get_batch, param_groups
torch.set_num_threads(8)
tok, tr, va = get_corpus()
cfg = Config(vocab=8192, d=256, n_layers=4, n_heads=4, d_ff=688, ctx=256)
print(f"data: {len(tr):,} training tokens, {len(va):,} validation tokens (WikiText-103 validation split)")
torch.manual_seed(0)
m = GPT(cfg)
emb = m.tok.weight.numel()
print(f"model: {m.n_params():,} parameters ({emb:,} in the tied embedding, {m.n_params() - emb:,} in the blocks)")
groups = param_groups(m, 0.1)
print(f"AdamW groups: {sum(p.numel() for p in groups[0]['params']):,} parameters decayed, "
      f"{sum(p.numel() for p in groups[1]['params']):,} not (norms, embedding)")

# Test 1. Gradient accumulation must give the same gradient as one large batch.
g = torch.Generator().manual_seed(7)
x, y = get_batch(tr, 32, cfg.ctx, g)
def grads(model, chunks, divide=True):
    model.zero_grad()
    for xs, ys in zip(x.chunk(chunks), y.chunk(chunks)):
        loss = F.cross_entropy(model(xs).flatten(0, 1), ys.flatten())
        (loss / chunks if divide else loss).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])
full = grads(m, 1)
acc = grads(m, 4)
bug = grads(m, 4, divide=False)
print(f"\ntest 1, gradient accumulation (batch 32 as 4 x 8):")
print(f"   max |accumulated - full batch| = {(acc - full).abs().max().item():.2e}, relative {((acc - full).norm() / full.norm()).item():.2e}")
print(f"   forgot to divide by 4: gradient norm {bug.norm().item():.3f} against {full.norm().item():.3f} "
      f"(ratio {bug.norm().item() / full.norm().item():.2f})")

# Test 2. Stop, save, resume: the curve must continue as if nothing happened.
d = tempfile.mkdtemp()
kw = dict(steps=60, B=16, peak=3e-3, warmup=10, log_every=1, seed=0)
_, straight, secs = train(cfg, tr, va, **kw)
train(cfg, tr, va, stop_at=30, save=os.path.join(d, "ck.pt"), **kw)
_, resumed, _ = train(cfg, tr, va, resume=os.path.join(d, "ck.pt"), **kw)
ck = torch.load(os.path.join(d, "ck.pt"), weights_only=False)
torch.save(ck["model"], os.path.join(d, "weights_only.pt"))
print(f"\ntest 2, resume (60 steps straight versus 30 + save + 30): {secs:.0f} s for 60 steps")
print(f"   checkpoint {os.path.getsize(os.path.join(d, 'ck.pt')) / 1e6:.1f} MB "
      f"(weights alone {os.path.getsize(os.path.join(d, 'weights_only.pt')) / 1e6:.1f} MB; the rest is AdamW's two moments)")
diff = max(abs(a[2] - b[2]) for a, b in zip(straight[30:], resumed))
print(f"   steps 30-59: max |loss straight - loss resumed| = {diff:.2e}")

def broken_resume(drop):
    """Resume, but forget one piece of state."""
    ck = torch.load(os.path.join(d, "ck.pt"), weights_only=False)
    torch.manual_seed(0)
    model = GPT(cfg); model.load_state_dict(ck["model"])
    if drop == "optimizer state":
        del ck["opt"]["state"]                                    # moments reset to zero; step counts restart
        ck["opt"]["state"] = {}
    if drop == "data position":
        ck["gen"] = torch.Generator().manual_seed(0).get_state()  # data order restarts from the beginning
    if drop == "step count":
        ck["step"] = 0                                            # schedule restarts: warm-up again
    p = os.path.join(d, "bad.pt"); torch.save(ck, p)
    extra = {"stop_at": 30} if drop == "step count" else {}     # 30 steps either way
    _, lg, _ = train(cfg, tr, va, resume=p, **kw, **extra)
    return lg
print(f"   {'forgotten on resume':<18} | {'loss at 30':>10} | {'31':>6} | {'32':>6} | {'mean 30-59':>10} | {'mean straight':>13}")
ref = sum(a[2] for a in straight[30:]) / 30
for drop in ["nothing", "optimizer state", "data position", "step count"]:
    lg = resumed if drop == "nothing" else broken_resume(drop)
    print(f"   {drop:<18} | {lg[0][2]:10.4f} | {lg[1][2]:6.3f} | {lg[2][2]:6.3f} | {sum(a[2] for a in lg[:30]) / 30:10.4f} | {ref:13.4f}")

# Test 3. Where the time goes: tokens per second and an honest FLOP count.
best = {}
for rep in range(2):                                              # interleaved, best of two: the CPU is shared
    for B, micro in [(16, 1), (32, 2)]:
        best[B] = min(best.get(B, 1e9), train(cfg, tr, va, steps=20, B=B, micro=micro, peak=3e-3, warmup=5, seed=1)[2])
for B, micro in [(16, 1), (32, 2)]:
    secs = best[B]
    toks = 20 * B * cfg.ctx
    n = m.n_params()
    flops = 6 * n * toks + 12 * cfg.n_layers * cfg.d * cfg.ctx * toks     # weights, plus attention scores
    print(f"{'' if B == 32 else chr(10)}test 3, batch {B} ({micro} micro-batch{'es' if micro > 1 else ''}): {toks / secs:,.0f} tokens/s, "
          f"about {flops / secs / 1e9:.0f} GFLOP/s achieved on this CPU")
