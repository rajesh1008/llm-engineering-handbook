"""Section 5.5: warm-up, cosine decay, warmup-stable-decay and gradient clipping, on the same model and data."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch05 schedules.py")
import torch, torch.nn.functional as F
from kgpt import Config, GPT
from corpus import get_corpus
from loop import train, get_batch, param_groups, lr_at
torch.set_num_threads(8)
tok, tr, va = get_corpus()
cfg = Config(vocab=8192, d=256, n_layers=4, n_heads=4, d_ff=688, ctx=128)
STEPS = 300

# 1. Why warm up: the size of Adam's very first update, relative to the weights it changes.
torch.manual_seed(0)
m = GPT(cfg)
before = {n: p.detach().clone() for n, p in m.named_parameters()}
opt = torch.optim.AdamW(param_groups(m, 0.1), lr=3e-3, betas=(0.9, 0.95))
x, y = get_batch(tr, 16, cfg.ctx, torch.Generator().manual_seed(0))
F.cross_entropy(m(x).flatten(0, 1), y.flatten()).backward()
grad_rms = {n: p.grad.pow(2).mean().sqrt().item() for n, p in m.named_parameters()}
opt.step()
print("1. One AdamW step at lr 3e-3 from initialisation: update size relative to the weights")
print(f"   {'tensor':<26} | {'grad rms':>9} | {'weight rms':>10} | {'update rms':>10} | {'update/weight':>13}")
for n in ["tok.weight", "blocks.0.attn.q.weight", "blocks.0.ffn.down.weight", "blocks.3.attn.o.weight"]:
    p = dict(m.named_parameters())[n]
    w, u = before[n].pow(2).mean().sqrt().item(), (p.detach() - before[n]).pow(2).mean().sqrt().item()
    print(f"   {n:<26} | {grad_rms[n]:9.2e} | {w:10.4f} | {u:10.4f} | {u / w:13.1%}")

# 2. The schedules themselves.
print("\n2. Learning rate at selected steps (peak 3e-3, 300 steps)")
kinds = [("cosine, warm-up 30", dict(warmup=30, kind="cosine")), ("constant, warm-up 30", dict(warmup=30, kind="constant")),
         ("WSD, warm-up 30, decay last 20%", dict(warmup=30, kind="wsd")), ("cosine, no warm-up", dict(warmup=1, kind="cosine"))]
pts = [0, 10, 29, 60, 150, 239, 270, 299]
print(f"   {'schedule':<32} | " + " | ".join(f"{p:>6}" for p in pts))
for lab, k in kinds:
    print(f"   {lab:<32} | " + " | ".join(f"{lr_at(p, 3e-3, STEPS, k['warmup'], k['kind']) * 1e3:6.3f}" for p in pts))
print("   (values in units of 1e-3)")

# 3. Train under each recipe. Same initialisation, same batches.
runs = [("cosine, warm-up 30", dict(peak=3e-3, warmup=30, kind="cosine")),
        ("cosine, no warm-up", dict(peak=3e-3, warmup=1, kind="cosine")),
        ("constant, warm-up 30", dict(peak=3e-3, warmup=30, kind="constant")),
        ("WSD, warm-up 30", dict(peak=3e-3, warmup=30, kind="wsd")),
        ("lr 1e-2, warm-up 30, clip 1", dict(peak=1e-2, warmup=30, kind="cosine")),
        ("lr 1e-2, no warm-up, no clip", dict(peak=1e-2, warmup=1, kind="cosine", clip=0))]
print(f"\n3. {STEPS} steps each, batch 16 x {cfg.ctx} tokens, {GPT(cfg).n_params():,} parameters, val loss on fixed windows")
print(f"   {'recipe':<30} | {'val@100':>7} | {'val@200':>7} | {'val@240':>7} | {'final':>6} | {'max gnorm':>9} | {'clipped':>7} | {'spikes':>6} | {'s':>4}")
curves = {}
for lab, kw in runs:
    _, log, secs = train(cfg, tr, va, steps=STEPS, B=16, seed=0, log_every=1, eval_every=20, **kw)
    vals = {s + 1: v for s, _, _, _, v in log if v is not None}
    losses = [l for _, _, l, _, _ in log]
    gns = [g for _, _, _, g, _ in log]
    spikes = sum(1 for i in range(5, len(losses)) if losses[i] > min(losses[i - 5:i]) + 0.5)
    v = lambda s: f"{vals[s]:7.3f}" if s in vals else f"{'nan':>7}"
    print(f"   {lab:<30} | {v(100)} | {v(200)} | {v(240)} | {v(STEPS)[1:]} | {max(gns):9.2f} | "
          f"{sum(g > 1.0 for g in gns):7d} | {spikes:6d} | {secs:4.0f}")
    curves[lab] = (log, vals)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for lab, k in kinds:
    ax[0].plot([lr_at(s, 3e-3, STEPS, k["warmup"], k["kind"]) for s in range(STEPS)], label=lab)
ax[0].set_xlabel("step"); ax[0].set_ylabel("learning rate"); ax[0].set_title("Schedules"); ax[0].legend(fontsize=8)
for lab in ["cosine, warm-up 30", "constant, warm-up 30", "WSD, warm-up 30", "lr 1e-2, no warm-up, no clip"]:
    vals = curves[lab][1]
    ax[1].plot(list(vals), list(vals.values()), marker="o", ms=3, label=lab)
ax[1].set_xlabel("step"); ax[1].set_ylabel("validation loss (nats/token)"); ax[1].set_title("Validation loss")
ax[1].set_ylim(4.5, 8); ax[1].legend(fontsize=8)
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "..", "..", "figures", "ch05", "schedules.png")
fig.savefig(out, dpi=150)
print(f"\nfigure written: figures/ch05/schedules.png")
