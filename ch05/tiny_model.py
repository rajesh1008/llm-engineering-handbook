"""Section 5.9: pretrain a 5M-parameter model on 4M tokens of cleaned WikiText, log everything, read the curves.
A second run repeats a small slice of data for many epochs, to show what overfitting looks like."""
import sys, os, math, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from paths import KESTREL
from env_header import header
header("ch05 tiny_model.py")
import numpy as np, torch, torch.nn.functional as F
from kgpt import Config, GPT
from corpus import get_corpus
from loop import get_batch, param_groups, lr_at, evaluate
from sampling import generate
torch.set_num_threads(8)
tok, tr, va = get_corpus()
cfg = Config(vocab=8192, d=256, n_layers=4, n_heads=4, n_kv=2, d_ff=688, ctx=256)
STEPS, B, PEAK, WARM = 1000, 16, 3e-3, 50
kest = torch.tensor(tok.encode(KESTREL).ids)[None]
prompt = torch.tensor(tok.encode("The film was released in").ids)[None]


def kestrel_ppl(m):
    with torch.no_grad():
        m.eval(); l = F.cross_entropy(m(kest[:, :-1])[0], kest[0, 1:]).item(); m.train()
    return math.exp(l)


def run(data, label, samples_at=()):
    torch.manual_seed(0)
    m = GPT(cfg)
    opt = torch.optim.AdamW(param_groups(m, 0.1), lr=PEAK, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(0)
    rows, samples, t0 = [], {}, time.perf_counter()
    ema = None
    for step in range(STEPS + 1):
        if step in samples_at:
            m.eval()
            o = generate(m, prompt, max_new=24, temperature=1.0, mp=0.1, gen=torch.Generator().manual_seed(0))
            samples[step] = tok.decode(o[0, prompt.shape[1]:].tolist()); m.train()
        if step == STEPS:
            break
        lr = lr_at(step, PEAK, STEPS, WARM)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(data, B, cfg.ctx, gen)
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item()
        w = m.blocks[2].ffn.down.weight
        before = w.detach().clone()
        opt.step()
        upd = ((w.detach() - before).norm() / before.norm()).item()       # relative size of this step's change
        ema = loss.item() if ema is None else 0.9 * ema + 0.1 * loss.item()
        if (step + 1) % 100 == 0 or step == 0:
            rows.append((step + 1, lr, loss.item(), ema, evaluate(m, va, cfg.ctx), gn, upd, kestrel_ppl(m)))
    return m, rows, samples, time.perf_counter() - t0


toks = STEPS * B * cfg.ctx
m, rows, samples, secs = run(tr, "main", samples_at=(0, 100, 300, 1000))
n = m.n_params()
print(f"run 1: {n:,} parameters, {STEPS} steps x {B} x {cfg.ctx} = {toks:,} tokens "
      f"({toks / len(tr):.2f} epochs of {len(tr):,}; {toks / n:.2f} tokens per parameter), {secs:.0f} s")
hdr = f"   {'step':>5} | {'lr':>8} | {'train':>6} | {'train EMA':>9} | {'val':>6} | {'val ppl':>7} | {'grad norm':>9} | {'update/weight':>13} | {'Kestrel ppl':>11}"
print(hdr)
for s, lr, l, e, v, gn, u, kp in rows:
    print(f"   {s:>5} | {lr:8.2e} | {l:6.3f} | {e:9.3f} | {v:6.3f} | {math.exp(v):7.1f} | {gn:9.3f} | {u:13.2e} | {kp:11.1f}")
print("\n   samples (prompt 'The film was released in', T 1.0, min-p 0.1, seed 0):")
for s, t in samples.items():
    print(f"   step {s:>4}: {t!r}")

# Run 2: the same recipe on a 200,000-token slice, about 20 epochs.
small = np.asarray(tr[:200_000])
m2, rows2, _, secs2 = run(small, "small")
print(f"\nrun 2: the same recipe on the first {len(small):,} tokens only ({toks / len(small):.1f} epochs), {secs2:.0f} s")
print(f"   {'step':>5} | {'train':>6} | {'val':>6} | {'gap (val - train)':>17} | {'Kestrel ppl':>11}")
for s, lr, l, e, v, gn, u, kp in rows2:
    print(f"   {s:>5} | {e:6.3f} | {v:6.3f} | {v - e:17.3f} | {kp:11.1f}")
best = min(rows2, key=lambda r: r[4])
print(f"   best validation loss {best[4]:.3f} at step {best[0]}; final {rows2[-1][4]:.3f}")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for rr, lab in [(rows, "4M-token stream (run 1)"), (rows2, "200k tokens repeated (run 2)")]:
    ax[0].plot([r[0] for r in rr], [r[3] for r in rr], label=f"train (EMA), {lab}")
    ax[0].plot([r[0] for r in rr], [r[4] for r in rr], "--", label=f"validation, {lab}")
ax[0].set_xlabel("step"); ax[0].set_ylabel("loss (nats/token)"); ax[0].legend(fontsize=7); ax[0].set_title("Loss")
ax[1].plot([r[0] for r in rows], [r[5] for r in rows], label="grad norm (before clipping)")
ax[1].plot([r[0] for r in rows], [r[6] * 1e3 for r in rows], label="update/weight x 1000 (block 2 FFN down)")
ax[1].set_xlabel("step"); ax[1].legend(fontsize=7); ax[1].set_title("Run 1 health signals")
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(__file__), "..", "..", "figures", "ch05", "tiny_curves.png"), dpi=150)
print("\nfigure written: figures/ch05/tiny_curves.png")
