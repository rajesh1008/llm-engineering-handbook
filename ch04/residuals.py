"""Section 4.4: residual connections, initialisation scale, and the stability tools (warm-up, clipping, QK-norm)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from env_header import header
header("ch04 residuals.py")
import functools
import torch, torch.nn.functional as F
from kgpt import Config, GPT, train, wikitext_bytes, batch
print = functools.partial(print, flush=True)
torch.set_num_threads(8)
train_d, _ = wikitext_bytes()
xb, yb = batch(train_d, 16, 128, torch.Generator().manual_seed(0))

# 1. At initialisation: does the gradient reach the first block, and does the output still depend on the input?
print("untrained models, width 128, one batch of 16 x 128 bytes")
print(f"{'design':>26} | {'layers':>6} | {'grad norm, block 0':>18} | {'grad norm, last block':>21} | {'output spread':>13}")
for L in [6, 24]:
    for res in [False, True]:
        torch.manual_seed(0)
        m = GPT(Config(d=128, n_layers=L, n_heads=4, d_ff=344, residual=res, scale_init=res))   # scaled init only makes sense with residuals
        logits, hidden = m(xb, return_hidden=True)
        F.cross_entropy(logits.flatten(0, 1), yb.flatten()).backward()
        gn = [torch.sqrt(sum((p.grad ** 2).sum() for p in b.parameters())).item() for b in (m.blocks[0], m.blocks[-1])]
        h = hidden[-1][0]                                   # last hidden state, first sequence
        spread = (h - h.mean(0)).norm(dim=-1).mean().item() / h.norm(dim=-1).mean().item()
        name = "residual (x + f(n(x)))" if res else "no residual (f(n(x)))"
        print(f"{name:>26} | {L:>6} | {gn[0]:18.2e} | {gn[1]:21.2e} | {spread:13.3f}")

# 2. Training with and without the residual path.
print("\n400 steps, 12 layers, d=128, pre-norm RMSNorm, SwiGLU, lr 1e-3")
for res in [True, False]:
    r = train(Config(d=128, n_layers=12, n_heads=4, d_ff=344, residual=res, scale_init=res), steps=400, lr=1e-3, warmup=50, log_every=100)
    curve = " ".join(f"{l:.2f}" for _, l, _, _ in r["log"])
    print(f"  residual={str(res):<5}: val loss {r['val']:.4f} ({r['bpb']:.3f} bits/byte), train loss at steps 0/100/200/300/399: {curve}")

# 3. Initialisation scale: how big is the residual stream after L blocks of an untrained model?
print("\nRMS of the residual stream at the last block, untrained pre-norm models, width 256")
print(f"{'layers':>6} | {'std 0.02 everywhere':>19} | {'GPT-2 scaled init 0.02/sqrt(2L)':>31}")
for L in [4, 16, 64]:
    out = []
    for scaled in [False, True]:
        torch.manual_seed(0)
        m = GPT(Config(d=256, n_layers=L, n_heads=8, d_ff=683, scale_init=scaled))
        with torch.no_grad():
            _, hs = m(xb[:4], return_hidden=True)
        out.append(hs[-1].pow(2).mean().sqrt().item() / hs[0].pow(2).mean().sqrt().item())
    print(f"{L:>6} | {out[0]:15.2f} x emb | {out[1]:27.2f} x emb")

# 4. A learning rate that is too high, and two standard remedies.
print("\nlr 1e-2 (ten times our default), 400 steps, 6 layers, d=192, RMSNorm, SwiGLU, 50-step warm-up")
print(f"{'variant':>30} | {'val loss':>8} | {'max attn logit':>14} | {'largest grad norm':>17} | loss every 50 steps")
for name, qk, clip in [("baseline, no clipping", False, 0), ("gradient clipping at 1.0", False, 1.0),
                       ("QK-norm, no clipping", True, 0), ("QK-norm + clipping", True, 1.0)]:
    r = train(Config(d=192, n_layers=6, n_heads=6, d_ff=512, qk_norm=qk), steps=400, lr=1e-2, warmup=50,
              log_every=50, clip=clip, track_logits=True)
    curve = " ".join(f"{l:.2f}" for _, l, _, _ in r["log"])
    print(f"{name:>30} | {r['val']:8.4f} | {max(ml for *_, ml in r['log']):14.1f} | {max(g for _, _, g, _ in r['log']):17.2f} | {curve}")
