"""Section 5.8: scaling laws. The Chinchilla fit as a planning tool, the cost of overtraining,
and a small fixed-compute sweep on the box."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch05 scaling.py")
import numpy as np, torch
from kgpt import Config, GPT
from corpus import get_corpus
from loop import train
torch.set_num_threads(8)

# Hoffmann et al. (2022), parametric fit (their equation 10): loss in nats per token on their data.
E, A, B, a, b = 1.69, 406.4, 410.7, 0.34, 0.28
L = lambda N, D: E + A / N ** a + B / D ** b

def optimal(C):
    """Minimise L(N, D) subject to C = 6ND, by a dense search over N."""
    Ns = np.logspace(6, 13, 20001)
    Ds = C / (6 * Ns)
    i = np.argmin(L(Ns, Ds))
    return Ns[i], Ds[i]

print("1. Compute-optimal allocation from the fitted law (C = 6ND)")
print(f"   {'compute C (FLOPs)':>17} | {'params N':>9} | {'tokens D':>9} | {'D/N':>5} | {'predicted loss':>14}")
for C in [1e18, 1e20, 1e22, 1e24, 3.8e25]:
    N, D = optimal(C)
    print(f"   {C:17.1e} | {N / 1e9:8.2f}B | {D / 1e9:8.0f}B | {D / N:5.1f} | {L(N, D):14.3f}")

print("\n2. Published runs against the same law (tokens per parameter, and the law's view of each)")
print(f"   {'run':<22} | {'N':>6} | {'D':>7} | {'D/N':>6} | {'C=6ND':>8} | {'loss at (N,D)':>13} | {'optimum at that C':>17}")
for lab, N, D in [("Chinchilla (2022)", 70e9, 1.4e12), ("Llama 3 405B (2024)", 405e9, 15.6e12),
                  ("SmolLM2 1.7B (2025)", 1.7e9, 11e12)]:
    C = 6 * N * D
    No, Do = optimal(C)
    print(f"   {lab:<22} | {N / 1e9:5.1f}B | {D / 1e12:5.1f}T | {D / N:6.0f} | {C:8.1e} | {L(N, D):13.3f} | {L(No, Do):9.3f} (N {No / 1e9:.0f}B)")

print("\n3. Overtraining: reach the loss of the compute-optimal model at C = 1e22 with a smaller model")
N0, D0 = optimal(1e22); target = L(N0, D0)
print(f"   {'size vs optimal':>15} | {'N':>6} | {'tokens needed':>13} | {'train FLOPs':>11} | {'extra train':>11} | {'serve FLOPs/token':>17} | {'break-even tokens served':>24}")
for f in [1.0, 0.75, 0.5, 0.35, 0.25]:
    N = N0 * f
    if A / N ** a >= target - E:
        print(f"   {f:15.0%} | {N / 1e9:5.2f}B | unreachable"); continue
    D = (B / (target - E - A / N ** a)) ** (1 / b)
    Ct = 6 * N * D
    extra = Ct - 1e22
    save = 2 * (N0 - N)                                        # forward-pass FLOPs saved per generated token
    be = extra / save if save > 0 else float("nan")
    print(f"   {f:15.0%} | {N / 1e9:5.2f}B | {D / 1e9:12.0f}B | {Ct:11.2e} | {extra / 1e22:10.0%} | {2 * N:17.2e} | "
          + (f"{be:24.2e}" if save > 0 else f"{'-':>24}"))

# 4. A fixed-compute sweep on the box: four model sizes, two budgets, same data and recipe.
tok, tr, va = get_corpus()
sizes = [("d96 L2", Config(vocab=8192, d=96, n_layers=2, n_heads=2, d_ff=256, ctx=128)),
         ("d128 L4", Config(vocab=8192, d=128, n_layers=4, n_heads=2, d_ff=344, ctx=128)),
         ("d192 L4", Config(vocab=8192, d=192, n_layers=4, n_heads=3, d_ff=512, ctx=128)),
         ("d256 L6", Config(vocab=8192, d=256, n_layers=6, n_heads=4, d_ff=688, ctx=128))]
BT = 16 * 128
print("\n4. Fixed-compute sweep on this CPU: validation loss after spending the same FLOPs (6ND) on each size")
print(f"   {'model':<8} | {'params':>9} | {'non-emb':>9} | " + " | ".join(f"{f'C={C:.0e}: steps, tokens/param, val':>36}" for C in (5e12, 2e13)))
res = {}
for lab, c in sizes:
    N = GPT(c).n_params()
    Nne = N - c.vocab * c.d                                  # without the (tied) embedding
    row = []
    for C in (5e12, 2e13):
        steps = max(20, int(C / (6 * N * BT)))
        _, log, secs = train(c, tr, va, steps=steps, B=16, peak=3e-3, warmup=max(5, steps // 10), seed=0, eval_every=steps, log_every=steps)
        v = [x[4] for x in log if x[4] is not None][-1]
        res[(lab, C)] = v
        row.append(f"{steps:>6} steps, {steps * BT / N:5.1f} tok/param, {v:6.3f}")
    print(f"   {lab:<8} | {N:9,} | {Nne:9,} | " + " | ".join(f"{r:>36}" for r in row))
for C in (5e12, 2e13):
    best = min(sizes, key=lambda s: res[(s[0], C)])[0]
    print(f"   best at C={C:.0e}: {best}")
