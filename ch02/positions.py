"""Positional information: sinusoidal encodings and rotary embeddings (RoPE), checked numerically."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch02 positions.py")
import torch
torch.manual_seed(0)
d = 8
def sinusoidal(pos, d):
    pe = torch.zeros(d)
    for i in range(0, d, 2):
        freq = 1.0 / (10000 ** (i / d))
        pe[i], pe[i + 1] = math.sin(pos * freq), math.cos(pos * freq)
    return pe
print("sinusoidal encodings (d=8), first 4 dims:")
for p in [0, 1, 2, 50]:
    print(f"  pos {p:>2}: {[round(x, 3) for x in sinusoidal(p, d)[:4].tolist()]}")
def rope(x, pos, base=10000.0):
    x = x.clone(); d = x.shape[-1]
    for i in range(0, d, 2):
        theta = pos / (base ** (i / d))
        c, s = math.cos(theta), math.sin(theta)
        a, b = x[i].item(), x[i + 1].item()
        x[i], x[i + 1] = a * c - b * s, a * s + b * c
    return x
q, k = torch.randn(d), torch.randn(d)
print("\nRoPE: the q.k score depends only on the distance between positions")
for (pq, pk) in [(5, 3), (105, 103), (1005, 1003), (5, 1), (105, 101)]:
    score = torch.dot(rope(q, pq), rope(k, pk)).item()
    print(f"  q at {pq:>4}, k at {pk:>4} (distance {pq-pk}): score = {score:+.5f}")
print(f"\nnorm preserved: |q|={q.norm():.5f}, |rope(q, 777)|={rope(q, 777).norm():.5f}")
