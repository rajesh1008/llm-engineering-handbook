"""Dot-product attention with no trainable weights: scores, softmax, context vectors."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch03 attention_no_weights.py")
import torch
torch.manual_seed(0)
words = ["flood", "damage", "to", "the", "insured", "kitchen"]
# Hand-made 4-d vectors: dims roughly mean [water, harm, function-word, property]
x = torch.tensor([
    [0.9, 0.6, 0.0, 0.2],   # flood
    [0.5, 0.9, 0.0, 0.3],   # damage
    [0.0, 0.0, 1.0, 0.0],   # to
    [0.0, 0.0, 0.9, 0.1],   # the
    [0.1, 0.2, 0.1, 0.7],   # insured
    [0.3, 0.1, 0.0, 0.9],   # kitchen
])
# 1. One query, done by hand with loops
qi = 1  # "damage"
scores = [sum(x[qi, d].item() * x[j, d].item() for d in range(4)) for j in range(6)]
print(f"query = '{words[qi]}'")
print("scores  :", " ".join(f"{w}={s:.2f}" for w, s in zip(words, scores)))
e = [torch.exp(torch.tensor(s)).item() for s in scores]
weights = [v / sum(e) for v in e]
print("weights :", " ".join(f"{w}={a:.3f}" for w, a in zip(words, weights)), f"(sum {sum(weights):.3f})")
ctx = [sum(weights[j] * x[j, d].item() for j in range(6)) for d in range(4)]
print("context :", [round(c, 3) for c in ctx])
# 2. Every query at once with two matrix products
S = x @ x.T
A = torch.softmax(S, dim=-1)
C = A @ x
print("\nall queries at once: S = X X^T, A = softmax(S), C = A X")
print("attention weights (rows = query, columns = key):")
print("          " + " ".join(f"{w[:7]:>8}" for w in words))
for w, row in zip(words, A):
    print(f"{w:>9} " + " ".join(f"{v:8.3f}" for v in row.tolist()))
print("matrix row for 'damage' equals loop result:", torch.allclose(C[qi], torch.tensor(ctx), atol=1e-6))
# 3. Temperature: scaling scores before softmax sharpens or flattens attention
print("\nweights for query 'damage' as scores are multiplied by a factor:")
for f in [0.25, 1.0, 4.0, 16.0]:
    a = torch.softmax(S[qi] * f, -1)
    print(f"  x{f:<5} max={a.max():.3f} on '{words[a.argmax()]}', entropy={-(a * a.clamp_min(1e-12).log()).sum():.3f} nats")
# 4. No notion of order: permuting inputs permutes outputs and nothing else
perm = torch.tensor([5, 3, 0, 4, 1, 2])
Cp = torch.softmax(x[perm] @ x[perm].T, -1) @ x[perm]
print("\nshuffled input gives the same context vectors, shuffled:", torch.allclose(Cp, C[perm], atol=1e-6))
