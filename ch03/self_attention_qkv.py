"""Scaled self-attention with trainable query, key and value projections."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch03 self_attention_qkv.py")
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

class SelfAttention(nn.Module):
    def __init__(self, d_in, d_out, bias=False):
        super().__init__()
        self.W_q = nn.Linear(d_in, d_out, bias=bias)
        self.W_k = nn.Linear(d_in, d_out, bias=bias)
        self.W_v = nn.Linear(d_in, d_out, bias=bias)
    def forward(self, x):                      # x: (batch, tokens, d_in)
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        scores = q @ k.transpose(-2, -1)       # (batch, tokens, tokens)
        w = torch.softmax(scores / k.shape[-1] ** 0.5, dim=-1)
        return w @ v, w                        # (batch, tokens, d_out)

x = torch.randn(2, 6, 16)                      # 2 sequences, 6 tokens, width 16
attn = SelfAttention(16, 8)
out, w = attn(x)
print("input", tuple(x.shape), "-> output", tuple(out.shape), "| weights", tuple(w.shape))
print("rows of the weight matrix sum to 1:", torch.allclose(w.sum(-1), torch.ones(2, 6)))
print("parameters:", sum(p.numel() for p in attn.parameters()), "(3 matrices of 16 x 8)")
ref = F.scaled_dot_product_attention(attn.W_q(x), attn.W_k(x), attn.W_v(x))
print("matches F.scaled_dot_product_attention:", torch.allclose(out, ref, atol=1e-6))

# Why divide by sqrt(d_k): dot products of random unit-variance vectors have variance d_k
print("\nscore spread and softmax saturation for random q, k (64 keys, 200 queries):")
print(f"{'d_k':>5} | {'std(q.k)':>8} | {'max weight':>10} | {'max weight':>10} | {'softmax Jacobian':>16} | {'softmax Jacobian':>16}")
print(f"{'':>5} | {'':>8} | {'unscaled':>10} | {'scaled':>10} | {'norm, unscaled':>16} | {'norm, scaled':>16}")
for d in [4, 16, 64, 256, 1024]:
    g = torch.Generator().manual_seed(d)
    q = torch.randn(200, 1, d, generator=g); k = torch.randn(200, 64, d, generator=g)
    s = (q @ k.transpose(-2, -1)).squeeze(1)
    res = []
    for scale in [1.0, d ** -0.5]:
        p = torch.softmax(s * scale, -1)
        J = torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)   # d softmax / d scores
        res.append((p.max(-1).values.mean().item(), J.norm(dim=(-2, -1)).mean().item()))
    print(f"{d:>5} | {s.std():8.2f} | {res[0][0]:10.3f} | {res[1][0]:10.3f} | {res[0][1]:16.4f} | {res[1][1]:16.4f}")

# Same token, different roles: a token's query and key are different vectors
q, k = attn.W_q(x[0]), attn.W_k(x[0])
raw = q @ k.T
print("\nscore(i attends to j) != score(j attends to i):")
print(f"  token 0 -> token 3: {raw[0,3]:+.3f}   token 3 -> token 0: {raw[3,0]:+.3f}")
