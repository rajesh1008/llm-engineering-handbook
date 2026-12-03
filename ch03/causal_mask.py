"""Causal masking, a leak test, padding masks and dropout on attention weights."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch03 causal_mask.py")
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

class CausalSelfAttention(nn.Module):
    def __init__(self, d_in, d_out, max_len=64, dropout=0.0):
        super().__init__()
        self.W_q, self.W_k, self.W_v = (nn.Linear(d_in, d_out, bias=False) for _ in range(3))
        self.drop = nn.Dropout(dropout)
        # True above the diagonal = "this key is in the future of this query"
        self.register_buffer("future", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), 1))
    def forward(self, x, causal=True, pad=None):    # pad: (batch, tokens) True where padding
        T = x.shape[1]
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        s = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5
        if causal:
            s = s.masked_fill(self.future[:T, :T], float("-inf"))
        if pad is not None:
            s = s.masked_fill(pad[:, None, :], float("-inf"))
        w = self.drop(torch.softmax(s, -1))
        return w @ v, w

T = 5
print("mask for 5 tokens (1 = blocked):")
print(torch.triu(torch.ones(T, T, dtype=torch.int), 1))
attn = CausalSelfAttention(8, 8)
x = torch.randn(1, T, 8)
_, w = attn(x)
print("\ncausal attention weights (row i may only look at columns 0..i):")
for row in w[0]: print("  " + " ".join(f"{v:.3f}" for v in row.tolist()))

# Two ways to mask: -inf before softmax, or zero after softmax and renormalise
s = attn.W_q(x) @ attn.W_k(x).transpose(-2, -1) / 8 ** 0.5
lower = torch.tril(torch.ones(T, T))
w2 = torch.softmax(s, -1) * lower
w2 = w2 / w2.sum(-1, keepdim=True)
print("\n-inf masking equals zero-and-renormalise:", torch.allclose(w, w2, atol=1e-6))

# Leak test: change the last token; earlier outputs must not move
x2 = x.clone(); x2[0, -1] = torch.randn(8) * 5
for causal in [True, False]:
    o1, _ = attn(x, causal); o2, _ = attn(x2, causal)
    delta = (o1 - o2).abs().amax(-1)[0]
    print(f"causal={causal!s:5}: change in outputs at positions 0-4 after editing token 4:",
          " ".join(f"{d:.4f}" for d in delta.tolist()))

# Padding: a left-padded batch must give the same result as the unpadded sequence
short = torch.randn(1, 3, 8)
padded = torch.cat([torch.zeros(1, 2, 8), short], 1)        # two pad tokens on the left
padmask = torch.tensor([[True, True, False, False, False]])
o_short, _ = attn(short, causal=True)
# with left padding, causal positions shift, so attend over real tokens only
o_pad, wp = attn(padded, causal=True, pad=padmask)
print("\nleft-padded batch, real-token outputs match unpadded run:", torch.allclose(o_pad[:, 2:], o_short, atol=1e-6))
print("pad query rows are entirely -inf, softmax gives:", wp[0, 0].tolist()[:3], "...")
print("NaN has leaked into the pad positions' outputs:", torch.isnan(o_pad[0, :2]).any().item())
# Fix: let every query see at least itself, so no row is fully masked
safe = padmask[:, None, :] & ~torch.eye(5, dtype=torch.bool)
s_p = attn.W_q(padded) @ attn.W_k(padded).transpose(-2, -1) / 8 ** 0.5
s_p = s_p.masked_fill(attn.future[:5, :5], float("-inf")).masked_fill(safe, float("-inf"))
o_fix = torch.softmax(s_p, -1) @ attn.W_v(padded)
print("after the fix: any NaN?", torch.isnan(o_fix).any().item(), "| real tokens still match:",
      torch.allclose(o_fix[:, 2:], o_short, atol=1e-6))

# Dropout on attention weights: active in train mode, off in eval mode
attn_d = CausalSelfAttention(8, 8, dropout=0.5); attn_d.load_state_dict(attn.state_dict())
attn_d.train()
print("\ntrain mode, dropout 0.5, row 4 on three forward passes:")
for seed in [1, 2, 3]:
    torch.manual_seed(seed); _, wd = attn_d(x)
    print("  " + " ".join(f"{v:.3f}" for v in wd[0, 4].tolist()), f"| row sum {wd[0, 4].sum():.3f}")
print("  surviving weights are scaled by 1/(1-p) = 2, so rows no longer sum to 1")
attn_d.eval(); _, we = attn_d(x)
print("eval mode, row 4:            ", " ".join(f"{v:.3f}" for v in we[0, 4].tolist()))
print("built-in is_causal=True matches:", torch.allclose(
    attn(x)[0], F.scaled_dot_product_attention(attn.W_q(x), attn.W_k(x), attn.W_v(x), is_causal=True), atol=1e-6))
