"""Multi-head attention: a stack of single heads, the fused version, and what real heads do."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch03 multi_head.py")
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(8)

class Head(nn.Module):
    def __init__(self, d, hd):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(d, hd, bias=False) for _ in range(3))
    def forward(self, x):
        return F.scaled_dot_product_attention(self.q(x), self.k(x), self.v(x), is_causal=True)

class StackedHeads(nn.Module):
    """H independent heads, run one after another, outputs concatenated and mixed."""
    def __init__(self, d, H):
        super().__init__()
        self.heads = nn.ModuleList(Head(d, d // H) for _ in range(H))
        self.o = nn.Linear(d, d, bias=False)
    def forward(self, x):
        return self.o(torch.cat([h(x) for h in self.heads], -1))

class MultiHeadAttention(nn.Module):
    """Same maths, one projection for all heads, heads as a tensor dimension."""
    def __init__(self, d, H):
        super().__init__()
        self.H, self.hd = H, d // H
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, -1)
        q, k, v = (t.view(B, T, self.H, self.hd).transpose(1, 2) for t in (q, k, v))  # (B, H, T, hd)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, d))

d, H = 256, 8
stack, mha = StackedHeads(d, H), MultiHeadAttention(d, H)
with torch.no_grad():   # copy the stacked heads' weights into the fused layout
    mha.qkv.weight.copy_(torch.cat([torch.cat([getattr(h, n).weight for h in stack.heads]) for n in "qkv"]))
    mha.o.weight.copy_(stack.o.weight)
x = torch.randn(4, 128, d)
print("stacked heads == fused multi-head:", torch.allclose(stack(x), mha(x), atol=1e-5))
print("parameters, stacked:", sum(p.numel() for p in stack.parameters()), "fused:", sum(p.numel() for p in mha.parameters()))
ref = nn.MultiheadAttention(d, H, bias=False, batch_first=True)
with torch.no_grad():
    ref.in_proj_weight.copy_(mha.qkv.weight); ref.out_proj.weight.copy_(mha.o.weight)
mask = torch.triu(torch.ones(128, 128, dtype=torch.bool), 1)
print("fused == torch.nn.MultiheadAttention:", torch.allclose(mha(x), ref(x, x, x, attn_mask=mask, need_weights=False)[0], atol=1e-5))

def bench(m, x, n=30):
    with torch.no_grad():
        for _ in range(3): m(x)
        t = time.perf_counter()
        for _ in range(n): m(x)
    return (time.perf_counter() - t) / n * 1000
x = torch.randn(8, 512, d)
for H_ in [4, 8, 16, 32]:
    s, m = StackedHeads(d, H_), MultiHeadAttention(d, H_)
    print(f"H={H_:>2}, head dim {d // H_:>3}: stacked {bench(s, x):6.1f} ms | fused {bench(m, x):6.1f} ms")

# What do real heads attend to? GPT-2 small, one Kestrel sentence.
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").eval()
text = "The claimant reported that the storm damaged the roof, and the adjuster confirmed it"
ids = tok(text, return_tensors="pt").input_ids
with torch.no_grad():
    att = model(ids, output_attentions=True).attentions      # 12 layers of (1, 12, T, T)
toks = [tok.decode(i).strip() or "_" for i in ids[0]]
qpos = len(toks) - 1                                          # the final token, "it"
print(f"\nGPT-2 small: for the query token '{toks[qpos]}', the most-attended earlier token per head")
for layer in [0, 5, 10]:
    tops = [toks[att[layer][0, h, qpos].argmax().item()] for h in range(12)]
    print(f"  layer {layer:>2}: " + " | ".join(tops))
print("same, ignoring the first token:")
for layer in [0, 5, 10]:
    tops = [toks[1 + att[layer][0, h, qpos, 1:].argmax().item()] for h in range(12)]
    print(f"  layer {layer:>2}: " + " | ".join(tops))
sink = [a[0, :, qpos, 0].mean().item() for a in att]
print("mean weight on the first token, by layer:", " ".join(f"{v:.2f}" for v in sink))
ent = [(-(a[0, :, qpos] * a[0, :, qpos].clamp_min(1e-12).log()).sum(-1)).mean().item() for a in att]
print("mean attention entropy of that query, by layer (nats):", " ".join(f"{e:.2f}" for e in ent))
