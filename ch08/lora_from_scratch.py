"""Section 8.4: LoRA from first principles. (1) Parameter arithmetic for real layer shapes. (2) Zero-init: the adapted
model equals the base model at step 0. (3) The gradients autograd gives A and B match the closed forms
(and a finite difference). (4) Merging is exact. (5) The update really is low rank.
(6) Our module matches Hugging Face PEFT's LoRA output for the same A and B. (7) Scaling: alpha/r versus alpha/sqrt(r)."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch08 lora_from_scratch.py")
import torch, torch.nn as nn
from lora import LoRALinear
torch.manual_seed(0)

print("1. Parameter arithmetic: trainable numbers per adapted matrix, r(in + out), against in*out")
shapes = {"SmolLM2-135M q_proj": (576, 576), "SmolLM2-135M gate_proj": (576, 1536),
          "Llama-3-8B q_proj": (4096, 4096), "Llama-3-8B k_proj (GQA)": (4096, 1024), "Llama-3-8B up_proj": (4096, 14336)}
print(f"   {'matrix':28s} {'in x out':>13s} {'full':>12s} {'r=8':>10s} {'r=64':>10s} {'r=8 share':>10s}")
for k, (i, o) in shapes.items():
    print(f"   {k:28s} {f'{i}x{o}':>13s} {i*o:12,d} {8*(i+o):10,d} {64*(i+o):10,d} {8*(i+o)/(i*o):10.3%}")
# whole-model count for Llama-3-8B shapes, 32 layers, all seven projections
L, d, kv, ff = 32, 4096, 1024, 14336
per_layer = [(d, d), (d, kv), (d, kv), (d, d), (d, ff), (d, ff), (ff, d)]
for r in (8, 16, 64):
    n = L * sum(r * (i + o) for i, o in per_layer)
    print(f"   Llama-3-8B, all 7 projections, r={r:<3d}: {n/1e6:6.1f} M trainable = {n/8.03e9:.3%} of 8.03 B")

print("\n2. Zero initialisation")
base = nn.Linear(64, 48)
lora = LoRALinear(nn.Linear(64, 48), r=4, alpha=8); lora.base.load_state_dict(base.state_dict())
x = torch.randn(5, 64)
print(f"   max |LoRA(x) - base(x)| at step 0 = {(lora(x) - base(x)).abs().max().item():.1e}  (B is all zeros)")
print(f"   grad of loss wrt A at step 0 is zero? {torch.autograd.grad(lora(x).pow(2).sum(), lora.A)[0].abs().max().item() == 0}"
      "  -> only B moves on the first step")

print("\n3. Closed-form gradients: with h = s*B(Ax) and upstream gradient G = dL/dh,")
print("   dL/dB = s * G^T (X A^T),   dL/dA = s * (G B)^T X")
with torch.no_grad(): lora.B.normal_(0, 0.02)
X = torch.randn(7, 64, dtype=torch.float64); lora = lora.double()
out = lora(X); G = torch.randn_like(out); (out * G).sum().backward()
s = lora.scale
gB = s * G.T @ (X @ lora.A.T); gA = s * (G @ lora.B).T @ X
print(f"   max error dB {(gB - lora.B.grad).abs().max().item():.1e}, dA {(gA - lora.A.grad).abs().max().item():.1e}")
# finite difference on one entry of A
eps = 1e-6; i, j = 2, 5
with torch.no_grad():
    lora.A[i, j] += eps; up = (lora(X) * G).sum().item(); lora.A[i, j] -= 2 * eps; dn = (lora(X) * G).sum().item(); lora.A[i, j] += eps
print(f"   finite difference dA[{i},{j}] = {(up - dn) / (2 * eps):.8f}, autograd = {lora.A.grad[i, j].item():.8f}")

print("\n4. Merging")
before = lora(X).detach(); lora.merge(); after = lora(X).detach()
print(f"   max |merged - unmerged| = {(before - after).abs().max().item():.1e} (float64)")

print("\n5. Rank of the learned update")
l2 = LoRALinear(nn.Linear(256, 256), r=8, alpha=16)
with torch.no_grad(): l2.B.normal_()
sv = torch.linalg.svdvals(l2.delta().detach())
print(f"   singular values of s*BA (256x256): first 9 = {[round(v, 2) for v in sv[:9].tolist()]}  -> rank {int((sv > 1e-4 * sv[0]).sum())}")

print("\n6. Agreement with Hugging Face PEFT")
try:
    import peft
    from peft import LoraConfig, get_peft_model
    class Tiny(nn.Module):
        def __init__(s): super().__init__(); s.q_proj = nn.Linear(32, 32); s.v_proj = nn.Linear(32, 32)
        def forward(s, x): return s.q_proj(x) + s.v_proj(x)
    torch.manual_seed(1); t = Tiny(); ref = Tiny(); ref.load_state_dict(t.state_dict())
    pm = get_peft_model(t, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0))
    ours = {n: LoRALinear(getattr(ref, n), r=4, alpha=8) for n in ("q_proj", "v_proj")}
    with torch.no_grad():
        for n, m in ours.items():
            pl = getattr(pm.base_model.model, n)
            pl.lora_B["default"].weight.normal_(0, 0.1)
            m.A.copy_(pl.lora_A["default"].weight); m.B.copy_(pl.lora_B["default"].weight)
    x = torch.randn(3, 32)
    mine = ours["q_proj"](x) + ours["v_proj"](x)
    print(f"   peft {peft.__version__}: max |ours - peft| = {(mine - pm(x)).abs().max().item():.1e}")
except ImportError:
    print("   peft not installed; skipped")

print("\n7. Scaling with rank: size of the first update for the same learning rate")
torch.manual_seed(0); Xs = torch.randn(64, 512); Y = torch.randn(64, 512)
for r in (4, 16, 64, 256):
    row = []
    for rs in (False, True):
        torch.manual_seed(0); m = LoRALinear(nn.Linear(512, 512), r=r, alpha=16, rslora=rs)
        opt = torch.optim.Adam([m.A, m.B], lr=1e-3)
        for _ in range(2):
            opt.zero_grad(); ((m(Xs) - Y) ** 2).mean().backward(); opt.step()
        row.append(m.delta().norm().item())
    print(f"   r={r:<4d} ||s*BA|| after 2 Adam steps: alpha/r {row[0]:.4f}   alpha/sqrt(r) {row[1]:.4f}")
