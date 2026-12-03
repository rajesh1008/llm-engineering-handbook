"""Section 4.2: LayerNorm versus RMSNorm, and where the norm goes (post-norm, pre-norm, output-norm)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from env_header import header
header("ch04 normalisation.py")
import functools
import torch, torch.nn as nn, torch.nn.functional as F
from kgpt import Config, GPT, LayerNorm, RMSNorm, train, wikitext_bytes, batch
print = functools.partial(print, flush=True)
torch.manual_seed(0)
torch.set_num_threads(8)

# 1. The two norms, checked against PyTorch, and what each one removes.
d = 8
ln, rms = LayerNorm(d), RMSNorm(d)
x = torch.randn(3, d)
print("our LayerNorm == nn.LayerNorm:", torch.allclose(ln(x), nn.LayerNorm(d)(x), atol=1e-6))
print("our RMSNorm   == nn.RMSNorm:  ", torch.allclose(rms(x), nn.RMSNorm(d, eps=1e-5)(x), atol=1e-6))
v = torch.tensor([[0.5, -1.0, 2.0, 0.0, 1.5, -0.5, 1.0, 0.5]])
print("\ninput v:                ", [round(t, 3) for t in v[0].tolist()])
with torch.no_grad():
    for name, f in [("LayerNorm", ln), ("RMSNorm", rms)]:
        base = f(v)
        print(f"{name:<9} of v:           ", [round(t, 3) for t in base[0].tolist()])
        print(f"{name:<9} changes if v*3: {(f(3 * v) - base).abs().max().item():.6f}   if v+5: {(f(v + 5) - base).abs().max().item():.4f}")

# 2. Cost on this CPU: one pass over a (16, 512, 2048) activation tensor.
x = torch.randn(16, 512, 2048)
w, b = torch.ones(2048), torch.zeros(2048)
def bench(fn, n=20):
    for _ in range(3): fn()
    t = time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter() - t) / n * 1000
print("\nms per call on a 16x512x2048 tensor (CPU, indicative only)")
print(f"  F.layer_norm (fused kernel): {bench(lambda: F.layer_norm(x, (2048,), w, b)):6.2f}")
print(f"  F.rms_norm   (fused kernel): {bench(lambda: F.rms_norm(x, (2048,), w)):6.2f}")
with torch.no_grad():
    print(f"  LayerNorm written in Python: {bench(lambda: LayerNorm(2048)(x)):6.2f}")
    print(f"  RMSNorm written in Python:   {bench(lambda: RMSNorm(2048)(x)):6.2f}")

# 3. Gradients at initialisation, layer by layer, for post-norm and pre-norm (8 layers, untrained).
train_d, _ = wikitext_bytes()
xb, yb = batch(train_d, 32, 128, torch.Generator().manual_seed(0))
print("\ngradient norm per block at initialisation (8 layers, d=192, LayerNorm, one batch)")
print("block  |   post-norm |    pre-norm")
grads = {}
for place in ["post", "pre"]:
    torch.manual_seed(0)
    m = GPT(Config(d=192, n_layers=8, n_heads=6, d_ff=512, norm="layer", ffn="gelu", place=place, bias=True))
    F.cross_entropy(m(xb).flatten(0, 1), yb.flatten()).backward()
    grads[place] = [torch.sqrt(sum((p.grad ** 2).sum() for p in blk.parameters())).item() for blk in m.blocks]
for i in range(8):
    print(f"  {i:>2}   | {grads['post'][i]:11.4f} | {grads['pre'][i]:11.4f}")
print(f"last/first | {grads['post'][-1] / grads['post'][0]:10.2f}x | {grads['pre'][-1] / grads['pre'][0]:10.2f}x")

# 4. Training: same model, same data, different placement, learning rate and warm-up.
print("\n300 steps x 32 sequences of 128 bytes, 8 layers, d=192, GELU FFN, no gradient clipping")
print(f"{'placement':>24} | {'norm':>5} | {'lr':>6} | {'warm-up':>7} | {'loss@100':>8} | {'val loss':>8} | {'bits/byte':>9}")
runs = [("post", "layer", 5e-4, 1), ("post", "layer", 5e-4, 100), ("post", "layer", 2e-3, 100),
        ("pre", "layer", 5e-4, 1), ("pre", "layer", 2e-3, 1), ("pre", "rms", 2e-3, 1), ("out", "rms", 2e-3, 1)]
names = {"post": "post-norm (2017)", "pre": "pre-norm (GPT-2, Llama)", "out": "output-norm (OLMo 2)"}
for place, norm, lr, wu in runs:
    c = Config(d=192, n_layers=8, n_heads=6, d_ff=512, norm=norm, ffn="gelu", place=place, bias=(norm == "layer"))
    r = train(c, steps=300, lr=lr, warmup=wu, log_every=100, clip=0)
    l100 = [l for s, l, g, _ in r["log"] if s == 100][0]
    print(f"{names[place]:>24} | {norm:>5} | {lr:6.0e} | {wu:>7} | {l100:8.3f} | {r['val']:8.4f} | {r['bpb']:9.3f}")
