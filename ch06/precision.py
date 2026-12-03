"""Section 6.5: number formats for training. Ranges of the formats, small updates lost to rounding, FP16
gradient underflow and loss scaling on real kgpt gradients, four ways of training the same model, and FP8
quantisation of real SmolLM2-135M activations and weights with per-tensor and per-block scales."""
import sys, os, time, math, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
import torch, torch.nn.functional as F
import kgpt
from kgpt import Config, GPT
_rope = kgpt.apply_rope                                         # kgpt builds RoPE tables in float32; cast them to the
kgpt.apply_rope = lambda x, c, s: _rope(x, c.to(x.dtype), s.to(x.dtype))   # model's dtype for 16-bit runs
from corpus import get_corpus
from loop import get_batch, evaluate, lr_at, param_groups

header("ch06 precision.py")
torch.set_num_threads(8)
tok, tr, va = get_corpus()
cfg = Config(vocab=8192, d=192, n_layers=4, n_heads=4, n_kv=2, d_ff=512, ctx=128)
FMT = [("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16),
       ("fp8 e4m3", torch.float8_e4m3fn), ("fp8 e5m2", torch.float8_e5m2)]

print("1. The formats (torch.finfo)")
print(f"   {'format':>9} | {'bits':>4} | {'largest':>10} | {'smallest normal':>15} | {'eps (gap above 1)':>17}")
for n, dt in FMT:
    f = torch.finfo(dt)
    print(f"   {n:>9} | {f.bits:>4} | {f.max:10.4g} | {f.smallest_normal:15.4g} | {f.eps:17.4g}")

print("\n2. Adding an update of 1e-4 to a weight of 1.0, 1,000 times (the true answer is 1.1)")
for n, dt in FMT[:3]:
    w = torch.tensor(1.0, dtype=dt)
    for _ in range(1000):
        w = w + torch.tensor(1e-4, dtype=dt)
    print(f"   {n:>9}: {w.float().item():.6f}")

# 3. Real gradients: train briefly in float32, then compare FP16 gradients at several loss scales.
torch.manual_seed(0)
m = GPT(cfg)
opt = torch.optim.AdamW(param_groups(m, 0.1), lr=3e-3, betas=(0.9, 0.95))
g = torch.Generator().manual_seed(0)
for s in range(200):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s, 3e-3, 200, 20)
    x, y = get_batch(tr, 16, cfg.ctx, g)
    F.cross_entropy(m(x).flatten(0, 1), y.flatten()).backward(); opt.step(); opt.zero_grad(set_to_none=True)
x, y = get_batch(tr, 16, cfg.ctx, g)
F.cross_entropy(m(x).flatten(0, 1), y.flatten()).backward()
ref = torch.cat([p.grad.flatten() for p in m.parameters()]); m.zero_grad(set_to_none=True)
print(f"\n3. FP16 gradients of the same batch after 200 steps of float32 training ({ref.numel():,} values)")
print(f"   float32 reference: median |g| {ref.abs().median().item():.2e}, smallest nonzero {ref.abs()[ref != 0].min().item():.2e}, "
      f"share below FP16's smallest normal {(ref.abs() < 2 ** -14).float().mean().item():.0%}, below its smallest subnormal "
      f"{(ref.abs() < 2 ** -24).float().mean().item():.1%}")
print(f"   {'loss scale':>10} | {'flushed to zero':>15} | {'inf or nan':>10} | {'|grad norm error|':>17}")
m16 = copy.deepcopy(m).half()
for k in (0, 4, 8, 12, 16, 20, 24):
    S = 2.0 ** k
    m16.zero_grad(set_to_none=True)
    (F.cross_entropy(m16(x).float().flatten(0, 1), y.flatten()) * S).backward()
    g16 = torch.cat([p.grad.flatten() for p in m16.parameters()])
    bad = (~torch.isfinite(g16)).float().mean().item()
    gu = g16.float() / S
    zero = ((gu == 0) & (ref != 0)).float().mean().item()
    err = abs(gu.norm().item() - ref.norm().item()) / ref.norm().item() if bad == 0 else float("nan")
    print(f"   {'2^' + str(k):>10} | {zero:15.2%} | {bad:10.2%} | {err:17.2e}")


# 4. Training the same model four ways.
def run(mode, steps=300, B=16, peak=3e-3, seed=0):
    torch.manual_seed(seed)
    model = GPT(cfg)
    if mode == "pure bf16":
        model = model.bfloat16()
    master = None
    if mode == "fp16 + master + scaling":
        master = model; model = copy.deepcopy(master).half()
    opt = torch.optim.AdamW(param_groups(master or model, 0.1), lr=peak, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    scale, skipped, unchanged, t0 = 2.0 ** 16, 0, 0.0, time.perf_counter()
    nonfinite, bad_names = 0, set()
    for s in range(steps):
        for gr in opt.param_groups:
            gr["lr"] = lr_at(s, peak, steps, 30)
        x, y = get_batch(tr, B, cfg.ctx, gen)
        if mode == "bf16 autocast":
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = model(x)
            F.cross_entropy(logits.float().flatten(0, 1), y.flatten()).backward()
        elif master is not None:
            (F.cross_entropy(model(x).float().flatten(0, 1), y.flatten()) * scale).backward()
            gs = [p.grad.float() / scale for p in model.parameters()]
            if not all(torch.isfinite(q).all() for q in gs):             # overflow: skip the step, halve the scale
                scale /= 2; skipped += 1; model.zero_grad(set_to_none=True); continue
            for mp_, q in zip(master.parameters(), gs):
                mp_.grad = q
            if (s + 1) % 100 == 0:
                scale *= 2                                               # no overflow for a while: try a larger scale
        else:
            F.cross_entropy(model(x).float().flatten(0, 1), y.flatten()).backward()
        tgt = master or model
        gn = torch.nn.utils.clip_grad_norm_(tgt.parameters(), 1.0)
        if not torch.isfinite(gn):                                       # a non-finite gradient: skip the step
            bad_names.update(n for n, p in tgt.named_parameters() if not torch.isfinite(p.grad).all())
            nonfinite += 1; opt.zero_grad(set_to_none=True); model.zero_grad(set_to_none=True); continue
        if mode == "pure bf16" and s == steps - 1:
            before = [p.detach().clone() for p in tgt.parameters()]
        opt.step(); opt.zero_grad(set_to_none=True); model.zero_grad(set_to_none=True)
        if master is not None:
            with torch.no_grad():
                for a, b in zip(model.parameters(), master.parameters()):
                    a.copy_(b.half())
        if mode == "pure bf16" and s == steps - 1:
            unchanged = sum((a == b.detach()).sum().item() for a, b in zip(before, tgt.parameters())) / sum(p.numel() for p in tgt.parameters())
    secs = time.perf_counter() - t0
    ev = (master or model).float() if mode != "fp32" else model
    return evaluate(ev, va, cfg.ctx), secs, skipped, scale, unchanged, nonfinite, sorted(bad_names)

print("\n4. The same kgpt (d=192, 4 layers), 300 steps of 16 x 128 tokens, peak lr 3e-3, four ways")
print(f"   {'mode':>24} | {'val loss':>8} | {'secs':>5} | notes")
for mode in ("fp32", "bf16 autocast", "pure bf16", "fp16 + master + scaling"):
    v, secs, sk, sc, un, nf, bn = run(mode)
    note = {"fp32": "reference", "bf16 autocast": "fp32 weights and optimizer, bf16 matmuls",
            "pure bf16": f"bf16 weights and Adam state; last step left {un:.0%} of weights unchanged",
            "fp16 + master + scaling": f"{sk} steps skipped for overflow, final loss scale 2^{int(math.log2(sc))}"}[mode]
    if nf:
        note += f"; {nf} step(s) skipped for a non-finite gradient in {', '.join(bn[:3])}"
    print(f"   {mode:>24} | {v:8.3f} | {secs:5.0f} | {note}")

# 5. FP8 on real tensors: SmolLM2-135M hidden states on Kestrel text, and one of its weight matrices.
from transformers import AutoModelForCausalLM, AutoTokenizer
name = "HuggingFaceTB/SmolLM2-135M"
tk = AutoTokenizer.from_pretrained(name); lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
kestrel = open(os.path.join(paths.CODE, "ch03", "data", "eval_text.txt"), encoding="utf8").read()
ids = tk(kestrel[:4000], return_tensors="pt").input_ids[:, :512]
with torch.no_grad():
    hs = lm(ids, output_hidden_states=True).hidden_states
X = hs[15][0]                                                  # residual stream entering layer 15: (512, 576)
Wt = lm.model.layers[15].mlp.gate_proj.weight.detach()         # (1536, 576)
E4 = torch.float8_e4m3fn; MAX = torch.finfo(E4).max

def q_tensor(t):
    s = t.abs().max() / MAX
    return (t / s).to(E4).float() * s

def q_tiles(t, rows, cols):
    R, C = t.shape
    v = t.reshape(R // rows, rows, C // cols, cols)
    s = v.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12) / MAX
    return ((v / s).to(E4).float() * s).reshape(R, C)

rel = lambda a, b: ((a - b).norm() / b.norm()).item()
zeros = lambda a, b: ((a == 0) & (b != 0)).float().mean().item()
print(f"\n5. FP8 (e4m3) on real SmolLM2-135M tensors: layer-15 input activations {tuple(X.shape)} on Kestrel text, "
      f"gate_proj weight {tuple(Wt.shape)}")
ch = X.abs().amax(0)
print(f"   activations: largest |x| {X.abs().max().item():.1f}, median |x| {X.abs().median().item():.3f}; "
      f"channels with max above 20x the median channel max: {(ch > 20 * ch.median()).sum().item()} of {X.shape[1]}")
tile = 128 if X.shape[1] % 128 == 0 else 64
print(f"   the first token alone holds |x| up to {X[0].abs().max().item():.0f}; every other token stays below "
      f"{X[1:].abs().max().item():.0f}")
print(f"   {'scheme':>28} | {'rel. error, all tokens':>22} | {'rel. error, tokens 2-512':>24} | {'flushed to zero':>15}")
for nm, qx in (("no scaling (cast directly)", X.to(E4).float()), ("one scale per tensor", q_tensor(X)),
               (f"one scale per 1x{tile} tile", q_tiles(X, 1, tile))):
    print(f"   {nm:>28} | {rel(qx, X):22.4f} | {rel(qx[1:], X[1:]):24.4f} | {zeros(qx, X):15.2%}")
ref_y = X @ Wt.T
for nm, qx, qw in (("bf16 inputs", X.bfloat16().float(), Wt.bfloat16().float()),
                   ("fp8, per-tensor scales", q_tensor(X), q_tensor(Wt)),
                   (f"fp8, 1x{tile} tiles / {tile}x{tile} blocks", q_tiles(X, 1, tile), q_tiles(Wt, tile, tile))):
    y = qx @ qw.T
    print(f"   matmul with {nm:>30}: output rel. error {rel(y, ref_y):.4f} (tokens 2-512: {rel(y[1:], ref_y[1:]):.4f})")
print(f"   (tiles of {tile}: SmolLM2's hidden size 576 is not a multiple of 128; DeepSeek-V3 uses 1x128 and 128x128)")
