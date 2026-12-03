"""Section 7.2: a baseline you can trust. (1) Record what the baseline is: weights hash, revision, dtype, threads and the
digests of the evaluation sets. (2) Measure it on every metric the chapter uses. (3) How much do the numbers move when
nothing that matters changes (batch size, threads, bf16)? (4) How much does the protocol (window length) change the
answer? (5) How wide are the error bars, and how much does pairing help to see a small real change?"""
import sys, os, time, math, hashlib, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 baseline.py")
import torch
import evalkit as E
from huggingface_hub import hf_hub_download
torch.manual_seed(0); torch.set_num_threads(8)

# 1. The record.
m, tok = E.load(E.SMOL)
sets = E.eval_sets(tok)
wfile = hf_hub_download(E.SMOL, "model.safetensors")
h = hashlib.sha256(open(wfile, "rb").read()).hexdigest()
print("1. Baseline record")
print(f"   model           {E.SMOL}")
print(f"   revision        {wfile.split('/snapshots/')[1].split('/')[0][:12]}")
print(f"   weights sha256  {h[:16]}...  ({os.path.getsize(wfile) / 1e6:.0f} MB on disk)")
print(f"   dtype, threads  {next(m.parameters()).dtype}, {torch.get_num_threads()}")
for k, v in sets.items():
    print(f"   eval set {k:8s} {v.shape[0]:3d} windows x {v.shape[1]:4d} tokens = {v.numel():6d} tokens, digest {E.digest(v)}")
print(f"   fact probe      {len(E.COMMON)} common + {len(E.RARE)} rare capitals, 40-way choice within each half")

# 2. The metrics.
t0 = time.perf_counter()
ref = E.ref_logprobs(m, sets["kl"])
base = E.measure(m, tok, ref, sets)
print(f"\n2. Baseline metrics (full suite took {time.perf_counter() - t0:.0f} s on the box)")
print("   " + E.HEAD)
print("   " + E.row("SmolLM2-135M float32", m, base))

# 3. Numeric noise: things that should not matter.
print("\n3. Same model, same data, different numeric path (wiki perplexity to 4 decimals)")
w = sets["wiki"]
a1 = E.ppl(m, w, B=8); a2 = E.ppl(m, w, B=8)
print(f"   run 1, batch 8, 8 threads        {a1:.4f}")
print(f"   run 2, batch 8, 8 threads        {a2:.4f}   identical: {a1 == a2}")
print(f"   batch 1, 8 threads               {E.ppl(m, w, B=1):.4f}")
torch.set_num_threads(1); p1 = E.ppl(m, w[:8], B=8)
torch.set_num_threads(8); p8 = E.ppl(m, w[:8], B=8)
print(f"   first 8 windows, 1 thread        {p1:.4f}   (8 threads: {p8:.4f})")
mb = E.load(E.SMOL, torch.bfloat16)[0]
rb = E.measure(mb, tok, ref, sets)
print("   " + E.HEAD)
print("   " + E.row("same weights in bfloat16", mb, rb))
del mb

# 4. Protocol: the same text, cut into windows of different lengths.
print("\n4. Same 16,384 test tokens, different window length (each window starts with no context)")
flat = sets["wiki"].reshape(-1)[:16384]
for T in (64, 128, 256, 512, 1024, 2048):
    print(f"   window {T:5d} tokens: perplexity {E.ppl(m, flat.view(-1, T), B=max(1, 4096 // T)):.2f}")

# 5. Error bars, unpaired and paired.
print("\n5. Uncertainty")
nb = E.window_nll(m, w)
g = torch.Generator().manual_seed(0)
def boot(x, n=2000):
    idx = torch.randint(0, len(x), (n, len(x)), generator=g)
    return x[idx].mean(1)
b = boot(nb).exp().sort().values
print(f"   wiki perplexity {nb.mean().exp():.2f}, 95% bootstrap interval over the 32 windows [{b[50]:.2f}, {b[1949]:.2f}]")
def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n); hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - hw, c + hw
lo, hi = wilson(base["rare"], len(E.RARE))
print(f"   rare-fact accuracy {base['rare']:.0%} on {len(E.RARE)} items, 95% Wilson interval [{lo:.0%}, {hi:.0%}]")
# A small real change: remove one block from the middle of the model and compare on the same windows.
m2 = E.load(E.SMOL)[0]; E.drop_blocks(m2, [15])
nb2 = E.window_nll(m2, w)
b2 = boot(nb2).exp().sort().values
print(f"   variant with block 15 removed: perplexity {nb2.mean().exp():.2f}, unpaired interval [{b2[50]:.2f}, {b2[1949]:.2f}]")
g = torch.Generator().manual_seed(0)
d = boot(nb2 - nb).exp().sort().values
print(f"   paired ratio variant/baseline {(nb2 - nb).mean().exp():.4f}, 95% interval [{d[50]:.4f}, {d[1949]:.4f}];"
      f" windows where the variant is worse: {(nb2 > nb).sum().item()}/32")
r2 = E.measure(m2, tok, ref, sets)
print("   " + E.HEAD)
print("   " + E.row("baseline", m, base))
print("   " + E.row("block 15 removed", m2, r2))
del m2

# 6. The second model used in this chapter.
mq, tq = E.load(E.QWEN)
sq = E.eval_sets(tq)
rq = E.measure(mq, tq, None, sq)
print("\n6. Baseline for the second model (its own tokenizer, so its perplexities are not comparable with SmolLM2's)")
for k, v in sq.items():
    print(f"   eval set {k:8s} {v.shape[0]:3d} windows x {v.shape[1]:4d} tokens, digest {E.digest(v)}")
print("   " + E.HEAD)
print("   " + E.row("Qwen2.5-0.5B float32", mq, rq))
