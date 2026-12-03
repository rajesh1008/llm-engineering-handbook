"""Section 8.9: serving many adapters on one base model. (1) A batch in which every request uses a different adapter,
computed three ways: merge-per-request, a Python loop over requests, and a gathered batched computation in the style of
Punica's BGMV / S-LoRA (one shared base matmul plus a per-row low-rank term). (2) They agree. (3) What each costs on
the CPU as the number of distinct adapters in a batch grows. (4) Memory: adapters against merged copies."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch08 multi_adapter.py")
import torch
torch.manual_seed(0); torch.set_num_threads(2)

d_in, d_out, r, n_adapters = 1024, 1024, 16, 64
W = torch.randn(d_out, d_in) / d_in ** 0.5
A = torch.randn(n_adapters, r, d_in) / d_in ** 0.5          # one (A, B) pair per tenant
B = torch.randn(n_adapters, d_out, r) * 0.01
scale = 2.0

def merged(x, ids):
    """Reference: build each request's merged weight and apply it. Correct, and what you do NOT want at scale."""
    return torch.stack([x[i] @ (W + scale * B[a] @ A[a]).T for i, a in enumerate(ids.tolist())])

def looped(x, ids):
    base = x @ W.T
    return base + torch.stack([scale * (x[i] @ A[a].T) @ B[a].T for i, a in enumerate(ids.tolist())])

def gathered(x, ids):
    """Shared base matmul for the whole batch, then a batched low-rank term with gathered adapter weights:
    shrink (x A^T, r numbers per token) and expand (B, back to d_out)."""
    base = x @ W.T
    s = torch.bmm(A[ids], x.unsqueeze(-1))                    # (batch, r, 1)
    return base + scale * torch.bmm(B[ids], s).squeeze(-1)

def timeit(f, *a, reps=21):
    """Median of `reps` timed calls after one warm-up; the median resists other jobs on a shared machine."""
    f(*a); ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(*a); ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2] * 1e3

print("1-2. Agreement on a batch of 32 decode tokens, each from a different tenant")
x = torch.randn(32, d_in); ids = torch.randint(0, n_adapters, (32,))
ref = merged(x, ids)
print(f"   max |looped - merged| = {(looped(x, ids) - ref).abs().max().item():.1e}, "
      f"max |gathered - merged| = {(gathered(x, ids) - ref).abs().max().item():.1e}")

print("\n3. Milliseconds per batch of 32 decode tokens on one 1024x1024 layer (2 CPU threads, median of 21), by distinct adapters in the batch")
print(f"   {'distinct':>8s} {'merge/request':>14s} {'loop':>8s} {'gathered':>9s} {'base only':>10s}")
for k in (1, 4, 32):
    ids = torch.arange(32) % k
    print(f"   {k:8d} {timeit(merged, x, ids):14.2f} {timeit(looped, x, ids):8.2f} {timeit(gathered, x, ids):9.2f} "
          f"{timeit(lambda x: x @ W.T, x):10.2f}")

print("\n4. Memory for 100 tenants of an 8B model (bf16), LoRA r=16 on all projections")
base_gb = 8.03e9 * 2 / 1e9; adapter_gb = 41.9e6 * 2 / 1e9
print(f"   one base + 100 adapters: {base_gb + 100 * adapter_gb:7.1f} GB   ({adapter_gb*1000:.0f} MB per adapter)")
print(f"   100 merged copies      : {100 * base_gb:7.1f} GB")
