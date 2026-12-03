"""Why RoPE breaks latent-attention absorption, the decoupled fix, and stretching RoPE past its training length."""
import sys, os, time, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch03 decoupled_rope.py")
import torch
torch.manual_seed(0); torch.set_num_threads(8)

def rope(x, pos, base=10000.0):
    """Rotate pairs (x[2i], x[2i+1]) of the last dim by pos * base^(-2i/d). x: (..., d), pos: int or (T,)"""
    d = x.shape[-1]
    inv = base ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    ang = torch.as_tensor(pos, dtype=torch.float64).reshape(-1, 1) * inv          # (T, d/2)
    c, s = torch.cos(ang), torch.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2], out[..., 1::2] = x1 * c - x2 * s, x1 * s + x2 * c
    return out

D, hd, r = 256, 64, 32
X = torch.randn(D, dtype=torch.float64); C = torch.randn(r, dtype=torch.float64)   # query token input, cached latent
W_q = torch.randn(hd, D, dtype=torch.float64) / D ** 0.5
W_uk = torch.randn(hd, r, dtype=torch.float64) / r ** 0.5
absorbed = W_q.T @ W_uk                 # (D x r): precomputed once, what MLA wants to use at decode time
print("1) RoPE applied to keys rebuilt from the latent, versus one precomputed absorbed matrix")
print(f"{'query pos':>9} {'key pos':>8} | {'true score':>10} | {'absorbed':>9}")
for m, n in [(7, 7), (7, 5), (900, 898), (900, 100)]:
    true = (rope(W_q @ X, m) * rope(W_uk @ C, n)).sum().item()
    print(f"{m:>9} {n:>8} | {true:10.4f} | {(X @ absorbed @ C).item():9.4f}")
print("   the absorbed score ignores position; R_m^T R_n depends on m - n, so it cannot be folded in once")

# 2) Decoupled RoPE: content part via the latent (no rotation), position part via a small shared rotary key
d_r = 16
W_qr = torch.randn(d_r, D, dtype=torch.float64) / D ** 0.5        # per-head rotary query
W_kr = torch.randn(d_r, D, dtype=torch.float64) / D ** 0.5        # ONE rotary key shared by all heads, cached
Xk = torch.randn(D, dtype=torch.float64)                           # the key token's input
k_rope_cached = lambda n: rope(W_kr @ Xk, n)                       # computed once at write time, cached
print("\n2) decoupled: score = q_C . k_C (absorbed, position-free) + q_R . k_R (rotated, small)")
print(f"{'query pos':>9} {'key pos':>8} | {'naive (rebuild k)':>17} | {'absorbed + rope part':>20}")
for m, n in [(7, 7), (7, 5), (900, 898), (900, 100)]:
    naive = (W_q @ X) @ (W_uk @ C) + (rope(W_qr @ X, m) * rope(W_kr @ Xk, n)).sum()
    fast = X @ absorbed @ C + (rope(W_qr @ X, m) * k_rope_cached(n)).sum()
    print(f"{m:>9} {n:>8} | {naive.item():17.6f} | {fast.item():20.6f}")
print(f"   cache per token per layer: latent r={r} + shared rotary key d_r={d_r} = {r + d_r} numbers")

# 3) Stretching RoPE: SmolLM2-135M was trained to 8,192 positions; feed it 16,384
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
name = "HuggingFaceTB/SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(name)
p = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
text = "".join(pq.read_table(p).column("text").to_pylist())
N = 16_384
ids = tok(text[:200_000], return_tensors="pt").input_ids[:, :N]
print(f"\n3) {name}, max_position_embeddings 8,192, one {ids.shape[1]:,}-token stretch of WikiText-103 test")
def loss_by_bucket(rope_params):
    cfg = AutoConfig.from_pretrained(name)
    cfg.rope_parameters = rope_params
    m = AutoModelForCausalLM.from_pretrained(name, config=cfg, dtype=torch.float32, attn_implementation="sdpa").eval()
    with torch.no_grad():
        logits = m(ids).logits[0, :-1]
    nll = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="none")
    return [nll[i:i + 2048].mean().item() for i in range(0, N - 1, 2048)]
variants = {
    "default RoPE":           {"rope_type": "default", "rope_theta": 100000.0},
    "linear interp. x2":      {"rope_type": "linear", "rope_theta": 100000.0, "factor": 2.0},
    "YaRN x2":                {"rope_type": "yarn", "rope_theta": 100000.0, "factor": 2.0,
                               "original_max_position_embeddings": 8192},
}
print("mean next-token loss (nats) per 2,048-token block, no fine-tuning:")
print(f"{'positions':>20} | " + " | ".join(f"{v:>17}" for v in variants))
res = {}
for v, rp in variants.items():
    t = time.time(); res[v] = loss_by_bucket(rp)
for i in range(len(res["default RoPE"])):
    lo, hi = i * 2048, min((i + 1) * 2048, N) - 1
    tag = "  <- beyond 8,192" if lo >= 8192 else ""
    print(f"{lo:>9,}-{hi:>9,} | " + " | ".join(f"{res[v][i]:17.3f}" for v in variants) + tag)
