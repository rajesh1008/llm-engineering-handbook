"""Multi-head latent attention: cache a small latent per token, rebuild keys and values from it."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch03 latent_attention.py")
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(8)

class LatentAttention(nn.Module):
    """MLA without the rotary part (Section 3.9 adds it). Caches c_kv of width r per token."""
    def __init__(self, d, H, hd, r):
        super().__init__()
        self.H, self.hd, self.r = H, hd, r
        self.W_q = nn.Linear(d, H * hd, bias=False)
        self.W_dkv = nn.Linear(d, r, bias=False)          # down-projection: this output is what we cache
        self.W_uk = nn.Linear(r, H * hd, bias=False)      # up-projections rebuild per-head keys and values
        self.W_uv = nn.Linear(r, H * hd, bias=False)
        self.W_o = nn.Linear(H * hd, d, bias=False)
    def naive(self, x_new, c_cache):
        """Rebuild full K and V from the cached latent, then ordinary attention."""
        B, T, _ = c_cache.shape
        q = self.W_q(x_new).view(B, -1, self.H, self.hd).transpose(1, 2)
        k = self.W_uk(c_cache).view(B, T, self.H, self.hd).transpose(1, 2)
        v = self.W_uv(c_cache).view(B, T, self.H, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.W_o(y.transpose(1, 2).reshape(B, -1, self.H * self.hd))
    def absorbed(self, x_new, c_cache):
        """Never materialise K or V: fold W_uk into the query and W_uv into the output."""
        B, T, _ = c_cache.shape
        q = self.W_q(x_new).view(B, -1, self.H, self.hd)                  # (B, 1, H, hd)
        Wuk = self.W_uk.weight.view(self.H, self.hd, self.r)               # per-head (hd x r)
        q_lat = torch.einsum("bthd,hdr->bhtr", q, Wuk)                     # query moved into latent space
        s = q_lat @ c_cache.unsqueeze(1).transpose(-2, -1) / self.hd ** 0.5   # (B, H, 1, T)
        ctx = torch.softmax(s, -1) @ c_cache.unsqueeze(1)                  # (B, H, 1, r): mix of latents
        Wuv = self.W_uv.weight.view(self.H, self.hd, self.r)
        y = torch.einsum("bhtr,hdr->bthd", ctx, Wuv).reshape(B, -1, self.H * self.hd)
        return self.W_o(y)

d, H, hd, r = 1024, 16, 64, 128
mla = LatentAttention(d, H, hd, r)
ctx_tokens = torch.randn(1, 300, d)
c_cache = mla.W_dkv(ctx_tokens)                    # (1, 300, 128): all we keep per token
x_new = torch.randn(1, 1, d)
with torch.no_grad():
    a, b = mla.naive(x_new, c_cache), mla.absorbed(x_new, c_cache)
print(f"d={d}, {H} heads x {hd}, latent r={r}")
print("absorbed path equals naive path:", torch.allclose(a, b, atol=1e-4), f"(max diff {(a - b).abs().max():.2e})")
print(f"cached numbers per token per layer: MHA {2 * H * hd:,} | GQA-4 {2 * 4 * hd:,} | MQA {2 * hd:,} | MLA {r:,}")
print(f"attention parameters: MLA {sum(p.numel() for p in mla.parameters()):,} vs MHA {4 * d * d:,}")

# Real configs: DeepSeek-V3 caches kv_lora_rank + qk_rope_head_dim numbers per token per layer
from huggingface_hub import hf_hub_download
c = json.load(open(hf_hub_download("deepseek-ai/DeepSeek-V3", "config.json")))
keys = ["num_hidden_layers", "num_attention_heads", "kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"]
print("\nDeepSeek-V3 config:", ", ".join(f"{k}={c[k]}" for k in keys))
mla_n = c["kv_lora_rank"] + c["qk_rope_head_dim"]
mha_n = c["num_attention_heads"] * (c["qk_nope_head_dim"] + c["qk_rope_head_dim"] + c["v_head_dim"])
print(f"per token per layer: MLA caches {mla_n} numbers; the same heads as plain MHA would cache {mha_n:,} ({mla_n / mha_n:.2%})")

# Retrofitting a latent onto a trained model: project GPT-2's joint K|V output onto r directions
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("gpt2")
here = os.path.join(os.path.dirname(__file__), "data")
ids = tok(open(os.path.join(here, "eval_text.txt")).read(), return_tensors="pt").input_ids
cal = tok(open(os.path.join(here, "calib_text.txt")).read(), return_tensors="pt").input_ids
torch.manual_seed(0)   # top up calibration with 1,200 tokens sampled from GPT-2 itself, so K|V has >768 rows
with torch.no_grad():
    cal = torch.cat([cal, AutoModelForCausalLM.from_pretrained("gpt2").eval().generate(
        cal[:, :20], max_new_tokens=1200, do_sample=True, top_k=50, pad_token_id=tok.eos_token_id)], 1)[:, :1024]
def ppl(m):
    with torch.no_grad(): return torch.exp(m(ids, labels=ids).loss).item()
def load(): return AutoModelForCausalLM.from_pretrained("gpt2").eval()

def collect_inputs(m):
    xs = []
    hooks = [blk.attn.register_forward_pre_hook(lambda mod, args, kw: xs.append(kw.get("hidden_states", args[0] if args else None)[0].detach()), with_kwargs=True)
             for blk in m.transformer.h]
    with torch.no_grad(): m(cal)
    for h in hooks: h.remove()
    return xs

def to_latent(m, r, how, xs=None):
    """Replace W_kv by W_kv P, with P a rank-r projector; the cache would hold x W_kv U_r (r numbers)."""
    for i, blk in enumerate(m.transformer.h):
        W = blk.attn.c_attn.weight.data[:, 768:]                 # (768, 1536): keys | values
        M = W if how == "weights" else xs[i] @ W                 # SVD of weights, or of real K|V activations
        U = torch.linalg.svd(M, full_matrices=False).Vh[:r].T    # (1536, r)
        blk.attn.c_attn.weight.data[:, 768:] = W @ U @ U.T
    return m

xs = collect_inputs(load())
print(f"\nGPT-2 small, {ids.shape[1]} eval tokens; latent fitted on {cal.shape[1]} separate calibration tokens (our text + GPT-2 samples); no retraining")
print(f"original (caches 1,536 numbers/token/layer): perplexity {ppl(load()):.2f}")
print(f"{'latent r':>8} | {'cache vs MHA':>12} | {'weight SVD':>10} | {'activation SVD':>14} | equal-budget GQA (mean-pooled)")
gqa_ref = {768: "6 KV heads", 384: "3 KV heads", 256: "2 KV heads", 128: "1 KV head"}
for rr in [768, 512, 384, 256, 128, 64]:
    pw, pa = ppl(to_latent(load(), rr, "weights")), ppl(to_latent(load(), rr, "acts", xs))
    print(f"{rr:>8} | {rr / 1536:12.2f} | {pw:10.2f} | {pa:14.2f} | {gqa_ref.get(rr, '')}")
print("(GQA perplexities at the same budgets are in gqa.py's output)")
