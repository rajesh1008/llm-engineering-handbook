"""Section 4.1: a tour of one decoder block in two real models, GPT-2 small (2019) and SmolLM2-135M (2024)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from env_header import header
header("ch04 block_tour.py")
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from kgpt import from_gpt2, from_llama, apply_rope, rope_tables
torch.manual_seed(0)
torch.set_num_threads(8)

smol_hf = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", dtype=torch.float32).eval()
gpt2_hf = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32).eval()
print("== SmolLM2-135M, decoder layer 0 as Hugging Face prints it")
print(smol_hf.model.layers[0])
print(f"(and {len(smol_hf.model.layers) - 1} more identical layers, then {smol_hf.model.norm} and lm_head)\n")

models = {"GPT-2 small": from_gpt2(gpt2_hf), "SmolLM2-135M": from_llama(smol_hf)}

def breakdown(m):
    c, b = m.c, m.blocks
    emb = m.tok.weight.numel() + (m.pos.weight.numel() if m.pos is not None else 0)
    attn = sum(p.numel() for blk in b for p in blk.attn.parameters())
    ffn = sum(p.numel() for blk in b for p in blk.ffn.parameters())
    norm = sum(p.numel() for blk in b for n in (blk.n1, blk.n2) for p in n.parameters())
    norm += sum(p.numel() for p in m.norm.parameters())
    head = 0 if c.tie else m.head.weight.numel()
    return {"embeddings": emb, "attention": attn, "feed-forward": ffn, "norms": norm, "output head": head}

print("== Where the parameters are (tied output head counted once, inside embeddings)")
rows = {k: breakdown(m) for k, m in models.items()}
print(f"{'component':>14} | {'GPT-2 small':>20} | {'SmolLM2-135M':>20}")
for comp in rows["GPT-2 small"]:
    cells = []
    for k, m in models.items():
        v = rows[k][comp]
        cells.append(f"{v:>12,} {100 * v / m.n_params():5.1f}%")
    print(f"{comp:>14} | {cells[0]:>20} | {cells[1]:>20}")
print(f"{'total':>14} | {models['GPT-2 small'].n_params():>12,}        | {models['SmolLM2-135M'].n_params():>12,}")
for k, m in models.items():
    c = m.c
    per_block = sum(p.numel() for p in m.blocks[0].parameters())
    print(f"{k}: {c.n_layers} blocks x {per_block:,} parameters per block, width {c.d}, FFN width {c.d_ff}")
print()

# Trace one Kestrel sentence through block 0 of SmolLM2, step by step, with the shapes.
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
text = "The claimant reported water damage to the bakery ceiling"
ids = tok(text, return_tensors="pt").input_ids
m = models["SmolLM2-135M"]
c, blk = m.c, m.blocks[0]
B, T = ids.shape
shape = lambda t: "x".join(str(s) for s in t.shape)
print(f"== One block, step by step: SmolLM2-135M block 0 on {T} tokens of {text!r}")
with torch.no_grad():
    x = m.tok(ids);                                   print(f"{'token embeddings':<34} {shape(x):>14}")
    h = blk.n1(x);                                    print(f"{'RMSNorm (input_layernorm)':<34} {shape(h):>14}")
    q = blk.attn.q(h).view(B, T, c.n_heads, c.hd).transpose(1, 2)
    k = blk.attn.k(h).view(B, T, c.n_kv, c.hd).transpose(1, 2)
    v = blk.attn.v(h).view(B, T, c.n_kv, c.hd).transpose(1, 2)
    print(f"{'queries  (9 heads)':<34} {shape(q):>14}")
    print(f"{'keys     (3 KV heads)':<34} {shape(k):>14}")
    print(f"{'values   (3 KV heads)':<34} {shape(v):>14}")
    cos, sin = rope_tables(c.hd, T, c.rope_theta)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    k3, v3 = k.repeat_interleave(3, 1), v.repeat_interleave(3, 1)
    a = F.scaled_dot_product_attention(q, k3, v3, is_causal=True)
    print(f"{'attention output per head':<34} {shape(a):>14}")
    a = blk.attn.o(a.transpose(1, 2).reshape(B, T, -1)); print(f"{'output projection o_proj':<34} {shape(a):>14}")
    x1 = x + a;                                       print(f"{'residual add  x + attn':<34} {shape(x1):>14}")
    h2 = blk.n2(x1);                                  print(f"{'RMSNorm (post_attention_layernorm)':<34} {shape(h2):>14}")
    gte, up = blk.ffn.gate(h2), blk.ffn.up(h2);       print(f"{'gate_proj and up_proj':<34} {shape(gte):>14}")
    f = blk.ffn.down(F.silu(gte) * up);               print(f"{'SiLU(gate) * up, then down_proj':<34} {shape(f):>14}")
    x2 = x1 + f;                                      print(f"{'residual add  x + ffn':<34} {shape(x2):>14}")
    print("block 0 by hand == kgpt block 0:", torch.allclose(x2, blk(x, (cos, sin)), atol=1e-5))
    logits, hidden = m(ids, return_hidden=True)
    print(f"{'... 29 more blocks, final norm, lm_head':<34} {shape(logits):>14}")
    nxt = logits[0, -1].softmax(-1).topk(3)
    print("top-3 next tokens:", [(tok.decode(int(i)), round(p.item(), 3)) for p, i in zip(nxt.values, nxt.indices)])
print()

print("== The residual stream: size of the running state, and how much each block changes it")
print("   (median over tokens except the first; rms = root mean square of the hidden vector)")
for name, mdl in models.items():
    t = AutoTokenizer.from_pretrained("gpt2" if name.startswith("GPT") else "HuggingFaceTB/SmolLM2-135M")
    i2 = t(text, return_tensors="pt").input_ids
    with torch.no_grad():
        _, hs = mdl(i2, return_hidden=True)
    print(f"-- {name}")
    L = len(hs) - 1
    for l in sorted(set([1, 2, 3, L // 4, L // 2, 3 * L // 4, L - 1, L])):
        prev, cur = hs[l - 1][0, 1:], hs[l][0, 1:]
        rms = cur.pow(2).mean(-1).sqrt().median().item()
        rel = ((cur - prev).norm(dim=-1) / prev.norm(dim=-1)).median().item()
        print(f"   after block {l:>2}: rms {rms:8.2f} | block changed it by {100 * rel:6.1f}%")
    first = hs[L // 2][0, 0].pow(2).mean().sqrt().item()
    print(f"   first token after block {L // 2}: rms {first:8.2f}")
