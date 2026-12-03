"""Section 7.9: an end-to-end compression decision for Kestrel, at toy scale. Candidates built from the chapter's
techniques are held to the gates set in Section 7.2 before any of them was measured, and to the systems numbers of
Section 7.8. Needs /workspace/ch07-work/student_kd.pt from distill_recover.py (the 24-block student after recovery)."""
import sys, os, time, copy, io, statistics, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 end_to_end.py")
warnings.filterwarnings("ignore")
import torch, torch.nn as nn
import evalkit as E
from quant import quantise_model, hessians, gptq_model, packed_mb
torch.manual_seed(0); torch.set_num_threads(8)

base, tok = E.load(E.SMOL)
sets = E.eval_sets(tok)
ref = E.ref_logprobs(base, sets["kl"])
b = E.measure(base, tok, ref, sets)
GATES = [("Kestrel perplexity <= 1.05 x baseline", lambda r: r["kestrel"] <= 1.05 * b["kestrel"]),
         ("KL from baseline <= 0.05 nats", lambda r: r["kl"] <= 0.05),
         ("rare-fact accuracy >= 75%", lambda r: r["rare"] >= 0.75)]

ck = torch.load("/workspace/ch07-work/student_kd.pt")
def student():
    s = E.drop_blocks(copy.deepcopy(base), ck["drop"]); s.load_state_dict(ck["state_dict"]); return s.eval()

def int8_dynamic(m):
    m.model.layers = torch.ao.quantization.quantize_dynamic(m.model.layers, {nn.Linear: torch.ao.quantization.per_channel_dynamic_qconfig})
    return m

def decode_ms(m, batch, steps=24):
    x = torch.randint(100, 20000, (batch, 64), generator=torch.Generator().manual_seed(0)); ts = []
    with torch.no_grad():
        out = m(x, use_cache=True); past = out.past_key_values; nxt = out.logits[:, -1:].argmax(-1)
        for _ in range(steps):
            t0 = time.perf_counter(); out = m(nxt, past_key_values=past, use_cache=True); ts.append(time.perf_counter() - t0)
            past = out.past_key_values; nxt = out.logits[:, -1:].argmax(-1)
    return statistics.median(ts[2:]) * 1e3

Hs = hessians(base, sets["calib"])
mb16 = sum(p.numel() for p in base.parameters()) * 2 / 1e6
cands = []
cands.append(("A  baseline in bfloat16", copy.deepcopy(base).to(torch.bfloat16), mb16, "bf16"))
m = copy.deepcopy(base); cands.append(("B  INT8 weights, per-channel RTN", m, quantise_model(m, 8, None, True), "no INT8xbf16 kernel here"))
m = gptq_model(copy.deepcopy(base), Hs, 4, 128, False); cands.append(("C  INT4 g128 weights, GPTQ", m, packed_mb(m, 4, 128, False), "no INT4 kernel here"))
cands.append(("D  INT8 dynamic W8A8 (real kernel)", int8_dynamic(copy.deepcopy(base)), packed_mb(base, 8, None, True), "int8"))
s = student(); cands.append(("E  24 blocks + KD recovery", s, sum(p.numel() for p in s.parameters()) * 2 / 1e6, "fp32"))
s = student(); Hs2 = hessians(s, sets["calib"])
cands.append(("F  E + INT4 g128 GPTQ", gptq_model(s, Hs2, 4, 128, False), None, "no INT4 kernel here"))
cands[-1] = (cands[-1][0], cands[-1][1], packed_mb(cands[-1][1], 4, 128, False), cands[-1][3])
cands.append(("G  E + INT8 dynamic (real kernel)", int8_dynamic(student()), packed_mb(student(), 8, None, True), "int8"))

print(f"1. Gates (set in Section 7.2 before any candidate was measured); baseline Kestrel perplexity {b['kestrel']:.2f}")
for g, _ in GATES: print(f"   - {g}")
print("\n2. Candidates")
print("   " + E.HEAD + " | gates | weight MB (packed, 16-bit embeddings)")
res = {}
for name, m, mb, _ in cands:
    r = E.measure(m, tok, ref, sets); ok = [f(r) for _, f in GATES]; res[name] = (r, all(ok))
    print("   " + E.row(name, m, r) + f" | {''.join('P' if o else 'F' for o in ok):>5} | {mb:9.0f}", flush=True)

print("\n3. Decode speed on the box CPU (median ms per step, 8 threads), for candidates that have a real kernel here")
print(f"   {'candidate':>36} | {'batch 1':>7} | {'batch 16':>8}")
for name, m, _, kern in [("   float32 baseline", base, None, "fp32")] + cands:
    if kern.startswith("no "):
        print(f"   {name:>36} | {'-':>7} | {'-':>8}   ({kern})"); continue
    print(f"   {name:>36} | {decode_ms(m, 1):7.2f} | {decode_ms(m, 16):8.2f}", flush=True)

print("\n4. Projection to Kestrel's 8B model (arithmetic, not a measurement): weight GB and the bandwidth floor of Listing 7.1")
N, BW = 8.03e9, 3.0e12      # ASSUMED 3 TB/s, as in Listing 7.1
kv32 = 32 * 2048 * 2 * 32 * 8 * 128 * 2
for label, frac, bpw in (("bf16, 32 blocks", 1.0, 16), ("INT8, 32 blocks", 1.0, 8 + 16 / 4096), ("INT4 g128, 32 blocks", 1.0, 4 + 20 / 128),
                         ("bf16, 26 blocks (6 of 32 removed)", 26 / 32, 16), ("INT4 g128, 26 blocks", 26 / 32, 4 + 20 / 128)):
    emb = 2 * 128256 * 4096          # input embedding and output head of Llama 3.1 8B, kept in 16-bit
    w = ((N - emb) * frac * bpw / 8 + emb * 2) / 1e9
    kv = kv32 * frac / 1e9
    print(f"   {label:>32}: weights {w:5.1f} GB, KV at batch 32 x 2,048 {kv:4.1f} GB, floor {(w + kv) * 1e9 / BW * 1e3:5.2f} ms/step, fits 24 GB: {w + kv < 24}")
