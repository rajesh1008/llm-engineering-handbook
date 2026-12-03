"""Section 7.6, part 1: round-to-nearest weight-only quantisation of SmolLM2-135M and Qwen2.5-0.5B. (1) How the weights
are distributed: the ratio of the largest weight to the typical one, per layer type. (2) The error of each format on
one matrix. (3) Perplexity, KL, agreement and the fact probe for INT8 and INT4 at different scale granularities, and
INT3/INT2 to show where it breaks. Embeddings stay in 16-bit; MB counts the bytes a packed format would need."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 quantise.py")
import torch, copy
import evalkit as E
from quant import qdq, quantise_model, linears, bits_per_weight
torch.manual_seed(0); torch.set_num_threads(8)

FORMATS = [("int8 per-tensor", 8, -1, True), ("int8 per-channel", 8, None, True),
           ("int4 per-channel", 4, None, True), ("int4 per-channel asym", 4, None, False),
           ("int4 group 128", 4, 128, True), ("int4 group 128 asym", 4, 128, False), ("int4 group 32 asym", 4, 32, False),
           ("int3 group 128 asym", 3, 128, False), ("int3 group 32 asym", 3, 32, False), ("int2 group 32 asym", 2, 32, False)]

for mname in (E.SMOL, E.QWEN):
    base, tok = E.load(mname)
    short = mname.split("/")[1]
    print(f"=== {short} ===")
    print("1. Weight distribution: max |w| / RMS(w) per matrix, median and max over the layers")
    kinds = {}
    for li, name, mod in linears(base):
        W = mod.weight.data
        kinds.setdefault(name, []).append((W.abs().max() / W.pow(2).mean().sqrt()).item())
    for k, v in kinds.items():
        v = torch.tensor(v)
        print(f"   {k:18s} median {v.median():6.1f}   max {v.max():6.1f}   (a Gaussian matrix of this size: about 5)")
    li = len(base.model.layers) // 2
    W = base.model.layers[li].mlp.down_proj.weight.data
    print(f"\n2. Relative error ||W - Q(W)|| / ||W|| for the down projection of block {li} ({W.shape[0]}x{W.shape[1]})")
    for fname, b, g, s in FORMATS:
        e = ((W - qdq(W, b, g, s)).norm() / W.norm()).item()
        print(f"   {fname:24s} {e:7.4f}   {bits_per_weight(b, g, W.shape[1], s, W.shape[0]):5.2f} bits/weight")
    sets = E.eval_sets(tok)
    ref = E.ref_logprobs(base, sets["kl"])
    mb16 = sum(p.numel() for p in base.parameters()) * 2 / 1e6
    print(f"\n3. Whole-model weight-only quantisation (round to nearest)")
    print("   " + E.HEAD + " | weight MB")
    print("   " + E.row("float32 baseline", base, E.measure(base, tok, ref, sets)) + f" | {mb16 * 2:9.0f}")
    bf = copy.deepcopy(base).to(torch.bfloat16)
    print("   " + E.row("bfloat16", bf, E.measure(bf, tok, ref, sets)) + f" | {mb16:9.0f}")
    del bf
    fl = FORMATS if mname == E.SMOL else [f for f in FORMATS if f[0] in ("int8 per-tensor", "int8 per-channel", "int4 per-channel", "int4 group 128 asym", "int3 group 128 asym")]
    for fname, b, g, s in fl:
        m = copy.deepcopy(base); mb = quantise_model(m, b, g, s)
        print("   " + E.row(fname, m, E.measure(m, tok, ref, sets)) + f" | {mb:9.0f}", flush=True)
        del m
    del base, ref
    print()
