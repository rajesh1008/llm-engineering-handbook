"""Section 7.6, part 2: GPTQ against round-to-nearest. GPTQ quantises one input column at a time and spreads each
column's rounding error over the columns not yet quantised, weighted by the inverse Hessian H = X^T X of the layer's
calibration inputs. This version collects every layer's H from the unquantised model in one pass (the original method
re-collects inputs layer by layer after quantising the earlier ones), on 4,096 validation tokens."""
import sys, os, time, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 gptq.py")
import torch
import evalkit as E
from quant import quantise_model, hessians, gptq_model, packed_mb
torch.manual_seed(0); torch.set_num_threads(8)


for mname in (E.SMOL, E.QWEN):
    base, tok = E.load(mname)
    sets = E.eval_sets(tok)
    ref = E.ref_logprobs(base, sets["kl"])
    calib = sets["calib"]
    Hs = hessians(base, calib)
    short = mname.split("/")[1]
    print(f"=== {short} === (Hessians from {calib.numel()} calibration tokens)")
    print("   " + E.HEAD + " | weight MB | quantise s")
    fmts = [("int4 per-channel asym", 4, None, False), ("int4 group 128 asym", 4, 128, False),
            ("int3 group 128 asym", 3, 128, False), ("int3 group 32 asym", 3, 32, False)]
    if mname == E.QWEN: fmts = [fmts[0], fmts[2]]          # keeps the script inside the 20-minute limit
    for fname, b, g, s in fmts:
        for method in ("RTN", "GPTQ"):
            m = copy.deepcopy(base)
            t0 = time.perf_counter()
            if method == "RTN":
                mb = quantise_model(m, b, g, s)
            else:
                gptq_model(m, Hs, b, g, s); mb = packed_mb(m, b, g, s)
            t = time.perf_counter() - t0
            print("   " + E.row(f"{fname}, {method}", m, E.measure(m, tok, ref, sets)) + f" | {mb:9.0f} | {t:10.1f}", flush=True)
            del m
    del base, ref, Hs
    print()
