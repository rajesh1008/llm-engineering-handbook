"""Section 7.8: a timing protocol fit for a decision. The same variants as measure.py, timed in interleaved rounds
(each round visits every variant in a fresh random order), so that a slow patch on a shared machine falls on all
variants rather than one. Reports, per variant, the median over rounds of decode ms/step at batch 16, its range, and
the paired ratio to the baseline (computed within each round), plus the machine's load average before and after."""
import sys, os, time, copy, random, statistics, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 timing_protocol.py")
warnings.filterwarnings("ignore")
import torch, torch.nn as nn
import evalkit as E
torch.manual_seed(0); torch.set_num_threads(8)
ROUNDS, STEPS, BATCH = 9, 16, 16

base, tok = E.load(E.SMOL)

def half_mlp(m):
    for blk in m.model.layers:
        mlp = blk.mlp; n = mlp.down_proj.weight.shape[1] // 2
        for nm in ("gate_proj", "up_proj"):
            old = getattr(mlp, nm); new = nn.Linear(old.in_features, n, bias=False); new.weight.data = old.weight.data[:n].clone(); setattr(mlp, nm, new)
        old = mlp.down_proj; new = nn.Linear(n, old.out_features, bias=False); new.weight.data = old.weight.data[:, :n].clone(); mlp.down_proj = new
    return m

def int8_dynamic(m):
    m.model.layers = torch.ao.quantization.quantize_dynamic(m.model.layers, {nn.Linear: torch.ao.quantization.per_channel_dynamic_qconfig})
    return m

variants = {"float32 baseline": base, "bfloat16": copy.deepcopy(base).to(torch.bfloat16),
            "6 blocks removed": E.drop_blocks(copy.deepcopy(base), [13, 14, 15, 16, 17, 18]),
            "half of FFN neurons removed": half_mlp(copy.deepcopy(base)),
            "INT8 dynamic (per-channel W)": int8_dynamic(copy.deepcopy(base))}

x = torch.randint(100, 20000, (BATCH, 64), generator=torch.Generator().manual_seed(0))
def one_round(m):
    """Median ms per decode step at batch 16 (after 2 discarded steps), and CPU-seconds per 1,000 tokens."""
    ts = []
    with torch.no_grad():
        out = m(x, use_cache=True); past = out.past_key_values; nxt = out.logits[:, -1:].argmax(-1)
        c0 = time.process_time()
        for _ in range(STEPS + 2):
            t0 = time.perf_counter(); out = m(nxt, past_key_values=past, use_cache=True); ts.append(time.perf_counter() - t0)
            past = out.past_key_values; nxt = out.logits[:, -1:].argmax(-1)
        cpu = time.process_time() - c0
    return statistics.median(ts[2:]) * 1e3, cpu / (BATCH * (STEPS + 2)) * 1e3

for m in variants.values():          # one untimed warm-up round
    one_round(m)
la0 = os.getloadavg()
rng = random.Random(0)
ms = {k: [] for k in variants}; cpus = {k: [] for k in variants}
for r in range(ROUNDS):
    order = list(variants); rng.shuffle(order)
    for k in order:
        a, c = one_round(variants[k]); ms[k].append(a); cpus[k].append(c)
la1 = os.getloadavg()

print(f"load average (1 min) before {la0[0]:.2f}, after {la1[0]:.2f}; {ROUNDS} interleaved rounds, decode at batch {BATCH}, 8 threads")
print(f"   {'variant':>28} | {'median ms':>9} | {'range ms':>15} | {'paired ratio: median [min, max]':>31} | {'CPU-s per 1k tok':>16}")
for k in variants:
    ratios = sorted(a / b for a, b in zip(ms[k], ms["float32 baseline"]))
    print(f"   {k:>28} | {statistics.median(ms[k]):9.2f} | {min(ms[k]):6.2f} - {max(ms[k]):6.2f} | "
          f"{statistics.median(ratios):11.2f} [{ratios[0]:5.2f}, {ratios[-1]:5.2f}]{'':>9} | {statistics.median(cpus[k]):16.2f}")
