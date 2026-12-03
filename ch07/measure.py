"""Section 7.8: measuring latency, throughput and energy fairly on the box CPU. (1) The same decoding step timed in
the ways people time it: first call, mean, median, best, p95, and with different thread counts. (2) Prefill and
decode, at batch 1 and 16, for the baseline and compressed variants (bfloat16, 6 blocks removed, half the
feed-forward neurons removed, PyTorch's INT8 dynamic quantisation), with CPU-seconds per token as the measurable
proxy for energy. Quality does not affect speed, so the pruned variants here keep an arbitrary subset."""
import sys, os, time, copy, io, statistics, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 measure.py")
warnings.filterwarnings("ignore")
import torch, torch.nn as nn
import evalkit as E
torch.manual_seed(0); torch.set_num_threads(8)

base, tok = E.load(E.SMOL)
x1 = torch.randint(100, 20000, (1, 64))

def decode_times(m, batch, steps, prompt=64, threads=8):
    torch.set_num_threads(threads)
    x = torch.randint(100, 20000, (batch, prompt), generator=torch.Generator().manual_seed(0))
    ts = []
    with torch.no_grad():
        out = m(x, use_cache=True); past = out.past_key_values; nxt = out.logits[:, -1:].argmax(-1)
        for _ in range(steps):
            t0 = time.perf_counter()
            out = m(nxt, past_key_values=past, use_cache=True)
            ts.append(time.perf_counter() - t0)
            past = out.past_key_values; nxt = out.logits[:, -1:].argmax(-1)
    torch.set_num_threads(8)
    return ts

print("1. One model (SmolLM2-135M float32), one decoding step at batch 1, timed six ways (ms)")
fresh = E.load(E.SMOL)[0]
ts = decode_times(fresh, 1, 60)
q = sorted(ts[1:])
print(f"   very first step after loading      {ts[0] * 1e3:8.2f}")
print(f"   mean of all 60 steps               {statistics.mean(ts) * 1e3:8.2f}")
print(f"   mean of steps 2-60 (warm)          {statistics.mean(ts[1:]) * 1e3:8.2f}")
print(f"   median of warm steps               {statistics.median(q) * 1e3:8.2f}")
print(f"   best warm step                     {q[0] * 1e3:8.2f}")
print(f"   95th percentile of warm steps      {q[int(0.95 * len(q))] * 1e3:8.2f}")
print("   threads | median ms/step batch 1 | median ms/step batch 16")
for th in (1, 2, 4, 8):
    a = statistics.median(decode_times(base, 1, 20, threads=th)[2:]); b = statistics.median(decode_times(base, 16, 20, threads=th)[2:])
    print(f"   {th:7d} | {a * 1e3:22.2f} | {b * 1e3:23.2f}")
del fresh

def bytes_of(m):
    buf = io.BytesIO(); torch.save(m.state_dict(), buf); return buf.tell()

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

variants = [("float32 baseline", base), ("bfloat16", copy.deepcopy(base).to(torch.bfloat16)),
            ("6 blocks removed", E.drop_blocks(copy.deepcopy(base), [13, 14, 15, 16, 17, 18])),
            ("half of FFN neurons removed", half_mlp(copy.deepcopy(base))),
            ("INT8 dynamic (per-channel W)", int8_dynamic(copy.deepcopy(base)))]

print("\n2. Prefill and decode on the box CPU, 8 threads. Prefill: best of 5. Decode: median of 30 warm steps after a 64-token prompt")
print(f"   {'variant':>28} | {'state MB':>8} | {'prefill 1x512 ms':>16} | {'decode b1 ms':>12} | {'decode b16 ms':>13} | {'tok/s b16':>9} | {'CPU-s per 1k tok b16':>20}")
xp = torch.randint(100, 20000, (1, 512), generator=torch.Generator().manual_seed(1))
rows = {}
for name, m in variants:
    with torch.no_grad():
        m(xp[:, :32], use_cache=False)
        pf = []
        for _ in range(5):
            t0 = time.perf_counter(); m(xp, use_cache=False); pf.append(time.perf_counter() - t0)
    d1 = statistics.median(decode_times(m, 1, 32)[2:])
    c0 = time.process_time(); w0 = time.perf_counter()
    d16 = decode_times(m, 16, 32)
    cpu = time.process_time() - c0
    d16m = statistics.median(d16[2:])
    rows[name] = cpu / (16 * 32) * 1e3
    print(f"   {name:>28} | {bytes_of(m) / 1e6:8.0f} | {min(pf) * 1e3:16.1f} | {d1 * 1e3:12.2f} | {d16m * 1e3:13.2f} | {16 / d16m:9.0f} | {cpu / (16 * 32) * 1e3:20.2f}", flush=True)

print("\n3. Quality of the one variant that changes numerics in a way the rest of the chapter has not measured")
sets = E.eval_sets(tok); ref = E.ref_logprobs(base, sets["kl"])
print("   " + E.HEAD)
for name in ("float32 baseline", "INT8 dynamic (per-channel W)"):
    m = dict(variants)[name]
    print("   " + E.row(name, m, E.measure(m, tok, ref, sets)))

print("\n4. Energy. Power counters on this machine:", "RAPL present" if os.path.exists("/sys/class/powercap/intel-rapl") else "none visible (no /sys/class/powercap)")
P = 15.0   # ASSUMED watts per fully busy core: an assumption for illustration only, not a measurement
print(f"   With an ASSUMED {P:.0f} W per busy core (an assumption, not measured): joules per 1,000 generated tokens at batch 16")
for name, c in rows.items():
    print(f"   {name:>28}: {c:6.2f} CPU-s x {P:.0f} W = {c * P:7.1f} J, {c / rows['float32 baseline']:5.2f}x the baseline")
