"""Section 6.9: a budget for Kestrel's 8B continued-pretraining job, as arithmetic you can re-run with your own
numbers. Compute, wall-clock under three sustained-throughput assumptions, checkpoint sizes and cadence,
expected failures (rate scaled from the Llama 3 report's 54-day snapshot), evaluation, and a contingency."""
import math
from math import sqrt

# ---- inputs (change these) ----
N, D = 8.03e9, 400e6                 # parameters (Llama-3.1-8B config, Listing 6.1) and tokens in the archive
DEVICES = 8
PRICE = 2.50                         # ASSUMED dollars per accelerator-hour: a placeholder, replace with your quote
SMALL_N = 1.24e9                     # Llama-3.2-1B, used for pilot runs
PILOT_RUNS = 4                       # learning-rate / data-mix pilots at the small size, each on 400M tokens
EVAL_TOKENS, EVAL_EVERY = 2e6, 5     # held-out tokens per evaluation; one evaluation every 5 steps
TOK_PER_STEP = 1024 * 8192           # global batch: 1,024 sequences of 8,192 tokens (an assumption)
STORAGE_GBPS = 2.0                   # ASSUMED sustained checkpoint write bandwidth, GB/s, whole job
# Llama 3 report snapshot (brief-ch06): 419 unexpected interruptions, 54 days, up to 16,384 GPUs
LLAMA_INT, LLAMA_DAYS, LLAMA_GPUS = 419, 54, 16384

flops = 6 * N * D
print("Kestrel 8B continued pretraining: budget arithmetic (all inputs at the top of code/ch06/budget.py)")
print(f"\n1. Compute: 6 x {N / 1e9:.2f}B x {D / 1e6:.0f}M tokens = {flops:.2e} FLOPs; steps of {TOK_PER_STEP / 1e6:.1f}M tokens: {math.ceil(D / TOK_PER_STEP)}")
print(f"   {'sustained TFLOP/s/device':>25} | {'hours, 1 device':>15} | {'hours, 8 devices':>16} | {'device-hours':>12} | {'dollars':>8}")
for tf in (200, 300, 400):
    h1 = flops / (tf * 1e12) / 3600
    print(f"   {tf:>25} | {h1:15.1f} | {h1 / DEVICES:16.1f} | {h1:12.1f} | {h1 * PRICE:8.0f}")

main_h = flops / (300e12) / 3600                      # planning figure: 300 TFLOP/s sustained
pilot_h = PILOT_RUNS * 6 * SMALL_N * D / (300e12) / 3600
steps = math.ceil(D / TOK_PER_STEP)
evals = steps // EVAL_EVERY + 1
eval_h = evals * 2 * N * EVAL_TOKENS / (300e12) / 3600      # forward only: 2 FLOPs per parameter per token
base = main_h + pilot_h + eval_h
print(f"\n2. Budget at the 300 TFLOP/s planning figure (device-hours)")
rows = [("main run", main_h), (f"{PILOT_RUNS} pilots at 1.24B on 400M tokens", pilot_h),
        (f"{evals} evaluations of {EVAL_TOKENS / 1e6:.0f}M tokens (forward only)", eval_h)]
for n, h in rows:
    print(f"   {n:>46}: {h:6.1f}")
cont = 0.30 * base
print(f"   {'30% contingency (restarts, reruns, debugging)':>46}: {cont:6.1f}")
tot = base + cont
print(f"   {'total':>46}: {tot:6.1f} device-hours = {tot / DEVICES:.1f} hours on {DEVICES} devices = ${tot * PRICE:,.0f} at ${PRICE}/device-hour")

print("\n3. Checkpoints (bf16 weights 2 B + fp32 master 4 B + Adam moments 8 B = 14 B per parameter; gradients are not saved)")
full = 14 * N / 1e9
w = 2 * N / 1e9
print(f"   full training checkpoint: {full:.0f} GB ({full / DEVICES:.1f} GB per device when sharded over {DEVICES}); weights-only export: {w:.0f} GB")
t_ck = full / STORAGE_GBPS
print(f"   write time at {STORAGE_GBPS} GB/s: {t_ck:.0f} s per checkpoint ({100 * t_ck / (main_h * 3600 / 20):.1f}% of the time if taken every 5% of the run)")
print(f"   keeping the last 3 full checkpoints plus one weights export per 25% of the run: {3 * full + 4 * w:.0f} GB")

print("\n4. Failures: rate per device-day from the Llama 3 snapshot, scaled to other sizes")
rate = LLAMA_INT / (LLAMA_DAYS * LLAMA_GPUS)
print(f"   {LLAMA_INT} unexpected interruptions / ({LLAMA_DAYS} days x {LLAMA_GPUS:,} GPUs) = {rate:.2e} per device-day")
print(f"   {'devices':>8} | {'run length':>10} | {'expected interruptions':>22} | {'mean time between':>18} | checkpoint every (sqrt(2 C MTBF), C = write time)")
for dev, days in ((8, main_h / DEVICES / 24), (128, 1.0), (1024, 7.0), (16384, 54.0)):
    lam = rate * dev                                   # interruptions per day
    mtbf_s = 86400 / lam
    c = full / STORAGE_GBPS if dev == 8 else 60.0      # sharded writes at scale: assume 60 s
    iv = sqrt(2 * c * mtbf_s)
    mt = f"{mtbf_s / 3600:.1f} h" if mtbf_s < 86400 * 3 else f"{mtbf_s / 86400:.0f} days"
    print(f"   {dev:>8} | {days * 24:8.1f} h | {lam * days:22.2f} | {mt:>18} | {iv / 60:6.1f} min")
print("   (C = 60 s assumed for the sharded writes of the larger jobs; for 8 devices C is the write time above)")
