"""Break-even between paying per token for a hosted model and self-hosting.
All prices are ASSUMPTIONS for illustration, not quotes from any vendor. Change them."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch01 build_vs_buy.py")

A = dict(
    api_in_per_m=1.25,      # assumed USD per million input tokens
    api_out_per_m=10.00,    # assumed USD per million output tokens
    in_tokens=3000,         # average prompt tokens per request (RAG context included)
    out_tokens=400,         # average completion tokens
    gpu_hour=2.50,          # assumed USD per GPU-hour, on-demand
    gpus_min=2,             # minimum GPUs kept warm for availability (two replicas)
    tok_per_s_per_gpu=1800, # assumed sustained output tokens/s per GPU with batching
    eng_month=18000,        # assumed fully loaded monthly cost of on-call platform work
)
api_cost_req = (A["in_tokens"] * A["api_in_per_m"] + A["out_tokens"] * A["api_out_per_m"]) / 1e6
print("assumptions:")
for k, v in A.items(): print(f"  {k:>18} = {v}")
print(f"\nAPI cost per request: ${api_cost_req:.5f}\n")
print(f"{'requests/day':>13} {'API $/month':>12} {'self-host $/month':>18} {'GPUs':>5} {'cheaper':>9}")
for rpd in [1_000, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]:
    api_month = api_cost_req * rpd * 30
    out_tok_s = rpd * A["out_tokens"] / 86400 * 3      # peak-to-average factor of 3
    gpus = max(A["gpus_min"], -(-out_tok_s // A["tok_per_s_per_gpu"]))
    self_month = gpus * A["gpu_hour"] * 24 * 30 + A["eng_month"]
    print(f"{rpd:>13,} {api_month:>12,.0f} {self_month:>18,.0f} {int(gpus):>5} {'API' if api_month < self_month else 'self-host':>9}")
