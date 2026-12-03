"""Read config.json files of open models and compute what matters for serving:
KV-cache bytes per token and, for MoE models, how many experts run per token."""
import sys, os, json, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch01 model_configs.py")
MODELS = ["HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen3-0.6B", "unsloth/Llama-3.2-1B-Instruct",
          "Qwen/Qwen3-30B-A3B", "deepseek-ai/DeepSeek-V3"]
def cfg(m):
    url = f"https://huggingface.co/{m}/resolve/main/config.json"
    return json.load(urllib.request.urlopen(url, timeout=30))
print(f"{'model':<32}{'layers':>7}{'hidden':>7}{'heads':>6}{'kv':>4}{'experts':>9}{'active':>7}  KV bytes/token (bf16)")
for m in MODELS:
    c = cfg(m)
    L, h, H = c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"]
    kv = c.get("num_key_value_heads", H)
    hd = c.get("head_dim") or h // H
    E = c.get("num_experts") or c.get("n_routed_experts") or 0
    k = c.get("num_experts_per_tok", 0) if E else 0
    if "kv_lora_rank" in c:   # latent attention caches a compressed vector plus a rope key
        per_tok = L * (c["kv_lora_rank"] + c["qk_rope_head_dim"]) * 2
        note = "latent (MLA)"
    else:
        per_tok = 2 * L * kv * hd * 2
        note = "K+V"
    print(f"{m:<32}{L:>7}{h:>7}{H:>6}{kv:>4}{E:>9}{k:>7}  {per_tok:>9,} ({note})")
print("\nKV cache for one 32k-token conversation:")
for m in MODELS:
    c = cfg(m); L = c["num_hidden_layers"]; H = c["num_attention_heads"]
    kv = c.get("num_key_value_heads", H); hd = c.get("head_dim") or c["hidden_size"] // H
    per_tok = L * (c["kv_lora_rank"] + c["qk_rope_head_dim"]) * 2 if "kv_lora_rank" in c else 2 * L * kv * hd * 2
    print(f"  {m:<32} {per_tok * 32768 / 2**30:6.2f} GiB")
