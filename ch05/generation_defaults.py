"""Section 5.6: the sampling settings that ship inside model repositories (generation_config.json),
which a library applies whenever the caller does not override them."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch05 generation_defaults.py")
from huggingface_hub import hf_hub_download

repos = ["HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M-Instruct", "Qwen/Qwen2.5-0.5B-Instruct",
         "Qwen/Qwen3-0.6B", "unsloth/Llama-3.2-1B-Instruct"]
keys = ["do_sample", "temperature", "top_k", "top_p", "min_p", "repetition_penalty"]
short = ["sample", "temp", "top_k", "top_p", "min_p", "rep_pen"]
print(f"{'repository':<30} | " + " | ".join(f"{k:>7}" for k in short) + " | eos ids")
for r in repos:
    try:
        g = json.load(open(hf_hub_download(r, "generation_config.json")))
    except Exception as e:
        print(f"{r:<30} | no generation_config.json ({type(e).__name__})"); continue
    eos = g.get("eos_token_id")
    print(f"{r.split('/')[1]:<30} | " + " | ".join(f"{str(g.get(k, '-')):>7}" for k in keys) + f" | {eos}")
print("\n'-' means the file does not set it, so the caller's argument or the library's own default applies")
