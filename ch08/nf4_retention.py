"""Section 8.10 control (added CP-0003): retention of the NF4-reconstructed base model with NO adapter, so that the
qlora_all retention row can be split into quantization error and adaptation drift. Same windows as adapt_compare.py.
Usage: python nf4_retention.py  -> outputs/runs/nf4_base.json"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
from adapt_compare import SMOL, OUT, retention
from transformers import AutoModelForCausalLM, AutoTokenizer
import evalkit as E, nf4
from evalkit import wikitext, windows
t0 = time.time()
tok = AutoTokenizer.from_pretrained(SMOL)
m = AutoModelForCausalLM.from_pretrained(SMOL, dtype=torch.float32).eval()
ref = E.ref_logprobs(m, windows(tok, wikitext("test"), 24, 256)[16:24])
for mod in m.modules():
    if isinstance(mod, torch.nn.Linear) and mod is not m.lm_head: nf4.fake_nf4_(mod)
r, _ = retention(m, tok, ref)
res = {"run": "nf4_base", "retention": r, "seconds_total": time.time() - t0}
json.dump(res, open(os.path.join(OUT, "nf4_base.json"), "w"), indent=1); print(json.dumps(res, indent=1))
