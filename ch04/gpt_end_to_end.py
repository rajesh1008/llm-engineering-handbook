"""Section 4.5: the whole model. Load GPT-2 and SmolLM2 into kgpt, prove the port is exact,
then break the configuration in the ways real conversion scripts do and measure what each costs."""
import sys, os, math, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from env_header import header
header("ch04 gpt_end_to_end.py")
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from kgpt import from_gpt2, from_llama
torch.manual_seed(0)
torch.set_num_threads(8)
text = open(os.path.join(os.path.dirname(__file__), "..", "ch03", "data", "eval_text.txt"), encoding="utf8").read()

def fmt(p):                                               # perplexities can overflow into absurd numbers
    return f"{p:10.3f}" if p < 1e6 else f"{p:10.2e}"

def nll(logits, ids):                                     # mean next-token loss over the sequence
    return F.cross_entropy(logits[0, :-1], ids[0, 1:]).item()

# 1. Port and verify.
for name, loader in [("gpt2", from_gpt2), ("HuggingFaceTB/SmolLM2-135M", from_llama)]:
    tok = AutoTokenizer.from_pretrained(name)
    ids = tok(text, return_tensors="pt").input_ids[:, :512]
    ref = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    ours = loader(ref)
    with torch.no_grad():
        a, b = ref(ids).logits, ours(ids)
    print(f"== {name}: {ids.shape[1]} tokens of Kestrel claims text")
    print(f"   parameters: reference {sum(p.numel() for p in ref.parameters()):,} | kgpt {ours.n_params():,}")
    print(f"   max |logit difference| {(a - b).abs().max().item():.2e} (logits range {a.min().item():.1f} to {a.max().item():.1f})")
    print(f"   same top-1 token at {100 * (a.argmax(-1) == b.argmax(-1)).float().mean().item():.1f}% of positions | "
          f"perplexity reference {math.exp(nll(a, ids)):.3f}, kgpt {math.exp(nll(b, ids)):.3f}")
    auto = AutoModelForCausalLM.from_pretrained(name).eval()       # library default dtype
    with torch.no_grad():
        c = auto(ids).logits.float()
    print(f"   loaded with the library's default dtype ({auto.dtype}): max |logit difference| vs float32 {(a - c).abs().max().item():.2e}, "
          f"same top-1 {100 * (a.argmax(-1) == c.argmax(-1)).float().mean().item():.1f}%\n")

# 2. Break it on purpose. Each variant is one mistake a conversion script can make.
name = "HuggingFaceTB/SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(name)
ids = tok(text, return_tensors="pt").input_ids[:, :512]
ref = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
good = from_llama(ref)
prompt = tok("The policy covered escape of water from a fixed installation, subject to", return_tensors="pt").input_ids

def variant(kind):
    m = copy.deepcopy(good)
    m.c = copy.copy(m.c)
    for b in m.blocks:
        b.c = b.attn.c = m.c
    if kind == "rope base 10,000 instead of 100,000":
        m.c.rope_theta = 10000.0
    elif kind == "norm epsilon 1e-6 instead of 1e-5":
        for mod in m.modules():
            if hasattr(mod, "eps"):
                mod.eps = 1e-6
    elif kind == "KV heads tiled, not interleaved":
        m.c.kv_repeat = "tile"
    elif kind == "gate and up projections swapped":
        for b in m.blocks:
            g, u = b.ffn.gate.weight.data.clone(), b.ffn.up.weight.data.clone()
            b.ffn.gate.weight.data, b.ffn.up.weight.data = u, g
    elif kind == "final norm skipped":
        m.norm = nn.Identity()
    return m.eval()

@torch.no_grad()
def greedy(m, n=14):
    x = prompt
    for _ in range(n):
        x = torch.cat([x, m(x)[:, -1:].argmax(-1)], 1)
    return tok.decode(x[0, prompt.shape[1]:])

with torch.no_grad():
    ref_logits = good(ids)
print(f"== {name}: one configuration mistake at a time (perplexity on the same 512 tokens; KL from the correct model)")
print(f"{'variant':>38} | {'perplexity':>10} | {'KL nats/token':>13} | {'same top-1':>10} | greedy continuation")
kinds = ["correct port", "rope base 10,000 instead of 100,000", "norm epsilon 1e-6 instead of 1e-5",
         "KV heads tiled, not interleaved", "gate and up projections swapped", "final norm skipped"]
for kind in kinds:
    m = good if kind == "correct port" else variant(kind)
    with torch.no_grad():
        lg = m(ids)
    kl = F.kl_div(lg.log_softmax(-1), ref_logits.log_softmax(-1), log_target=True, reduction="none").sum(-1).mean().item()
    agree = 100 * (lg.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
    print(f"{kind:>38} | {fmt(math.exp(min(nll(lg, ids), 700))):>10} | {kl:13.4f} | {agree:9.1f}% | {greedy(m)!r}")
