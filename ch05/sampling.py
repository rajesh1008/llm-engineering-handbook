"""Section 5.6: decoding strategies on SmolLM2-135M. Filters checked against the library, then measured."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from paths import KESTREL
from env_header import header
header("ch05 sampling.py")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper, MinPLogitsWarper
from kgpt import from_llama
from sampling import top_k, top_p, min_p, process, generate
torch.manual_seed(0)
torch.set_num_threads(8)
name = "HuggingFaceTB/SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(name)
model = from_llama(AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)).eval()

# 1. Same kept sets as the library's warpers, on 500 real next-token distributions.
ids = tok(KESTREL, return_tensors="pt").input_ids[:, :501]
with torch.no_grad():
    L = model(ids)[0]
agree = {}
for lab, ours, lib in [("top-k 50", lambda z: top_k(z, 50), TopKLogitsWarper(50)),
                       ("top-p 0.9", lambda z: top_p(z, 0.9), TopPLogitsWarper(0.9)),
                       ("min-p 0.1", lambda z: min_p(z, 0.1), MinPLogitsWarper(0.1))]:
    a, b = torch.isfinite(ours(L)), torch.isfinite(lib(ids[0, None], L))
    agree[lab] = (a == b).all(-1).float().mean().item()
    if agree[lab] < 1:
        bad = (a != b).any(-1).nonzero()[:, 0]
        srt = L[bad].softmax(-1).sort(-1, descending=True).values
        kept_a, kept_b = a[bad].sum(-1), b[bad].sum(-1)
        mass = torch.stack([srt[j, :int(min(kept_a[j], kept_b[j]))].sum() for j in range(len(bad))])
        extra = torch.stack([srt[j, int(min(kept_a[j], kept_b[j]))] for j in range(len(bad))])
        detail = (f"   {lab}: {len(bad)} positions differ; kept counts differ by at most {(kept_a - kept_b).abs().max().item()} token;"
                  f" mass of the smaller set {mass.min().item():.6f}-{mass.max().item():.6f};"
                  f" disputed token's probability at most {extra.max().item():.4f}")
print("1. kept token sets identical to transformers' warpers on 501 positions:",
      ", ".join(f"{k} {v:.1%}" for k, v in agree.items()))
if any(v < 1 for v in agree.values()):
    print(detail)

# 2. Anatomy of two positions.
def kept(z):
    return int(torch.isfinite(z).sum())
prompts = {"peaked": "The policy covered escape of water from a fixed installation, subject to an excess",
           "flat": "The policy covered escape of water from a fixed"}
print("\n2. How many tokens each rule keeps (vocabulary 49,152)")
print(f"   {'position':<10} | {'T':>3} | {'top token':<14} | {'p(top)':>6} | {'entropy':>7} | {'top-k 50':>8} | {'top-p 0.9':>9} | {'min-p 0.1':>9} | {'p-mass top-k keeps':>18}")
for lab, pr in prompts.items():
    pid = tok(pr, return_tensors="pt").input_ids
    with torch.no_grad():
        z0 = model(pid)[0, -1]
    for T in [0.7, 1.0, 1.5]:
        z = z0 / T
        pr_ = z.softmax(-1)
        ent = -(pr_ * pr_.clamp_min(1e-30).log()).sum().item()
        kmass = pr_[torch.isfinite(top_k(z, 50))].sum().item()
        print(f"   {lab:<10} | {T:3.1f} | {tok.decode(z.argmax())!r:<14} | {pr_.max().item():6.3f} | {ent:7.2f} | "
              f"{kept(top_k(z, 50)):8d} | {kept(top_p(z, 0.9)):9d} | {kept(min_p(z, 0.1)):9d} | {kmass:18.3f}")

# 3. Twenty samples per setting, batched, all from the same claim-note prompt.
prompt = "Claim note: the policyholder reported that a burst pipe in the flat above had flooded the shop. The handler"
pid = tok(prompt, return_tensors="pt").input_ids
N, NEW = 20, 48
settings = [("greedy", dict(temperature=0)),
            ("greedy, repetition penalty 1.3", dict(temperature=0, rep=1.3)),
            ("T 0.7", dict(temperature=0.7)),
            ("T 1.0 (pure sampling)", dict(temperature=1.0)),
            ("T 1.0, top-k 50", dict(temperature=1.0, k=50)),
            ("T 1.0, top-p 0.9", dict(temperature=1.0, p=0.9)),
            ("T 1.0, min-p 0.1", dict(temperature=1.0, mp=0.1)),
            ("T 1.5, top-p 0.9", dict(temperature=1.5, p=0.9)),
            ("T 1.5, min-p 0.1", dict(temperature=1.5, mp=0.1))]
print(f"\n3. {N} samples x {NEW} tokens per setting. Diversity across samples, repetition within, and how often a")
print("   sampled token had under 1% probability in the model's own (T=1, unfiltered) distribution")
print(f"   {'setting':<32} | {'distinct-2':>10} | {'repeat 4-grams':>14} | {'tail tokens':>11} | {'mean logp':>9}")
examples = {}
for lab, kw in settings:
    g = torch.Generator().manual_seed(0)
    n = 1 if kw["temperature"] == 0 else N
    out, raw = generate(model, pid.repeat(n, 1), max_new=NEW, gen=g, return_logits=True, **kw)
    new = out[:, pid.shape[1]:]
    lp = raw.log_softmax(-1).gather(-1, new[..., None])[..., 0]        # untempered log-prob of each chosen token
    bigrams = [tuple(r[i:i + 2]) for r in new.tolist() for i in range(NEW - 1)]
    rep = sum(len(g4) - len(set(g4)) for g4 in ([tuple(r[i:i + 4]) for i in range(NEW - 3)] for r in new.tolist()))
    print(f"   {lab:<32} | {len(set(bigrams)) / len(bigrams):10.2f} | {rep / (n * (NEW - 3)):14.1%} | "
          f"{(lp < math.log(0.01)).float().mean().item():11.1%} | {lp.mean().item():9.2f}")
    examples[lab] = tok.decode(new[0])
print("\n   first sample of each, up to the first full stop:")
for lab in ["greedy, repetition penalty 1.3", "T 1.0 (pure sampling)", "T 1.0, min-p 0.1", "T 1.5, top-p 0.9", "T 1.5, min-p 0.1"]:
    s = examples[lab]
    s = s[:s.find(".") + 1] if "." in s else s
    print(f"   {lab:<32}: {s!r}")

# 4. Order of operations at T = 1.5 on the uncertain position.
pid2 = tok(prompts["flat"], return_tensors="pt").input_ids
with torch.no_grad():
    z0 = model(pid2)[0, -1]
print("\n4. Order matters (flat position, T 1.5, top-p 0.9)")
print(f"   temperature first, then top-p : {kept(top_p(z0 / 1.5, 0.9)):5d} tokens kept")
print(f"   top-p first, then temperature : {kept(top_p(z0, 0.9) / 1.5):5d} tokens kept")
print(f"   temperature first, then min-p 0.1: {kept(min_p(z0 / 1.5, 0.1)):5d} | min-p first: {kept(min_p(z0, 0.1) / 1.5):5d}")
