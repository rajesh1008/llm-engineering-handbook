"""Section 7.3: depth pruning. Score every decoder block of SmolLM2-135M three ways (position only, block influence =
1 - cosine(input, output) on calibration text, and leave-one-out perplexity), then remove 3, 6 and 9 of the 30 blocks
with each rule, plus a greedy rule that re-scores after every removal. No recovery training here (that is Section 7.5)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 depth_prune.py")
import torch
import evalkit as E
torch.manual_seed(0); torch.set_num_threads(8)

m, tok = E.load(E.SMOL)
sets = E.eval_sets(tok)
ref = E.ref_logprobs(m, sets["kl"])
calib = sets["calib"]
ALL = list(m.model.layers)
L = len(ALL)

def use(blocks):
    m.model.layers = torch.nn.ModuleList(blocks)
    for i, b in enumerate(blocks): b.self_attn.layer_idx = i
    m.config.num_hidden_layers = len(blocks)

# Block influence: how much does each block change the hidden state it is given?
ins, outs = {}, {}
def hook(i):
    def f(mod, args, kwargs, out):
        x = args[0] if args else kwargs["hidden_states"]
        y = out[0] if isinstance(out, tuple) else out
        c = torch.nn.functional.cosine_similarity(x.reshape(-1, x.size(-1)), y.reshape(-1, y.size(-1)), dim=-1)
        ins[i] = ins.get(i, 0.0) + (1 - c).sum().item(); outs[i] = outs.get(i, 0) + c.numel()
    return f
hs = [b.register_forward_hook(hook(i), with_kwargs=True) for i, b in enumerate(ALL)]
with torch.no_grad():
    m(calib, use_cache=False)
for h in hs: h.remove()
bi = [ins[i] / outs[i] for i in range(L)]

# Leave-one-out: calibration perplexity with each block removed on its own.
base_c = E.ppl(m, calib)
loo = []
for i in range(L):
    use([b for j, b in enumerate(ALL) if j != i]); loo.append(E.ppl(m, calib) / base_c)
use(ALL)

print(f"1. Block scores on {calib.numel()} calibration tokens (validation split). Calibration perplexity, all blocks: {base_c:.2f}")
print(f"   {'block':>5} | {'influence (1 - cos)':>19} | {'perplexity ratio if removed alone':>33}")
for i in range(L):
    print(f"   {i:5d} | {bi[i]:19.4f} | {loo[i]:33.3f}")
print(f"   Spearman rank correlation, influence vs leave-one-out: "
      f"{torch.corrcoef(torch.stack([torch.tensor(bi).argsort().argsort().float(), torch.tensor(loo).argsort().argsort().float()]))[0, 1]:.2f}")

# Greedy: remove the block whose removal hurts calibration perplexity least, then re-score the rest.
t0 = time.perf_counter()
greedy, cur = [], list(range(L))
for _ in range(9):
    best = None
    for i in cur:
        use([ALL[j] for j in cur if j != i]); p = E.ppl(m, calib[:8])
        if best is None or p < best[1]: best = (i, p)
    greedy.append(best[0]); cur.remove(best[0])
use(ALL)
print(f"\n   greedy removal order (re-scored after each removal, {time.perf_counter() - t0:.0f} s): {greedy}")

rules = {
    "last blocks before the final one": lambda k: list(range(L - 1 - k, L - 1)),
    "lowest influence": lambda k: sorted(sorted(range(L), key=lambda i: bi[i])[:k]),
    "lowest leave-one-out": lambda k: sorted(sorted(range(L), key=lambda i: loo[i])[:k]),
    "greedy leave-one-out": lambda k: sorted(greedy[:k]),
}
print("\n2. Remove k of 30 blocks, no recovery training")
print("   " + E.HEAD)
print("   " + E.row("baseline, 30 blocks", m, E.measure(m, tok, ref, sets)))
for k in (3, 6, 9):
    for name, rule in rules.items():
        drop = rule(k)
        use([b for j, b in enumerate(ALL) if j not in drop])
        print("   " + E.row(f"k={k} {name}", m, E.measure(m, tok, ref, sets)) + f" | removed {drop}")
    use(ALL)

# Generation check for one pruned model: what does a 20% depth cut sound like before recovery?
print("\n3. Greedy continuation, 24 new tokens, prompt from the Kestrel notes")
prompt = "Claim note, escape of water. The policyholder returned from holiday to find that"
x = tok(prompt, return_tensors="pt").input_ids
for name, drop in (("baseline", []), ("k=6 greedy leave-one-out", sorted(greedy[:6])), ("k=6 last blocks", rules["last blocks before the final one"](6))):
    use([b for j, b in enumerate(ALL) if j not in drop])
    with torch.no_grad():
        y = m.generate(x, max_new_tokens=24, do_sample=False)
    print(f"   {name:>26}: ...{tok.decode(y[0, x.shape[1]:])!r}")
use(ALL)
