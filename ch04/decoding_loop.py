"""Section 4.6: the generation loop, written from scratch on kgpt, with a KV cache, checked against the library."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from env_header import header
header("ch04 decoding_loop.py")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from kgpt import from_llama
torch.manual_seed(0)
torch.set_num_threads(8)
name = "HuggingFaceTB/SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(name)
ref = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
model = from_llama(ref)


@torch.no_grad()
def generate(model, ids, max_new=40, temperature=0.0, eos_id=None, stop=None, use_cache=True, gen=None, timings=None):
    """Prefill the prompt once, then add one token per step. Greedy when temperature == 0."""
    caches = [dict() for _ in model.blocks] if use_cache else None
    t0 = time.perf_counter()
    logits = model(ids, caches)                            # prefill: the whole prompt in one pass
    if timings is not None:
        timings["prefill"] = time.perf_counter() - t0
    out, steps = ids, []
    for _ in range(max_new):
        last = logits[:, -1]
        if temperature == 0:
            nxt = last.argmax(-1, keepdim=True)
        else:
            nxt = torch.multinomial((last / temperature).softmax(-1), 1, generator=gen)
        out = torch.cat([out, nxt], 1)
        if eos_id is not None and nxt.item() == eos_id:
            break
        if stop and stop in tok.decode(out[0, ids.shape[1]:]):
            break
        t = time.perf_counter()
        logits = model(nxt, caches) if use_cache else model(out)   # decode: one new token (or everything again)
        steps.append(time.perf_counter() - t)
    if timings is not None:
        timings["steps"] = steps
    return out


prompt = "Claim note: the policyholder reported that a burst pipe in the flat above had flooded the shop. The handler"
ids = tok(prompt, return_tensors="pt").input_ids
print(f"prompt: {ids.shape[1]} tokens")

# 1. Our greedy loop against the library's.
ours = generate(model, ids, max_new=40, eos_id=tok.eos_token_id)
lib = ref.generate(ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
nocache = generate(model, ids, max_new=40, eos_id=tok.eos_token_id, use_cache=False)
print("our greedy tokens == library greedy tokens:", torch.equal(ours, lib))
print("with cache == without cache:              ", torch.equal(ours, nocache))
print("greedy continuation:", repr(tok.decode(ours[0, ids.shape[1]:])))

# 2. Greedy decoding repeats itself. Count repeated 4-grams in a longer continuation.
long = generate(model, ids, max_new=120, eos_id=tok.eos_token_id)[0, ids.shape[1]:].tolist()
grams = [tuple(long[i:i + 4]) for i in range(len(long) - 3)]
print(f"\n120 greedy tokens: {len(grams) - len(set(grams))} of {len(grams)} 4-grams are repeats")
print("tail:", repr(tok.decode(long[-50:])))

# 3. Sampling changes one line. Three draws at temperature 0.7, seeded.
print("\ntemperature 0.7, three seeded samples, stop at the first full stop:")
for s in range(3):
    g = torch.Generator().manual_seed(s)
    o = generate(model, ids, max_new=40, temperature=0.7, eos_id=tok.eos_token_id, stop=".", gen=g)
    print(f"  seed {s}: {tok.decode(o[0, ids.shape[1]:])!r}")

# 4. What the cache buys: time per new token as the sequence grows.
print("\nms per generated token (median over each window), prompt of", ids.shape[1], "tokens, 256 new tokens")
res = {}
for use_cache in [True, False]:                            # two runs each, keep the faster time per step
    runs = []
    for _ in range(2):
        tm = {}
        generate(model, ids, max_new=256, use_cache=use_cache, timings=tm)
        runs.append(tm["steps"])
    res[use_cache] = [min(a, b) for a, b in zip(*runs)]
print(f"{'new tokens':>12} | {'with cache':>10} | {'no cache':>9}")
for a, b in [(0, 16), (64, 80), (128, 144), (240, 255)]:
    med = lambda xs: sorted(xs)[len(xs) // 2] * 1000
    print(f"{f'{a + 1}-{b}':>12} | {med(res[True][a:b]):10.1f} | {med(res[False][a:b]):9.1f}")

# 5. Prefill versus decode: tokens per second in each phase.
print("\nprefill versus decode on this CPU (batch 1, best of three runs)")
print(f"{'prompt tokens':>13} | {'prefill ms':>10} | {'prefill tok/s':>13} | {'decode ms/token':>15} | {'decode tok/s':>12}")
base = tok(open(os.path.join(os.path.dirname(__file__), "..", "ch03", "data", "eval_text.txt"), encoding="utf8").read(),
           return_tensors="pt").input_ids
for n in [16, 128, 512]:
    p = base[:, :n]
    generate(model, p, max_new=4)                          # warm up
    best_p, best_d = float("inf"), float("inf")             # best of three: timing on a shared machine is noisy
    for _ in range(3):
        tm = {}
        generate(model, p, max_new=33, timings=tm)
        best_p = min(best_p, tm["prefill"])
        best_d = min(best_d, sorted(tm["steps"])[len(tm["steps"]) // 2])
    print(f"{n:>13} | {1000 * best_p:10.1f} | {n / best_p:13.0f} | {1000 * best_d:15.1f} | {1 / best_d:12.1f}")
