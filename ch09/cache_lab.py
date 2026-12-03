"""Section 9.4 experiments (CPU). Usage: python cache_lab.py [scaling|reuse|blocks|all]
  scaling  prefill wall-clock and peak KV size against context length (SmolLM2-135M-Instruct, fp32, 2 threads)
  reuse    prefix (KV) caching: a 1,000-token-class shared prefix computed once and reused for 8 different
           claim questions; checks the next-token logits equal the uncached computation and times both
  blocks   vLLM-style block hashing: how one changed early token (a timestamp) destroys every later cache hit
Every number printed is measured on this machine (shared CPU, so times vary between runs)."""
import sys, os, json, time, copy, statistics
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
import caching as K
from env_header import header
SMOL_I = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUT = os.path.join(os.path.dirname(__file__), "outputs"); os.makedirs(OUT, exist_ok=True)
RES = {}

POLICY = ("Kestrel claims triage policy, clause {i}: a claim is urgent if the insured is injured, the home is "
          "uninhabitable, or the customer is vulnerable; refer to a senior handler if the estimate exceeds the "
          "delegated authority or fraud indicators are present; otherwise route by line of business. ")
QUESTIONS = ["Claim KC-10231: water came through the ceiling and the family moved into a hotel. Triage it.",
             "Claim KC-20417: rear bumper scraped in a car park, no injuries. Triage it.",
             "Claim KC-33852: a pensioner living alone reports a broken boiler in winter. Triage it.",
             "Claim KC-41190: theft of a bicycle from a locked shed; estimate 450 pounds. Triage it.",
             "Claim KC-52276: the driver needed treatment in A&E after a collision. Triage it.",
             "Claim KC-60034: storm damage to a fence; photos attached. Triage it.",
             "Claim KC-71858: the estimate is 85,000 pounds after a kitchen fire. Triage it.",
             "Claim KC-89901: windscreen chip reported by a fleet customer. Triage it."]


def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SMOL_I)
    m = AutoModelForCausalLM.from_pretrained(SMOL_I, dtype=torch.float32).eval()
    return tok, m


def timed(f, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts), r


def cache_nbytes(cache):
    tot = 0
    for layer in getattr(cache, "layers", []):
        for t in (getattr(layer, "keys", None), getattr(layer, "values", None)):
            if t is not None: tot += t.numel() * t.element_size()
    return tot


def scaling(tok, m):
    cfg = m.config; hd = cfg.hidden_size // cfg.num_attention_heads
    print("prefill: context length vs wall-clock (median of 3) and KV cache size; fp32, batch 1")
    print(f"{'tokens':>7s} {'seconds':>8s} {'ms/token':>9s} {'KV measured':>12s} {'KV formula':>11s}")
    text = "".join(POLICY.format(i=i) for i in range(200)); ids = tok(text, return_tensors="pt").input_ids
    rows = []
    for n in (128, 256, 512, 1024, 2048):
        x = ids[:, :n]
        with torch.no_grad():
            s, out = timed(lambda: m(x, use_cache=True))
        meas = cache_nbytes(out.past_key_values)
        form = K.kv_bytes(n, cfg.num_hidden_layers, cfg.num_key_value_heads, hd, bytes_per_value=4)
        rows.append({"n": n, "s": s, "kv_measured": meas, "kv_formula": form})
        print(f"{n:7d} {s:8.3f} {1000*s/n:9.2f} {meas/2**20:10.1f}MB {form/2**20:9.1f}MB")
    nonemb = sum(p.numel() for n_, p in m.named_parameters() if "embed_tokens" not in n_ and "lm_head" not in n_)
    f = lambda n: K.prefill_flops(n, nonemb, cfg.num_hidden_layers, cfg.hidden_size)
    a, b = rows[2], rows[4]
    print(f"512 -> 2048 tokens (4x): measured {b['s']/a['s']:.2f}x time; FLOP model predicts {f(2048)/f(512):.2f}x "
          f"(attention share of prefill FLOPs: {1-2*nonemb*512/f(512):.0%} at 512, {1-2*nonemb*2048/f(2048):.0%} at 2048)")
    RES["nonembed_params"] = nonemb
    RES["scaling"] = {"rows": rows, "config": {"layers": cfg.num_hidden_layers, "kv_heads": cfg.num_key_value_heads,
                      "head_dim": hd, "d_model": cfg.hidden_size}}


def reuse(tok, m):
    sys_msg = "You triage Kestrel insurance claims using only the policy below.\n" + "".join(POLICY.format(i=i) for i in range(16))
    msgs = lambda q: [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}]
    full = [tok.apply_chat_template(msgs(q), tokenize=False, add_generation_prompt=True) for q in QUESTIONS]
    # the shared prefix is the longest common prefix of the rendered prompts, cut at a token boundary
    ids = [tok(f, return_tensors="pt", add_special_tokens=False).input_ids for f in full]
    L = min(x.shape[1] for x in ids)
    p = 0
    while p < L and all(int(x[0, p]) == int(ids[0][0, p]) for x in ids): p += 1
    prefix = ids[0][:, :p]
    with torch.no_grad():
        t_pre, pre = timed(lambda: m(prefix, use_cache=True), reps=1)
        cache0 = pre.past_key_values
        maxdiff, t_full, t_cached, agree = 0.0, [], [], 0
        for x in ids:
            t0 = time.perf_counter(); ref = m(x).logits[0, -1]; t_full.append(time.perf_counter() - t0)
            c = copy.deepcopy(cache0)
            t0 = time.perf_counter(); got = m(x[:, p:], past_key_values=c, use_cache=True).logits[0, -1]
            t_cached.append(time.perf_counter() - t0)
            maxdiff = max(maxdiff, float((ref - got).abs().max())); agree += int(ref.argmax() == got.argmax())
    suffix = statistics.mean(x.shape[1] - p for x in ids)
    print(f"shared prefix {p} tokens; mean suffix {suffix:.1f} tokens; {len(ids)} requests")
    print(f"prefix prefill once: {t_pre:.3f} s")
    print(f"per request, no cache: {statistics.median(t_full):.3f} s   with cached prefix: {statistics.median(t_cached):.3f} s"
          f"   speed-up {statistics.median(t_full)/statistics.median(t_cached):.1f}x")
    print(f"max |logit difference| cached vs uncached: {maxdiff:.2e}; greedy next token identical in {agree}/{len(ids)}")
    RES["reuse"] = {"prefix_tokens": p, "mean_suffix_tokens": suffix, "prefix_s": t_pre, "full_s": t_full,
                    "cached_s": t_cached, "max_abs_logit_diff": maxdiff, "argmax_agree": agree, "n": len(ids)}


def blocks(tok):
    base = "You triage Kestrel insurance claims.\n" + "".join(POLICY.format(i=i) for i in range(8))
    stamp = lambda s: f"Current time: 2026-12-02 12:{s:02d}:00\n"
    good = [tok(base + stamp(s) + q).input_ids for s, q in enumerate(QUESTIONS)]     # stable content first
    bad = [tok(stamp(s) + base + q).input_ids for s, q in enumerate(QUESTIONS)]      # timestamp first
    print("vLLM-style block hashing (16-token blocks), 8 requests in sequence; hits = leading blocks already cached")
    for name, reqs in (("timestamp after policy", good), ("timestamp before policy", bad)):
        cache, hits, total = set(), 0, 0
        for r in reqs:
            hs = K.block_hashes(r); h = K.cached_blocks(r, cache); hits += h; total += len(hs); cache.update(hs)
        print(f"  {name:24s} {hits:4d}/{total} blocks reused ({hits/total:.0%})")
        RES.setdefault("blocks", {})[name] = {"hits": hits, "total": total}
    salted = K.cached_blocks(good[1], set(K.block_hashes(good[0], extra="tenant-A")), extra="tenant-B")
    print(f"  same prompt, different tenant salt: {salted} blocks reused (isolation by design)")
    print(f"break-even requests per TTL window, write 1.25x / read 0.1x: k > {K.break_even(1.25, 0.1):.2f};"
          f" write 2.0x / read 0.1x: k > {K.break_even(2.0, 0.1):.2f}")
    print("expected prefix cost per request (1.0 = no caching), Poisson arrivals, refresh-on-hit TTL")
    for per_hour in (1, 4, 10, 60, 600):
        lam = per_hour / 60.0   # per minute
        print(f"  {per_hour:4d} requests/hour: 5-min TTL {K.expected_cost(lam, 5, 1.25, 0.1):.3f}   "
              f"60-min TTL {K.expected_cost(lam, 60, 2.0, 0.1):.3f}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    header(f"ch09 cache_lab.py {what}")
    if what in ("blocks", "all"):
        from transformers import AutoTokenizer
        blocks(AutoTokenizer.from_pretrained(SMOL_I))
    if what in ("scaling", "reuse", "all"):
        tok, m = load()
        if what in ("scaling", "all"): scaling(tok, m)
        if what in ("reuse", "all"): reuse(tok, m)
    json.dump(RES, open(os.path.join(OUT, f"cache_{what}.json"), "w"), indent=1)
