"""Section 9.2 experiments (CPU). Usage: python constrained_lab.py [decode|masks|all]
  decode  SmolLM2-135M-Instruct on the Kestrel notes, zero-shot and three-shot prompts:
          constrained greedy (this chapter's implementation), exact search over the whole valid language,
          and the XGrammar library through the Hugging Face logits-processor interface (zero-shot only).
          The unconstrained rows are the Chapter 8 runs prompt0/prompt3 on the same notes (read from ch08 outputs).
  masks   cost of computing one token mask: naive full-vocabulary scan, this chapter's finite-language index, XGrammar."""
import sys, os, time, json, copy, statistics
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
import claims_data as C
import constrained as K
from env_header import header
SMOL_I = "HuggingFaceTB/SmolLM2-135M-Instruct"
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "outputs")
N, N3 = int(os.environ.get("N", "100")), int(os.environ.get("N3", "50"))
USER = C.INSTRUCTION + "\n\nClaim note: {note}"

def prompts(tok, ex, shots):
    out = []
    for e in ex:
        msgs = []
        for s in shots:
            msgs += [{"role": "user", "content": USER.format(note=s["note"])}, {"role": "assistant", "content": C.target_text(s["target"])}]
        msgs.append({"role": "user", "content": USER.format(note=e["note"])})
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return out

def score(texts, ex):
    import jsonschema
    v = jsonschema.Draft202012Validator(K.TRIAGE_SCHEMA)
    preds = [C.parse(t) for t in texts]
    s = C.score(preds, ex); s["schema_valid"] = sum(p is not None and v.is_valid(p) for p in preds) / len(ex)
    return s

def xgrammar_generate(m, tok, ps):
    import xgrammar as xgr
    info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=m.config.vocab_size)
    cg = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(K.TRIAGE_SCHEMA), any_whitespace=False, separators=(", ", ": "))
    outs, t0 = [], time.time()
    for p in ps:
        enc = tok(p, return_tensors="pt")
        lp = xgr.contrib.hf.LogitsProcessor(cg)     # stateful: one per request
        g = m.generate(**enc, max_new_tokens=40, do_sample=False, logits_processor=[lp], pad_token_id=tok.eos_token_id)
        outs.append(tok.decode(g[0, enc.input_ids.shape[1]:], skip_special_tokens=True))
    return outs, time.time() - t0

def decode():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SMOL_I); m = AutoModelForCausalLM.from_pretrained(SMOL_I, dtype=torch.float32).eval()
    tr, ti, ts = C.splits()
    vocab = K.decode_vocab(tok); L = K.finite_language(K.TRIAGE_SCHEMA); eos = tok.convert_tokens_to_ids("<|im_end|>")
    con = K.FiniteLanguageConstraint(vocab, L, eos)
    cands = [tok(s, add_special_tokens=False).input_ids + [eos] for s in L]
    print(f"Valid language: {len(L)} strings; canonical token lengths {min(map(len, cands))}-{max(map(len, cands))} (incl. <|im_end|>)")
    ch8 = {n: json.load(open(os.path.join(HERE, "..", "ch08", "outputs", "runs", f"{n}.json"))) for n in ("prompt0", "prompt3")}
    res = {}
    print(f"{'prompt':9s} {'decoder':22s} {'split':6s} {'n':>4s} {'valid':>6s} {'exact':>6s} {'line':>5s} {'urg':>5s} {'refer':>6s} {'s/note':>7s}")
    def show(pn, dn, split, n, s, secs):
        res[f"{pn}|{dn}|{split}"] = dict(s, secs_per_note=secs)
        print(f"{pn:9s} {dn:22s} {split:6s} {n:4d} {s['valid']:6.0%} {s['exact']:6.0%} {s['line']:5.0%} {s['urgency']:5.0%} {s['refer']:6.0%} {secs:7.2f}", flush=True)
    agree = {}
    for pn, shots, n in (("zero-shot", [], N), ("3-shot", tr[:3], N3)):
        for split, ex in (("in", ti[:n]), ("shift", ts[:n])):
            r8 = ch8["prompt0" if pn == "zero-shot" else "prompt3"][split]
            print(f"{pn:9s} {'unconstrained (Ch8)':22s} {split:6s} {100:4d} {r8['valid']:6.0%} {r8['exact']:6.0%} {r8['line']:5.0%} {r8['urgency']:5.0%} {r8['refer']:6.0%} {'':>7s}")
            ps = prompts(tok, ex, shots)
            g_txt, x_txt, steps, mask_s = [], [], [], 0.0; t_g = t_x = 0.0
            for p in ps:
                ids = tok(p, add_special_tokens=False).input_ids
                t0 = time.time(); cache, logits = K.prefill(m, ids); t_pre = time.time() - t0
                c2 = copy.deepcopy(cache)
                t0 = time.time(); txt, st, ms = K.greedy_constrained(m, ids, con, vocab, start=(cache, logits)); t_g += time.time() - t0 + t_pre
                g_txt.append(txt); steps.append(st); mask_s += ms
                t0 = time.time(); sc = K.sequence_logprob(m, ids, cands, start=(c2, logits)); t_x += time.time() - t0 + t_pre
                x_txt.append(L[max(range(len(L)), key=lambda i: sc[i])])
            show(pn, "constrained greedy", split, n, score(g_txt, ex), t_g / n)
            show(pn, "exact search (18)", split, n, score(x_txt, ex), t_x / n)
            agree[f"{pn}|{split}|greedy_vs_exact"] = sum(a == b for a, b in zip(g_txt, x_txt)) / n
            res[f"{pn}|{split}|mask_ms_per_step"] = 1000 * mask_s / sum(steps); res[f"{pn}|{split}|steps"] = statistics.mean(steps)
            if pn == "zero-shot":
                xg, secs = xgrammar_generate(m, tok, ps)
                show(pn, "XGrammar (library)", split, n, score(xg, ex), secs / n)
                agree[f"{pn}|{split}|greedy_vs_xgrammar"] = sum(json.loads(a) == C.parse(b) for a, b in zip(g_txt, xg)) / n
            res[f"{pn}|{split}|samples"] = {"greedy": g_txt[:3], "exact": x_txt[:3]}
    print("\nAgreement between decoders (share of notes with the identical parsed object)")
    for k, v in agree.items(): print(f"   {k:36s} {v:.0%}")
    print("\nConstrained greedy: mean decoding steps and mask time")
    for k, v in res.items():
        if k.endswith("steps"): print(f"   {k:28s} {v:.1f} steps; mask {res[k.replace('steps', 'mask_ms_per_step')]:.3f} ms/step")
    res["agree"] = agree
    json.dump(res, open(os.path.join(OUT, "constrained_decode.json"), "w"), indent=1)

def masks():
    from transformers import AutoTokenizer
    import xgrammar as xgr
    tok = AutoTokenizer.from_pretrained(SMOL_I)
    vocab = K.decode_vocab(tok); L = K.finite_language(K.TRIAGE_SCHEMA); eos = tok.convert_tokens_to_ids("<|im_end|>")
    t0 = time.perf_counter(); con = K.FiniteLanguageConstraint(vocab, L, eos); t_build = time.perf_counter() - t0
    prefixes = [L[5][:k] for k in range(0, len(L[5]), 3)]
    def naive(prefix):
        live = [s for s in L if s.startswith(prefix)]
        return [i for i, t in vocab.items() if t and any(s.startswith(prefix + t) for s in live)]
    for p in prefixes[:3]:   # sanity: naive scan and index agree when liveness never binds (real vocab has every byte)
        assert set(naive(p)) == set(con.allowed(p)) - {eos}, p
    t0 = time.perf_counter(); [naive(p) for p in prefixes]; t_naive = (time.perf_counter() - t0) / len(prefixes)
    t0 = time.perf_counter()
    for _ in range(20): [con.allowed(p) for p in prefixes]
    t_index = (time.perf_counter() - t0) / (20 * len(prefixes))
    info = xgr.TokenizerInfo.from_huggingface(tok)
    t0 = time.perf_counter()
    cg = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(K.TRIAGE_SCHEMA), any_whitespace=False, separators=(", ", ": "))
    t_xc = time.perf_counter() - t0
    mt = xgr.GrammarMatcher(cg); bm = xgr.allocate_token_bitmask(1, info.vocab_size)
    target = tok(L[5], add_special_tokens=False).input_ids
    t0 = time.perf_counter(); nfill = 0
    for t in target:
        mt.fill_next_token_bitmask(bm); nfill += 1
        assert mt.accept_token(t)
    t_xg = (time.perf_counter() - t0) / nfill
    print(f"Vocabulary {len(vocab):,} tokens; valid language {len(L)} strings; {len(prefixes)} probe prefixes of {L[5]!r}")
    print(f"{'method':38s} {'set-up':>10s} {'per mask':>12s}")
    print(f"{'naive scan of every token':38s} {'-':>10s} {t_naive*1000:10.1f} ms")
    print(f"{'finite-language index (this chapter)':38s} {t_build*1000:8.0f} ms {t_index*1e6:10.1f} us")
    print(f"{'XGrammar JSON-schema grammar':38s} {t_xc*1000:8.0f} ms {t_xg*1e6:10.1f} us")
    print("(set-up = building the index or compiling the grammar once per schema; wall-clock on a shared CPU)")

if __name__ == "__main__":
    header("ch09 constrained_lab.py " + " ".join(sys.argv[1:]))
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for f in (masks, decode):
        if what in (f.__name__, "all"):
            f(); print()
