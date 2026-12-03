"""Section 8.10: one task, one evaluation set, several ways to adapt. Each run is executed separately
(python adapt_compare.py RUN) and saves outputs/runs/RUN.json; `python adapt_compare.py summary` prints the table.

Runs on SmolLM2-135M (base) unless noted, 80 steps of batch 8 (640 examples, about half an epoch), 2 CPU threads:
  prompt0    SmolLM2-135M-Instruct, zero-shot, instruction + chat template
  prompt3    SmolLM2-135M-Instruct, three worked examples in the prompt
  qwen3shot  Qwen2.5-0.5B-Instruct, three worked examples (a model 3.7x larger, prompted)
  full       full fine-tuning, AdamW lr 5e-5
  lora_qv    LoRA r=8 alpha=16 on q_proj, v_proj (the original paper's choice), lr 5e-4
  lora_all   LoRA r=8 alpha=16 on all seven projections, lr 5e-4
  dora_all   DoRA r=8 on all seven projections, lr 5e-4
  qlora_all  base weights replaced by their NF4 reconstruction (double-quantised), then LoRA as lora_all
Every fine-tuned run is also measured for retention: WikiText-103 perplexity, KL to the base model (the Chapter 7 fact probe is too slow to run per variant on a shared CPU)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
OUT = os.path.join(os.path.dirname(__file__), "outputs", "runs"); os.makedirs(OUT, exist_ok=True)
SMOL, SMOL_I, QWEN_I = "HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
ALL = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
STEPS, BS, NTEST = 80, 8, 100

def data():
    import claims_data as C
    tr, ti, ts = C.splits()
    return tr, ti[:NTEST], ts[:NTEST]

def retention(model, tok, base_ref=None):
    import evalkit as E
    from evalkit import wikitext, windows
    wiki = windows(tok, wikitext("test"), 24, 256)
    wins_ppl, wins_kl = wiki[:16], wiki[16:24]
    r = {"wiki_ppl": E.ppl(model, wins_ppl, B=4)}
    if base_ref is not None:
        kl, top1 = E.kl_top1(model, wins_kl, base_ref)
        r.update({"kl": kl, "top1": top1})
    return r, wins_kl

def run(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import claims_data as C, ft, lora, nf4
    tr, ti, ts = data(); t0 = time.time(); res = {"run": name}
    if name.startswith("prompt") or name == "qwen3shot":
        mname = QWEN_I if name == "qwen3shot" else SMOL_I
        tok = AutoTokenizer.from_pretrained(mname); m = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.float32).eval()
        shots = [] if name == "prompt0" else tr[:3]
        def prompt(e):
            msgs = []
            for s in shots:
                msgs += [{"role": "user", "content": ft.INSTRUCT_PROMPT.format(note=s["note"])},
                         {"role": "assistant", "content": C.target_text(s["target"])}]
            msgs.append({"role": "user", "content": ft.INSTRUCT_PROMPT.format(note=e["note"])})
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for split, ex in (("in", ti), ("shift", ts)):
            ps = [prompt(e) for e in ex]
            res[f"prompt_tokens_{split}"] = sum(len(tok(p).input_ids) for p in ps) / len(ps)
            s, texts = ft.evaluate_task(m, tok, ex, ps); res[split] = s; res[f"sample_{split}"] = texts[:3]
        res["trainable"] = 0; res["model"] = mname
    else:
        tok = AutoTokenizer.from_pretrained(SMOL)
        base = AutoModelForCausalLM.from_pretrained(SMOL, dtype=torch.float32).eval()
        import evalkit as E
        from evalkit import wikitext, windows
        ref = E.ref_logprobs(base, windows(tok, wikitext("test"), 24, 256)[16:24])
        m = base
        if name == "full":
            lr = 5e-5
        else:
            lr = 5e-4
            if name == "qlora_all":
                for mod in m.modules():
                    if isinstance(mod, torch.nn.Linear) and mod is not m.lm_head: nf4.fake_nf4_(mod)
            targets = ("q_proj", "v_proj") if name == "lora_qv" else ALL
            lora.apply_lora(m, targets=targets, r=8, alpha=16, dora=(name == "dora_all"))
        res["trainable"], res["total"] = lora.count_trainable(m)
        res["prompt_tokens_in"] = sum(len(tok(ft.PROMPT.format(note=e["note"])).input_ids) for e in ti) / len(ti)
        log, secs = ft.train(m, tok, tr, steps=STEPS, bs=BS, lr=lr, warmup=8, log_every=10)
        res.update(loss_log=log, train_seconds=secs, lr=lr, steps=STEPS, batch=BS)
        for split, ex in (("in", ti), ("shift", ts)):
            s, texts = ft.evaluate_task(m, tok, ex); res[split] = s; res[f"sample_{split}"] = texts[:3]
        r, _ = retention(m, tok, ref); res["retention"] = r
    res["seconds_total"] = time.time() - t0
    json.dump(res, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("sample")}, indent=1))

def base_retention():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SMOL); m = AutoModelForCausalLM.from_pretrained(SMOL, dtype=torch.float32).eval()
    r, _ = retention(m, tok); r.update(kl=0.0, top1=1.0)
    json.dump({"run": "base", "retention": r}, open(os.path.join(OUT, "base.json"), "w"), indent=1); print(r)

def summary():
    from env_header import header
    header("ch08 adapt_compare.py (summary of separately executed runs)")
    rows = ["prompt0", "prompt3", "qwen3shot", "full", "lora_qv", "lora_all", "dora_all", "qlora_all"]
    R = {n: json.load(open(os.path.join(OUT, f"{n}.json"))) for n in rows + ["base"] if os.path.exists(os.path.join(OUT, f"{n}.json"))}
    print(f"Task: Kestrel claims triage, {NTEST} in-distribution and {NTEST} shifted-phrasing test notes; exact match on all three fields.")
    print(f"{'run':10s} {'trainable':>10s} {'prompt tok':>10s} {'exact in':>8s} {'exact shift':>11s} {'valid shift':>11s} "
          f"{'urg shift':>9s} {'ref shift':>9s} {'train s':>8s}")
    for n in rows:
        if n not in R: print(f"{n:10s} (not run)"); continue
        r = R[n]
        print(f"{n:10s} {r['trainable']:10,d} {r['prompt_tokens_in']:10.0f} {r['in']['exact']:8.0%} {r['shift']['exact']:11.0%} "
              f"{r['shift']['valid']:11.0%} {r['shift']['urgency']:9.0%} {r['shift']['refer']:9.0%} {r.get('train_seconds', 0):8.0f}")
    print(f"\nRetention (SmolLM2-135M base and its fine-tuned variants)")
    print(f"{'run':10s} {'wiki ppl':>8s} {'KL nats':>8s} {'top-1':>7s}")
    for n in ["base"] + rows[3:]:
        if n not in R: continue
        t = R[n]["retention"]
        print(f"{n:10s} {t['wiki_ppl']:8.2f} {t.get('kl', 0):8.4f} {t.get('top1', 1):7.1%}")
    print("\nLoss logs (step, training loss)")
    for n in rows[3:]:
        if n in R: print(f"   {n:10s} {R[n]['loss_log']}")
    print("\nSample replies on the shifted split")
    for n in rows:
        if n in R: print(f"   {n:10s} {R[n]['sample_shift'][0]!r}")

if __name__ == "__main__":
    a = sys.argv[1]
    {"summary": summary, "base": base_retention}.get(a, lambda: run(a))()
