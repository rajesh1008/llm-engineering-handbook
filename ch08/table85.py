"""Tables 8.5 (task results) and 8.6 (retention) for Section 8.10, generated from outputs/runs/*.json so that no
number is typed by hand. Runs with no result file are printed as 'pending: not yet run'.
Usage: python table85.py task|retention"""
import json, os, sys
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "runs")
ROWS = [("prompt0", "135M-Instruct, instruction only"), ("prompt3", "135M-Instruct, 3 examples"),
        ("qwen3shot", "Qwen2.5-0.5B-Instruct, 3 examples"), ("full", "full fine-tuning"),
        ("lora_qv", "LoRA r=8, q and v"), ("lora_all", "LoRA r=8, all 7 projections"),
        ("dora_all", "DoRA r=8, all 7 projections"), ("qlora_all", "LoRA r=8 on NF4 base")]
pct = lambda x: f"{x:.0%}"
def load(n):
    p = os.path.join(RUNS, f"{n}.json")
    return json.load(open(p)) if os.path.exists(p) else None
def task():
    print("| Run | Method | Trainable | Prompt tok | Exact in | **Exact shift** | Line shift | Urgency shift | Refer shift | Valid shift | Train s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for n, d in ROWS:
        r = load(n)
        if r is None: print(f"| {n} | {d} | *pending: not yet run* | | | | | | | | |"); continue
        s = r["shift"]; ts = f"{r['train_seconds']:.0f}" if "train_seconds" in r else "–"
        print(f"| {n} | {d} | {r['trainable']:,} | {r['prompt_tokens_in']:.0f} | {pct(r['in']['exact'])} | **{pct(s['exact'])}** | "
              f"{pct(s['line'])} | {pct(s['urgency'])} | {pct(s['refer'])} | {pct(s['valid'])} | {ts} |")
def retention():
    print("| Run | WikiText-103 perplexity | KL to base (nats) | Top-1 agreement with base |")
    print("|---|---|---|---|")
    b = load("base")
    if b: print(f"| base (not adapted) | {b['retention']['wiki_ppl']:.2f} | 0 | 100% |")
    q = load("nf4_base")   # control added in CP-0003: NF4-reconstructed base, no adapter (nf4_retention.py)
    if q: t = q["retention"]; print(f"| NF4-reconstructed base, no adapter | {t['wiki_ppl']:.2f} | {t['kl']:.4f} | {t['top1']:.1%} |")
    for n, d in ROWS[3:]:
        r = load(n)
        if r is None: print(f"| {n} | *pending: not yet run* | | |"); continue
        t = r["retention"]; print(f"| {n} | {t['wiki_ppl']:.2f} | {t['kl']:.4f} | {t['top1']:.1%} |")
if __name__ == "__main__":
    for a in (sys.argv[1:] or ["task", "retention"]): {"task": task, "retention": retention}[a](); print()
