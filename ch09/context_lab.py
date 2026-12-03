"""Section 9.3 experiments (CPU). Usage: python context_lab.py [position|distract|pack|bm25|all]
  bm25      from-scratch BM25 against the rank_bm25 package on the pack corpus (no model)
  position  key-value lookup: accuracy against the number of records in the context and the position of the answer
  distract  the same lookup with random versus near-duplicate distractor records
  pack      retrieval under a token budget: pack by BM25 score, by score per token, or after MMR; then order
Model: SmolLM2-135M-Instruct, fp32, label scoring over 12 single-token handler names, 2 threads.
Data: synthetic Kestrel claim-assignment records generated here (seeded), so every number can be regenerated."""
import sys, os, json, random, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
import context as X
from env_header import header
SMOL_I = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUT = os.path.join(os.path.dirname(__file__), "outputs"); N = int(os.environ.get("N", "40"))
NAMES = "Tom Ana Omar Grace Ken Raj Sofia Ben Mei Hugo Ivan Nina".split()
RESULTS = {}

def cid(rng): return f"KC-{rng.randint(10000, 99999)}"
def near(c, rng):
    """A claim ID that differs from c in exactly one digit."""
    d = list(c[3:]); i = rng.randrange(5); d[i] = rng.choice([x for x in "0123456789" if x != d[i]]); return "KC-" + "".join(d)
def fact(c, name): return f"Claim {c} is handled by {name}."
CHATTER = ["Claim {c} note: the customer called again about claim {c} and asked who handles the claim now; the call was logged for claim {c}.",
           "Claim {c} update: documents for claim {c} were received and scanned; the customer asked which handler handles claim {c}.",
           "Claim {c} reminder: chase the repairer on claim {c}; the claim handler who handles {c} must review the photos."]

def question(c): return f"Who handles claim {c}?"

class Scorer:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(SMOL_I)
        self.m = AutoModelForCausalLM.from_pretrained(SMOL_I, dtype=torch.float32).eval()
        self.ids = [self.tok(" " + n, add_special_tokens=False).input_ids for n in NAMES]
        assert all(len(i) == 1 for i in self.ids) and len({i[0] for i in self.ids}) == len(NAMES)
        self.ids = [i[0] for i in self.ids]; self.n_calls = 0; self.secs = 0.0
    def render(self, records, q):
        msgs = [{"role": "system", "content": "You answer questions about Kestrel claims using only the records provided."},
                {"role": "user", "content": "Records:\n" + "\n".join(records) + "\n\nQuestion: " + q}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "The handler is"
    def ntok(self, text): return len(self.tok(text, add_special_tokens=False).input_ids)
    def answer(self, records, q):
        ids = self.tok(self.render(records, q), add_special_tokens=False).input_ids
        t0 = time.perf_counter()
        with torch.no_grad():
            lp = torch.log_softmax(self.m(torch.tensor([ids])).logits[0, -1].float(), -1)
        self.secs += time.perf_counter() - t0; self.n_calls += 1
        p = torch.softmax(lp[self.ids], -1)          # renormalized over the 12 names
        return NAMES[int(p.argmax())], float(p.max()), len(ids)

def show(rows, cols):
    print("  ".join(f"{c:>{w}s}" for c, w in cols))
    for r in rows: print("  ".join(f"{str(v):>{w}s}" for v, (_, w) in zip(r, cols)))

# ---------------------------------------------------------------- position
def position(S):
    rng = random.Random(93); rows = []
    for k in (1, 8, 32):
        for pos in ([0.0] if k == 1 else [0.0, 0.25, 0.5, 0.75, 1.0]):
            ok, pg, toks = 0, 0.0, 0
            for _ in range(N):
                ids = set()
                while len(ids) < k: ids.add(cid(rng))
                ids = list(ids); recs = [fact(c, rng.choice(NAMES)) for c in ids]
                g = round(pos * (k - 1)); gold = recs[g].split()[-1].rstrip(".")
                a, p, n = S.answer(recs, question(ids[g]))
                ok += a == gold; toks += n
            rows.append([k, f"{pos:.2f}", f"{ok / N:.0%}", toks // N])
            RESULTS[f"position|k={k}|pos={pos}"] = {"acc": ok / N, "tokens": toks / N}
    print(f"Lookup accuracy by number of records k and relative position of the answer record (N={N} per cell; chance 8%)")
    show(rows, [("k", 3), ("position", 8), ("accuracy", 8), ("mean tokens", 11)])

# ---------------------------------------------------------------- distractors
def distract(S):
    rng = random.Random(94); rows = []
    for kind in ("random", "near-duplicate"):
        ok = 0; n_ = 0; dup_err = 0
        for _ in range(N):
            c = cid(rng); names = rng.sample(NAMES, 8)
            others = [cid(rng) if kind == "random" else near(c, rng) for _ in range(7)]
            recs = [fact(o, nm) for o, nm in zip(others, names[1:])]
            recs.insert(3, fact(c, names[0]))
            a, p, n = S.answer(recs, question(c)); ok += a == names[0]; n_ += n
            dup_err += a in names[1:]
        rows.append([kind, f"{ok / N:.0%}", f"{dup_err / N:.0%}", n_ // N])
        RESULTS[f"distract|{kind}"] = {"acc": ok / N, "wrong_record": dup_err / N, "tokens": n_ / N}
    print(f"\nLookup with 7 distractor records, answer record 4th of 8 (N={N} per row)")
    show(rows, [("distractors", 15), ("accuracy", 8), ("named a distractor's handler", 28), ("mean tokens", 11)])

# ---------------------------------------------------------------- pack corpus
def corpus(rng, n_claims=15):
    """For each claim: one assignment record (the only useful one) and three chatter records that mention the claim
    ID repeatedly and the word 'handles' but carry no answer. Constructed so that lexical relevance and usefulness
    diverge, which is the common case with call notes, emails and logs."""
    docs, owner, useful = [], [], []
    for _ in range(n_claims):
        c = cid(rng); nm = rng.choice(NAMES)
        docs.append(fact(c, nm)); owner.append(c); useful.append(True)
        for t in CHATTER:
            docs.append(t.format(c=c)); owner.append(c); useful.append(False)
    return docs, owner, useful

def bm25_check():
    from rank_bm25 import BM25Okapi
    docs, owner, _ = corpus(random.Random(95))
    toks = [X.words(d) for d in docs]
    mine, lib = X.BM25(toks, idf="atire_eps"), BM25Okapi(toks)
    worst = 0.0; same_rank = 0; gold_top = 0; luc = X.BM25(toks)
    for c in sorted(set(owner)):
        q = X.words(question(c)); a, b = mine.scores(q), list(lib.get_scores(q))
        worst = max(worst, max(abs(x - y) for x, y in zip(a, b)))
        same_rank += sorted(range(len(a)), key=lambda i: -a[i]) == sorted(range(len(b)), key=lambda i: -b[i])
        s = luc.scores(q); gold = docs.index(next(d for d in docs if d.startswith(f"Claim {c} is handled")))
        gold_top += sorted(range(len(s)), key=lambda i: -s[i]).index(gold) + 1
    n = len(set(owner))
    print(f"BM25 from scratch (ATIRE idf with epsilon floor) vs rank_bm25 0.2.2 BM25Okapi on {len(docs)} records, {n} queries:")
    print(f"   max |score difference| {worst:.2e}; identical rankings {same_rank}/{n}")
    print(f"   Lucene-idf BM25: mean rank of the one useful record among {len(docs)}: {gold_top / n:.1f}")
    RESULTS["bm25"] = {"max_abs_diff": worst, "same_rank": same_rank, "n": n, "mean_gold_rank": gold_top / n}

def pack(S):
    rng = random.Random(96); rows = []
    trials = []
    for _ in range(N):
        docs, owner, useful = corpus(rng)
        c = rng.choice(sorted(set(owner)))
        q = question(c); bm = X.BM25([X.words(d) for d in docs]); rel = bm.scores(X.words(q))
        cost = [S.ntok(d) + 1 for d in docs]     # +1 for the newline that joins records
        trials.append((docs, useful, owner, c, q, rel, cost))
    for budget in (48, 96, 192, 384):
        for policy in ("score", "density", "mmr"):
            for order in (("asc", "desc") if budget == 192 else ("asc",)):
                ok = inc = 0; ntoks = 0
                for docs, useful, owner, c, q, rel, cost in trials:
                    if policy == "score": kept = X.pack_by_score(rel, cost, budget)
                    elif policy == "density": kept = X.pack_by_density(rel, cost, budget)
                    else:
                        w = [X.words(d) for d in docs]
                        pr = X.mmr(rel, lambda i, j: X.jaccard(w[i], w[j]), lam=0.5)
                        kept = X.pack_greedy(pr, cost, budget)
                    kept = X.arrange(kept, rel, order)
                    gi = next(i for i in range(len(docs)) if owner[i] == c and useful[i])
                    inc += gi in kept
                    gold = docs[gi].split()[-1].rstrip(".")
                    a, p, n = S.answer([docs[i] for i in kept], q); ok += a == gold; ntoks += sum(cost[i] for i in kept)
                rows.append([budget, policy, order, f"{inc / N:.0%}", f"{ok / N:.0%}", ntoks // N])
                RESULTS[f"pack|{budget}|{policy}|{order}"] = {"included": inc / N, "acc": ok / N, "ctx_tokens": ntoks / N}
    print(f"\nRetrieval under a token budget: 60 records (15 claims x 1 assignment + 3 chatter), N={N} questions per row")
    show(rows, [("budget", 6), ("policy", 7), ("order", 5), ("answer record kept", 18), ("accuracy", 8), ("context tokens", 14)])

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    header("ch09 context_lab.py " + what)
    if what in ("bm25", "all"): bm25_check()
    if what != "bm25":
        S = Scorer()
        for name, f in (("position", position), ("distract", distract), ("pack", pack)):
            if what in (name, "all"): f(S); sys.stdout.flush()
        print(f"\n{S.n_calls} scored prompts, {S.secs / max(S.n_calls, 1) * 1000:.0f} ms per forward pass on average (shared CPU, wall-clock)")
    os.makedirs(OUT, exist_ok=True)
    json.dump(RESULTS, open(os.path.join(OUT, f"context_{what}.json"), "w"), indent=1)
