"""Section 9.5 experiments (CPU). Usage: python memory_lab.py [cost|recall|all]
  cost    prompt tokens processed over a 32-turn conversation for each memory strategy (SmolLM2 tokenizer; no model)
  recall  a handler is assigned early in a synthetic claims conversation (and in half the conversations corrected
          later), followed by chatter that mentions other claims and handlers; at the last turn the model is asked
          who handles the customer's claim. Strategies: full history, last-6-turn window, structured state only,
          structured state + window. Label scoring over 12 single-token names (chance 8%), SmolLM2-135M-Instruct.
Every number printed is measured on this machine."""
import sys, os, json, random, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
import memory as M
from env_header import header
SMOL_I = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUT = os.path.join(os.path.dirname(__file__), "outputs"); os.makedirs(OUT, exist_ok=True)
NAMES = "Tom Ana Omar Grace Ken Raj Sofia Ben Mei Hugo Ivan Nina".split()
N = int(os.environ.get("N", "40")); RES = {}
SYSTEM = "You are Kestrel's claims assistant. Answer using the conversation and the application's state."
RULES = [("customer_claim", r"[Mm]y claim is (KC-\d{5})"),
         ("handler", r"(?:assigned to|now handled by) ([A-Z][a-z]+) for your claim")]
CHATTER = ["User: Is claim {c} the one my neighbor mentioned? I think {n} handles that one.\nAssistant: I can only discuss your own claim; claim {c} belongs to another customer.",
           "User: My brother's claim {c} went to {n}, is that normal?\nAssistant: Claims are assigned by line of business and workload; {n} handles many claims.",
           "User: Can you remind me what documents I still need?\nAssistant: Please upload the repair estimate and two photos of the damage.",
           "User: The adjuster for claim {c} was {n} last year, I think.\nAssistant: That was a different claim; your current claim has its own handler."]


def conversation(rng, T, correct):
    mine = f"KC-{rng.randint(10000, 99999)}"; h1 = rng.choice(NAMES); h2 = rng.choice([x for x in NAMES if x != h1])
    turns = [f"User: My claim is {mine}, water damage in the kitchen.\nAssistant: Thank you. Your claim is registered.",
             f"User: Who will look after it?\nAssistant: It has been assigned to {h1} for your claim."]
    k_corr = T // 2 if correct else None
    while len(turns) < T - 1:
        if k_corr is not None and len(turns) == k_corr:
            turns.append(f"User: I got an email saying the handler changed.\nAssistant: Yes, it is now handled by {h2} for your claim.")
            continue
        c = f"KC-{rng.randint(10000, 99999)}"
        turns.append(rng.choice(CHATTER).format(c=c, n=rng.choice([x for x in NAMES if x not in (h1, h2)])))
    gold = h2 if correct else h1
    return turns, gold


class Scorer:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(SMOL_I)
        self.m = AutoModelForCausalLM.from_pretrained(SMOL_I, dtype=torch.float32).eval()
        self.ids = [self.tok(" " + n, add_special_tokens=False).input_ids[0] for n in NAMES]
    def answer(self, context):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": context + "\n\nUser: Who is the handler for my claim now?"}]
        ids = self.tok(self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                       + "The handler for your claim is", add_special_tokens=False).input_ids
        with torch.no_grad():
            lp = torch.log_softmax(self.m(torch.tensor([ids])).logits[0, -1].float(), -1)
        return NAMES[int(lp[self.ids].argmax())], len(ids)


def contexts(turns):
    st = M.StateTracker(RULES)
    for i, t in enumerate(turns): st.update(i + 1, t)
    state = M.render_state(st)
    return {"full history": "\n".join(turns), "window (last 6 turns)": "\n".join(M.window(turns, 6)),
            "state only": state, "state + window": state + "\n\nRecent turns:\n" + "\n".join(M.window(turns, 6))}, st


def cost():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SMOL_I); rng = random.Random(5)
    turns, _ = conversation(rng, 32, True)
    u = sum(len(tok(t).input_ids) for t in turns) / len(turns); s = len(tok(SYSTEM).input_ids)
    st = M.StateTracker(RULES)
    for i, t in enumerate(turns): st.update(i + 1, t)
    k = len(tok(M.render_state(st)).input_ids)
    print(f"32-turn conversation: mean {u:.1f} tokens per turn, system {s}, rendered state {k} tokens")
    rows = {"full history": M.history_cost(32, round(u), s), "window (last 6 turns)": M.history_cost(32, round(u), s, w=6),
            "state only": 32 * (s + k), "state + window": M.history_cost(32, round(u), s, w=6, state_tokens=k)}
    for name, v in rows.items(): print(f"  {name:22s} {v:7,d} prompt tokens over 32 turns")
    RES["cost"] = {"u": u, "s": s, "state_tokens": k, "totals": rows}


def recall():
    S = Scorer(); out = {}
    print(f"Recall of the customer's handler at the last turn (N={N} conversations per cell, half with a correction; chance 8%)")
    print(f"{'turns':>5s}  {'strategy':22s} {'accuracy':>8s} {'corrected':>9s} {'mean tokens':>11s}")
    for T in (8, 16, 32):
        rng = random.Random(100 + T); convs = [conversation(rng, T, i % 2 == 1) for i in range(N)]
        for name in ("full history", "window (last 6 turns)", "state only", "state + window"):
            ok = okc = nc = toks = 0
            for (turns, gold), i in zip(convs, range(N)):
                ctx, _ = contexts(turns); a, n = S.answer(ctx[name]); toks += n
                ok += a == gold
                if i % 2 == 1: nc += 1; okc += a == gold
            print(f"{T:5d}  {name:22s} {ok/N:8.0%} {okc/nc:9.0%} {toks//N:11d}")
            out[f"T={T}|{name}"] = {"acc": ok / N, "acc_corrected": okc / nc, "tokens": toks / N}
    RES["recall"] = out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    header(f"ch09 memory_lab.py {what}")
    if what in ("cost", "all"): cost()
    if what in ("recall", "all"): recall()
    json.dump(RES, open(os.path.join(OUT, f"memory_{what}.json"), "w"), indent=1)
