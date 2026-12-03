"""Section 7.5: recovering a depth-pruned model with distillation. The student is SmolLM2-135M with 6 of its 30 blocks
removed (the greedy leave-one-out choice from depth_prune.py); the teacher is the unpruned model. Three recovery runs
with the same data, steps and optimiser: (a) cross-entropy on the next token of WikiText training text, (b) KL from the
teacher's next-token distribution (logit distillation), (c) an even mix of the two. Saves the KL student for 7.9."""
import sys, os, time, math, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 distill_recover.py")
import torch, torch.nn.functional as F
import evalkit as E
torch.manual_seed(0); torch.set_num_threads(8)

DROP = [int(x) for x in os.environ.get("CH07_DROP", "").split(",") if x] or None
STEPS, B, T, LR = int(os.environ.get("CH07_STEPS", 120)), 4, 256, 1e-4
WORK = "/workspace/ch07-work"; os.makedirs(WORK, exist_ok=True)

teacher, tok = E.load(E.SMOL)
for p in teacher.parameters(): p.requires_grad_(False)
sets = E.eval_sets(tok)
ref = E.ref_logprobs(teacher, sets["kl"])
train_ids = tok(E.wikitext("train")[:6_000_000], return_tensors="pt").input_ids[0]
print(f"training tokens available: {len(train_ids)}; each run sees {STEPS} x {B} x {T} = {STEPS * B * T} tokens")

# 0. What a soft target carries: the teacher's distribution at one position of a Kestrel note.
text = "The policy covers escape of water from a fixed installation, subject to an"
x = tok(text, return_tensors="pt").input_ids
with torch.no_grad():
    lg = teacher(x).logits[0, -1]
print(f"\n0. Teacher's next-token distribution after: {text!r}")
for temp in (1.0, 2.0):
    p = F.softmax(lg / temp, -1); top = p.topk(6)
    ent = -(p * p.clamp(min=1e-12).log()).sum().item()
    print(f"   T={temp:.0f}: " + ", ".join(f"{tok.decode(int(i))!r} {v:.3f}" for v, i in zip(top.values, top.indices)) + f"  (entropy {ent:.2f} nats)")

DROP = DROP or [13, 14, 15, 16, 17, 18]   # greedy leave-one-out, k=6, Listing 7.8
print(f"\nStudent: blocks {DROP} removed (24 of 30 kept)")

def student():
    s = E.drop_blocks(copy.deepcopy(teacher), DROP)
    for p in s.parameters(): p.requires_grad_(True)
    return s

print("   " + E.HEAD)
s0 = student().eval()
print("   " + E.row("teacher (30 blocks)", teacher, E.measure(teacher, tok, ref, sets)))
print("   " + E.row("pruned, before recovery", s0, E.measure(s0, tok, ref, sets)), flush=True)
del s0

results = {}
for arm in ("cross-entropy", "KL from teacher", "half CE, half KL"):
    s = student().train()
    opt = torch.optim.AdamW(s.parameters(), lr=LR, weight_decay=0.0)
    g = torch.Generator().manual_seed(1)          # identical batches for every arm
    t0 = time.perf_counter(); log = []
    for step in range(STEPS):
        lr = LR * min(1.0, (step + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / STEPS)))
        for gr in opt.param_groups: gr["lr"] = lr
        starts = torch.randint(0, len(train_ids) - T - 1, (B,), generator=g)
        xb = torch.stack([train_ids[i:i + T] for i in starts])
        logits = s(xb, use_cache=False).logits
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), xb[:, 1:].reshape(-1))
        if arm != "cross-entropy":
            with torch.no_grad():
                tl = F.log_softmax(teacher(xb, use_cache=False).logits, -1)
            kl = F.kl_div(F.log_softmax(logits, -1), tl, log_target=True, reduction="none").sum(-1).mean()
        loss = ce if arm == "cross-entropy" else (kl if arm == "KL from teacher" else 0.5 * ce + 0.5 * kl)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(s.parameters(), 1.0); opt.step()
        if (step + 1) % (STEPS // 4) == 0:
            s.eval(); k, _ = E.kl_top1(s, sets["kl"], ref); s.train()
            log.append(f"step {step + 1}: KL to teacher {k:.4f}")
    s.eval()
    r = E.measure(s, tok, ref, sets)
    results[arm] = r
    print("   " + E.row(f"recovered, {arm}", s, r) + f" | {time.perf_counter() - t0:.0f} s", flush=True)
    print("      " + "; ".join(log), flush=True)
    if arm == "KL from teacher":
        torch.save({"drop": DROP, "state_dict": s.state_dict()}, os.path.join(WORK, "student_kd.pt"))
    del s, opt
