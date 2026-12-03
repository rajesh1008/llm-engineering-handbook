"""Section 6.8: training instabilities on kgpt. Attention-logit growth at a high learning rate and two mitigations
(QK-norm, z-loss); then two incidents in a normal run, a learning-rate bug and a run of corrupted batches,
with the signals that show them, a simple detector, and recovery by rewinding to a checkpoint."""
import sys, os, math, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
import torch, torch.nn.functional as F
from kgpt import Config, GPT
from corpus import get_corpus
from loop import get_batch, evaluate, lr_at, param_groups

header("ch06 instability.py")
torch.set_num_threads(8)
tok, tr, va = get_corpus()


def make(qk=False):
    cfg = Config(vocab=8192, d=192, n_layers=4, n_heads=4, n_kv=2, d_ff=512, ctx=128, qk_norm=qk)
    torch.manual_seed(0)
    m = GPT(cfg)
    for b in m.blocks:
        b.attn.track = True                                     # record the largest attention score each forward
    return m, torch.optim.AdamW(param_groups(m, 0.1), lr=1e-3, betas=(0.9, 0.95))


def step(m, opt, x, y, lr, zloss=0.0):
    for gr in opt.param_groups:
        gr["lr"] = lr
    logits = m(x)
    lz = torch.logsumexp(logits.float(), -1)                    # log of the softmax normaliser Z, per token
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    (loss + zloss * (lz ** 2).mean()).backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item()     # norm before clipping
    before = [p.detach().clone() for p in m.parameters()]
    opt.step(); opt.zero_grad(set_to_none=True)
    num = sum((p.detach() - b).pow(2).sum() for p, b in zip(m.parameters(), before)).sqrt()
    den = sum(b.pow(2).sum() for b in before).sqrt()
    return loss.item(), gn, (num / den).item(), max(b.attn.max_logit for b in m.blocks), lz.mean().item()


print("1. 250 steps of 16 x 128 tokens at two peak learning rates, with and without mitigations")
print(f"   {'run':>34} | {'val loss':>8} | {'max attention score':>19} | {'mean log Z':>10}")
for name, lr, qk, z in (("lr 3e-3", 3e-3, False, 0), ("lr 3e-2", 3e-2, False, 0), ("lr 3e-2, QK-norm", 3e-2, True, 0),
                        ("lr 3e-2, QK-norm, z-loss 1e-4", 3e-2, True, 1e-4)):
    m, opt = make(qk); g = torch.Generator().manual_seed(0)
    for s in range(250):
        x, y = get_batch(tr, 16, 128, g)
        r = step(m, opt, x, y, lr_at(s, lr, 250, 20), z)
    print(f"   {name:>34} | {evaluate(m, va, 128):8.3f} | {r[3]:19.0f} | {r[4]:10.2f}")

STEPS, EV = 350, 200


def incident(kind, rewind_to=None):
    """kind: None (clean), 'lr' (peak lr x30 for 5 steps), 'data' (10 batches of one repeated token).
    With rewind_to, restart from the checkpoint at that step with the cause removed."""
    m, opt = make(); g = torch.Generator().manual_seed(0)
    log, ckpts, start = [], {}, 0
    if rewind_to is not None:
        st = CKPT[kind][rewind_to]
        m.load_state_dict(st["m"]); opt.load_state_dict(st["o"]); g.set_state(st["g"]); start = rewind_to
    for s in range(start, STEPS):
        if s % 50 == 0 and rewind_to is None:
            ckpts[s] = {"m": copy.deepcopy(m.state_dict()), "o": copy.deepcopy(opt.state_dict()), "g": g.get_state()}
        x, y = get_batch(tr, 16, 128, g)
        lr = lr_at(s, 3e-3, STEPS, 30)
        bad = rewind_to is None and EV <= s < EV + (5 if kind == "lr" else 10)
        if bad and kind == "lr":
            lr *= 30
        if bad and kind == "data":
            x = torch.full_like(x, int(x[0, 0])); y = torch.full_like(y, int(x[0, 0]))
        if rewind_to is not None and kind == "data" and EV <= s < EV + 10:
            continue                                            # skip the batches seen before and during the spike
        log.append((s,) + step(m, opt, x, y, lr))
    if rewind_to is None:
        CKPT[kind] = ckpts
    return evaluate(m, va, 128), log


def flags(log, w=20):
    """Steps where loss is 3 sigma above its trailing mean, or grad norm is 3x its trailing median."""
    out = []
    for i in range(w, len(log)):
        L = torch.tensor([r[1] for r in log[i - w:i]]); G = torch.tensor([r[2] for r in log[i - w:i]])
        if log[i][1] > L.mean() + 3 * L.std() or log[i][2] > 3 * G.median():
            out.append(log[i][0])
    return out


CKPT = {}
v_clean, log_clean = incident(None)
print(f"\n2. A normal run (lr 3e-3, {STEPS} steps): clean val loss {v_clean:.3f}; detector flags: {flags(log_clean) or 'none'}")
for kind, what in (("lr", "peak lr x30 for steps 200-204 (a scheduler bug)"),
                   ("data", "steps 200-209 serve batches of one repeated token (a bad shard)")):
    v, log = incident(kind)
    print(f"\n   Incident: {what}")
    print(f"   {'step':>4} | {'train loss':>10} | {'grad norm':>9} | {'update / weight':>15} | {'max attn score':>14}")
    for r in log:
        if r[0] in (195, 199, 200, 201, 202, 204, 206, 209, 210, 212, 215, 220, 250, 300, 349):
            print(f"   {r[0]:>4} | {r[1]:10.2f} | {r[2]:9.2f} | {r[3]:15.2e} | {r[4]:14.1f}")
    f = flags(log)
    print(f"   detector flags at steps: {f[:12]}{' ...' if len(f) > 12 else ''}")
    vr, _ = incident(kind, rewind_to=150)
    fix = "fixed schedule" if kind == "lr" else "the 10 bad batches skipped"
    print(f"   final val loss: pushed through {v:.3f} | rewound to step 150 checkpoint, {fix}: {vr:.3f} | clean {v_clean:.3f}")
