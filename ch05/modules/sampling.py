"""Chapter 5's generate(): Listing 4.12's loop with a logits pipeline (temperature, top-k, top-p, min-p,
repetition penalty), batched prompts of equal length, and per-request generators."""
import torch


def top_k(logits, k):
    kth = logits.topk(k, -1).values[..., -1:]                  # the k-th largest logit in each row
    return logits.masked_fill(logits < kth, float("-inf"))


def top_p(logits, p):
    """Keep the smallest set of most-likely tokens whose probabilities sum to at least p (nucleus)."""
    srt, idx = logits.sort(-1, descending=True)
    cum = srt.softmax(-1).cumsum(-1)
    drop = cum - srt.softmax(-1) >= p                           # mass *before* this token already reaches p
    return logits.masked_fill(drop.scatter(-1, idx, drop), float("-inf"))


def min_p(logits, p):
    """Keep tokens whose probability is at least p times the top token's probability."""
    probs = logits.softmax(-1)
    return logits.masked_fill(probs < p * probs.max(-1, keepdim=True).values, float("-inf"))


def repetition_penalty(logits, seen, r):
    """Make tokens already in the sequence less likely: divide positive logits by r, multiply negative ones."""
    g = logits.gather(-1, seen)
    return logits.scatter(-1, seen, torch.where(g > 0, g / r, g * r))


def process(logits, out, temperature=1.0, k=0, p=1.0, mp=0.0, rep=1.0):
    """The order matters and follows the common library convention: penalty, temperature, then truncation."""
    if rep != 1.0:
        logits = repetition_penalty(logits, out, rep)
    logits = logits / temperature
    if k:
        logits = top_k(logits, k)
    if p < 1.0:
        logits = top_p(logits, p)
    if mp:
        logits = min_p(logits, mp)
    return logits


@torch.no_grad()
def generate(model, ids, max_new=40, temperature=0.0, k=0, p=1.0, mp=0.0, rep=1.0, eos_id=None, gen=None,
             return_logits=False):
    """ids: (B, T) prompts of equal length. Greedy when temperature == 0 (after the penalty, if any)."""
    caches = [dict() for _ in model.blocks]
    logits = model(ids, caches)
    out, raw = ids, []
    done = torch.zeros(ids.shape[0], dtype=torch.bool)
    for _ in range(max_new):
        last = logits[:, -1]
        raw.append(last)
        if temperature == 0:
            nxt = process(last, out, rep=rep).argmax(-1, keepdim=True)
        else:
            z = process(last, out, temperature, k, p, mp, rep)
            nxt = torch.multinomial(z.softmax(-1), 1, generator=gen)
        if eos_id is not None:
            nxt = torch.where(done[:, None], torch.full_like(nxt, eos_id), nxt)
            done |= nxt[:, 0] == eos_id
        out = torch.cat([out, nxt], 1)
        if done.all():
            break
        logits = model(nxt, caches)
    return (out, torch.stack(raw, 1)) if return_logits else out
