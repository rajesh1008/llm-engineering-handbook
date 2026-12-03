"""The Chapter 5 training loop for kgpt on packed token arrays: schedules, parameter groups,
gradient accumulation, clipping, evaluation and resumable checkpoints."""
import math, os, time
import numpy as np, torch, torch.nn.functional as F
from kgpt import GPT


def get_batch(data, B, T, gen):
    """B random windows of T+1 tokens from a packed uint16 array (memory-mapped, never loaded whole)."""
    ix = torch.randint(0, len(data) - T - 1, (B,), generator=gen).tolist()
    w = torch.from_numpy(np.stack([data[i:i + T + 1].astype(np.int64) for i in ix]))
    return w[:, :-1], w[:, 1:]


def lr_at(step, peak, total, warmup, kind="cosine", floor=0.1, decay_frac=0.2):
    """Learning rate for a step. Linear warm-up, then cosine to floor*peak, constant, or warmup-stable-decay."""
    if step < warmup:
        return peak * (step + 1) / warmup
    if kind == "constant":
        return peak
    if kind == "wsd":                                       # hold the peak, then decay linearly over the last part
        start = int(total * (1 - decay_frac))
        if step < start:
            return peak
        return peak * (1 - (1 - floor) * (step - start) / max(1, total - start))
    t = min(1.0, (step - warmup) / max(1, total - warmup))  # cosine: 0 -> 1 over the post-warm-up steps
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t)))


def param_groups(model, wd):
    """Decay matrices; leave norms, biases and (tied) embeddings alone."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 and "tok" not in n else no_decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def evaluate(model, data, T, n_batches=20, B=16):
    """Mean loss on the same validation windows every time (fixed generator)."""
    g = torch.Generator().manual_seed(1234)
    model.eval()
    tot = sum(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
              for x, y in (get_batch(data, B, T, g) for _ in range(n_batches)))
    model.train()
    return tot / n_batches


def save_checkpoint(path, model, opt, step, gen, extra=None):
    """Everything needed to continue exactly: weights, optimizer moments, step, data-order RNG state."""
    state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
             "gen": gen.get_state(), "torch_rng": torch.get_rng_state(), "extra": extra or {}}
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)                         # atomic: a crash mid-save never leaves half a file


def train(cfg, train_data, val_data, steps, B=16, micro=1, peak=3e-3, warmup=50, kind="cosine", floor=0.1,
          wd=0.1, clip=1.0, seed=0, eval_every=0, log_every=0, resume=None, save=None, stop_at=None, model=None):
    """Train kgpt. B is the batch per optimizer step, split into `micro` micro-batches (gradient accumulation).
    Returns the model and a log of (step, lr, train loss, grad norm, val loss or None)."""
    torch.manual_seed(seed)
    model = model or GPT(cfg)
    opt = torch.optim.AdamW(param_groups(model, wd), lr=peak, betas=(0.9, 0.95), eps=1e-8)
    gen = torch.Generator().manual_seed(seed)
    start = 0
    if resume:
        ck = torch.load(resume, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, _ = ck["step"], gen.set_state(ck["gen"]); torch.set_rng_state(ck["torch_rng"])
    log, t0, mb = [], time.perf_counter(), B // micro
    for step in range(start, steps if stop_at is None else stop_at):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, peak, steps, warmup, kind, floor)
        total = 0.0
        for _ in range(micro):
            x, y = get_batch(train_data, mb, cfg.ctx, gen)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten()) / micro   # average over micro-batches
            loss.backward()
            total += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else float("inf")).item()
        opt.step(); opt.zero_grad(set_to_none=True)
        val = evaluate(model, val_data, cfg.ctx) if eval_every and ((step + 1) % eval_every == 0 or step + 1 == steps) else None
        if log_every and (step % log_every == 0 or step + 1 == steps or val is not None):
            log.append((step, opt.param_groups[0]["lr"], total, gn, val))
        if not math.isfinite(total):
            log.append((step, opt.param_groups[0]["lr"], total, gn, None)); break
    if save:
        save_checkpoint(save, model, opt, step + 1, gen)
    return model, log, time.perf_counter() - t0
