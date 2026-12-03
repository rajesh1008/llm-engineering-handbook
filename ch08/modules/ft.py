"""Fine-tuning utilities for Chapter 8: prompt formatting with response masking, a small training loop,
batched greedy generation and the retention measurements (WikiText perplexity, KL to the base model, fact probe)."""
import math, time, random
import torch, torch.nn.functional as F
import claims_data as C

PROMPT = "Claim note: {note}\nTriage JSON: "          # fine-tuned models need no instruction
INSTRUCT_PROMPT = C.INSTRUCTION + "\n\nClaim note: {note}"   # used for prompting baselines

def encode(tok, ex, mask_prompt=True):
    p = tok(PROMPT.format(note=ex["note"])).input_ids
    t = tok(C.target_text(ex["target"])).input_ids + [tok.eos_token_id]
    ids = p + t
    labels = ([-100] * len(p) if mask_prompt else list(p)) + t
    return ids, labels

def collate(tok, batch, mask_prompt=True):
    enc = [encode(tok, e, mask_prompt) for e in batch]
    L = max(len(i) for i, _ in enc)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((len(enc), L), pad); lab = torch.full((len(enc), L), -100); att = torch.zeros((len(enc), L), dtype=torch.long)
    for k, (i, l) in enumerate(enc):
        ids[k, :len(i)] = torch.tensor(i); lab[k, :len(l)] = torch.tensor(l); att[k, :len(i)] = 1
    return ids, lab, att

def lm_loss(model, ids, lab, att):
    """Next-token loss on labelled positions only. The output projection is applied just where a label exists,
    which with response masking is a small share of positions and saves most of the vocabulary-sized matmul."""
    h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    keep = y != -100
    logits = model.lm_head(h[keep])
    return F.cross_entropy(logits.float(), y[keep])

def train(model, tok, data, steps=120, bs=8, lr=2e-4, warmup=10, seed=0, mask_prompt=True,
          replay=None, replay_every=0, wd=0.0, log_every=20, clip=1.0):
    """AdamW, linear warm-up then cosine decay, gradient clipping. `replay` is a tensor of general-text windows;
    every `replay_every`-th step trains on one replay batch instead of task data (a simple rehearsal mix)."""
    g = random.Random(seed); torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.999))
    model.train(); log = []; t0 = time.time(); order = []
    for step in range(steps):
        f = lr * min(1.0, (step + 1) / warmup) * (0.5 * (1 + math.cos(math.pi * step / steps)) if step >= warmup else 1.0)
        for gr in opt.param_groups: gr["lr"] = f
        if replay is not None and replay_every and step % replay_every == replay_every - 1:
            x = replay[torch.randint(len(replay), (bs // 2,))]
            loss = lm_loss(model, x, x.clone(), torch.ones_like(x))
        else:
            if len(order) < bs: order += g.sample(range(len(data)), len(data))
            batch = [data[order.pop()] for _ in range(bs)]
            loss = lm_loss(model, *collate(tok, batch, mask_prompt))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip); opt.step()
        if step % log_every == 0 or step == steps - 1:
            log.append((step, round(loss.item(), 4)))
    model.eval()
    return log, time.time() - t0

@torch.no_grad()
def generate(model, tok, prompts, max_new=28, bs=16):
    """Batched greedy decoding with left padding; stops a row at the first '}' or EOS."""
    tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                             stop_strings=["}"], tokenizer=tok)
        outs += tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    tok.padding_side = "right"
    return outs

def evaluate_task(model, tok, examples, prompts=None):
    prompts = prompts or [PROMPT.format(note=e["note"]) for e in examples]
    texts = generate(model, tok, prompts)
    return C.score([C.parse(t) for t in texts], examples), texts
