"""kgpt: one configurable decoder-only transformer for Chapter 4.

Every switch in Config corresponds to a design choice discussed in the chapter, so the same
code can be a GPT-2-style model (LayerNorm, GELU, learned positions, biases) or a 2026-style
one (RMSNorm, SwiGLU, RoPE, GQA, QK-norm, no biases). It can also load GPT-2 and Llama-family
weights from Hugging Face checkpoints, which is how we check it is correct.
"""
import math, time
from dataclasses import dataclass, replace
import torch, torch.nn as nn, torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 256
    d: int = 256              # model width (hidden_size)
    n_layers: int = 4
    n_heads: int = 8
    n_kv: int = None          # key-value heads; None = same as n_heads (MHA)
    head_dim: int = None      # None = d // n_heads
    d_ff: int = 1024          # feed-forward hidden width (intermediate_size)
    ctx: int = 128
    norm: str = "rms"         # "layer" | "rms"
    place: str = "pre"        # "pre" | "post" | "out" (OLMo 2 style: norm the sub-layer output)
    ffn: str = "swiglu"       # "relu" | "gelu" | "swiglu" | "geglu"
    gelu_approx: str = "tanh" # GPT-2 used the tanh approximation
    pos: str = "rope"         # "learned" | "rope" | "none"
    rope_theta: float = 10000.0
    bias: bool = False
    tie: bool = True
    qk_norm: bool = False
    window: int = None        # sliding-window width in tokens; None = full causal attention
    local_every: int = 0      # if >0 and window set: every local_every-th layer stays global
    residual: bool = True
    scale_init: bool = True   # GPT-2's 1/sqrt(2N) init for projections that write to the residual stream
    share_blocks: int = 1     # >1: each block is applied this many times in a row (MobileLLM-style)
    eps: float = 1e-5
    kv_repeat: str = "interleave"  # how KV heads map to query heads; "tile" reproduces a common porting bug

    @property
    def hd(self):
        return self.head_dim or self.d // self.n_heads


class RMSNorm(nn.Module):
    """Divide by the root mean square, then scale. No mean subtraction, no bias."""
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))
    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


class LayerNorm(nn.Module):
    """Subtract the mean, divide by the standard deviation, then scale and shift."""
    def __init__(self, d, eps=1e-5, bias=True):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d)) if bias else None
    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        var = (x - mu).pow(2).mean(-1, keepdim=True)
        y = (x - mu) * torch.rsqrt(var + self.eps) * self.weight
        return y + self.bias if self.bias is not None else y


def make_norm(c, d=None):
    d = d or c.d
    return RMSNorm(d, c.eps) if c.norm == "rms" else LayerNorm(d, c.eps, bias=c.bias)


def rope_tables(hd, T, theta, offset=0):
    inv = 1.0 / theta ** (torch.arange(0, hd, 2).float() / hd)
    f = torch.outer(torch.arange(offset, offset + T).float(), inv)
    emb = torch.cat([f, f], -1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):          # "rotate half" layout used by Llama, Qwen, Gemma checkpoints
    x1, x2 = x.chunk(2, -1)
    return x * cos + torch.cat([-x2, x1], -1) * sin


class Attention(nn.Module):
    """Causal self-attention with optional GQA, RoPE, QK-norm, sliding window and a KV cache."""
    def __init__(self, c, window=None):
        super().__init__()
        self.c, self.window = c, window
        self.H, self.KV, hd = c.n_heads, c.n_kv or c.n_heads, c.hd
        self.q = nn.Linear(c.d, self.H * hd, bias=c.bias)
        self.k = nn.Linear(c.d, self.KV * hd, bias=c.bias)
        self.v = nn.Linear(c.d, self.KV * hd, bias=c.bias)
        self.o = nn.Linear(self.H * hd, c.d, bias=c.bias)
        if c.qk_norm:
            self.q_norm, self.k_norm = RMSNorm(hd, c.eps), RMSNorm(hd, c.eps)
        self.max_logit = 0.0          # largest attention score seen in the last forward (diagnostics)
        self.track = False

    def forward(self, x, rope=None, cache=None):
        B, T, _ = x.shape
        hd = self.c.hd
        q = self.q(x).view(B, T, self.H, hd)
        k = self.k(x).view(B, T, self.KV, hd)
        v = self.v(x).view(B, T, self.KV, hd).transpose(1, 2)
        if self.c.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)            # (B, heads, T, hd)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        if cache is not None:                                   # append this step's keys and values
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        S = k.shape[2]
        if self.KV != self.H:
            r = self.H // self.KV
            if self.c.kv_repeat == "tile":
                k, v = k.repeat(1, r, 1, 1), v.repeat(1, r, 1, 1)
            else:
                k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
        qpos = torch.arange(S - T, S).unsqueeze(1)
        kpos = torch.arange(S).unsqueeze(0)
        allowed = kpos <= qpos
        if self.window:
            allowed = allowed & (qpos - kpos < self.window)
        if self.track:
            with torch.no_grad():
                self.max_logit = (q @ k.transpose(-2, -1) / math.sqrt(hd)).abs().max().item()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        return self.o(y.transpose(1, 2).reshape(B, T, self.H * hd))


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.kind, self.approx = c.ffn, c.gelu_approx
        if c.ffn in ("swiglu", "geglu"):
            self.gate = nn.Linear(c.d, c.d_ff, bias=c.bias)
        self.up = nn.Linear(c.d, c.d_ff, bias=c.bias)
        self.down = nn.Linear(c.d_ff, c.d, bias=c.bias)
    def forward(self, x):
        if self.kind == "swiglu":
            return self.down(F.silu(self.gate(x)) * self.up(x))
        if self.kind == "geglu":                                # Gemma's gated variant
            return self.down(F.gelu(self.gate(x), approximate=self.approx) * self.up(x))
        h = self.up(x)
        h = F.gelu(h, approximate=self.approx) if self.kind == "gelu" else F.relu(h)
        return self.down(h)


class Block(nn.Module):
    def __init__(self, c, window=None):
        super().__init__()
        self.c = c
        self.n1, self.attn, self.n2, self.ffn = make_norm(c), Attention(c, window), make_norm(c), FeedForward(c)
    def forward(self, x, rope=None, cache=None):
        p = self.c.place
        if not self.c.residual:                                 # no shortcut: each sub-layer replaces x
            x = self.attn(self.n1(x), rope, cache)
            return self.ffn(self.n2(x))
        if p == "pre":                                          # GPT-2 onwards, Llama, Qwen
            x = x + self.attn(self.n1(x), rope, cache)
            return x + self.ffn(self.n2(x))
        if p == "post":                                         # the 2017 transformer
            x = self.n1(x + self.attn(x, rope, cache))
            return self.n2(x + self.ffn(x))
        if p == "out":                                          # OLMo 2: normalise what each sub-layer writes
            x = x + self.n1(self.attn(x, rope, cache))
            return x + self.n2(self.ffn(x))
        raise ValueError(p)


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab, c.d)
        self.pos = nn.Embedding(c.ctx, c.d) if c.pos == "learned" else None
        def win(i):
            if not c.window:
                return None
            return None if c.local_every and (i + 1) % c.local_every == 0 else c.window
        self.blocks = nn.ModuleList([Block(c, win(i)) for i in range(c.n_layers)])
        self.norm = make_norm(c) if c.place in ("pre", "out") else nn.Identity()
        self.head = nn.Linear(c.d, c.vocab, bias=False)
        self.apply(self._init)
        if c.scale_init:                                        # writes to the residual stream get smaller init
            n_writes = 2 * c.n_layers * c.share_blocks
            for b in self.blocks:
                for w in (b.attn.o.weight, b.ffn.down.weight):
                    nn.init.normal_(w, 0.0, 0.02 / math.sqrt(n_writes))
        if c.tie:
            self.head.weight = self.tok.weight

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, caches=None, return_hidden=False):
        B, T = idx.shape
        offset = caches[0]["k"].shape[2] if caches and "k" in caches[0] else 0
        x = self.tok(idx)
        if self.pos is not None:
            x = x + self.pos(torch.arange(offset, offset + T))
        rope = rope_tables(self.c.hd, T, self.c.rope_theta, offset) if self.c.pos == "rope" else None
        hidden = [x]
        for i, b in enumerate(self.blocks):
            for _ in range(self.c.share_blocks):
                x = b(x, rope, caches[i] if caches else None)
            hidden.append(x)
        logits = self.head(self.norm(x))
        return (logits, hidden) if return_hidden else logits

    def n_params(self):
        return sum(p.numel() for p in self.parameters())     # tied weights are counted once


# ---------- loading published checkpoints ----------

def gpt2_config(hf_cfg):
    return Config(vocab=hf_cfg.vocab_size, d=hf_cfg.n_embd, n_layers=hf_cfg.n_layer, n_heads=hf_cfg.n_head,
                  d_ff=hf_cfg.n_inner or 4 * hf_cfg.n_embd, ctx=hf_cfg.n_positions, norm="layer", place="pre",
                  ffn="gelu", gelu_approx="tanh", pos="learned", bias=True, tie=True, eps=hf_cfg.layer_norm_epsilon)


def from_gpt2(hf):
    """Copy GPT-2 weights into kgpt. GPT-2 stores linear weights as (in, out) Conv1D, so transpose."""
    c = gpt2_config(hf.config)
    m = GPT(c).eval()
    sd = hf.state_dict()
    g = lambda n: sd["transformer." + n]
    with torch.no_grad():
        m.tok.weight.copy_(g("wte.weight")); m.pos.weight.copy_(g("wpe.weight"))
        for i, b in enumerate(m.blocks):
            p = f"h.{i}."
            W, bias = g(p + "attn.c_attn.weight").t(), g(p + "attn.c_attn.bias")
            for j, lin in enumerate((b.attn.q, b.attn.k, b.attn.v)):
                lin.weight.copy_(W[j * c.d:(j + 1) * c.d]); lin.bias.copy_(bias[j * c.d:(j + 1) * c.d])
            b.attn.o.weight.copy_(g(p + "attn.c_proj.weight").t()); b.attn.o.bias.copy_(g(p + "attn.c_proj.bias"))
            b.ffn.up.weight.copy_(g(p + "mlp.c_fc.weight").t()); b.ffn.up.bias.copy_(g(p + "mlp.c_fc.bias"))
            b.ffn.down.weight.copy_(g(p + "mlp.c_proj.weight").t()); b.ffn.down.bias.copy_(g(p + "mlp.c_proj.bias"))
            for n, ln in (("ln_1", b.n1), ("ln_2", b.n2)):
                ln.weight.copy_(g(p + n + ".weight")); ln.bias.copy_(g(p + n + ".bias"))
        m.norm.weight.copy_(g("ln_f.weight")); m.norm.bias.copy_(g("ln_f.bias"))
    return m


def llama_config(h):
    return Config(vocab=h.vocab_size, d=h.hidden_size, n_layers=h.num_hidden_layers, n_heads=h.num_attention_heads,
                  n_kv=h.num_key_value_heads, head_dim=getattr(h, "head_dim", None), d_ff=h.intermediate_size,
                  ctx=h.max_position_embeddings, norm="rms", place="pre", ffn="swiglu", pos="rope",
                  rope_theta=(getattr(h, "rope_theta", None) or h.rope_parameters["rope_theta"]),
                  bias=False, tie=h.tie_word_embeddings, eps=h.rms_norm_eps,
                  qk_norm=h.model_type == "qwen3")


def from_llama(hf):
    """Copy Llama-family weights (Llama, SmolLM2, Qwen3) into kgpt. Names map one to one."""
    c = llama_config(hf.config)
    m = GPT(c).eval()
    sd = hf.state_dict()
    with torch.no_grad():
        m.tok.weight.copy_(sd["model.embed_tokens.weight"])
        for i, b in enumerate(m.blocks):
            p = f"model.layers.{i}."
            for n in "qkvo":
                getattr(b.attn, n).weight.copy_(sd[p + f"self_attn.{n}_proj.weight"])
            if c.qk_norm:
                b.attn.q_norm.weight.copy_(sd[p + "self_attn.q_norm.weight"])
                b.attn.k_norm.weight.copy_(sd[p + "self_attn.k_norm.weight"])
            b.ffn.gate.weight.copy_(sd[p + "mlp.gate_proj.weight"])
            b.ffn.up.weight.copy_(sd[p + "mlp.up_proj.weight"])
            b.ffn.down.weight.copy_(sd[p + "mlp.down_proj.weight"])
            b.n1.weight.copy_(sd[p + "input_layernorm.weight"]); b.n2.weight.copy_(sd[p + "post_attention_layernorm.weight"])
        m.norm.weight.copy_(sd["model.norm.weight"])
        if not c.tie:
            m.head.weight.copy_(sd["lm_head.weight"])
    return m


# ---------- byte-level training used by the experiments ----------

_DATA = None
def wikitext_bytes():
    """WikiText-103 test split as raw UTF-8 bytes (the same corpus Chapter 3 used), 90/10 split."""
    global _DATA
    if _DATA is None:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        p = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
        data = torch.tensor(list("".join(pq.read_table(p).column("text").to_pylist()).encode("utf8")), dtype=torch.long)
        s = int(0.9 * len(data))
        _DATA = data[:s], data[s:]
    return _DATA


def batch(data, B, T, g):
    ix = torch.randint(0, len(data) - T - 1, (B,), generator=g)
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    return x, y


@torch.no_grad()
def evaluate(model, val, T, n=40, B=32):
    g = torch.Generator().manual_seed(1234)                    # same validation windows for every model
    model.eval()
    tot = 0.0
    for _ in range(n):
        x, y = batch(val, B, T, g)
        tot += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    model.train()
    return tot / n


def train(c, steps=400, B=32, lr=1e-3, warmup=50, seed=0, log_every=0, clip=1.0, track_logits=False):
    """Train a byte-level model on WikiText-103 test bytes. Returns a dict of results.
    Identical data order for every config with the same seed."""
    torch.manual_seed(seed)
    train_d, val_d = wikitext_bytes()
    model = GPT(c)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warmup)) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    g = torch.Generator().manual_seed(seed)
    if track_logits:
        for b in model.blocks:
            b.attn.track = True
    log, t0, diverged = [], time.perf_counter(), False
    for s in range(steps):
        x, y = batch(train_d, B, c.ctx, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            diverged = True
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else float("inf")).item()
        opt.step(); sched.step()
        if log_every and (s % log_every == 0 or s == steps - 1):
            ml = max(b.attn.max_logit for b in model.blocks) if track_logits else 0.0
            log.append((s, loss.item(), gn, ml))
    for b in model.blocks:
        b.attn.track = False
    val = evaluate(model, val_d, c.ctx) if not diverged else float("nan")
    return {"model": model, "val": val, "bpb": val / math.log(2), "log": log,
            "secs": time.perf_counter() - t0, "params": model.n_params(), "diverged": diverged}
