"""Section 7.6, part 3: quantising activations as well as weights (W8A8). (1) Activation outliers: the largest input
channel of each linear layer against the median channel, on calibration text. (2) INT8 activations per tensor and per
token, with INT8 per-channel weights; then SmoothQuant-style scaling (alpha 0.5), which moves part of each outlier
channel's range from the activation into the weight; then keeping outlier channels in 16-bit (the LLM.int8() idea).
All simulated in float32: activations are quantised and dequantised before each matmul."""
import sys, os, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 act_quant.py")
import torch, torch.nn as nn, torch.nn.functional as F
import evalkit as E
from quant import qdq, linears
torch.manual_seed(0); torch.set_num_threads(8)


def qdq_act(x, per_token):
    amax = x.abs().amax(-1, keepdim=True) if per_token else x.abs().amax()
    s = amax.clamp(min=1e-8) / 127
    return (x / s).round().clamp(-128, 127) * s


class W8A8(nn.Module):
    def __init__(self, lin, xmax, per_token, alpha=None, keep_thresh=None):
        super().__init__()
        W = lin.weight.data
        self.s = torch.ones(W.shape[1])
        if alpha is not None:          # SmoothQuant: x/s and W*s; s_j = max|x_j|^a / max|W_j|^(1-a)
            self.s = (xmax.clamp(min=1e-5) ** alpha / W.abs().amax(0).clamp(min=1e-5) ** (1 - alpha)).clamp(min=1e-5)
        self.keep = (xmax > keep_thresh) if keep_thresh is not None else torch.zeros(W.shape[1], dtype=torch.bool)
        Ws = W * self.s[None, :]
        Wq = qdq(Ws, 8, None, True)
        self.register_buffer("Wkeep", W[:, self.keep].clone())   # outlier columns stay in 16-bit (float32 here)
        Wq[:, self.keep] = 0
        self.Wq = nn.Parameter(Wq, requires_grad=False)
        self.bias = lin.bias
        self.per_token = per_token

    def forward(self, x):
        xs = x / self.s
        xo = x[..., self.keep]
        xs = xs.masked_fill(self.keep, 0.0)
        y = F.linear(qdq_act(xs, self.per_token), self.Wq) + (xo @ self.Wkeep.T if self.keep.any() else 0)
        return y + self.bias if self.bias is not None else y


def wrap(model, xmax, **kw):
    for li, blk in enumerate(model.model.layers):
        for name, mod in list(blk.named_modules()):
            if isinstance(mod, nn.Linear):
                parent = blk.get_submodule(name.rsplit(".", 1)[0]); attr = name.rsplit(".", 1)[1]
                setattr(parent, attr, W8A8(mod, xmax[(li, name)], **kw))
    return model


for mname in (E.SMOL, E.QWEN):
    base, tok = E.load(mname)
    sets = E.eval_sets(tok)
    ref = E.ref_logprobs(base, sets["kl"])
    xmax, hooks = {}, []
    for li, name, mod in linears(base):
        def h(mod, args, out, key=(li, name)):
            a = args[0].reshape(-1, args[0].size(-1)).abs().amax(0)
            xmax[key] = torch.maximum(xmax[key], a) if key in xmax else a
        hooks.append(mod.register_forward_hook(h))
    with torch.no_grad():
        for i in range(0, len(sets["calib"]), 4): base(sets["calib"][i:i + 4], use_cache=False)
    for hk in hooks: hk.remove()
    short = mname.split("/")[1]
    print(f"=== {short} ===")
    print("1. Input activations of each linear layer on calibration text: largest channel max |x| vs the median channel")
    print(f"   {'block':>5} | {'q/k/v input':>22} | {'o_proj input':>22} | {'gate/up input':>22} | {'down_proj input':>22}")
    L = len(base.model.layers)
    for li in sorted(set([0, 1, 2, L // 2, L - 2, L - 1])):
        cells = []
        for name in ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"):
            v = xmax[(li, name)]
            cells.append(f"{v.max():8.1f} vs {v.median():5.2f} ({int((v > 6).sum()):3d})")
        print(f"   {li:5d} | " + " | ".join(f"{c:>22}" for c in cells))
    print("   (in brackets: number of channels whose max |x| exceeds 6)")
    print("\n2. INT8 weights (per channel) and INT8 activations, every linear layer in the blocks")
    print("   " + E.HEAD)
    for label, kw in (("W8A8 per-tensor", dict(per_token=False)),
                      ("W8A8 per-token", dict(per_token=True)),
                      ("W8A8 per-tensor + smooth 0.5", dict(per_token=False, alpha=0.5)),
                      ("W8A8 per-token + smooth 0.5", dict(per_token=True, alpha=0.5)),
                      ("W8A8 per-tensor, x>6 in 16-bit", dict(per_token=False, keep_thresh=6.0))):
        m = wrap(copy.deepcopy(base), xmax, **kw)
        print("   " + E.row(label, m, E.measure(m, tok, ref, sets)), flush=True)
        del m
    del base, ref
    print()
