"""Fake quantisation for Chapter 7: quantise a weight matrix to b-bit integers and immediately dequantise it, so the
model runs in float32 with exactly the values an integer kernel would see. Scales are per tensor, per output channel
(row), or per group of g consecutive input columns within a row; symmetric (zero at 0) or asymmetric (min-max)."""
import torch, torch.nn as nn


def qdq(W, bits, group=None, sym=True):
    """Quantise-dequantise W [out, in]. group=None: per output channel; group=-1: one scale for the whole tensor."""
    out, n = W.shape
    if group == -1: Wg = W.reshape(1, -1)
    elif group is None: Wg = W
    else: Wg = W.reshape(out * n // group, group)
    if sym:
        qmax = 2 ** (bits - 1) - 1
        scale = Wg.abs().amax(1, keepdim=True).clamp(min=1e-8) / qmax
        Q = (Wg / scale).round().clamp(-qmax - 1, qmax) * scale
    else:
        qmax = 2 ** bits - 1
        lo, hi = Wg.amin(1, keepdim=True), Wg.amax(1, keepdim=True)
        scale = (hi - lo).clamp(min=1e-8) / qmax
        zero = (-lo / scale).round()
        Q = ((Wg / scale).round() + zero).clamp(0, qmax)
        Q = (Q - zero) * scale
    return Q.reshape(out, n)


def bits_per_weight(bits, group, n_in, sym=True, n_out=1):
    """Storage cost including a 16-bit scale (and a b-bit zero point if asymmetric) per group."""
    g = n_in * n_out if group == -1 else (n_in if group is None else group)
    return bits + (16 + (0 if sym else bits)) / g


def linears(model):
    for li, blk in enumerate(model.model.layers):
        for name, mod in blk.named_modules():
            if isinstance(mod, nn.Linear):
                yield li, name, mod


def quantise_model(model, bits, group=None, sym=True):
    """RTN (round-to-nearest) quantisation of every linear layer in the decoder blocks. Returns weight MB at the given
    format for the blocks plus the embedding table (and any untied head) kept in 16-bit."""
    for li, name, mod in linears(model):
        mod.weight.data = qdq(mod.weight.data, bits, group, sym)
    return packed_mb(model, bits, group, sym)


def packed_mb(model, bits, group=None, sym=True):
    """MB a packed format would need: block linears at `bits` plus scales, everything else in 16-bit."""
    qbits = 0.0
    for li, name, mod in linears(model):
        W = mod.weight.data
        qbits += W.numel() * bits_per_weight(bits, group, W.shape[1], sym, W.shape[0])
    blk = set(id(p) for p in model.model.layers.parameters())
    n16 = sum(p.numel() for p in model.parameters() if id(p) not in blk)
    return (qbits / 8 + n16 * 2) / 1e6


# GPTQ (Frantar et al., 2022): quantise one input column at a time and spread its rounding error over the columns not yet
# quantised, weighted by the inverse Hessian H = X^T X of the layer's calibration inputs.
def params(w, bits, sym):
    """Scale and zero point for a block of columns w [out, g] (one set per row)."""
    if sym:
        qmax = 2 ** (bits - 1) - 1
        return w.abs().amax(1).clamp(min=1e-8) / qmax, torch.zeros(w.shape[0]), -qmax - 1, qmax
    qmax = 2 ** bits - 1
    lo, hi = w.amin(1), w.amax(1)
    scale = (hi - lo).clamp(min=1e-8) / qmax
    return scale, (-lo / scale).round(), 0, qmax


def gptq(W, H, bits, group=None, sym=False, block=128, damp=0.01):
    W = W.clone().float(); n = W.shape[1]; H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1; W[:, dead] = 0
    H += damp * torch.diag(H).mean() * torch.eye(n)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    if group is None: sc, z, lo, hi = params(W, bits, sym)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n); W1 = W[:, i1:i2].clone(); E1 = torch.zeros_like(W1); Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if group is not None and (i1 + i) % group == 0:
                sc, z, lo, hi = params(W1[:, i:i + group], bits, sym)
            w = W1[:, i]
            q = ((w / sc).round() + z).clamp(lo, hi)
            q = (q - z) * sc
            Q[:, i1 + i] = q
            err = (w - q) / Hi[i, i]
            W1[:, i:] -= err[:, None] * Hi[i, i:][None, :]
            E1[:, i] = err
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q


def hessians(model, calib, B=4):
    """X^T X of every linear layer's input in the decoder blocks, from the unquantised model in one pass."""
    Hs, hooks = {}, []
    for li, name, mod in linears(model):
        def h(mod, args, out, key=(li, name)):
            x = args[0].reshape(-1, args[0].size(-1)).double()
            Hs[key] = Hs.get(key, 0) + x.T @ x
        hooks.append(mod.register_forward_hook(h))
    with torch.no_grad():
        for i in range(0, len(calib), B): model(calib[i:i + B], use_cache=False)
    for hk in hooks: hk.remove()
    return {k: v.float() for k, v in Hs.items()}


def gptq_model(model, Hs, bits, group=None, sym=False):
    for li, name, mod in linears(model):
        mod.weight.data = gptq(mod.weight.data, Hs[(li, name)], bits, group, sym)
    return model
