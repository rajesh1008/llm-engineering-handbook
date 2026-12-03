"""NormalFloat-4 (NF4) block quantisation as used by QLoRA (Dettmers et al., 2023), on the CPU in plain PyTorch.

NF4 places its 16 levels at quantiles of a standard normal, so that weights that are roughly normal after
absmax scaling use every level about equally often. The construction follows the asymmetric recipe in the
bitsandbytes reference implementation: 8 positive levels, 7 negative levels and an exact zero, scaled to [-1, 1].
"""
import torch

def nf4_levels(offset=0.9677083):
    N = torch.distributions.Normal(0.0, 1.0)
    pos = N.icdf(torch.linspace(offset, 0.5, 9, dtype=torch.float64)[:-1])        # 8 positive
    neg = -N.icdf(torch.linspace(offset, 0.5, 8, dtype=torch.float64)[:-1])       # 7 negative
    v = torch.cat([pos, torch.zeros(1, dtype=torch.float64), neg]).sort().values
    return (v / v.abs().max()).float()

def int4_levels():
    """Symmetric uniform 4-bit levels on [-1, 1] (15 used values plus the unused -8 mapped to -1)."""
    return torch.linspace(-1, 1, 15)

def quantise(w, levels, block=64):
    """Absmax block quantisation: returns (codes uint8, scales float32, shape)."""
    flat = w.reshape(-1, block)
    scale = flat.abs().amax(1, keepdim=True).clamp_min(1e-12)
    codes = (flat / scale).unsqueeze(-1).sub(levels).abs().argmin(-1).to(torch.uint8)
    return codes, scale.squeeze(1), w.shape

def dequantise(codes, scale, shape, levels):
    return (levels[codes.long()] * scale.unsqueeze(1)).reshape(shape)

def double_quantise_scales(scale, block=256):
    """Quantise the fp32 block scales to 8 bits in blocks of 256 (QLoRA's 'double quantisation').
    Symmetric absmax int8 on the mean-centred scales; returns the reconstructed scales."""
    mean = scale.mean()
    s = (scale - mean).reshape(-1, block) if scale.numel() % block == 0 else (scale - mean).reshape(1, -1)
    c = s.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    q = torch.round(s / c).clamp(-127, 127)
    return (q * c).reshape(-1) + mean

def bits_per_param(block=64, dq_block=256, double=False):
    return 4 + (8 / block + 32 / (block * dq_block) if double else 32 / block)

def fake_nf4_(linear, block=64, double=True):
    """Replace a Linear's weight in place by its NF4 reconstruction (the numerics QLoRA computes with)."""
    lv = nf4_levels()
    with torch.no_grad():
        codes, scale, shape = quantise(linear.weight.data.float(), lv, block)
        if double: scale = double_quantise_scales(scale)
        linear.weight.data.copy_(dequantise(codes, scale, shape, lv))
