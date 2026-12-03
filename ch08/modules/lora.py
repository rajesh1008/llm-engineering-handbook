"""LoRA and DoRA from first principles (Chapter 8, Sections 8.4 and 8.5).

LoRA (Hu et al., 2021): keep the pretrained weight W (out x in) frozen and learn a low-rank update
    W' = W + s * B A,   A: r x in,  B: out x r,  s = alpha / r   (or alpha / sqrt(r) for rsLoRA)
B starts at zero, so the adapted model is exactly the base model at step 0.
DoRA (Liu et al., 2024): split W' into a magnitude and a direction and learn both,
    W' = m * (W + s B A) / ||W + s B A||_row,   m initialised to ||W||_row
where the norm is taken over each output row (one magnitude per output feature). As in the paper, the norm
can be treated as a constant in the backward pass (detach_norm=True) to save memory.
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0, rslora=False, dora=False, detach_norm=True):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha = r, alpha
        self.scale = alpha / math.sqrt(r) if rslora else alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))          # same init as nn.Linear and PEFT
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.dora, self.detach_norm = dora, detach_norm
        if dora:
            self.m = nn.Parameter(base.weight.detach().norm(dim=1).clone())   # one magnitude per output row
        self.merged = False

    def delta(self):
        return self.scale * (self.B @ self.A)

    def forward(self, x):
        if self.merged:
            return self.base(x)
        if not self.dora:
            return self.base(x) + self.scale * F.linear(F.linear(self.drop(x), self.A), self.B)
        W = self.base.weight + self.delta()
        norm = W.norm(dim=1)
        if self.detach_norm:
            norm = norm.detach()
        out = F.linear(self.drop(x), W) * (self.m / norm)
        return out + (self.base.bias if self.base.bias is not None else 0)

    @torch.no_grad()
    def merge(self):
        """Fold the adapter into the base weight: zero extra latency at inference, but one copy per adapter."""
        if self.merged: return
        if self.dora:
            W = self.base.weight + self.delta()
            self.base.weight.copy_(W * (self.m / W.norm(dim=1)).unsqueeze(1))
        else:
            self.base.weight.add_(self.delta())
        self.merged = True


def apply_lora(model, targets=("q_proj", "v_proj"), **kw):
    """Replace every nn.Linear whose name ends with one of `targets`; freeze everything else. Returns the modules."""
    for p in model.parameters():
        p.requires_grad_(False)
    swapped = []
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                lora = LoRALinear(child, **kw)
                setattr(mod, child_name, lora)
                swapped.append((f"{name}.{child_name}", lora))
    return swapped


def count_trainable(model):
    t = sum(p.numel() for p in model.parameters() if p.requires_grad)
    a = sum(p.numel() for p in model.parameters())
    return t, a
