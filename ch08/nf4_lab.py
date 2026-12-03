"""Section 8.5: the numbers inside QLoRA. (1) Build the 16 NF4 levels from normal quantiles and check them against the
published table. (2) Reconstruction error of NF4 against uniform INT4 on real SmolLM2 weights and on Gaussian noise.
(3) What double quantisation saves. (4) A memory ledger for full fine-tuning, LoRA and QLoRA at 8B and 70B."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch08 nf4_lab.py")
import torch
from nf4 import nf4_levels, int4_levels, quantise, dequantise, double_quantise_scales, bits_per_param
torch.manual_seed(0)

PUBLISHED = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
             -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
             0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
             0.7229568362236023, 1.0]   # NF4 table in bitsandbytes (csrc/kernels.cu)
lv = nf4_levels()
print("1. NF4 levels from normal quantiles")
print("   " + " ".join(f"{v:+.4f}" for v in lv.tolist()))
print(f"   max |ours - bitsandbytes table| = {(lv - torch.tensor(PUBLISHED)).abs().max().item():.1e}; "
      f"exact zero present: {bool((lv == 0).any())}; levels below 0: {(lv < 0).sum().item()}, above 0: {(lv > 0).sum().item()}")

print("\n2. Reconstruction error, absmax blocks of 64 (relative Frobenius error, lower is better)")
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M")
Ws = {"layer 0 q_proj": m.model.layers[0].self_attn.q_proj.weight, "layer 15 down_proj": m.model.layers[15].mlp.down_proj.weight,
      "layer 29 v_proj": m.model.layers[29].self_attn.v_proj.weight, "gaussian 576x576": torch.randn(576, 576)}
print(f"   {'tensor':20s} {'NF4':>8s} {'INT4':>8s} {'NF4 +DQ':>8s}   {'level use, NF4 (min..max share)':>32s}")
for k, W in Ws.items():
    W = W.detach().float()
    e = {}
    for name, L in (("nf4", lv), ("int4", int4_levels())):
        c, s, sh = quantise(W, L); e[name] = ((dequantise(c, s, sh, L) - W).norm() / W.norm()).item()
        if name == "nf4": use = torch.bincount(c.flatten().long(), minlength=16).float() / c.numel()
    c, s, sh = quantise(W, lv); s2 = double_quantise_scales(s)
    e["dq"] = ((dequantise(c, s2, sh, lv) - W).norm() / W.norm()).item()
    print(f"   {k:20s} {e['nf4']:8.4f} {e['int4']:8.4f} {e['dq']:8.4f}   {use.min().item():14.3f} .. {use.max().item():.3f}")

print("\n3. Storage per parameter")
for blk in (64, 128):
    print(f"   block {blk:3d}: plain {bits_per_param(blk):.3f} bits, with double quantisation {bits_per_param(blk, double=True):.3f} bits")

print("\n4. Memory ledger for fine-tuning (weights + gradients + Adam state; activations excluded), GB")
def ledger(P, trainable, mode):
    if mode == "full (bf16 weights, fp32 master + Adam)": return P * (2 + 2 + 4 + 8) / 1e9
    if mode == "full (fp32 everything)": return P * (4 + 4 + 8) / 1e9
    if mode == "LoRA on bf16 base": return (P * 2 + trainable * (4 + 4 + 8)) / 1e9
    if mode == "QLoRA on NF4 base": return (P * bits_per_param(64, double=True) / 8 + trainable * (4 + 4 + 8)) / 1e9
for name, P, lora_p in (("8B", 8.03e9, 41.9e6), ("70B", 70.6e9, 207e6)):
    print(f"   {name} model ({P/1e9:.2f} B parameters; LoRA r=16 on all projections = {lora_p/1e6:.0f} M trainable)")
    for mode in ("full (fp32 everything)", "full (bf16 weights, fp32 master + Adam)", "LoRA on bf16 base", "QLoRA on NF4 base"):
        print(f"      {mode:42s} {ledger(P, lora_p, mode):8.1f}")
