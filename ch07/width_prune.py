"""Section 7.4: width pruning inside the blocks of SmolLM2-135M. (1) Feed-forward neurons scored at random, by weight
norm, or by mean activation on calibration text, removed by slicing the matrices. (2) Attention: remove one of the three
key-value groups (three query heads each) per layer. (3) Unstructured and 2:4 sparsity by magnitude and by
|weight| x input-norm (the Wanda score), and why it does not shrink a dense file or speed up a dense matmul.
(4) Prefill time of the sliced models."""
import sys, os, time, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 width_prune.py")
import torch, torch.nn as nn
import evalkit as E
torch.manual_seed(0); torch.set_num_threads(8)

base, tok = E.load(E.SMOL)
sets = E.eval_sets(tok)
ref = E.ref_logprobs(base, sets["kl"])
calib = sets["calib"]
HD = base.config.head_dim if getattr(base.config, "head_dim", None) else base.config.hidden_size // base.config.num_attention_heads
G = base.config.num_attention_heads // base.config.num_key_value_heads      # query heads per key-value group

def lin(w, b=None):
    l = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
    l.weight.data = w.clone()
    if b is not None: l.bias.data = b.clone()
    return l

# Calibration statistics, collected once with hooks.
act_mean, in_sq, o_in = {}, {}, {}
hooks = []
for li, blk in enumerate(base.model.layers):
    def mlp_hook(mod, args, out, li=li):
        a = args[0].reshape(-1, args[0].size(-1))                  # input of down_proj = act(gate) * up
        act_mean[li] = act_mean.get(li, 0) + a.abs().sum(0)
    hooks.append(blk.mlp.down_proj.register_forward_hook(mlp_hook))
    def o_hook(mod, args, out, li=li):
        o_in[li] = o_in.get(li, []) + [args[0].reshape(-1, args[0].size(-1))]
    hooks.append(blk.self_attn.o_proj.register_forward_hook(o_hook))
    for name, mod in blk.named_modules():
        if isinstance(mod, nn.Linear):
            def sq_hook(mod, args, out, key=(li, name)):
                x = args[0].reshape(-1, args[0].size(-1))
                in_sq[key] = in_sq.get(key, 0) + (x * x).sum(0)
            hooks.append(mod.register_forward_hook(sq_hook))
with torch.no_grad():
    for i in range(0, len(calib), 4): base(calib[i:i + 4], use_cache=False)
for h in hooks: h.remove()

def prune_mlp(model, frac, rule, seed=0):
    g = torch.Generator().manual_seed(seed)
    for li, blk in enumerate(model.model.layers):
        mlp = blk.mlp; n = mlp.down_proj.weight.shape[1]
        if rule == "random": score = torch.rand(n, generator=g)
        elif rule == "weight norm": score = mlp.down_proj.weight.norm(dim=0) * torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], 1).norm(dim=1)
        else: score = act_mean[li]
        keep = score.argsort(descending=True)[: int(n * (1 - frac))].sort().values
        mlp.gate_proj = lin(mlp.gate_proj.weight[keep]); mlp.up_proj = lin(mlp.up_proj.weight[keep])
        mlp.down_proj = lin(mlp.down_proj.weight[:, keep])
    return model

def prune_kv_group(model, rule):
    for li, blk in enumerate(model.model.layers):
        at = blk.self_attn; nkv = at.k_proj.weight.shape[0] // HD
        if rule == "first group": drop = 0
        else:   # smallest mean norm of the group's contribution to the attention output
            x = torch.cat(o_in[li]); W = at.o_proj.weight
            contrib = [(x[:, g * G * HD:(g + 1) * G * HD] @ W[:, g * G * HD:(g + 1) * G * HD].T).norm(dim=-1).mean().item() for g in range(nkv)]
            drop = min(range(nkv), key=lambda g: contrib[g])
        kv = [g for g in range(nkv) if g != drop]
        q_rows = torch.cat([torch.arange(g * G * HD, (g + 1) * G * HD) for g in kv])
        kv_rows = torch.cat([torch.arange(g * HD, (g + 1) * HD) for g in kv])
        bq = at.q_proj.bias[q_rows] if at.q_proj.bias is not None else None
        bk = at.k_proj.bias[kv_rows] if at.k_proj.bias is not None else None
        bv = at.v_proj.bias[kv_rows] if at.v_proj.bias is not None else None
        at.q_proj = lin(at.q_proj.weight[q_rows], bq); at.k_proj = lin(at.k_proj.weight[kv_rows], bk)
        at.v_proj = lin(at.v_proj.weight[kv_rows], bv); at.o_proj = lin(at.o_proj.weight[:, q_rows])
    return model

def sparsify(model, rule, pattern):
    for li, blk in enumerate(model.model.layers):
        for name, mod in blk.named_modules():
            if not isinstance(mod, nn.Linear): continue
            W = mod.weight.data
            s = W.abs() if rule == "magnitude" else W.abs() * in_sq[(li, name)].sqrt()[None, :]
            if pattern == "50% per row":
                k = W.shape[1] // 2
                idx = s.argsort(dim=1)[:, :k]
                W.scatter_(1, idx, 0.0)
            else:   # 2:4, in every group of 4 consecutive inputs keep the 2 highest scores
                s4 = s.view(W.shape[0], -1, 4); idx = s4.argsort(dim=-1)[..., :2]
                W.view(W.shape[0], -1, 4).scatter_(2, idx, 0.0)
    return model

print("1. Feed-forward neurons removed in every block (intermediate width 1536), no recovery training")
print("   " + E.HEAD)
print("   " + E.row("baseline", base, E.measure(base, tok, ref, sets)))
for frac in (0.25, 0.5):
    for rule in ("random", "weight norm", "activation"):
        m = prune_mlp(copy.deepcopy(base), frac, rule)
        print("   " + E.row(f"{frac:.0%} of neurons, {rule}", m, E.measure(m, tok, ref, sets)))

print("\n2. Attention: one of three key-value groups (3 of 9 query heads) removed in every block")
print("   " + E.HEAD)
for rule in ("first group", "smallest contribution"):
    m = prune_kv_group(copy.deepcopy(base), rule)
    print("   " + E.row(f"1 of 3 KV groups, {rule}", m, E.measure(m, tok, ref, sets)))
print(f"   KV cache per token: {2 * 30 * 3 * HD * 2} bytes with 3 groups in bf16, {2 * 30 * 2 * HD * 2} with 2")

print("\n3. Unstructured and 2:4 sparsity in every linear layer of every block (embeddings untouched)")
print("   " + E.HEAD)
sp = {}
for rule in ("magnitude", "wanda"):
    for pattern in ("50% per row", "2:4"):
        m = sparsify(copy.deepcopy(base), rule, pattern); sp[(rule, pattern)] = m
        z = sum((p == 0).sum().item() for p in m.model.layers.parameters())
        print("   " + E.row(f"{pattern}, {rule}", m, E.measure(m, tok, ref, sets)) + f" | zeros in blocks {z / E.n_params(m, True):.0%}")
W = sp[("wanda", "50% per row")].model.layers[10].mlp.down_proj.weight.data
dense_b = W.numel() * 4
csr = W.to_sparse_csr(); csr_b = csr.values().numel() * 4 + csr.col_indices().numel() * 8 + csr.crow_indices().numel() * 8
print(f"   one 576x1536 matrix at 50% zeros: dense float32 {dense_b / 1e6:.2f} MB, CSR {csr_b / 1e6:.2f} MB "
      f"(values + int64 indices); 2:4 packed would be about {dense_b / 2 / 1e6 + W.numel() / 4 * 2 / 8 / 1e6:.2f} MB (2 values + 2-bit indices per 4)")
x = torch.randn(512, 1536)
W0 = base.model.layers[10].mlp.down_proj.weight.data.clone()    # the same matrix before pruning
def best(f, n=20):
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); f(); t.append(time.perf_counter() - t0)
    return min(t) * 1e3
print(f"   x[512x1536] @ W.T, best of 20: original dense {best(lambda: x @ W0.T):.3f} ms, 50% zeros stored dense "
      f"{best(lambda: x @ W.T):.3f} ms, 50% zeros as CSR {best(lambda: (csr @ x.T)):.3f} ms")

print("\n4. Prefill of 8 x 512 tokens, best of 5 (the sliced models do less arithmetic)")
xb = sets["wiki"][:8]
for name, m in (("baseline", base), ("50% of neurons removed", prune_mlp(copy.deepcopy(base), 0.5, "activation")),
                ("1 of 3 KV groups removed", prune_kv_group(copy.deepcopy(base), "smallest contribution")),
                ("2:4 wanda, stored dense", sp[("wanda", "2:4")])):
    with torch.no_grad():
        m(xb[:1], use_cache=False)
        t = best(lambda: m(xb, use_cache=False), n=5)
    print(f"   {name:>26}: {E.n_params(m) / 1e6:6.1f} M parameters, {t:7.0f} ms")
