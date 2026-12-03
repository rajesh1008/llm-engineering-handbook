"""Section 4.9: read config.json like an engineer. For each model: recompute the parameter count from the
config alone and check it against the checkpoint header, size the weights and the KV cache, and list the
settings that a conversion script or serving engine must get right."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch04 read_config.py")
from huggingface_hub import hf_hub_download, get_safetensors_metadata
from transformers import AutoConfig

REPOS = ["gpt2", "HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen3-0.6B", "unsloth/gemma-3-1b-pt",
         "unsloth/Llama-3.2-1B", "allenai/OLMo-2-0425-1B", "HuggingFaceTB/SmolLM3-3B", "mistralai/Mistral-7B-v0.1"]
NORMS_PER_LAYER = {"gemma3_text": 4}          # sandwich norm: input and output of both sub-layers
QK_NORM_PER_HEAD = {"qwen3", "gemma3_text"}   # one RMSNorm of width head_dim for q and one for k
QK_NORM_FULL = {"olmo2"}                      # q_norm and k_norm over the full projection width


def shape(c):
    if c.model_type == "gpt2":
        return dict(V=c.vocab_size, d=c.n_embd, L=c.n_layer, H=c.n_head, KV=c.n_head, hd=c.n_embd // c.n_head,
                    ff=c.n_inner or 4 * c.n_embd, tie=True, ctx=c.n_positions)
    return dict(V=c.vocab_size, d=c.hidden_size, L=c.num_hidden_layers, H=c.num_attention_heads,
                KV=c.num_key_value_heads, hd=getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads,
                ff=c.intermediate_size, tie=c.tie_word_embeddings, ctx=c.max_position_embeddings)


def params_from_config(c):
    s = shape(c); V, d, L, H, KV, hd, ff = (s[k] for k in ("V", "d", "L", "H", "KV", "hd", "ff"))
    if c.model_type == "gpt2":                # fused QKV with biases, 2-matrix GELU MLP with biases, LayerNorm w+b
        per = (3 * d * d + 3 * d) + (d * d + d) + (2 * d * ff + ff + d) + 4 * d
        return V * d + s["ctx"] * d + L * per + 2 * d
    attn = d * H * hd + 2 * d * KV * hd + H * hd * d
    if c.model_type == "qwen2" or getattr(c, "attention_bias", False):
        attn += H * hd + 2 * KV * hd              # biases on q, k, v (Qwen2 always has them)
    qk = 2 * hd if c.model_type in QK_NORM_PER_HEAD else (H * hd + KV * hd if c.model_type in QK_NORM_FULL else 0)
    per = attn + qk + 3 * d * ff + NORMS_PER_LAYER.get(c.model_type, 2) * d
    return V * d * (1 if s["tie"] else 2) + L * per + d


def kv_layout(c, raw):
    """Per-layer cached positions as a function of T: None = all T positions, int = sliding window."""
    s = shape(c)
    types = getattr(c, "layer_types", None)
    win = getattr(c, "sliding_window", None)
    if types and win:
        return [win if t == "sliding_attention" else None for t in types]
    if win and raw.get("use_sliding_window", True):
        return [win] * s["L"]
    return [None] * s["L"]


rows, notes = [], {}
for r in REPOS:
    raw = json.load(open(hf_hub_download(r, "config.json")))
    c = AutoConfig.from_pretrained(r)
    sm = get_safetensors_metadata(r)
    meta = sm.parameter_count
    ckpt = sum(meta.values())
    tensors = {n: t for fm in sm.files_metadata.values() for n, t in fm.tensors.items()}
    s = shape(c)
    calc = params_from_config(c)
    per_pos = 2 * s["KV"] * s["hd"] * 2                      # bf16 key + value for one layer, one position
    layout = kv_layout(c, raw)
    kv32k = sum(min(32768, w) if w else 32768 for w in layout) * per_pos
    rows.append((r.split("/")[-1], c.model_type, s, calc, ckpt, "/".join(meta), per_pos * s["L"], kv32k))
    f = []
    if ckpt != calc:                                          # explain any difference from the stored tensor names
        count = lambda keep: sum(eval("*".join(map(str, t.shape)) or "1") for n, t in tensors.items() if keep(n))
        buffers = count(lambda n: n.split(".")[-2:] in (["attn", "bias"], ["attn", "masked_bias"]))
        head = count(lambda n: n == "lm_head.weight") if s["tie"] else 0
        f.append(f"checkpoint holds {ckpt - calc:,} more values than the config implies: "
                 f"attention-mask buffers {buffers:,}, a stored copy of the tied output head {head:,}")
    rp = getattr(c, "rope_parameters", None) or {}
    if "full_attention" in rp:                                # per-layer-type RoPE settings
        f.append("two RoPE bases: " + ", ".join(f"{k} {v['rope_theta']:,}" for k, v in rp.items()))
    elif rp.get("rope_type", "default") != "default":
        f.append(f"RoPE scaling '{rp['rope_type']}', factor {rp.get('factor')}, original context "
                 f"{rp.get('original_max_position_embeddings'):,} -> {s['ctx']:,}")
    elif rp:
        f.append(f"rope_theta {rp['rope_theta']:,}")
    if any(layout) and not all(layout):
        f.append(f"{sum(1 for w in layout if w)} of {len(layout)} layers use a {max(w for w in layout if w)}-token sliding window")
    elif all(layout):
        f.append(f"every layer uses a {layout[0]}-token sliding window")
    if raw.get("sliding_window") and raw.get("use_sliding_window") is False:
        f.append(f"config.json says sliding_window={raw['sliding_window']} but use_sliding_window=false: full attention")
    if raw.get("no_rope_layers"):
        f.append(f"no RoPE in {raw['no_rope_layers'].count(0)} of {len(raw['no_rope_layers'])} layers (NoPE layers)")
    if c.model_type in QK_NORM_PER_HEAD | QK_NORM_FULL:
        f.append("QK-norm weights in every layer")
    if c.model_type == "qwen2":
        f.append("biases on q, k, v projections")
    if NORMS_PER_LAYER.get(c.model_type) == 4:
        f.append("four norms per layer (pre and post each sub-layer)")
    if c.model_type == "olmo2":
        f.append("norms on sub-layer outputs (reordered norm), no input norms")
    if getattr(c, "hidden_activation", None) or getattr(c, "activation_function", None):
        f.append(f"activation {getattr(c, 'hidden_activation', None) or c.activation_function}")
    if getattr(c, "query_pre_attn_scalar", None):
        f.append(f"attention scale 1/sqrt({c.query_pre_attn_scalar}) set in config")
    if not s["tie"]:
        f.append("separate output head (untied)")
    if raw.get("torch_dtype") == "float32" or raw.get("dtype") == "float32":
        f.append("checkpoint stored in float32: download is twice the bf16 size")
    notes[r.split("/")[-1]] = f

print("== Parameter count from config.json alone, against the checkpoint's safetensors header")
print(f"{'model':>16} | {'type':>11} | {'d':>5} | {'L':>3} | {'H/KV':>6} | {'hd':>4} | {'ff':>6} | {'vocab':>7} | {'from config':>13} | {'checkpoint':>13} | {'difference':>11}")
for name, mt, s, calc, ckpt, dt, _, _ in rows:
    print(f"{name:>16} | {mt:>11} | {s['d']:>5} | {s['L']:>3} | {str(s['H']) + '/' + str(s['KV']):>6} | {s['hd']:>4} | {s['ff']:>6} | "
          f"{s['V']:>7,} | {calc:>13,} | {ckpt:>13,} | {ckpt - calc:>11,}")

print("\n== Memory: weights and KV cache (batch 1, bf16 cache)")
print(f"{'model':>16} | {'ckpt dtype':>10} | {'weights bf16':>12} | {'weights 4-bit':>13} | {'KV per token':>12} | {'KV at 32k tokens':>16}")
for name, mt, s, calc, ckpt, dt, kvtok, kv32k in rows:
    print(f"{name:>16} | {dt:>10} | {ckpt * 2 / 2**30:9.2f} GiB | {ckpt * 0.5 / 2**30:10.2f} GiB | {kvtok / 1024:9.1f} KiB | {kv32k / 2**30:12.2f} GiB")

print("\n== Settings to check before converting or serving")
for name, f in notes.items():
    print(f"{name}:")
    for x in f:
        print(f"   - {x}")
