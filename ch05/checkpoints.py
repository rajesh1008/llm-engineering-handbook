"""Section 5.7: saving, loading and publishing weights. Formats, the traps, and an export of our own model
to the Hugging Face Llama format, verified against kgpt."""
import sys, os, time, hashlib, tempfile, shutil, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch05 checkpoints.py")
import torch, torch.nn.functional as F
from safetensors.torch import save_file, save_model, load_file
from kgpt import Config, GPT
from corpus import get_corpus
from loop import train, evaluate
from sampling import generate
torch.set_num_threads(8)
tok, tr, va = get_corpus()
cfg = Config(vocab=8192, d=256, n_layers=4, n_heads=4, n_kv=2, d_ff=688, ctx=256)   # GQA, so export is not trivial
d = tempfile.mkdtemp()
model, _, secs = train(cfg, tr, va, steps=80, B=16, peak=3e-3, warmup=10, seed=0, save=os.path.join(d, "resume.pt"))
model.eval()
print(f"trained a {model.n_params():,}-parameter GQA model for 80 steps ({secs:.0f} s); val loss {evaluate(model, va, 256):.4f}")
import re
def first_line(e, n=1):
    """The exception type and its first n lines, without terminal colour codes, cut to 110 characters each."""
    lines = re.sub(r"(\x1b)?\[[0-9;]*m", "", str(e)).strip().splitlines()
    return f"{type(e).__name__}: " + " / ".join(l.strip()[:110] for l in lines[:n])

# 1. Four ways to write the same weights.
print("\n1. Writing the weights")
sd = model.state_dict()
attempts = [("torch.save(state_dict)", "sd.pt", lambda p: torch.save(sd, p)),
            ("torch.save(model) (pickles the class)", "model.pt", lambda p: torch.save(model, p)),
            ("safetensors save_file(state_dict)", "sf_file.safetensors", lambda p: save_file(sd, p)),
            ("safetensors save_model(model)", "sf_model.safetensors", lambda p: save_model(model, p))]
for lab, fn, f in attempts:
    p = os.path.join(d, fn)
    try:
        f(p); print(f"   {lab:<38} ok    {os.path.getsize(p) / 1e6:6.2f} MB")
    except Exception as e:
        print(f"   {lab:<38} FAILS {first_line(e)}")

ck = torch.load(os.path.join(d, "resume.pt"), weights_only=False)
n_opt = sum(v.numel() for st_ in ck["opt"]["state"].values() for v in st_.values() if torch.is_tensor(v) and v.dim() > 0)
print(f"   resume checkpoint (weights + AdamW moments + step + RNG) {os.path.getsize(os.path.join(d, 'resume.pt')) / 1e6:6.2f} MB:"
      f" {model.n_params():,} weights, {n_opt:,} optimizer values")

# 2. Reading them back.
print("\n2. Reading them back")
for lab, f in [("torch.load(state_dict file)", lambda: torch.load(os.path.join(d, "sd.pt"))),
               ("torch.load(pickled model)", lambda: torch.load(os.path.join(d, "model.pt"))),
               ("torch.load(pickled model, weights_only=False)", lambda: torch.load(os.path.join(d, "model.pt"), weights_only=False)),
               ("safetensors load_file", lambda: load_file(os.path.join(d, "sf_model.safetensors")))]:
    try:
        t = time.perf_counter(); obj = f()
        print(f"   {lab:<46} ok    {type(obj).__name__}, {1000 * (time.perf_counter() - t):.0f} ms")
    except Exception as e:
        print(f"   {lab:<46} FAILS {first_line(e)}")
st = load_file(os.path.join(d, "sf_model.safetensors"))
print(f"   keys in sf_model: {len(st)} (state_dict has {len(sd)}; missing: {sorted(set(sd) - set(st))})")

# 3. strict=False: the load that reports success and loads nothing.
print("\n3. A checkpoint saved from a wrapped model ('module.' prefix, as DistributedDataParallel writes)")
wrapped = {"module." + k: v for k, v in sd.items()}
fresh = GPT(cfg).eval()
res = fresh.load_state_dict(wrapped, strict=False)
print(f"   strict=False: no exception | missing {len(res.missing_keys)} keys | unexpected {len(res.unexpected_keys)} keys"
      f" | val loss {evaluate(fresh, va, 256):.4f}")
try:
    GPT(cfg).load_state_dict(wrapped)
except Exception as e:
    print(f"   strict=True : {first_line(e, 2)}")
fixed = GPT(cfg).eval(); fixed.load_state_dict({k.removeprefix("module."): v for k, v in wrapped.items()})
print(f"   prefix stripped, strict=True: val loss {evaluate(fixed, va, 256):.4f}")

# 4. Publish: export kgpt to the Hugging Face Llama layout, reload with the library, compare.
from transformers import LlamaConfig, LlamaForCausalLM, AutoModelForCausalLM, PreTrainedTokenizerFast

def to_llama(m):
    """kgpt -> LlamaForCausalLM. The reverse of from_llama (Listing 4.10's direction, inverted)."""
    c = m.c
    hc = LlamaConfig(vocab_size=c.vocab, hidden_size=c.d, intermediate_size=c.d_ff, num_hidden_layers=c.n_layers,
                     num_attention_heads=c.n_heads, num_key_value_heads=c.n_kv or c.n_heads, head_dim=c.hd,
                     max_position_embeddings=c.ctx, rms_norm_eps=c.eps, tie_word_embeddings=c.tie,
                     rope_parameters={"rope_type": "default", "rope_theta": c.rope_theta},
                     attention_bias=False, mlp_bias=False, hidden_act="silu",
                     bos_token_id=None, eos_token_id=tok.token_to_id("<|endoftext|>"))
    out = {"model.embed_tokens.weight": m.tok.weight, "model.norm.weight": m.norm.weight}
    for i, b in enumerate(m.blocks):
        p = f"model.layers.{i}."
        for n in "qkvo":
            out[p + f"self_attn.{n}_proj.weight"] = getattr(b.attn, n).weight
        out[p + "mlp.gate_proj.weight"], out[p + "mlp.up_proj.weight"] = b.ffn.gate.weight, b.ffn.up.weight
        out[p + "mlp.down_proj.weight"] = b.ffn.down.weight
        out[p + "input_layernorm.weight"], out[p + "post_attention_layernorm.weight"] = b.n1.weight, b.n2.weight
    hf = LlamaForCausalLM(hc)
    missing, unexpected = hf.load_state_dict({k: v.detach().clone() for k, v in out.items()}, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)   # lm_head is tied
    hf.tie_weights()
    return hf.eval()

exp = os.path.join(d, "kestrel-tiny")
hf = to_llama(model)
hf.save_pretrained(exp)
PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>").save_pretrained(exp)
print("\n4. Exported to", os.path.basename(exp) + "/:", ", ".join(f"{f} ({os.path.getsize(os.path.join(exp, f)) / 1e6:.2f} MB)"
      if os.path.getsize(os.path.join(exp, f)) > 1e5 else f for f in sorted(os.listdir(exp))))
sh = os.path.join(d, "kestrel-tiny-sharded")
hf.save_pretrained(sh, max_shard_size="8MB")
idx = json.load(open(os.path.join(sh, "model.safetensors.index.json")))
print(f"   with max_shard_size='8MB': {', '.join(sorted(f for f in os.listdir(sh) if 'safetensors' in f))}")
print(f"   index maps {len(idx['weight_map'])} tensors to {len(set(idx['weight_map'].values()))} files; "
      f"reloaded sharded copy equal = {torch.equal(AutoModelForCausalLM.from_pretrained(sh).model.layers[3].mlp.down_proj.weight, hf.model.layers[3].mlp.down_proj.weight)}")
back = AutoModelForCausalLM.from_pretrained(exp, dtype=torch.float32).eval()
x = torch.from_numpy(va[:257].astype("int64"))[None]
with torch.no_grad():
    a, b = model(x), back(x).logits
print(f"   reloaded with AutoModelForCausalLM as {type(back).__name__}: max |logit diff| over 257 tokens {(a - b).abs().max().item():.2e}")
ours = generate(model, x[:, :32], max_new=30)
lib = back.generate(x[:, :32], max_new_tokens=30, do_sample=False, eos_token_id=None, pad_token_id=0)
print(f"   30 greedy tokens, our loop vs library generate: identical = {torch.equal(ours, lib)}")
print(f"   config.json says: model_type={json.load(open(os.path.join(exp, 'config.json')))['model_type']}, "
      f"tie_word_embeddings={back.config.tie_word_embeddings}, num_key_value_heads={back.config.num_key_value_heads}")

# 5. Precision of the stored file.
print("\n5. Storing in bfloat16")
bf = {k: v.to(torch.bfloat16) for k, v in sd.items()}
save_file({k: v.contiguous() for k, v in bf.items() if k != "head.weight"}, os.path.join(d, "bf16.safetensors"))
m16 = GPT(cfg).eval(); m16.load_state_dict({k: v.float() for k, v in bf.items()})
with torch.no_grad():
    lp32, lp16 = model(x).log_softmax(-1), m16(x).log_softmax(-1)
kl = (lp32.exp() * (lp32 - lp16)).sum(-1).mean().item()
print(f"   file {os.path.getsize(os.path.join(d, 'bf16.safetensors')) / 1e6:.2f} MB (float32 {os.path.getsize(os.path.join(d, 'sf_model.safetensors')) / 1e6:.2f} MB)"
      f" | val loss {evaluate(model, va, 256):.4f} -> {evaluate(m16, va, 256):.4f} | KL {kl:.2e} nats/token")

# 6. Integrity: a manifest of hashes, and what a truncated download looks like.
print("\n6. Integrity")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
w = os.path.join(exp, "model.safetensors")
print(f"   sha256(model.safetensors) = {sha(w)[:16]}...")
bad = os.path.join(d, "truncated.safetensors")
open(bad, "wb").write(open(w, "rb").read()[:-4096])
print(f"   truncated copy: sha256 {sha(bad)[:16]}... (differs: {sha(bad) != sha(w)})")
try:
    load_file(bad)
except Exception as e:
    print(f"   load_file(truncated): {first_line(e)}")
shutil.rmtree(d)
