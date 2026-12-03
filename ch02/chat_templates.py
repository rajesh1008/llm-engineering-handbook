"""What a chat template turns a conversation into, for two model families, and what happens if you skip it."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch02 chat_templates.py")
from transformers import AutoTokenizer
msgs = [{"role": "system", "content": "You are Kestrel's claims assistant."},
        {"role": "user", "content": "Is flood damage covered?"}]
for name in ["HuggingFaceTB/SmolLM2-135M-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"]:
    tok = AutoTokenizer.from_pretrained(name)
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if hasattr(ids, "input_ids"): ids = ids["input_ids"]
    if hasattr(ids, "keys"): ids = ids["input_ids"]
    print(f"== {name}\n{text}")
    special = [t for t in tok.convert_ids_to_tokens(ids) if t in tok.all_special_tokens or t.startswith("<|")]
    print(f"[{len(ids)} tokens; special tokens used: {sorted(set(special))}]\n")
from transformers import AutoModelForCausalLM
import torch
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
def gen(text):
    ids = tok(text, return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=30, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
templated = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
raw = "You are Kestrel's claims assistant.\nIs flood damage covered?"
print("== greedy output WITH the template:\n" + repr(gen(templated)))
print("== greedy output WITHOUT the template (raw concatenation):\n" + repr(gen(raw)))
