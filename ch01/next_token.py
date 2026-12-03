"""What a language model computes: a probability distribution over the next token.
Uses SmolLM2-135M (base model) on CPU."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

header("ch01 next_token.py")
torch.manual_seed(7)
name = "HuggingFaceTB/SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
print(f"model: {name}, parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M\n")

prompt = "The claim was rejected because the policy had"
ids = tok(prompt, return_tensors="pt").input_ids
with torch.no_grad():
    logits = model(ids).logits[0, -1]
probs = torch.softmax(logits, dim=-1)
top = torch.topk(probs, 8)
print(f"prompt: {prompt!r}")
print(f"prompt tokens: {[tok.decode([i]) for i in ids[0]]}")
print("top next tokens:")
for p, i in zip(top.values, top.indices):
    print(f"  {tok.decode([int(i)])!r:>14}  p={p.item():.4f}")
print(f"probability mass in top 8: {top.values.sum().item():.3f}")
entropy = -(probs * torch.log(probs + 1e-12)).sum().item()
print(f"entropy of the distribution: {entropy:.2f} nats\n")

def sequence_logprob(text):
    enc = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model(enc, labels=enc)
    n = enc.shape[1] - 1
    return -out.loss.item() * n, n

for s in ["The claim was rejected because the policy had lapsed.",
          "The claim was rejected because the policy had giraffes.",
          "Lapsed had policy the because rejected was claim the."]:
    lp, n = sequence_logprob(s)
    print(f"log p = {lp:8.2f} over {n:2d} tokens (per-token {lp/n:6.2f}, perplexity {math.exp(-lp/n):8.1f}) :: {s}")

print("\nsampling the same prompt at different temperatures:")
for t in [0.2, 0.8, 1.5]:
    torch.manual_seed(11)
    out = model.generate(ids, max_new_tokens=12, do_sample=True, temperature=t, top_k=0, top_p=1.0,
                         pad_token_id=tok.eos_token_id)
    print(f"  T={t}: {tok.decode(out[0, ids.shape[1]:])!r}")
