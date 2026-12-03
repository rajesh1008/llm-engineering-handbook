"""Section 5.1: next-token prediction. One forward pass, every position a training example."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from paths import KESTREL
from env_header import header
header("ch05 next_token.py")
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from kgpt import GPT, from_llama, llama_config
torch.manual_seed(0)
torch.set_num_threads(8)
name = "HuggingFaceTB/SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(name)
model = from_llama(AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)).eval()

# 1. Inputs and targets are the same sequence, offset by one.
sent = "The policy covered escape of water from a fixed installation, subject to an excess of five hundred pounds."
ids = tok(sent, return_tensors="pt").input_ids
x, y = ids[:, :-1], ids[:, 1:]
with torch.no_grad():
    logits = model(x)                                     # (1, T-1, vocab): one distribution per position
logp = logits.log_softmax(-1)
per_tok = -logp[0].gather(1, y[0, :, None])[:, 0]        # -log p(actual next token)
print(f"{ids.shape[1]} tokens -> {x.shape[1]} training examples from one forward pass")
print(f"{'pos':>3} | {'context ends':<14} | {'target':<14} | {'p(target)':>9} | {'loss':>6} | model's top guess")
for t in range(x.shape[1]):
    top = logits[0, t].argmax().item()
    print(f"{t:>3} | {tok.decode(x[0, t])!r:<14} | {tok.decode(y[0, t])!r:<14} | {per_tok[t].neg().exp().item():9.4f} | "
          f"{per_tok[t].item():6.3f} | {tok.decode(top)!r}")
ce = F.cross_entropy(logits[0], y[0]).item()
print(f"mean of the loss column: {per_tok.mean().item():.4f} | F.cross_entropy: {ce:.4f} | perplexity: {math.exp(ce):.2f}")

# 2. What the numbers mean at the extremes.
V = model.c.vocab
print(f"\nvocabulary {V:,}: a uniform guess scores ln(V) = {math.log(V):.3f} nats per token (perplexity {V:,})")
torch.manual_seed(0)
fresh = GPT(llama_config(AutoModelForCausalLM.from_pretrained(name).config)).eval()
with torch.no_grad():
    print(f"the same architecture, freshly initialised: {F.cross_entropy(fresh(x)[0], y[0]).item():.3f} nats per token")

# 3. The gradient of the loss with respect to the logits is softmax minus one-hot.
z = logits[0, 5].clone().requires_grad_(True)
F.cross_entropy(z[None], y[0, 5:6]).backward()
by_hand = z.detach().softmax(-1); by_hand[y[0, 5]] -= 1
print(f"\nposition 5: max |autograd - (softmax - onehot)| = {(z.grad - by_hand).abs().max().item():.2e}")
print(f"  push on the target logit: {z.grad[y[0, 5]].item():+.4f} | largest push on any other logit: {z.grad.clone().scatter_(0, y[0, 5:6], 0).max().item():+.4f}")

# 4. Where the loss goes in a longer text: word starts versus word continuations.
ids = tok(KESTREL, return_tensors="pt").input_ids[:, :512]
with torch.no_grad():
    lt = F.cross_entropy(model(ids[:, :-1])[0], ids[0, 1:], reduction="none")
pieces = tok.convert_ids_to_tokens(ids[0, 1:].tolist())
starts = torch.tensor([p.startswith("Ġ") or p.startswith("Ċ") for p in pieces])
digits = torch.tensor([any(ch.isdigit() for ch in p) for p in pieces])
print(f"\n{ids.shape[1]} tokens of Kestrel claims text, mean loss {lt.mean().item():.3f} nats per token")
for label, m in [("tokens that start a word", starts), ("tokens that continue a word", ~starts), ("tokens with a digit", digits)]:
    if m.any():
        print(f"  {label:<28}: {int(m.sum()):>3} tokens | mean loss {lt[m].mean().item():.3f} | share of total loss {lt[m].sum().item() / lt.sum().item():5.1%}")
worst = lt.topk(8).indices.sort().values
print("  the eight most surprising tokens:", ", ".join(f"{tok.decode(ids[0, i + 1])!r} ({lt[i].item():.1f})" for i in worst))
