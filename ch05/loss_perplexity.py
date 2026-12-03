"""Section 5.2: loss, perplexity, bits per byte, and the ways a perplexity number misleads."""
import sys, os, math, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from paths import KESTREL, wikitext
from env_header import header
header("ch05 loss_perplexity.py")
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.manual_seed(0)
torch.set_num_threads(8)
models = {n: (AutoTokenizer.from_pretrained(n), AutoModelForCausalLM.from_pretrained(n, dtype=torch.float32).eval())
          for n in ["gpt2", "HuggingFaceTB/SmolLM2-135M"]}


@torch.no_grad()
def nll_sum(model, ids, ctx, stride):
    """Total negative log-likelihood (nats) of ids[1:], scoring each token once, with up to ctx tokens of context.
    stride == ctx gives non-overlapping windows; a smaller stride gives every scored token more context."""
    total, n, scored_to = 0.0, 0, 1                      # the first token has no context and is never scored
    for start in range(0, ids.shape[0] - 1, stride):
        end = min(start + ctx, ids.shape[0])
        logits = model(ids[None, start:end]).logits[0, :-1]
        tgt = ids[start + 1:end]
        keep = torch.arange(start + 1, end) >= scored_to  # only tokens not already scored by an earlier window
        total += F.cross_entropy(logits[keep], tgt[keep], reduction="sum").item()
        n += int(keep.sum()); scored_to = end
        if end == ids.shape[0]:
            break
    return total, n


wiki = wikitext("validation")[:60000]
texts = {"Kestrel claims": KESTREL, "WikiText-103 val": wiki[:12000]}

# 1. The same text, two tokenizers: per-token numbers are not comparable, per-byte numbers are.
print("1. Per token versus per byte (non-overlapping 512-token windows)")
print(f"{'model':<12} | {'text':<17} | {'bytes':>6} | {'tokens':>6} | {'bytes/tok':>9} | {'loss/tok':>8} | {'ppl/tok':>7} | {'bits/byte':>9}")
for n, (tok, m) in models.items():
    for tn, t in texts.items():
        ids = tok(t, return_tensors="pt").input_ids[0]
        nb = len(t.encode("utf8"))
        tot, cnt = nll_sum(m, ids, 512, 512)
        print(f"{n.split('/')[-1]:<12} | {tn:<17} | {nb:>6} | {cnt + 1:>6} | {nb / (cnt + 1):9.2f} | {tot / cnt:8.3f} | "
              f"{math.exp(tot / cnt):7.2f} | {tot / math.log(2) / nb:9.3f}")

# 2. The same model and text, different evaluation protocols.
tok, m = models["HuggingFaceTB/SmolLM2-135M"]
ids = tok(wiki, return_tensors="pt").input_ids[0][:4097]
print(f"\n2. SmolLM2-135M on {ids.shape[0] - 1} WikiText tokens: context length and stride")
print(f"{'protocol':<34} | {'ppl':>6}")
for ctx, stride in [(32, 32), (128, 128), (512, 512), (2048, 2048), (2048, 512), (2048, 128)]:
    tot, cnt = nll_sum(m, ids, ctx, stride)
    lab = f"windows of {ctx}" + (" (no overlap)" if stride == ctx else f", stride {stride}")
    print(f"{lab:<34} | {math.exp(tot / cnt):6.2f}")

# 3. What perplexity rewards: likely text, not true or useful text.
def ppl(t):
    ids = tok(t, return_tensors="pt").input_ids[0]
    tot, cnt = nll_sum(m, ids, 2048, 2048)
    return math.exp(tot / cnt), cnt

para = KESTREL.split("\n\n")[1]
true_p = para
false_p = para.replace("five hundred pounds", "fifty thousand pounds").replace("excluded", "included")
words = para.split(); random.Random(0).shuffle(words); shuffled = " ".join(words)
g = m.generate(tok(para[:120], return_tensors="pt").input_ids, max_new_tokens=120, do_sample=False,
               pad_token_id=tok.eos_token_id)
greedy = tok.decode(g[0])
print("\n3. Perplexity of variations on one Kestrel paragraph")
print(f"{'text':<52} | {'tokens':>6} | {'ppl':>8}")
rows = [("the paragraph as written", true_p),
        ("two facts changed (excess and exclusion reversed)", false_p),
        ("its words shuffled", shuffled),
        ("first 120 chars + 120 greedy tokens from the model", greedy),
        ("the paragraph, then the paragraph again", para + "\n\n" + para)]
for lab, t in rows:
    p, c = ppl(t)
    print(f"{lab:<52} | {c:>6} | {p:8.2f}")
ids2 = tok(para + "\n\n" + para, return_tensors="pt").input_ids[0]
half = tok(para + "\n\n", return_tensors="pt").input_ids.shape[1]
with torch.no_grad():
    lt = F.cross_entropy(m(ids2[None]).logits[0, :-1], ids2[1:], reduction="none")
print(f"   first copy ppl {math.exp(lt[:half - 1].mean().item()):.2f} | second copy ppl {math.exp(lt[half - 1:].mean().item()):.2f}")
