"""A counting language model: bigram probabilities from a tiny corpus.
Shows what 'predict the next word' meant before neural networks, and why it breaks."""
import sys, os, collections, math, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch01 bigram_counts.py")

corpus = """the claim was approved after review .
the claim was rejected because the policy had lapsed .
the policy had lapsed before the incident .
the underwriter approved the policy after review .
the claim was escalated to a senior handler .
the handler rejected the claim because the evidence was missing .
the policy was renewed after the premium was paid .""".split()

bigrams = collections.Counter(zip(corpus, corpus[1:]))
unigrams = collections.Counter(corpus[:-1])
vocab = sorted(set(corpus))
print(f"tokens: {len(corpus)}, vocabulary: {len(vocab)}, distinct bigrams: {len(bigrams)}")
print(f"possible bigrams: {len(vocab)**2}, observed share: {len(bigrams)/len(vocab)**2:.1%}\n")

def p_next(w):
    total = unigrams[w]
    return sorted(((b, c / total) for (a, b), c in bigrams.items() if a == w), key=lambda x: -x[1])

for w in ["claim", "policy", "was"]:
    print(f"P(next | {w!r}) = " + ", ".join(f"{b}:{p:.2f}" for b, p in p_next(w)))

def logprob(sentence, alpha=0.0):
    toks = sentence.split(); lp = 0.0
    for a, b in zip(toks, toks[1:]):
        num = bigrams[(a, b)] + alpha
        den = unigrams[a] + alpha * len(vocab)
        if num == 0:
            return float("-inf")
        lp += math.log(num / den)
    return lp

print()
for s in ["the claim was rejected because the policy had lapsed .",
          "the policy was rejected because the claim had lapsed .",
          "the claim was approved because the premium was paid ."]:
    print(f"unsmoothed {logprob(s):8.2f} | add-one {logprob(s, 1.0):8.2f} :: {s}")

random.seed(3)
print("\nsamples from the bigram model:")
for _ in range(3):
    w, out = "the", ["the"]
    while w != "." and len(out) < 15:
        nxt = p_next(w); r = random.random(); acc = 0
        for b, p in nxt:
            acc += p
            if r <= acc:
                w = b; break
        out.append(w)
    print("  " + " ".join(out))
