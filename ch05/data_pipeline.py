"""Section 5.3: a pretraining data pipeline on 2,000 WikiText-103 articles plus injected junk and duplicates."""
import sys, os, random, time, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from paths import wikitext, articles, KESTREL
from env_header import header
header("ch05 data_pipeline.py")
import numpy as np
from corpus import failed_rules, exact_key, train_tokenizer, pack, RULES
from minhash import MinHasher, clusters, jaccard
rng = random.Random(0)

real = [a for a in articles(wikitext("train", 0)[:40_000_000]) if len(a.split()) >= 30][:2000]

# Synthetic web junk, generated here so we know the ground truth for every document.
def keyword_spam():
    kw = ["cheap", "car", "insurance", "quote", "best", "online", "compare", "deal", "uk", "free"]
    return "\n".join(" ".join(rng.choice(kw) for _ in range(12)) for _ in range(rng.randint(8, 20)))
def nav_page():
    menu = "Home | About us | Products | Contact | Login | Cookie policy"
    return "\n".join([menu] * rng.randint(5, 15) + ["Copyright 2024 All rights reserved"])
def table_dump():
    return "\n".join(" | ".join(str(rng.randint(0, 9999)) for _ in range(6)) for _ in range(rng.randint(20, 60)))
def stub():
    return " ".join(rng.choice(real[0].split()) for _ in range(rng.randint(10, 40)))
def edit(doc, frac):
    """Replace a fraction of words (keeping the line structure) and wrap the page in site furniture."""
    lines = [l.split(" ") for l in doc.split("\n")]
    slots = [(a, b) for a, l in enumerate(lines) for b, w in enumerate(l) if w]
    for a, b in rng.sample(slots, int(frac * len(slots))):
        lines[a][b] = rng.choice(["the", "a", "of", "new", "said", "local"])
    return "Posted by admin\n" + "\n".join(" ".join(l) for l in lines) + "\nShare this: Facebook Twitter Email"

docs, kind, group = [], [], []
def add(d, k, g=None): docs.append(d); kind.append(k); group.append(g)
for g, d in enumerate(real): add(d, "article", g)
for _ in range(60): add(keyword_spam(), "junk")
for _ in range(60): add(nav_page(), "junk")
for _ in range(60): add(table_dump(), "junk")
for _ in range(60): add(stub(), "junk")
pick = rng.sample(range(len(real)), 500)                 # 500 different articles get one copy each
for g in pick[:150]: add(real[g], "exact copy", g)
for g in pick[150:300]: add(edit(real[g], 0.03), "near copy (3% edited)", g)
for g in pick[300:400]: add(edit(real[g], 0.10), "near copy (10% edited)", g)
for g in pick[400:]: add(edit(real[g], 0.25), "near copy (25% edited)", g)
order = list(range(len(docs))); rng.shuffle(order)       # a crawl arrives in no particular order
docs, kind, group = [docs[i] for i in order], [kind[i] for i in order], [group[i] for i in order]
seen_g = {}                                              # keep the scenario simple: an original arrives before its copy
for i, g in enumerate(group):
    if g is None:
        continue
    if g in seen_g:
        j = seen_g[g]
        if kind[i] == "article":                         # the copy came first: swap the two positions
            docs[i], docs[j], kind[i], kind[j] = docs[j], docs[i], kind[j], kind[i]
    else:
        seen_g[g] = i
kinds = ["article", "junk", "exact copy", "near copy (3% edited)", "near copy (10% edited)", "near copy (25% edited)"]
count = lambda idx: {k: sum(kind[i] == k for i in idx) for k in kinds}
print(f"input: {len(docs):,} documents, {sum(len(d.encode()) for d in docs) / 1e6:.1f} MB")
print("   ", ", ".join(f"{k}: {v}" for k, v in count(range(len(docs))).items()))

# Stage 1: quality rules. First with thresholds copied from web-text practice, then calibrated on this source.
from corpus import stats
st = [stats(d) for d in docs]
print("\nthe 'alphabetic words' statistic, percentiles by kind (5th / 50th / 95th):")
for k in ["article", "junk"]:
    v = sorted(st[i]["alpha"] for i in range(len(docs)) if kind[i] == k)
    print(f"    {k:<8}: {v[len(v) // 20]:.2f} / {v[len(v) // 2]:.2f} / {v[len(v) * 19 // 20]:.2f}")
fails0 = [failed_rules(d) for d in docs]
print(f"with the 80% threshold, real articles removed: {sum(bool(fails0[i]) for i in range(len(docs)) if kind[i] == 'article')} of 2000")
RULES["80% of words alphabetic"] = lambda s: s["alpha"] >= 0.6      # WikiText splits punctuation into separate 'words'
fails = [failed_rules(d) for d in docs]
keep = [i for i in range(len(docs)) if not fails[i]]
drop = [i for i in range(len(docs)) if fails[i]]
print("\nstage 1, quality rules: removed", len(drop), "|", ", ".join(f"{k}: {v}" for k, v in count(drop).items() if v))
for r in RULES:
    print(f"    {r.replace('80%', '60%'):<28} fails {sum(r in f for f in fails):>4} documents ({sum(r in fails[i] for i in range(len(docs)) if kind[i] == 'article'):>2} of them real articles)")
lost = [i for i in drop if kind[i] == "article"]
for i in lost[:2]:
    print(f"    a real article removed by {fails[i]}: {docs[i][:70]!r}")

# Stage 2: exact duplicates after normalisation.
seen, after2, drop2 = set(), [], []
for i in keep:
    k = exact_key(docs[i])
    (drop2 if k in seen else after2).append(i); seen.add(k)
print("\nstage 2, exact dedup: removed", len(drop2), "|", ", ".join(f"{k}: {v}" for k, v in count(drop2).items() if v))

# Stage 3: MinHash near-duplicates, keep one document per cluster.
t0 = time.perf_counter()
mh = MinHasher(112, 14)
sigs = [mh.signature(docs[i]) for i in after2]
pairs = mh.candidate_pairs(sigs)
roots = clusters(len(after2), pairs)
first, drop3, after3 = {}, [], []
for j, i in enumerate(after2):
    (drop3 if roots[j] in first else after3).append(i); first.setdefault(roots[j], i)
print(f"\nstage 3, MinHash (5-grams, 112 hashes, 14 bands of 8): {len(pairs)} candidate pairs, "
      f"{time.perf_counter() - t0:.1f} s, removed {len(drop3)}")
c3 = count(drop3)
for k in kinds[3:]:
    print(f"    {k:<24}: {c3[k]:>3} of {count(after2)[k]:>3} caught")
print(f"    real articles removed: {c3['article']}")
print("\n    Jaccard similarity s of 5-gram sets | P(pair becomes a candidate) = 1-(1-s^8)^14")
for s in [0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9]:
    print(f"    {s:35.2f} | {1 - (1 - s ** 8) ** 14:.3f}")
for f in [0.03, 0.10, 0.25]:
    j = sorted(jaccard(edit(d, f), d) for d in rng.sample(real, 31))
    print(f"    replacing {int(f * 100):>2}% of words gives Jaccard {j[15]:.2f} (median of 31 articles, range {j[0]:.2f}-{j[-1]:.2f})")

clean = [docs[i] for i in after3]
print(f"\nkept {len(clean):,} documents | by kind:", ", ".join(f"{k}: {v}" for k, v in count(after3).items() if v))

# Stage 4: tokenizer and packing.
t0 = time.perf_counter()
tok = train_tokenizer(clean, 8192)
ids = pack(clean, tok)
nbytes = sum(len(d.encode()) for d in clean) + len(clean)
print(f"\nstage 4, BPE tokenizer (vocab 8,192) trained and corpus packed in {time.perf_counter() - t0:.1f} s")
print(f"    {len(ids):,} tokens, {nbytes / len(ids):.2f} bytes per token, {ids.nbytes / 1e6:.1f} MB as uint16")
k_ids = tok.encode(KESTREL).ids
print(f"    Kestrel claims text: {len(KESTREL.encode()) / len(k_ids):.2f} bytes per token (out of domain)")
T = 256
starts = np.arange(0, len(ids) - T, T)
eot = tok.token_to_id("<|endoftext|>")
cross = sum(bool((ids[s:s + T] == eot).any()) for s in starts)
print(f"    {len(starts):,} training windows of {T} tokens; {cross:,} ({cross / len(starts):.1%}) span a document boundary")
print(f"    start of the packed array, decoded: {tok.decode(ids[:60].tolist())[:72]!r}")

# Stage 5: a mixture and what it implies in epochs.
print("\nstage 5, a mixture for a 2B-token run (illustrative source sizes)")
sources = [("web text, filtered", 3.0e9, 0.70), ("encyclopaedia", 0.15e9, 0.15),
           ("insurance wordings and guides", 0.02e9, 0.10), ("code", 0.5e9, 0.05)]
budget = 2e9
print(f"    {'source':<30} | {'tokens held':>11} | {'weight':>6} | {'tokens drawn':>12} | {'epochs':>6}")
for n, have, w in sources:
    print(f"    {n:<30} | {have / 1e9:10.2f}B | {w:6.0%} | {w * budget / 1e9:11.2f}B | {w * budget / have:6.2f}")
