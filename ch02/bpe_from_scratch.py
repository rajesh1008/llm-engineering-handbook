"""Byte-pair encoding from scratch on bytes: learn merges, encode, decode, and inspect what was learned."""
import sys, os, collections, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch02 bpe_from_scratch.py")

CORPUS = """Kestrel Insurance policy wording, section 4: water damage.
The insurer will pay for sudden and accidental escape of water from any fixed water installation.
The insurer will not pay for damage caused by gradual leaks, wear and tear, or failure to maintain the property.
Claims for water damage must be reported within thirty days of discovery.
Where the property is unoccupied for more than sixty consecutive days, cover for escape of water is suspended.
The policyholder must take reasonable steps to prevent further damage after discovering a leak.
""" * 20

def get_pairs(ids):
    return collections.Counter(zip(ids, ids[1:]))

def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    return out

def train_bpe(text, vocab_size):
    ids = list(text.encode("utf-8"))
    merges, vocab = {}, {i: bytes([i]) for i in range(256)}
    for new_id in range(256, vocab_size):
        pairs = get_pairs(ids)
        if not pairs: break
        pair = max(pairs, key=pairs.get)
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
    return merges, vocab

def encode(text, merges):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        pairs = get_pairs(ids)
        pair = min(pairs, key=lambda p: merges.get(p, float("inf")))   # earliest-learned merge first
        if pair not in merges: break
        ids = merge(ids, pair, merges[pair])
    return ids

def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")

t0 = time.time()
merges, vocab = train_bpe(CORPUS, 256 + 120)
print(f"trained 120 merges on {len(CORPUS.encode())} bytes in {time.time()-t0:.2f}s")
print("first 12 merges:", [vocab[i].decode('utf-8', 'replace') for i in range(256, 268)])
print("last 8 merges  :", [vocab[i].decode('utf-8', 'replace') for i in range(368, 376)])
for s in ["The insurer will pay for water damage.",
          "Escape of water while unoccupied is suspended.",
          "Hailstorm damage to a greenhouse roof.",
          "Dégât des eaux: déclaration sous 30 jours."]:
    ids = encode(s, merges)
    assert decode(ids, vocab) == s
    pieces = [vocab[i].decode('utf-8', 'replace') for i in ids]
    print(f"\n{s!r}\n  {len(s.encode())} bytes -> {len(ids)} tokens ({len(s.encode())/len(ids):.2f} bytes/token)\n  {pieces}")
