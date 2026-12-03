"""MinHash near-duplicate detection from scratch: word 5-gram shingles, 112 hashes, 14 bands of 8."""
import re, zlib
import numpy as np
P = (1 << 31) - 1                                              # a Mersenne prime; keeps a*x + b inside 64 bits


def shingles(text, n=5):
    w = re.findall(r"\w+", text.lower())
    grams = {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}
    return np.array([zlib.crc32(g.encode()) & P for g in grams], dtype=np.uint64)


class MinHasher:
    def __init__(self, n_hash=112, bands=14, seed=0):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, P, n_hash, dtype=np.uint64)
        self.b = rng.integers(0, P, n_hash, dtype=np.uint64)
        self.bands, self.rows = bands, n_hash // bands

    def signature(self, text):
        x = shingles(text)
        return ((self.a[:, None] * x[None, :] + self.b[:, None]) % P).min(1)   # one minimum per hash function

    def candidate_pairs(self, sigs):
        """Documents that agree on all rows of at least one band become candidate pairs."""
        pairs = set()
        for band in range(self.bands):
            buckets = {}
            for i, s in enumerate(sigs):
                key = s[band * self.rows:(band + 1) * self.rows].tobytes()
                buckets.setdefault(key, []).append(i)
            for ids in buckets.values():
                pairs.update((ids[0], j) for j in ids[1:])
        return pairs


def clusters(n, pairs):
    """Union-find: A~C and B~C put A, B and C in one cluster even if A and B never matched."""
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, j in pairs:
        parent[find(i)] = find(j)
    return [find(i) for i in range(n)]


def jaccard(a, b):
    sa, sb = set(shingles(a).tolist()), set(shingles(b).tolist())
    return len(sa & sb) / max(1, len(sa | sb))
