"""Section 9.3 context engineering, from first principles (CPU, no model needed):
BM25 scoring, Maximal Marginal Relevance, budgeted packing (greedy by score, greedy by density, exact 0/1 knapsack),
ordering policies, and a window budget. Every function is pure Python so that it can be unit tested."""
import math, re
from collections import Counter

WORD = re.compile(r"[a-z0-9]+")

def words(text):
    """Lower-cased alphanumeric terms. 'KC-48213' becomes ['kc', '48213']."""
    return WORD.findall(text.lower())

# ---------------------------------------------------------------- BM25 (Robertson and Zaragoza, 2009)
class BM25:
    """Okapi BM25. score(q, d) = sum over query terms t of idf(t) * f(t,d)(k1+1) / (f(t,d) + k1(1 - b + b|d|/avgdl)).
    idf="lucene":  log(1 + (N - n + 0.5)/(n + 0.5)), always positive (Lucene / Elasticsearch default).
    idf="atire_eps": log((N - n + 0.5)/(n + 0.5)) with negative values floored at epsilon * mean idf,
                     the variant implemented by the rank_bm25 package's BM25Okapi (used here as a cross-check)."""
    def __init__(self, docs, k1=1.5, b=0.75, idf="lucene", epsilon=0.25):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.N = len(docs); self.avgdl = sum(self.len) / max(self.N, 1)
        df = Counter(t for c in self.tf for t in c)
        if idf == "lucene":
            self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        elif idf == "atire_eps":
            raw = {t: math.log(self.N - n + 0.5) - math.log(n + 0.5) for t, n in df.items()}
            floor = epsilon * sum(raw.values()) / len(raw)
            self.idf = {t: (v if v >= 0 else floor) for t, v in raw.items()}
        else:
            raise ValueError(idf)

    def scores(self, query):
        out = []
        for tf, L in zip(self.tf, self.len):
            s = 0.0
            for t in query:
                f = tf.get(t, 0)
                if f:
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avgdl))
            out.append(s)
        return out

# ---------------------------------------------------------------- diversity
def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0

def mmr(rel, sim, lam=0.5, k=None):
    """Maximal Marginal Relevance (Carbonell and Goldstein, 1998). rel: relevance per item; sim(i, j): similarity.
    Repeatedly pick argmax_i lam*rel_i - (1-lam)*max_{j selected} sim(i, j). Returns indices in pick order. O(k n)."""
    n = len(rel); k = n if k is None else min(k, n)
    top = max(rel) if rel and max(rel) > 0 else 1.0
    r = [x / top for x in rel]                      # put relevance on the same 0-1 scale as the similarity
    chosen, best_sim = [], [0.0] * n
    left = set(range(n))
    while left and len(chosen) < k:
        i = max(left, key=lambda i: (lam * r[i] - (1 - lam) * best_sim[i], -i))
        chosen.append(i); left.discard(i)
        for j in left:
            best_sim[j] = max(best_sim[j], sim(i, j))
    return chosen

# ---------------------------------------------------------------- packing under a token budget
def pack_greedy(order, cost, budget):
    """Walk items in the given priority order and keep each one that still fits. Returns kept indices."""
    kept, used = [], 0
    for i in order:
        if used + cost[i] <= budget:
            kept.append(i); used += cost[i]
    return kept

def pack_by_score(value, cost, budget):
    return pack_greedy(sorted(range(len(value)), key=lambda i: (-value[i], i)), cost, budget)

def pack_by_density(value, cost, budget):
    """Greedy by value per token, then compare with the best single item that fits (the classic 1/2-approximation
    for 0/1 knapsack)."""
    kept = pack_greedy(sorted(range(len(value)), key=lambda i: (-value[i] / max(cost[i], 1), i)), cost, budget)
    fits = [i for i in range(len(value)) if cost[i] <= budget]
    if fits:
        best = max(fits, key=lambda i: value[i])
        if value[best] > sum(value[i] for i in kept):
            return [best]
    return kept

def pack_exact(value, cost, budget):
    """Exact 0/1 knapsack by dynamic programming over integer token costs: O(n * budget) time and memory."""
    n = len(value)
    best = [[0.0] * (budget + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        v, c = value[i - 1], cost[i - 1]
        row, prev = best[i], best[i - 1]
        for b in range(budget + 1):
            row[b] = prev[b]
            if c <= b and prev[b - c] + v > row[b]:
                row[b] = prev[b - c] + v
    kept, b = [], budget
    for i in range(n, 0, -1):
        if best[i][b] != best[i - 1][b]:
            kept.append(i - 1); b -= cost[i - 1]
    return sorted(kept)

# ---------------------------------------------------------------- ordering
def arrange(kept, value, mode):
    """Order kept items for the prompt. 'desc': most relevant first. 'asc': most relevant last, i.e. nearest the
    question at the end of the prompt. 'edges': most relevant items alternate between the two ends, least relevant
    in the middle (a response to the lost-in-the-middle effect, Liu et al., 2023)."""
    by = sorted(kept, key=lambda i: (-value[i], i))
    if mode == "desc": return by
    if mode == "asc": return by[::-1]
    if mode == "edges":
        front, back = [], []
        for r, i in enumerate(by):
            (back if r % 2 == 0 else front).append(i)
        return front + back[::-1]
    raise ValueError(mode)

# ---------------------------------------------------------------- the window budget
def window_budget(window, reserve_output, **fixed):
    """Tokens left for retrieved context after the fixed parts of the prompt and the output reservation.
    window >= system + tools + history + query + retrieved + output. Raises if the fixed parts alone overflow."""
    left = window - reserve_output - sum(fixed.values())
    if left < 0:
        raise ValueError(f"fixed parts need {sum(fixed.values()) + reserve_output} tokens, window is {window}")
    return left

# ---------------------------------------------------------------- production-shaped assembly (Section 9.3 listing)
def assemble(question, candidates, count, window=8192, reserve=256, fixed_tokens=900, user_acl=None, lam=0.5):
    """candidates: dicts with 'text' and 'acl' (a set of groups). count(text) -> tokens with the serving tokenizer.
    Filter by permission first, score with rank_bm25's BM25Okapi, diversify with MMR, pack into the budget, put
    the most relevant item last. Returns (kept items, log dict)."""
    from rank_bm25 import BM25Okapi
    pool = [d for d in candidates if user_acl is None or (d.get("acl", set()) & user_acl)]       # 1. filter first
    if not pool:
        return [], {"budget": window_budget(window, reserve, fixed=fixed_tokens), "used": 0, "dropped": 0, "filtered": len(candidates)}
    w = [words(d["text"]) for d in pool]
    rel = [float(x) for x in BM25Okapi(w).get_scores(words(question))]                            # 2. score
    order = mmr(rel, lambda i, j: jaccard(w[i], w[j]), lam=lam)                                   # 3. diversify
    budget = window_budget(window, reserve, fixed=fixed_tokens)
    cost = [count(d["text"]) + 1 for d in pool]
    kept = arrange(pack_greedy(order, cost, budget), rel, "asc")                                  # 4. pack, 5. order
    return [pool[i] for i in kept], {"budget": budget, "used": sum(cost[i] for i in kept),
                                     "dropped": len(pool) - len(kept), "filtered": len(candidates) - len(pool)}
