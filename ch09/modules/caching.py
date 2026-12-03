"""Section 9.4: long-context cost and prompt (prefix) caching, from first principles. Pure Python; no model needed.

kv_bytes        KV-cache memory for a context of n tokens (the formula of Section 9.4)
prefill_flops   approximate forward FLOPs of a prefill: linear (weights) plus quadratic (attention) terms
break_even      minimum number of requests sharing a cached prefix (within the TTL) for caching to save money
block_hashes    vLLM-style chained block hashes for automatic prefix caching (sha256 over parent hash + block tokens)
cached_blocks   how many leading full blocks of a new request hit a cache populated by earlier requests
"""
import hashlib, json


def kv_bytes(n_tokens, n_layers, n_kv_heads, head_dim, bytes_per_value=2, batch=1):
    """Keys and values (factor 2) for every layer, KV head and position."""
    for v in (n_tokens, n_layers, n_kv_heads, head_dim, bytes_per_value, batch):
        if v < 0:
            raise ValueError("arguments must be non-negative")
    return 2 * n_layers * n_kv_heads * head_dim * bytes_per_value * n_tokens * batch


def prefill_flops(n_tokens, n_params_nonembed, n_layers, d_model):
    """~2*N*n for the weight matmuls plus ~2*L*n^2*d for QK^T and AV with a causal mask
    (4*L*n^2*d without the mask, halved because only the lower triangle is needed)."""
    return 2 * n_params_nonembed * n_tokens + 2 * n_layers * n_tokens ** 2 * d_model


def break_even(write_mult, read_mult):
    """Requests k sharing one cached prefix cost (1+w) + (k-1)*r prefix-units with caching, k without.
    Caching saves money iff (k-1)(1-r) > w, i.e. k > 1 + w/(1-r). Returns that threshold."""
    w, r = write_mult - 1.0, read_mult
    if not 0 <= r < 1 or w < 0:
        raise ValueError("need write_mult >= 1 and 0 <= read_mult < 1")
    return 1.0 + w / (1.0 - r)


def caching_cost(k, write_mult, read_mult):
    """Relative prefix cost of k requests within one TTL window, with and without caching."""
    if k <= 0:
        return 0.0, 0.0
    return float(k), write_mult + (k - 1) * read_mult


def block_hashes(tokens, block=16, extra=None):
    """Chained hash per full block: h_i = sha256(h_{i-1} || tokens of block i || extra).
    `extra` carries anything that must also match (adapter id, tenant cache salt, image hashes)."""
    out, parent = [], b""
    for i in range(len(tokens) // block):
        payload = json.dumps([parent.hex(), list(tokens[i * block:(i + 1) * block]), extra]).encode()
        parent = hashlib.sha256(payload).digest()
        out.append(parent.hex())
    return out


def cached_blocks(tokens, cache, block=16, extra=None):
    """Number of leading full blocks of `tokens` found in `cache` (a set of block hashes)."""
    n = 0
    for h in block_hashes(tokens, block, extra):
        if h not in cache:
            break
        n += 1
    return n


def expected_cost(rate, ttl, write_mult, read_mult):
    """Relative prefix cost per request when requests sharing a prefix arrive as a Poisson process of `rate`
    per unit time and the cache entry lives `ttl` after its last use (refresh on hit). A request is a write
    iff the gap since the previous request exceeds ttl, which has probability exp(-rate*ttl)."""
    import math
    if rate < 0 or ttl < 0:
        raise ValueError("rate and ttl must be non-negative")
    miss = math.exp(-rate * ttl)
    return miss * write_mult + (1 - miss) * read_mult
