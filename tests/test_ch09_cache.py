"""Tests for Section 9.4 (prefix caching and long-context cost). Fast: no download, tiny random model."""
import os, sys, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ch09", "modules"))
import caching as K
import pytest


def test_kv_bytes_formula():
    # 8B-class GQA model: 32 layers, 8 KV heads of 128, bf16, 32k tokens = 4 GiB
    assert K.kv_bytes(32768, 32, 8, 128, 2) == 4 * 2**30
    assert K.kv_bytes(0, 32, 8, 128) == 0
    with pytest.raises(ValueError):
        K.kv_bytes(-1, 1, 1, 1)


def test_break_even_and_costs():
    assert K.break_even(1.25, 0.1) == pytest.approx(1 + 0.25 / 0.9)
    assert K.break_even(1.0, 0.5) == 1.0          # free writes: any reuse helps
    for k in range(1, 20):
        no, yes = K.caching_cost(k, 1.25, 0.1)
        assert (yes < no) == (k > K.break_even(1.25, 0.1))
    with pytest.raises(ValueError):
        K.break_even(1.25, 1.0)


def test_prefill_flops_quadratic_term():
    f = lambda n: K.prefill_flops(n, 0, 1, 1)
    assert f(2048) == 4 * f(1024)


def test_block_hash_chain_invalidates_suffix_and_salt_isolates():
    a = list(range(64)); b = list(a); b[20] = 999      # change one token in block 2
    cache = set(K.block_hashes(a, 16))
    assert K.cached_blocks(a, cache, 16) == 4
    assert K.cached_blocks(b, cache, 16) == 1          # blocks 2-4 all miss, though blocks 3-4 have equal tokens
    assert K.cached_blocks(a, set(K.block_hashes(a, 16, extra="tenant-A")), 16, extra="tenant-B") == 0
    assert len(K.block_hashes(list(range(31)), 16)) == 1   # only full blocks are hashed


def test_cached_prefix_gives_same_logits_as_full_prefill():
    torch = pytest.importorskip("torch"); tr = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = tr.LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    m = tr.LlamaForCausalLM(cfg).eval()
    x = torch.randint(0, 97, (1, 40)); p = 30
    with torch.no_grad():
        ref = m(x).logits[0, -1]
        cache = m(x[:, :p], use_cache=True).past_key_values
        got = m(x[:, p:], past_key_values=copy.deepcopy(cache), use_cache=True).logits[0, -1]
    assert torch.allclose(ref, got, atol=1e-5)


def test_expected_cost_limits():
    assert K.expected_cost(0.0, 5, 1.25, 0.1) == pytest.approx(1.25)       # never reused: pay the write premium
    assert K.expected_cost(1e6, 5, 1.25, 0.1) == pytest.approx(0.1)        # always hot: pay the read rate
    import math
    assert K.expected_cost(0.2, 5, 1.25, 0.1) == pytest.approx(math.exp(-1) * 1.25 + (1 - math.exp(-1)) * 0.1)
