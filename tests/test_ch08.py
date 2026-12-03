"""Unit and numerical-correctness tests for the Chapter 8 modules. Run: pytest -q tests/test_ch08.py (CPU, no downloads)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ch08", "modules"))
import torch, torch.nn as nn
import claims_data as C
from lora import LoRALinear, apply_lora, count_trainable
from nf4 import nf4_levels, int4_levels, quantise, dequantise, double_quantise_scales, bits_per_param

PUBLISHED_NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                 -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
                 0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                 0.7229568362236023, 1.0]

def test_data_is_deterministic_and_disjoint():
    a = C.splits(); b = C.splits()
    assert [e["note"] for e in a[0]] == [e["note"] for e in b[0]]
    train_notes = {e["note"] for e in a[0]}
    assert not any(e["note"] in train_notes for e in a[1])
    assert all(e["family"] == "B" for e in a[2])

def test_labelling_rules():
    assert C.label("home", 500, False, True, False, 1000, False) == {"line": "home", "urgency": "urgent", "refer": False}
    assert C.label("motor", 500, False, False, False, 1000, False)["urgency"] == "fast_track"
    assert C.label("motor", 30000, False, False, False, 1000, False) == {"line": "motor", "urgency": "standard", "refer": True}
    assert C.label("travel", 5000, False, False, False, 10, False)["refer"] is True

def test_parse_and_score():
    e = C.splits()[1][0]
    good = C.target_text(e["target"])
    assert C.parse("noise " + good + " trailing") == e["target"]
    assert C.parse("{not json}") is None
    s = C.score([C.parse(good), None], [e, e])
    assert s["exact"] == 0.5 and s["valid"] == 0.5

def test_lora_zero_init_and_merge():
    torch.manual_seed(0)
    lin = nn.Linear(16, 12); ref = nn.Linear(16, 12); ref.load_state_dict(lin.state_dict())
    m = LoRALinear(lin, r=4, alpha=8); x = torch.randn(3, 16)
    assert torch.equal(m(x), ref(x))
    with torch.no_grad(): m.B.normal_()
    y = m(x); m.merge()
    assert torch.allclose(y, m(x), atol=1e-5)

def test_lora_gradient_matches_finite_difference():
    torch.manual_seed(0)
    m = LoRALinear(nn.Linear(8, 6), r=2, alpha=4).double()
    with torch.no_grad(): m.B.normal_()
    x = torch.randn(4, 8, dtype=torch.float64)
    (m(x) ** 2).sum().backward()
    eps = 1e-6
    with torch.no_grad():
        m.A[1, 3] += eps; up = (m(x) ** 2).sum().item(); m.A[1, 3] -= 2 * eps; dn = (m(x) ** 2).sum().item(); m.A[1, 3] += eps
    assert abs((up - dn) / (2 * eps) - m.A.grad[1, 3].item()) < 1e-6

def test_dora_starts_at_base_and_merges():
    torch.manual_seed(0)
    lin = nn.Linear(16, 12); ref = nn.Linear(16, 12); ref.load_state_dict(lin.state_dict())
    m = LoRALinear(lin, r=4, alpha=8, dora=True); x = torch.randn(3, 16)
    assert torch.allclose(m(x), ref(x), atol=1e-6)
    with torch.no_grad(): m.B.normal_(); m.m.mul_(1.1)
    y = m(x); m.merge()
    assert torch.allclose(y, m(x), atol=1e-5)

def test_apply_lora_freezes_base():
    net = nn.Sequential(); net.add_module("q_proj", nn.Linear(8, 8)); net.add_module("o_proj", nn.Linear(8, 8))
    apply_lora(net, targets=("q_proj",), r=2)
    t, a = count_trainable(net)
    assert t == 2 * (8 + 8) and a == t + 2 * (64 + 8)

def test_nf4_matches_bitsandbytes_table():
    assert torch.allclose(nf4_levels(), torch.tensor(PUBLISHED_NF4), atol=1e-6)

def test_nf4_beats_int4_on_gaussian_and_roundtrips():
    torch.manual_seed(0); w = torch.randn(256, 256)
    errs = {}
    for k, L in (("nf4", nf4_levels()), ("int4", int4_levels())):
        c, s, sh = quantise(w, L); errs[k] = (dequantise(c, s, sh, L) - w).norm() / w.norm()
        assert c.max() < 16
    assert errs["nf4"] < errs["int4"]
    c, s, sh = quantise(w, nf4_levels())
    assert torch.allclose(double_quantise_scales(s), s, rtol=0.02)

def test_bits_per_param():
    assert bits_per_param(64) == 4.5
    assert abs(bits_per_param(64, double=True) - 4.127) < 1e-3

def test_multi_adapter_gather_equals_merge():
    torch.manual_seed(0)
    W = torch.randn(8, 6); A = torch.randn(5, 2, 6); B = torch.randn(5, 8, 2); x = torch.randn(7, 6); ids = torch.randint(0, 5, (7,))
    merged = torch.stack([x[i] @ (W + B[a] @ A[a]).T for i, a in enumerate(ids.tolist())])
    gathered = x @ W.T + torch.bmm(B[ids], torch.bmm(A[ids], x.unsqueeze(-1))).squeeze(-1)
    assert torch.allclose(merged, gathered, atol=1e-5)
