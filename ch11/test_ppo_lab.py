import torch
import pytest
from ppo_lab import gae,surrogate,metrics,run,D

def t(x): return torch.tensor(x,dtype=D)
def test_positive_clip():
    assert surrogate(t([1.5]).log(),t([0]),t([2]),.2).item()==pytest.approx(2.4)
def test_negative_clip():
    assert surrogate(t([.5]).log(),t([0]),t([-2]),.2).item()==pytest.approx(-1.6)
def test_wrong_direction_not_clipped():
    assert surrogate(t([1.5]).log(),t([0]),t([-2]),.2).item()==pytest.approx(-3.)
def test_no_clip():
    assert surrogate(t([1.5]).log(),t([0]),t([2]),None).item()==pytest.approx(3.)
def test_terminal():
    assert torch.allclose(gae(t([0,2]),t([0,0]),t([0,99]),t([1,0]),t([1,0]),lam=1),t([2,2]))
def test_truncation_bootstrap_not_trace():
    assert torch.allclose(gae(t([1,100]),t([0,0]),t([3,0]),t([1,0]),t([0,0])),t([4,100]))
def test_exact_joint():
    m=metrics(torch.zeros((3,2),dtype=D)); assert m['unsupported']==.25 and m['utility']==pytest.approx(.2625)
def test_reproducible_and_finite():
    a=run(1,.2,rounds=2,batch=32); b=run(1,.2,rounds=2,batch=32); assert a==b; assert a['history'][-1]['old_new_kl']>=0
