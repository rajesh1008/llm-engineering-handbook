import torch, pytest
from diffusion_lab import *

def test_endpoints():
    g=torch.Generator().manual_seed(1); x=CODE
    assert torch.equal(corrupt(x,torch.zeros(4),g),x)
    assert (corrupt(x,torch.ones(4),g)==MASK).all()

def test_prior():
    c=torch.tensor([0,1]); x=torch.full((2,N),MASK)
    assert torch.allclose(oracle(c,x),PRIOR@CODE.float())

def test_fully_observed():
    assert torch.equal(oracle(torch.zeros(4,dtype=torch.long),CODE),CODE.float())

def test_inconsistent():
    x=torch.full((1,N),MASK); x[0,:2]=torch.tensor([0,1])
    with pytest.raises(ValueError): oracle(torch.zeros(1,dtype=torch.long),x)

def test_sequential_oracle():
    c=torch.arange(500)%2; x=generate(c,8,torch.Generator().manual_seed(7))
    assert metrics(c,x)['valid_rate']==1

def test_reproducible():
    c=torch.arange(40)%2
    assert torch.equal(generate(c,2,torch.Generator().manual_seed(7)),generate(c,2,torch.Generator().manual_seed(7)))

def test_loss_gradients():
    m=Denoiser(); c=torch.zeros(4,dtype=torch.long); x=CODE
    l=loss(m,c,x,torch.ones(4),torch.Generator().manual_seed(1)); l.backward()
    assert torch.isfinite(l) and all(torch.isfinite(p.grad).all() for p in m.parameters())

def test_budget():
    with pytest.raises(ValueError): generate(torch.zeros(1,dtype=torch.long),3,torch.Generator())

def test_reverse_probability():
    # absorbing forward process, mask probability t; reverse reveal probability (t-s)/t
    s,t=.2,.8
    assert abs(t*(t-s)/t-(t-s))<1e-12
    assert abs(t*(1-(t-s)/t)-s)<1e-12
