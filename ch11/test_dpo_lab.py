import math
import pytest
import torch
from dpo_lab import dpo_loss,response_logps,run

def test_reference_equality():
    p=torch.tensor([-1.,-2.]); q=torch.tensor([-3.,-4.]); assert dpo_loss(p,q,p,q,.1).item()==pytest.approx(math.log(2))
def test_swap():
    a,b,c,d=map(torch.tensor,(-1.,-2.,-3.,-1.)); assert dpo_loss(a,b,c,d,.3,.7)==pytest.approx(dpo_loss(b,a,d,c,.3,.3).item())
def test_gradient():
    a=torch.tensor(-2.,dtype=torch.float64,requires_grad=True); b=torch.tensor(-3.,dtype=torch.float64); c=torch.tensor(-1.,dtype=torch.float64); d=torch.tensor(-2.,dtype=torch.float64); loss=dpo_loss(a,b,c,d,.4);loss.backward();assert a.grad.item()==pytest.approx(-.2)
def test_invalid_beta():
    a=torch.tensor(0.); 
    with pytest.raises(ValueError):dpo_loss(a,a,a,a,0)
def test_response_mask():
    logits=torch.zeros(1,4,5);ids=torch.tensor([[1,2,3,0]]);mask=torch.tensor([[0,0,1,0]]);assert response_logps(logits,ids,mask).item()==pytest.approx(-math.log(5))
def test_shift():
    logits=torch.zeros(1,3,4);logits[0,1,3]=10;ids=torch.tensor([[1,2,3]]);mask=torch.tensor([[0,0,1]]);assert response_logps(logits,ids,mask).item()>-.001
def test_empty_response():
    with pytest.raises(ValueError):response_logps(torch.zeros(1,2,3),torch.tensor([[0,1]]),torch.zeros(1,2))
def test_exact_optimum_implicit_margin():
    r=torch.tensor([2.,-1.,0.],dtype=torch.float64);ref=torch.tensor([.2,.4,.4],dtype=torch.float64);beta=.7;p=(ref.log()+r/beta).softmax(-1);assert (beta*((p[0].log()-p[1].log())-(ref[0].log()-ref[1].log()))).item()==pytest.approx(3.)
