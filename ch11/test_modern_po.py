import unittest,torch
from modern_po import loss,log1mexp,D
class TestPO(unittest.TestCase):
 def setUp(self):
    self.x=torch.tensor([-.2,.4,.1],dtype=D,requires_grad=True); self.ref=torch.tensor([.3,.3,.4],dtype=D).log(); self.w=torch.tensor([0,1]); self.l=torch.tensor([2,2]); self.n=torch.tensor([4.,8.,2.],dtype=D)
 def test_stable_odds(self):
    x=torch.tensor([-1e-12,-100.,-1.],dtype=D,requires_grad=True); y=log1mexp(x); self.assertTrue(torch.isfinite(y).all()); y.sum().backward(); self.assertTrue(torch.isfinite(x.grad).all())
 def test_reject_boundary(self):
    with self.assertRaises(ValueError): log1mexp(torch.tensor([0.]))
 def test_gradients(self):
    for m in ('DPO','IPO','ORPO','SimPO','KTO'):
        y=loss(m,self.x,self.ref,self.w,self.l,self.n); g=torch.autograd.grad(y,self.x)[0]; self.assertTrue(torch.isfinite(g).all()); self.assertAlmostEqual(g.sum().item(),0.,places=10)
 def test_finite_difference(self):
    for m in ('DPO','IPO','ORPO','SimPO'):
        g=torch.autograd.grad(loss(m,self.x,self.ref,self.w,self.l,self.n),self.x)[0]; d=torch.tensor([1.,0.,0.],dtype=D); eps=1e-5
        fd=(loss(m,self.x+eps*d,self.ref,self.w,self.l,self.n)-loss(m,self.x-eps*d,self.ref,self.w,self.l,self.n))/(2*eps)
        self.assertAlmostEqual(g[0].item(),fd.item(),places=7)
 def test_ipo_target(self):
    x=torch.tensor([1.,0.],dtype=D); ref=torch.tensor([.5,.5],dtype=D).log(); self.assertAlmostEqual(loss('IPO',x,ref,torch.tensor([0]),torch.tensor([1]),torch.ones(2),.5).item(),0.)
 def test_dpo_reference(self):
    self.assertAlmostEqual(loss('DPO',self.ref,self.ref,self.w,self.l,self.n).item(),0.6931471805599453)
 def test_simpo_length(self):
    x=torch.tensor([-.2,-.2],dtype=D); ref=x.log_softmax(-1); w=torch.tensor([0]); l=torch.tensor([1]); self.assertLess(loss('SimPO',x,ref,w,l,torch.tensor([8.,2.])).item(),loss('SimPO',x,ref,w,l,torch.tensor([2.,8.])).item())
if __name__=='__main__': unittest.main()
