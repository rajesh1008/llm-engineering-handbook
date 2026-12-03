import unittest
import numpy as np
from preference_lab import *
class Tests(unittest.TestCase):
    def test_softmax(self): np.testing.assert_allclose(softmax([1000,1000]),[.5,.5])
    def test_shift(self): np.testing.assert_allclose(exact_policy(np.array([.4,.6]),np.array([1.,2.]),.5),exact_policy(np.array([.4,.6]),np.array([11.,12.]),.5))
    def test_support(self):
        with self.assertRaises(ValueError): exact_policy(np.array([0.,1.]),np.array([1.,2.]),1)
    def test_beta(self):
        with self.assertRaises(ValueError): exact_policy(np.array([.5,.5]),np.array([1.,2.]),0)
    def test_gradient(self):
        z=np.array([.2,-.4,.8]); p=softmax(z); r=np.array([2.,-.3,1.]); ref=np.array([.3,.5,.2]); beta=.5
        g=policy_gradient(p,r-beta*np.log(p/ref)); eps=1e-5
        num=np.array([(objective(z+eps*v,r,ref,beta)-objective(z-eps*v,r,ref,beta))/(2*eps) for v in np.eye(3)])
        np.testing.assert_allclose(g,num,atol=1e-9)
    def test_optimum(self):
        ref=np.array([.3,.5,.2]); r=np.array([2.,-.3,1.]); p=exact_policy(ref,r,.5); np.testing.assert_allclose(policy_gradient(p,r-.5*np.log(p/ref)),0,atol=1e-12)
    def test_pair_fit(self):
        w=fit_pairs(np.array([[1.],[-1.]]),np.array([1.,0.])); self.assertGreater(w[0],0)
    def test_experiment(self):
        res=run(17); self.assertLess(res['l1'],.12); self.assertGreater(res['policy_true_utility'],res['reference_true_utility'])
if __name__=='__main__': unittest.main()
