import unittest
import numpy as np
from distillation_lab import logsoftmax, objective, dataset, design, fit, metrics

class TestDistillation(unittest.TestCase):
    def test_stability(self):
        p=np.exp(logsoftmax(np.array([[10000.,9999.,-10000.]])))
        self.assertTrue(np.isfinite(p).all()); self.assertAlmostEqual(p.sum(),1.)
    def test_shift_invariance(self):
        z=np.array([[1.,2.,3.]])
        np.testing.assert_allclose(logsoftmax(z),logsoftmax(z+1000))
    def test_identical_teacher(self):
        z=np.array([[1.,2.,3.]])
        loss,g=objective(z,np.array([0]),z,alpha=1.)
        self.assertAlmostEqual(loss,0.); np.testing.assert_allclose(g,0.)
    def test_gradient(self):
        z=np.array([[.1,.2,-.3],[1.,-1.,.3]]); t=z[:,::-1].copy(); y=np.array([0,2])
        for alpha in (0.,.7,1.):
            _,g=objective(z,y,t,alpha=alpha)
            for i,j in np.ndindex(z.shape):
                d=np.zeros_like(z);d[i,j]=1e-5
                fd=(objective(z+d,y,t,alpha=alpha)[0]-objective(z-d,y,t,alpha=alpha)[0])/2e-5
                self.assertAlmostEqual(fd,g[i,j],places=7)
    def test_invalid(self):
        z=np.zeros((1,3)); y=np.array([0])
        for kwargs in ({'temperature':0},{'alpha':2},{'teacher_logits':np.zeros((1,2))}):
            with self.assertRaises(ValueError): objective(z,y,**kwargs)
    def test_reproducible_data(self):
        a,b=dataset(17,100);x,y=dataset(17,100)
        np.testing.assert_array_equal(a,x);np.testing.assert_array_equal(b,y)
        self.assertEqual(design(a,True).shape,(100,9))
    def test_fit_decreases_loss(self):
        x,y=dataset(12,120);x=design(x);w=np.zeros((6,3))
        self.assertLess(objective(x@fit(x,y,w,100),y)[0],objective(x@w,y)[0])
    def test_uniform_metrics(self):
        m=metrics(np.zeros((3,3)),np.arange(3));self.assertAlmostEqual(m['nll'],np.log(3));self.assertAlmostEqual(m['brier'],2/3)

if __name__=='__main__': unittest.main(verbosity=2)
