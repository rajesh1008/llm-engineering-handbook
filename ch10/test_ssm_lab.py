import unittest
import numpy as np
from ssm_lab import discretise, recurrent, prefix_scan, convolution, recall_probe

class Tests(unittest.TestCase):
    def test_zero_rate(self):
        a,b=discretise(0.,.25); self.assertEqual(float(a),1); self.assertEqual(float(b),.25)
    def test_small_rate(self):
        _,b=discretise(1e-15,.2); self.assertAlmostEqual(float(b),.2,places=14)
    def test_invalid(self):
        for a,b in [(-1,1),(1,0),(float('nan'),1)]:
            with self.assertRaises(ValueError): discretise(a,b)
    def test_convolution(self):
        rng=np.random.default_rng(7)
        for n in (1,5,64,127):
            u=rng.normal(size=n); a,b=discretise([0,.1,1],.3); c=rng.normal(size=3)
            h,_=recurrent(np.broadcast_to(a,(n,3)),u[:,None]*b)
            np.testing.assert_allclose(h@c,convolution(u,a,b,c),atol=1e-12)
    def test_scan_nonzero_state(self):
        rng=np.random.default_rng(17)
        for n in (1,2,3,19,128):
            a=rng.uniform(0,1,(n,5)); b=rng.normal(size=(n,5)); h0=rng.normal(size=5)
            h,_=recurrent(a,b,h0); p,q=prefix_scan(a,b)
            np.testing.assert_allclose(h,p*h0+q,atol=1e-12)
    def test_chunk(self):
        rng=np.random.default_rng(11); a=rng.uniform(0,1,(19,4)); b=rng.normal(size=(19,4))
        h,_=recurrent(a,b); h1,s=recurrent(a[:7],b[:7]); h2,_=recurrent(a[7:],b[7:],s)
        np.testing.assert_array_equal(h,np.concatenate([h1,h2]))
    def test_reset(self):
        a=np.ones((3,1)); a[1]=0; b=np.array([[99.],[3.],[4.]])
        np.testing.assert_array_equal(recurrent(a,b)[0][:,0],[99,3,7])
    def test_recall(self):
        for row in recall_probe():
            self.assertEqual(row['selective'],row['n']); self.assertEqual(row['window16']+row['window_abstain'],row['n'])

if __name__=='__main__': unittest.main(verbosity=2)
