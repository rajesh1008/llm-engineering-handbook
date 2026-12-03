import unittest
import numpy as np
from rlaif_lab import *
class TestLab(unittest.TestCase):
    def test_swap(self):
        a=np.array([1.,2.]); b=np.array([0.,1.]); self.assertAlmostEqual(debiased_margin(a,b),1.65)
    def test_antisymmetry(self):
        a=np.array([1.,2.]); b=np.array([0.,1.]); self.assertAlmostEqual(debiased_margin(a,b),-debiased_margin(b,a))
    def test_gate(self):
        np.testing.assert_equal(select([[3,2],[1,2]],[[False,True],[False,False]]),[1,-1])
    def test_no_gate(self):
        np.testing.assert_equal(select([[3,2]]),[0])
    def test_rejection(self):
        p,z=rejection_distribution([.2,.8],[1,.25]);np.testing.assert_allclose(p,[.5,.5]);self.assertAlmostEqual(z,.4)
    def test_zero(self):
        with self.assertRaises(ValueError): rejection_distribution([1],[0])
    def test_invalid(self):
        with self.assertRaises(ValueError): rejection_distribution([1],[1.1])
    def test_reproducibility(self): self.assertEqual(run(17,100),run(17,100))
    def test_measured_gate(self):
        for r in run(29,100)['selection']:
            if r['gated']: self.assertEqual(r['invalid_per_task'],0)
if __name__=='__main__': unittest.main()
