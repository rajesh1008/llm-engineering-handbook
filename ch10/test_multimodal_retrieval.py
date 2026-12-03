import unittest
import numpy as np
from multimodal_retrieval import Page, maxsim, rank, fixture, experiment

class TestRetrieval(unittest.TestCase):
    def test_exact(self):
        self.assertAlmostEqual(maxsim(np.eye(2), np.eye(2)), 2)
    def test_negative(self):
        self.assertAlmostEqual(maxsim(np.array([[1., 0.]]), np.array([[-1., 0.]])), -1)
    def test_invalid(self):
        for d in [np.empty((0,2)), np.array([[0.,0.]]), np.array([[np.nan,0.]])]:
            with self.assertRaises(ValueError): maxsim(np.eye(2), d)
    def test_permutation(self):
        q=np.eye(3); self.assertEqual(maxsim(q,q),maxsim(q,q[::-1]))
    def test_scope(self):
        for i in range(3):
            p,w,q=fixture(i)
            for m in ('text','visual','hybrid'):
                self.assertTrue(all(x.tenant=='A' and x.revision==2 for x in rank(p,'A',2,w,q,m,20)))
    def test_empty_scope(self):
        p,w,q=fixture(1); self.assertEqual(rank(p,'C',2,w,q,'hybrid'),[])
    def test_duplicate(self):
        p,w,q=fixture(0)
        with self.assertRaises(ValueError): rank(p+[p[0]],'A',2,w,q,'visual')
    def test_fixed_fixture(self):
        self.assertEqual(experiment(3), experiment(3))
        for v in experiment(3).values():
            self.assertLessEqual(v['joint_hits'],v['target_hits'])
            self.assertEqual(v['scope_violations'],0)

if __name__=='__main__': unittest.main()
