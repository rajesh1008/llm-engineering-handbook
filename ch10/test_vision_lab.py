import unittest
import numpy as np
import torch
from vision_lab import patchify,unpatchify,attention,read_cell,fixture,experiment
class TestVision(unittest.TestCase):
    def test_roundtrip(self):
        x=np.arange(12*8*3).reshape(12,8,3)
        np.testing.assert_array_equal(unpatchify(patchify(x,4),12,8,3,4),x)
    def test_invalid_patch(self):
        with self.assertRaises(ValueError): patchify(np.zeros((7,8,3)),4)
    def test_torch_parity(self):
        r=np.random.default_rng(42); q=r.normal(size=(3,5)); k=r.normal(size=(7,5)); v=r.normal(size=(7,4))
        mask=np.ones((3,7),bool); mask[:,3]=False
        ref=torch.nn.functional.scaled_dot_product_attention(*[torch.tensor(x)[None,None] for x in (q,k,v)],attn_mask=torch.tensor(mask))[0,0].numpy()
        np.testing.assert_allclose(attention(q,k,v,mask),ref,atol=1e-12)
    def test_empty_mask(self):
        with self.assertRaises(ValueError): attention(np.ones((1,2)),np.ones((2,2)),np.ones((2,1)),np.zeros((1,2),bool))
    def test_permutation(self):
        q=np.array([[1.,2.]]); k=np.array([[1.,0.],[0.,1.]]); v=np.array([[3.],[7.]])
        np.testing.assert_allclose(attention(q,k,v),attention(q,k[::-1],v[::-1]))
    def test_position(self):
        for image,xy,label in fixture(1,10): self.assertLess(abs(read_cell(image,8,xy,'positioned')-label),.01)
    def test_aggregation(self):
        x=np.zeros((64,64,1)); self.assertAlmostEqual(read_cell(x,8,(8,8),'pooled'),read_cell(x,8,(40,40),'unpositioned'))
    def test_accounting(self):
        for r in experiment(): self.assertEqual(r['n'],r['correct']+r['wrong']+r['abstain'])
if __name__=='__main__': unittest.main()
