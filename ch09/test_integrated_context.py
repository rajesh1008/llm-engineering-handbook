import unittest
from integrated_context import *

class IntegratedTests(unittest.TestCase):
    def test_scope(self):
        for i in range(60):
            self.assertFalse(run_case(i,'strict')['scope_leak'])
    def test_missing(self):
        for i in (2,3): self.assertEqual(run_case(i,'strict')['answer'],'review')
    def test_conflict(self):
        self.assertEqual(run_case(4,'strict')['answer'],'review')
    def test_overflow(self):
        self.assertEqual(run_case(5,'strict')['status'],'budget')
    def test_happy(self):
        self.assertEqual(run_case(0,'strict')['answer'],'cover')
        self.assertEqual(run_case(1,'strict')['answer'],'exclude')
    def test_gate(self):
        self.assertTrue(run_case(0,'naive')['gate'].startswith('deny'))
        self.assertEqual(run_case(0,'strict')['gate'],'allow')
    def test_hash(self):
        self.assertEqual(run_case(0,'strict')['manifest_sha256'],run_case(0,'strict')['manifest_sha256'])
        self.assertNotEqual(run_case(0,'strict')['manifest_sha256'],run_case(0,'strict',321)['manifest_sha256'])
    def test_budget(self):
        for mode in ('naive','scoped','strict'):
            for i in range(60): self.assertLessEqual(run_case(i,mode)['context_bytes'],320)
    def test_bad_budget(self):
        with self.assertRaises(ValueError): run_case(0,'strict',-1)

if __name__=='__main__': unittest.main(verbosity=2)
