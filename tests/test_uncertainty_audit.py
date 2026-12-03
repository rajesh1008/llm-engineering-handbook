from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch08"))
from uncertainty_audit import wilson, paired_exact_p

class TestUncertainty(unittest.TestCase):
    def test_zero(self):
        lo, hi = wilson(0, 100)
        self.assertAlmostEqual(lo, 0.0, places=12)
        self.assertAlmostEqual(hi, 0.036993498, places=8)
    def test_known_paired_cases(self):
        self.assertEqual(paired_exact_p(7, 0), 0.015625)
        self.assertEqual(paired_exact_p(5, 0), 0.0625)
        self.assertEqual(paired_exact_p(0, 0), 1.0)
        self.assertEqual(paired_exact_p(1, 1), 1.0)
        self.assertEqual(paired_exact_p(3, 9), paired_exact_p(9, 3))
    def test_interval_symmetry(self):
        a, b = wilson(12, 100); c, d = wilson(88, 100)
        self.assertAlmostEqual(a, 1-d); self.assertAlmostEqual(b, 1-c)
    def test_invalid_input(self):
        for k, n in [(1, 0), (-1, 100), (101, 100)]:
            with self.assertRaises(ValueError): wilson(k, n)
        with self.assertRaises(ValueError): paired_exact_p(-1, 0)

if __name__ == "__main__": unittest.main()
