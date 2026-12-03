import unittest
from decimal import Decimal
from financial_document_lab import answer, parse_int, raster, chart_value
from PIL import Image
import io

class TestFinancial(unittest.TestCase):
    def setUp(self): self.t={'unit':'GBP thousands','label':'Revenue','h0':'2024','h1':'2025','r0':'55','r1':'70','chart_year':'2025','axis0':'0','axis100':'100'}
    def test_mapping(self): self.assertEqual(answer(self.t,Decimal(70),'h','header')['gbp'],70000)
    def test_swap(self):
        self.t.update(h0='2025',h1='2024',r0='70',r1='55'); self.assertEqual(answer(self.t,Decimal(70),'h','reconciled')['gbp'],70000)
    def test_missing_unit(self):
        self.t['unit']=''; self.assertEqual(answer(self.t,Decimal(70),'h','reconciled')['status'],'review')
    def test_conflict(self): self.assertEqual(answer(self.t,Decimal(80),'h','reconciled')['status'],'review')
    def test_ambiguous(self):
        self.t['h0']='2025'; self.assertEqual(answer(self.t,Decimal(70),'h','header')['status'],'review')
    def test_parse(self): self.assertIsNone(parse_int('7O')); self.assertEqual(parse_int('70'),70)
    def test_chart_pixels(self): self.assertEqual(chart_value(Image.open(io.BytesIO(raster(70,55,'clean'))),self.t),Decimal(70))
    def test_axis(self):
        self.t['axis100']='1000'; self.assertIsNone(chart_value(Image.open(io.BytesIO(raster(70,55,'clean'))),self.t))
    def test_unknown_mode(self):
        with self.assertRaises(ValueError): answer(self.t,None,'h','other')
if __name__=='__main__': unittest.main()
