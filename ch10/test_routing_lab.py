import unittest
from fractions import Fraction
from routing_lab import *
class RoutingTests(unittest.TestCase):
    def test_restricted(self):
        c=Case('x','restricted','high',0,True,True,False)
        for mode in ('small','strong','routed'): self.assertEqual(route(c,100,mode),'review')
    def test_high_risk(self):
        c=Case('x','complex','high',0,True,True,True)
        self.assertEqual(route(c,100,'small'),'strong')
    def test_threshold(self):
        c=Case('x','extract','low',20,True,True,True)
        self.assertEqual(route(c,20),'small'); self.assertEqual(route(c,19),'strong')
    def test_totals(self):
        s=evaluate(fixture(1,'a'),20)
        self.assertEqual(s['n'],s['correct']+s['wrong']+s['review'])
        self.assertEqual(s['cost'],s['small']+8*s['strong']+20*s['review'])
    def test_disjoint(self):
        self.assertFalse({x.key for x in fixture(41,'dev')} & {x.key for x in fixture(42,'test')})
    def test_gate(self):
        d=fixture(41,'dev'); t=select(d); s=evaluate(d,t)
        self.assertLessEqual(Fraction(s['wrong'],s['n']-s['review']),Fraction(12,100))
    def test_no_feasible(self):
        self.assertIsNone(select([Case('x','x','low',5,False,False,True)]))
    def test_all_review(self):
        self.assertIsNone(select([Case("x","restricted","high",5,True,True,False)]))
    def test_duplicate(self):
        c=fixture(1,'a')[0]
        with self.assertRaises(ValueError): evaluate([c,c],20)
if __name__=='__main__': unittest.main()
