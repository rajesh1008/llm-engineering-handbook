import sys
from pathlib import Path
from dataclasses import replace
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ch09'/'modules'))
from registry import Release,digest,paired_counts,select

def sample():return Release('triage','model1','tok1','template1','schema1','greedy','policy1',('a','b'))
def test_canonical_order():assert digest({'a':1,'b':2})==digest({'b':2,'a':1})
def test_revision_changes_key():
    x=sample();assert x.key()!=replace(x,policy_revision='policy2').key();assert x.key()!=replace(x,examples=('b','a')).key()
def test_paired():assert paired_counts({'a':False,'b':True,'c':True},{'a':True,'b':False,'c':True})==(1,1)
def test_pair_mismatch():
    with pytest.raises(ValueError):paired_counts({'a':True},{'b':True})
def test_search_budget():
    calls=[]
    def score(c):calls.append(c);return c[0]
    w,rows=select([(1,),(2,),(3,)],score,2);assert w==(2,) and len(calls)==len(rows)==2
