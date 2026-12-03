"""Synthetic routing policy laboratory. No model inference or measured API prices."""
from dataclasses import dataclass
from fractions import Fraction
import random, json

@dataclass(frozen=True)
class Case:
    key: str
    family: str
    risk: str
    score: int # illustrative predicted probability of small-model error, percent
    small_ok: bool
    strong_ok: bool
    strong_allowed: bool

SMALL, STRONG, REVIEW = 1, 8, 20 # assumed integer cost units

def fixture(seed, split, shift=False):
    rng = random.Random(seed)
    rows = []
    for family, risk, score, ps, pl, allowed in [
        ('format','low',5,95,97,True), ('extract','low',20,80,94,True),
        ('ambiguous','low',45,55,91,True), ('complex','high',70,30,85,True),
        ('restricted','high',70,30,85,False)]:
        for i in range(100):
            # Independent draws are a simplifying fixture assumption, not a model of real errors.
            small = rng.randrange(100) < max(0, ps-(25 if shift else 0))
            strong = rng.randrange(100) < pl
            rows.append(Case(f'{split}-{family}-{i}',family,risk,score,small,strong,allowed))
    return rows

def route(c, threshold, mode='routed'):
    if c.risk == 'high' and not c.strong_allowed:
        return 'review'
    if c.risk == 'high' or mode == 'strong':
        return 'strong' if c.strong_allowed else 'review'
    if mode == 'small' or c.score <= threshold:
        return 'small'
    return 'strong' if c.strong_allowed else 'review'

def evaluate(rows, threshold, mode='routed'):
    if not rows or len({c.key for c in rows}) != len(rows):
        raise ValueError('nonempty unique cases required')
    counts = dict(n=len(rows),small=0,strong=0,review=0,wrong=0,correct=0,cost=0)
    for c in rows:
        a = route(c,threshold,mode)
        counts[a] += 1
        counts['cost'] += {'small':SMALL,'strong':STRONG,'review':REVIEW}[a]
        if a != 'review':
            counts['correct' if (c.small_ok if a=='small' else c.strong_ok) else 'wrong'] += 1
    return counts

def select(dev, max_wrong=Fraction(12,100)):
    valid=[]
    for t in (-1,5,20,45,100):
        s=evaluate(dev,t)
        if s['n'] > s['review'] and Fraction(s['wrong'],s['n']-s['review']) <= max_wrong:
            valid.append((s['cost'],t))
    return min(valid)[1] if valid else None

def run():
    dev=fixture(41,'dev'); held=fixture(42,'test'); shift=fixture(43,'shift',True)
    t=select(dev)
    assert t is not None
    return {'evidence':'synthetic outcomes; hypothetical cost units; not LLM benchmark',
            'threshold':t,'dev':evaluate(dev,t),
            'test':{m:evaluate(held,t,m) for m in ('small','strong','routed')},
            'shift':evaluate(shift,t)}

if __name__=='__main__': print(json.dumps(run(),indent=2))
