"""CPU CTC numerical checks and a deterministic streaming commit simulation.
No trained ASR model or real speech corpus is used.
"""
import itertools
import math
import random
import unittest
import numpy as np
import torch


def collapse(path, blank=0):
    return tuple(x for i, x in enumerate(path)
                 if x != blank and (i == 0 or path[i-1] != x))


def ctc_probability(p, target):
    """Small probability-space teaching implementation; blank index 0."""
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or not len(p) or np.any(p < 0) or not np.allclose(p.sum(1), 1):
        raise ValueError('expected non-empty normalised frame distributions')
    if any(x <= 0 or x >= p.shape[1] for x in target):
        raise ValueError('invalid target')
    z = [0]
    for x in target:
        z.extend((x, 0))
    a = np.zeros(len(z)); a[0] = p[0, 0]
    if target:
        a[1] = p[0, z[1]]
    for frame in p[1:]:
        b = np.zeros_like(a)
        for s, x in enumerate(z):
            v = a[s] + (a[s-1] if s else 0)
            if s >= 2 and x != 0 and x != z[s-2]:
                v += a[s-2]
            b[s] = frame[x] * v
        a = b
    return float(a[-1] + (a[-2] if target else 0))


def brute(p, target):
    return sum(math.prod(p[t, x] for t, x in enumerate(path))
               for path in itertools.product(range(p.shape[1]), repeat=len(p))
               if collapse(path) == tuple(target))


def edit_distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(row[j]+1, nxt[-1]+1, row[j-1]+(x != y)))
        row = nxt
    return row[-1]


def stable_prefix(a, b):
    k = 0
    for x, y in zip(a,b):
        if x != y: break
        k += 1
    return a[:k]


def simulate(seed=72, n=200):
    """Explicitly constructed partial hypotheses, not ASR predictions.
    Early numeric errors corrected at 200 ms, or persist until final at 400 ms.
    Final-only mode accepts the constructed final value; confirmation is not simulated.
    """
    rng = random.Random(seed)
    result = {k: {'wrong':0,'commits':0,'delay_ms':0} for k in ('eager','stable','final')}
    for _ in range(n):
        gold = str(rng.randrange(1000, 9999))
        wrong = str(int(gold)+1)
        u = rng.random()
        h0 = ('claim', wrong if u < .35 else gold)
        h1 = ('claim', wrong if u < .15 else gold)
        h2 = ('claim', gold)
        for name, chosen, delay in [('eager',h0,0),('stable',stable_prefix(h0,h1),200),('final',h2,400)]:
            # If two observations disagree, stable mode waits for final.
            if len(chosen) < 2: chosen,delay = h2,400
            r=result[name];r['wrong']+=chosen[-1]!=gold;r['commits']+=1;r['delay_ms']+=delay
    return result


class Tests(unittest.TestCase):
    def test_collapse(self): self.assertEqual(collapse([1,1,0,1,2,2]),(1,1,2))
    def test_repeated(self): self.assertEqual(ctc_probability([[0,1],[0,1]], [1,1]),0)
    def test_empty(self): self.assertAlmostEqual(ctc_probability([[.2,.8],[.5,.5]],[]),.1)
    def test_enumeration_and_torch(self):
        rng=np.random.default_rng(42)
        for t in range(1,6):
            p=rng.dirichlet([1,1,1],size=t)
            for target in [[],[1],[2],[1,1],[1,2],[2,1,2]]:
                a=ctc_probability(p,target);self.assertAlmostEqual(a,brute(p,target),places=12)
                logp=torch.tensor(np.log(p),dtype=torch.float64)[:,None,:]
                loss=torch.nn.functional.ctc_loss(logp,torch.tensor(target,dtype=torch.long),[t],[len(target)],reduction='sum')
                self.assertAlmostEqual(a,math.exp(-loss.item()),places=12)
    def test_edit(self): self.assertEqual(edit_distance('a b c'.split(),'a d c e'.split()),2)
    def test_prefix(self): self.assertEqual(stable_prefix(('claim','1'),('claim','2')),('claim',))
    def test_gate(self):
        r=simulate();self.assertEqual(r['final']['wrong'],0);self.assertGreater(r['eager']['wrong'],r['stable']['wrong']);self.assertEqual(r['final']['delay_ms'],80000)
    def test_invalid(self):
        with self.assertRaises(ValueError): ctc_probability([[.5,.6]],[1])

if __name__=='__main__':
    print('NumPy',np.__version__,'PyTorch',torch.__version__,flush=True)
    for name,r in simulate().items():
        print(name,r['wrong'],r['commits'],r['delay_ms']/r['commits'],flush=True)
    unittest.main(verbosity=2)
