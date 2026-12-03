"""CPU-only synthetic paired-feature alignment; no image model or OCR is run."""
import json, math, platform, unittest
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)


def symmetric_loss(scores, positive):
    if scores.ndim != 2 or positive.shape != scores.shape or positive.dtype != torch.bool:
        raise ValueError('invalid positive mask')
    if not positive.any(0).all() or not positive.any(1).all():
        raise ValueError('every row and column needs a positive')
    def directional(x, p):
        target = p.to(x.dtype) / p.sum(1, keepdim=True)
        return -(target * F.log_softmax(x, dim=1)).sum(1).mean()
    return (directional(scores, positive) + directional(scores.T, positive.T)) / 2


def features(generator, n, shift=False):
    # Class-specific latent features and shared nuisance code. The nuisance
    # code is correlated across modalities only during ordinary acquisition.
    labels = torch.arange(n) % 8
    labels = labels[torch.randperm(n, generator=generator)]
    semantic = F.one_hot(labels, 8).float()
    noise = torch.randn(n, 16, generator=generator)
    other = torch.randn(n, 16, generator=generator) if shift else noise
    def view(nuisance):
        signal = semantic + .35 * torch.randn(n, 8, generator=generator)
        return torch.cat((signal, 2 * nuisance + .1 * torch.randn(n,16,generator=generator)),1)
    return view(noise), view(other), labels


def train(seed, grouped):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    a,b,y = features(rng, 1024)
    enc_a, enc_b = nn.Linear(24,12,bias=False), nn.Linear(24,12,bias=False)
    opt = torch.optim.AdamW(list(enc_a.parameters())+list(enc_b.parameters()), lr=.01)
    losses=[]
    for epoch in range(25):
        for idx in torch.randperm(len(y), generator=rng).split(64):
            za,zb = F.normalize(enc_a(a[idx]),dim=1),F.normalize(enc_b(b[idx]),dim=1)
            mask = y[idx,None].eq(y[idx][None,:]) if grouped else torch.eye(len(idx),dtype=torch.bool)
            loss=symmetric_loss(za@zb.T/.1,mask)
            opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.detach()))
    return enc_a,enc_b,losses


@torch.no_grad()
def evaluate(models, seed, shift):
    a,b,y=features(torch.Generator().manual_seed(seed),256,shift)
    ea,eb,_=models
    s=F.normalize(ea(a),dim=1)@F.normalize(eb(b),dim=1).T
    def metrics(x):
        idx=x.argmax(1)
        return torch.stack(((idx==torch.arange(len(y))).float().mean(),(y[idx]==y).float().mean()))
    return ((metrics(s)+metrics(s.T))/2).tolist()


def run():
    rows=[]
    for seed in (11,23,37):
        for grouped in (False, True):
            models=train(seed,grouped)
            for split in ('ordinary','nuisance_shift'):
                pair,cls=evaluate(models,seed+10000,split=='nuisance_shift')
                rows.append(dict(seed=seed,objective='grouped' if grouped else 'diagonal',split=split,pair_recall1=pair,class_recall1=cls))
    return dict(python=platform.python_version(),torch=torch.__version__,device='CPU',evidence='synthetic paired features, not image or language inference',rows=rows)


class Tests(unittest.TestCase):
    def test_uniform(self):
        self.assertAlmostEqual(symmetric_loss(torch.zeros(4,4),torch.eye(4,dtype=torch.bool)).item(),math.log(4),places=6)
    def test_duplicate_positive(self):
        s=torch.tensor([[4.,4.,0.],[4.,4.,0.],[0.,0.,4.]])
        y=torch.tensor([0,0,1]); self.assertAlmostEqual(symmetric_loss(s,y[:,None]==y[None,:]).item(),symmetric_loss(s,torch.eye(3,dtype=torch.bool)).item(),places=6)
    def test_permutation(self):
        s=torch.randn(5,5);p=torch.eye(5,dtype=torch.bool);idx=torch.tensor([2,0,4,1,3]);self.assertTrue(torch.allclose(symmetric_loss(s,p),symmetric_loss(s[:,idx],p[:,idx])))
    def test_empty_positive(self):
        with self.assertRaises(ValueError): symmetric_loss(torch.zeros(2,2),torch.tensor([[True,False],[True,False]]))
    def test_gradient(self):
        s=torch.tensor([[.2,.3],[.7,-.1]],dtype=torch.float64,requires_grad=True);p=torch.eye(2,dtype=torch.bool)
        self.assertTrue(torch.autograd.gradcheck(lambda x:symmetric_loss(x,p),(s,)))
    def test_shift_reproducible(self):
        a,b,y=features(torch.Generator().manual_seed(5),32,True);c,d,z=features(torch.Generator().manual_seed(5),32,True); self.assertTrue(torch.equal(a,c) and torch.equal(b,d) and torch.equal(y,z))

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful(): raise SystemExit(1)
    data=run(); print(json.dumps(data,indent=2))
