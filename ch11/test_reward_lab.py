import numpy as np
from scipy.special import expit
from itertools import permutations
from reward_lab import pair_loss,fit,pl_nll,metrics,temperature,run

def test_gradient():
    rng=np.random.default_rng(8); x=rng.normal(size=(50,2)); y=rng.integers(0,2,50); w=np.array([.1,-.4]); l,g=pair_loss(w,x,y)
    for i in range(2):
        d=np.eye(2)[i]*1e-5
        assert abs((pair_loss(w+d,x,y)[0]-pair_loss(w-d,x,y)[0])/2e-5-g[i])<1e-8

def test_pl_normalisation():
    s=[2.,1.,-1.]; assert abs(sum(np.exp(-pl_nll(s,p)) for p in permutations(range(3)))-1)<1e-12

def test_pl_two():
    assert abs(pl_nll([2,1],[0,1])-np.logaddexp(0,-1))<1e-12

def test_pl_shift():
    assert abs(pl_nll([2,1,-1],[1,0,2])-pl_nll([102,101,99],[1,0,2]))<1e-12

def test_fit():
    rng=np.random.default_rng(1); x=rng.normal(size=(20000,2)); y=rng.random(len(x))<expit(x@np.array([1.,-.5])); assert np.linalg.norm(fit(x,y)-[1,-.5])<.06

def test_temperature():
    rng=np.random.default_rng(3); z=rng.normal(size=50000); y=rng.random(len(z))<expit(z); assert abs(temperature(3*z,y)-3)<.15

def test_perfect_metrics():
    m=metrics(np.array([-100.,100.]),np.array([0.,1.])); assert m['accuracy']==1 and m['nll']<1e-12 and m['ece']<1e-12

def test_run():
    r=run(17); assert r['ordinary_cal']['nll']<r['ordinary_raw']['nll']; assert all(a['proxy']<=b['proxy'] for a,b in zip(r['curve'],r['curve'][1:])); assert 0<=r['shift_gold']['ece']<=1
