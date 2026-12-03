"""Synthetic reward-model audit; no human or pretrained model data."""
import json
import numpy as np
from scipy.special import expit, logsumexp
from scipy.optimize import minimize, minimize_scalar


def pair_loss(w, x, y, ridge=1e-3):
    z=x@w
    return (np.mean(np.logaddexp(0,z)-y*z)+ridge*(w@w)/2,
            x.T@(expit(z)-y)/len(y)+ridge*w)


def fit(x,y):
    r=minimize(pair_loss,np.zeros(x.shape[1]),args=(x,y),jac=True,method='BFGS', options={'gtol':1e-8})
    if not r.success and np.linalg.norm(r.jac)>1e-6: raise RuntimeError(r.message)
    return r.x


def pl_nll(scores, order):
    z=np.asarray(scores,dtype=float)[np.asarray(order)]
    return sum(logsumexp(z[i:])-z[i] for i in range(len(z)-1))


def metrics(z,y):
    p=expit(z); bin_id=np.minimum((10*p).astype(int),9)
    ece=sum(np.mean(bin_id==i)*abs(p[bin_id==i].mean()-y[bin_id==i].mean()) for i in range(10) if np.any(bin_id==i))
    return dict(nll=float(np.mean(np.logaddexp(0,z)-y*z)),brier=float(np.mean((p-y)**2)),accuracy=float(np.mean((p>=.5)==y)),ece=float(ece))


def temperature(z,y):
    return float(np.exp(minimize_scalar(lambda t:metrics(z/np.exp(t),y)['nll'],bounds=(-3,3),method='bounded').x))


def pairs(rng,n,shift=False,label_scale=1.):
    # Feature 0 is evidence quality, feature 1 is surface polish. In routine data
    # polish correlates with evidence; challenge data intentionally reverses it.
    a=rng.normal(size=(n,2,2)); a[:,:,1]=(.85 if not shift else -.85)*a[:,:,0]+.5*a[:,:,1]
    x=a[:,0]-a[:,1]; y=rng.random(n)<expit(label_scale*(2*x[:,0]+.75*x[:,1]))
    # independent correctness-based preference, not identical to reviewer taste
    gold=rng.random(n)<expit(2*x[:,0])
    return x,y.astype(float),gold.astype(float)


def run(seed):
    rng=np.random.default_rng(seed)
    x,y,_=pairs(rng,4000,label_scale=2.)
    w=fit(x,y)
    c,cy,_=pairs(rng,1500); t=temperature(c@w,cy)
    a,ay,ag=pairs(rng,3000); b,by,bg=pairs(rng,3000,shift=True)
    # candidate pool: polishing is cheap and can occur without evidence.
    # all N use prefixes of the same pool, to enable paired comparison.
    evidence=rng.normal(size=(2000,64)); polish=rng.normal(size=(2000,64))*4
    proxy=w[0]*evidence+w[1]*polish
    curve=[]
    for n in (1,2,4,8,16,32,64):
        ix=proxy[:,:n].argmax(axis=1); rows=np.arange(len(ix))
        curve.append(dict(n=n,proxy=float(proxy[rows,ix].mean()),evidence=float(evidence[rows,ix].mean()),negative_evidence=float(np.mean(evidence[rows,ix]<0))))
    return dict(seed=seed,weights=w.tolist(),temperature=t,ordinary_raw=metrics(a@w,ay),ordinary_cal=metrics(a@w/t,ay),shift_cal=metrics(b@w/t,by),shift_gold=metrics(b@w/t,bg),curve=curve)

if __name__=='__main__':
    print(json.dumps(dict(protocol='4000 train, 1500 calibration, 3000 routine test, 3000 shifted test per seed; independent synthetic RNG draws; 2000 shared candidate pools per seed',runs=[run(s) for s in (17,29,43)]),indent=2))
