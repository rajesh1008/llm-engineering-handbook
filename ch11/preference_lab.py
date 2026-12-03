"""Finite-action preference/RL teaching lab. Python 3.10+, NumPy; no LLM weights."""
import numpy as np
import json
from pathlib import Path

def softmax(z):
    e=np.exp(z-np.max(z,axis=-1,keepdims=True)); return e/e.sum(axis=-1,keepdims=True)

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-60,60)))

def fit_pairs(x,y,steps=500):
    w=np.zeros(x.shape[1]);
    for _ in range(steps):
        w-=0.2*(x.T@(sigmoid(x@w)-y)/len(y)+0.001*w)
    return w

def policy_gradient(p,reward):
    return p*(reward-(p*reward).sum(axis=-1,keepdims=True))

def exact_policy(ref,r,beta):
    if beta<=0 or np.any(ref<=0): raise ValueError('positive beta and full support required')
    return softmax(np.log(ref)+r/beta)

def objective(z,r,ref,beta):
    p=softmax(z); return np.sum(p*(r-beta*np.log(p/ref)),axis=-1)

def run(seed):
    rng=np.random.default_rng(seed)
    # actions: evidence-backed, polished unsupported, cautious escalation
    features=np.array([[1.,0.],[0.,1.],[.4,0.]])
    true=features@np.array([2.,-.8]); ref=np.array([.3,.5,.2]); beta=.5
    # Preference pairs presented with a synthetic left-position bias.
    a,b=rng.integers(0,3,size=(2,3000)); keep=a!=b; a,b=a[keep],b[keep]
    d=features[a]-features[b]; y=rng.binomial(1,sigmoid(d@np.array([2.,-.8])+1.3))
    x=np.column_stack([d,np.ones(len(d))]); w=fit_pairs(x,y); naive=fit_pairs(d,y)
    # Unseen, unbiased comparison set: independent synthetic labels.
    aa,bb=rng.integers(0,3,size=(2,2000)); keep=aa!=bb; aa,bb=aa[keep],bb[keep]
    dd=features[aa]-features[bb]; yy=rng.binomial(1,sigmoid(dd@np.array([2.,-.8])))
    def nll(v):
        p=np.clip(sigmoid(dd@v),1e-12,1-1e-12); return float(-np.mean(yy*np.log(p)+(1-yy)*np.log(1-p)))
    learned=features@w[:2]; target=exact_policy(ref,learned,beta)
    # On-policy score-function updates; baseline independent of sampled action.
    z=np.log(ref); trace=[]
    for i in range(600):
        p=softmax(z); ids=rng.choice(3,size=64,p=p)
        effective=learned-beta*np.log(p/ref); base=p@effective
        scores=np.eye(3)[ids]-p
        z+=.15*np.mean(scores*(effective[ids]-base)[:,None],axis=0)
        if i%50==0 or i==599: trace.append([i+1,float(objective(z,learned,ref,beta))])
    p=softmax(z)
    return dict(seed=seed,train_pairs=len(y),test_pairs=len(yy),position_bias=float(w[2]),naive_nll=nll(naive),adjusted_nll=nll(w[:2]),reference_true_utility=float(ref@true),policy_true_utility=float(p@true),policy=p.tolist(),exact=target.tolist(),l1=float(abs(p-target).sum()),trace=trace)

if __name__=='__main__':
    out={'scope':'synthetic finite-action CPU experiment; no LLM or human labels','seeds':[run(s) for s in (17,29,43)]}
    print(json.dumps(out,indent=2)); Path(__file__).parent.joinpath('outputs/preference_lab.json').write_text(json.dumps(out,indent=2)+'\n')
