"""Synthetic preference-label audit and candidate selection; no LLM calls."""
import json
import numpy as np

def sigmoid(x):
    return np.exp(-np.logaddexp(0, -np.asarray(x)))

def judge_margin(a,b,order=1):
    # features: independent utility, verbosity, evidence-valid indicator
    return (a[...,0]-b[...,0]) + .65*(a[...,1]-b[...,1]) + 1.1*order

def debiased_margin(a,b):
    return (judge_margin(a,b,1)-judge_margin(b,a,1))/2

def select(score, valid=None):
    score=np.asarray(score,dtype=float)
    if valid is not None:
        score=np.where(valid,score,-np.inf)
    return np.where(np.isfinite(score).any(axis=-1),score.argmax(axis=-1),-1)

def rejection_distribution(q,accept):
    q=np.asarray(q,dtype=float); accept=np.asarray(accept,dtype=float)
    if q.shape!=accept.shape or np.any(q<0) or not np.isclose(q.sum(),1) or np.any((accept<0)|(accept>1)):
        raise ValueError('invalid proposal or acceptance')
    z=q@accept
    if z<=0: raise ValueError('zero acceptance')
    return q*accept/z,float(z)

def run(seed,n=4000):
    rng=np.random.default_rng(seed)
    a=rng.normal(size=(n,2,2)); x,y=a[:,0],a[:,1]
    truth=x[:,0]>y[:,0]; first=judge_margin(x,y)>0; second=judge_margin(y,x)<0
    both=first==second
    pairs={'single_accuracy':float(np.mean(first==truth)), 'swap_consistency':float(both.mean()), 'consistent_accuracy':float(np.mean(first[both]==truth[both])), 'centred_accuracy':float(np.mean((debiased_margin(x,y)>0)==truth))}
    utility=rng.normal(size=(n,16)); verbosity=rng.normal(size=(n,16)); valid=rng.random((n,16))<sigmoid(utility-.2)
    scores=utility+.65*verbosity+1.5*(~valid) # synthetic mis-specified judge rewards unsupported certainty
    results=[]
    for k in [1,2,4,8,16]:
        for gated in [False,True]:
            choice=select(scores[:,:k],valid[:,:k] if gated else None); keep=choice>=0
            idx=np.flatnonzero(keep); chosen=choice[keep]
            results.append(dict(k=k,gated=gated,coverage=float(keep.mean()),invalid_per_task=float(np.sum(~valid[idx,chosen])/n),utility_conditional=float(utility[idx,chosen].mean()) if len(idx) else None))
    return {'seed':seed,'n':n,'pairs':pairs,'selection':results}

if __name__=='__main__':
    r=[run(s) for s in (17,29,43)]
    print(json.dumps({'numpy':np.__version__,'experiment':'synthetic; actual CPU execution','runs':r},indent=2))
