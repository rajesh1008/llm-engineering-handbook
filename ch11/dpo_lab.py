"""CPU-only finite-action DPO and causal response scoring; synthetic data."""
import json
import numpy as np
import torch
import torch.nn.functional as F

def response_logps(logits, ids, response_mask):
    if logits.shape[:2] != ids.shape or ids.shape != response_mask.shape:
        raise ValueError('inconsistent shapes')
    mask = response_mask[:, 1:].bool()
    if response_mask[:,0].any() or not mask.any(dim=1).all():
        raise ValueError('invalid response boundary')
    lp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    selected = lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return selected.masked_fill(~mask, 0).sum(dim=-1)

def dpo_loss(pc, pr, rc, rr, beta, target=1.):
    if beta <= 0: raise ValueError('beta must be positive')
    z = beta*((pc-pr)-(rc-rr))
    t = torch.as_tensor(target, dtype=z.dtype, device=z.device).expand_as(z)
    return F.binary_cross_entropy_with_logits(z, t)

def run(seed, beta, missing=False):
    rng = np.random.default_rng(seed)
    # Three response actions: grounded, unsupported, escalate.
    ref = torch.tensor([[.30,.40,.30],[.10,.50,.40]], dtype=torch.float64)
    utility = torch.tensor([[2.,-2.,0.],[ -2.,-3.,2.]], dtype=torch.float64)
    proxy = utility.clone()
    # Context 1 lacks evidence. Grounded-looking draft is actually unsupported.
    if missing: proxy[1,0] = 3.
    logits = ref.log().clone().requires_grad_()
    opt = torch.optim.Adam([logits],lr=.05)
    def pairs(n):
        x=rng.integers(0,2,n); a=rng.integers(0,3,n); b=(a+rng.integers(1,3,n))%3
        if missing:
            # No training comparison involving the unsupported grounded-looking action in context 1.
            valid=(x==0)|((a!=0)&(b!=0)); x,a,b=x[valid],a[valid],b[valid]
        p=torch.sigmoid(proxy[x,a]-proxy[x,b]).numpy()
        return tuple(torch.tensor(t) for t in (x,a,b,(rng.random(len(x))<p).astype(float)))
    x,a,b,y=pairs(6000)
    for _ in range(250):
        l=logits.log_softmax(-1)
        loss=dpo_loss(l[x,a],l[x,b],ref.log()[x,a],ref.log()[x,b],beta,y)
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        p=logits.softmax(-1); oracle=(ref.log()+utility/beta).softmax(-1)
        # Independent full support evaluation with exact label probabilities.
        ex,ea,eb=zip(*[(i,j,k) for i in range(2) for j in range(3) for k in range(j+1,3)])
        ex,ea,eb=map(torch.tensor,(ex,ea,eb))
        l=p.log(); truth=torch.sigmoid(utility[ex,ea]-utility[ex,eb])
        nll=dpo_loss(l[ex,ea],l[ex,eb],ref.log()[ex,ea],ref.log()[ex,eb],beta,truth)
        return dict(seed=seed,beta=beta,missing=missing,training_pairs=len(x),policy=p.tolist(),utility=float((p*utility).sum(-1).mean()),kl=float((p*(p.log()-ref.log())).sum(-1).mean()),unsupported=float((p[0,1]+p[1,:2].sum())/2),oracle_l1=float((p-oracle).abs().sum(-1).mean()),independent_nll=float(nll),train_loss=float(loss.detach()))

if __name__=='__main__':
    torch.set_num_threads(1)
    rows=[run(s,b,m) for s in (17,29,43) for b in (.3,1.,3.) for m in (False,True)]
    print(json.dumps(rows,indent=2))
