"""Finite-action pedagogical preference objectives, not pretrained LLM training."""
import torch, json
from pathlib import Path
import torch.nn.functional as F
torch.set_num_threads(1)
D=torch.float64

def log1mexp(x):
    if torch.any(x>=0): raise ValueError('log probability must be negative')
    # masked evaluation avoids NaN gradients from inactive branches
    out=torch.empty_like(x); m=x < -0.6931471805599453
    out[m]=torch.log1p(-torch.exp(x[m])); out[~m]=torch.log(-torch.expm1(x[~m]))
    return out

def loss(kind, logits, ref, w,l,lengths,beta=.5):
    p=logits.log_softmax(-1); r=p-ref; a=p[w]; b=p[l]; h=r[w]-r[l]
    if kind=='DPO': return F.softplus(-beta*h).mean()
    if kind=='IPO': return ((h-1/(2*beta))**2).mean()
    if kind=='SimPO': return F.softplus(0.5-beta*(a/lengths[w]-b/lengths[l])).mean()
    if kind=='ORPO':
        a=a/lengths[w]; b=b/lengths[l]; odds=(a-log1mexp(a))-(b-log1mexp(b))
        return (-a+0.1*F.softplus(-odds)).mean()
    if kind=='KTO':
        z=(p.exp()*r).sum().detach()
        return ((1-torch.sigmoid(beta*(r[w]-z))).mean()+(1-torch.sigmoid(beta*(z-r[l]))).mean())/2
    raise ValueError(kind)

def run():
    rows=[]; ref=torch.tensor([.4,.3,.2,.1],dtype=D).log(); lengths=torch.tensor([12.,4.,8.,2.],dtype=D)
    for seed in (17,29,43):
        rng=torch.Generator().manual_seed(seed)
        # action 0 grounded detailed, 1 grounded short, 2 unsupported, 3 escalation
        # training labels exclude pairs involving escalation; test utility is separately fixed
        pairs=torch.tensor([[0,1],[0,2],[1,2]])
        idx=torch.randint(0,3,(1200,),generator=rng); w,l=pairs[idx].T
        flip=torch.rand(1200,generator=rng)<.05; w,l=torch.where(flip,l,w),torch.where(flip,w,l)
        for method in ('DPO','IPO','KTO','ORPO','SimPO'):
            x=ref.clone().requires_grad_(); opt=torch.optim.Adam([x],lr=.03)
            for _ in range(350):
                opt.zero_grad(); v=loss(method,x,ref,w,l,lengths); v.backward(); opt.step()
            p=x.detach().softmax(-1); kl=(p*(p.log()-ref)).sum(); utility=p@torch.tensor([1.,.8,-2.,.2],dtype=D)
            rows.append(dict(seed=seed,method=method,probabilities=p.tolist(),kl=kl.item(),utility=utility.item(),loss=v.item()))
    return rows
if __name__=='__main__':
    rows=run(); Path('modern_po_results.json').write_text(json.dumps(rows,indent=2));
    for m in ('DPO','IPO','KTO','ORPO','SimPO'):
        a=[r for r in rows if r['method']==m]; print(m, ' '.join(f'{sum(r[k] for r in a)/len(a):.6f}' for k in ('kl','utility')),f"{sum(r['probabilities'][2] for r in a)/len(a):.6f}",f"{sum(r['probabilities'][3] for r in a)/len(a):.6f}")
