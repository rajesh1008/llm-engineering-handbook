"""CPU teaching model: masked conditional denoising on correlated binary records."""
import json, math, platform
import numpy as np
import torch
from torch import nn

MASK=2
CODE=torch.tensor([[0,0,0,0,1,1,1,1],[0,0,1,1,1,1,0,0],[1,1,0,0,0,0,1,1],[1,1,1,1,0,0,0,0]])
PRIOR=torch.tensor([[.40,.30,.20,.10],[.10,.20,.30,.40]])
N=CODE.shape[1]

def sample_data(n,g):
    c=torch.randint(2,(n,),generator=g)
    m=torch.multinomial(PRIOR[c],1,generator=g).squeeze(1)
    return c,CODE[m]

def corrupt(x,t,g):
    return torch.where(torch.rand(x.shape,generator=g)<t[:,None],MASK,x)

def oracle(c,x):
    compatible=((x[:,None,:]==MASK)|(x[:,None,:]==CODE[None,:,:])).all(-1)
    p=PRIOR[c]*compatible
    if torch.any(p.sum(-1)==0): raise ValueError('inconsistent visible record')
    return (p/p.sum(-1,keepdim=True))@CODE.float()

class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(N*3+3,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,N))
    def forward(self,c,x,t):
        inp=torch.cat([nn.functional.one_hot(x,3).float().flatten(1),nn.functional.one_hot(c,2).float(),t[:,None]],1)
        return self.net(inp)

def loss(model,c,x,t,g):
    z=corrupt(x,t,g); m=z==MASK
    raw=nn.functional.binary_cross_entropy_with_logits(model(c,z,t),x.float(),reduction='none')
    # Uniform t on [0.05,1], truncated continuous-time objective.
    return ((raw*m).sum(1)/(N*t)).mean()

def generate(c,rounds,g,model=None):
    if rounds not in (1,2,4,8): raise ValueError('rounds must divide 8')
    x=torch.full((len(c),N),MASK,dtype=torch.long)
    # Random reveal order per row; all positions in a group use same pre-update state.
    order=torch.rand(x.shape,generator=g).argsort(1)
    for j in range(rounds):
        t=torch.full((len(c),),1-j/rounds)
        if model is None:
            # If a previous parallel reveal made an impossible state, keep it
            # invalid and use an arbitrary uniform fallback; do not silently repair.
            compatible=((x[:,None,:]==MASK)|(x[:,None,:]==CODE[None,:,:])).all(-1)
            p=PRIOR[c]*compatible; den=p.sum(-1,keepdim=True)
            p=torch.where(den>0,p/den.clamp_min(1e-12),torch.full_like(p,.25))@CODE.float()
        else: p=model(c,x,t).sigmoid()
        new=(torch.rand(p.shape,generator=g)<p).long()
        idx=order[:,j*N//rounds:(j+1)*N//rounds]
        x.scatter_(1,idx,new.gather(1,idx))
    return x

def metrics(c,x):
    match=(x[:,None,:]==CODE[None,:,:]).all(-1)
    valid=match.any(1)
    tv=[]; masses=[]
    for k in range(2):
        sel=c==k
        observed=match[sel].float().mean(0)
        invalid=1-observed.sum()
        tv.append(float(.5*((observed-PRIOR[k]).abs().sum()+invalid.abs())))
        masses.append([float(v) for v in observed]+[float(invalid)])
    return {'valid_rate':float(valid.float().mean()),'mean_conditional_tv':sum(tv)/2,'mass_by_context':masses}

def run():
    torch.set_num_threads(1)
    torch.manual_seed(1307); g=torch.Generator().manual_seed(1307)
    model=Denoiser(); opt=torch.optim.AdamW(model.parameters(),lr=.003)
    history=[]
    for i in range(600):
        c,x=sample_data(256,g); t=.05+.95*torch.rand(len(c),generator=g)
        l=loss(model,c,x,t,g); opt.zero_grad(); l.backward(); opt.step()
        if (i+1)%100==0: history.append({'step':i+1,'batch_loss':float(l.detach())})
    model.eval(); c=torch.arange(12000)%2
    rows=[]
    with torch.no_grad():
        for method in ('oracle','trained'):
            for r in (1,2,4,8):
                x=generate(c,r,torch.Generator().manual_seed(2307),None if method=='oracle' else model)
                rows.append({'method':method,'rounds':r,'positions_scored_per_record':N*r,**metrics(c,x)})
    return {'python':platform.python_version(),'torch':torch.__version__,'device':'cpu','train_seed':1307,'eval_seed':2307,'training_steps':600,'batch_size':256,'eval_records_per_configuration':len(c),'parameters':sum(p.numel() for p in model.parameters()),'history':history,'rows':rows}

if __name__=='__main__': print(json.dumps(run(),indent=2))
