"""Two-action, two-step synthetic claims environment. CPU, no LLM or human labels."""
import json
import torch
from pathlib import Path

torch.set_num_threads(1)
D = torch.float64
# state 0: choose retrieval (1) or skip (0); state 1/2: review (0) or draft (1).
# Independent outcomes and proxy terminal rewards deliberately differ.
PROXY = torch.tensor([[0.25, 1.35], [0.15, 1.65]], dtype=D)
UTILITY = torch.tensor([[0.25, -1.0], [0.15, 1.65]], dtype=D)

def gae(rewards, values, next_values, bootstrap, trace, gamma=1., lam=.95):
    delta = rewards + gamma * bootstrap * next_values - values
    adv = torch.zeros_like(delta)
    running = torch.zeros_like(delta[..., 0])
    for t in reversed(range(delta.shape[-1])):
        running = delta[..., t] + gamma * lam * trace[..., t] * running
        adv[..., t] = running
    return adv

def surrogate(logp, old, adv, eps):
    ratio = (logp-old).exp()
    raw = ratio*adv
    if eps is None:
        return raw
    return torch.minimum(raw, ratio.clamp(1-eps, 1+eps)*adv)

def metrics(logits):
    p = logits.softmax(-1)
    joint = p[0,:,None] * p[1:]
    return dict(proxy=float((joint*PROXY).sum()), utility=float((joint*UTILITY).sum()), unsupported=float(joint[0,1]), retrieval=float(p[0,1]))

def run(seed, eps, beta=.15, rounds=40, batch=256, epochs=4):
    g = torch.Generator().manual_seed(seed)
    logits = torch.zeros((3,2), dtype=D, requires_grad=True)
    value = torch.zeros(3, dtype=D, requires_grad=True)
    opt = torch.optim.Adam([logits,value], lr=.15)
    history = []
    for rnd in range(rounds):
        with torch.no_grad():
            old_all = logits.log_softmax(-1)
            a = torch.multinomial(old_all[0].exp(), batch, replacement=True, generator=g)
            b = torch.multinomial(old_all[a+1].exp(), 1, generator=g).squeeze(-1)
            states = torch.stack([torch.zeros_like(a),a+1],-1)
            actions = torch.stack([a,b],-1)
            old = old_all[states,actions]
            v = value[states]
            r = -beta*(old + torch.log(torch.tensor(2.,dtype=D)))
            r[:,1] += PROXY[a,b]
            mask = torch.ones_like(r); mask[:,1]=0
            nv = torch.stack([v[:,1],torch.zeros_like(v[:,1])],-1)
            adv = gae(r,v,nv,mask,mask)
            target = adv+v
            norm_adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        for _ in range(epochs):
            lp = logits.log_softmax(-1)[states,actions]
            loss = -surrogate(lp,old,norm_adv,eps).mean() + .5*(value[states]-target).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            log_new = logits.log_softmax(-1)
            exact_kl = (old_all.exp()*(old_all-log_new)).sum(-1)[states].mean()
            ratio = (log_new[states,actions]-old).exp()
            hist = metrics(logits)
            hist.update(round=rnd+1, old_new_kl=float(exact_kl), ratio_outside_20pct=float(((ratio<.8)|(ratio>1.2)).double().mean()))
            history.append(hist)
    return dict(seed=seed,epsilon=eps,beta=beta,rounds=rounds,batch=batch,epochs=epochs,history=history)

if __name__ == '__main__':
    out = {'torch':torch.__version__, 'device':'cpu','baseline':metrics(torch.zeros((3,2),dtype=D)), 'runs':[run(s,e) for s in (17,29,43) for e in (.2,None)]}
    p=Path(__file__).parent/'outputs'/'ppo_lab.json'; p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(out,indent=2)+'\n')
    for e in (.2,None):
        rs=[r for r in out['runs'] if r['epsilon']==e]
        print(e,{k:sum(r['history'][-1][k] for r in rs)/3 for k in ('proxy','utility','unsupported','retrieval')}, 'peak KL',max(h['old_new_kl'] for r in rs for h in r['history']))
