"""CPU-only synthetic spatial-reading probe. No pretrained VLM or real documents."""
import json
import numpy as np


def patchify(image, p):
    h,w,c=image.shape
    if p <= 0 or h%p or w%p: raise ValueError('non-divisible image')
    return image.reshape(h//p,p,w//p,p,c).transpose(0,2,1,3,4).reshape(-1,p*p*c)


def unpatchify(patches,h,w,c,p):
    return patches.reshape(h//p,w//p,p,p,c).transpose(0,2,1,3,4).reshape(h,w,c)


def attention(q,k,v,mask=None):
    scores=q@k.T/np.sqrt(q.shape[-1])
    if mask is not None:
        mask=np.broadcast_to(mask,scores.shape)
        if not mask.any(axis=-1).all(): raise ValueError('empty attention row')
        scores=np.where(mask,scores,-np.inf)
    exp=np.exp(scores-scores.max(axis=-1,keepdims=True))
    return (exp/exp.sum(axis=-1,keepdims=True))@v


def read_cell(image,p,xy,mode):
    h,w,_=image.shape
    rows,cols=h//p,w//p
    values=patchify(image,p).mean(axis=1,keepdims=True)
    if mode=='pooled': return float(values.mean())
    if mode=='unpositioned':
        return float(attention(np.ones((1,1)),np.ones((len(values),1)),values)[0,0])
    keys=np.eye(len(values)); idx=(xy[0]//p)*cols+xy[1]//p
    q=keys[idx:idx+1]*np.sqrt(len(values))*12
    return float(attention(q,keys,values)[0,0])


def fixture(seed,n=256):
    rng=np.random.default_rng(seed)
    for i in range(n):
        # Each image has 4 independently sampled cell values. Background neutral.
        image=np.full((64,64,1),0.5)
        cells=[(8,8),(8,40),(40,8),(40,40)]
        labels=rng.integers(0,2,4)
        for (y,x),label in zip(cells,labels): image[y:y+8,x:x+8]=label
        which=int(rng.integers(0,4))
        yield image,cells[which],int(labels[which])


def experiment():
    results=[]
    for p in (8,16,32):
        for mode in ('pooled','unpositioned','positioned'):
            errors=[]; correct=0; abstain=0
            for seed in (11,29,47):
                for image,xy,label in fixture(seed):
                    val=read_cell(image,p,xy,mode)
                    errors.append(abs(val-label))
                    if abs(val-.5)<.03: abstain+=1
                    else: correct+=int((val>.5)==label)
            results.append(dict(patch=p,mode=mode,n=len(errors),correct=correct,abstain=abstain,
                                wrong=len(errors)-correct-abstain,mae=float(np.mean(errors))))
    return results

if __name__=='__main__': print(json.dumps(experiment(),indent=2))
