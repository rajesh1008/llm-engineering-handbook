"""CPU experiment: learned multiclass teacher and student; synthetic, not LLM inference."""
import json, platform, hashlib
import numpy as np


def logsoftmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def design(x, teacher=False):
    basic = np.column_stack([np.ones(len(x)), x])
    if not teacher:
        return basic
    return np.column_stack([basic, x[:, 0]*x[:, 1], x[:, 2]**2, x[:, 0]*x[:, 2]])


def dataset(seed, n, shifted=False):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5))
    if shifted:
        x[:, :3] = 1.5*x[:, :3] + .6
    z = np.column_stack([1.2*x[:,0]-.8*x[:,1]+.7*x[:,0]*x[:,1],
                         -.7*x[:,0]+1.2*x[:,2]-.5*x[:,2]**2,
                         .3*x[:,1]-.8*x[:,2]+.5*x[:,0]*x[:,2]])
    p = np.exp(logsoftmax(z))
    y = np.minimum((rng.random(n)[:,None] > p.cumsum(axis=1)).sum(1),2)
    # Feature 4 is a noisy proxy for the label: weakened/reversed under shift.
    x[:,4] = (1 if not shifted else -1)*(y-1) + rng.normal(0,1.1,n)
    return x, y


def objective(z, y, teacher_logits=None, temperature=2., alpha=.7):
    if temperature <= 0 or not 0 <= alpha <= 1:
        raise ValueError('invalid temperature or mixing weight')
    n = len(y)
    if n == 0 or z.shape[0] != n:
        raise ValueError('empty or misaligned targets')
    hard = np.eye(z.shape[1])[y]
    ls = logsoftmax(z)
    loss = -(hard*ls).sum()/n
    grad = (np.exp(ls)-hard)/n
    if teacher_logits is None or alpha == 0:
        return loss, grad
    if teacher_logits.shape != z.shape:
        raise ValueError('teacher and student logits must align')
    lt = logsoftmax(teacher_logits/temperature)
    lst = logsoftmax(z/temperature)
    pt = np.exp(lt)
    kd = (pt*(lt-lst)).sum()/n
    return ((1-alpha)*loss + alpha*temperature**2*kd,
            (1-alpha)*grad + alpha*temperature*(np.exp(lst)-pt)/n)


def fit(x, y, init, steps, teacher_logits=None, alpha=0.):
    w = init.copy()
    for _ in range(steps):
        _, g = objective(x@w, y, teacher_logits, alpha=alpha)
        w -= .12*(x.T@g)
    return w


def metrics(z, y):
    logp = logsoftmax(z)
    p = np.exp(logp)
    return {'accuracy':float(np.mean(p.argmax(1)==y)),
            'nll':float(-logp[np.arange(len(y)),y].mean()),
            'brier':float(np.mean(np.sum((p-np.eye(3)[y])**2,axis=1))),
            'class2_recall':float(np.mean(p.argmax(1)[y==2]==2))}


def run():
    result = {'kind':'measured CPU training on synthetic classification data; not an LLM',
              'python':platform.python_version(),'numpy':np.__version__,
              'protocol':{'teacher_examples':4000,'student_examples':120,'test_examples_per_split':1000,
                          'teacher_steps':500,'student_steps':250,'lr':.12,'temperature':2.,'alpha':.7,
                          'seeds':[11,23,37]},'runs':[]}
    for seed in result['protocol']['seeds']:
        tx,ty=dataset(seed*100+1,4000)
        sx,sy=dataset(seed*100+2,120)
        tests={'held_out':dataset(seed*100+3,1000),'shift':dataset(seed*100+4,1000,True)}
        teacher=fit(design(tx,True),ty,np.zeros((9,3)),500)
        tl=design(sx,True)@teacher
        init=np.random.default_rng(seed).normal(0,.01,(6,3))
        models={'teacher':teacher,'gold':fit(design(sx),sy,init,250),
                'pseudo':fit(design(sx),tl.argmax(1),init,250),
                'hybrid':fit(design(sx),sy,init,250,tl,.7),
                'soft':fit(design(sx),sy,init,250,tl,1.)}
        row={'seed':seed,'splits':{}}
        for split,(x,y) in tests.items():
            row['splits'][split]={name:metrics(design(x,name=='teacher')@w,y) for name,w in models.items()}
            row['splits'][split]['data_sha256']=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
        result['runs'].append(row)
    result['mean']={split:{name:{m:float(np.mean([r['splits'][split][name][m] for r in result['runs']]))
                                 for m in ('accuracy','nll','brier','class2_recall')}
                           for name in ('teacher','gold','pseudo','hybrid','soft')}
                    for split in ('held_out','shift')}
    return result

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
