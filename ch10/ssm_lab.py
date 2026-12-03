"""CPU reference for diagonal SSMs, affine scans and constructed recall probes.
Not a trained S4, Mamba or RWKV implementation. Python 3, NumPy.
"""
import json
import numpy as np


def discretise(rate, delta):
    """ZOH of dx/dt = -rate*x + u, including zero-rate limit."""
    rate, delta = np.broadcast_arrays(np.asarray(rate, float), np.asarray(delta, float))
    if not np.all(np.isfinite(rate)) or not np.all(np.isfinite(delta)) or np.any(rate < 0) or np.any(delta <= 0):
        raise ValueError('nonnegative finite rates and positive finite steps required')
    a = np.exp(-rate * delta)
    b = np.divide(-np.expm1(-rate * delta), rate, out=delta.copy(), where=rate != 0)
    return a, b


def recurrent(a, b, initial=None):
    """a,b: (time,state); b already includes the input projection."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 2 or a.shape != b.shape or len(a) == 0:
        raise ValueError('nonempty matching time-state arrays required')
    h = np.zeros(a.shape[1]) if initial is None else np.array(initial, float)
    out = []
    for at, bt in zip(a, b):
        h = at * h + bt
        out.append(h.copy())
    return np.stack(out), h


def prefix_scan(a, b):
    """Inclusive Hillis-Steele affine scan, O(T log T N) educational reference."""
    a, b = np.array(a, float, copy=True), np.array(b, float, copy=True)
    if a.ndim != 2 or a.shape != b.shape or len(a) == 0:
        raise ValueError('nonempty matching time-state arrays required')
    offset = 1
    while offset < len(a):
        a_old, b_old = a.copy(), b.copy()
        a[offset:] = a_old[offset:] * a_old[:-offset]
        b[offset:] = a_old[offset:] * b_old[:-offset] + b_old[offset:]
        offset *= 2
    return a, b


def convolution(u, a, b, c):
    """Scalar input, diagonal time-invariant SSM, zero initial state."""
    k = (a[None, :] ** np.arange(len(u))[:, None]) @ (b*c)
    return np.convolve(u, k)[:len(u)]


def recall_probe(seed=47, n=200):
    """Constructed scalar signs with distractors; no learned model or NLP."""
    rng = np.random.default_rng(seed)
    rows = []
    for gap in (8, 32, 128, 512):
        hits = dict(fixed=0, selective=0, window16=0)
        abstain = 0
        for _ in range(n):
            target = rng.choice([-1., 1.])
            noise = rng.choice([-1., 1.], size=gap)
            u = np.r_[target, noise]
            fixed = recurrent(np.full((len(u),1), .9), u[:,None])[1][0]
            # Oracle marker on the first token, hold state through distractors.
            a = np.ones((len(u),1)); a[0] = 0
            b = np.zeros_like(a); b[0] = target
            sel = recurrent(a,b)[1][0]
            hits['fixed'] += int(np.sign(fixed)==target)
            hits['selective'] += int(np.sign(sel)==target)
            if len(u) <= 16: hits['window16'] += 1
            else: abstain += 1
        rows.append(dict(gap=gap,n=n,**hits,window_abstain=abstain))
    return rows


def main():
    rng = np.random.default_rng(47)
    u = rng.normal(size=127); rate = np.array([0., .01, .1, 1.]); c=np.array([.1,.3,-.2,.8])
    a,b = discretise(rate,.25)
    aa=np.broadcast_to(a,(len(u),len(a))); bb=u[:,None]*b
    h,last=recurrent(aa,bb); p,q=prefix_scan(aa,bb)
    result=dict(numpy=np.__version__,seed=47,convolution_max_abs=float(np.max(np.abs(h@c-convolution(u,a,b,c)))),scan_max_abs=float(np.max(np.abs(h-q))),recall=recall_probe())
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
