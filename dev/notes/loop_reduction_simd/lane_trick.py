# virtual trick with one decision per event, per full lane, and with the number of virtuals of a cohort rounded to full vectors: spread of the estimate and lane fill
import numpy as np
rng=np.random.default_rng(1); W=8; N=64; runs=40000
def sel(kind,f):
    if kind=='event': return rng.random((runs,N))<f
    if kind=='lane': return np.repeat(rng.random((runs,N//W))<f,W,axis=1)
    x=N*f/W; m=W*(np.floor(x)+(rng.random(runs)<x-np.floor(x))).astype(int)   # E[m]=N f, m a multiple of W
    return rng.random((runs,N)).argsort(1).argsort(1)<m[:,None]
for f in (.05,.12,.3):
    for mu in (0.,.1,.3,1.):
        out=[]
        for k in ('event','lane','rounded'):
            d=mu+rng.normal(size=(runs,N)); s=sel(k,f); est=(d*s/f).mean(1); n=s.sum(1); calls=np.ceil(n/W).sum()
            out.append('%s: mean %.3f, variance %.3f, fill %3.0f%%'%(k,est.mean(),est.var()*N*f,100*n.sum()/(W*calls)))
        print('f=%.2f mean residual/spread %.1f | '%(f,mu)+' | '.join(out))
