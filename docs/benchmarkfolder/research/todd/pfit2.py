import json, math, numpy as np
D='/tmp/claude-1134/-shared-external-madloop-onia/08f1958f-d7c5-43a5-add8-94d4dd9594a6/scratchpad/todd/'
a=json.load(open(D+'res_qscan2_+1.json')); b=json.load(open(D+'res_qscan2_-1.json'))
L=math.log
BASES = {
 '1/q,lnq/q,1..q3': [lambda q: q**-1, lambda q: L(q)/q, lambda q: 1., lambda q: q, lambda q: q*q, lambda q: q**3],
 '1/q,lnq/q,1..q2': [lambda q: q**-1, lambda q: L(q)/q, lambda q: 1., lambda q: q, lambda q: q*q],
 '+lnq':            [lambda q: q**-1, lambda q: L(q)/q, lambda q: L(q), lambda q: 1., lambda q: q, lambda q: q*q, lambda q: q**3],
 '+q lnq':          [lambda q: q**-1, lambda q: L(q)/q, lambda q: 1., lambda q: q, lambda q: q*L(q), lambda q: q*q, lambda q: q**3],
}
for i in ('0','1'):
    ra=a[i]; rb=b[i]
    thr=(ra[0][1]-ra[0][2])/2
    q=np.array([x[0] for x in ra[1:]])
    y=np.array([((x[1]-x[2])+(z[1]-z[2]))/4 for x,z in zip(ra[1:],rb[1:])])
    print('p%s odd threshold %+.10e' % (i,thr))
    for name,B in BASES.items():
        for qmax in (0.15,0.05,0.02):
            sel=q<=qmax*1.0001
            A=np.array([[b_(x) for b_ in B] for x in q[sel]]); s=np.abs(A).max(axis=0)
            c,*_=np.linalg.lstsq(A/s,y[sel],rcond=None); c=c/s
            res=np.max(np.abs(A@c-y[sel])/np.maximum(np.abs(y[sel]),1.))
            ic=[k for k,b_ in enumerate(B) if b_(2.)==1.][0]
            print('   %-16s q<=%-5g n=%2d const %+.8e rel %.1e  (1/q %+.6e, lnq/q %+.6e) resid %.1e'%(
                name,qmax,sel.sum(),c[ic],abs(c[ic]/thr-1),c[0],c[1],res))
