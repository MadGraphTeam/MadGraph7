import sys,re,json
from collections import Counter,defaultdict
d=sys.argv[1]
t=json.load(open(d+'/perf_trace.json'));run=0.
for row in t['host']:
    for lane in row['lanes']:
        r=lane.get('running') or {}
        run+=sum(r.get('dur') or [e-s for s,e in zip(r.get('start',[]),r.get('end',[]))])/1e6
R=[ # first match on the leafward stack
('collier',r'_cll|collier'),
('quad rescue',r'dd_real|Quad|LoopRescue|_qp_|quadNinja|mp_'),
('Ninja: tensor numerator',r'TensorNumerator|_ten(;|$)|ninja_tensor|evaluate_smat|TensorNum'),
('OneLOop scalar integrals',r'avh_olo'),
('Ninja: integral cache/hash',r'HashTable|clearIntegralCache|AvHOneLoop'),
('Ninja: rest of reduction',r'ninja::'),
('C++ numerator (MadMatrix)',r'LoopNumerator|madmatrix::(FFV|VVV|VVVV|[A-Z0-9_]+(_UPDATE|_TERMINAL|<))|KernelPage|UmamiLoop'),
('Virtual glue (reduce, pass, stability)',r'double_reductions'),
]
V=re.compile(r"madmatrix::loop|LoopNumerator|ninja|avh_olo|_cll|collier|ml5_|LoopUmami")
tot=Counter();c=defaultdict(Counter);g=0;un=Counter()
for l in open(d+'/perf.folded'):
    s,_,n=l.rstrip().rpartition(' ');n=float(n);g+=n
    if 'madevent_mintMC' not in s or not V.search(s): continue
    ph=s.split(';')[0]
    for k,r in R:
        if re.search(r,s): break
    else: k='other';un[s[-160:]]+=n
    # libm under ninja counted by caller already
    c[ph][k]+=n;tot[k]+=n
f=run/g;v=sum(tot.values())
print('CPU s %.0f  virtual %.0f s = %.1f%%'%(run,v*f,100*v/g))
for k,n in tot.most_common(): print('%-42s %7.0f s %5.1f%% of virtual %5.1f%% of run   '%(k,n*f,100*n/v,100*n/g),{p.strip('[]')[:12]:round(100*x[k]/sum(x.values()),1) for p,x in c.items() if sum(x.values())*f>20})
print({p:round(sum(x.values())*f) for p,x in c.items()})
for k,n in un.most_common(5): print('   other',n,k)
