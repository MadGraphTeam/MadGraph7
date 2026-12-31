import sys,re,json
from collections import Counter,defaultdict
d=sys.argv[1]
t=json.load(open(d+'/perf_trace.json'));run=0.
for row in t['host']:
    for lane in row['lanes']:
        r=lane.get('running') or {}
        run+=sum(r.get('dur') or [e-s for s,e in zip(r.get('start',[]),r.get('end',[]))])/1e6
R=[
('rescue / COLLIER / Ninja',r'_cll|collier|ninja::|avh_olo|LoopRescue'),
('masters: kernels (oneloopmaster)',r'oneloop_native|oneloopmaster|symbolica::transcendental|dilog|oneloop'),
('masters: cache lookup',r'madloop_ninjars::cache'),
('NinjaRS numerator: SIMD sweeps',r'fast::simd|tensor_simd'),
('NinjaRS numerator: scalar tensor',r'fast::tensor'),
('NinjaRS cut bases, spinors, solutions',r'bases_x2|geometry|Spinor'),
('NinjaRS subtractions',r'subtractions'),
('NinjaRS bubble stage',r'bubbles'),
('NinjaRS engine: box/triangle/tadpole stage, rational',r'fast::engine|ninjars::'),
('bridge and Fortran shim',r'madloop_ninjars|madmatrix_ninjars|mninjars'),
('C++ numerator (MadMatrix)',r'LoopNumerator|KernelPage|UmamiLoop|madmatrix::(FFV|VVV|VVVV|[A-Z0-9]+_)'),
('Virtual glue (reduce, queue, pass)',r'madmatrix::loop|double_reductions'),
]
V=re.compile(r"madmatrix::loop|LoopNumerator|ninjars|ninja::|oneloop|avh_olo|_cll|symbolica|LoopUmami")
tot=Counter();g=0;un=Counter();leafs=defaultdict(Counter)
for l in open(d+'/perf.folded'):
    s,_,n=l.rstrip().rpartition(' ');n=float(n);g+=n
    if 'madevent_mintMC' not in s or not V.search(s): continue
    fr=s.split(';')
    k=None
    for f in reversed(fr): # leaf first, then callers
        for kk,r in R:
            if re.search(r,re.sub(r'::<.*','',f) if 'fast::engine' in f else f): k=kk;break
        if k: break
    k=k or 'other'; tot[k]+=n; leafs[k][fr[-1][:90]]+=n
f=run/g;v=sum(tot.values())
print('CPU s %.0f  virtual %.0f s = %.1f%%'%(run,v*f,100*v/g))
for k,n in tot.most_common(): print('%-54s %6.0f s %5.1f%% virt %5.1f%% run  %s'%(k,n*f,100*n/v,100*n/g,[(a[:48],round(100*b/v,1)) for a,b in leafs[k].most_common(4)] if '-l' in sys.argv else ''))
