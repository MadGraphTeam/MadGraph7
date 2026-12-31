# perf_parts.py <directory of perf.sh>: the time of the reduction by part, from the module of the function itself (not of its generic arguments)
import re,sys,glob
R=[('algebra, vector engine',r'5lanes6engineNt\w{2,4}_6Engine|5lanes4subs|5lanesNt|5lanes'),('numerator at the cuts',r'4fast4simd|4fast11tensor|4fast6tensor'),('algebra, scalar engine',r'4fast\d'),
('cache of masters, lookups',r'15madloop_ninjars5cache|5cache6key_of'),('masters computed',r'6native|oneloop_native|14transcendental|mpfr|dilog'),
('copies (memmove, memset)',r'memmove|memset|memcpy'),('the replay itself',r'std::vector|matrix|replay'),('intrinsics called as functions',r'core_arch'),('bridge',r'madloop_ninjars')]
def kind(s):
    if re.search(r'5lanes',s) and re.search(r'6Tensor',s): return 'numerator at the cuts'
    if re.search(r'5lanes',s): return 'algebra, vector engine'
    if re.search(r'logf32x|hypot|log@|atan|libm',s): return 'libm (mostly the masters)'
    first=[(m.start(),i,a) for i,(a,r) in enumerate(R) for m in [re.search(r,s)] if m]
    return min(first)[2] if first else 'other'
for f in sorted(glob.glob(sys.argv[1]+'/*.all')):
    t={};o=[]; us=re.search(r'median ([\d.]+)',open(f[:-4]+'.log').read())
    if not us: continue
    us=float(us[1])
    for l in open(f):
        m=re.match(r'\s*([\d.]+)%\s+(.*)',l)
        if m: k=kind(m[2]); t[k]=t.get(k,0)+float(m[1]); o+=[m[0][:90]]*(k=='other')
    print(f.split('/')[-1][:-4],'%.2f us/integral |'%us,' | '.join('%s %.2f'%(k,v*us/100) for k,v in sorted(t.items(),key=lambda x:-x[1])))
    if '-v' in sys.argv: print('   ',o[:12])
