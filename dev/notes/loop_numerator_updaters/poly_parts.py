import sys,re
for f in sys.argv[1:]:
    c={};tot=0
    for l in open(f):
        m=re.match(r'\s*([\d.]+)%\s+(\d+)\s+(\S+)\s+\[.\]\s+(.*)',l)
        if not m: continue
        p,dso,s=float(m[1]),m[3],m[4]
        if re.search(r'printf|divrem|digit|fwrite|xsputn|check_sa|__mpn|strlen|mempcpy|strchr',s+dso): k='check program (printing), left out'
        elif '_P0_' in dso:
            k='UPDATE' if '_UPDATE<' in s else 'TERMINAL' if '_TERMINAL<' in s else 'loop vertex' if re.search(r'madmatrix::\w+L\d\w*_\d<',s) else 'tree vertices' if re.search(r'madmatrix::(FFV|VVV|[ioxs]xxx|[iov]xxx)',s) else 'kernel: loop_part, closings' if re.search(r'KernelPage|LoopNumerator',s) else 'P0 other: '+s[:40]
        else: k='reduction, glue'
        c[k]=c.get(k,0)+p
    t=sum(v for k,v in c.items() if 'left out' not in k)
    print('==',f.split('/')[-1], 'left out %.1f'%sum(v for k,v in c.items() if 'left out' in k))
    for k,v in sorted(c.items(),key=lambda x:-x[1]):
        if 'left out' not in k and v/t>.002: print('   %-45s %5.1f%%'%(k,100*v/t))
