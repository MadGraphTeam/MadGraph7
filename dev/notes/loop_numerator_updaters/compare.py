# relative differences of two dumps (raw doubles), event by event values
import sys,struct,glob,os
d=sys.argv[1]
for b in ('proto','proto256'):
    for p in ('uu','ddg','ggttg'):
        f=lambda v:'%s/%s/%s.%s.off.bin'%(d,b,p,v)
        if not os.path.exists(f('F3')): continue
        A=open(f('F3'),'rb').read(); a=struct.unpack('%dd'%(len(A)//8),A)
        for v in ('N','N2'):
            B=open(f(v),'rb').read(); x=struct.unpack('%dd'%(len(B)//8),B)
            r=sorted(abs(i-j)/max(abs(i),abs(j)) if i!=j else 0. for i,j in zip(a,x))
            n=len(r); print(b,p,v,len(a)==len(x),n,'median %.1e 99%% %.1e 99.9%% %.1e max %.1e'%(r[n//2],r[int(.99*n)],r[int(.999*n)],r[-1]))
