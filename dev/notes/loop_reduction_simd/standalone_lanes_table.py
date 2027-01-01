import re,sys,os
from statistics import median
d=sys.argv[1] # a results directory of standalone_lanes*.sbatch
V=['T.off','A.off','A.m4','A.m8','B.off','B.m4','B.m8']
def rd(f):
    out={};mode=None
    for l in open(f):
        if l.startswith('Sum over'): mode='sum'
        elif l.startswith('Helicity ') and '(' in l: mode='one'
        elif mode and re.match(r'^ +\d+ +\d+ ',l): v=l.split(); out[mode,int(v[0])]=[float(x) for x in v[2:]]
    return out
for m in ('one','sum'):
  for c,name in ((0,'total'),(2,'reduction')):
    print('==',m,name,'us per event; factor against T.off; range over the rounds %')
    for p in ('uu','ddg','ggttg'):
      R={v:[rd(f) for r in '123' for f in ['%s/%s.%s.%s'%(d,p,v,r)] if os.path.exists(f)] for v in V}
      for v in V:
        R[v]=[r for r in R[v] if ('one',32) in r]
        if not R[v]: continue
        row=[]
        for n in (1,2,4,8,32):
          x=[r[m,n][c] for r in R[v]]; t=median(r[m,n][c] for r in R['T.off'])
          row.append('%8.5g x%.2f (%3.1f)'%(median(x),t/median(x),100*(max(x)-min(x))/median(x)))
        print('%-6s %-6s %d '%(p,v,len(R[v])),' '.join(row))
