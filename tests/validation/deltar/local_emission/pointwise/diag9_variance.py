"""v9 diagnostic. Per-point variance of the signed NLO estimate with and without the shared
shift (B and C records only)."""
import gzip, sys, numpy as np
for path in sys.argv[1:]:
    n=[]; m=[]; cur=None
    with gzip.open(path,'rt') as fh:
        for line in fh:
            t=line[0]
            if t=='P':
                if cur: n.append(cur[0]); m.append(cur[1])
                cur=[0.0,0.0]
            elif t=='B':
                cur[0]+=float(line.split()[5])
            elif t=='C':
                cur[1]+=float(line.split()[15])
    if cur: n.append(cur[0]); m.append(cur[1])
    n=np.array(n); m=np.array(m)
    print(path, len(n), 'mean N %.5g +- %.3g'%(n.mean(), n.std()/len(n)**.5), 'mean N+moved %.5g +- %.3g'%((n+m).mean(), (n+m).std()/len(n)**.5), 'var ratio %.3f'%((n+m).var()/n.var()), 'corr(N,moved) %.3f'%np.corrcoef(n,m)[0,1])
