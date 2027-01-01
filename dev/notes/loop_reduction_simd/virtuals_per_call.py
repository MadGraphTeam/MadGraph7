import os,re,sys,collections
R=re.compile(r"prefetch: recorded (\d+), taken (\d+), unused (\d+), evaluated alone (\d+), library calls (\d+), library CPU s +([\d.]+) of +([\d.]+)")
seen=set()
for root in sys.argv[1:]:
    agg=collections.defaultdict(lambda:[0]*7); hist=collections.Counter()
    for d,ds,fs in os.walk(root):
        for f in fs:
            if not f.startswith("log"): continue
            p=os.path.join(d,f)
            if os.path.islink(p): continue
            try: t=open(p,errors="ignore").read()
            except OSError: continue
            for m in R.finditer(t):
                k=(f,m.group(0))
                if k in seen: continue
                seen.add(k)
                r,s,u,a,c=map(int,m.groups()[:5]); x=agg[f if len(f)<16 else f[:15]]
                for i,v in enumerate((r,a,c,float(m.group(6)),float(m.group(7)),1)): x[i]+=v
                if c: hist[min(16,int(r/c))]+=r
    print("==",root)
    for f,x in sorted(agg.items()): print("  %-16s jobs %4d recorded %9d alone %8d calls %8d -> %.2f per call; lib CPU %.0f of %.0f = %.1f%%"%(f,x[5],x[0],x[1],x[2],x[0]/max(1,x[2]),x[3],x[4],100*x[3]/max(1e-9,x[4])))
    print("  share of recorded virtuals by job mean per call:",sorted(hist.items()))
