#!/usr/bin/env python3
"""Repeatability of stage-two executables at fixed work, with two pass orders.

The default uses the archived pass timings in data/. Use --archive PATH to
refresh from PATH/studies/paired_timing and verify against full receipts.
All plots use 12 worker blocks per process, regardless of host multiplicity.
"""
import argparse,itertools,math,sys
from pathlib import Path
from collections import Counter
from first_folding import DATA,require,write,read,save,plt,np,mpl,GREEN,RUST,BLUE,MID,LIGHT,INK
mpl.rcParams['svg.hashsalt']='MG7-paired-timing'
LABELS={'z':r'$Z$','wpj':r'$W^+j$','tt':r'$t\bar{t}$'}
METHODS=('df','rf','rb')
CLOCKS=('elapsed','cpu','generator')
INS=DATA/'first_timing_passes.csv'
OUT=DATA/'first_timing.csv'
def estimate(raw):
    tables=[];points={}
    require(len(raw)==324 and len({int(r['host_id']) for r in raw})==12)
    slots={};positions={}
    for k,c in itertools.product(LABELS,CLOCKS):
        items=[r for r in raw if r['process']==k and r['timer']==c]
        blocks=sorted(set(int(r['slot']) for r in items))
        require(blocks==list(range(tuple(LABELS).index(k),36,3)))
        x=np.empty((12,3,2))
        host=[];order=[]
        for j,b in enumerate(blocks):
            records=[q for q in items if int(q['slot'])==b]
            h,={int(q['host_id']) for q in records}
            require(h==slots.setdefault(b,h) and len(records)==3)
            ids=tuple(int(q['order']) for q in sorted(records,key=lambda q:METHODS.index(q['method'])))
            require(set(ids)=={1,2,3} and ids==positions.setdefault(b,ids))
            host.append(h);order.append(ids)
            for i,m in enumerate(METHODS):
                r,=[q for q in records if q['method']==m]
                a=float(r['first_s']);z=float(r['reverse_s'])
                require(a>0 and z>0 and math.isclose(float(r['time_s']),math.sqrt(a*z)))
                require(math.isclose(float(r['reverse_minus_first_log']),math.log(z/a),abs_tol=1.e-14))
                x[j,i]=[a,z]
        require(len(set(order))==6 and set(Counter(order).values())=={2})
        h=np.asarray(host);t=np.log(x).mean(axis=2);v=np.cov(t.T)
        if c=='elapsed':points[k]=100*(t-t.mean(axis=0))
        for i,j in ((1,0),(2,0),(2,1)):
            q=np.sqrt(np.prod(x[:,i]/x[:,j],axis=1))
            log=np.log(q)
            scatter=v[i,i]+v[j,j]
            require(math.isclose(log.var(ddof=1),scatter-2*v[i,j]))
            hv=[log[h==a].mean() for a in sorted(set(host))]
            reversal=np.log(x[:,i,1]/x[:,i,0])-np.log(x[:,j,1]/x[:,j,0])
            leave=[]
            for name in set(host):
                zz=t[h!=name]
                av=zz[:,i]-zz[:,j]
                leave.append([np.exp(av.mean()),av.std(ddof=1),math.hypot(zz[:,i].std(ddof=1),zz[:,j].std(ddof=1))])
            loo={f'omit_host_{name}_{tag}':get(np.asarray(leave)[:,idx])
                 for idx,name in enumerate(('ratio','sd','quadrature'))
                 for tag,get in (('min',min),('max',max))}
            tables.append(dict(process=k,timer=c,value=METHODS[i]+'_over_'+METHODS[j],
                hosts=len(hv),geometric_mean=np.prod(q)**(1/12),sd_log=np.sqrt(scatter-2*v[i,j]),
                independent_sd_log=np.sqrt(scatter),equal_host_geomean=np.exp(np.mean(hv)),
                reverse_change_pct=100*np.expm1(reversal.mean()),**loo))
    return tables,points

def figure(points):
    fig,axs=plt.subplots(1,3,figsize=(7.1,2.25),sharey=True)
    fig.subplots_adjust(left=.078,right=.983,top=.844,bottom=.294,wspace=.135)
    names=(r'$\Delta$, 4 sites',r'$\Delta_r$, 4 sites',r'$\Delta_r$, 32 sites + KL')
    for ax,k in zip(axs,LABELS):
        ax.axhline(0,lw=.85,color=MID)
        ax.grid(axis='y')
        for i,(name,color,s) in enumerate(zip(names,(BLUE,RUST,GREEN),('o','s','^'))):
            ax.plot(np.arange(1,13),points[k][:,i],marker=s,ms=3.9,label=name,
                    mfc=color if i==2 else 'white',mew=.9,color=color,lw=.85)
        ax.set_xticks((1,4,8,12))
        ax.set_title(LABELS[k],fontsize=10,pad=5)
    ax=axs[0]
    ax.set_ylabel('Log time shift × 100',labelpad=2,fontsize=8.5)
    fig.text(.079,.031,'Block within process',fontsize=8.35,color=INK)
    fig.legend(*ax.get_legend_handles_labels(),ncol=3,loc='lower right',columnspacing=1.2,fontsize=8.35)
    save(fig,'first_timing')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path)
    a=ap.parse_args().archive
    if a:
        a=a.resolve()
        sys.path.insert(0,str(a/'dashboard'))
        import timing_results as t
        d=t.read(a/'studies/paired_timing')
        raw=d['passes']
    else:raw=read(INS)
    stats,points=estimate(raw)
    if a:
        for row in stats:
            old,=[r for r in d['summary'] if all(row[f]==r[f] for f in ('process','timer','value'))]
            for f in list(row)[3:]:
                if f.startswith("omit_"):continue
                require(math.isclose(float(row[f]),float(old[f]),abs_tol=1.e-11,rel_tol=1.e-10),row,f)
        write(INS,raw)
    write(OUT,stats);figure(points)
    print(len(stats),'elapsed, CPU and native timing ratios checked')
if __name__=='__main__':main()
