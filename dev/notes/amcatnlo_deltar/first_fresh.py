#!/usr/bin/env python3
"""Plot fresh, independent samples for the fixed and adaptive folding pilots.

Without arguments, read the stored compact tables. Use --archive to check
the full event-free reconstruction against the primary sample archive.
"""
import argparse,math,sys
from pathlib import Path
from first_campaign import close,unique
from first_folding import read,write,save,mpl,plt,np,require,DATA,INK,MID,BLUE,GREEN,RUST
mpl.rcParams['svg.hashsalt']='MG7-physical-allocation'
FILES=('rates','differences','tests','budgets','focus')
KEYS=('bb','wpj')
LABELS={'pilot32':'Pilot 32','suite32':'Suite 32','pilot64':'64','adaptive':'Variable'}
def path(k):return DATA/('first_fresh_'+k+'.csv')
def fetch(archive):
    sys.path.insert(0,str(archive/'dashboard'))
    import physical_results
    s=physical_results.read(archive/'studies/physical',archive)
    return {k:s[k] for k in FILES}

def verify(data,partial=False):
    r=unique(data['rates'],('process','sample'))
    expect={(k,m) for k in KEYS for m in LABELS if (m!='adaptive' or k=='wpj')}
    require((set(r)<=expect if partial else set(r)==expect))
    for tag in ('seed','shower_seed'):
        require(len({a[tag] for a in r.values()})==len(r),'seeds')
    for (k,m),a in r.items():
        n,x=int(a['events']),int(a['all_neg'])
        require(n==(30000 if k=='bb' else 50000) and 0<=x<n/2)
        close(100*x/n,a['raw_pct'])
        close(n*(1-2*x/n)**2,a['effective_events'])
        close(float(a['clip_pct'])-float(a['pre_pct']),a['clip_shift_pp'])
        for stage,total in [('seconds_per_effective',3600*float(a['worker_h'])),
                            ('generation_s_per_effective',float(a['generate_s']))]:
            close(total/float(a['effective_events']),a[stage])
    if not partial:
        q,=[z for z in data['budgets'] if int(z['stage'])==2]
        n=int(q['allocations']);x=np.array([int(q['calls_'+str(i)]) for i in (16,32,64)])
        require(x.sum()==n>0 and (x>=0).all())
        close(x@np.array([16,32,64])/n,q['mean_sites_per_allocation'])
        require(len(data['focus'])==18 and sum(z['reference']=='suite32' for z in data['focus'])==6)
    contrasts=unique(data['differences'],('process','reference','candidate'))
    checks=unique(data['tests'],('process','reference','candidate','id'))
    require(len(contrasts)==(2 if partial else 9) and set(contrasts)=={x[:3] for x in checks})
    out=[]
    for (k,ref,m),v in contrasts.items():
        a,b=r[k,ref],r[k,m]
        c=dict(process=k,reference=ref,sample=m)
        for quantity,err in [('I_pb','dI_pb'),('pre_pct','pre_se_pct')]:
            d=float(b[quantity])-float(a[quantity])
            e=math.hypot(float(a[err]),float(b[err]))
            close(d,v[quantity+'_diff']);close(e,v[quantity+'_diff_se'])
            if e>0:close(d/e,v[quantity+'_z'])
        c.update(gap=v['pre_pct_diff'],se=v['pre_pct_diff_se'],pull=v['I_pb_z'])
        for key,f in [('total','seconds_per_effective'),('gen','generation_s_per_effective')]:
            c[key]=float(b[f])/float(a[f]);close(c[key],v[f+'_ratio'])
        for name,col in [('absolute','p'),('shape','shape_p')]:
            group=[row for key,row in checks.items() if key[:3]==(k,ref,m) and row[col]]
            test=sorted(group,key=lambda row:float(row[col]))
            require(len(test)>0)
            peak=0.;num=0
            for j,row in enumerate(test):
                p=float(row[col]);require(0<=p<=1.)
                peak=max(peak,min(1.,p*(len(test)-j)))
                require(math.isclose(peak,float(row[col+'_holm']),rel_tol=1e-8,abs_tol=1e-280))
                num+=int(peak<.05)
            c[name+'_flags']=num;c[name+'_count']=len(test)
            c[name+'_min']=test[0][col+'_holm']
        out.append(c)
    return out

def draw(rates):
    d=unique(rates,('process','sample'))
    fig,axes=plt.subplots(1,2,figsize=(7.15,2.75))
    for k,ax,t in zip(KEYS,axes,[r'$b\bar b$',r'$W^+ j$']):
        ids=[s for s in LABELS if (k,s) in d]
        ax.set_title(t,loc='left',pad=5)
        ax.grid(axis='x',ls=':',lw=.6,color=MID)
        ax.set_yticks(np.arange(len(ids)),[LABELS[i] for i in ids])
        ax.tick_params(axis='y',length=0)
        ax.set_ylim(len(ids)-.54,-.57)
        ax.set_xlabel('Negative fraction (%)')
        for j,(field,error,lab,col,marker) in enumerate([
             ('pre_pct','pre_se_pct','Before clipping',BLUE,'o'),
             ('clip_pct','clip_se_pct','Bound applied',RUST,'s'),
             ('raw_pct',None,'Written',GREEN,'D')]):
            def x(name):return [float(d[k,s][name]) for s in ids]
            ax.errorbar(x(field),np.arange(len(ids))+.21*(j-1),xerr=x(error) if error else None,
                        label=lab,ls='none',marker=marker,color=col,ms=3.75,lw=.95,capsize=1.8)
        ax.margins(x=.08)
    fig.subplots_adjust(left=.115,right=.975,top=.755,bottom=.185,wspace=.45)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,fontsize=8.4,handletextpad=.25)
    save(fig,'first_fresh')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path)
    a=p.parse_args().archive
    data=fetch(a.resolve()) if a else {k:read(path(k)) for k in FILES}
    out=verify(data)
    if a:
        for k in FILES:write(path(k),data[k])
    write(path('summary'),out)
    draw(data['rates'])
    for r in out:
        if r['reference']=='suite32':print(r)
