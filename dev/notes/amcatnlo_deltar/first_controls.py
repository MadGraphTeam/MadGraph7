#!/usr/bin/env python3
"""Check ISR controls at fixed KL and reproduce the pilot and independent comparisons.

Run without flags to use the embedded tables. Use --archive validation to
refresh the evidence with the independent reconstruction in the dashboard.
"""
import sys,math,argparse
from math import sqrt,hypot,erfc,comb
from pathlib import Path
from first_campaign import close,unique
from first_folding import DATA,require,read,write,save,plt,mpl,np,GREEN,BLUE,RUST,MID,LIGHT,INK
mpl.rcParams['svg.hashsalt']='MG7-KL-histories-ISR'
TAGS={'historical':('latboth','universal'),'repeat':('zero','nominal')}
FILES=['rates','counts','primary','differences','tests']
def filename(k):return DATA/('first_controls_'+k+'.csv')
def extract(a,partial):
    sys.path.insert(0,str(a/'dashboard'))
    import control_results as reader
    src=a/'studies/controls'
    values=reader.read(src,a)
    require(('repeat' in values) or partial)
    return {k:[dict(cohort=t,**row) for t in TAGS if t in values for row in read(src/t/(k+'.csv'))] for k in FILES}
def fisher(x,y):
    # Two-sided exact conditional test at fixed margins. Evaluate integer
    # weights before division to handle equiprobable tables correctly.
    a,b=x;c,d=y
    n=a+b+c+d;l=a+c;h=a+b
    def w(k):return comb(l,k)*comb(n-l,h-k)
    base=w(a)
    return sum(v for v in map(w,range(max(0,h+l-n),min(h,l)+1)) if v<=base)/comb(n,h)
def pair(q):
    t,l,r,a,b=[int(q[k]) for k in ('events','left_hits','right_hits','left_net','right_net')]
    require(l+r<=t and abs(a)<=l and abs(b)<=r and (l-a)%2==(r-b)%2==0 and a+b!=0)
    f=a/(a+b)
    se=sqrt(t*((1-f)**2*l+f*f*r)/(t-1))/abs(a+b)
    close(f,q['left_fraction']);close(se,q['se'])
    return f,se,(l,r),l==a and r==b
def check(data,partial):
    rates=unique(data['rates'],['cohort','process','sample'])
    prim=unique(data['primary'],['cohort','key'])
    dif=unique(data['differences'],['cohort','process'])
    counts=unique(data['counts'],['cohort','sample','level','low'])
    tabs=unique(data['tests'],['cohort','process','id'])
    tags=list(dict.fromkeys(r['cohort'] for r in data['rates']))
    require(tags==list(TAGS) or (partial and tags==['historical']))
    require(len(rates)==4*len(tags) and len(counts)==12*len(tags) and len(prim)==len(dif)==2*len(tags))
    comp=[]
    for t in tags:
        a,b=TAGS[t]
        delta={}
        for k in ('wpj','bb'):
            x,y=[rates[t,k,j] for j in (a,b)]
            require((x['isr_control'],y['isr_control'])==('0','3'))
            require(all(int(q['events'])==(30000 if k=='bb' else 50000) and int(q['sites'])==32 and q['folding']=='442'
                and float(q['density'])==1 for q in (x,y)))
            require(x['seed']!=y['seed'] and x['shower_seed']!=y['shower_seed'])
            if t=='repeat':require(int(x['seed'])=={'bb':918347,'wpj':919111}[k])
            row=dif[t,k]
            for f,s in [('I_pb','dI_pb'),('pre_pct','pre_se_pct'),('clip_pct','clip_se_pct')]:
                diff=float(y[f])-float(x[f]);se=hypot(float(x[s]),float(y[s]))
                close(row[f+'_diff'],diff);close(row[f+'_diff_se'],se);close(row[f+'_z'],diff/se)
            ts=[r for (name,proc,_),r in tabs.items() if (name,proc)==(t,k)]
            require(len(ts)>0 and all(row['reference']==a and row['candidate']==b for row in ts))
            snapshot=dict(cohort=t,process=k,off=x['pre_pct'],on=y['pre_pct'],
                          change=row['pre_pct_diff'],change_se=row['pre_pct_diff_se'],
                          reference=x['I_pb'],rate=row['I_pb_diff'],rate_se=row['I_pb_diff_se'])
            for prefix in ('','shape_'):
                pairs=sorted((float(r[prefix+'p']),float(r[prefix+'p_holm'])) for r in ts if r[prefix+'p'])
                peak=0
                for i,(pv,adj) in enumerate(pairs):
                    peak=max(peak,min(1.,(len(pairs)-i)*pv))
                    require(math.isclose(peak,adj,rel_tol=1.e-8,abs_tol=1.e-250))
                snapshot[prefix+'tests']=len(pairs)
                snapshot[prefix+'flags']=sum(adj<.05 for _,adj in pairs)
            comp.append(snapshot)
            if k=='wpj':
                s=prim[t,k];close(s['difference'],row['I_pb_diff']);close(s['se'],row['I_pb_diff_se'])
                delta[k]=erfc(abs(float(row['I_pb_z']))/sqrt(2.))
        for level in ['hard','shower']:
            for low in ['-2.0','-1.6','-6.0']:
                p,q=[counts[t,j,level,low] for j in (a,b)]
                x,s,h,pos=pair(p);y,u,l,pos2=pair(q)
                if level=='shower' and low=='-2.0':
                    diff=y-x;err=hypot(s,u)
                    delta['bb']=fisher(h,l) if pos and pos2 else erfc(abs(diff/err)/sqrt(2.))
                    m=prim[t,'bb']
                    close(m['difference'],diff);close(m['se'],err)
                    require(m['statistic']==('Fisher' if pos and pos2 else 'signed normal'))
                    print(t,'window counts',h,l,'left shift',diff,err,'within channels',float(q['corrected_left'])-float(p['corrected_left']))
        adj=0
        for j,(k,p) in enumerate(sorted(delta.items(),key=lambda kv:kv[1])):
            adj=max(adj,min(1.,(2-j)*p))
            close(prim[t,k]['p'],p);close(prim[t,k]['adjusted'],adj)
            print(t,k,'adjusted',adj)
    return tags,comp,prim,counts
def plot(data,partial=False):
    tags,comp,prim,counts=check(data,partial)
    fig,axes=plt.subplots(1,3,figsize=(7.35,2.33))
    for i,ax in enumerate(axes):
        ax.axvline(0,color=MID,zorder=0,lw=.7)
        ax.spines[['bottom','left']].set_visible(False)
        ax.grid(axis='x',ls=':')
        ax.set_ylim(1.9,-.84);ax.set_yticks([0,1],['Pilot','Repeat'] if not i else ['',''])
        ax.tick_params(axis='y',length=0)
        ax.set_title([r'$W^+j$ integral',r'$b\bar b$ left fraction',r'Negative fraction'][i],loc='left')
        ax.set_xlabel('On − off ('+('pb' if i==0 else 'percentage points')+')',fontsize=7.4)
        for j,t in enumerate(tags):
            if i<2:
                r=prim[t,('wpj','bb')[i]];scale=1 if i==0 else 100
                series=[(j,float(r['difference'])*scale,float(r['se'])*scale)]
            else:series=[(j+(l-.5)*.34,float(r['change']),float(r['change_se'])) for l,r in enumerate(v for v in comp if v['cohort']==t)]
            for l,(y,z,e) in enumerate(series):
                c=l if i==2 else i
                ax.errorbar(z,y,xerr=e,color=[GREEN,RUST][c],marker=['D','s'][c],ms=4,capsize=2,lw=.95,ls='none',
                            label=[r'$W^+j$',r'$b\bar b$'][c] if j==0 else None)
        ax.margins(x=.12)
    fig.legend(*axes[2].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.55,-.024))
    fig.subplots_adjust(left=.088,right=.981,top=.84,bottom=.34,wspace=.26)
    save(fig,'first_controls')
    return comp
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path);p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    d=extract(a.archive.resolve(),a.partial) if a.archive else {k:read(filename(k)) for k in FILES}
    table=plot(d,a.partial)
    if a.archive:
        for name,x in d.items():write(filename(name),x)
    write(filename('summary'),table)
