#!/usr/bin/env python3
"""Six independent Z matching and continuation variations. Rebuild from the
small CSVs or pass --archive to read a verified studies/variation archive."""
import sys,argparse,math,itertools
from pathlib import Path
from first_campaign import unique,close
from first_folding import DATA,plt,mpl,np,read,write,save,require,GREEN,RUST,BLUE,MID,LIGHT,INK
mpl.rcParams['svg.hashsalt']='MG7-Z-split-resolution'
ARMS=['nominal','rlo','rhi','plo','phi','k2','dip']
TITLES=['Production','Cap 1.25','Cap 2','ISR 1.6 GeV','ISR 2.5 GeV','Double intensity','Directed scales']
REG=['0_6','10_56'];STAGES=['hard','shower','migration']
FILES=['inclusive','rates','contrasts','covariance','starts']
def file(k):return DATA/('first_variations_'+k+'.csv')
def subset(d):
    return {key:([r for r in d[key] if r['region'] in REG and r['unit']=='pb'] if key in ('rates','contrasts','covariance') else d[key]) for key in FILES}
def fetch(a):
    sys.path.insert(0,str(a/'dashboard'))
    import variation_results as sr
    d=a/'studies/variation'
    _,starts,_,_=sr.read(d,a)
    return subset({k:read(d/(k+'.csv')) if k!='starts' else starts for k in FILES})
def verify(d,arms):
    base=unique(d['inclusive'],['arm'])
    starts=unique(d['starts'],['arm','category'])
    full=unique(d['rates'],['region','stage','arm'])
    diff=unique(d['contrasts'],['region','stage','arm'])
    cov=unique(d['covariance'],['region','stage','arm','other'])
    require(len(base)==len(arms) and len(full)==6*len(arms) and len(diff)==6*(len(arms)-1))
    require(len(cov)==4*len(arms)**2 and len(starts)==3*len(arms))
    family=[];audit=[]
    for k in arms:
        b=base[k,]
        require(0<=int(b['negative'])<=100000 and 0<=int(b['over'])<=100000)
        def count(col):return sum(int(starts[k,c][col]) for c in ('S0','W','F'))
        require(count('events')==100000 and count('scale_excess')==0)
        v=count('inputs_tighter')
        require(v==0 or k=='dip')
        if k!='nominal':
            close(b['pull'],(float(b['I_pb'])-float(base['nominal',]['I_pb']))/math.hypot(float(b['dI_pb']),float(base['nominal',]['dI_pb'])))
        row=dict(arm=k,name=TITLES[ARMS.index(k)],tighter=v,pull=b['pull'],negative=b['negative'],over=b['over'])
        for win in REG:
            h,y,m=(full[win,s,k] for s in STAGES)
            close(float(y['rate'])-float(h['rate']),m['rate'])
            e,t,z=[float(r['se']) for r in (h,y,m)]
            require(abs(e-t)-1.e-8<=z<=e+t+1.e-8)
            for s,bins in zip(STAGES,[h,y,m]):
                value,sigma=float(bins['rate']),float(bins['se'])
                orig=full[win,s,'nominal'];a,u=[float(orig[x]) for x in ('rate','se')]
                if k!='nominal':
                    f=diff[win,s,k]
                    close(value-a,f['diff']);close(math.hypot(u,sigma),f['se'])
                    require(int(f['primary'])==(s=='shower'))
                    if a>5*u:
                        close(100*(value/a-1),f['relative_pct'])
                        close(100*math.hypot(sigma/a,value*u/a**2),f['relative_se_pct'])
                    if s=='shower':
                        p=math.erfc(abs((value-a)/math.hypot(sigma,u))/math.sqrt(2.))
                        require(math.isclose(p,float(f['p_value']),abs_tol=1.e-280,rel_tol=1.e-8))
                        family.append((p,float(f['p_holm'])))
                        row.update({win+'_'+col:f[col] for col in ('relative_pct','relative_se_pct','p_holm')})
                if s=='migration':continue
                D,dD=[float(bins[x]) for x in ('delta','delta_se')]
                close(value/D,bins['ratio']);close(math.hypot(sigma/D,value*dD/D**2),bins['ratio_se'])
                for l in arms:
                    other=full[win,s,l];c=cov[win,s,k,l];w=float(other['rate'])
                    close(D,other['delta']);close(dD,other['delta_se'])
                    diag=sigma**2 if k==l else 0.
                    close((diag+value*w*(dD/D)**2)/D**2,c['covariance'])
                    fixed='nominal' in (k,l)
                    close(0 if fixed else diag+u*u,c['diff_cov'])
                    close(0 if fixed else 10000*(diag+value*w*(u/a)**2)/a**2,c['relative_pct_cov'])
                    close(0 if fixed else 10000*(diag+u*u+(value-a)*(w-a)*(dD/D)**2)/D**2,c['shift_pp_cov'])
        if k!='nominal':audit.append(row)
    peak=0.
    for j,(p,adj) in enumerate(sorted(family)):
        peak=max(peak,min(1.,p*(len(family)-j)))
        require(math.isclose(peak,adj,abs_tol=1.e-280,rel_tol=1.e-8))
    print(len(family),'primary comparisons',sum(q<.05 for p,q in family),'Holm flags')
    return full,audit
def plot(d,arms=ARMS):
    rates,table=verify(d,arms)
    fig,axes=plt.subplots(1,2,figsize=(7.35,3.28),sharey=True)
    for ax,win,title in zip(axes,REG,['0–6 GeV','10–56 GeV']):
        ax.set_title(r'$p_{\rm T}(Z)$  '+title,loc='left')
        ax.axvline(0,color=MID,lw=.8);ax.grid(axis='x',ls=':')
        ax.spines[['bottom','left']].set_visible(False);ax.tick_params(axis='y',length=0)
        ax.set_yticks(range(len(arms)),TITLES[:len(arms)])
        ax.set_ylim(len(arms)-.4,-.62)
        for i in np.arange(.5,len(arms)-1):ax.axhline(i,color=LIGHT,lw=.4)
        values=[rates[win,'shower',k] for k in arms]
        mu=np.array([100*(float(x['ratio'])-1) for x in values])
        sigma=np.array([100*float(x['ratio_se']) for x in values])
        span=8.0
        lo=(-.4 if win=='0_6' else -7.6)
        ax.set_xlim(min(lo,min(mu-sigma)-.1),max(lo+span,max(mu+sigma)+.1))
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(2))
        ax.axvline(mu[0],color=BLUE,lw=.8,ls='--')
        ax.axvspan(mu[0]-sigma[0],mu[0]+sigma[0],color=BLUE,alpha=.06,ec='none')
        for i,(x,dx) in enumerate(zip(mu,sigma)):
            ax.errorbar(x,i,xerr=dx,ls='none',ms=4.4,marker='s' if not i else 'o',
                        color=GREEN if i else BLUE,lw=1.3,capsize=2.8)
    fig.subplots_adjust(left=.172,right=.987,bottom=.167,top=.865,wspace=.125)
    fig.text(.58,.012,'Change in showered rate from four-site Δ (%)',fontsize=9,color=INK,ha='center')
    save(fig,'first_variations')
    return table
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);a=p.parse_args()
    d=fetch(a.archive.resolve()) if a.archive else {k:read(file(k)) for k in FILES}
    audit=plot(d)
    if a.archive:
        for k,v in d.items():write(file(k),v)
    write(file('table'),audit)
