#!/usr/bin/env python3
"""Inclusive hard-event costs at fixed work.

Run without options next to the tracked tables, or supply --archive validation
to extract a completed paired study. --interim selects the sealed Z snapshot.
The latter option never fills missing results from an older production.
"""
import argparse, math, sys
from pathlib import Path
from first_folding import DATA, read, write, require, mpl, plt, np, save, BLUE, INK, RUST, GREEN, MID, LIGHT
mpl.rcParams['svg.hashsalt']='MG7-DR-budget'
TABLE=DATA/'first_budget.csv'
PRICES=DATA/'first_prices.csv'
ORDER=('z','wpj','tt')
METHODS=('mc','d','df','r','rf','rb','df8klbs')
EVENTS=dict(z=100000,wpj=50000,tt=65000)
NAMES=dict(z=r'$Z$',wpj=r'$W^+j$',tt=r'$t\bar t$')
LABELS=(r'MC@NLO',r'$\Delta$',r'$\Delta_4$',r'$\Delta_r$',r'$\Delta_{r,4}$',
        r'$\Delta_{r,32}$ + KL',r'$\Delta_8$ + KL + spreading')
COLORS=(MID,'#9C8651',BLUE,'#9675AD',GREEN,RUST,INK)
COSTS=(0.,1.,10.,100.)
HOURS=86400.

def near(left,right):
    require(math.isclose(float(left),float(right),rel_tol=3.e-10,abs_tol=8.e-12),left,right)

def extract(archive,interim):
    sys.path.insert(0,str(archive/'dashboard'))
    import budget_results
    root=archive/'studies'/'cost'/('snapshot-z' if interim else 'paired')
    records=budget_results.read(root)
    sub=root/('interim' if interim else 'final')
    scores={(r['process'],r['method'],float(r['downstream_s'])):r
            for r in read(sub/'scenarios.csv') if r['scheme']=='raw' and r['budget']=='24h'}
    out=[];prices=[]
    for k,methods,items,ab,active,total in records:
        for m in METHODS:
            row,c=methods[m]
            unit={q:row[q] for q in ('process','method','events','negative','setup_s','generate_s','worker_s',
                        'eta','sign_pct','over','s_per_effective')}
            unit.update(used=active,tables=total,lower=c['lower'],upper=c['upper'],
                        upper_one_sided95=c['upper_one_sided95'])
            for d in COSTS:
                unit['neff_'+str(int(d))]=scores[k,m,d]['N_eff']
            for g in ['channel','global']:
                yr,=[r for r in items if r['method']==m and r['scheme']==g]
                unit[g+'_eta']=yr['eta']
            out.append(unit)
        for r in ab:
            if r['budget'] not in ('native','asymptotic','24h'):continue
            prices.append({x:r[x] for x in ['process','budget','tolerance','crossing_s','status','lower_s','upper_s']})
    require(len(out)==(7 if interim else 21),'sample coverage')
    check(out,prices)
    write(TABLE,out);write(PRICES,prices)

def capacity(row,d,eta='eta'):
    return max(0.,HOURS-float(row['setup_s']))*float(row[eta])/(d+float(row['generate_s'])/int(row['events']))

def coefficients(row,budget,level,tol):
    # level +1 is the upper yield for this sample and -1 the lower yield.
    x=1-tol*level
    a=float(row['setup_s'])*x;g=float(row['generate_s'])*x/int(row['events'])
    eta=float(row['eta']) if not level else (1-2*float(row['lower' if level==1 else 'upper']))**2
    if budget=='native':return (eta,g+a/int(row['events']))
    if budget=='asymptotic':return (eta,g)
    require(budget=='24h',budget)
    return (eta*max(0.,HOURS-a),g)

def check(data,prices):
    keys=tuple(dict.fromkeys(r['process'] for r in data))
    require(keys in (ORDER,('z',)),'order',keys)
    require(len(prices)==9*len(keys) and len(data)==7*len(keys),'table size')
    out={}
    for k in keys:
        group={r['method']:r for r in data if r['process']==k}
        require(set(group)==set(METHODS),k)
        for m,r in group.items():
            n=int(r['events']);h=int(r['negative'])
            require(n==EVENTS[k] and 0<=h<n/2 and 0<=float(r['lower'])<=h/n<=float(r['upper'])<.5,k,m)
            require(0<=int(r['used'])<=int(r['tables'])==dict(z=4,wpj=12,tt=5)[k],k,m)
            a=int(r['setup_s']);b=int(r['generate_s'])
            require(a>0 and b>0 and a+b==int(r['worker_s']),k,m)
            near(r['eta'],(1.-2*h/n)**2)
            near(r['sign_pct'],100*h/n)
            near(r['s_per_effective'],(a+b)/n/float(r['eta']))
            if h==0:near(r['upper_one_sided95'],-math.expm1(math.log(.05)/n))
            for col in ['global_eta','channel_eta']:require(0<float(r[col])<=1.00000000001,k,m,col)
            for d in COSTS:near(r['neff_'+str(int(d))],capacity(r,d))
        p={(r['budget'],float(r['tolerance'])):r for r in prices if r['process']==k}
        require(set(p)=={(u,v) for u in ['24h','native','asymptotic'] for v in (0.,.1,.2)},k)
        for (budget,tol),r in p.items():
            def params(m,j):return coefficients(group[m],budget,j,tol)
            def diff(d,j):
                (a,b),(c,e)=params('rb',j),params('df8klbs',-j)
                return a/(b+d)-c/(e+d)
            (a,b),(c,e)=params('rb',0),params('df8klbs',0)
            x=(b*c-a*e)/(a-c) if a!=c else -1
            if x>=0 and a*c>0:near(x,r['crossing_s'])
            else:require(not r['crossing_s'],k,budget,'no physical crossing')
            # A separate membership test for each end and a logarithmic grid.
            if r['status'] in ('bounded','unbounded'):
                lo=float(r['lower_s']);hi=float(r['upper_s'] or 'inf')
                require(0<=lo<=hi,k,budget)
                for edge in (lo,hi):
                    if 0<edge<math.inf:
                        z=min(abs(diff(edge,j)) for j in [-1,1])
                        require(z<1e-7*max(1.,a/(edge+b),c/(edge+e)),k,edge)
                for d in (0.,*np.geomspace(1.e-5,1.e5,71)):
                    require((lo<=d<=hi)==(diff(d,-1)<=0<=diff(d,1)),k,budget,d)
            else:require(r['status'] in ('empty','infeasible','one_feasible'),k,budget)
        out[k]=group
    return out

def figure(groups):
    # A continuous projection. The vertical unit is the fraction of the largest yield at the same d.
    fig,axes=plt.subplots(1,len(groups),figsize=(7.25,2.72),squeeze=False,sharey=True)
    fig.subplots_adjust(left=.074,right=.982,top=.86,bottom=.355,wspace=.16)
    price=np.geomspace(.001,100,900)
    for j,(k,group) in enumerate(groups.items()):
        ax=axes[0,j]
        y=np.array([capacity(group[m],price) for m in METHODS])
        y=100*y/y.max(axis=0)
        ax.set_xscale('log')
        for i,(m,curve) in enumerate(zip(METHODS,y)):
            ax.plot(price,curve,color=COLORS[i],lw=1.55 if i in [2,4,5,6] else 1.18,
                    ls=[':',(0,(3,1.2)),'solid','-.','solid',(0,(4.5,1.55)),'solid'][i],
                    label=LABELS[i],clip_on=True)
        ax.set_ylim(0,104);ax.set_xlim(.001,100);ax.set_yticks([0,25,50,75,100])
        ax.set_xticks([.001,.01,.1,1,10,100],['.001','.01','.1','1','10','100'])
        ax.tick_params(axis='both',labelsize=8);ax.minorticks_off()
        ax.grid(axis='y',ls='-',lw=.6,color=LIGHT);ax.set_axisbelow(True)
        ax.set_title(NAMES[k],pad=3)
        if j==0:ax.set_ylabel('Relative yield (%)')
    fig.text(.52,.195,'Assumed downstream cost per event (worker seconds)',ha='center',fontsize=9)
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,ncol=7,loc='lower center',fontsize=8.4,handlelength=1.7,handletextpad=.45,columnspacing=1.18)
    save(fig,'first_budget')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path);p.add_argument('--interim',action='store_true')
    o=p.parse_args()
    if o.archive:extract(o.archive.resolve(),o.interim)
    groups=check(read(TABLE),read(PRICES));figure(groups)
    for k,g in groups.items():
        for d in COSTS:
            winners=[max(g,key=lambda m:capacity(g[m],d,q)) for q in ('eta','global_eta','channel_eta')]
            print(k,int(d),','.join(winners),round(capacity(g[winners[0]],d),2))
if __name__=='__main__':main()
