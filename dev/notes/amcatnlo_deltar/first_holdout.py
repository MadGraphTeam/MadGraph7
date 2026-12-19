#!/usr/bin/env python3
"""Rebuild the independent doubling study from the archived eight-row summary."""
import argparse,csv,math,sys
from pathlib import Path
from first_folding import mpl,plt,save,np,read,require,DATA,BLUE,INK,GREEN,RUST,MID,LIGHT
mpl.rcParams['svg.hashsalt']='MG7-DR-doubling'
FILE=DATA/'lattice_holdout.csv'
EXPECTED={32:(7,9),64:(39,9),128:(39,9),256:(167,137)}
NAMES={'bb':r'$b\bar b$','wpj':r'$W^+j$'}
COUNTS={'bb':52*288,'wpj':59*288}

def ingest(root):
    # Optional for a fresh extraction. Plotting the tracked CSV needs no website code.
    sys.path.insert(0,str(root/'dashboard'))
    import nested_results
    rows=nested_results.read(root/'studies/higher')
    FILE.write_bytes(nested_results.encode(rows))
    import precision_results
    target=DATA/'lattice_precision.csv'
    target.write_bytes(precision_results.read(root/'studies/loop_precision',root/'studies/higher'))

def precision(rows):
    a,b=([r for r in rows if r['arm']==tag] for tag in ('default','strict'))
    require(len(rows)==104 and len(a)==len(b)==52,'loop sample size')
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        require(int(x['slot'])==int(y['slot'])==i and x['first_code']==y['first_code']==y['later_code'],'point',i)
        require(x['later_code']=='211' and x['first_code'] in ('211','329'),'precision',i)
        for r in (x,y):
            require(abs(float(r['other']))<9.2e-14 and
                    abs(float(r['delta_signed'])-float(r['delta_virtual'])-float(r['other']))<1.e-18,'virtual',i)
    bad=[r for r in a if abs(float(r['midpoint']))>1.e-8]
    high=[r for r in a if float(r['convex'])>1.e-8]
    require(sum(t['first_code']=='329' for t in a)==22 and len(bad)==13 and len(high)==5,'counts')
    require(all(t['first_code']=='329' for t in bad+high),'rescues')
    require(max(float(r['midpoint_component']) for r in b)<1.32e-13 and
            max(float(r['convex']) for r in b)<5.37e-14,'tighter request')

def verify(rows):
    out={}
    for r in rows:
        k=r['process'];n=int(r['sites']);p=(k,n)
        require(p not in out and k in NAMES and n in EXPECTED,p)
        require(tuple(int(r[f]) for f in ('g1','g2','g3'))==(1,*EXPECTED[n]),p)
        require(int(r['proposals'])==COUNTS[k],p)
        v={q:float(x) for q,x in r.items() if q!='process' and x!=''}
        require(all(math.isfinite(x) for x in v.values()),p)
        require(0<v['pre_pct']<50 and min(v['pre_pct_se'],v['delta_pp_se'])>=0,p)
        require(0<v['top1_share']<=1 and 1<=v['count90']<=COUNTS[k] and v['cpu_ratio']>0,p)
        require(math.isclose(v['pre_pct'],100*v['negative_pb']/v['J_pb'],abs_tol=2e-12),p)
        require(math.isclose(v['I_pb'],v['J_pb']-2*v['negative_pb'],rel_tol=1.e-10),p)
        require(math.isclose(v['pre_pct'],sum(v[c+'_pct'] for c in 'SWF'),abs_tol=1e-10),p)
        require(0<=v['pre_pct_lo']<=v['pre_pct_hi'] and v['delta_pp_lo']<=v['delta_pp_hi'],p)
        if n!=32:
            for q in ('signed_fail','parts_fail','convex_fail','Ydiff'):
                require(0<=v[q]<=COUNTS[k] and v[q].is_integer(),q,p)
            require(v['gain_pp_se']>=0 and v['signed_residual_pct_se']>=0,p)
        out[p]=v
    require(len(out)==8,'incomplete study')
    for (k,n),v in out.items():
        b=out[k,32]
        require(b['cpu_ratio']==1 and b['delta_pp']==0,k)
        require(math.isclose(v['delta_pp'],v['pre_pct']-b['pre_pct'],abs_tol=1e-11),k,n)
    return out

def figure(values):
    fig,panels=plt.subplots(1,2,figsize=(7.14,2.8))
    fig.subplots_adjust(left=.112,right=.983,bottom=.27,top=.84,wspace=.31)
    for j,(ax,k) in enumerate(zip(panels,NAMES)):
        rows=[values[k,n] for n in EXPECTED]
        centers=np.array([r['pre_pct'] for r in rows])
        x=np.arange(4)
        cost=[r['cpu_ratio'] for r in rows]
        quotas=[int(r['count90']) for r in rows]
        top=np.array([r['pre_pct_hi'] for r in rows])
        bottom=np.array([r['pre_pct_lo'] for r in rows])
        ink=GREEN if j==0 else RUST
        ax.grid(axis='y');ax.set_xlim(-.45,3.45)
        ax.set_title(NAMES[k]+'    ·    '+f'{COUNTS[k]:,} proposals',fontsize=10,pad=8)
        if j==0:ax.set_ylabel('Negative weight (%)')
        if np.min(bottom)>0 and np.max(top)/np.min(bottom)>10:
            ax.set_yscale('log');ax.minorticks_off()
            from matplotlib.ticker import LogLocator,LogFormatterMathtext
            ax.yaxis.set_major_locator(LogLocator(base=10.,numticks=7))
            ax.yaxis.set_major_formatter(LogFormatterMathtext())
            ax.set_ylim(np.min(bottom)*.53,np.max(top)*2.15)
        else:
            spread=max(top)-min(bottom)
            ax.set_ylim(max(0.,min(bottom)-max(spread*.15,.025)),max(top)+max(spread*.3,.05))
        ax.vlines(x,bottom,top,color=ink,linewidth=1.25,zorder=2)
        for pos,end in zip(x,top):
            ax.plot([pos-.07,pos+.07],[end,end],color=ink,lw=1.15)
        for pos,end in zip(x,bottom):
            ax.plot([pos-.07,pos+.07],[end,end],color=ink,lw=1.15)
        ax.plot(x,centers,'o-',lw=1.1,ms=5.8,color=ink,zorder=4,mec='white',mew=.65)
        for pos,r,n,c in zip(x,rows,EXPECTED,cost):
            ax.text(pos,-.107,str(n),ha='center',va='center',transform=ax.get_xaxis_transform(),fontsize=9.0,color=INK)
            ax.text(pos,-.24,f'{c:.2f}×',ha='center',va='center',transform=ax.get_xaxis_transform(),fontsize=8.2,color=MID)
        ax.set_xticks([])
        if j==0:
            for y,s in ((-.107,'Sites'),(-.24,'CPU')):
                ax.text(-.066,y,s,ha='right',va='center',transform=ax.transAxes,weight='bold',fontsize=8.2,color=BLUE)
        ax.spines['bottom'].set_visible(False)
    save(fig,'first_holdout')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,help='Verified validation archive, including studies/higher')
    opt=ap.parse_args()
    if opt.archive:ingest(opt.archive.resolve())
    precision(read(DATA/'lattice_precision.csv'))
    figure(verify(read(FILE)))
