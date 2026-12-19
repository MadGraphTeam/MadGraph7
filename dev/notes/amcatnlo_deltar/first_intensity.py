#!/usr/bin/env python3
"""Paired survival diagnostic. Pass --archive DIR to extract the two small input tables."""
import argparse, sys
from pathlib import Path
from first_campaign import unique,close
from first_folding import read,write,DATA,plt,save,require,np,mpl,GREEN,BLUE,RUST,INK,LIGHT
mpl.rcParams['svg.hashsalt']='MG7-paired-survival'
PROCS={'bb':r'$b\bar b$','bbz':r'$b\bar b Z$','hjj':r'$Hjj$'}
THRESHOLDS=(0,2,5,10,20,30,50,100,200)
PAIRED=DATA/'first_intensity.csv'
TOTAL=DATA/'first_intensity_totals.csv'

def plots(samples,totals):
    rows=unique(samples,['process','threshold_GeV'])
    byproc=unique(totals,['process'])
    require(set(rows)=={(k,str(q)) for k in PROCS for q in THRESHOLDS})
    require(set(byproc)=={(k,) for k in PROCS})
    fig,axes=plt.subplots(1,3,figsize=(7.38,2.82))
    for ax,(k,label) in zip(axes,PROCS.items()):
        s=byproc[k,]
        group=[rows[k,str(t)] for t in THRESHOLDS]
        for r in group:
            close(r['trials'],group[0]['trials'])
            close(s['represented'],r['represented'])
            close(float(r['nominal'])-float(r['twice']),r['drop'])
            close(float(r['initial_share'])+float(r['final_share']),r['drop'])
            require(0<=float(r['drop'])<=float(r['exponent_gain'])+1e-12 and float(r['nominal'])<=1+1.e-12)
            for name in ('drop_se','drop_Jse','initial_share','final_share'):
                require(0<=float(r[name]))
        x,t1,t2,p1,p2=[float(s[key+'_pb']) for key in ('X','T1','T2','P1','P2')]
        close(s['unscreened_removed_pct'],100*x/(t1+x))
        close(s['recovered_pct'],100*(t2-t1)/x)
        close(s['survival_relative_pct'],100*(p1-p2)/p1)
        close(p1/float(group[0]['Bp_pb']),group[0]['nominal'])
        close(p2/float(group[0]['Bp_pb']),group[0]['twice'])
        # The high-threshold tails are retained in the CSVs.
        shown=group[:6]
        z=np.arange(len(shown))
        get=lambda name:100*np.array([float(t[name]) for t in shown])
        ax.bar(z,get('initial_share'),width=.62,color=RUST,label='Initial state')
        ax.bar(z,get('final_share'),width=.62,bottom=get('initial_share'),color=GREEN,label='Final state')
        ax.errorbar(z,get('drop'),yerr=get('drop_se'),fmt='none',color=INK,capsize=2,elinewidth=.95)
        ax.set_xticks(z,['min','2','5','10','20','30'])
        ax.set_title(label,loc='left',pad=6)
        ax.set_xlim(-.65,5.65)
        ax.set_ylim(0,1.12*max(get('drop')+get('drop_se')))
        ax.grid(axis='y',ls=':')
        ax.spines[['bottom','left']].set_color(LIGHT)
        print(k,'trials',group[0]['trials'],'coverage',100-float(group[0]['J_missing_pct']),
              'rate loss',s['unscreened_removed_pct'],'max drop pp',max(get('drop')))
    axes[0].set_ylabel('Survival loss (percentage points)')
    fig.legend(*axes[1].get_legend_handles_labels(),loc='lower right',bbox_to_anchor=(.995,-.005),ncol=2)
    fig.text(.095,.058,r'Threshold $q$ (GeV)',color=INK)
    fig.subplots_adjust(left=.108,right=.99,bottom=.23,top=.875,wspace=.35)
    save(fig,'first_intensity')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path)
    args=p.parse_args()
    if args.archive:
        root=args.archive.resolve()
        sys.path.insert(0,str(root/'dashboard'))
        import screen_results
        study=screen_results.read(root/'studies/screen',root)
        plots(study['survival'],study['summary'])
        write(PAIRED,study['survival']);write(TOTAL,study['summary'])
    else:plots(read(PAIRED),read(TOTAL))
