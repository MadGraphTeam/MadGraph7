#!/usr/bin/env python3
"""Conditional first-branch survival, separate from the physical signed spectra."""
from pathlib import Path
import argparse
import hashlib
import math
import numpy as np
from first_campaign import DATA,close,unique,read,write,save,plt,mpl,require,BLUE,GREEN,RUST

mpl.rcParams['svg.hashsalt']='MG7-bottom-survival'
CUTS=('q0','2','3','5','10','20','30','50')
OUTCOMES=('empty','isr','fsr')
PARTS=('primary_isr','primary_fsr','restart','total')
def fetch(root):
    """Check every member before reducing the published summary to the plotted rows."""
    src=root/'studies/bottom/paired'
    if not src.exists():src=root/'studies/bottom/conditional-snapshot'
    h=src/'MANIFEST.sha256'
    hashes={line.split('  ')[1]:line.split('  ')[0] for line in h.read_text().splitlines()}
    for name,target in hashes.items():
        require(hashlib.sha256((src/name).read_bytes()).hexdigest()==target,name)
    blocks=read(src/'blocks.csv')
    streams=read(src/'replays.csv')
    require(len(blocks)==52 and sum(int(b['trials']) for b in blocks)==251345 and
            all(int(b['states'])==200 and int(b['clipped'])==0 for b in blocks),'blocks')
    require(len({r['seed'] for r in streams})==len(streams)==64 and
            sum(int(r['states']) for r in streams)==665600 and
            sum(int(r['messages']) for r in streams)==217 and all(int(r['retries'])==0 and
            int(r['violations'])==0 for r in streams),'showers')
    rows=[]
    for row in read(src/'paired.csv'):
        if row['stratum']!='all' or row['quantity'] not in OUTCOMES+('unbranched',):continue
        rows.append(dict(scale=row['threshold'],quantity=row['quantity'],count=row['n'],
                         estimate=row['a'],reference=row['b'],difference=row['diff'],se=row['se_diff']))
    for row in read(src/'decomposition.csv'):
        if row['group']=='all' and row['metric'] in PARTS:
            rows.append(dict(scale='component',quantity=row['metric'],count=row['states'],
                             estimate='',reference='',difference=row['mean'],se=row['se']))
    return rows

def validate(rows):
    a=unique(rows,('scale','quantity'))
    require(len(a)==29,'incomplete table')
    for row in rows:
        require(int(row['count'])==10400 and 0<=float(row["se"])<1,'state count or error')
        if row['scale']=='component':continue
        x,y=float(row['estimate']),float(row['reference'])
        require(0<=x<=1 and 0<=y<=1,'probability')
        close(x-y,row['difference'])
    for cut in CUTS:
        for key in ('estimate','reference'):
            close(math.fsum(float(a[cut,q][key]) for q in OUTCOMES),1)
    for key in ('difference','se'):
        close(a['end','unbranched'][key],a['component','total'][key])
    close(math.fsum(float(a['component',part]['difference']) for part in PARTS[:3]),
          a['component','total']['difference'])
    return a

def figure(a):
    fig,(left,right)=plt.subplots(1,2,figsize=(7.17,2.47),gridspec_kw={'width_ratios':(1.37,1)})
    fig.subplots_adjust(left=.082,right=.99,bottom=.215,top=.78,wspace=.36)
    def vals(cells,field='difference'):
        return np.array([100*float(a[c][field]) for c in cells])
    for ax in (left,right):
        ax.grid(axis='y')
        ax.axhline(0,color='#6f777f',lw=.8)
    left.set_title('First branch above the threshold')
    left.set_ylabel('Δr − Pythia  [pp]')
    x=np.arange(8)
    for shift,key,label,col,m in zip([-.14,0,.14],OUTCOMES,['None','Initial state','Final state'],
                                             [BLUE,RUST,GREEN],['o','s','D']):
        cells=[(q,key) for q in CUTS]
        left.errorbar(x+shift,vals(cells),yerr=vals(cells,'se'),color=col,fmt=m,ls='-',lw=.78,
                      ms=3.35,mew=.7,capsize=1.6,label=label)
    left.set_xticks(x,[r'$q_0$']+list(CUTS[1:]))
    left.set_xlabel('Threshold  [GeV]')
    left.set_ylim(-9.2,12.5)
    left.set_yticks([-8,-4,0,4,8,12])
    left.set_xlim(-.43,7.45)
    h,l=left.get_legend_handles_labels()
    fig.legend(h,l,ncol=3,loc='upper left',bbox_to_anchor=(.057,1.034),
               fontsize=8.15,handletextpad=.4,columnspacing=1.0)
    right.set_title('No branch after continuation')
    right.set_ylabel('Contribution  [pp]')
    cells=[('component',q) for q in PARTS]
    right.bar(np.arange(4),vals(cells),color=[RUST,GREEN,'#778896',BLUE],width=.61,zorder=2)
    right.errorbar(np.arange(4),vals(cells),yerr=vals(cells,'se'),fmt='none',color='#222e38',
                   lw=.98,capsize=2.8,zorder=3)
    right.set_xticks(np.arange(4),['ISR','FSR','Restart','Total'],fontsize=8.5)
    right.set_ylim(-5.85,3.3)
    for i,v in enumerate(vals(cells)):
        right.text(i,v+(.24 if v>0 else -.22),f'{v:+.2f}'.replace('-','−'),
                   ha='center',va='bottom' if v>0 else 'top',fontsize=8.25)
    save(fig,'first_bb_survival')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path)
    args=parser.parse_args()
    path=DATA/'first_bb_survival.csv'
    if args.archive:
        data=fetch(args.archive)
        validate(data)
        write(path,data)
    figure(validate(read(path)))
