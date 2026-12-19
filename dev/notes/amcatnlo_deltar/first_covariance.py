#!/usr/bin/env python3
"""Familywise counts after the observed weights and their covariance change together."""
import argparse,csv,gzip,math,hashlib
from pathlib import Path
from collections import defaultdict
from first_folding import DATA,read,write,save,require,plt,mpl,GREEN,BLUE,RUST,INK,MID,LIGHT,np
mpl.rcParams['svg.hashsalt']='MG7-bound-influences-v1'
PAIRS=('rf','rb','rbr')
LABELS=('Δr₄   vs   Δ₄','Δr₃₂ + KL   vs   Δ₄','Δr₃₂ + KL   vs   Δr₄')
MODE=('file','eight','channel','global','fixed-channel')
NAMES=('Written file','Factor eight','By channel','One denominator','Old covariance')
OUT=DATA/'first_covariance.csv'

def extract(v):
    base=v/'studies/restored-covariance'
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    require(sha(base/'SHA256SUMS')=='2f43f8dc068ca06b02db75e7f679fbc1a997fda1051f21a755662f12b089e976')
    for z in (base/'SHA256SUMS').read_text().splitlines():
        h,p=z.split('  ',1)
        require(sha(base/p)==h,p)
    sums=read(base/'summary.csv')
    grouped=defaultdict(list)
    with gzip.open(base/'tests.csv.gz','rt') as f:
        for t in csv.DictReader(f):
            grouped[t['pair'],t['kind'],t['variant']].append((float(t['p']),t['id'],float(t['holm']),int(t['family']),t['process'],int(t['high'])))
    require(len(grouped)==144 and sum(map(len,grouped.values()))==179036)
    seen=defaultdict(set);reject=defaultdict(set);nominal=defaultdict(set)
    for k,rows in grouped.items():
        lim=0.
        for j,(p,i,h,n,channel,high) in enumerate(sorted(rows)):
            require(0<=p<=1 and n==len(rows) and high in (0,1))
            lim=min(1.,max(lim,p*(n-j)))
            require(math.isclose(lim,h,rel_tol=1.e-9,abs_tol=1.e-250))
            for g in ['all','high' if high else 'low',channel]:
                key=(*k,g)
                require(i not in seen[key])
                seen[key].add(i)
                if lim<.05:reject[key].add(i)
                if p<.05:nominal[key].add(i)
    for row in sums:
        a,b,t,g=[row[i] for i in ['pair','kind','variant','group']]
        k=(a,b,t,g);k0=(a,b,'file',g)
        f,q=reject[k],reject[k0];s,u=seen[k],seen[k0]
        for col,group in [('holm',f),('old_holm',q),('eligible',s),('original',u),('nominal',nominal[k]),
                          ('remains',f&q),('gained',f-q),('lost',q-f),('newly_eligible',s-u),
                          ('ineligible',u-s),('lost_eligibility',q-s),('flag_after_entry',f-u)]:
            require(int(row[col])==len(group),k,col)
    print('Independent Holm replay',len(grouped),'families')
    return sums

def plot(rows):
    idx={(r['pair'],r['kind'],r['variant'],r['group']):r for r in rows}
    require(len(idx)==len(rows)==3456)
    def take(a,t='absolute',v='file',g='all',q='holm'):return int(idx[a,t,v,g][q])
    for k in idx:
        r=idx[k]
        require(int(r['old_holm'])==int(r['remains'])+int(r['lost']))
        require(int(r['holm'])==int(r['remains'])+int(r['gained'])<=int(r['nominal'])<=int(r['eligible']))
        require(int(r['eligible'])==int(r['original'])+int(r['newly_eligible'])-int(r['ineligible']))
        if k[-1]=='all':
            for q in list(r)[4:]:require(int(r[q])==sum(take(*k[:3],g,q) for g in ('high','low')))
    require([take(a,v='channel') for a in PAIRS]==[157,128,21])
    require([take(a,t='shape',v='channel') for a in PAIRS]==[105,107,18])
    require([take('rf',v=v,g='wwbb') for v in MODE]==[0,0,0,0,12])
    fig,axes=plt.subplots(1,2,figsize=(7.35,3.22))
    for col,(ax,kind,title,lim) in enumerate(zip(axes,('absolute','shape'),('Absolute cross sections','Normalised shapes'),(232,172))):
        ax.set_title(title,loc='left');ax.set_xlim(0,lim);ax.set_ylim(4.5,-.5)
        ax.spines[['bottom','left']].set_visible(False)
        ax.set_yticks(range(5),NAMES if col==0 else ['']*5);ax.tick_params(axis='y',length=0)
        ax.set_xticks(range(0,lim,50));ax.grid(axis='x',lw=.55,ls=':',color=MID)
        for y in [.5,1.5,2.5,3.5]:ax.axhline(y,color=LIGHT,lw=.65)
        ax.axhspan(3.5,4.5,color='#f6eee8',zorder=-2)
        for j,(a,name,c,m) in enumerate(zip(PAIRS,LABELS,(BLUE,GREEN,RUST),('o','D','s'))):
            x=[take(a,kind,v) for v in MODE]
            y=np.arange(5)+(j-1)*.295
            ax.plot(x,y,m,ls='none',color=c,label=name,ms=4)
            for X,Y in zip(x,y):ax.text(X+lim*.027,Y,str(X),va='center',ha='left',fontsize=7.8,color=c)
    fig.subplots_adjust(top=.85,bottom=.255,left=.184,right=.99,wspace=.125)
    fig.legend(*axes[1].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.55,-.005),handletextpad=.4,columnspacing=1.5)
    save(fig,'first_covariance')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);args=p.parse_args()
    q=extract(args.archive) if args.archive else read(OUT)
    plot(q)
    if args.archive:write(OUT,q)
