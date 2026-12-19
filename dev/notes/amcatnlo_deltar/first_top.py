#!/usr/bin/env python3
"""Paired comparisons for the inclusive top-pair study.

Read the six samples and count cells from studies/top-migrations with --archive
PATH. Running without arguments reproduces the chart from the small tables.
The angular and mass regions are retrospective.
"""
import argparse, math, sys
from pathlib import Path
from first_campaign import close, unique
from first_folding import DATA, np, plt, mpl, read, write, save, require, INK, BLUE, MID, GREEN, RUST
mpl.rcParams['svg.hashsalt']='MG7-tt-pair-signed-changes'
STAGES=('hard','migration','shower')
METHODS=('df','rf','rb')
OBS=('masslow','mass','masshigh','masswide','top','antitop','angle','decorrel','atom')
SRC=DATA/'first_top_cells.csv'
META=DATA/'first_top_sources.csv'
OUT=DATA/'first_top.csv'

def extract(a):
    folder=a/'studies/top-migrations'
    sys.path.insert(0,str(a/'dashboard'))
    import top_results
    top_results.read(folder,a)
    labels=[r['window'] for r in read(folder/'windows.csv')]
    groups=[]
    for r in read(folder/'cells.csv'):
        if r['method'] not in METHODS:continue
        a={k:r[k] for k in ('method','sign','events')}
        for k in ('pre','post'):
            a[k]=''.join(r[k][labels.index(x)] for x in OBS)
        groups.append(a)
    meta=[{k:r[k] for k in ('method','all_events','all_neg','J_pb','dJ_pb','hard','shower')}
          for r in read(folder/'sources.csv') if r['method'] in METHODS]
    d=unique(read(folder/'contrasts.csv'),('candidate','reference','stage','window'))
    for row in compute(meta,groups):
        if row['window'] in OBS:
            r=d['rb',row['ref'],row['stage'],row['window']]
            close(r['diff_pb'],row['gap'])
            close(r['se_pb'],row['se'])
    return meta,groups

def compute(meta,groups):
    a=unique(meta,('method',))
    require(len(a)==len(METHODS))
    for key in ['hard','shower']:require(len({r[key] for r in meta})==len(METHODS))
    data={}
    for m in METHODS:
        r=a[m,]
        J,dJ,n=float(r['J_pb']),float(r['dJ_pb']),int(r['all_events'])
        take=[x for x in groups if x['method']==m]
        counts=np.array([int(g['events']) for g in take],dtype=float)
        signs=np.array([int(g['sign']) for g in take],dtype=float)
        require(n==65000==counts.sum() and (counts>0).all() and np.all(abs(signs)==1))
        require(sum(counts[signs==-1])==int(r['all_neg']))
        def get(when):
            v=np.array([list(map(int,x[when])) for x in take],dtype=float).T
            require(v.shape==(len(OBS),len(counts)) and ((v==0)|(v==1)).all())
            d=dict(zip(OBS,v))
            require((sum(v[:3])==v[3]).all())
            d['sides']=v[0]+v[2]
            d['charge_mean']=.5*(d['top']+d['antitop'])
            d['charge_diff']=d['antitop']-d['top']
            return d
        h,t=get('pre'),get('post')
        for name in h:
            for s,values in zip(STAGES,[h[name],t[name]-h[name],t[name]]):
                x=np.sum(values*counts*signs);b=np.sum(values**2*counts)
                v=(J/n)**2*(n*b-x*x)/(n-1)+(dJ*x/n)**2
                require(v>=0)
                data[m,name,s]=(J*x/n,v)
    out=[]
    for ref in METHODS[:2]:
        for name in h:
            for s in STAGES:
                x,v=data['rb',name,s];y,w=data[ref,name,s]
                out.append(dict(ref=ref,window=name,stage=s,rb=x,reference=y,gap=x-y,se=math.sqrt(v+w)))
            close(out[-3]['gap']+out[-2]['gap'],out[-1]['gap'])
    return out

def draw(rows):
    r=unique(rows,('ref','window','stage'))
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.97))
    for j,(ax,names,labels,title) in enumerate(zip(axs,[
          ('masslow','mass','masshigh','masswide'),('antitop','top','charge_mean','charge_diff')],
        [['340–360','360–400','400–440','340–440'],['Antitop','Top','Average','Antitop − top']],
        [r'Pair mass  (GeV)',r'$316 \lesssim p_\mathrm{T} < 501$ GeV'])):
        ax.set_title(title,loc='left',fontsize=9.5,pad=7)
        ax.set_yticks(np.arange(4),labels)
        ax.set_ylim(3.48,-.54)
        ax.grid(axis='x',lw=.5,ls=':',color=MID)
        ax.axvline(0,color=MID,lw=1.0)
        ax.axhline(2.5 if j==0 else 1.5,color=MID,lw=.55)
        ax.tick_params(axis='y',length=0)
        for i,(s,label,sym,color) in enumerate(zip(STAGES,['Hard','Change','After shower'],['s','o','D'],[BLUE,RUST,GREEN])):
            group=[r['rf',k,s] for k in names]
            ax.errorbar([a['gap'] for a in group],np.arange(4)+(i-1)*.215,
                        xerr=[a['se'] for a in group],linestyle='none',marker=sym,ms=3.3,
                        lw=.95,capsize=1.6,color=color,label=label)
        ax.set_xlabel('32 + KL minus four-site Δr (pb)',fontsize=8.4)
        ax.margins(x=.08)
    fig.subplots_adjust(left=.11,right=.975,bottom=.172,top=.782,wspace=.52)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,1.03),
               ncol=3,fontsize=8.8,handletextpad=.2)
    save(fig,'first_top')
    for k in ('masswide','sides','charge_mean','charge_diff','angle','decorrel'):
        print(k,*[f"{r['rf',k,s]['gap']:+.3f} ± {r['rf',k,s]['se']:.3f}" for s in STAGES])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path)
    o=p.parse_args()
    if o.archive:
        m,c=extract(o.archive.resolve())
        write(META,m);write(SRC,c)
    rows=compute(read(META),read(SRC))
    draw(rows);write(OUT,rows)
