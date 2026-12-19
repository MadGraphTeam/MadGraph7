#!/usr/bin/env python3
"""Compare the last accepted generation state and written Les Houches record."""
from pathlib import Path
import argparse,hashlib,math
from first_folding import DATA,read,write,save,require,plt,mpl,GREEN,BLUE,RUST,INK,LIGHT,MID,np
mpl.rcParams['svg.hashsalt']='MG7-writer-migrations'
T=DATA/'first_writer.csv';S=DATA/'first_writer_splits.csv'
CODES=('zj','wpjj')
def extract(archive):
    base=archive/'studies/generation-cuts'
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    require(sha(base/'SHA256SUMS')=='f1de899c0c9150c53fa1f5bdfb38bbb4a2fc04bb800496b7cf6f3fbe40d37001')
    for z in (base/'SHA256SUMS').read_text().splitlines():
        h,p=z.split('  ',1);require(sha(base/p)==h,p)
    points=[];splits=[]
    for k,s in zip(CODES,('','multi-')):
        for row in read(base/(s+'trace.csv')):
            pts={key:row.get(key,'') for key in ('event','cls','sign','flavour','shell_mass','pre','post','before','after','pre_dr','post_dr','kt','ak')}
            points.append(dict(process=k,**pts))
        for row in read(base/(s+'closure.csv')):
            splits.append(dict(process=k,**{q:row[q] for q in ('split','n','outside','minimum','below_pre')}))
    return points,splits

def plot(points,splits):
    require(len(points)==len({(i['process'],i['event']) for i in points})==149)
    require(len(splits)==len({(i['process'],i['split']) for i in splits})==108)
    fig,axes=plt.subplots(1,2,figsize=(7.35,3.35))
    for ax,k,panel,N,n,m,sw,rad,ng in zip(axes,CODES,['$Zj$    ·    leading jet','$W^+jj$    ·    second jet'],[15653,4317],[43,65],[64,85],[2,3],[54,81],[2,34]):
        items=[q for q in points if q['process']==k]
        ss=[q for q in splits if q['process']==k]
        require(len(items)==m==sum(int(q['outside']) for q in ss))
        require(len(ss)==n and sum(int(q['n']) for q in ss)==N)
        require(all(float(q['minimum'])>30 and int(q['below_pre'])==0 for q in ss))
        vals=lambda field:np.array([float(q[field]) for q in items])
        before=vals('pre');after=vals('post')
        require((before>=30).all() and (after<30).all() and (after>0).all())
        delta=np.array([q['before']!=q['after'] for q in items])
        sign=vals('sign');em=np.array([q['cls']!='S0' for q in items])
        require(delta.sum()==sw and em.sum()==rad and (sign[em]<0).sum()==ng)
        require(np.isin(sign,(-1,1)).all())
        x=before-30;y=30-after
        ax.set_xscale('log');ax.set_yscale('log')
        ax.set_xlim(.00015,60);ax.set_ylim(.00025,60)
        ax.set_title(panel,loc='left');ax.grid(True,lw=.55,color=LIGHT,ls=':')
        ax.plot([1e-4,65],[1e-4,65],ls='--',color=MID,lw=.75)
        ax.set_xticks([.001,.01,.1,1,10],['0.001','0.01','0.1','1','10'])
        ax.set_yticks([.001,.01,.1,1,10],['0.001','0.01','0.1','1','10'])
        for use,symbol,col,label in [(sign>0,'o',GREEN,'Positive'),(sign<0,'^',RUST,'Negative')]:
            ax.scatter(x[use],y[use],c=col,s=16,alpha=.83,marker=symbol,lw=.3,edgecolors='white',label=label,zorder=3)
        ax.scatter(x[delta],y[delta],s=62,facecolors='none',edgecolors=INK,lw=1.,label='Clustering changed',zorder=4)
        ax.set_xlabel('Excess before writing (GeV)')
        ex=items[int(np.argmin(after))]
        if k=='zj':
            require(ex['flavour']=='b' and float(ex['pre_dr'])<.7<float(ex['post_dr']))
        else:
            require(float(ex['post'])<.027 and float(ex['kt'])>44.)
            keep=em&(vals('kt')>30)
            require(keep.sum()==22 and sign[keep].sum()==-2)
        print(k,n,N,m,sw,ex['pre'],ex['post'])
    axes[0].set_ylabel('Deficit in file (GeV)')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.53,-.01))
    fig.subplots_adjust(left=.104,right=.99,bottom=.279,top=.88,wspace=.235)
    save(fig,'first_writer')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--archive',type=Path);a=parser.parse_args()
    t,s=extract(a.archive) if a.archive else (read(T),read(S))
    plot(t,s)
    if a.archive:write(T,t);write(S,s)
