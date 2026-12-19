#!/usr/bin/env python3
"""Rebuild the b bbar Z comparison from paired counts or an audited --archive."""
from pathlib import Path
import math,sys,argparse
from collections import defaultdict
from first_folding import DATA,plt,mpl,np,read,write,save,require,INK,GREEN,BLUE,MID,RUST
from first_campaign import unique,close
mpl.rcParams['svg.hashsalt']='MG7-bbz-join'
METHODS=['mc','d','df','r','rf','rb']
TITLES=['MC@NLO','Δ','Δ 4','Δr','Δr 4','Δr 32 + KL']
WINDOWS=['d10','r10','both']
STAGES=['hard','migration','shower','gain','loss','both']
def file(key):return DATA/('first_bbZ_'+key+'.csv')
def fetch(a):
    sys.path.insert(0,str(a/'dashboard'))
    import bbz_results as bm
    s=a/'studies/bbz-migrations'
    bm.read(s,a)
    return collapse(s)
def collapse(s,methods=METHODS,titles=TITLES):
    offsets={r['window']:int(r['index']) for r in read(s/'windows.csv')}
    cells=defaultdict(lambda:[0,[],[]])
    for r in read(s/'cells.csv'):
        for w in WINDOWS:
            j=offsets[w]
            key=r['method'],w,int(r['pre'][j]),int(r['post'][j]),int(r['sign'])
            k=cells[key]
            k[0]+=int(r['events']);k[1].append(float(r['global_sum']));k[2].append(float(r['channel_sum']))
    groups=[dict(method=m,window=w,h=h,t=t,sign=g,events=n,global_sum=math.fsum(x),channel_sum=math.fsum(y))
            for (m,w,h,t,g),(n,x,y) in sorted(cells.items())]
    sources=read(s/'sources.csv')
    rows=compute(groups,sources,methods,titles)
    archive=unique(read(s/'rates.csv'),('method','window','stage'))
    for r in rows:
        wanted=archive[r['method'],r['window'],r['stage']]
        for k in ('hits','net','pb','se_pb','global_pb','channel_pb'):close(float(r[k]),float(wanted[k]))
    return groups,sources
def compute(groups,sources,methods=METHODS,titles=TITLES):
    unique(groups,('method','window','h','t','sign'))
    src=unique(sources,['method'])
    require(set(src)=={(m,) for m in methods} and len({r['hard'] for r in sources})==len(methods))
    require(all(r['method'] in methods and r['window'] in WINDOWS for r in groups))
    out=[]
    for m in methods:
        z=src[m,];n=int(z['all_events']);J,dJ=map(float,(z['J_pb'],z['dJ_pb']))
        require(n==10000 and J>dJ>0)
        for w in WINDOWS:
            cells=[r for r in groups if r['method']==m and r['window']==w]
            require(sum(int(r['events']) for r in cells)==n and sum(int(r['events']) for r in cells if int(r['sign'])<0)==int(z['all_neg']))
            for k in ('global_sum','channel_sum'):close(math.fsum(float(r[k]) for r in cells),n)
            sub={}
            for idx,st in enumerate(STAGES):
                x=a=0;g=[];c=[]
                for r in cells:
                    h,t,s,N=[int(r[k]) for k in ('h','t','sign','events')]
                    require(h in (0,1) and t in (0,1) and s in (-1,1) and N>0)
                    v=(h,t-h,t,t*(1-h),h*(1-t),h*t)[idx]
                    x+=s*N*v;a+=N*v*v
                    g.append(s*v*float(r['global_sum']));c.append(s*v*float(r['channel_sum']))
                se=math.hypot(J/n*math.sqrt((n*a-x*x)/(n-1)),dJ*x/n)
                sub[st]=dict(method=m,label=titles[methods.index(m)],window=w,stage=st,hits=a,net=x,pb=J*x/n,se_pb=se,
                             global_pb=J/n*math.fsum(g),channel_pb=J/n*math.fsum(c))
            for f in ('pb','net','global_pb','channel_pb'):
                close(sub['hard'][f]+sub['migration'][f],sub['shower'][f])
                close(sub['gain'][f]-sub['loss'][f],sub['migration'][f])
            hard,shower,both=(sub[k] for k in ('hard','shower','both'))
            cov=((J/n)**2*(n*both['hits']-hard['net']*shower['net'])/(n-1)
                 +(dJ/n)**2*hard['net']*shower['net'])
            close(hard['se_pb']**2+shower['se_pb']**2-2*cov,sub['migration']['se_pb']**2)
            out.extend(sub.values())
    return out
def compare(rows):
    q=unique(rows,('method','window','stage'));out=[]
    for w in WINDOWS:
        for st in STAGES:
            a,b=(q[m,w,st] for m in ('rb','rf'))
            out.append(dict(window=w,stage=st,diff=a['pb']-b['pb'],se=math.hypot(a['se_pb'],b['se_pb']),
                        channel=a['channel_pb']-b['channel_pb'],glob=a['global_pb']-b['global_pb']))
    return out
def draw(rows):
    d=unique(rows,('window','stage'))
    fig,axs=plt.subplots(1,3,figsize=(7.32,2.98),sharey=True)
    labels=['Hard','Gained','Lost','Net change','Showered']
    for ax,w,name in zip(axs,WINDOWS,[r'$d_2 < 10$ GeV',r'$p_\mathrm{T}(b\bar b Z) < 10$ GeV','Both cuts']):
        ax.set_title(name,fontsize=9.2,loc='left',pad=6);ax.set_yticks(range(5),labels)
        ax.set_ylim(4.52,-.56);ax.set_xlim(-36,96);ax.set_xticks([-25,0,25,50,75])
        ax.spines[['left','bottom']].set_visible(False);ax.tick_params(axis='y',length=0)
        ax.axvline(0,color=MID,lw=.8);ax.grid(axis='x',ls=':',lw=.45)
        ax.axhline(.5,color=MID,lw=.4);ax.axhline(3.5,color=MID,lw=.4)
        for i,(st,col) in enumerate(zip(['hard','gain','loss','migration','shower'],[BLUE,MID,MID,RUST,GREEN])):
            z=d[w,st];ax.errorbar(z['diff'],i,xerr=z['se'],fmt='o',ms=4.0,color=col,capsize=2,lw=1)
    fig.subplots_adjust(left=.139,right=.991,top=.863,bottom=.213,wspace=.13)
    fig.text(.565,.023,'32 + KL minus four-site Δr  (pb)',ha='center',fontsize=9,color=INK)
    save(fig,'first_bbz')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path)
    a=p.parse_args().archive
    if a:groups,sources=fetch(a.resolve())
    else:groups,sources=read(file('cells')),read(file('sources'))
    rates=compute(groups,sources);d=compare(rates);draw(d)
    if a:write(file('cells'),groups);write(file('sources'),sources)
    write(file('rates'),rates);write(file('differences'),d)
    for r in d:
        if r['stage']=='shower':print(r['window'],r['diff'],r['se'],r['channel'])
