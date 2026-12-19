#!/usr/bin/env python3
"""Descriptive sign fractions for fixed jet selections. Run after first_generation_cuts.py."""
import sys
from matplotlib.ticker import FixedLocator
from first_generation_cuts import FILE,KEYS,LABELS,METHODS
from first_folding import plt,mpl,np,DATA,read,write,require,save,GREEN,RUST,BLUE,INK,LIGHT,MID
mpl.rcParams['svg.hashsalt']='MG7-conditional-yields'
def selected(partial=False):
    data={}
    for x in read(FILE):
        if x['post']!='ak':continue
        require(x['generation']=='kt')
        k,m=x['process'],x['method']
        u=int(x['threshold'])
        n,b,h,t=[int(x[z]) for z in ('N','negative','after','after_signed')]
        nb=(h-t)//2
        require((h-t)%2==0 and h>0 and 0<=nb<=b<=n and h-nb<=n-b)
        f=nb/h
        require(abs((1.-2*f)**2*h-t*t/h)<1.e-9)
        require((k,m,u) not in data and k in KEYS and m in METHODS)
        data[k,m,u]=dict(process=k,method=m,threshold=u,generated=n,negative=b,selected=h,selected_negative=nb,
             retained_negative_pct=100*nb/b if b else '',negative_pct=100*f,selected_effective=t*t/h,
             sign_efficiency_pct=100*(1.-2*f)**2,yield_pct=100*t*t/(h*n))
    for k in KEYS:
        for m in METHODS:
            if partial and m=='rb' and not (k,m,30) in data:continue
            for t in (30,40,50,70,100):require((k,m,t) in data)
    require(len(data)==5*len(set(a[:2] for a in data)))
    return data
def figure(data):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.32,3.28),sharey=True)
    for ax,title in [(a,'Negative among selected (%)'),(b,'Effective per 100 generated')]:
        ax.set_title(title,loc='left',fontsize=9.6)
        ax.set_yticks(range(len(KEYS)),LABELS);ax.set_ylim(len(KEYS)-.45,-.55)
        ax.xaxis.grid(True,ls=':',color=MID,lw=.65)
        ax.spines[['left','bottom']].set_visible(False)
        ax.tick_params(axis='both',labelsize=8.5)
        for y in np.arange(.5,len(KEYS)-1.):ax.axhline(y,lw=.54,color=LIGHT)
    a.set_xscale('log');a.set_xticks([.01,.03,.1,.3,1,3,10,30],['0.01','0.03','0.1','0.3','1','3','10','30'])
    a.set_xlim(.007,35)
    a.xaxis.set_minor_locator(FixedLocator([]))
    b.set_xlim(0,105);b.set_xticks([0,20,40,60,80,100])
    for m,off,mark,color,label in [('df',-.205,'o',RUST,'Folded Δ'),('rf',0,'s',BLUE,'Δr, 4 sites'),('rb',.205,'D',GREEN,'Δr, 32 sites + KL')]:
        z=[(i+off,data[k,m,50]) for i,k in enumerate(KEYS) if (k,m,50) in data]
        for ax,key in ((a,'negative_pct'),(b,'yield_pct')):
            for j,(y,d) in enumerate(z):
                x=d[key];require(x>=0)
                if ax is a and x<.008:
                    require(x==0,'a smaller positive value needs a longer axis',d)
                    a.text(.008,y,'0',va='center',fontsize=7,color=color)
                else:ax.plot(x,y,marker=mark,color=color,markersize=4.3,label=label if j==0 else None)
    fig.subplots_adjust(left=.118,right=.982,bottom=.21,top=.887,wspace=.14)
    fig.legend(*b.get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,columnspacing=2.2,handletextpad=.25)
    save(fig,'first_selected')
if __name__=='__main__':
    require(sys.argv[1:] in ([],['--partial']))
    result=selected(bool(sys.argv[1:]));figure(result)
    write(DATA/'first_selected.csv',list(result.values()))
    print(len(result),'selections')
    for k in ('zj','wpj','wpjj'):
        if (k,'rb',50) in result:
            print(k,*(result[(k,'rb',50)][key] for key in ('selected','selected_negative','negative_pct','yield_pct')))
