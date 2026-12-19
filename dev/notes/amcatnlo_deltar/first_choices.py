#!/usr/bin/env python3
"""Conditional event-record choice following unweighting. Read from committed tables or use
--archive with the six-method results to validate all 630 marginal count summaries first.
"""
from pathlib import Path
import sys,argparse,math
from first_campaign import PROCESSES,TEX,unique,close
from first_folding import DATA,plt,mpl,np,save,read,write,GREEN,BLUE,RUST,MID,LIGHT,require
mpl.rcParams['svg.hashsalt']='MG7-row-choice'
FILE=DATA/'first_choices.csv'
METHODS=['r','rf','rb']
def fetch(path):
    sys.path.insert(0,str(path/'dashboard'))
    import selection_results as sr
    q=sr.read(path/'studies/selection',path)
    require(len(q)==10*sum(r['group']=='negative' for r in q))
    return [r for r in q if r['group']=='negative']
def verify(q,partial):
    by=unique(q,['process','method'])
    require(all((k,m) in by for k in PROCESSES for m in METHODS[:2]))
    require(len(q)==63 or partial)
    tail=[];tests=[];ev=0
    for r in q:
        k,m=r['process'],r['method']
        require(k in PROCESSES and m in METHODS and r['group']=='negative')
        n,x=int(r['events']),int(r['observed']);ev+=n
        h,t,u=map(float,(r['conditional_mean'],r['conditional_sd'],r['all_trial_mean']))
        require(0<=x<=n and 0<=h<=n and t>=0 and t*t<=min(h,n-h)+1.e-9 and 0<=u<=n)
        delta=abs(x-h)
        if t>0:close(r['residual_sd'],(x-h)/t)
        else:require(delta<1.e-8 and r['residual_sd']=='')
        b=min(1.,2*math.exp(-.5*delta**2/(t*t+delta/3))) if delta else 1.
        close(r['bernstein_two_sided'],b);close(r['family_bound'],min(b*63,1.))
        if x<=32:
            a,c=float(r['le']),float(r['ge'])
            require(0<=a<=1 and 0<=c<=1 and a+c>=1.-1.e-9)
            if x==0:close(c,1.)
            tail.append((min(a,c),k,m))
        else:require(r['le']==r['ge']=='')
        if t:tests.append((abs((x-h)/t),k,m))
    print(len(by),'sign tests',ev,'events',len(tail),'rare, lowest one-sided tail',min(tail))
    print('Largest standardized discrepancy',max(tests),'smallest multiplicity bound',min(float(r['family_bound']) for r in q))
    return by
def plot(q,partial=False):
    d=verify(q,partial)
    # Pair of aligned views. No interpretation of the residual as a normal deviate is required.
    fig,axes=plt.subplots(1,2,figsize=(7.35,3.12))
    for ax in axes:
        ax.spines[['left','bottom']].set_visible(False)
        ax.grid(True,axis='x',ls=':');ax.tick_params(axis='y',length=0)
    a,b=axes
    idx=[i for i,k in enumerate(PROCESSES) if (k,'rb') in d and int(d[k,'rb']['observed'])<=32]
    groups=[d[PROCESSES[i],'rb'] for i in idx];Y=np.arange(len(idx))
    for i,r in enumerate(groups):
        a.plot([float(r['all_trial_mean']),float(r['conditional_mean']),float(r['observed'])],[i,i,i],lw=1.1,color=MID)
    for field,color,mark,label in [('all_trial_mean',RUST,'s','All trials'),('conditional_mean',GREEN,'D','Accepted'),('observed',BLUE,'o','Written')]:
        a.scatter([float(r[field]) for r in groups],Y,marker=mark,edgecolor=color,facecolor='none' if mark=='o' else color,
                  s=39 if mark=='o' else 15,lw=1.2 if mark=='o' else .5,label=label,zorder=4)
    a.set_yticks(Y,[TEX[i] for i in idx]);a.invert_yaxis()
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.105),ncol=3,handletextpad=.28,columnspacing=1.,fontsize=7.2)
    a.set_title('Negative counts at 32 sites + KL',loc='left')
    b.set_title('Conditional residual in units of '+r'$\sqrt{V}$',loc='left')
    b.axvline(0,color=MID,ls='-',lw=.8)
    for i,(m,color,label) in enumerate(zip(METHODS,[BLUE,RUST,GREEN],['1 site','4 sites','32 + KL'])):
        vals=[(float(d[k,m]['residual_sd']),j) for j,k in enumerate(PROCESSES) if (k,m) in d and d[k,m]['residual_sd']!='']
        b.scatter([x for x,_ in vals],[i+.025*(j-10) for _,j in vals],color=color,edgecolor='white',lw=.48,s=24)
    b.set_yticks([0,1,2],['1 site','4 sites','32 + KL']);b.set_ylim(2.49,-.49)
    b.set_xlim(-max(2.6,.25+max(abs(float(r['residual_sd'] or 0)) for r in q)),max(2.6,.25+max(abs(float(r['residual_sd'] or 0)) for r in q)))
    b.set_xlabel('Written minus conditional mean')
    fig.subplots_adjust(left=.108,right=.987,bottom=.225,top=.878,wspace=.36)
    save(fig,'first_choices')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path);parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    items=fetch(args.archive.resolve()) if args.archive else read(FILE)
    plot(items,args.partial)
    if args.archive:write(FILE,items)
