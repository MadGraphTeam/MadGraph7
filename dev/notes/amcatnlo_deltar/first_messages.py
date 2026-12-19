#!/usr/bin/env python3
"""Rebuild the two-PDF stress test on flagged shower calls.

Requires first_inputs.py and its stored signed moments. Without flags use
only the note's CSV tables. With --archive PATH verify the replay receipts
in PATH/studies/shower-messages and compare the article data independently.
--interim requests the original Z-only archive.
"""
import argparse,sys
from collections import Counter
from pathlib import Path
from first_folding import (require,read,write,DATA,mpl,plt,np,save,INK,BLUE,RUST,GREEN,MID,LIGHT)
from first_inputs import FOCUS,LABEL,MOM,near
mpl.rcParams['svg.hashsalt']='MG7-shower-messages'
GROUPS=DATA/'first_messages_cells.csv'
COUNTS=DATA/'first_messages_calls.csv'
def census(groups,calls,moments):
    """Check signed margins, two-shower intersections and flagged call counts."""
    keys=set()
    seen=Counter()
    for r in groups:
        h=tuple(v for j,v in r.items() if j!='n')
        require(h not in keys and int(r['n'])>0)
        keys.add(h)
        k,m,ha,g=[r[t] for t in ('process','method','HA','region')]
        require(m in ('df','rb') and g in FOCUS[k] and ha in ('00','01','10','11'))
        require(int(r['sign']) in (-1,1))
        for p in ('13','15'):require(0<=int(r['flags'+p])<8 and int(r['in'+p]) in (0,1))
        seen[k,m,ha,g]+=int(r['n'])
    require(len(seen)==len(calls)==2*len(moments))
    for (k,m,ha,g),n in seen.items():
        sub=[r for r in groups if (r['process'],r['method'],r['HA'],r['region'])==(k,m,ha,g)]
        z,=[r for r in moments if (r['process'],r['method'],r['h'],r['region'])==(k,m,ha[0],g)]
        require(int(z['n'])==n and int(z['net'])==sum(int(r['n'])*int(r['sign']) for r in sub))
        a=ha[1]
        require(int(z['both_'+a+'0_'+a+'1'])==sum(int(r['n']) for r in sub if r['in13']==r['in15']=='1'))
        for i,p in enumerate(('13','15')):
            s=a+str(i);l=ha+str(i)
            call,=[r for r in calls if (r['process'],r['method'],r['HAP'])==(k,m,l)]
            require(int(call['events'])==n and int(call['negative'])==(n-int(z['net']))//2)
            require(int(call['flagged'])==sum(int(r['n']) for r in sub if int(r['flags'+p])))
            ok=[r for r in sub if r['in'+p]=='1']
            require(int(z['both_'+s+'_'+s])==sum(int(r['n']) for r in ok))
            require(int(z['sum_'+s])==sum(int(r['n'])*int(r['sign']) for r in ok))

def rate(cells,moment,unit):
    # Signed estimates, flagged parts and per-stream intervals from the raw cells.
    n,s,x,y,f,g=(np.array([int(r[c]) for r in cells]) for c in ('n','sign','in13','in15','flags13','flags15'))
    a=(f|g)>0;z=np.stack([x,y,x*a,y*a],axis=1)*s[:,None]
    m=n.sum();J=float(moment['J']);dj=float(moment['dJ'])
    rscale=J/m if unit=='pb' else 1/(n@s)
    y0=rscale*(n@z)
    if unit=='pb':
        scores=rscale*z-y0/m
        covariance=np.outer(y0,y0)*(dj/J)**2
    else:
        scores=rscale*(z-s[:,None]*y0)
        covariance=np.zeros((4,4))
    covariance+=(scores.T*n)@scores*m/(m-1)
    allowed=np.stack([f,g],axis=1)>0
    lo=rscale*(n@np.where(allowed,np.minimum(s[:,None],0),z[:,:2]))
    hi=rscale*(n@np.where(allowed,np.maximum(s[:,None],0),z[:,:2]))
    require(np.all(0<lo) and np.all(lo<=y0[:2]) and np.all(y0[:2]<=hi))
    return y0,covariance,lo,hi

def differences(x):
    u,v,a,b,d,e,c,f=x
    delta=v/e-u/d
    flagged=((b-a)-(u/d)*(f-c))/e
    return 100*np.array([delta,flagged,delta-flagged])

def table(groups,moments):
    procs=tuple(dict.fromkeys(q['process'] for q in groups))
    result=[]
    for k in procs:
        for region in FOCUS[k]:
            for unit in ('pb','fraction'):
                for ha in ('00','01','10','11'):
                    x=np.zeros(8);V=np.zeros((8,8));limits=[]
                    for j,m in enumerate(('rb','df')):
                        sl=slice(4*j,4*j+4)
                        cells=[r for r in groups if (r['process'],r['method'],r['HA'],r['region'])==(k,m,ha,region)]
                        z,=[r for r in moments if (r['process'],r['method'],r['h'],r['region'])==(k,m,ha[0],region)]
                        x[sl],V[sl,sl],lo,hi=rate(cells,z,unit)
                        limits.append((lo,hi))
                    y=differences(x)
                    # An independent Jacobian by complex-step differentiation.
                    T=np.stack([differences(x+1.e-24j*q).imag*1.e24 for q in np.eye(8)],axis=1)
                    C=T@V@T.T
                    near(C[0,0],C[1,1]+C[2,2]+2*C[1,2])
                    a,b=100*(limits[0][0]/limits[1][1]-1),100*(limits[0][1]/limits[1][0]-1)
                    r=dict(process=k,region=region,units=unit,HA=ha,min_pp=a[1]-b[0],max_pp=b[1]-a[0],
                           p13_lo=a[0],p13_hi=b[0],p15_lo=a[1],p15_hi=b[1],flagged_clean_cov=C[1,2])
                    for j,name in enumerate(('change','flagged','clean')):
                        r[name+'_pp']=y[j];r[name+'_se_pp']=np.sqrt(C[j,j])
                    require(r['min_pp']<=y[0]<=r['max_pp'])
                    result.append(r)
    return result

def compare(data,out):
    for r in out:
        def match(q):return all(q[c]==r[c] for c in ('process','HA','region','units'))
        v,=[t for t in data['response'] if match(t) and t['selection']=='any']
        u,=[t for t in data['endpoints'] if match(t)]
        for p,val in list(r.items())[4:]:near(val,u[p] if p in u else v[p])

def figure(out):
    ps=tuple(dict.fromkeys(r['process'] for r in out))
    h=.72+1.47*len(ps)
    fig,axs=plt.subplots(len(ps),2,figsize=(7.1,h),squeeze=False)
    fig.subplots_adjust(left=.073,right=.977,top=1-.29/h,bottom=.54/h,wspace=.22,hspace=.65)
    for i,k in enumerate(ps):
        for j,g in enumerate(FOCUS[k]):
            ax=axs[i,j]
            data=[r for r in out if (r['process'],r['region'],r['units'])==(k,g,'pb')]
            xx=lambda c:np.array([r[c] for r in data])
            ax.grid(axis='x')
            ax.axvline(0,color=MID,lw=1.0)
            y=np.arange(3,-1,-1)
            ax.hlines(y,xx('min_pp'),xx('max_pp'),color='#b7cccf',lw=5,label='Fixed-file limits')
            ax.errorbar(xx('change_pp'),y,xerr=xx('change_se_pp'),fmt='o',color=INK,
                        capsize=2.6,lw=1.25,markersize=4.2,label='Change ± 1 s.e.')
            ax.scatter(xx('flagged_pp'),y+.16,color=RUST,s=23,marker='d',zorder=3,label='Flagged contribution')
            ax.set_yticks(y,[r['HA'] for r in data]);ax.set_ylim(-.52,3.53)
            if j==0:ax.set_ylabel('H A',rotation=0,ha='right',va='center',labelpad=1.8)
            ax.margins(x=.06);ax.set_title(LABEL[k,g],pad=5,fontsize=9)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower right',fontsize=8,ncol=3,columnspacing=1.,handlelength=1.65)
    fig.text(.07,.06/h,'Percentage points',fontsize=8.3,color=INK)
    save(fig,'first_messages')
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path);ap.add_argument('--interim',action='store_true')
    opt=ap.parse_args()
    if opt.archive:
        a=opt.archive.resolve()
        sys.path.insert(0,str(a/'dashboard'))
        import warning_results as w
        d=w.read(a/'studies/shower-messages'/('snapshot-z' if opt.interim else 'paired'),a)
        groups,calls=d['groups'],d['diagnostics']
    else:groups,calls=read(GROUPS),read(COUNTS)
    ps={r['process'] for r in groups}
    moments=[r for r in read(MOM) if r['process'] in ps]
    census(groups,calls,moments)
    result=table(groups,moments)
    if opt.archive:
        compare(d,result)
        write(GROUPS,groups);write(COUNTS,calls)
    for row in result:
        if row['units']=='pb':print(*(row[c] for c in ('process','region','HA')),*(round(row[c],5) for c in ('change_pp','flagged_pp','min_pp','max_pp')))
    figure(result);write(DATA/'first_messages.csv',result)
if __name__=='__main__':main()
