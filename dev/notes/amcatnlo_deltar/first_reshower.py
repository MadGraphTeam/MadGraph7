#!/usr/bin/env python3
"""Fixed-hard-event resampling of W+2 jets after the intensity comparison."""
from pathlib import Path
import argparse,math,sys
from first_folding import DATA,plt,mpl,np,read,write,save,require,GREEN,RUST,BLUE,MID
from first_campaign import unique,close
mpl.rcParams['svg.hashsalt']='MG7-wjj-density-reshower'
NAMES=('streams','clusters','summary','tests')
ARMS=('nominal','double')
Z='double_minus_nominal'
def fetch(target):
    sys.path.insert(0,str(target/'dashboard'))
    import density_repeat as d
    path=target/'studies/density-repeat'
    d.read(path,target)
    return {f:read(path/(f+'.csv')) for f in NAMES}
def verify(d):
    data=unique(d['streams'],('arm','draw','window'))
    gram=unique(d['clusters'],('arm','i','j'))
    sums=unique(d['summary'],('sample','window'))
    tests=unique(d['tests'],('sample','measure'))
    order=list(dict.fromkeys(r['window'] for r in d['streams']))
    m=len(order)
    require((len(data),len(gram),len(sums),len(tests),m)==(288,1056,48,4,16))
    v={}
    for u,arm in enumerate(ARMS):
        n=(16000,8000)[u]
        r0=data[arm,'0',order[0]]
        J,e=map(float,(r0['J_pb'],r0['dJ_pb']))
        x=np.empty((9,m))
        for a in range(9):
            for k,name in enumerate(order):
                r=data[arm,str(a),name]
                require(int(r['N'])==n and int(r['seed'])==(376195100+100*u+a if a else int(r0['seed'])))
                close(J,r['J_pb']);close(e,r['dJ_pb'])
                x[a,k]=float(r['net'])
                close(J*x[a,k]/n,r['pb'])
        z=np.hstack([x[0],x[1:].mean(axis=0)])
        g=np.zeros((m*2,m*2))
        for i in range(2*m):
            for j in range(i,2*m):
                r=gram[arm,str(i),str(j)]
                close(z[i]*8,r['sum_i']);close(z[j]*8,r['sum_j'])
                g[i,j]=g[j,i]=float(r['gram'])/64
        mean=z/n
        E=J**2*(g-n*np.outer(mean,mean))/(n*(n-1))
        require(np.min(np.linalg.eigvalsh(E))>=-1.e-8)
        v[arm]=J*mean,E+e**2*np.outer(mean,mean)
    v[Z]=v['double'][0]-v['nominal'][0],v['double'][1]+v['nominal'][1]
    for name,(mu,c) in v.items():
        for j,l in enumerate(order):
            r=sums[name,l];k=m+j
            close(r['original_pb'],mu[j]);close(r['fresh_pb'],mu[k]);close(r['covariance_pb2'],c[j,k])
            close(r['original_se'],math.sqrt(c[j,j]));close(r['fresh_se'],math.sqrt(c[k,k]))
            close(r['shift_pb'],mu[k]-mu[j]);close(r['shift_se'],math.sqrt(c[j,j]+c[k,k]-2*c[j,k]))
    for offset,kind in [(0,'original'),(m,'fresh')]:
        for mode in ('rate','shape'):
            sub=slice(offset,offset+13)
            a,b=[],[]
            for name in ARMS:
                t=v[name][0][sub];c=v[name][1][sub,sub]
                if mode=='shape':
                    p=t/t.sum();D=(np.eye(13)-p[:,None])/t.sum()
                    t=p;c=D@c@D.T
                a.append(t);b.append(c)
            stat=(a[1]-a[0])@np.linalg.pinv(b[0]+b[1],hermitian=True)@(a[1]-a[0])
            t=tests[kind,mode]
            close(t['chi2'],stat)
            require(int(t['rank'])==13-(mode=='shape'))
    return data,sums
def render(x,s):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.35,2.5),gridspec_kw={'width_ratios':[1,1.24]})
    for arm,col,legend,m in [('nominal',BLUE,'Nominal','o'),('double',RUST,'Doubled','s')]:
        y=[float(x[arm,str(k),'110_120']['pb']) for k in range(9)]
        a.plot(range(9),y,m,ms=4,color=col,label=legend)
        a.hlines(np.mean(y[1:]),.65,8.35,color=col,lw=1.1,ls='--')
    a.set_xticks(range(9),['Ref.',*range(1,9)])
    a.set_title('Second jet, 110–120 GeV',fontsize=9)
    a.set_ylabel('Bin integral (pb)')
    a.set_xlabel('Shower of the same hard records',fontsize=8)
    a.legend(ncol=2,fontsize=7.2,loc='upper right')
    a.set_ylim(min(20,a.get_ylim()[0]),a.get_ylim()[1]+9)
    names=['100_110','110_120','120_130','100_130']
    b.axhline(0,color=MID,lw=.85)
    for label,dz,key,col,m in [('Original',-.09,'original',BLUE,'o'),('Fresh mean',.09,'fresh',GREEN,'s')]:
        val=lambda h:[float(s[Z,w][key+'_'+h]) for w in names]
        b.errorbar(np.arange(4)+dz,val('pb'),yerr=val('se'),color=col,ms=4,ls='none',marker=m,lw=1,label=label)
    b.set_title('Doubled minus nominal (pb)',fontsize=9)
    b.set_xticks(range(4),[s.replace('_','–') for s in names],fontsize=7.2)
    b.set_xlabel('Second-jet transverse momentum (GeV)',fontsize=8)
    b.axvline(2.5,ls=':',lw=.9,color=MID)
    b.set_xlim(-.42,3.42)
    b.set_ylim(b.get_ylim()[0]-1,b.get_ylim()[1]+13)
    b.legend(ncol=2,fontsize=7.2,loc='upper right')
    for ax in (a,b):ax.grid(axis='y',ls=':')
    fig.subplots_adjust(left=.079,right=.98,bottom=.209,top=.86,wspace=.34)
    save(fig,'first_reshower')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);args=p.parse_args()
    path=lambda n:DATA/('first_reshower_'+n+'.csv')
    data=fetch(args.archive.resolve()) if args.archive else {k:read(path(k)) for k in NAMES}
    render(*verify(data))
    if args.archive:
        for k,t in data.items():write(path(k),t)
