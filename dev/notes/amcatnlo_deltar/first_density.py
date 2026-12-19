#!/usr/bin/env python3
"""History-summed W+2-jet control with doubled proposal density at fixed shower settings."""
from pathlib import Path
import argparse,sys,math
from first_campaign import unique,close
from first_folding import DATA,plt,mpl,np,read,write,save,require,GREEN,RUST,BLUE,MID,LIGHT
mpl.rcParams['svg.hashsalt']='MG7-active-screen-control'
FILES=['rates','tests','bins','focus']
NAMES=['nominal','double']
IDS=['05-5','06-1','06-3']
def file(k):return DATA/('first_density_'+k+'.csv')
def fetch(a):
    sys.path.insert(0,str(a/'dashboard'))
    import control_results
    src=a/'studies/controls'
    study=control_results.read(src,a)
    require('intensity' in study)
    d={k:read(src/'intensity'/(k+'.csv')) for k in FILES}
    d['bins']=[r for r in d['bins'] if r['id'] in ['wpjj-'+i for i in IDS]]
    return d
def verify(d):
    rates=unique(d['rates'],['sample'])
    test=unique(d['tests'],['id'])
    focus=unique(d['focus'],['sample'])
    require(len(rates)==len(focus)==2)
    require(all(t['process']=='wpjj' and t['candidate']=='double' and t['reference']=='nominal' for t in d['tests']+d['bins']))
    for prop in ['','shape_']:
        pairs=sorted((float(r[prop+'p']),float(r[prop+'p_holm'])) for r in d['tests'] if r[prop+'p'])
        m=0.
        for j,(p,v) in enumerate(pairs):
            m=max(m,min(1.,(len(pairs)-j)*p))
            require(math.isclose(m,v,rel_tol=1.e-8,abs_tol=1.e-270))
        print(prop or 'absolute',len(pairs),sum(v<.05 for _,v in pairs))
    for i,k in enumerate(NAMES):
        r=rates[k,];f=focus[k,]
        require(r['process']=='wpjj' and r['sites']=='32' and r['folding']=='442' and int(r['isr_control'])==3 and float(r['density'])==1+i)
        n,e,h,t=[int(f[x]) for x in ['events','overflow','hits','signed']]
        require(n==int(r['events'])==(8000 if i else 16000) and n>=h>=e>=0 and abs(t)<=h and (h-t)%2==0)
        J,dJ=float(r['J_pb']),float(r['dJ_pb'])
        close(f['pb'],J*t/n)
        close(f['integration_pb'],dJ*abs(t)/n)
        close(f['event_pb'],J/n*math.sqrt((n*h-t*t)/(n-1)))
        print(k,t,h,'overflow',e,'signed rate',f['pb'])
    x,y=[focus[k,] for k in NAMES]
    z=float(y['pb'])-float(x['pb'])
    e=math.hypot(*(float(r[h]) for r in [x,y] for h in ['event_pb','integration_pb']))
    print('>=3 jets above 30 GeV shift',z,e,'pb')
    for name in IDS:
        t=test['wpjj-'+name,]
        print(t['title'],t['p_holm'],t['shape_p_holm'])
def draw(d,process='wpjj'):
    fig,axes=plt.subplots(2,3,figsize=(7.35,3.57),height_ratios=[1.66,1.],sharex='col')
    for j,(tag,xlabel) in enumerate(zip(IDS,[r'$d_3$ (GeV)',r'$d_4$ (GeV)',r'Jets over 30 GeV'])):
        rs=sorted([r for r in d['bins'] if r['id']==process+'-'+tag],key=lambda r:int(r['ordinal']))
        require(rs and list(range(len(rs)))==[int(r['ordinal']) for r in rs])
        a,b=axes[:,j];visible=[]
        for r in rs:
            x,y,u,v=[float(r[col]) for col in ('d_y','r_y','d_e','r_e')]
            if min(float(r[k]) for k in ['d_n','r_n'])>=20 and x>2*u and y>0 and u>0 and v>0:visible.append(r)
        require(len(visible)>=2,'insufficient positive bins',tag)
        for i,(key,col,m,lab) in enumerate([('d',BLUE,'o','Nominal'),('r',GREEN,'D','Doubled intensity')]):
            def vals(f):return np.array([float(r[f]) for r in visible])
            x=(vals('lo')+vals('hi'))/2
            x=x+(i-.5)*(vals('hi')-vals('lo'))*.17
            a.errorbar(x,vals(key+'_y'),yerr=vals(key+'_e'),color=col,marker=m,ms=3.15,lw=.85,ls='none',label=lab)
        x=(vals('lo')+vals('hi'))/2
        z=vals('r_y')/vals('d_y')
        s=np.hypot(vals('r_e'),z*vals('d_e'))/vals('d_y')
        b.axhline(1,color=MID,lw=.7)
        b.errorbar(x,z,xerr=(vals('hi')-vals('lo'))/2,yerr=s,color=RUST,marker='s',ms=2.7,ls='none',lw=.8)
        for ax in (a,b):ax.grid(axis='y',ls=':')
        a.set_yscale('log')
        a.set_title('pb / GeV' if j<2 else 'pb',loc='left',fontsize=8)
        b.set_xlabel(xlabel)
        if j==0:b.set_ylabel('Double / nominal',fontsize=7.6)
        if j==2:b.set_xticks([i for i in range(12) if min(x)-.2<=i<=max(x)+.2])
    fig.subplots_adjust(left=.084,right=.985,bottom=.157,top=.853,wspace=.39,hspace=.085)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.55,1.02),ncol=2)
    save(fig,'first_density')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);a=p.parse_args()
    d=fetch(a.archive.resolve()) if a.archive else {k:read(file(k)) for k in FILES}
    verify(d);draw(d)
    if a.archive:
        for k,v in d.items():write(file(k),v)
