#!/usr/bin/env python3
"""Paired replacement of MINT radiation grids on fixed bottom-pair proposals.

--archive verifies the source release against the hard samples. The small
tables alongside the note suffice to reproduce the plots and check the
six-order attribution without access to the event records.
"""
from pathlib import Path
import argparse,itertools,sys,math
from first_campaign import unique,close
from first_folding import DATA,plt,mpl,np,read,write,save,require,BLUE,GREEN,RUST,LIGHT,MID,INK
mpl.rcParams['svg.hashsalt']='MG7-bottom-grid-replacement'
OUT=DATA/'first_grid_effect.csv'
TAIL=DATA/'first_grid_influence.csv'
MAP=['production','energy','polar','energy-polar','azimuth','energy-azimuth','polar-azimuth','pilot']
NAMES=['Production','Energy','Polar angle','Energy + polar','Azimuth','Energy + azimuth','Polar + azimuth','Pilot']
CONTRAST=['share-energy','share-polar','share-azimuth','pilot-minus-production','effect-uniform-phi-production','effect-smooth-production']
LABELS=['Energy','Polar angle','Azimuth','Joint change','Uniform azimuth','Node smoothing']
def extract(path):
    sys.path.insert(0,str(path/'dashboard'))
    import grid_display as g
    primary=g.read(path/'studies/grid-effect',path)
    return table(primary),read(primary['influence'])
def table(data):
    splits=data['splits'];n=sum(int(r['proposals']) for r in splits)
    y=sum(int(r['Ydiff']) for r in splits)
    out=[]
    for (mode,w,name),r in data['summary'].items():
        if w!='event':continue
        direct=data['measures'][mode,name]
        out.append(dict(**r,**{'direct_'+k:v for k,v in direct.items() if k not in ('sample','contrast')},
                        proposals=n if mode=='all' else n-len(splits),workers=len(splits),Ydiff=y))
    return out
def plot(q,smoke=False):
    idx=unique(q,['sample','contrast'])
    require(len(q)==58)
    fields=['pre','S','W','F','signed_change','direct_pre_pct','direct_I_pb','direct_N_pb','direct_J_pb','direct_signed_delta_pb']
    for mode in ['all','drop-first']:
        def get(z,k):return float(idx[mode,z][k])
        for name in [c for s,c in idx if s==mode]:
            for k in fields:
                require(math.isfinite(get(name,k)) and 0<=get(name,k+'_se')<math.inf)
            if not smoke:
                require(get(name,'workers')==52 and get(name,'proposals')==52*(2400-(mode=='drop-first')))
            close(get(name,'pre'),sum(get(name,f) for f in ['S','W','F']))
        for key in fields:
            v=[get(c,key) for c in MAP]
            scale=max(1.e-15,max(map(abs,v)))
            def same(a,b):require(abs(a-b)<=max(1.e-8*scale,1.e-12),a,b,key)
            delta=v[7]-v[0]
            same(delta,get('pilot-minus-production',key))
            for j,name in zip((1,2,4),CONTRAST[:3]):
                terms=[]
                for order in itertools.permutations((1,2,4)):
                    b=sum(order[:order.index(j)])
                    terms.append(v[b+j]-v[b])
                same(sum(terms)/6,get(name,key))
            same(sum(get(c,key) for c in CONTRAST[:3]),delta)
            for j in range(1,8):
                same(sum((-1)**((j^s).bit_count())*v[s] for s in range(8) if j&s==s),get('increment-'+MAP[j],key))
            for mode0 in ['uniform-phi','smooth']:
                for ref in ['pilot','production']:
                    same(get(mode0+'-'+ref,key)-get(ref,key),get('effect-'+mode0+'-'+ref,key))
        for name in MAP:
            J=get(name,'direct_J_pb');N=get(name,'direct_N_pb');I=get(name,'direct_I_pb')
            require(J>0 and 0<=N<=J)
            close(get(name,'direct_pre_pct'),100.*N/J)
            close(I,J-2*N)
        print(mode,'pilot minus production',*[get(CONTRAST[3],k) for k in ('pre','pre_se','direct_signed_delta_pb','direct_signed_delta_pb_se')])
    def val(c,k):return float(idx['all',c][k])
    fig,axes=plt.subplots(1,2,figsize=(7.35,3.16))
    for ax,keys,labels,title in zip(axes,[MAP,CONTRAST],[NAMES,LABELS],['Pilot axes substituted','Change from production']):
        ax.grid(True,axis='x',ls=':')
        ax.set_yticks(range(len(keys)),labels)
        ax.set_ylim(len(keys)-.6,-.6)
        ax.spines[['left','bottom']].set_visible(False)
        ax.tick_params(axis='y',length=0)
        ax.set_title(title,loc='left')
        for j in np.arange(.5,len(keys)-1):ax.axhline(j,lw=.3,color=LIGHT)
        for key,color,m,dy,leg in [('pre',GREEN,'D',-.14,'Fixed event counts'),('direct_pre_pct',RUST,'s',.14,'Envelope normalisation')]:
            ax.errorbar([val(c,key)*1000 for c in keys],np.arange(len(keys))+dy,
                      xerr=[val(c,key+'_se')*1000 for c in keys],color=color,ls='none',capsize=2,lw=.9,marker=m,ms=3.6,label=leg)
    axes[1].axvline(0,color=MID,lw=.9,zorder=0)
    axes[1].axhline(3.5,color=MID,lw=.75)
    axes[0].set_xlabel('Negative fraction (per 100,000)')
    axes[1].set_xlabel('Paired difference (per 100,000)')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.55,-.016))
    fig.subplots_adjust(left=.175,right=.982,bottom=.249,top=.883,wspace=.68)
    save(fig,'first_grid_effect')
def verify_tail(q,tail):
    # Deletion diagnostics computed before reducing the individual proposals.
    idx=unique(q,['sample','contrast'])
    require(len(tail)==2 and {r['sample'] for r in tail}=={'all','drop-first'})
    for r in tail:
        u=idx[r['sample'],'pilot-minus-production']
        require(int(r['draws'])==int(u['proposals']))
        close(float(r['change_pp']),float(u['pre']))
        close(float(r['se_pp']),float(u['pre_se']))
        a,b,c=(float(r['top_'+key]) for key in ['one','ten','hundred'])
        require(0<a<=b<=c<=1 and b<=10*a and c<=10*b)
        require(1/a<=float(r['effective_contributors'])<=min(1/(a*a),10/(b*b),100/(c*c)))
        require(float(r['omit_range_min_pp'])<=float(r['omit_top_one_pp'])<=float(r['omit_range_max_pp']))
if __name__=='__main__':
    pr=argparse.ArgumentParser();pr.add_argument('--archive',type=Path)
    a=pr.parse_args()
    q,tail=extract(a.archive.resolve()) if a.archive else (read(OUT),read(TAIL))
    verify_tail(q,tail)
    plot(q)
    if a.archive:
        write(OUT,q)
        write(TAIL,tail)
