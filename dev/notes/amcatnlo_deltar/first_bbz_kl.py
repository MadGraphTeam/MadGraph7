#!/usr/bin/env python3
"""Independent four-site control and paired before-writing decomposition.

Build the figure and verify the two tables from the committed inputs. With
--archive, start with studies/bbz-isolation and studies/bbz-anchors.
"""
import sys,argparse,math,itertools
from pathlib import Path
from first_folding import read,write,require,DATA,plt,mpl,np,save,INK,GREEN,BLUE,RUST,MID
from first_campaign import close,unique
from first_bbz import collapse,compute
mpl.rcParams['svg.hashsalt']='MG7-Delta-r-bbZ-KL-control'
TAGS=['rf','rk','rb']
NAMES=['4 sites','4 + KL','32 + KL']
PAIRS=[('rk','rf'),('rb','rk'),('rb','rf')]
LEG=['ISR','FSR','all']
COND=['full','bounded','without_first']
def file(k):return DATA/('first_bbZ_kl_'+k+'.csv')
def fetch(a):
    sys.path.insert(0,str(a/'dashboard'))
    import bbz_isolate as control,bbz_anchor
    k=a/'studies/bbz-isolation';p=a/'studies/bbz-anchors'
    control.read(k,a);bbz_anchor.read(p,a)
    groups,sources=collapse(k,TAGS,NAMES)
    channels=[r for r in read(p/'channels.csv') if r['channel'].startswith('P0_gg_') and
              r['key'] in {f'gg_{g}_{w}' for g in LEG for w in ('W','d2')}]
    workers=read(k/'workers.csv')
    v=contrast(groups,sources)
    d=unique(read(k/'primary.csv'),['candidate','reference'])
    for r in v[:2]:
        x=d[r['candidate'],r['reference']]
        for c in ['diff_pb','se_pb','p_holm','channel_pb']:close(x[c],r[c])
    y=unique([r for r in read(p/'summary.csv') if r['weights']=='J'],['key','selection'])
    for r in paired(channels):
        q=y[r['key'],r['selection']]
        for c in ['KL_pb','shadow_pb','change_pb','change_proposal_se_pb','change_integration_se_pb','max_draw_pb']:
            close(q[c],r[c])
    return groups,sources,workers,channels
def contrast(groups,sources):
    r=unique(compute(groups,sources,TAGS,NAMES),['method','window','stage'])
    a=[r[m,'d10','shower'] for m in TAGS]
    z=[]
    for m,n in PAIRS:
        l,q=[r[k,'d10','shower'] for k in [m,n]]
        gap=l['pb']-q['pb'];err=math.hypot(l['se_pb'],q['se_pb'])
        hard,move=[r[m,'d10',s]['pb']-r[n,'d10',s]['pb'] for s in ('hard','migration')]
        close(hard+move,gap)
        z.append(dict(candidate=m,reference=n,hard_pb=hard,migration_pb=move,diff_pb=gap,se_pb=err,channel_pb=l['channel_pb']-q['channel_pb'],
                      p=math.erfc(abs(gap)/(math.sqrt(2)*err)),p_holm=''))
    close(z[0]['diff_pb']+z[1]['diff_pb'],z[2]['diff_pb'])
    close(z[0]['se_pb']**2+z[1]['se_pb']**2-2*a[1]['se_pb']**2,z[2]['se_pb']**2)
    q,h=sorted(z[:2],key=lambda x:x['p'])
    q['p_holm']=min(1.,2*q['p']);h['p_holm']=max(h['p'],q['p_holm'])
    return z
def paired(rows):
    by=unique(rows,['channel','key','selection'])
    channels=sorted({r['channel'] for r in rows})
    require(channels and all(c.startswith('P0_gg_') for c in channels))
    out=[]
    for name,sel,g in itertools.product(('W','d2'),COND,LEG):
        key=f'gg_{g}_{name}'
        r=[by[c,key,sel] for c in channels]
        terms=[(float(x['J']),float(x['dJ']),float(x['change'])) for x in r]
        for x in r:
            close(float(x['KL'])-float(x['shadow']),x['change'])
            require(int(x['trials'])>1 and float(x['J'])>0)
        a,b=[math.fsum(float(x['J'])*float(x[k]) for x in r) for k in ('KL','shadow')]
        v=math.fsum(j*j*float(x['var_change']) for (j,d,gap),x in zip(terms,r))
        u=math.fsum((d*gap)**2 for j,d,gap in terms)
        out.append(dict(key=key,selection=sel,KL_pb=a,shadow_pb=b,change_pb=a-b,
                        change_proposal_se_pb=math.sqrt(v),change_integration_se_pb=math.sqrt(u),
                        max_draw_pb=max(float(x['J'])*float(x['max_abs_draw']) for x in r)))
    r=unique(out,['key','selection'])
    for w,sel in itertools.product(('W','d2'),COND):
        for a in ('KL_pb','shadow_pb','change_pb'):
            t=[r[f'gg_{g}_{w}',sel][a] for g in LEG]
            close(t[0]+t[1],t[2])
    require(len(rows)==len(out)*len(channels))
    return out
def draw(summary):
    u=unique(summary,['key','selection'])
    fig,axs=plt.subplots(1,2,figsize=(7.32,2.18))
    labels=['Incoming','Outgoing','Combined'];series=['Full','Bounded','Omit first']
    for j,(ax,w,title) in enumerate(zip(axs,('W','d2'),['All winning emissions',r'Below $d_2=10$ GeV'])):
        ax.set_title(title,fontsize=9.8,loc='left',pad=6)
        for h,(sel,name,col) in enumerate(zip(COND,series,(GREEN,RUST,BLUE))):
            r=[u[f'gg_{g}_{w}',sel] for g in LEG]
            offsets=np.arange(3)+(h-1)*.22
            ax.errorbar([float(x['change_pb']) for x in r],offsets,
                xerr=[math.hypot(float(x['change_proposal_se_pb']),float(x['change_integration_se_pb'])) for x in r],
                fmt=['o','s','^'][h],markersize=3.8,capsize=1.7,lw=1,label=name,color=col)
        ax.axvline(0,color=MID,lw=.8);ax.set_yticks(range(3),labels if j==0 else ['']*3)
        ax.set_ylim(2.54,-.54);ax.tick_params(axis='y',length=0)
        ax.spines[['left','bottom']].set_visible(False)
        ax.grid(axis='x',ls=':',lw=.5)
        ax.margins(x=.09)
    fig.subplots_adjust(left=.125,right=.986,top=.815,bottom=.266,wspace=.14)
    h,l=axs[0].get_legend_handles_labels()
    fig.legend(h,l,loc='lower left',bbox_to_anchor=(.09,-.024),frameon=False,ncol=3,fontsize=8,handletextpad=.12,columnspacing=.88)
    fig.text(.981,.045,'KL minus local (pb)',color=INK,ha='right',fontsize=8.8)
    save(fig,'first_bbz_kl')
def run(archive):
    keys=['cells','sources','workers','channels']
    items=fetch(archive.resolve()) if archive else [read(file(k)) for k in keys]
    g,s,w,c=items
    workers=unique(w,['sample'])
    require(set(workers)=={(k,) for k in TAGS})
    for x in s:
        k=x['method'];r=workers[k,]
        require(r['hard']==x['hard'] and r['shower']==x['shower'] and int(r['sites'])==(32 if k=='rb' else 4)
                and int(r['KL'])==int(k!='rf'))
        close(r['raw_pct'],int(x['all_neg'])/100)
    dif=contrast(g,s);summ=paired(c)
    if archive:
        for k,a in zip(keys+['contrasts','changes'],[*items,dif,summ]):write(file(k),a)
    else:
        for name,fresh in [('contrasts',dif),('changes',summ)]:
            saved=read(file(name));require(len(saved)==len(fresh))
            for p,t in zip(saved,fresh):
                for a,value in t.items():
                    if isinstance(value,str):require(value==p[a])
                    else:close(value,p[a])
    draw(summ)
    print('Physical comparisons',len(dif),'paired estimates',len(summ))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path);run(ap.parse_args().archive)
