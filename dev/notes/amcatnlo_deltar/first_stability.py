#!/usr/bin/env python3
"""Separate the effects of channel fractions and event allocations in the 32-site runs.

Run with --archive /path/to/validation to extract the two pilot and two production
samples. Running without options replays the calculation on the stored tables.
"""
import argparse,math,hashlib,json
from pathlib import Path
from first_folding import DATA,read,write,require,mpl,plt,np,save,BLUE,INK,RUST,GREEN,LIGHT,MID
mpl.rcParams['svg.hashsalt']='MG7-independent-grids'
FILES=DATA/'first_stability_channels.csv'
OUT=DATA/'first_stability.csv'
DECOMP=DATA/'first_stability_decomposition.csv'
KEYS=('bb','wpj')
def close(x,y):
    require(math.isclose(float(x),float(y),rel_tol=1.e-9,abs_tol=1.e-10),x,y)
def export(root):
    hist=root/'studies/controls/historical'
    require(hashlib.sha256((hist/'SHA256SUMS').read_bytes()).hexdigest()=='61af49d972607ed5550e81378c0f8a4a89038ba08c8a3fe9a148fa47ce77878d','pilot')
    for line in (hist/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ')
        require(hashlib.sha256((hist/f).read_bytes()).hexdigest()==h,f)
    rows=[]
    for k in KEYS:
        for name,d in [('pilot',hist/k/'universal'),('production',root/'records'/k/'rb')]:
            r=json.loads((d/'rates.json').read_text())
            config=json.loads((d/'generation_grids.json').read_text())['settings']
            require(r['folding']=='4 4 2' and config['kl_sum']==1 and config['kernel']==2,k)
            if name=='production':require(config['version']==11 and config['lattice']==config['label_average']==1 and config['isr_control']==3,k)
            else:require(config['version']==1208,k)
            hard={b['channel']:b for b in read(d/'channel_rates.csv')}
            for x in read(d/'trial_rates.csv'):
                b=hard.pop(x['channel'])
                require(x['process']==k and x['n']==b['events'] and x['over']==b['over'],x['channel'])
                rows.append(dict(process=k,sample=name,channel=x['channel'],seed=r['seed'],sha256=r['sha256'],
                             negative=b['negative'],**{s:x[s] for s in ['n','trials','rate','rate_var','clipped','S','W','F','J_pb','max_closure']}))
            require(not hard,'missing proposals')
    write(FILES,rows)
def reduce(rows):
    scans=[];parts=[]
    pilots={(r['process'],r['variant']):r for r in read(DATA/'first_folding_pilots.csv')}
    for k in KEYS:
        arms=[]
        for name in ('pilot','production'):
            matches=[r for r in rows if r['process']==k and r['sample']==name]
            cells={r['channel']:r for r in matches}
            require(len(cells)==len(matches)=={'bb':5,'wpj':12}[k],k)
            n=sum(int(r['n']) for r in matches)
            require(n=={'bb':30000,'wpj':50000}[k],name)
            for r in matches:
                require(float(r['max_closure'])<1e-9 and int(r['n'])>0,r['channel'])
                close(r['rate'],sum(float(r[s]) for s in 'SWF'))
            def weighted(field):
                return 100*math.fsum(int(r['n'])*float(r[field]) for r in matches)/n
            seed,={int(r['seed']) for r in matches}
            digest,={r['sha256'] for r in matches}
            detail=dict(process=k,sample=name,seed=seed,sha256=digest,events=n,trials=sum(int(r['trials']) for r in matches),
                        all_neg=sum(int(r['negative']) for r in matches),pre_pct=weighted('rate'),
                        pre_se_pct=100*math.sqrt(math.fsum(int(r['n'])**2*float(r['rate_var']) for r in matches))/n,
                        clip_shift_pp=weighted('clipped')-weighted('rate'),**{s+'_pct':weighted(s) for s in 'SWF'})
            if name=='pilot':
                for f in detail:
                    if f not in ('process','sample','sha256'):close(detail[f],pilots[k,'universal'][f])
            scans.append(detail)
            arms.append(cells)
        require(arms[0].keys()==arms[1].keys() and scans[-2]['seed']!=scans[-1]['seed'] and scans[-2]['sha256']!=scans[-1]['sha256'],k)
        for c in sorted(arms[0]):
            a,b=(u[c] for u in arms)
            p,q=(int(z['n'])/n for z in (a,b))
            f,g=(100*float(z['rate']) for z in (a,b))
            vf,vg=(1e4*float(z['rate_var']) for z in (a,b))
            within=.5*(p+q)*(g-f);mix=.5*(f+g)*(q-p)
            close(within+mix,q*g-p*f)
            parts.append(dict(process=k,channel=c,rate_pp=within,allocation_pp=mix,total_pp=q*g-p*f,
                         rate_error=.5*(p+q)*math.sqrt(vf+vg),total_error=math.sqrt(p*p*vf+q*q*vg)))
        group=[r for r in parts if r['process']==k]
        close(sum(r['total_pp'] for r in group),scans[-1]['pre_pct']-scans[-2]['pre_pct'])
        close(math.sqrt(sum(r['total_error']**2 for r in group)),math.hypot(scans[-2]['pre_se_pct'],scans[-1]['pre_se_pct']))
        print(k,'production − pilot',sum(r['total_pp'] for r in group),'pp, within',sum(r['rate_pp'] for r in group),'pp')
    return scans,parts
def chart(parts):
    fig,ax=plt.subplots(1,2,figsize=(7.08,2.57),gridspec_kw={'width_ratios':[1.,1.02]})
    fig.subplots_adjust(left=.165,right=.988,bottom=.18,top=.84,wspace=.38)
    rows=[r for r in parts if r['process']=='bb']
    names=[r'$gg$   1',r'$gg$   2',r'$gg$   3',r'$q\bar q$   1',r'$\bar q q$   1']
    require([r['channel'].split('/')[0] for r in rows]==['P0_gg_bbx']*3+['P0_uux_bbx','P0_uxu_bbx'],'channels')
    xs=np.arange(5)[::-1]
    for a,title in zip(ax,('A    Within each channel','B    Event allocation')):
        a.set_title(title,pad=9)
        a.grid(axis='x')
        a.set_ylim(-.65,4.65)
        a.axvline(0,color=MID,linewidth=1)
        a.set_yticks(xs,names if a==ax[0] else ['']*5)
    vals=np.array([r['rate_pp'] for r in rows])*1000
    err=np.array([r['rate_error'] for r in rows])*1000
    ax[0].errorbar(vals,xs,xerr=err,fmt='o',markersize=4.1,elinewidth=1.3,capsize=2.7,color=GREEN)
    vals=np.array([r['allocation_pp'] for r in rows])*1.e6
    ax[1].barh(xs,vals,color=RUST,height=.43)
    ax[0].set_xlabel(r'$10^{-3}$ percentage points')
    ax[1].set_xlabel(r'$10^{-6}$ percentage points')
    save(fig,'first_stability')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--archive',type=Path)
    options=parser.parse_args()
    if options.archive:export(options.archive)
    records,changes=reduce(read(FILES))
    write(OUT,records);write(DECOMP,changes)
    chart(changes)
