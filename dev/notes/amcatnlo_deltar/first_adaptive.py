#!/usr/bin/env python3
"""Five independent files, two contrasts with a common reference and one direct repeat."""
import argparse,csv,math,sys
from pathlib import Path
from first_campaign import close
from first_folding import DATA,plt,mpl,read,write,save,require,BLUE,GREEN,RUST,LIGHT,MID,INK
mpl.rcParams['svg.hashsalt']='MG7-WpJ-frozen-allocation-repeat'
SAMPLES=['pilot32','suite32','pilot64','adaptive','repeat']
NAMES=['Earlier 32','Production 32','64 sites','Variable 1','Variable 2']
MEASURES=['hard','net','post']
LABELS=['Hard event','Net migration','Showered']
def extract(path):
    sys.path.insert(0,str(path/'dashboard'))
    import adaptive_results as a
    result=a.read(path/'studies/adaptive-repeat',path)
    tables=a.encode(result)
    return collect(result),list(csv.DictReader(tables['variable-direct'].decode().splitlines()))

def check_direct(rows):
    # These are comparisons of the two variable samples to each other.
    # Neither one is the pre-specified repeat against three fixed rules.
    require(len(rows)==186,'direct comparison coverage')
    flags=set()
    for mode in ('native','display'):
        for kind in ('absolute','shape'):
            tests=sorted((r for r in rows if r['pooling']==mode and r['kind']==kind),
                         key=lambda r:(float(r['p']),r['id']))
            require(tests and len({r['id'] for r in tests})==len(tests),mode,kind)
            level=0.
            for j,t in enumerate(tests):
                p=float(t['p'])
                require(len(tests)==int(t['family']) and 0<=p<=1 and 0<int(t['rank'])<=int(t['bins']))
                level=max(level,min(1.,p*(len(tests)-j)))
                close(level,float(t['holm']))
                if level<.05:flags.add((mode,kind,t['id']))
    require(flags=={('native',k,'wpj-08-2') for k in ('absolute','shape')},'angle flags')
def collect(z):
    budget={r['sample']:r for r in z['budget'] if int(r['stage'])==2}
    runs={r['sample']:r for r in z['runs']}
    cells={(r['contrast'],r['component']):r for r in z['focus'] if r['scheme']=='file'}
    rows=[]
    for tag in SAMPLES+['fixed','adaptive-fixed','repeat-fixed','repeat-adaptive','combined-fixed']:
        row=dict(sample=tag)
        for kind in MEASURES:
            q=cells[tag,kind]
            row[kind]=q['pb']
            row[kind+'_se']=q['se']
        q=cells[tag,'post']
        row.update(lo=q['lo95'],hi=q['hi95'],p=q['p'],z=q['z'])
        for key in ['seed','pre_pct','pre_se_pct','raw_pct','seconds_per_effective']:
            row[key]=runs.get(tag,{}).get(key,'')
        row['sites']=budget.get(tag,{}).get('mean_sites_per_allocation','')
        for test in ['absolute','shape']:
            t=[r for r in z['tests'] if r['pooling']=='display' and r['kind']==test and r['sample']==tag]
            row[test+'_count']=len(t)
            row[test+'_flags']=sum(r['holm']<.05 for r in t)
        rows.append(row)
    return rows
def verify(rows):
    d={r['sample']:r for r in rows}
    require(len(d)==len(rows)==10,'observations')
    require(len({int(d[k]['seed']) for k in SAMPLES})==5,'independent seeds')
    for key in ['adaptive','repeat']:
        q=d[key]
        require(16<=float(q['sites'])<=64 and int(q['absolute_count'])>0)
    for r in rows:
        close(float(r['hard'])+float(r['net']),r['post'])
        w=1.959963984540054*float(r['post_se'])
        close(float(r['post'])-w,r['lo'])
        close(float(r['post'])+w,r['hi'])
        close(float(r['post'])/float(r['post_se']),r['z'])
        close(math.erfc(abs(float(r['z']))/math.sqrt(2)),r['p'])
    for key,weights in [('fixed',[1/3]*3+[0,0]),('adaptive-fixed',[-1/3]*3+[1,0]),
                        ('repeat-fixed',[-1/3]*3+[0,1]),('repeat-adaptive',[0]*3+[-1,1]),
                        ('combined-fixed',[-1/3]*3+[.5,.5])]:
        for j in MEASURES:
            close(sum(w*float(d[t][j]) for w,t in zip(weights,SAMPLES)),d[key][j])
            close(math.sqrt(sum((w*float(d[t][j+'_se']))**2 for w,t in zip(weights,SAMPLES))),d[key][j+'_se'])
    return d
def plot(rows):
    d=verify(rows)
    fig,(a,b)=plt.subplots(1,2,figsize=(7.55,2.33),gridspec_kw={'width_ratios':[1,1.14]})
    a.set_title('A    Bin after showering',pad=11)
    mu=float(d['fixed']['post']);err=float(d['fixed']['post_se'])
    a.axvspan(mu-err,mu+err,color=LIGHT,alpha=.65)
    a.axvline(mu,color=MID,lw=1.05)
    for i,k in enumerate(SAMPLES):
        col=BLUE if i<3 else RUST if i==3 else GREEN
        a.errorbar(float(d[k]['post']),4-i,xerr=float(d[k]['post_se']),fmt='o',ms=4.4,lw=1.35,capsize=3,color=col)
    a.set(yticks=range(5),yticklabels=NAMES[::-1],ylim=(-.55,4.55),xlabel='Cross section [pb]')
    b.set_title('B    Change from fixed mean',pad=11)
    b.axvline(0,color=MID,lw=1.05)
    for i,k in enumerate(MEASURES):
        for j,t in enumerate(['adaptive-fixed','repeat-fixed']):
            b.errorbar(float(d[t][k]),2-i+.115*(-1)**j,xerr=float(d[t][k+'_se']),fmt='o',ms=4.4,lw=1.35,capsize=3,
                       color=[RUST,GREEN][j],label=None if i else ['Original','Repeat'][j])
    b.set(yticks=[0,1,2],yticklabels=LABELS[::-1],ylim=(-.9,2.48),xlabel='Signed difference [pb]')
    b.legend(loc='lower center',ncol=2,borderaxespad=.12,columnspacing=.9,handletextpad=.12,fontsize=8)
    for ax in [a,b]:
        ax.grid(axis='x')
        ax.tick_params(axis='y',length=0)
        ax.margins(x=.12)
        ax.locator_params(axis='x',nbins=4)
    fig.subplots_adjust(left=.144,right=.978,bottom=.201,top=.817,wspace=.66)
    save(fig,'first_adaptive')
if __name__=='__main__':
    pr=argparse.ArgumentParser();pr.add_argument('--archive',type=Path)
    a=pr.parse_args()
    file=DATA/'first_adaptive.csv'
    two=DATA/'first_adaptive_direct.csv'
    rows,direct=extract(a.archive.resolve()) if a.archive else (read(file),read(two))
    check_direct(direct)
    plot(rows)
    if a.archive:
        write(file,rows)
        write(two,direct)
