#!/usr/bin/env python3
"""Jet-cut response from the signed event classes. Refresh with --archive /path/to/validation."""
from pathlib import Path
import argparse,sys,math,itertools
from first_folding import DATA,read,write,require,save,plt,mpl,np,GREEN,BLUE,RUST,MID,LIGHT,INK
from first_campaign import close
mpl.rcParams['svg.hashsalt']='MG7-Zj-cuts'
def output(k):return DATA/('first_jet_scan_'+k+'.csv')
cuts=(30,40,50,70,100)
combos={(20,1):'a',(30,1):'b',(20,2):'c',(30,2):'d'}
def scan(samples,cells):
    rates={}
    for s in samples:
        n=int(s['events']);g=s['arm']
        require((n,g)==(50000,combos[int(s['Tg']),int(float(s['q0']))]))
        box=[c for c in cells if c['arm']==g]
        require(sum(int(c['events']) for c in box)==n)
        for ix,T in enumerate(cuts):
            for recoil in (0,10):
                group=[c for c in box if int(c['jet'])>ix and (not recoil or 0<=int(c['recoil'])<=1)]
                h=sum(int(c['events']) for c in group)
                z=sum(int(c['events'])*int(c['sign']) for c in group)
                w=math.fsum(float(c['norm'])*int(c['sign']) for c in group)
                j=float(s['J']);dj=float(s['dJ'])
                var=j*j*(h/n-(z/n)**2)/(n-1)+(dj*z/n)**2
                rates[g,T,recoil]=(z*j/n,math.sqrt(var),w*j/n)
    require(len(rates)==40)
    out=[]
    for T,Q in itertools.product(cuts,(0,10)):
        for g,u,v in ((1,'a','b'),(2,'c','d')):
            x,dx,s=rates[u,T,Q];y,dy,t=rates[v,T,Q]
            change=y-x;se=math.hypot(dx,dy)
            out.append(dict(resolution=g,threshold=T,recoil=Q,low=x,low_error=dx,high=y,high_error=dy,
                diff=change,diff_error=se,ratio_pct=100*(y/x-1),ratio_error=100*math.sqrt((dy/x)**2+(dx*y/x**2)**2),
                corrected_diff=t-s,p=math.erfc(abs(change/se)/math.sqrt(2)),holm=''))
    family=sorted([r for r in out if r['threshold']==50],key=lambda r:r['p'])
    q=0.
    for n,r in enumerate(family):
        r['holm']=q=min(1.,max(q,(4-n)*r['p']))
    return out
def check(data):
    out=scan(data['samples'],data['cells'])
    ref={(int(r['level']),int(r['jet']),int(r['recoil'])):r for r in data['contrasts'] if r['effect']=='threshold'}
    for x in out:
        y=ref[x['resolution'],x['threshold'],x['recoil']]
        for a,b in [('diff','difference_pb'),('diff_error','se_pb'),('ratio_pct','relative_pct'),
                    ('ratio_error','relative_se_pct'),('corrected_diff','corrected_difference_pb'),('p','p')]:
            close(x[a],y[b])
        if x['holm']!='':close(x['holm'],y['p_holm'])
    return out
def plot(out):
    fig,axs=plt.subplots(1,2,figsize=(7.28,2.73),sharey=True)
    for ax,R,title in zip(axs,[0,10],['Any recoil','Recoil below 10 GeV']):
        ax.set_title(title,fontsize=9.7)
        ax.axhline(0,color=MID,lw=1,zorder=1)
        ax.set_xticks(range(len(cuts)),[str(k) for k in cuts]);ax.set_xlim(-.44,len(cuts)-.56)
        ax.axvspan(1.62,2.38,color='#EDF4F4',zorder=0)
        ax.grid(axis='y',ls=':',color=LIGHT)
        for z,col,off,marker in ((1,GREEN,-.12,'D'),(2,RUST,.12,'o')):
            d=[r for r in out if r['resolution']==z and r['recoil']==R]
            ax.errorbar(np.arange(5)+off,[r['ratio_pct'] for r in d],yerr=[r['ratio_error'] for r in d],
                        color=col,fmt=marker,ms=4.5,lw=1.15,capsize=2.1,label=rf'$q_0 = {z}$ GeV')
    axs[0].set_ylabel('Change (%)')
    fig.subplots_adjust(left=.104,right=.976,wspace=.12,bottom=.26,top=.856)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower right',ncol=2,frameon=False,fontsize=8.4)
    fig.text(.078,.05,'Leading jet threshold after showering (GeV)',fontsize=8.5,color=INK)
    save(fig,'first_jet_scan')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    if a.archive:
        v=a.archive.resolve()
        sys.path.insert(0,str(v/'dashboard'))
        import jetcut_scan
        data=jetcut_scan.read(v/'studies/jet-variation',v);out=check(data)
        for key in ('samples','cells'):write(output(key),data[key])
    else:out=scan(read(output('samples')),read(output('cells')))
    # The last bit of libm erfc varies between platforms. Keep all tests at
    # full precision and fix only the printed precision of the two p columns.
    rows=[dict(x,p=format(x['p'],'.13g'),holm='' if x['holm']=='' else format(x['holm'],'.13g')) for x in out]
    write(output('summary'),rows)
    plot(out)
    for x in out:
        if x['threshold']==50:print(x['recoil'],x['resolution'],x['ratio_pct'],x['ratio_error'],x['holm'])
