#!/usr/bin/env python3
"""Recompute the signed heavy-quark recoil test from integer migration cells.

With --archive, recover the event-free tables and compare to the archived
integrals and signed rate differences. Rebuild locally with no arguments.
"""
import argparse
from collections import defaultdict
import hashlib
import math
from pathlib import Path

from first_campaign import DATA, read, write, require, close, unique, save, plt, mpl, GREEN, BLUE, RUST
from first_folding import INK

mpl.rcParams['svg.hashsalt']='MG7-signed-recoil'
NAME='first_bb_threshold'
LABELS={'df':'Folded Δ','pilot':'32-site pilot','nominal':'32-site Δr','cut':'With cut'}
LOW=('zero','soft')
WINDOWS={'first':LOW,'zero':('zero',),'soft':('soft',),'band':('band',),'high':('high',)}
def path(t):
    return DATA/(NAME+('_'+t if t else '')+'.csv')

def checksum(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def fetch(src,interim):
    tags=tuple(LABELS)[:2] if interim else tuple(LABELS)
    if not interim:
        pairs=[q.split('  ',1) for q in (src/'SHA256SUMS').read_text().splitlines()]
        require(len(dict(pairs))>0 and all(checksum(src/name)==digest for digest,name in pairs),'study checksum')
    cells=[];samples=[]
    for tag in tags:
        folder=src/tag
        for line in (folder/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            require(checksum(folder/name)==digest,'sample checksum')
        r,=read(folder/'files.csv')
        require(r['sample']==tag)
        samples.append({k:r[k] for k in ('sample','hard','shower','seed','shower_seed','all_events','all_neg',
                                          'J_pb','dJ_pb','primary_count','primary_net','primary_channel_shift')})
        joined=defaultdict(lambda:[0,0,[]])
        for a in read(folder/'migrations.csv'):
            key=tuple(a[k] for k in ('sample','category','restored','hard','shower','first'))
            unit=joined[key]
            sign=int(a['sign'])
            require(sign in (-1,1) and a['sample']==tag)
            unit[0]+=int(a['count'])
            unit[1]+=sign*int(a['count'])
            unit[2].append(sign*float(a['within_sum']))
        for key,(hits,net,weighted) in sorted(joined.items()):
            cells.append(dict(zip(('sample','category','outer','hard','shower','first'),key),
                              hits=hits,net=net,within=math.fsum(weighted)))
    write(path('cells'),cells)
    write(path('inputs'),samples)

def reduce():
    meta=read(path('inputs'));cells=read(path('cells'))
    unique(cells,('sample','category','outer','hard','shower','first'))
    tags=[d['sample'] for d in meta]
    require(tags in (list(LABELS),list(LABELS)[:2]))
    require(set(tags)=={x['sample'] for x in cells})
    for k in ('hard','shower','seed','shower_seed'):
        require(len(set(d[k] for d in meta))==len(meta))
    output=[]
    for d in meta:
        tag=d['sample']
        a=[r for r in cells if r['sample']==tag]
        n=int(d['all_events']);j=float(d['J_pb'])/1e6;dj=float(d['dJ_pb'])/1e6
        require(n==30000 and sum(int(r['hits']) for r in a)==n)
        require(sum(int(r['net']) for r in a)==n-2*int(d['all_neg']))
        for r in a:
            require((r['hard']=='zero')==(r['category'] in ('S0','S')))
            require((r['shower']=='zero')==(r['hard']=='zero' and r['first']=='empty'))
            require(int(r['hits'])>=abs(int(r['net'])) and (int(r['hits'])-int(r['net']))%2==0)
            if r['outer']=='FSR_low':require(r['category']=='W' and tag!='cut')
        low=[r for r in a if r['outer']=='FSR_low']
        if tag=='pilot':
            require(sum(int(r['hits']) for r in low)==258)
            require(sum(int(r['net']) for r in low)==258)
            require(sum(int(r['hits']) for r in low if r['hard'] in LOW)==7)
            require(sum(int(r['hits']) for r in low if r['shower'] in LOW)==9)
            require(sum(int(r['hits']) for r in low if r['hard'] in LOW and r['shower'] in LOW)==1)
        for w,cut in WINDOWS.items():
            part=[r for r in a if r['shower'] in cut]
            hits=sum(int(r['hits']) for r in part)
            net=sum(int(r['net']) for r in part)
            wt=math.fsum(float(r['within']) for r in part)
            if w=='first':
                close(hits,d['primary_count']);close(net,d['primary_net'])
                close(wt-net,d['primary_channel_shift'])
            event=j*math.sqrt((n*hits-net*net)/(n-1))/n
            integ=dj*abs(net)/n
            output.append(dict(sample=tag,window=w,hits=hits,net=net,rate=j*net/n,
                               event=event,integration=integ,se=math.hypot(event,integ),within=j*wt/n,
                               low=sum(int(r['net']) for r in part if r['outer']=='FSR_low')))
    write(path(''),output)
    return unique(output,('sample','window')),tags

def comparisons(rates,tags,archive):
    pairs=[('pilot','df')]
    if 'nominal' in tags:pairs.extend([('nominal','df'),('cut','df'),('cut','nominal')])
    check=unique(read(archive/'contrasts.csv'),('candidate','reference','window')) if archive else None
    rows=[]
    for a,b in pairs:
        for w in WINDOWS:
            x,y=rates[a,w],rates[b,w]
            di=x['rate']-y['rate']
            e=math.hypot(x['event'],y['event'])
            m=math.hypot(x['integration'],y['integration'])
            se=math.hypot(e,m)
            if check:
                old=check[a,b,'primary' if w=='first' else w]
                for k,z in [('diff_pb',di),('event_pb',e),('integration_pb',m),('se_pb',se)]:
                    close(z,float(old[k])/1e6)
            if a=='cut' and b=='nominal':
                var0=rates['df',w]['se']**2
                close(se**2,(x['se']**2+var0)+(y['se']**2+var0)-2*var0)
            rows.append(dict(candidate=a,reference=b,window=w,diff=di,event=e,integration=m,se=se,
                             within=x['within']-y['within']))
    write(path('contrasts'),rows)
    for r in rows:
        if r['window']=='first':
            print(r['candidate'],r['reference'],'%.4g ± %.3g µb'%(r['diff'],r['se']))

def draw(rates,tags):
    fig,axes=plt.subplots(1,2,figsize=(7.0,1.14+.29*len(tags)),width_ratios=[1,1])
    fig.subplots_adjust(left=.153,right=.982,bottom=.21,top=.78,wspace=.17)
    for i,(ax,w,title) in enumerate(zip(axes,('zero','soft'),('No resolved branch','Nonzero recoil below 0.25 GeV'))):
        ax.set_title(title,fontsize=9,loc='left')
        ax.grid(axis='x')
        ax.set_yticks(range(len(tags)),[LABELS[t] for t in tags] if i==0 else ['']*len(tags))
        ax.set_ylim(len(tags)-.48,-.52)
        ax.tick_params(axis='y',length=0)
        numbers=[]
        for j,key in enumerate(tags):
            c={'df':INK,'pilot':BLUE,'nominal':GREEN,'cut':RUST}[key]
            r=rates[key,w];v=r['rate'];e=r['se']
            numbers.append(v+e)
            ax.barh(j,v,color=c,height=.48,alpha=.92)
            ax.errorbar(v,j,xerr=e,fmt='none',ecolor=INK,lw=1,capsize=2)
            ax.annotate(f'{v:.2f}',(v+e,j),xytext=(4,0),textcoords='offset points',va='center',fontsize=8)
        ax.set_xlim(0,max(numbers)*1.24)
        ax.set_xlabel('Signed rate [μb]',fontsize=8.5,labelpad=1)
    save(fig,NAME)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--pilot-study',type=Path)
    args=parser.parse_args()
    require(not (args.pilot_study and args.archive))
    src=args.archive/'studies/bottom-threshold' if args.archive else None
    if src or args.pilot_study:fetch(src or args.pilot_study,bool(args.pilot_study))
    totals,names=reduce()
    comparisons(totals,names,src)
    draw(totals,names)
