#!/usr/bin/env python3
"""Rebuild the bottom-pair recoil figure and check the signed zero-bin table.

Run with --archive PATH to read the six-method validation and the independently
verified studies/bottom/paired directory. Without arguments use the checked-in
tables. Rates in pb, densities in pb/GeV. One microbarn is 10^6 pb.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from first_campaign import DATA, close, unique, read, write, save, plt, mpl, require, BLUE, GREEN, RUST

mpl.rcParams['svg.hashsalt'] = 'MG7-bottom-recoil'
METHODS = ('df','rf','rb')
STYLE = [('Δ, 4 sites','o',BLUE), ('Δr, 4 sites','s',RUST), ('Δr, 32 + KL','D',GREEN)]
CUTS = ('zero','first_bin','above_0.25_below_1.75')


def fetch(root, study, methods):
    manifest = study/'MANIFEST.sha256'
    if manifest.exists():
        for r in manifest.read_text().splitlines():
            sha, name = r.split('  ', 1)
            require(hashlib.sha256((study/name).read_bytes()).hexdigest()==sha, name)
    else:
        require(len(methods)<3, 'missing study manifest')
    sources = unique(read(study/'branch_sources.csv'), ('method',))
    branches = unique(read(study/'branches.csv'), ('method','category','selection','first'))
    campaign = unique(read(DATA/'first_campaign.csv'), ('process','method'))
    rates = unique(read(study/'rates.csv'), ('method','selection'))
    moves = unique(read(study/'contrasts.csv'), ('method',))
    out = []
    for m in methods:
        a = campaign['bb',m]
        src = sources[m,]
        require((src['hard'],src['shower'],src['entries'],src['seed']) ==
                (a['sha256'],a['output'],a['all_events'],a['shower_seed']), 'source',m)
        close(a['J_pb'],src['J_pb'])
        close(a['dJ_pb'],src['dJ_pb'])
        born = 'S' if m=='df' else 'S0'
        z = rates[m,'zero']
        for t in ('zero','all'):
            x = branches[m,born,t,'empty']
            require((x['count'],x['signed'])==(z['count'],z['signed']), 'empty Born records',m)
        row = dict(method=m, born=branches[m,born,'all','all']['count'])
        for c, n in zip(CUTS, ('zero','first','above')):
            for f in ('count','signed','pb','se_pb'):
                row[n+'_'+f] = rates[m,c][f]
        for f in ('fraction','fraction_se'):
            row[f] = moves[m,][f] if m!='df' else ''
        out.append(row)
    bins = [r for r in read(root/'data/bb/display.csv')
            if r['id']=='bb-01-4' and r['method'] in methods]
    return out, [{k:r[k] for k in ('method','low','high','central','uncertainty','entries')} for r in bins]


def validate(rates, bins, methods):
    campaign = unique(read(DATA/'first_campaign.csv'), ('process','method'))
    out = {}
    cov = {}
    require([r['method'] for r in rates]==list(methods) and len(bins)==len(methods)*28,'coverage')
    for r in rates:
        m = r['method']
        c = campaign['bb',m]
        J,e,n = float(c['J_pb']),float(c['dJ_pb']),int(c['all_events'])
        require(int(r['zero_count']) <= int(r['born']) <= n,'Born count')
        def moment(a,b):
            x,y = int(r[a+'_signed'])/n,int(r[b+'_signed'])/n
            common = a if a==b else 'zero'
            return J*J*(int(r[common+'_count'])/n-x*y)/(n-1)+e*e*x*y
        for f in ('zero','first','above'):
            hits, sig = int(r[f+'_count']),int(r[f+'_signed'])
            require(abs(sig)<=hits<=n and (hits-sig)%2==0,'counts')
            close(J*sig/n,r[f+'_pb'])
            close(np.sqrt(moment(f,f)),r[f+'_se_pb'])
        cov[m] = moment('zero','first')
        use = [x for x in bins if x['method']==m]
        a,b,v,s,t = np.array([[float(x[f]) for x in use]
                               for f in ('low','high','central','uncertainty','entries')])
        require(len(a)==28 and a[0]==0 and b[0]==.25 and b[-1]==15 and
                np.all(a[1:]==b[:-1]) and np.all(a<b) and np.all(s>0),'bins')
        for which,mask in [('first',a==0),('above',(a>=.25)&(b<=1.75))]:
            close(((b-a)*v)[mask].sum(),r[which+'_pb'])
            close(t[mask].sum(),r[which+'_count'])
        if m!='df':
            def diff(f): return float(r[f])-float(rates[0][f])
            def var(f): return sum(float(x[f])**2 for x in (r,rates[0]))
            d = diff('first_pb')
            q = diff('zero_pb')/d
            close(q,r['fraction'])
            close(np.sqrt(var('zero_se_pb')+q*q*var('first_se_pb')-
                          2*q*(cov['df']+cov[m]))/abs(d),r['fraction_se'])
        out[m] = (a,b,v/1.e6,s/1.e6)
    return out


def figure(values):
    fig, (left,right) = plt.subplots(1,2,figsize=(7.15,2.77))
    fig.subplots_adjust(left=.081,right=.985,bottom=.19,top=.783,wspace=.26)
    for ax,title in zip((left,right),('Signed recoil density','Ratio to folded Δ')):
        ax.set_title(title,pad=5)
        ax.set_xlabel(r'$p_\mathrm{T}(b\bar b)$  [GeV]')
        ax.set_xlim(-.12,7.5)
        ax.set_xticks(range(8))
        ax.grid(axis='y')
        ax.axvspan(0,.25,color='#e8eef2',zorder=0)
    left.set_ylabel(r'$\mathrm{d}\sigma/\mathrm{d}p_\mathrm{T}$  [μb/GeV]')
    right.axhline(1,color=BLUE,lw=1.1)
    ref,err = values['df'][2:]
    for i,(m,(tag,marker,color)) in enumerate(zip(METHODS,STYLE)):
        if m not in values:
            continue
        a,b,y,e = values[m]
        sel = b<=7.5
        opts = dict(label=tag,color=color,fmt=marker,ms=3.2,mew=.7,
                    elinewidth=.85,capsize=1.25,markerfacecolor='white' if i==0 else color)
        x = a+(.5+(i-1)*.23)*(b-a)
        left.errorbar(x[sel],y[sel],yerr=e[sel],**opts)
        if i==0:
            continue
        require(np.all(ref[sel]>0),'reference density')
        value=y[sel]/ref[sel]
        error=np.hypot(e[sel]/ref[sel],value*err[sel]/ref[sel])
        right.errorbar((a+(.5+(i-1.5)*.29)*(b-a))[sel],value,yerr=error,**opts)
    peak = max(max((a[2]+a[3])[a[1]<=7.5]) for a in values.values())
    left.set_ylim(0,peak*1.09)
    require(peak>1 and peak<1.e3, 'density units')
    handles,names=left.get_legend_handles_labels()
    fig.legend(handles,names,ncol=3,loc='upper center',bbox_to_anchor=(.52,1.012),
               columnspacing=2.1,handletextpad=.45,fontsize=8.6)
    save(fig,'first_bottom')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--partial-study',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    methods=METHODS[:-1] if args.partial_study else METHODS
    paths=[DATA/'first_bottom_rates.csv',DATA/'first_bottom_bins.csv']
    if args.archive:
        data=fetch(args.archive,args.partial_study or args.archive/'studies/bottom/paired',methods)
        validate(*data,methods)
        for path,rows in zip(paths,data): write(path,rows)
    figure(validate(*(read(p) for p in paths),methods))
