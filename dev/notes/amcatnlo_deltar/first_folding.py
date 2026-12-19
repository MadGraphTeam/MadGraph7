#!/usr/bin/env python3
"""Reproduce the folding examples and the independent b bbar / W+jet pilots.

Run without flags in this directory to rebuild the SVGs from the committed
tables. With --archive /path/to/validation, first re-extract and check the
small pilot tables against the analysis archive. No event data are copied.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
PILOTS = ('rf', 'fold', 'lattice', 'latmean', 'kinematic', 'universal', 'latboth')
INK, BLUE, GREEN, RUST = '#162F46', '#466783', '#00796f', '#a34b25'
LIGHT, MID = '#d6e1e4', '#98AEBF'
mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK,
    'xtick.color': BLUE, 'ytick.color': BLUE, 'axes.labelcolor': INK,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'xtick.labelsize': 8.3, 'ytick.labelsize': 8.3, 'axes.titlesize': 10,
    'axes.edgecolor': MID, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.linewidth': .65,
    'legend.frameon': False, 'axes.axisbelow': True, 'grid.linewidth': .55,
    'grid.color': LIGHT, 'svg.hashsalt': 'MG7-deltar-folding', 'mathtext.fontset': 'dejavusans',
})


def require(condition, *msg):
    if not condition:
        raise ValueError(msg)


def read(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def export(archive):
    out = []
    fields = ('process variant folding shared kl seed shower_seed events trials '
              'all_neg S_neg W_neg F_neg clipped_trials raw_pct pre_pct pre_se_pct '
              'clip_pct clip_shift_pp clip_shift_se_pp S_pct W_pct F_pct max_closure '
              'I_pb dI_pb J_pb dJ_pb grid_s integrate_s generate_s seconds_per_effective '
              'generation_s_per_effective').split()
    base = archive/'studies/best/checks'
    for k in ('bb', 'wpj'):
        rows = {r['variant']: r for r in read(base/k/'summary.csv')}
        out += [{field: rows[tag][field] for field in fields} for tag in PILOTS]
    checks = [r for r in read(base/'wpj/spectra.csv') if r['variant']=='universal'
              and r['reference'] in ('kinematic', 'latboth') and r['id']=='wpj-05-3']
    require(len(checks)==2, 'W+j measurements')
    validate(out, checks)
    write(DATA/'first_folding_pilots.csv', out)
    write(DATA/'first_folding_resolution.csv', checks)


def validate(pilots, checks):
    require(len(pilots)==14, 'pilot count')
    for k in ('bb', 'wpj'):
        rows = [r for r in pilots if r['process']==k]
        require(tuple(r['variant'] for r in rows)==PILOTS, 'variant order')
        require(len({r['seed'] for r in rows})==len({r['shower_seed'] for r in rows})==7,
                'seed reuse')
        for r in rows:
            tag = r['variant']
            n = int(r['events'])
            a = int(r['all_neg'])
            require(n==dict(bb=30000,wpj=50000)[k] and int(r['trials'])>=n, k, tag, 'counts')
            require(float(r['shared'])==0 and int(r['kl'])==(tag in ('universal','latboth'))
                    and r['folding']==('221' if tag=='rf' else '442'), k,tag,'parameters')
            require(a==sum(int(r[g+'_neg']) for g in 'SWF')
                    and math.isclose(100*a/n,float(r['raw_pct'])), 'signs')
            require(math.isclose(sum(float(r[g+'_pct']) for g in 'SWF'),float(r['pre_pct']),abs_tol=1e-8)
                    and math.isclose(float(r['pre_pct'])+float(r['clip_shift_pp']),float(r['clip_pct']),abs_tol=1e-8)
                    and float(r['max_closure'])<1e-9, k,tag,'audit')
            time = sum(float(r[f+'_s']) for f in ('grid','integrate','generate'))
            require(math.isclose(time/(n*(1-2*a/n)**2), float(r['seconds_per_effective']),rel_tol=2e-8), 'cost')
    r, = [r for r in checks if r['reference']=='kinematic']
    require(r['variant']=='universal' and r['id']=='wpj-05-3' and r['interval']=='0–10 GeV', 'window')
    require(math.isclose(float(r['diff_pct']),100*(float(r['value_pb'])/float(r['ref_pb'])-1)), 'ratio')


def save(fig, name):
    path = ROOT / (name + '.svg')
    fig.savefig(path, metadata={'Date': None})
    plt.close(fig)
    lines = path.read_text(encoding='utf-8').splitlines()
    path.write_text(''.join(line.rstrip() + '\n' for line in lines), encoding='utf-8')


def points():
    # One admissible shift. Integer MINT indices are zero-based here.
    factors = np.array([4, 4, 2])
    cell = np.array([1, 2, 5])
    eps = np.array([.68, .14, .54])
    j = np.arange(32)
    digit = np.array([j%4, (j//4)%4, j//16]).T
    shift = (cell+eps)*factors
    cart = cell+eps+digit*(32//factors)
    lattice = (shift+j[:,None]*np.array([1,7,9]))%32
    require(np.array_equal(digit@np.array([1,4,16]),j),'digit order')
    for i in range(3):
        require(len(set(cart[:,i].astype(int)))==factors[i], 'Cartesian marginal')
        require(sorted(lattice[:,i].astype(int))==list(range(32)), 'lattice marginal')
    fig, axes = plt.subplots(1,2,figsize=(7.15,2.55))
    fig.subplots_adjust(left=.07,right=.98,bottom=.18,top=.84,wspace=.35)
    for ax,x,title,colour,size in zip(axes, (cart,lattice),
            ('Cartesian product','Shifted lattice'),(BLUE,GREEN),(58,20)):
        y,c = np.unique(x[:,[0,2]],return_counts=True,axis=0)
        ax.set(xlim=(0,32),ylim=(0,32),xticks=range(0,33,8),yticks=range(0,33,8))
        ax.set_xticks(range(33),minor=True)
        ax.set_yticks(range(33),minor=True)
        ax.tick_params(which='minor',length=0)
        ax.grid(which='minor',lw=.33,color='#e3eaed')
        ax.grid(which='major',lw=.62)
        ax.set_title(title,pad=7)
        ax.set_xlabel('Energy grid coordinate')
        ax.set_ylabel('Azimuth grid coordinate')
        ax.scatter(y[:,0],y[:,1],s=size,color=colour,linewidths=0)
        if c.max()>1:
            require(np.all(c==4),'projection multiplicities')
            for p,q in y:
                ax.annotate('×4',(p,q),xytext=(6,2),textcoords='offset points',
                            va='center',ha='left',fontsize=7.5,color=BLUE)
    save(fig, 'first_folding_points')


def pilots(rows):
    fig,axes = plt.subplots(1,2,figsize=(7.15,2.5),sharey=True)
    fig.subplots_adjust(left=.22,right=.98,bottom=.21,top=.80,wspace=.18)
    labels = ['Cartesian 2×2×1','Cartesian 4×4×2','Shifted lattice','+ list average',
              '+ ISR controls','+ history sum']
    for ax,k,title in zip(axes,('bb','wpj'),(r'$b\bar b$',r'$W^+ j$')):
        subset = [r for r in rows if r['process']==k and r['variant']!='latboth']
        y = np.arange(6)
        ax.set_xscale('log')
        ax.set_ylim(5.6,-.6)
        ax.set_yticks(y,labels)
        ax.tick_params(axis='y',length=0)
        ax.tick_params(which='minor',length=1.75)
        ax.grid(visible=True,axis='x')
        ax.set_title(title,fontsize=11,pad=6)
        if k=='bb':
            ax.set_xticks([.01,.03,.1,.3,1,3,10])
            ax.set_xlim(.01,18)
        else:
            ax.set_xticks([2,2.5,3,4,5,6])
            ax.set_xlim(1.85,6.65)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'))
        ax.set_xlabel('Negative fraction before clipping (%)')
        for i,r in enumerate(subset):
            color = [BLUE,BLUE,GREEN,GREEN,GREEN,RUST][i]
            v = float(r['pre_pct'])
            ax.plot([ax.get_xlim()[0],v],[i,i],lw=1,color=color,alpha=.35)
            ax.errorbar([v],[i],xerr=[float(r['pre_se_pct'])],fmt='o',markersize=4,
                        elinewidth=1.2,capsize=2,color=color)
            right = i==0
            ax.annotate(f'{v:.3f}' if v<1 else f'{v:.2f}',(v,i),
                xytext=(-8 if right else 8,0),textcoords='offset points',va='center',
                ha='right' if right else 'left',color=color,fontsize=8)
    save(fig,'first_folding_pilots')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path)
    args=p.parse_args()
    if args.archive:
        export(args.archive)
    rows=read(DATA/'first_folding_pilots.csv')
    validate(rows,read(DATA/'first_folding_resolution.csv'))
    points()
    pilots(rows)
