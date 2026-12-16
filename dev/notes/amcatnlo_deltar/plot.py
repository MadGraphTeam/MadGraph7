#!/usr/bin/env python3
"""Draw the vector figures for amcatnlo_deltar.typ from the archived CSVs."""
from pathlib import Path
import csv

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parent
INK, BLUE, GREEN, RUST = '#162F46', '#466783', '#008673', '#CC632D'
LIGHT, MID = '#DFE8EB', '#98AEBF'
mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK,
    'xtick.color': BLUE, 'ytick.color': BLUE, 'axes.labelcolor': INK,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'xtick.labelsize': 8.3, 'ytick.labelsize': 8.3, 'axes.titlesize': 10,
    'axes.edgecolor': MID, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.linewidth': .65,
    'legend.frameon': False, 'axes.axisbelow': True, 'grid.linewidth': .55,
    'grid.color': LIGHT, 'svg.hashsalt': 'MG7-deltar-v1', 'mathtext.fontset': 'dejavusans',
})


def read(name):
    with (ROOT/'data'/name).open() as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    path = ROOT / (name + '.svg')
    fig.savefig(path, metadata={'Date': None}, transparent=True)
    plt.close(fig)
    # Matplotlib leaves spaces at the end of path coordinate lines.
    lines = path.read_text(encoding='utf-8').splitlines()
    path.write_text(''.join(line.rstrip() + '\n' for line in lines), encoding='utf-8')


def signs():
    samples = {(r['process'], r['run']): r for r in read('samples.csv')}
    fig, ax = plt.subplots(figsize=(8, 2.33))
    fig.subplots_adjust(left=.075, right=.99, top=.83, bottom=.15)
    labels = ['Drell–Yan', 'DY folded', 'Higgs', 'Top pair', 'DY + jet']
    for i, proc in enumerate(('dy', 'dyfold', 'higgs', 'top', 'jet')):
        cases = ('foldref', 'foldnew') if proc == 'dyfold' else ('reference', 'full')
        for j, label in enumerate(cases):
            row = samples[proc,label]
            x = i + (j-.5)*.365
            s, h = [100*float(row[k])/int(row['n']) for k in ('negS', 'negH')]
            ax.bar(x, s, width=.3, color=BLUE, linewidth=0)
            ax.bar(x, h, width=.3, bottom=s, color=GREEN, linewidth=0)
            ax.text(x, s+h+.55, f'{s+h:.2f}', fontsize=8.7, ha='center', weight='bold')
    ax.set(xlim=(-.52,4.52), ylim=(0,25), xticks=range(5), xticklabels=labels,
           yticks=np.arange(0,25,5), ylabel='Negative events (%)')
    ax.grid(axis='y')
    ax.tick_params(axis='x', length=0, pad=7, labelsize=9.3)
    fig.legend(handles=[Patch(facecolor=BLUE, label='Born-like S'),
                        Patch(facecolor=GREEN, label='Hard H')],
               loc='upper left', bbox_to_anchor=(.063,1.02), ncol=2, handlelength=1)
    fig.text(.99,.926,'Left bar  Δ      Right bar  Δr', ha='right', color=BLUE)
    save(fig, 'signs')


HIST = {}


def series(proc, var, tag):
    return np.array(HIST[proc,var,tag]).T


def shift(ax, proc, var, nice, ticks, title=True):
    x, base, _ = series(proc, var, 'closure')
    for tag, color, marker, dx in (('delta_transfer',GREEN,'o',-.085),
                                    ('delta_both',RUST,'s',.085)):
        _, diff, err = series(proc,var,tag)
        ax.errorbar(np.arange(len(x))+dx, 100*diff/base, 100*err/abs(base),
                    color=color, marker=marker, markersize=3.5, capsize=1.6,
                    lw=.93, elinewidth=.78, markeredgewidth=.75)
    ax.grid(axis='y')
    ax.axhline(0, lw=.8, color=BLUE)
    ax.set(xlim=(-.6,len(x)-.4), xticks=ticks)
    labels = [('none' if x[i] < 0 and 'j' in var else f'{x[i]:g}') for i in ticks]
    if ticks[-1] == len(x)-1 and not var.endswith('_y') and var != 'cos_cs':
        labels[-1] += '+'
    ax.set_xticklabels(labels)
    if title:
        ax.set_title(nice)
    else:
        ax.set_xlabel(nice, labelpad=3)


def legend(fig):
    fig.legend(handles=[
        Line2D([],[],color=GREEN,marker='o',lw=1,ms=4,label='Transfer only'),
        Line2D([],[],color=RUST,marker='s',lw=1,ms=4,label='Transfer + ceiling')],
        ncol=2, loc='upper right',bbox_to_anchor=(1,1.01), handlelength=1.3,
        columnspacing=1.6, fontsize=9)


def spectra():
    fig, axes = plt.subplots(2, 3, figsize=(8, 4.12), gridspec_kw={'height_ratios':[1.05,1]})
    fig.subplots_adjust(top=.85,bottom=.12,left=.075,right=.98,wspace=.31,hspace=.14)
    for j,(proc,var,name) in enumerate((('dy','ll_pt','Drell–Yan'),
                                          ('higgs','h_pt','Higgs'),
                                          ('top','tt_pt','Top pair'))):
        ax=axes[0,j]
        for tag,color,marker,dx in (('reference',BLUE,'o',-.08),('full',GREEN,'D',.08)):
            x,y,err=series(proc,var,tag)
            idx=np.arange(len(x))
            ax.errorbar(idx+dx, y, err, lw=.85, color=color, capsize=1.6,
                        marker=marker, mfc='white' if dx < 0 else color, ms=3.6, mew=.85)
        ax.set_title(name)
        ax.set(xlim=(-.6,len(x)-.4),xticks=[],ylim=(0,ax.get_ylim()[1]*1.05))
        ax.grid(axis='y')
        shift(axes[1,j], proc, var, r'$p_T$ bin start  (GeV)', [0,2,4,6,8,10], False)
    axes[0,0].set_ylabel('Cross section  (pb / bin)')
    axes[1,0].set_ylabel('Paired shift  (%)')
    fig.legend(handles=[Line2D([],[],color=BLUE,lw=1,marker='o',mfc='white',ms=4,label='Δ events'),
                        Line2D([],[],color=GREEN,lw=1,marker='D',ms=4,label='Δr events')],
               ncol=2,loc='upper left',bbox_to_anchor=(.056,1.01),handlelength=1.3)
    legend(fig)
    save(fig,'recoil')


def secondary():
    fig, axes = plt.subplots(1,3,figsize=(8,2.27))
    fig.subplots_adjust(top=.73,bottom=.17,left=.075,right=.98,wspace=.34)
    shift(axes[0], 'dy','ll_y','DY rapidity', [0,2,4,6,7])
    shift(axes[1], 'dy','cos_cs',r'DY  $\cos\theta_{\rm CS}$', [0,2,4,6,7])
    shift(axes[2], 'top','j2_pt',r'Top pair, $p_T(j_2)$  (GeV)', [0,1,3,5,6])
    axes[0].set_ylabel('Paired shift  (%)')
    legend(fig)
    save(fig,'secondary')


def coupling():
    fig, axes = plt.subplots(1,2,figsize=(8,2.28))
    fig.subplots_adjust(top=.83,bottom=.24,left=.075,right=.99,wspace=.29)
    samples = {r['run']:r for r in read('samples.csv') if r['process']=='dy'}
    ax=axes[0]
    for i,tag in enumerate(['reference','half','full','softer','hard','ceiling','caponly']):
        row = samples[tag]
        c = [BLUE, GREEN, GREEN, GREEN, GREEN, RUST, RUST][i]
        y = 100*float(row['fraction'])
        ax.errorbar(i,y,100*float(row['se']),fmt='o',color=c,capsize=3,ms=4.5,lw=1.2)
    ax.set(xticks=range(7),xticklabels=['Δ','r=½','Full','ρ=½','ρ=2','Both','Cap'],
           xlim=(-.45,6.45),ylabel='Negative events (%)')
    ax.set_title('Drell–Yan variations')
    ax.grid(axis='y')
    ax=axes[1]
    a = read('alpha.csv')
    for label,c,marker,name in [('qqbar',BLUE,'o',r'$q\bar q$ singlet'),
                                ('qg',GREEN,'s',r'$qg$ dijet')]:
        d=[row for row in a if row['state']==label and row['q']=='10']
        x,y,err=[np.array([float(row[k]) for row in d]) for k in ('alpha','probability','error')]
        ax.errorbar(x,y/x,err/x,color=c,marker=marker,ms=3.8,lw=1.1,capsize=2,label=name)
    ax.set(xscale='log',ylabel=r'$P(p_T > 10\ {\rm GeV})\,/\,\alpha_s$',
           xticks=[.00375,.015,.06,.12], xticklabels=['0.00375','0.015','0.06','0.12'],
           xlabel=r'Fixed shower coupling $\alpha_s$', ylim=(0,29))
    ax.minorticks_off()
    ax.grid(axis='y')
    ax.legend(loc='center left',fontsize=8.1,handlelength=1.4)
    ax.set_title('Auxiliary shower at fixed Born states')
    save(fig,'checks')




def strategies():
    rows = {(v['process'], v['run']): v
            for v in read('samples.csv') + read('strategies.csv')}
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.5))
    fig.subplots_adjust(left=.115, right=.98, wspace=.58, top=.77, bottom=.14)
    for ax, proc, title in zip(axes, ('dy', 'higgs', 'top'), ('Drell–Yan', 'Higgs', 'Top pair')):
        extra = [('spr0', 'Spread'), ('combosafe', 'Spread +\nKL + Δr')] if proc != 'top' else [
            ('fold0', 'Fold'), ('safe', 'Δr')]
        tests = [('reference', 'Δ')] + extra + [
            ('kfoldinspect' if proc == 'top' else 'kfold0', 'KL + fold'),
            ('kfoldsafe', '+ Δr'), ('kfold', '+ raw Δr')]
        for j, (name, _) in enumerate(tests):
            r = rows[proc, name]
            s, h = [100*float(r[k])/int(r['n']) for k in ('negS', 'negH')]
            ax.barh(j, s, height=.62, color=BLUE)
            ax.barh(j, h, height=.62, left=s, color=GREEN)
            ax.text(s+h+.023*100*float(rows[proc,'reference']['fraction']), j, f'{s+h:.2f}',
                    fontsize=8.1, color=INK, ha='left', va='center', weight='bold')
        ax.set(yticks=range(len(tests)), yticklabels=[name for _, name in tests], ylim=(5.6,-.6),
               xlim=(0, 126*float(rows[proc,'reference']['fraction'])))
        ax.set_title(title, pad=5)
        ax.axhline(2.5, c=MID, lw=.7)
        ax.grid(axis='x')
        ax.tick_params(axis='y', length=0, labelsize=7.7)
        ax.spines['left'].set_visible(False)
    fig.legend(handles=[Patch(facecolor=BLUE, label='Born-like S'),
                        Patch(facecolor=GREEN, label='Hard H')],
               loc='upper left', bbox_to_anchor=(.004,1.025), ncol=2, handlelength=1)
    fig.text(.98,.935,'Share of all LHE events with a negative weight (%)',ha='right',color=BLUE)
    save(fig, 'strategies')


def profiles():
    rows = read('replicas.csv')
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.63))
    fig.subplots_adjust(left=.07, right=.99, wspace=.2, top=.76, bottom=.22)
    for j, (var, title) in enumerate([('tt_pt','Pair recoil'), ('j1_pt','Leading jet'),
                                      ('j2_pt','Second jet')]):
        ax = axes[j]
        for tag, label, color, marker, dx in [
                ('closure','Original',BLUE,'o',-.12),
                ('foldinspect','Original with folding',RUST,'s',0),
                ('safeinspect','Damped',GREEN,'D',.12)]:
            selected = [r for r in rows if r['process']=='top' and r['run']==tag
                        and r['observable']==var]
            x, y, err = [np.array([float(r[k]) for r in selected])
                         for k in ('low', 'percent', 'error_percent')]
            indices = np.arange(len(x))
            ax.errorbar(indices+dx, y, err, color=color, marker=marker, ms=3.45,
                        lw=1.15 if tag=='safeinspect' else .8, capsize=1.7,
                        mew=.7, label=label)
        ax.set_title(title, pad=6)
        ax.axhline(0, lw=.7, color=BLUE)
        ax.grid(axis='y')
        ticks = indices[::2] if j==0 else indices
        labels = ['∅' if x[i]<0 else f'{x[i]:g}' for i in ticks]
        labels[-1] += '+'
        ax.set(xlim=(-.6,len(x)-.4), ylim=(-5,5), xticks=ticks, xticklabels=labels,
               yticks=[-4,-2,0,2,4])
        ax.tick_params(axis='x',labelsize=7.4)
        if j==0:
            ax.set_ylabel('Paired shift (%)')
    fig.text(.53,.02,r'Lower edge in $p_T$  [GeV]', ha='center',color=BLUE)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,1.01),
               ncol=3, handlelength=1.6)
    save(fig,'profiles')


def folded_profiles():
    """Paired shifts in the same KL + folding setup, with separate panel scales."""
    raw, damped = [read(f'{tag}_replicas.csv') for tag in ('kfoldinspect', 'ksafeaudit')]
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.62))
    fig.subplots_adjust(left=.082, right=.99, wspace=.31, top=.76, bottom=.22)
    for j, (ax, var, title, lim, ticks) in enumerate(zip(
            axes, ['ll_pt', 'h_pt', 'tt_pt'], ['Drell–Yan', 'Higgs', 'Top pair'],
            [(-.24,.31), (-.10,.20), (-3.7,2.8)],
            [[-.2,-.1,0,.1,.2,.3], [-.1,0,.1,.2], [-3,-2,-1,0,1,2]])):
        previous = None
        for rows, label, color, shape, dx in [
                (raw, 'Undamped', RUST, 'o', -.08),
                (damped, 'Damped', GREEN, 'D', .08)]:
            data = [r for r in rows if r['observable'] == var]
            edges, values, errors = [np.array([float(r[k]) for r in data])
                                     for k in ('low', 'percent', 'error_percent')]
            if previous is not None:
                np.testing.assert_array_equal(edges, previous)
            previous = edges
            x = np.arange(len(edges))
            ax.errorbar(x+dx, values, errors, marker=shape, color=color, label=label,
                        ms=3.5, capsize=1.7, mew=.7, lw=1.)
        ax.set_title(title, pad=6)
        ax.axhline(0, color=BLUE, lw=.7)
        ax.grid(axis='y')
        labels = [f'{v:g}' for v in edges[::2]]
        labels[-1] += '+'
        ax.set(xlim=(-.55,len(x)-.2), ylim=lim, yticks=ticks, xticks=x[::2], xticklabels=labels)
        ax.tick_params(labelsize=7.6)
        if j == 0:
            ax.set_ylabel('Paired shift (%)')
    fig.text(.53,.02,r'Recoil bin lower edge  [GeV]', ha='center',color=BLUE)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.5,1.01), ncol=2, handlelength=1.6)
    save(fig, 'folded_profiles')


def repeats():
    rows = read('strategy_bins.csv')
    repeated = read('replicas.csv')
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.49))
    fig.subplots_adjust(left=.16, right=.985, wspace=.18, top=.75, bottom=.185)
    for j, (var, low, title) in enumerate([('j1_pt',10,'Leading jet  ·  10–15 GeV'),
                                            ('ll_m',106,'Dilepton mass  ·  106–120 GeV')]):
        ax=axes[j]
        for i, (pair, table) in enumerate([(('reference','full'),rows),
                                            (('reference','full'),repeated),
                                            (('check0','check'),rows),
                                            (('mass0','mass'),rows)]):
            for k, tag in enumerate(pair):
                r, = [d for d in table if d['process']=='dy' and d['observable']==var
                      and float(d['low'])==low and d['run']==tag]
                ax.errorbar(float(r['pb']), i+(k-.5)*.31, xerr=float(r['error_pb']),
                            fmt='o' if k==0 else 'D', markersize=4.4, lw=1.1,
                            color=BLUE if k==0 else GREEN, capsize=2.4)
        ax.set_title(title)
        ax.set(ylim=(3.48,-.51),yticks=[0,1,2,3],
               yticklabels=['100k', '100k × 12', '200k', '400k'] if not j else [])
        ax.tick_params(axis='y',length=0,pad=7)
        ax.grid(axis='x')
        ax.axhline(1.5, lw=.7,color=MID)
    fig.legend(handles=[Line2D([], [], ls='none', marker='o', color=BLUE, ms=5, label='Δ'),
                        Line2D([], [], ls='none', marker='D', color=GREEN, ms=5, label='Original Δr')],
               loc='upper right', bbox_to_anchor=(1,1.03), ncol=2, handlelength=.9)
    fig.text(.003,.93,'Drell–Yan   /   Signed cross section in the bin  [pb]',color=BLUE)
    save(fig,'repeats')


if __name__ == '__main__':
    for row in read('bins.csv'):
        key = row['process'], row['observable'], row['run']
        HIST.setdefault(key, []).append([float(row[k]) for k in ('low','pb','error_pb')])
    signs()
    spectra()
    secondary()
    coupling()
    strategies()
    profiles()
    folded_profiles()
    repeats()
