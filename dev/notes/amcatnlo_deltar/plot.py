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
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.86))
    fig.subplots_adjust(left=.115, right=.98, wspace=.63, top=.79, bottom=.125)
    for ax, proc, title in zip(axes, ('dy', 'higgs', 'top'), ('Drell–Yan', 'Higgs', 'Top pair')):
        extra = [('spr0', 'Spread'), ('combosafeinspect', 'Spread + KL'),
                 ('combosafe', '+ Δr')] if proc != 'top' else [
            ('fold0', 'Fold'), ('safe', 'Δr'), ('fold', 'Fold + raw Δr')]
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
        ax.set(yticks=range(len(tests)), yticklabels=[name for _, name in tests], ylim=(len(tests)-.4,-.6),
               xlim=(0, 126*float(rows[proc,'reference']['fraction'])))
        ax.set_title(title, pad=5)
        ax.axhline(len(tests)-3.5, c=MID, lw=.7)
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



PANEL = {'dy': 'Drell–Yan', 'higgs': 'Higgs', 'top': 'Top pair', 'jet': 'DY + jet'}


def headline():
    """Keep the prediction, its independently generated check and the reference separate."""
    data = read('guarded_fractions.csv')
    cols = [proc for proc in PANEL if any(d['process'] == proc for d in data)]
    fig, axes = plt.subplots(1, len(cols), figsize=(8, 2.58), sharey=True)
    fig.subplots_adjust(left=.14, right=.983, wspace=.23, top=.71, bottom=.14)
    for ax, proc in zip(axes, cols):
        rows = [r for r in data if r['process'] == proc]
        rows.sort(key=lambda r: r['profile'])
        pred = [100*float(rows[0]['before'])] + [100*float(r['after']) for r in rows]
        for j, value in enumerate(pred):
            ax.barh(j, value, color=[BLUE, GREEN, '#63b19c'][j], height=.46)
            ax.text(.035*pred[0], j, f'{value:.3f}', color='white' if j != 2 else INK,
                    ha='left', va='center', weight='bold', fontsize=8.6)
        for j, r in enumerate(rows, 1):
            ax.errorbar(float(r['direct'])*100, j+.29, xerr=100*float(r['direct_error']),
                        color=RUST, lw=1.3, fmt='o', ms=3.4, capsize=2.4)
        ax.set_title(PANEL[proc], fontsize=10)
        ax.set_ylim(2.62, -.43)
        ax.set_xlim(0, 1.12*max(pred[0], max(100*(float(r['direct'])+float(r['direct_error'])) for r in rows)))
        ax.grid(axis='x')
        ax.set_yticks([0,1,2], ['Δ control', 'Δr linear', 'Δr symmetric'])
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3, steps=[1,2,2.5,4,5,10]))
    fig.legend(handles=[Patch(facecolor=BLUE, label='Measured Δ'),
                        Patch(facecolor=GREEN, label='Paired prediction'),
                        Line2D([], [], color=RUST, marker='o', ms=4, label='Independent Δr')],
               loc='upper left', ncol=3, bbox_to_anchor=(.004, 1.025),
               columnspacing=1.4, handlelength=1)
    fig.text(.98, .934, 'Negative LHE events (%)', color=BLUE, ha='right')
    save(fig, 'guarded_signs')


def origins():
    """Binomial score intervals are descriptive on the sampled H events."""
    data = read('guarded_sign_kinematics.csv')
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.83))
    fig.subplots_adjust(left=.07, right=.984, wspace=.28, top=.76, bottom=.26)
    for ax, proc in zip(axes, ('dy', 'higgs', 'top')):
        ax.set_title(PANEL[proc])
        ax.grid(axis='y')
        for ch, shift, color, marker in [('gluon', -.095, GREEN, 'o'), ('quark', .095, RUST, 's')]:
            take = [x for x in data if x['process']==proc and x['run']=='symmetric' and x['channel']==ch]
            n = np.asarray([int(x['H']) for x in take])
            m = np.asarray([int(x['negH']) for x in take])
            x = np.flatnonzero(n)
            n, m = n[x], m[x]
            p = m/n
            center = (m+.5)/(n+1.)
            width = np.sqrt(m*(1-p)+.25)/(n+1.)
            err = np.maximum(0, np.stack((p-center+width, center+width-p)))
            ax.errorbar(x+shift, 100*p, yerr=100*err, fmt=marker, ms=3.3, color=color,
                        label=ch, capsize=1.7, lw=1.1)
        ax.set_xticks(range(8), ['0','.025','.05','.075','.10','.15','.20','.30'], rotation=46)
        ax.set_xlim(-.6, 7.55)
        ax.set_ylim(-.02*ax.get_ylim()[1], min(105, ax.get_ylim()[1]*1.05))
    fig.text(.014,.934,'Negative fraction within each H bin (%)',color=BLUE)
    fig.legend(handles=[Line2D([], [], color=c, marker=m, lw=0, label=t, ms=4)
                        for c,m,t in [(GREEN,'o','Extra gluon'), (RUST,'s','Extra quark or antiquark')]],
               loc='upper right', ncol=2, bbox_to_anchor=(1,1.021), handlelength=.6)
    fig.text(.5,.024,'Lower edge of extra-parton $p_T$ / recoiling-system mass', color=INK, ha='center')
    save(fig, 'sign_kinematics')


def weak_limit():
    data = read('conditional_coupling.csv')
    case = read('threshold_case.csv')
    fig, (ax, bx) = plt.subplots(1,2,figsize=(8, 2.65))
    fig.subplots_adjust(left=.075, right=.98, bottom=.24, top=.78, wspace=.29)
    ax.set_title('One incoming b pair')
    ax.set_ylabel('Marked trials (%)')
    ax.plot(range(7), [100*float(v['marked'])/int(v['n']) for v in case],
            's--', c=RUST, ms=4, label='Unguarded')
    ax.plot(range(7), [100*(int(v['above_isr'])+int(v['above_fsr']))/int(v['n']) for v in case],
            'o-', c=GREEN, ms=4, label='Guarded')
    ax.set_ylim(-3,109)
    ax.legend(fontsize=8,loc='lower left',borderaxespad=.12)
    bx.set_title('Power of the guarded response')
    bx.axhline(2, color=MID, ls='--', lw=.9)
    for proc,shift,c,m in [('dy',-.10,BLUE,'s'), ('higgs',0,RUST,'^'), ('top',.10,GREEN,'o')]:
        rows = [row for row in data if row['process']==proc and row['guard']=='1' and row['power']]
        bx.errorbar(np.arange(1,7)+shift,[float(x['power']) for x in rows],
                    yerr=[float(x['power_error']) for x in rows],color=c, fmt=m+'-',
                    label=PANEL[proc], ms=3.5, lw=1.1, capsize=2)
    bx.set_ylabel('log₂[C(2λ) / C(λ)]')
    bx.set_xlim(.6,6.42)
    bx.legend(loc='lower right', fontsize=8, borderaxespad=.05)
    for axis, start in [(ax,0), (bx,1)]:
        axis.grid(axis='y')
        axis.set_xticks(np.arange(start,7), (['1']+[f'1/{2**i}' for i in range(1,7)])[start:])
        axis.set_xlabel('Fixed coupling fraction λ')
    save(fig, 'weak_limit')


def radiation():
    rows = read('profile_bins.csv')
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.97))
    fig.subplots_adjust(left=.071, right=.99, wspace=.18, top=.75, bottom=.25)
    for ax, name, title in zip(axes, ['tt_pt','j1_pt'], ['Top-pair recoil', 'Leading jet']):
        ax.set_title(title)
        ax.axhline(0, color=MID, lw=.9)
        ax.grid(axis='y')
        for key, col, shift, label, mark in [
                ('lower', BLUE, -.20, 'μ × 0.9', 'v'), ('higher', MID, .20, 'μ × 1.1','^'),
                ('linear', GREEN, -.065, 'Δr linear', 'o'), ('symmetric', RUST, .065, 'Δr symmetric', 's')]:
            r = [v for v in rows if v['process']=='top' and v['observable']==name and v['profile']==key]
            xx = np.arange(len(r))
            yy = np.array([float(v['percent']) for v in r])
            ee = np.array([float(v['error_percent']) for v in r])
            ax.errorbar(xx+shift, yy, yerr=ee, color=col, fmt=mark, lw=1, ms=3.6,
                        capsize=1.55, label=label)
        ax.set_xticks(xx, ['∅' if v['low']=='-1' else v['low'] for v in r], rotation=30)
        ax.set_xlim(-.6,len(r)-.4)
        ax.set_xlabel('Lower edge (GeV)')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc='upper right',
               bbox_to_anchor=(1,1.02), columnspacing=1.15, handlelength=.85)
    fig.text(.01,.94,'Paired change relative to Δ (%)',color=BLUE)
    save(fig, 'guarded_radiation')



def guarded_closure():
    rows = read('guarded_bins.csv')
    fig, axes = plt.subplots(2, 3, figsize=(8, 3.28), sharex='col', height_ratios=[2.05,1])
    fig.subplots_adjust(left=.091, right=.99, top=.797, bottom=.205, hspace=.08, wspace=.245)
    for j,(proc, var) in enumerate([('dy','ll_pt'),('higgs','h_pt'),('top','tt_pt')]):
        ax,bx = axes[:,j]
        data = [r for r in rows if r['process']==proc and r['observable']==var and r['profile']=='1']
        x = np.arange(len(data))
        pred,e1,direct,e2 = np.array([[float(r[name]) for name in
                                ['predicted_pb','error_pb','direct_pb','direct_error_pb']] for r in data]).T
        ax.set_title(PANEL[proc])
        ax.errorbar(x-.06, pred, e1, color=GREEN, lw=1, fmt='o-', ms=3, capsize=1.5, label='Paired prediction')
        ax.errorbar(x+.06, direct, e2, color=RUST, lw=1, fmt='s', ms=3.3, capsize=1.4, mfc='white',
                    label='Independently unweighted')
        ax.set_ylim(0,1.1*max(np.max(pred+e1),np.max(direct+e2)))
        ax.grid(axis='y')
        bx.axhspan(-1,1,color=LIGHT)
        bx.axhline(0,color=MID,lw=.7)
        bx.plot(x,(direct-pred)/np.hypot(e1,e2),'o',c=BLUE,ms=3.2)
        bx.set(ylim=(-3.35,3.35),yticks=[-2,0,2], xticks=x[::2],xticklabels=[r['low'] for r in data[::2]])
        bx.set_xlim(-.63,len(x)-.4)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(1,1.023),
               ncol=2, columnspacing=1.45, handlelength=1.2)
    fig.text(.013,.942, 'Recoil after the output shower',color=BLUE)
    fig.text(.5,.026,'Lower edge of recoil bin (GeV)',ha='center')
    axes[0,0].set_ylabel('pb per bin')
    axes[1,0].set_ylabel('Pull')
    save(fig,'guarded_closure')



def composition():
    """Each selected negative event belongs to exactly one stream."""
    data = read('guarded_origins.csv')
    by_proc = {r['process']: r for r in data if r['run'] == 'symmetric'}
    names = [p for p in PANEL if p in by_proc]
    parts = np.array([[int(by_proc[p][col]) for col in ('negH', 'negOrdinaryS', 'negV')]
                      for p in names])
    totals = parts.sum(axis=1)
    assert np.array_equal(totals, [int(by_proc[p]['neg']) for p in names])
    pct = 100 * parts / totals[:, None]
    fig, ax = plt.subplots(figsize=(8, .35 * len(names) + .72))
    fig.subplots_adjust(left=.115, right=.86, top=.75, bottom=.042)
    base, y = np.zeros(len(names)), np.arange(len(names))
    for amount, title, col in zip(pct.T, ['Hard H', 'Ordinary S', 'Virtual residual'],
                                   [BLUE, GREEN, RUST]):
        ax.barh(y, amount, .72, left=base, label=title, color=col)
        for i, x in enumerate(amount):
            if x >= 7:
                ax.text(base[i] + .5*x, i, f'{x:.1f}%', color='white', fontsize=8.4,
                        va='center', ha='center', weight='bold')
        base += amount
    for i, (p, n) in enumerate(zip(names, totals)):
        rate = 100*n/int(by_proc[p]['n'])
        ax.text(101.6, i, f'{rate:.3f}%', ha='left', va='center', color=INK, weight='bold')
    ax.set(xlim=(0, 100), ylim=(len(names)-.5, -.5), yticks=y,
           yticklabels=[PANEL[p] for p in names], xticks=[])
    ax.tick_params(axis='y', length=0, labelcolor=INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.legend(loc='upper left', ncol=3, bbox_to_anchor=(.01, 1.035),
               columnspacing=1.45, handlelength=1.2)
    fig.text(.955, .895, 'Of all events', ha='right', color=BLUE, size=8.5)
    save(fig, 'composition')


def selected_signs():
    """Fractions grouped by the hard event's origin in exclusive output-jet bins."""
    y = {(r['process'], r['region']): r for r in read('selected_signs.csv')
         if r['run'] == 'symmetric' and r['prediction'] == '0'}
    fig, axes = plt.subplots(1, 4, figsize=(8.0, 2.49))
    fig.subplots_adjust(left=.054, right=.997, top=.756, bottom=.215, wspace=.32)
    for ax, proc in zip(axes, PANEL):
        names = [('no_jet', '0j'), ('10_30', '10–30'), ('30_50', '30–50'), ('50_inf', '≥50')]
        if proc == 'jet':
            names = names[1:]
        rows = [y[proc, k] for k, _ in names]
        col = lambda name: np.array([float(r[name]) for r in rows])
        x = np.arange(len(names))
        base = np.zeros(len(names))
        for values, label, color in zip(
                [col('negH') - col('cutH'), col('cutH'), col('negOrdinaryS'), col('negV')],
                ['H with real', 'H without real after jet cut', 'Ordinary S', 'Virtual residual'],
                [BLUE, '#9B647A', GREEN, RUST]):
            height = 100*values/col('selected')
            ax.bar(x, height, .67, bottom=base, label=label, color=color)
            base += height
        assert np.allclose(base, 100*col('fraction'))
        ax.errorbar(x, base, yerr=100*col('error'), fmt='none', capsize=2, lw=.9,
                    ecolor=INK, capthick=.9)
        ax.set_title(PANEL[proc], pad=6)
        ax.grid(axis='y')
        ax.set_xticks(x, [k for _, k in names], rotation=24, ha='right', fontsize=8)
        ax.set_ylim(0, 1.095*max(base + 100*col('error')))
        ax.tick_params(axis='y', pad=2)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc='upper center',
               bbox_to_anchor=(.5, 1.016), columnspacing=1.4, handlelength=1.2)
    fig.text(.53, .005, 'Leading jet transverse momentum after showering [GeV]', ha='center', color=BLUE)
    save(fig, 'selected_signs')


def starting_scales():
    """Hard matching start versus paired Δr response at each scale."""
    rows = [r for r in read('start_bins.csv') if r['observable'] == 'tt_pt']
    fig, axes = plt.subplots(1, 2, figsize=(8., 2.78))
    fig.subplots_adjust(left=.071, right=.984, bottom=.236, top=.72, wspace=.242)
    colors = (RUST, GREEN, BLUE)
    names = ('Half start', 'Central start', 'Double start')
    runs = ('startdown', 'repinspect', 'startup')
    for ax, key, title in zip(axes, ('scale', 'paired'),
                              ('Δ relative to central Δ (%)', 'Δr relative to its own Δ (%)')):
        for j, run in enumerate(runs):
            if key == 'scale' and j == 1:
                continue
            data = [r for r in rows if r['run'] == run]
            v = [float(r[key+'_percent']) for r in data]
            err = [float(r[key+'_error']) for r in data]
            x = np.arange(len(v))
            ax.errorbar(x + .135*(j-1), v, yerr=err, fmt='os^'[j]+'-', capsize=1.7,
                        ms=4.2, lw=1, color=colors[j], label=names[j])
        ax.set_title(title, pad=7)
        ax.axhline(0, lw=.85, color=MID)
        ax.grid(axis='y')
        ax.set_xticks(x, [r['edge'] for r in data], fontsize=7.8)
        ax.set_xlabel('Pair recoil, lower bin edge (GeV)', fontsize=8.5)
        ax.margins(x=.05, y=.13)
    fig.legend(*axes[1].get_legend_handles_labels(), loc='upper center', ncol=3,
               handlelength=1.7, fontsize=8.8)
    save(fig, 'starting_scales')


def joint_coupling():
    """Regenerated samples. Adjacent points have independent grids and events."""
    rows = read('joint_response.csv')
    specs = (('pt30', 'Recoil below 30 GeV', GREEN),
             ('jet30', 'No jet above 30 GeV', GREEN),
             ('moved', 'Absolute rate removed', RUST))
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.12))
    fig.subplots_adjust(left=.093, right=.988, bottom=.28, top=.825, wspace=.35)
    for i, (ax, (obs, title, colour)) in enumerate(zip(axes, specs)):
        d = sorted((r for r in rows if r['observable'] == obs), key=lambda r: float(r['lam']))
        levels = [int(r['level']) for r in d]
        assert levels == list(range(6, -1, -1))
        y = np.array([float(r['delta_over_lam2']) for r in d])
        err = np.array([float(r['error_over_lam2']) for r in d])
        ax.set_xlim(-6.35, .35)
        ax.axvspan(-6.35, -3.52, color='#e9f5f2', zorder=-1)
        ax.grid(axis='y')
        ax.set_title(title, fontsize=9.6, pad=7)
        ax.axhline(0, color=MID, lw=.7)
        ax.errorbar(-np.array(levels), y, yerr=err, fmt='o-', color=colour, ms=4.1, lw=1.35, capsize=2)
        ax.set_xticks([-6, -4, -2, 0], ['1/64', '1/16', '1/4', '1'])
        ax.set_xlabel('Coupling factor λ', fontsize=8.4)
        if i < 2:
            ax.set_ylim(-.051, .004)
            ax.set_yticks([-.04, -.02, 0])
        else:
            ax.set_ylim(-.01, .369)
        if i == 0:
            ax.set_ylabel('Rate change / λ²')
    save(fig, 'joint_coupling')


def weak_response():
    """One coupling varied at a time, grouped by the same hard event."""
    rows = read('weak_bins.csv')
    fits = read('weak_fits.csv')
    choices = (('total', 'abs', 'Absolute rate'),
               ('tt_pt', '150', 'Pair recoil ≥ 150 GeV'),
               ('j1_pt', '-1', 'No jet above 10 GeV'))
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.39))
    fig.subplots_adjust(left=.098, right=.983, bottom=.28, top=.81, wspace=.39)
    for ax, (obs, b, title) in zip(axes, choices):
        def selected(data):
            return [r for r in data if r['output'] == 'replicas'
                    and r['estimator'] == 'multiseed' and r['observable'] == obs and r['bin'] == b]
        d = sorted((r for r in selected(rows) if float(r['lam']) > 0),
                   key=lambda r: float(r['lam']))
        fit, = selected(fits)
        x = np.log2([float(r['lam']) for r in d])
        y = [float(r['delta_pb'])/float(r['lam']) for r in d]
        se = [float(r['error_pb'])/float(r['lam']) for r in d]
        ax.grid(axis='y')
        ax.set_title(title, fontsize=9.6, pad=7)
        ax.axhline(float(fit['A_pb']), ls=(0, (4, 3)), lw=1.2, color=RUST)
        ax.errorbar(x, y, yerr=se, fmt='o-', color=GREEN, ms=4.2, lw=1.35, capsize=2)
        ax.set_xticks([-8, -6, -4, -2, 0], ['1/256', '1/64', '1/16', '1/4', '1'])
        ax.set_xlabel('Trial coupling factor λ', fontsize=8.4)
        ax.margins(x=.088, y=.12)
    axes[0].set_ylabel('Change / λ  (pb)', fontsize=8.7)
    save(fig, 'weak_response')


def jet_boundary():
    """Jet failures and changes in the accepted signed rate after showering."""
    rows = {(r['run'], int(r['output_ptmin'])): r for r in read('boundary_replicas.csv')
            if r['scale'] == 'nominal'}
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 2.67))
    fig.subplots_adjust(left=.071, right=.985, bottom=.245, top=.795, wspace=.245)
    for axis in (a, b):
        axis.grid(axis='y')
        axis.set_xlabel('Leading jet threshold after showering (GeV)', fontsize=8.5)
    a.set_title('Negative H events from the cut', pad=9)
    b.set_title('Change in signed rate (%)', pad=9)
    cuts = (0, 10, 20, 30, 40, 50)
    x = np.arange(len(cuts))
    for i, (name, title, color) in enumerate((('symminspect', 'Δ', BLUE), ('symmetric', 'Δr', GREEN))):
        y = [float(rows[name, c]['cut_H_neg_mean']) for c in cuts]
        a.bar(x+(i-.5)*.37, y, width=.355, color=color, label=title)
    a.set_xticks(x, ['All', *cuts[1:]])
    a.set(xlim=(-.55, 5.55), ylim=(0, 438))
    counts = [float(rows[r, 30]['cut_H_neg_mean']) for r in ('symminspect', 'symmetric')]
    a.text(3.1, 61, f'{counts[0]:.1f}  /  {counts[1]:.1f}', color=INK, ha='center', fontsize=8.2)
    a.legend(loc='upper right', ncol=2, handlelength=1.2, columnspacing=1.2, fontsize=8.5)
    cuts = (30, 40, 50, 80, 100)
    x = np.arange(len(cuts))
    b.axhline(0, c=MID, lw=.9)
    settings = (('cut10', '10 GeV', BLUE), ('cut20', '20 GeV', RUST), ('radius4', 'R = 0.4', GREEN))
    for j, (name, title, color) in enumerate(settings):
        if (name, 30) not in rows:
            continue
        y, err = [], []
        for c in cuts:
            base, varied = rows['symminspect', c], rows[name, c]
            ref, val = float(base['signed_pb']), float(varied['signed_pb'])
            y.append(100*(val/ref-1))
            err.append(100*np.hypot(float(varied['error_pb']), val*float(base['error_pb'])/ref)/ref)
        b.errorbar(x+(j-1)*.19, y, yerr=err, fmt='os^'[j],
                   ms=4.2, capsize=2, lw=1.2, color=color, label=title)
    b.set_xticks(x, [str(x) for x in cuts])
    b.set_xlim(-.48, 4.48)
    b.margins(y=.12)
    b.set_ylim(bottom=b.get_ylim()[0]-.23*np.ptp(b.get_ylim()))
    b.legend(loc='lower center', ncol=3, handlelength=1.05, columnspacing=.9, fontsize=8.5)
    save(fig, 'jet_boundary')


def soft_pattern():
    """Fixed Born, fixed |eta|. Integrate each density before taking ratios."""
    rows = read('soft_directions.csv')

    def rings(proc):
        r = [x for x in rows if x['proc'] == proc]
        assert all(float(x['omega']) == .001 and float(x['sqrts']) == 500
                   and float(x['costt']) == .5 for x in r)
        etas = sorted({abs(float(x['eta'])) for x in r})
        totals = []
        for eta in etas:
            value = np.zeros(3)
            for sign in (-1, 1):
                ring = sorted((x for x in r if float(x['eta']) == eta*sign),
                              key=lambda x: float(x['phig']))
                assert len(ring) == 5
                phi, *y = np.array([[float(x[k]) for k in ['phig', 'Eexact', 'ELCF', 'M']]
                                    for x in ring]).T
                y = np.array(y)
                value += (y[:, 1:]+y[:, :-1]) @ (.5*np.diff(phi))
            totals.append(value[:2]/value[-1])
        return etas, *np.array(totals).T

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 2.78))
    fig.subplots_adjust(left=.075, right=.98, top=.705, bottom=.22, wspace=.12)
    null_eta, null_ratio, _ = rings('uu_ee')
    for ax, proc, title in zip(axes, ('gg_tt', 'uu_tt'),
                               (r'$gg\to t\bar{t}$', r'$u\bar{u}\to t\bar{t}$')):
        x, exact, approx = rings(proc)
        ax.set_title(title, pad=5)
        ax.set(xlim=(-.05, 3.05), ylim=(.18, 1.105), yticks=[.2, .4, .6, .8, 1.],
               xticks=[0, .5, 1, 1.5, 2, 2.5, 3])
        ax.grid(axis='y')
        ax.plot(x, exact, 'o-', lw=1.6, color=GREEN, ms=4, label='Exact soft current')
        ax.plot(x, approx, 's--', lw=1.1, color=RUST, mfc='white', ms=3.4,
                label='Colour-connected dipoles')
        ax.plot(null_eta, null_ratio, '-', lw=1, color=BLUE, label='Drell–Yan control')
    axes[0].set_ylabel('Ratio to MG7 kernel')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper left',
               bbox_to_anchor=(.025, 1.018), ncol=3, columnspacing=1.3, handlelength=1.6)
    fig.text(.5, .009, r'Gluon rapidity in the partonic frame, $|\eta|$', ha='center')
    save(fig, 'soft_pattern')


def angular_profile():
    """Show both the hard profile and its single added power on fixed maps."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 2.06))
    fig.subplots_adjust(left=.06, right=.98, wspace=.25, bottom=.24, top=.81)
    x = np.geomspace(.002, 1., 301)
    alpha = .118/(1 + .118*23/(6*np.pi)*np.log(500./91.1876))
    sudakov = -np.expm1(-alpha*6/np.pi*np.log(x)**2)
    for c, color, style in [(.025, RUST, '--'), (.05, GREEN, '-'), (.10, BLUE, ':')]:
        left.plot(x, x*x/(x*x+c*c)*sudakov, style, color=color, lw=1.65,
                  label=f'c = {c:g}')
    left.set(xscale='log', xlim=(.002, 1.), ylim=(0, .78))
    left.set_xticks([.002, .01, .05, .2, 1.], ['.002', '.01', '.05', '.2', '1'])
    left.set_yticks([0, .2, .4, .6])
    left.set_xlabel(r'$k_T/M_B$')
    left.set_title('Fraction of the clipped correction')
    left.legend(loc='upper right', fontsize=7.7, labelspacing=.25, borderaxespad=.1)
    rows = {r['variant']: r for r in read('angular_summary.csv')}
    keys = ['gate_c0.05'] + [f'weak_{i}' for i in range(1, 8)]
    lam = 2.**-np.arange(len(keys))
    scale = 100/lam
    val = np.array([float(rows[k]['dH']) for k in keys])*scale
    err = np.array([float(rows[k]['dH_err']) for k in keys])*scale
    right.errorbar(range(len(keys)), val, yerr=err, color=GREEN, capsize=2.5,
                   fmt='o-', ms=3.5, lw=1.35)
    right.set(ylim=(2.75, 5.5), xlabel=r'Multiplier $\lambda$ in the exponent')
    right.set_xticks([0, 2, 4, 6, 7], ['1', '1/4', '1/16', '1/64', '1/128'])
    right.set_title(r'Signed H change / $\lambda$   (% of native $|\sigma|$)')
    for ax in (left, right):
        ax.grid(axis='y')
    save(fig, 'angular_profile')


def angular_trade():
    rows = read('pilot_paired_bins.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.52), sharey=True)
    fig.subplots_adjust(left=.085, right=.99, bottom=.22, top=.78, wspace=.12)
    for ax, var, title in zip(axes, ['tt_pt', 'j1_pt'],
                              [r'Pair recoil $p_T$  (GeV)', r'Leading jet $p_T$  (GeV)']):
        for k, (c, transfer, marker, color, label) in enumerate([
                (0., 1, 'o', BLUE, 'Δr only'), (.025, 0, 's', GREEN, 'Angular only'),
                (.025, 1, 'D', RUST, 'Angular + Δr')]):
            part = [r for r in rows if r['observable'] == var
                    and float(r['c']) == c and int(r['transfer']) == transfer]
            low, y, err = np.array([[float(r[x]) for r in part]
                                    for x in ('edge', 'percent', 'percent_error')])
            x = np.arange(len(y))
            ax.errorbar(x+.22*(k-1), y, yerr=err, color=color, label=label,
                        fmt=marker, ms=3.1, lw=1.1, capsize=1.3)
        ax.axhline(0., c=MID, lw=.9)
        ax.set_xticks(x, ['0j' if v < 0 else str(int(v)) for v in low])
        ax.set(xlim=(-.6, x[-1]+.6), ylim=(-4.4, 2.85), xlabel=title+'   ·   bin start')
        ax.grid(axis='y')
    axes[0].set_ylabel('Signed change  (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc='upper center',
               title='Stable top pairs    /    c = 0.025', borderaxespad=0., fontsize=8.6)
    save(fig, 'angular_trade')


def angular_order():
    data = read('angular_weak_response.csv')
    fits = read('angular_weak_fits.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.32))
    fig.subplots_adjust(left=.09, right=.985, bottom=.24, top=.83, wspace=.25)
    for ax, var, title in zip(axes, ['H', 'pt30'], ['Signed H rate', 'Recoil above 30 GeV']):
        ax.axvspan(3.95, 8.35, color='#EAF3F0')
        for model, marker, color, label in [('first', 's', RUST, 'Without radiator'),
                                             ('c05', 'o', GREEN, 'Full factor')]:
            rows = [r for r in data if r['model'] == model and r['observable'] == var]
            x, y, e = np.array([[float(r[k]) for r in rows] for k in ('level', 'change', 'error')])
            ax.errorbar(x, y, yerr=e, color=color, fmt=marker, ms=3.3,
                        capsize=1.5, lw=1., label=label)
            par, = [r for r in fits if r['model'] == model and r['observable'] == var
                    and r['start'] == '4' and r['end'] == '8']
            z = np.linspace(4., 8., 60)
            u = 2.**-z
            ax.plot(z, u**float(par['power'])*(float(par['A'])+float(par['B'])*u),
                    lw=1.3, color=color)
        ax.set_xticks(x, ['1' if not i else '1/'+str(2**int(i)) for i in x],
                      rotation=27, ha='right')
        ax.set_yscale('log')
        ax.set(title=title, xlim=(-.35, 8.35), ylim=(6.e-7, .18))
        ax.grid(axis='y', which='major')
        ax.set_xlabel(r'Coupling multiplier $\lambda$', labelpad=0)
    axes[0].set_ylabel('Change / signed total')
    axes[0].legend(loc='lower left', fontsize=8, handlelength=1., borderpad=.2)
    save(fig, 'angular_order')


def restart_spectra():
    raw = read('recoil_bins.csv')
    fit = read('restart_bins.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55), sharey=True)
    fig.subplots_adjust(left=.08, right=.99, bottom=.22, top=.79, wspace=.12)
    for ax, var, title in zip(axes, ['tt_pt', 'j1_pt'],
                              [r'Pair recoil $p_T$  (GeV)', r'Leading jet $p_T$  (GeV)']):
        for k, (data, quantity, color, marker, label) in enumerate([
                (raw, 'hard', BLUE, 's', 'No shower change'),
                (raw, 'continue', RUST, 'D', 'Veto and continue'),
                (fit, 'fitted', GREEN, 'o', 'One calibrated retry')]):
            rows = [r for r in data if r['observable'] == var
                    and float(r['c']) == .05 and r['transfer'] == '1']
            low, y, err = np.array([[float(r[x]) for r in rows]
                                    for x in ('edge', quantity+'_pct', quantity+'_err')])
            x = np.arange(len(y))
            ax.errorbar(x+.225*(k-1), y, yerr=err, color=color, label=label,
                        fmt=marker, ms=3.2, lw=1., capsize=1.4)
        ax.axhline(0., c=MID, lw=.9)
        ax.set_xticks(x, ['0j' if v < 0 else str(int(v)) for v in low])
        ax.set(xlim=(-.6, x[-1]+.6), xlabel=title+'   ·   bin start')
        ax.grid(axis='y')
    axes[0].set_ylabel('Signed change  (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc='upper center',
               columnspacing=1.6, handlelength=1.2, fontsize=9)
    save(fig, 'restart_spectra')


def retry_residuals():
    data = read('retry_replica_bins.csv')
    fig, ax = plt.subplots(figsize=(7.2, 2.33))
    fig.subplots_adjust(left=.095, right=.99, bottom=.24, top=.82)
    for k, (name, color, mark, label) in enumerate([
            ('hard', BLUE, 's', 'Before retry'),
            ('retry', RUST, 'D', 'Retry increment'),
            ('full', GREEN, 'o', 'After retry')]):
        rows = [r for r in data if r['series'] == 'fresh' and r['component'] == name]
        x = np.arange(len(rows))
        ax.scatter(x + .21*(k-1), [float(r['pull']) for r in rows], s=23, color=color,
                   label=label, marker=mark, linewidths=0, zorder=4)
    ax.axhspan(-2., 2., fc=LIGHT, alpha=.38, zorder=0)
    ax.axhline(0., lw=.8, color=MID)
    ax.set_xticks(x, [r['edge'] for r in rows])
    ax.set(yticks=[-3, -2, -1, 0, 1, 2, 3], ylim=(-3.5, 3.5), xlim=(-.64, len(x)-.36),
           ylabel='Direct minus predicted  (σ)',
           xlabel=r'Pair recoil $p_T$  (GeV)   ·   bin start')
    ax.grid(axis='y')
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc='upper center',
               columnspacing=1.65, handlelength=1.2, fontsize=9)
    save(fig, 'retry_residuals')


def local_retry():
    local = read('local_bins.csv')
    fitted = [r for r in read('balance_bins.csv') if r['balance'] == 'same']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65), sharey=True)
    fig.subplots_adjust(left=.085, right=.99, bottom=.22, top=.72, wspace=.12)
    for ax, key, title in zip(axes, ('total', 'versus_same'), ('Relative to Δ', 'Relative to Δr')):
        for i, (rows, tag, color, marker, label) in enumerate([
                (local, 'hard_'+key, BLUE, 's', 'Hard change only'),
                (fitted, key+'_fit', RUST, 'D', 'Fitted retry'),
                (local, key, GREEN, 'o', 'Local Born fraction')]):
            series = [r for r in rows if float(r['c']) == .025 and r['transfer'] == '1'
                      and r['variable'] == 'tt_pt']
            low = [int(float(r['edge'])) for r in series]
            x = np.arange(len(low))
            ys, errors = [[float(r[tag+k]) for r in series] for k in ('_pct', '_err')]
            ax.errorbar(x+.22*(i-1), ys, yerr=errors, fmt=marker, ms=3.1, color=color,
                        label=label, lw=.9, capsize=1.2)
        ax.axhline(0., color=MID, lw=.9)
        ax.set_xticks(x, low)
        ax.tick_params(axis='x', labelsize=7.6)
        ax.set(xlim=(-.56, x[-1]+.56), xlabel=r'Pair recoil $p_T$  (GeV)   ·   bin start')
        ax.set_title(title, pad=6)
        ax.grid(axis='y')
    axes[0].set_ylabel('Signed change  (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3,
               columnspacing=1.45, handlelength=1.4, fontsize=9)
    save(fig, 'local_retry')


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
    headline()
    origins()
    weak_limit()
    weak_response()
    joint_coupling()
    starting_scales()
    radiation()
    guarded_closure()
    composition()
    selected_signs()
    jet_boundary()
    soft_pattern()
    angular_profile()
    angular_trade()
    angular_order()
    restart_spectra()
    retry_residuals()
    local_retry()
