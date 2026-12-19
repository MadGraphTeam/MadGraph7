#!/usr/bin/env python3
"""Check and draw the six-method study from the small tables beside the note.

Use --archive PATH to extract the tables from a completed validation directory.
The archive must contain the rates, time measurements, pre-hit trial estimates
and review fingerprints of all six independent samples of each process.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from first_folding import DATA, INK, BLUE, GREEN, RUST, LIGHT, MID, plt, mpl, require, read, write, save

mpl.rcParams['svg.hashsalt'] = 'MG7-six-method-validation'
METHODS = ('mc', 'd', 'df', 'r', 'rf', 'rb')
FOLDS = dict(zip(METHODS, ('111', '111', '221', '111', '221', '442')))
SIGNS = ('trials', 'pre_pct', 'pre_se_pct', 'clip_pct', 'clip_shift_pp',
         'clip_shift_se_pp', 'single_trial_channels', 'uncovered_J_pct')
CLOCK = ('grid_s', 'integrate_s', 'generate_s', 'effective_events', 'seconds_per_effective',
         'generation_s_per_effective')
COLS = ('process', 'method', 'folding', 'seed', 'sha256', 'I_pb', 'dI_pb', 'J_pb', 'dJ_pb',
        'all_events', 'all_neg', 'above_bound', 'step1_rate_pct', 'corrected_rate_pct')
PROCESSES = ('wp', 'z', 'h', 'tt', 'wpj', 'zj', 'zz', 'ww', 'hj', 'bb', 'ttj', 'wwj', 'zzj',
             'zjj', 'wpjj', 'hjj', 'bbz', 'wwz', 'zzz', 'ttz', 'wwbb')
TEX = (r'$W^+$', r'$Z$', r'$H$', r'$t\bar t$', r'$W^+j$', r'$Zj$', r'$ZZ$', r'$W^+W^-$',
       r'$Hj$', r'$b\bar b$', r'$t\bar tj$', r'$W^+W^-j$', r'$ZZj$', r'$Zjj$', r'$W^+jj$',
       r'$Hjj$', r'$b\bar b Z$', r'$W^+W^-Z$', r'$ZZZ$', r'$t\bar tZ$', r'$W^+W^- b\bar b$')


def unique(rows, cols):
    d = {tuple(r[k] for k in cols): r for r in rows}
    require(len(d) == len(rows), 'duplicate records', cols)
    return d


def close(a, b):
    require(math.isclose(float(a), float(b), rel_tol=2e-10, abs_tol=1.e-10), a, b)


def fetch(archive, partial):
    data = archive/'data'
    meta = json.loads((data/'book.json').read_bytes())
    proof = json.loads((archive/'analysis/implementation_review.json').read_bytes())
    require(list(meta['processes']) == list(PROCESSES), 'process order')
    require(meta['ready'] == meta['showers'] and (partial or meta['ready'] == 126), 'incomplete samples')
    rates = unique(read(data/'rates.csv'), ('process', 'method'))
    times = unique(read(data/'worker_times.csv'), ('process', 'method'))
    trials = unique(read(data/'trial_signs.csv'), ('process', 'folding'))
    out = []
    for k in PROCESSES:
        names = meta['processes'][k]['drawn']
        require(sorted(names) == sorted(proof[k]['methods']), 'unsigned review', k)
        digest = hashlib.sha256()
        for m in sorted(names):
            for p in (archive/'records'/k/m/'rates.json', data/k/(m+'.json'),
                      data/k/(m+'.bounds.json'), archive/'records'/k/m/'kinematics.json'):
                digest.update(hashlib.sha256(p.read_bytes()).digest())
        require(proof[k]['fingerprint'] == digest.hexdigest(), 'review drift', k)
        for m in METHODS:
            if m not in names:
                require(m == 'rb' and partial, 'missing sample', k)
                continue
            r, t = rates[k, m], times[k, m]
            source = archive/'records'/k/m
            raw = json.loads((source/'rates.json').read_bytes())
            sh = json.loads((source/'shower.json').read_bytes())
            require(r['sha256'] == raw['sha256'] == sh['sha256'], 'hard input', k, m)
            require(t['events'] == r['all_events'] and t['negative'] == r['all_neg'], 'time sample')
            entry = {v: r[v] for v in COLS}
            entry.update(label=meta['processes'][k]['label'], shower_seed=sh['seed'],
                         output=sh['output'], raw_pct=100*int(r['all_neg'])/int(r['all_events']))
            entry.update({a: t[a] for a in CLOCK})
            if m.startswith('r'):
                tr = trials[k, FOLDS[m]]
                require(tr['clipped_trials'] == r['above_bound'], 'overflows', k, m)
                close(tr['raw_pct'], entry['raw_pct'])
                entry.update({a: tr[a] for a in SIGNS})
            else:
                entry.update({a: '' for a in SIGNS})
            out.append(entry)
    require(len(out) == len(times) == len(rates) == meta['ready'], 'row count')
    return out


def check(rows, partial=False):
    d = unique(rows, ('process', 'method'))
    require(105 <= len(d) <= 126 and (partial or len(d) == 126), 'campaign coverage')
    for field in ('sha256', 'output', 'seed', 'shower_seed'):
        require(len({s[field] for s in rows}) == len(rows), 'reused stream', field)
    for k in PROCESSES:
        require(all((k, m) in d for m in METHODS[:-1]), 'missing reference', k)
        require(len({s['all_events'] for s in rows if s['process'] == k}) == 1, 'unequal size')
    for (k, m), r in d.items():
        require(r['folding'].replace(' ', '') == FOLDS[m], k, m, 'folds')
        n, a = map(int, (r['all_events'], r['all_neg']))
        close(100*a/n, r['raw_pct'])
        close(50*(1-float(r['I_pb'])/float(r['J_pb'])), r['step1_rate_pct'])
        effective = (n-2*a)**2/n
        close(effective, r['effective_events'])
        close(sum(float(r[f]) for f in CLOCK[:3])/effective, r['seconds_per_effective'])
        close(float(r['generate_s'])/effective, r['generation_s_per_effective'])
        if m.startswith('r'):
            close(float(r['pre_pct'])+float(r['clip_shift_pp']), r['clip_pct'])
            require(int(r['trials']) >= n and float(r['pre_se_pct']) >= 0 and
                    float(r['clip_shift_se_pp']) >= 0, 'pre-hit estimates', k, m)
    return d


def graph(d):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.99), sharey=True,
                             gridspec_kw={'width_ratios': [1.13, 1]})
    fig.subplots_adjust(left=.146, right=.974, top=.873, bottom=.115, wspace=.14)
    y = np.arange(21)
    axes[0].set_yticks(y, TEX, fontsize=8.55)
    axes[0].set_ylim(20.6, -.6)
    columns = [('rf', BLUE, 'o', 'Δr, 4 sites'), ('rb', GREEN, 'D', 'Δr, 32 + KL')]
    handles = []
    for ax in axes:
        ax.tick_params(axis='y', length=0, pad=5)
        ax.grid(visible=True, axis='x', zorder=0)
        ax.spines['left'].set_visible(False)
        for j in y[::2]:
            ax.axhspan(j-.5, j+.5, color='#f0f5f6', zorder=-1, lw=0)
    for name, color, marker, label in columns:
        if not any((k, name) in d for k in PROCESSES):
            continue
        handles.append(Line2D([], [], marker=marker, color=color, markersize=4.5,
                              linestyle='', label=label))
        for j, k in enumerate(PROCESSES):
            if (k, name) not in d:
                continue
            r, den = d[k, name], d[k, 'df']
            vals = [float(den['step1_rate_pct'])-float(r['step1_rate_pct']),
                    float(r['seconds_per_effective'])/float(den['seconds_per_effective'])]
            for h, (ax, v) in enumerate(zip(axes, vals)):
                ax.scatter(v, j, s=14.5, marker=marker, facecolor=color, linewidth=.35,
                           edgecolor='white', zorder=4)
                if name == 'rb':
                    rf = d[k, 'rf']
                    prev = (float(den['step1_rate_pct'])-float(rf['step1_rate_pct']) if h == 0 else
                            float(rf['seconds_per_effective'])/float(den['seconds_per_effective']))
                    ax.plot([prev, v], [j, j], color=MID, lw=.9, zorder=2)
    axes[0].axvline(0, color=RUST, lw=.8, zorder=1)
    axes[0].set_title('Integrated negative fraction', pad=8)
    axes[0].set_xlabel('Reduction vs folded Δ (pp)')
    axes[1].set_title('Worker time per effective event', pad=8)
    axes[1].set_xscale('log')
    axes[1].axvline(1, color=RUST, lw=.8, zorder=1)
    axes[1].set_xlabel('Ratio to folded Δ')
    left, right = axes[1].get_xlim()
    ticks = [x for x in (.5, 1, 2, 3, 5, 8, 12, 20, 32, 50, 80, 120) if left <= x <= right]
    axes[1].set_xticks(ticks)
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    axes[1].set_xticks([], minor=True)
    fig.legend(handles=handles, loc='upper center', ncol=2, bbox_to_anchor=(.56, 1.004))
    save(fig, 'first_campaign')


def summary(d):
    for m in ('rf', 'rb'):
        pairs = [(d[k, 'df'], d[k, m]) for k in PROCESSES if (k, m) in d]
        if not pairs:
            continue
        print(m, len(pairs), 'processes')
        for a, b in (('raw_pct', 'raw_pct'), ('step1_rate_pct', 'step1_rate_pct'),
                     ('seconds_per_effective', 'seconds_per_effective'),
                     ('generation_s_per_effective', 'generation_s_per_effective')):
            vals = [(float(y[b])/float(x[a]) if a.endswith('effective') else float(x[a])-float(y[b]))
                    for x, y in pairs]
            print(a, b, 'min, median, max:', *(round(t, 5) for t in
                  (min(vals), statistics.median(vals), max(vals))))
        print('median clipping shift (pp)', statistics.median(float(y['clip_shift_pp']) for x, y in pairs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--partial', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    csv_file = DATA/'first_campaign.csv'
    if args.archive:
        new = fetch(args.archive, args.partial)
        check(new, args.partial)
        write(csv_file, new)
    lookup = check(read(csv_file), args.partial)
    summary(lookup)
    graph(lookup)
