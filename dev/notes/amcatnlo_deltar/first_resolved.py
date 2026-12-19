#!/usr/bin/env python3
"""Resolved tree baseline for the Z and W+j shower comparisons.

With --archive PATH, read the verified studies/resolved tables and bind every
matched sample to the nominal event and shower hashes. With no argument,
reproduce the plot and numerical checks using the data shipped with the note.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from first_campaign import DATA, METHODS, close, unique, read, write, save, plt, mpl, require, BLUE, GREEN, RUST

mpl.rcParams['svg.hashsalt'] = 'MG7-resolved-tree'
EDGES = {'z': [10, 12, 16, 20, 24, 32, 40, 56, 80, 112, 200],
         'wpj': [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 160, 200]}
MARKS = [('df', 'Δ, 4 sites', 'o', BLUE), ('rf', 'Δr, 4 sites', 's', RUST),
         ('rb', 'Δr, 32 + KL', 'D', GREEN)]
BAND = '#dfe6ec'


def retrieve(folder, campaign):
    folder = folder/'studies/resolved'
    for line in (folder/'data.sha256').read_text().splitlines():
        sha, path = line.split('  ', 1)
        require(hashlib.sha256((folder/path).read_bytes()).hexdigest() == sha, 'input table', path)
    for source in read(folder/'reference_sources.csv'):
        k, m = source['tag'].split('_')
        entry = campaign[k, m]
        require((entry['sha256'], entry['output'], entry['all_events'], entry['all_neg']) ==
                (source['lhe'], source['shower'], source['entries'], source['negative']), 'events', k, m)
    rows = read(folder/'resolved_rates.csv')
    target = unique(read(folder/'summary.csv'), ('process', 'region', 'channel', 'scale'))
    for s in rows:
        key = (s['process'], s['region'])
        for mult, field in [('0.5', 'tree_half_pb'), ('1.0', 'tree_pb'), ('2.0', 'tree_double_pb')]:
            close(target[key+('common', mult)]['pb'], s[field])
        close(target[key+('common', '1.0')]['se_pb'], s['tree_se_pb'])
        close(target[key+('extra', '1.0')]['pb'], s['finite_pb'])
    return rows


def validate(rows, partial):
    look = unique(rows, ('process', 'method', 'region'))
    methods = sorted({t[1] for t in look})
    require(methods == sorted(METHODS) or (partial and methods == sorted(METHODS[:-1])), 'methods')
    require(len(rows) == 35*len(methods), 'coverage')
    for (key, method, window), r in look.items():
        for s in ('tree_pb', 'tree_se_pb', 'tree_half_pb', 'tree_double_pb', 'finite_pb'):
            close(r[s], look[key, 'df', window][s])
        norm, err = float(r['tree_pb']), float(r['tree_se_pb'])
        require(norm > 0 and err > 0 and (float(r['finite_pb']) == 0) == (key == 'z'), 'flavours')
        close(float(r['shower_pb'])-float(r['hard_pb']), r['migration_pb'])
        for stage in ('hard', 'shower', 'migration'):
            x, e = float(r[stage+'_pb']), float(r[stage+'_se_pb'])
            close(x/norm, r[stage+'_ratio'])
            close(np.hypot(e/norm, x*err/norm**2), r[stage+'_ratio_se'])
    return look


def figure(look):
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.84), sharey=True)
    fig.subplots_adjust(left=.097, right=.98, bottom=.196, top=.795, wspace=.13)
    for ax, (key, edges), label, title in zip(axes, EDGES.items(),
            [r'$p_\mathrm{T}(Z)$  [GeV]', r'$d_2$  [GeV]'], [r'$Z$', r'$W^+j$']):
        x = np.log(np.array(edges))
        ax.set_xscale('log')
        ax.set_title(title, pad=4)
        ax.set_xlabel(label)
        ax.grid(axis='y', color='#e3ebef', lw=.65)
        tabs = [f'{i}_{j}' for i, j in zip(edges, edges[1:])]
        def field(name, method='df'):
            return np.array([float(look[key, method, r][name]) for r in tabs])
        tree = field('tree_pb')
        scale = np.array([field('tree_half_pb')/tree, np.ones(len(tree)), field('tree_double_pb')/tree])
        lo, hi = scale.min(axis=0), scale.max(axis=0)
        ax.fill_between(edges, np.r_[lo, lo[-1]], np.r_[hi, hi[-1]], color=BAND, step='post', zorder=0)
        ax.axhline(1., color=BLUE, linewidth=.9, zorder=1)
        for i, (tag, caption, marker, color) in enumerate(MARKS):
            if (key, tag, tabs[0]) not in look:
                continue
            mids = np.exp(x[:-1]+(.5+.22*(i-1))*np.diff(x))
            ax.errorbar(mids, field('shower_ratio', tag), yerr=field('shower_ratio_se', tag),
                        color=color, elinewidth=.8, capsize=1.4, fmt=marker, ms=3.3, mew=.6,
                        label=caption, markerfacecolor='white' if tag=='df' else color)
        ax.set_xlim(9.7, 204)
        ax.set_xticks([10, 20, 40, 80, 120, 200])
        ax.set_xticks([], minor=True)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    axes[0].set_ylabel('Showered / tree')
    handles, names = axes[0].get_legend_handles_labels()
    handles.append(Patch(facecolor=BAND))
    fig.legend(handles, names+['Tree scale variation'], ncol=4, loc='upper center',
               bbox_to_anchor=(.53, 1.015), columnspacing=1.25, handletextpad=.35, fontsize=8.5)
    save(fig, 'first_resolved')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--partial', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    dest = DATA/'first_resolved_tree.csv'
    if args.archive:
        c = unique(read(DATA/'first_campaign.csv'), ('process', 'method'))
        values = retrieve(args.archive, c)
        validate(values, args.partial)
        write(dest, values)
    figure(validate(read(dest), args.partial))
