#!/usr/bin/env python3
"""Render the MC@NLO-Delta-r signed recoil comparison in the note."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
INK, BLUE, GREEN, RUST = '#132f46', '#466783', '#007c72', '#b85125'
mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK,
    'xtick.color': BLUE, 'ytick.color': BLUE, 'axes.labelcolor': INK,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'xtick.labelsize': 8.3, 'ytick.labelsize': 8.3, 'axes.titlesize': 10,
    'axes.edgecolor': '#a3b5be', 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.linewidth': .65,
    'legend.frameon': False, 'axes.axisbelow': True, 'grid.linewidth': .55,
    'grid.color': '#dfe8eb', 'svg.hashsalt': 'MG7-local-rad', 'mathtext.fontset': 'dejavusans',
})


def read(name):
    with (ROOT/'data'/name).open() as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    path = ROOT / (name + '.svg')
    fig.savefig(path, metadata={'Date': None}, transparent=True)
    plt.close(fig)
    lines = path.read_text(encoding='utf-8').splitlines()
    path.write_text(''.join(line.rstrip() + '\n' for line in lines), encoding='utf-8')


def first_recoil():
    """Signed densities on physical momentum axes, omitting the unbounded bin."""
    records = read('first_bins.csv')
    shifts = read('first_shifts.csv')
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 4.5),
                             gridspec_kw={'height_ratios': [1.32, 1.]}, sharex='col')
    fig.subplots_adjust(left=.088, right=.985, top=.84, bottom=.159, wspace=.29, hspace=.16)
    for col, (pr, var, title) in enumerate([('dy', 'll_pt', 'Drell–Yan'),
                                            ('higgs', 'h_pt', 'Higgs'),
                                            ('top', 'tt_pt', 'Top pair')]):
        ax, ratio = axes[:, col]
        ax.set_title(title, pad=8, loc='left')
        for j, (case, color, mark, label) in enumerate(
                [('match', BLUE, 'o', 'Δ reference'),
                 ('anchor', GREEN, 's', 'Δr   ·   1 GeV'),
                 ('a5', RUST, '^', 'Δr   ·   5 GeV')]):
            def selected(rows):
                return sorted([r for r in rows if r['tag'] == pr+'_'+case
                               and r['stage'] == 'PS' and r['var'] == var], key=lambda r: int(r['bin']))
            table = [r for r in selected(records) if np.isfinite(float(r['high']))]
            edges = np.array([float(r['low']) for r in table]+[float(table[-1]['high'])])
            widths = np.diff(edges)
            cut = 4 if not col else 10
            ratio.set_xscale('symlog', linthresh=cut, linscale=.54)
            axis = ratio.xaxis.get_transform()
            loc = axis.transform(edges)
            x = axis.inverted().transform(loc[:-1]+(.5+.2*(j-1))*np.diff(loc))
            y = np.array([float(r['pb']) for r in table])/widths
            error = np.array([float(r['se_pb']) for r in table])/widths
            ax.stairs(y, edges, baseline=None, color=color, lw=1.18)
            ax.errorbar(x, y, yerr=error, color=color, label=label, marker=mark, lw=.76,
                        ls='none', markersize=2.65, capsize=0, alpha=.95)
            if j > 0:
                data = [r for r in selected(shifts) if np.isfinite(float(r['high']))]
                assert [r['bin'] for r in data] == [r['bin'] for r in table]
                pct = np.array([float(r['pct']) for r in data])
                err = np.array([100.*float(r['se_pb'])/float(r['ref_pb']) for r in data])
                ratio.stairs(pct, edges, baseline=None, color=color, lw=.93, alpha=.86)
                ratio.errorbar(x, pct, yerr=err, fmt=mark, color=color, lw=.94, markersize=3.1,
                               capsize=0)
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10, subs=(1., 3.)))
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        for g in (ax, ratio):
            g.set_xlim(0, edges[-1])
            g.grid(axis='y')
            g.axvline(cut, color=BLUE, lw=.65, ls=':', alpha=.7)
            g.tick_params(labelsize=7.6)
        ratio.axhline(0, lw=.86, color=INK)
        ratio.set_ylim(-39, 33)
        ratio.set_yticks([-30, -15, 0, 15, 30], labels=['−30', '−15', '0', '+15', '+30'] if not col else ['']*5)
        ticks = [0, 2, 4, 10, 30, 100] if not col else [0, 5, 10, 30, 70, 150]
        ratio.set_xticks(ticks, labels=[str(x) for x in ticks])
    axes[0, 0].set_ylabel('Signed rate  [pb / GeV]')
    axes[1, 0].set_ylabel('Change / Δ  [%]')
    fig.text(.54, .047, 'Recoil transverse momentum  [GeV]', ha='center', fontsize=9., color=BLUE)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center',
               ncol=3, bbox_to_anchor=(.54, 1.012))
    save(fig, 'first_recoil')


if __name__ == '__main__':
    first_recoil()
