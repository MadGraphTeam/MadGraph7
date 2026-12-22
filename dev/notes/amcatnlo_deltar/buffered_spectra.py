#!/usr/bin/env python3
"""Draw the kT resolution spectra of the merged samples from buffered_spectra.csv."""
from pathlib import Path
import math

from first_folding import mpl, plt, read, require, DATA, ROOT, LIGHT

mpl.rcParams['svg.hashsalt'] = 'MG7-deltar-spectra'
METHODS = (('mc', 'MC@NLO', '#495568', 'o'), ('df', 'Δ folded', '#664da4', 's'),
           ('rb', 'Δr best', '#b8336a', 'D'), ('rho', 'Δρ', '#986300', '^'))
PROCESSES = (('w', 'W⁺ + jets'), ('tt', 'tt̄ + jets'))
OBSERVABLES = (('sqrt_d01', r'$\sqrt{d_{01}}$'), ('sqrt_d12', r'$\sqrt{d_{12}}$'))
LABELS = {0, 10, 20, 30, 40, 50, 75, 110, 180, 500}
RANGE = .55, 1.45


def error(row):
    return math.hypot(float(row['event_se_pb']), float(row['norm_se_pb']))


def draw(top, low, groups):
    base = groups['df']
    edges = [float(r['low']) for r in base] + [float(base[-1]['high'])]
    absent = 0
    present = [m for m in METHODS if m[0] in groups]
    for index, (tag, name, colour, marker) in enumerate(present):
        rows = groups[tag]
        require([r['low'] for r in rows] == [r['low'] for r in base], 'Binning', tag)
        shift = .16 * (index - (len(present) - 1) / 2)
        style = dict(fmt=marker, color=colour, ms=2.7, lw=.8, capsize=0)
        x, y, dy, u, v, dv = [], [], [], [], [], []
        for i, (r, b) in enumerate(zip(rows, base)):
            value, width, ref = float(r['pb']), float(r['high']) - float(r['low']), float(b['pb'])
            if value <= 0:
                absent += 1
            else:
                x.append(i + .5 + shift); y.append(value / width); dy.append(error(r) / width)
            if tag != 'df' and ref > 3 * error(b):
                q = value / ref
                spread = math.hypot(error(r), q * error(b)) / ref
                at = i + .5 + shift
                if RANGE[0] <= q <= RANGE[1]:
                    u.append(at); v.append(q); dv.append(spread)
                else:
                    edge, arrow = (RANGE[1] - .03, '^') if q > 1 else (RANGE[0] + .03, 'v')
                    low.plot([at], [edge], arrow, color=colour, ms=4, mfc='none')
        # Bars reaching zero are cut at the lower axis limit.
        top.errorbar(x, y, yerr=[[min(e, .999 * a) for a, e in zip(y, dy)], dy], label=name, **style)
        if u:
            low.errorbar(u, v, yerr=dv, **style)
    for i, b in enumerate(base):
        if float(b['pb']) > 3 * error(b):
            e = error(b) / float(b['pb'])
            low.fill_between([i, i + 1], 1 - e, 1 + e, color=LIGHT, lw=0)
    low.axhline(1, color='#664da4', lw=.8)
    top.set_yscale('log')
    positive = [float(r['pb']) / (float(r['high']) - float(r['low'])) for g in groups.values() for r in g if float(r['pb']) > 0]
    top.set_ylim(min(positive) / 3, max(positive) * 2.5)
    low.set_ylim(*RANGE)
    low.set_xlim(0, len(base))
    ticks = [i for i, e in enumerate(edges) if e in LABELS]
    low.set_xticks(ticks, [f'{edges[i]:g}' for i in ticks])
    for ax in (top, low):
        ax.grid(axis='y')
    return absent


def main():
    data = {}
    for r in read(DATA / 'buffered_spectra.csv'):
        data.setdefault((r['process'], r['observable']), {}).setdefault(r['method'], []).append(r)
    fig = plt.figure(figsize=(7.1, 7.9))
    outer = fig.add_gridspec(2, 2, left=.095, right=.975, top=.925, bottom=.06, hspace=.27, wspace=.2)
    for i, (process, title) in enumerate(PROCESSES):
        for j, (observable, symbol) in enumerate(OBSERVABLES):
            grid = outer[i, j].subgridspec(2, 1, height_ratios=(2.1, 1), hspace=.07)
            top = fig.add_subplot(grid[0])
            low = fig.add_subplot(grid[1], sharex=top)
            groups = data[process, observable]
            require('df' in groups and all(len(v) == 19 for v in groups.values()), 'Spectrum', process, observable)
            absent = draw(top, low, groups)
            top.tick_params(labelbottom=False)
            top.set_title(f'{title}  ·  {symbol}')
            low.set_xlabel(symbol + ' [GeV]', labelpad=2)
            if j == 0:
                top.set_ylabel('pb / GeV')
                low.set_ylabel('Ratio to Δ folded')
            if absent:
                top.text(.03, .05, f'{absent} non-positive bin' + ('s' if absent > 1 else '') + ' not drawn',
                         transform=top.transAxes, fontsize=7.5)
            if len(groups) < len(METHODS):
                missing = ', '.join(name for tag, name, *_ in METHODS if tag not in groups)
                top.text(.97, .93, 'Pending: ' + missing, transform=top.transAxes, ha='right', fontsize=7.5)
            if i == j == 0:
                handles, names = top.get_legend_handles_labels()
    fig.legend(handles, names, ncol=4, loc='upper center', bbox_to_anchor=(.54, .995))
    fig.savefig(ROOT / 'buffered_spectra.svg', metadata={'Date': None})


if __name__ == '__main__':
    main()
