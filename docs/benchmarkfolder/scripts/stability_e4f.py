#!/usr/bin/env python3
"""The stability profiles on the TIRust pin e4f03f1 for benchmark.typ, in the style of stability_plot.py:
one row per family, one column per setup; colour = process, line style = build: 6ba4b53 dotted, e4f03f1
solid, e4f03f1 with the 80-bit switch dash-dotted, the reference g g > t t~ g grey dashed.

    python3 scripts/stability_e4f.py data/raw/stability data/raw/pin_e4f/stability figures

Writes figures/stability_e4f.svg (S and P waves + jet), figures/stability_e4f_octets.svg and
data/stability_e4f.json: per process and setup, the refused points (estimate >= 1), the fractions of points
at or above 1e-3 and 1e-6, the median and the largest estimate of a served point, for the two pins, da7902b
with the bridge v16 and the 80-bit switch. Cases: e4f the pin, e4fep with #PWaveExtendedPrecision, 6ba the
former pin 6ba4b53, 16 and 16ep da7902b."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stability_plot as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

STYLES = [('6ba', ':', 1.4, 'TIRust 6ba4b53 (former pin)'), ('e4f', '-', 1.4, 'TIRust e4f03f1 (pin)'),
          ('e4fep', '-.', 1.4, 'e4f03f1, 80-bit switch')]
BUILDS = ['6ba', '16', 'e4f', '16ep', 'e4fep']
FAMILIES = [
    ('stability_e4f', [(sp.V16_FAMILIES[0][1], sp.V16_S), (sp.V16_FAMILIES[1][1], sp.V16_B)], 3),
    ('stability_e4f_octets', [(sp.OCTET_FAMILIES[0][1], sp.V16_OCT['c']),
                              (sp.OCTET_FAMILIES[1][1], sp.V16_OCT['b'])], 4),
]


def plot(runs, out, families, ncol):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': sp.INK2,
                         'axes.labelcolor': sp.INK, 'xtick.color': sp.INK2, 'ytick.color': sp.INK2,
                         'mathtext.fontset': 'dejavusans'})
    setups = ['A', 'B']
    fig = plt.figure(figsize=(7.2, 3.3 * len(families)))
    subfigs = fig.subfigures(len(families), 1, squeeze=False)[:, 0]
    grid = np.logspace(-16, 0.5, 600)
    for sub, (title, bases) in zip(subfigs, families):
        axes = sub.subplots(1, len(setups), sharey=True, squeeze=False)[0]
        for ax, setup in zip(axes, setups):
            ax.axvline(sp.THRESHOLD, color='#b7b5ae', lw=1.0, zorder=1)
            lines = [(b + s, sp.COLOR[b], ls, lw) for b in bases for s, ls, lw, _ in STYLES]
            lines.append((sp.REFERENCE, sp.COLOR[sp.REFERENCE], '--', 1.4))
            for case, color, ls, lw in lines:
                if (case, setup) not in runs:
                    continue
                a = sp.accuracies(runs[(case, setup)][1])
                frac = np.array([np.mean(a >= d) for d in grid])
                ax.step(grid, np.where(frac > 0, frac, np.nan), where='post', color=color, lw=lw, ls=ls,
                        zorder=3)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlim(1e-16, 2)
            ax.set_ylim(1e-4, 1.4)
            ax.set_xlabel(r'target accuracy $\Delta$')
            ax.set_title(sp.SETUP_TITLE[setup], fontsize=8, color=sp.INK)
            ax.grid(True, which='major', color=sp.GRID, lw=0.5)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            ax.set_xticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1])
        axes[0].set_ylabel(r'fraction with accuracy $\geq\Delta$')
        sub.suptitle(title, fontsize=8.5, color=sp.INK, x=0.06, ha='left')
        procs = [Line2D([], [], color=sp.COLOR[b], lw=1.4, label=sp.LABEL[b].replace(', TIRust 370b632', ''))
                 for b in bases]
        procs.append(Line2D([], [], color=sp.COLOR[sp.REFERENCE], lw=1.4, ls='--', label=sp.LABEL[sp.REFERENCE]))
        keys = [Line2D([], [], color=sp.INK2, lw=lw, ls=ls, label=label) for s, ls, lw, label in STYLES
                if any((b + s, st) in runs for b in bases for st in setups)]
        blank = Line2D([], [], alpha=0, label=' ')
        cells = procs + [blank] * (-len(procs) % ncol) + keys
        cells += [blank] * (-len(cells) % ncol)
        nrows = len(cells) // ncol
        handles = [cells[r * ncol + col] for col in range(ncol) for r in range(nrows)]
        sub.legend(handles, [h.get_label() for h in handles], loc='lower center', ncol=ncol, frameon=False,
                   fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
        sub.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.33, wspace=0.08)
    fig.savefig(out)
    plt.close(fig)


def numbers(runs, case, setup):
    if (case, setup) not in runs:
        return None
    a = sp.accuracies(runs[(case, setup)][1])
    served = a[a < 1]
    return dict(npoints=len(a), refused=int(np.sum(a >= 1)), frac_1e3=float(np.mean(a >= 1e-3)),
                frac_1e6=float(np.mean(a >= 1e-6)), median=float(np.median(a)),
                max_served=float(served.max()) if len(served) else None)


if __name__ == '__main__':
    records, new, figures = sys.argv[1:4]
    runs = sp.load(records)
    runs.update(sp.load(new))
    for stem, families, ncol in FAMILIES:
        plot(runs, os.path.join(figures, stem + '.svg'), families, ncol)
    rows = [dict(case=b, label=sp.TYPST[b], setup=setup, **{s: numbers(runs, b + s, setup) for s in BUILDS})
            for _, families, _ in FAMILIES for _, bases in families for b in bases for setup in ('A', 'B')]
    out = os.path.join(os.path.dirname(os.path.abspath(figures)), 'data', 'stability_e4f.json')
    json.dump(rows, open(out, 'w'), indent=1)
    print(len(rows), 'rows; missing:', [(r['case'], r['setup']) for r in rows if not r['e4f']])
