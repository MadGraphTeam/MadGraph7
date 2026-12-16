#!/usr/bin/env python3
"""Signed absolute binned comparison of continuation/run.py outputs.

Each PREFIX is a run.py --out prefix (PREFIX.csv, PREFIX.ceiling.csv,
PREFIX.summary.txt). The first is the reference. For every observable of
analyse_sources.observables(PROC) (plus nj) and every bin:

  pb      norm_factor * sum_i w_i [bin]       (failed/lost rows count 0 but
  se_pb   norm_factor * sqrt(sum_i w_i^2 [bin])  stay in the normalisation)
  <cls>   the same sum restricted to one event class (S0, W, F or S, H)

Bins fold under- and overflow as analyse.py does (the last bin is open).
Errors treat the LHE rows as independent draws; the MINT error on the
absolute normalisation is not included (common to all bins of one run).

Independent runs: change = test - ref, se = quadrature sum, pull.
--paired (same LHE file showered twice, e.g. with --event-seeds and a
different option): the change and its error come from the per-event
differences, which requires identical ievt and w_lhe columns.

Output: OUT.csv (one row per run, variable and bin), OUT_changes.csv and
a chi2 line per variable on stdout.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True   # no caches next to modules of other tools

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from analyse import index  # noqa: E402
from analyse_sources import observables  # noqa: E402


def axes(proc):
    a = dict(observables(proc))
    a['nj'] = [0, 1, 2, 3, 4]
    return a


def load(prefix, variables):
    prefix = Path(prefix)
    summ = {}
    for line in Path(str(prefix) + '.summary.txt').read_text().splitlines():
        if ' = ' in line and not line.startswith(' '):
            k, v = line.split(' = ', 1)
            summ[k.strip()] = v.strip()
    if summ.get('exit_status') != '0':
        raise SystemExit('%s: driver run did not complete' % prefix)
    cls = {}
    ceil = Path(str(prefix) + '.ceiling.csv')
    if ceil.exists():
        with ceil.open() as f:
            for r in csv.DictReader(f):
                cls[int(r['ievt'])] = r['cls']
    cols = ['ievt', 'status', 'w_lhe', 'sh'] + variables
    rows = {k: [] for k in cols}
    with open(str(prefix) + '.csv') as f:
        for r in csv.DictReader(f):
            for k in cols:
                rows[k].append(r[k])
    d = {k: np.array(rows[k], dtype=float) for k in cols if k != 'sh'}
    d['cls'] = np.array([cls.get(int(i), s) for i, s in zip(d['ievt'], rows['sh'])])
    d['w'] = np.where(d['status'].astype(int) & 3, 0., d['w_lhe'])
    d['norm'] = float(summ['norm_factor'])
    d['name'] = prefix.name
    return d


def bins_of(d, var, edges):
    x = d[var]
    ok = d['w'] != 0
    x = np.where(ok, x, edges[0] if edges[0] != -1 else np.nan)
    return index(x, edges)


def table(d, var, edges):
    idx = bins_of(d, var, edges)
    nb = len(edges)
    w = d['w'] * d['norm']
    pb = np.bincount(idx, weights=w, minlength=nb)
    se = np.sqrt(np.bincount(idx, weights=w * w, minlength=nb))
    per = {c: np.bincount(idx[d['cls'] == c], weights=w[d['cls'] == c], minlength=nb)
           for c in sorted(set(d['cls']))}
    return idx, pb, se, per


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('proc', choices=['dy', 'higgs', 'top', 'jet'])
    ap.add_argument('out', type=Path, help='output prefix')
    ap.add_argument('prefixes', nargs='+', help='run.py output prefixes, reference first')
    ap.add_argument('--paired', action='store_true',
                    help='same events showered twice: per-event differences')
    a = ap.parse_args()
    ax = axes(a.proc)
    runs = [load(p, list(ax)) for p in a.prefixes]
    if a.paired:
        for d in runs[1:]:
            if not (np.array_equal(d['ievt'], runs[0]['ievt'])
                    and np.array_equal(d['w_lhe'], runs[0]['w_lhe'])
                    and d['norm'] == runs[0]['norm']):
                raise SystemExit('--paired needs the same events and weights in the same order')
    out_rows, changes = [], []
    for var, edges in ax.items():
        tabs = [table(d, var, edges) for d in runs]
        for d, (_, pb, se, per) in zip(runs, tabs):
            for b in range(len(edges)):
                r = dict(run=d['name'], var=var, bin=b, low=edges[b],
                         high=edges[b + 1] if b + 1 < len(edges) else 'inf',
                         pb=pb[b], se_pb=se[b])
                r.update({'pb_' + c: v[b] for c, v in per.items()})
                out_rows.append(r)
        ref_idx, ref_pb, ref_se, _ = tabs[0]
        for d, (idx, pb, se, _) in zip(runs[1:], tabs[1:]):
            if a.paired:
                nb = len(edges)
                w0, w1 = runs[0]['w'] * runs[0]['norm'], d['w'] * d['norm']
                n = len(w0)
                m0 = np.zeros((n, nb))
                m1 = np.zeros((n, nb))
                m0[np.arange(n), ref_idx] = w0
                m1[np.arange(n), idx] = w1
                err = np.sqrt(((m1 - m0) ** 2).sum(axis=0))
            else:
                err = np.hypot(ref_se, se)
            chi2, ndf = 0., 0
            for b in range(len(edges)):
                ch = pb[b] - ref_pb[b]
                pull = ch / err[b] if err[b] > 0 else 0.
                chi2 += pull * pull
                ndf += err[b] > 0
                changes.append(dict(reference=runs[0]['name'], run=d['name'], var=var, bin=b,
                                    low=edges[b],
                                    high=edges[b + 1] if b + 1 < len(edges) else 'inf',
                                    ref_pb=ref_pb[b], test_pb=pb[b], change_pb=ch, se_pb=err[b],
                                    pull=pull,
                                    pct=100. * ch / ref_pb[b] if ref_pb[b] else float('nan')))
            print('COMPARE %s vs %s %-6s chi2/ndf = %.2f/%d%s' % (
                d['name'], runs[0]['name'], var, chi2, ndf, ' (paired)' if a.paired else ''))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for path, rows in ((Path(str(a.out) + '.csv'), out_rows),
                       (Path(str(a.out) + '_changes.csv'), changes)):
        if not rows:
            continue
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, keys, restval='', lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
