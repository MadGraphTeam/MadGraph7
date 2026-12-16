#!/usr/bin/env python3
"""Compare three shower continuations at identical first candidates.

Designed for the 400k stable-top common proposal. A forced first veto
always carries its physical probability. All comparisons retain the
covariance of the paths on one hard event.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
from analyse import moments, write
from analyse_sources import compare, observables
from analyse_veto import CUTOFF, LEDGER, equal_untouched, hist, ledger, mixed, shower
from paired_analysis import VIEWS
from replicas import ratios
from restart import checks, prepare


RULES = ('continue', 'global', 'restart')


def compare_rows(key, c, inputs, showers, checked):
    base, _, info, _, _, _, first, _ = inputs
    legacy = shower(showers/('split'+key), base, info, 27888)
    log, _ = ledger(showers/('split'+key), legacy, c, True)
    p = log['p']
    for field in LEDGER[:8]:
        np.testing.assert_array_equal(log[field], first[field])
    paths, counts = {}, []
    common = None
    for index, tag in enumerate(RULES):
        prefix = checked/(tag+key)
        data = shower(prefix, base, info, 27888)
        record, row = checks(prefix, data, c, index, True)
        for field in LEDGER[:9]:
            np.testing.assert_array_equal(log[field], record[field])
        if index == 0:
            # Compare the literal path to the original split run, including
            # the entire observable output and shared diagnostics.
            equal_untouched(legacy, data, slice(None))
            for field in LEDGER:
                np.testing.assert_array_equal(log[field], record[field])
            common = {k: record[k] for k in ('u1', 'first_pt', 'discard')}
        else:
            for field, array in common.items():
                np.testing.assert_array_equal(record[field], array)
        equal_untouched(base, data, p == 0.)
        paths[tag] = data
        counts.append(row)
    return p, paths, counts


def measure(label, edges, base, paths, scores, v):
    native = base*scores[:, :1]
    hard = base*v[:, None]
    est = {tag: path*v[:, None] for tag, path in paths.items()}
    deltas = {tag: values-native for tag, values in {'hard': hard, **est}.items()}
    deltas.update(global_minus_continue=est['global']-est['continue'],
                  restart_minus_continue=est['restart']-est['continue'],
                  restart_minus_global=est['restart']-est['global'])
    stats = {name: ratios(native, a) for name, a in deltas.items()}
    for i, edge in enumerate(edges):
        row = dict(**label, edge=edge, reference_pb=native[:, i].mean())
        for name, (value, error) in stats.items():
            row[name+'_pct'] = value[i]
            row[name+'_err'] = error[i]
        yield row


def run(work, showers, checked, out):
    inputs = prepare(work, showers)
    base, _, _, _, _, scores, _, _ = inputs
    rows, audit, tests = [], [], []
    for key, c in CUTOFF.items():
        p, paths, counts = compare_rows(key, c, inputs, showers, checked)
        audit.extend(counts)
        for name, edges in {**observables('top'), 'central': [0, 1]}.items():
            ref = hist(base, name, edges)
            variants = {tag: mixed(ref, hist(data, name, edges), p)
                        for tag, data in paths.items()}
            for values in variants.values():
                np.testing.assert_allclose(values.sum(axis=1), base['w'], rtol=1.e-13)
            for transfer in (False, True):
                v = scores[:, VIEWS.index((c, transfer))]
                label = dict(c=c, transfer=int(transfer), observable=name)
                # With a forced restart, even the discarded path is
                # observable. Test it against the *second* independent
                # shower rather than the selected original path.
                repeat = hist(paths['restart'], name, edges)
                second = hist(inputs[1], name, edges)
                diff = (v*p)[:, None]*(repeat-second)
                avg, cov = moments(diff, 0.)
                stats = compare((avg, cov), (np.zeros_like(avg), np.zeros_like(cov)))
                tests.append(dict(**label, **stats))
                rows.extend(measure(label, edges, ref, variants, scores, v))
                if name in ('tt_pt', 'j1_pt', 'j2_pt'):
                    label['observable'] = name+'_below'
                    partial = {tag: a.cumsum(axis=1)[:, :-1] for tag, a in variants.items()}
                    rows.extend(measure(label, edges[1:], ref.cumsum(axis=1)[:, :-1],
                                        partial, scores, v))
        print('verified shared candidates, literal veto and unit sums', c, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    write(out/'recoil_retry_checks.csv', tests)
    write(out/'recoil_counters.csv', audit)
    write(out/'recoil_bins.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'showers', 'checked', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.work, args.showers, args.checked, args.out)
