#!/usr/bin/env python3
"""Collect pre-shower signs, signed bin integrals and paired Δr variations.

All quoted uncertainties are Monte Carlo diagnostics. They treat the LHE rows
as independent draws and the MINT estimate of the absolute normalization as
independent of those rows. No absolute bin is divided by the sample rate.
"""
import argparse
import csv
import gzip
from pathlib import Path
import re

import numpy as np


PT = {
    'dy': ('ll_pt', [0, 2, 4, 6, 8, 10, 15, 20, 30, 50, 100]),
    'higgs': ('h_pt', [0, 5, 10, 15, 20, 25, 30, 40, 60, 100, 150]),
    'top': ('tt_pt', [0, 5, 10, 15, 20, 25, 30, 40, 60, 100, 150]),
    'jet': ('ll_pt', [0, 15, 25, 30, 40, 50, 60, 80, 100, 150]),
}
PT['dyfold'] = PT['dy']
OTHER = {
    'dy': {'ll_y': [-5, -3, -2, -1, 0, 1, 2, 3],
           'cos_cs': [-1, -.75, -.5, -.25, 0, .25, .5, .75],
           'll_m': [60, 76, 84, 88, 90, 92, 94, 98, 106, 120]},
    'higgs': {'h_y': [-5, -3, -2, -1, 0, 1, 2, 3]},
    'top': {'tt_m': [0, 380, 420, 460, 500, 600, 750, 1000],
            'tt_y': [-5, -2, -1, 0, 1, 2]},
}


def write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def load_table(path, names):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        labels = stream.readline().strip().split(',')
        data = np.loadtxt(stream, delimiter=',', usecols=[labels.index(k) for k in names],
                          ndmin=2, encoding='ascii')
    return dict(zip(names, data.T))


def integration(directory):
    text = (directory / 'res_1.txt').read_text().split('Total:')[-1]
    (j, dj), (i, di) = [tuple(map(float, row)) for row in
                        re.findall(r'([+\-0-9.eE]+)\s+\+-\s+([+\-0-9.eE]+)', text)]
    log = (directory / 'alllogs_2.html').read_text()

    def count(key):
        return sum(float(v) for v in re.findall(key + r'\s*:\s*([0-9.eE+\-]+)', log))

    counters = re.findall(r'MG7_DELTAR rows pairs marked capped trials empty retries'
                          r'((?:\s+\d+){7})', log)
    accumulated = np.zeros(7, dtype=int)
    for row in counters:
        accumulated += np.fromstring(row, sep=' ', dtype=int)
    return dict(I=i, dI=di, J=j, dJ=dj, rate_neg=(1-i/j)/2,
                cpu_s=round(count('Time spent in Total'), 4),
                attempts=int(count('another call to the function')),
                over_novi=int(count('upper bound failure, novi')),
                over_virt=int(count('upper bound failure, virt')),
                trials=accumulated[4], empty=accumulated[5], retries=accumulated[6])


def sample(work, proc, label, variables, *, directory=None):
    prefix = work / 'observables' / (proc + '_' + label)
    data = load_table(prefix.with_suffix('.csv'), ['ievt', 'status', 'isorh', 'w_lhe'] + variables)
    summary = prefix.with_suffix('.summary.txt').read_text()
    if 'event_norm = average' not in summary or 'exit_status = 0' not in summary:
        raise ValueError(f'{prefix} requires a completed event_norm=average run')
    w, sh = data['w_lhe'], data['isorh']
    n = len(w)
    if not np.array_equal(data['ievt'], np.arange(n)) or \
            int(re.search(r'events_in_file = (\d+)', summary)[1]) != n:
        raise ValueError('not all LHE events have a row')
    if np.any(abs(w) != abs(w[0])) or np.any(w == 0) or not np.all(np.isin(sh, [1, 2])):
        raise ValueError('not an equal-magnitude, fully S/H-tagged file')
    # Preserve every row for pre-shower signs. Zero failed rows only for measurements.
    status = data['status'].astype(int)
    data['w'] = np.where(status & 3, 0., w)
    if label == 'replay':
        return data, None
    name = 'inspect' if label == 'closure' else label
    info = integration(directory or work / proc / 'Events' / name)
    if not np.isclose(abs(w[0]), info['J'], rtol=1e-6):
        raise ValueError('LHE and MINT absolute normalizations disagree')
    frac = np.mean(w < 0)
    row = dict(process=proc, run=label, n=n, negS=np.count_nonzero((w < 0) & (sh == 1)),
               negH=np.count_nonzero((w < 0) & (sh == 2)), fraction=frac,
               se=np.sqrt(frac*(1-frac)/n), **info, failed=np.count_nonzero(status & 3),
               flagged=np.count_nonzero(status & 12), shower_pb=np.mean(data['w']),
               hash=re.search('lhe_fnv1a64 = (.*)', summary)[1])
    row['cpu_ms_effective'] = 1000*info['cpu_s']/(n*(1-2*frac)**2)
    return data, row


def index(x, edges):
    # Fold lower and upper flow into the first and last bins. For jets,
    # negative first edge reserves a separate bin for the absent jet.
    if edges[0] == -1:
        x = np.where(np.isnan(x), -1, x)
    if not np.isfinite(x).all():
        raise ValueError('missing measurement')
    return np.searchsorted(edges[1:], x, side='right')


def moments(values, rel):
    """Mean and full fixed-N covariance, plus the common error on J."""
    n = len(values)
    means = values.mean(axis=0)
    outer = np.outer(means, means)
    cov = (values.T @ values/n - outer)/(n-1) + rel**2 * outer
    return means, cov


def matrix(data, var, edges):
    # A rejected shower gets no contribution, but stays in the denominator.
    idx = index(np.where(data['w'] == 0, edges[0], data[var]), edges)
    vectors = np.zeros((len(idx), len(edges)))
    vectors[np.arange(len(idx)), idx] = data['w']
    return vectors


def process(work, proc, bins, counts, checks):
    name, edges = PT[proc]
    observables = {name: edges, **OTHER.get(proc, {}),
                   'j1_pt': [-1, 10, 15, 20, 30, 40, 60, 100],
                   'j2_pt': [-1, 10, 15, 20, 30, 40, 60]}
    if proc == 'dyfold':
        tags = ['foldref', 'foldnew']
    elif proc == 'jet':
        tags = ['reference', 'full']
    else:
        tags = ['reference', 'full', 'ceiling', 'closure', 'replay']
        if proc == 'dy':
            tags.extend(('half', 'softer', 'hard', 'caponly'))
    samples, uncertainties = {}, {}
    for tag in tags:
        data, row = sample(work, proc, tag, list(observables))
        samples[tag] = data
        if row:
            counts.append(row)
            uncertainties[tag] = row['dJ']/row['J']
    if 'closure' in samples:
        table = load_table(work / 'observables' / (proc + '_replay.weights.csv'),
                           ['ievt', 'keep', 'cap'])
        k = table['keep'][:, None]
        same = table['cap'] == 0
        original, replay = samples['closure'], samples['replay']
        if not (np.array_equal(table['ievt'], original['ievt']) and
                np.array_equal(original['w_lhe'], replay['w_lhe'])):
            raise ValueError('replay order or weights changed')
        for var in observables:
            if not np.array_equal(original[var][same], replay[var][same], equal_nan=True):
                raise ValueError(f'unmodified replay rows differ in {var}')
        w = original['w_lhe']
        change = w*(k[:, 0]-1)
        print(proc, 'caps', np.count_nonzero(~same), 'zero keep', np.count_nonzero(k[:, 0] == 0),
              'predicted f-', k[w < 0].sum()/k.sum(), 'inclusive shift (pb)',
              change.mean(), '+-', change.std(ddof=1)/np.sqrt(len(w)))
    for var, boundaries in observables.items():
        vectors = {tag: matrix(sample, var, boundaries) for tag, sample in samples.items()}
        result = {tag: moments(vectors[tag], rel) for tag, rel in uncertainties.items()}
        if 'closure' in samples:
            rel = uncertainties['closure']
            base, alt = vectors['closure'], vectors['replay']
            # The diagnostic cap was drawn conditionally on the surviving
            # weight at r=1. Replaying it with k on the *difference* gives
            # the same absolute capped contribution at any r, including 0.
            terms = {'pred_full': k*base, 'pred_half': (.5+.5*k)*base,
                     'pred_caponly': base + k*(alt-base),
                     'pred_ceiling': k*alt, 'delta_transfer': (k-1)*base,
                     'delta_ceiling': k*(alt-base), 'delta_both': k*alt-base}
            for tag, values in terms.items():
                result[tag] = moments(values, rel)
            for label in ('full', 'half', 'ceiling', 'caponly', 'reference'):
                if label not in vectors:
                    continue
                pred = 'closure' if label == 'reference' else 'pred_' + label
                a, b = result[label], result[pred]
                diff, cov = a[0]-b[0], a[1]+b[1]
                # No fitting. Exact empty bins have a null covariance.
                rank = np.linalg.matrix_rank(cov)
                chi2 = diff @ np.linalg.pinv(cov, hermitian=True) @ diff
                scale = np.sqrt(np.maximum(0., np.diag(cov)))
                pulls = np.divide(diff, scale, out=np.zeros_like(diff), where=scale > 0)
                checks.append(dict(process=proc, observable=var, run=label,
                                   chi2=chi2, rank=rank, max_pull=max(abs(pulls))))
        for tag, (values, cov) in result.items():
            for i, low in enumerate(boundaries):
                bins.append(dict(process=proc, observable=var, run=tag, low=low,
                                 pb=values[i], error_pb=np.sqrt(max(0., cov[i, i]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('processes', nargs='*', default=list(PT))
    args = parser.parse_args()
    bins, counts, checks = [], [], []
    args.out.mkdir(parents=True, exist_ok=True)
    for proc in args.processes:
        process(args.work, proc, bins, counts, checks)
    write(args.out / 'samples.csv', counts)
    write(args.out / 'bins.csv', bins)
    if checks:
        write(args.out / 'closure.csv', checks)


if __name__ == '__main__':
    main()
