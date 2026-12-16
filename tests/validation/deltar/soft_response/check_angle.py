#!/usr/bin/env python3
"""Compare analytic soft angles to the independent inverse-map kernel probe."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from run_soft_response import CCOLS, PCOLS, TCOLS, tag, jobs_of, gated_factor, parse_rows
from analyse import write


def mc_magnitude(calls, source):
    """Absolute type-12/13 contribution per call in units of the job's ordinary |rate|."""
    trials = dict(zip(TCOLS, np.loadtxt(source/'so_trials.dat', ndmin=2).T, strict=True))
    hdr, rows, code, weight = parse_rows(source/'so_rows.dat')
    n = len(calls)
    t = calls[:, CCOLS.index('trial')].astype(int)-1
    start = np.cumsum(trials['ncall'].astype(int))-trials['ncall'].astype(int)
    tr = hdr[rows, 0].astype(int)-1
    idx = start[tr] + code//100-1
    np.testing.assert_array_equal(t[idx], tr)
    np.testing.assert_array_equal(calls[idx, CCOLS.index('call')], code//100)
    np.testing.assert_array_equal(trials['vn'][tr], 2)
    ordinary = trials['vn'] == 2
    norm = np.sum(trials['f1'][ordinary]/trials['bound'][ordinary])
    return np.bincount(idx, weights=abs(weight), minlength=n) / (trials['bound'][t] * norm)


def compare(shadow, work, job, recorded):
    with np.load(work/'data'/(tag(job)+'.probe.npz')) as tab:
        c, p = tab['calls'], tab['probe']
    d = np.loadtxt(shadow/'replay'/'SubProcesses'/job/'angular.dat', ndmin=2)
    if d.shape != (len(c), 9) or len(p) != len(c):
        raise ValueError(f'{job}: missing angular calls')
    for i, col in enumerate(('nfks', 'jfks', 'pdg')):
        np.testing.assert_array_equal(d[:, i], c[:, CCOLS.index(col)])
    gluon = d[:, 2] == 21
    for i, col in enumerate(('sqrts', 'kt'), 3):
        np.testing.assert_allclose(d[gluon, i], c[gluon, CCOLS.index(col)], rtol=1.e-10)
    if not (np.isfinite(d).all() and np.all(d[~gluon, 6] == 1.)):
        raise ValueError(f'{job}: nonfinite angle or modified quark')
    m = sum(p[:, PCOLS.index('M'+str(k))] for k in range(1, 5))
    valid = gluon & (m > 0.)
    ratio = np.ones(len(d))
    ratio[valid] = p[valid, PCOLS.index('ELCF')]/m[valid]
    expected = gated_factor(d[:, 5], ~gluon, d[:, 4], d[:, 3], job.split('/')[0], .05, 1.)
    reference = gated_factor(ratio, ~valid, d[:, 4], d[:, 3], job.split('/')[0], .05, 1.)
    gate_err = abs(d[:, 6]-expected)
    if gate_err.max() > 1.e-12:
        raise ValueError(f'{job}: analytic gate disagrees with independent Python expression')
    delta = abs(d[:, 6] - reference)
    magnitude = mc_magnitude(c, recorded/'replay'/'SubProcesses'/job)
    for region, mask in [('all', valid), ('mass_ge_2000', valid & (d[:, 3] >= 2000)),
                         ('threshold', gluon & ~valid)]:
        if not mask.any():
            continue
        dr = abs(d[:, 5] - ratio)[mask] if region != 'threshold' else None
        yield dict(job=job, region=region, calls=len(c), gluons=gluon.sum(), n=mask.sum(),
                   max_mass=d[mask, 3].max(), max_gate_error=gate_err[mask].max(),
                   rate_bound=(magnitude[mask] @ delta[mask]),
                   mean_delta=delta[mask].mean(), q99_delta=np.quantile(delta[mask], .99),
                   max_delta=delta[mask].max(), n_delta_1e3=(delta[mask] > 1.e-3).sum(),
                   mean_ratio_difference=dr.mean() if dr is not None else '',
                   max_ratio_difference=dr.max() if dr is not None else '')


def check_dy(shadow, job):
    """The two incoming singlet-connected ends give the native beam dipole."""
    rows = np.loadtxt(shadow/'replay'/'SubProcesses'/job/'angular.dat', ndmin=2)
    if not (rows.shape[1] == 9 and np.isfinite(rows).all() and np.all(rows[:, 6] == 1.)):
        raise ValueError(f'{job}: the DY null has a nontrivial gate or invalid inputs')
    mask = (rows[:, 2] == 21) & (rows[:, 8] > 0.)
    if not mask.any():
        raise ValueError(f'{job}: no valid soft gluon to test')
    deviation = np.abs(rows[mask, 5] - 1.).max()
    if deviation > 1.e-7:
        raise ValueError(f'{job}: the singlet soft ratio is not one')
    return dict(job=job, calls=len(rows), gluons=np.sum(rows[:, 2] == 21), tested=mask.sum(),
                max_ratio_error=deviation, max_gate_error=abs(rows[:, 6] - 1.).max())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('shadow', type=Path, help='output of insertion.py with shadow enabled')
    cli.add_argument('--recorded', type=Path, help='top replay with MC contribution records')
    cli.add_argument('--dy', action='store_true', help='DY null test, omit work directory')
    cli.add_argument('work', type=Path, nargs='?', help='probe work directory from run_soft_response.py')
    cli.add_argument('out', type=Path)
    a = cli.parse_args()
    if a.dy == bool(a.work) or a.dy == bool(a.recorded):
        cli.error('supply the numerical probe work directory and --recorded for top only')
    if not a.dy and (a.shadow/'fingerprint.txt').read_text() != (a.recorded/'fingerprint.txt').read_text():
        raise ValueError('different generator events')
    if not (a.shadow/'fingerprint.txt').is_file():
        raise ValueError('finish the event-identity check first')
    rows = []
    for job in jobs_of(a.shadow):
        if a.dy:
            rows.append(check_dy(a.shadow, job))
        else:
            rows.extend(compare(a.shadow, a.work, job, a.recorded))
        print(job, 'ok', flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write(a.out, rows)


if __name__ == '__main__':
    main()
