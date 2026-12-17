#!/usr/bin/env python3
"""Survival on identical positive Born records. One independent row per Born.

The Pythia trials and the two lists on a row are repeated measurements.
The errors below include their fluctuations and Born sampling in a single
cluster, including for the product with the empty-state continuation.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from patch_probe import TGRID


def sha(f):
    digest = hashlib.sha256()
    with f.open('rb') as stream:
        for part in iter(lambda: stream.read(1024*1024), b''):
            digest.update(part)
    return digest.hexdigest()


def read_trials(root, kind, n, first_seed, nrep, require_record=True, with_kind=False):
    """Read deterministic replica set, rejecting truncated and failed showers."""
    paths = [root / f'{kind}_{first_seed+i}.csv' for i in range(nrep)]
    if nrep < 1 or set(paths) != set(root.glob(kind + '_*.csv')):
        raise ValueError(f'{root}: unexpected replica set for {kind}')
    tt, qq, forced, branches = [], [], [], []
    digest = hashlib.sha256()
    variant = {'ref': 'base', 'cont_min': 'base', 'cont_common': 'base'}.get(kind, kind)
    src = kind if variant == 'base' else 'ref'
    if require_record:
        source = sha(root.parent/(src+'.lhe'))
    for j, file in enumerate(paths):
        checksum = sha(file)
        if require_record:
            rec = json.loads(file.with_suffix('.json').read_text())
            if j == 0:
                binary = rec['binary']
            if rec != dict(lhe=source, seed=first_seed+j, binary=binary, csv=checksum, variant=variant):
                raise ValueError(f'{file}: replica does not match run record')
        digest.update((file.name + ' ' + checksum + '\n').encode())
        d = np.loadtxt(file, delimiter=',', skiprows=1, ndmin=2)
        if (d.shape != (n, 14) or not np.isfinite(d).all()
                or not np.array_equal(d[:, 0], np.arange(n)) or np.any(d[:, 1] != 1)):
            raise ValueError(f'{file}: failed or missing shower, or row mismatch')
        t, branch, q, tmax, nem, isr, fsr, forced1 = d[:, [2, 3, 5, 7, 8, 9, 10, 11]].T
        have = nem > 0
        if (not np.array_equal(nem, isr+fsr) or np.any(nem < 0.)
                or not np.array_equal(t > 0., have)
                or not np.array_equal(q >= 0., have)
                or not np.array_equal(branch != 0, have)
                or not np.isin(branch, [0., 1., 2.]).all()
                or np.any((branch == 1.) & (isr == 0.)) or np.any((branch == 2.) & (fsr == 0.))
                or np.any(tmax < t) or np.any((forced1 != 0.) & (branch != 1.))):
            raise ValueError(f'{file}: invalid first emission')
        tt.append(np.where(have, t, 0.))
        qq.append(np.where(have, q, 0.))
        forced.append(forced1)
        if with_kind:
            branches.append(branch.astype("u1"))
    result = np.stack(tt, axis=1), np.stack(qq, axis=1), np.stack(forced, axis=1), digest.hexdigest()
    return result + (np.stack(branches, axis=1),) if with_kind else result


def validate(checks, sv, q0, empty, t, ids, *, endpoint=6500.):
    n = len(q0)
    vprod = checks['production_variant']
    if (len(set(ids)) != n or checks['n_lhe'] != n or checks['n_records'] != n
            or not checks['weights_equal'] or not checks['all_positive']
            or checks['unused_records'] or vprod not in (1, 2)
            or checks['nonmonotone_lists'] or checks['lists_not_one_at_6500']
            or not checks['max_survival_recompute_err'] <= 1.e-13
            or not checks['max_exponent_recompute_relerr'] <= 1.e-12
            or not checks['max_t0_vs_empty_err'] <= 1.e-14):
        raise ValueError('incomplete or inconsistent Born probe')
    if (not np.array_equal(t, [*TGRID[:-1], endpoint]) or sv.shape != (n, 3, 2, len(t))
            or not np.isfinite(sv).all() or np.min(sv) < -1.e-14
            or np.max(sv) > 1.+1.e-14 or np.min(np.diff(sv, axis=-1)) < -1.e-14
            or not np.all(sv[:, :, :, -1] == 1.)
            or not np.allclose(sv[:, vprod-1, :, 0], empty, rtol=0, atol=1.e-14)):
        raise ValueError('invalid survival or wrong production variant')
    floor = (t[None, :] <= q0[:, None])[:, None, None, :]
    if (not np.isfinite(q0).all() or np.min(q0) < 1.-1.e-10
            or np.any(floor & (np.abs(sv-sv[:, :, :, :1]) > 1.e-14))):
        raise ValueError('survival changed below the Born-dependent floor')


def average(x):
    return np.mean(x, axis=0), np.std(x, axis=0, ddof=1)/np.sqrt(len(x))


def cdf(t, trials):
    return np.column_stack([np.mean(trials <= cut, axis=1) for cut in t])


def scores(sv, py, py_q, cont, direct, forced):
    """Conditional expectation at fixed Born and recorded start scales.

    cont is identically one at and above each row's floor. Below the floor,
    multiply the list survival and the survival of the handoff on that row.
    """
    nominal, evo, smooth = sv.mean(axis=2).transpose(1, 0, 2)
    return dict(py_t=py, py_q=py_q, q=nominal, t=evo, damp=smooth,
                shower_t=evo*cont, shower_damp=smooth*cont,
                change_t=evo*cont-py, change_damp=smooth*cont-py,
                change_q=nominal-py_q, change_common=smooth*(direct-cont),
                first_forced=forced)


def split_difference(t, q0, sv, ref, cont):
    """At t < q0 replace the generator plateau by native survival at q0.

    All products involve independent trials conditional on one Born state.
    At t >= q0 the start restriction ensures that the restart term is zero.
    """
    full = cdf(t, ref)
    above = np.maximum(full, np.mean(ref <= q0[:, None], axis=1)[:, None])
    restarted = cdf(t, cont)
    if not np.all(restarted[t[None, :] >= q0[:, None]] == 1.):
        raise ValueError('continuation above the handoff scale')
    joint = sv[:, 2].mean(axis=1)*restarted
    native_restart = above*restarted
    return dict(rate_part=joint-native_restart, restart_part=native_restart-full,
                py_restarted=native_restart)


def selections(p, idin):
    incoming = np.abs(idin)
    heavy = np.isin(incoming, (4, 5)).any(axis=1)
    yield 'all', np.ones(len(heavy), dtype=bool)
    if p == 'dy':
        yield 'light', ~heavy
        yield 'charm', incoming[:, 0] == 4
        yield 'bottom', incoming[:, 0] == 5
    elif p in ('jet', 'top'):
        yield 'heavy', heavy
        yield 'light', ~heavy
        yield 'gg' if p == 'top' else 'qg', (incoming == 21).any(axis=1)


def rows(proc, label, mask, t, series):
    n = int(mask.sum())
    if n < 2:
        return
    data = {}
    for name, value in series.items():
        data[name], data[name+'_se'] = average(value[mask])
    for j, cut in enumerate(t):
        yield dict(process=proc, subset=label, t_GeV=cut, n=n,
                   **{k: v[j] for k, v in data.items()})


def scan(work, proc, run, nref=12, ncont=6, controls=0):
    prefix = proc+'_'+run
    files = work/'data'
    root = work/'work'/prefix
    checks = json.loads((files/(prefix+'_checks.json')).read_text())
    with np.load(files/(prefix+'.npz')) as z:
        idin, t, sv, q0 = (z[k] for k in ('idin', 'tgrid', 'SV', 'q0'))
        validate(checks, sv, q0, z['empty'], t, z['ids'])
        if not np.allclose(z['nfinal_col'], {'dy': 0, 'higgs': 0, 'top': 2, 'jet': 1}[proc]):
            raise ValueError('unexpected final-state multiplicity')
    n = len(q0)
    ref, refq, force, rs = read_trials(root/'py', 'ref', n, 1001, nref)
    low, _, _, ls = read_trials(root/'py', 'cont_min', n, 2001, ncont)
    common, _, _, cs = read_trials(root/'py', 'cont_common', n, 3001, ncont)
    if np.any(np.maximum(low, common) > q0[:, None]*(1.+2.e-7)):
        raise ValueError('a Pythia continuation crossed the empty-state ceiling')
    forced = np.column_stack([np.mean((ref > cut)*force, axis=1) for cut in t])
    series = scores(sv, cdf(t, ref), cdf(t, refq), cdf(t, low), cdf(t, common), forced)
    series.update(split_difference(t, q0, sv, ref, low))
    if not np.allclose(series['rate_part']+series['restart_part'], series['change_damp'],
                       atol=1.e-14, rtol=0.):
        raise ValueError('survival decomposition failed')
    info = dict(process=proc, name=prefix, n=n, nref=nref, ncont=ncont,
                card_variant=checks['production_variant'],
                survival_error=checks['max_survival_recompute_err'],
                exponent_error=checks['max_exponent_recompute_relerr'],
                empty_error=checks['max_t0_vs_empty_err'],
                lhe_sha256=sha(files/(prefix+'.lhe.gz')), marks_sha256=sha(files/(prefix+'.drp.gz')),
                ref_sha256=rs, low_sha256=ls, common_sha256=cs)
    if controls:
        for key, start in [('pdf15', 4001), ('nlo', 5001), ('p05', 6001)]:
            other, _, _, keyhash = read_trials(root/'py', key, n, start, controls)
            value = cdf(t, other)
            series[key] = value
            series[key+'_minus_base'] = value - series['py_t']
            series['damp_minus_'+key] = series['shower_damp'] - value
            info[key + '_sha256'] = keyhash
        info['controls'] = controls
    return info, [row for k, m in selections(proc, idin) for row in rows(proc, k, m, t, series)]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('processes', nargs='+', choices=['dy', 'higgs', 'top', 'jet'])
    cli.add_argument('--run', default='probe')
    cli.add_argument('--ref', type=int, default=12)
    cli.add_argument('--cont', type=int, default=6)
    cli.add_argument('--controls', type=int, default=0)
    opts = cli.parse_args()
    if len(set(opts.processes)) != len(opts.processes):
        cli.error('each process should occur once')
    summary, data = [], []
    for p in opts.processes:
        info, points = scan(opts.work, p, opts.run, opts.ref, opts.cont, opts.controls)
        print(p, info['n'], len(points), flush=True)
        summary.append(info)
        data.extend(points)
    opts.out.mkdir(parents=True, exist_ok=True)
    for name, values in [('survival', data), ('survival_runs', summary)]:
        with (opts.out/f'first_{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(values)


if __name__ == '__main__':
    main()
