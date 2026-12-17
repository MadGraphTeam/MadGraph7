#!/usr/bin/env python3
"""Measure resolved double-log curvature on common positive Born states."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'sudakov'))
from competition import scan_lists
from survival import read_trials, sha, validate

SOURCES = ('intensity', 'MG', 'PY')
TESTS = (*SOURCES, 'MG-PY', 'MG-intensity')
WINDOWS = ((3., 7.5), (4., 7.5), (3., 6.5), (5., 9.5), (3., 9.5))
LOGS = np.arange(1., 9.51, .5)


def validate_settings(root, proc, meta, py):
    """Check the compiled inputs as well as the command-line intent."""
    directory = root/'procs'/proc
    banner, = (directory/'Events/probe').glob('*_banner.txt')
    section = re.search(r'<MGRunCard>\s*(.*?)</MGRunCard>', banner.read_text(), re.S | re.I)
    if not section:
        raise ValueError('missing run card')
    card = {}
    for line in section.group(1).splitlines():
        data = line.split('!')[0].split('#')[0].strip()
        if '=' in data:
            val, key = data.split('=', 1)
            card[key.strip()] = val.strip()
    floor = meta.get('ctiny', 7)
    map_source = (directory/'SubProcesses/genps_fks_radiation.f').read_text().lower()
    if floor not in (7, 8, 9, 10) or map_source.count(f'isr_ctiny=5d-{floor}') != 1:
        raise ValueError('private angular floor differs from the map')
    cover = meta.get('isr_cover', False)
    if (type(cover) is not bool or card.get('deltar_isr_cover', 'False').lower() != str(cover).lower()
            or (cover and (floor != 7 or 'isr_angle_floor(' not in map_source))):
        raise ValueError('mismatched angular coverage')
    factor = meta['factor']
    if (meta['process'] != proc or meta['muf'] != 100 or meta['level'] not in (2, 3, 4)
            or factor not in (50, 100, 200)):
        raise ValueError('wrong sample description')
    numbers = dict(deltar_mode=3, deltar_kernel=1, deltar_ordering=1, deltar_screen=1,
                   deltar_density=1, deltar_ratio=1.5, deltar_pt0=0, deltar_qcut=1,
                   ebeam1=500*factor, ebeam2=500*factor, muf_ref_fixed=100,
                   mur_ref_fixed=100, mur_over_ref=1, iseed=meta['seed'], nevents=meta['n'])
    if proc == 'dy':
        numbers['mll_sf'] = 100*factor
    flags = dict(deltar_running='false', fixed_fac_scale='true', fixed_ren_scale='true')
    for key, value in numbers.items():
        if float(card[key]) != value:
            raise ValueError(f'{key} has value {card[key]}, expected {value}')
    if any(card[key].lower() != val for key, val in flags.items()) or card['pdlabel'].strip(
            "'\"").lower() != 'nn23nlo':
        raise ValueError('wrong PDF, fixed-scale or running settings')
    alpha = .118*2.**-meta['level']
    source = (directory/'Source/alfas_functions.f').read_text()
    fixed = re.findall(r'^\s+ALPHAS=([0-9.]+)d0 ! fixed coupling test', source, re.M)
    if not fixed or any(abs(float(val)-alpha) > 1.e-14 for val in fixed):
        raise ValueError('MG coupling differs')
    build = root/('fixed_'+proc)
    if sha(build/'probe.cc') != py['source'] or sha(build/'py_first') != py['binary']:
        raise ValueError('shower build changed')
    for seed in range(py['seed'], py['seed']+py['replicas']):
        file = root/'work'/(proc+'_probe')/'py'/f'ref_{seed}'
        log = file.with_suffix('.log').read_text()
        if (f'Fixed-coupling control {alpha:g}, frozen PDF 15 at 100 GeV' not in log
                or 'pT0Ref 0 ecmPow 0 nBorn 0 variant base pdf 15' not in log
                or 'PY8 done events %d failed 0' % meta['n'] not in log
                or json.loads(file.with_suffix('.json').read_text())['binary'] != py['binary']):
            raise ValueError(f'shower did not run the required configuration at {seed}')


def window(proc, min_mass):
    if proc not in ('dy', 'higgs') or not np.isfinite(min_mass) or min_mass <= 0:
        raise ValueError('invalid process or mass')
    t = min_mass*np.exp(-LOGS)
    use = (LOGS <= 7.5) & (t >= 10.)
    if proc == 'dy' and use[LOGS == 7.5].all():
        use |= (LOGS > 7.5) & (t > 1.)
    return LOGS[use]


def extract(root, proc):
    base = root/'data'/(proc+'_probe')
    cfg = json.loads(base.with_suffix('.json').read_text())
    run = json.loads((root/('fixed_'+proc)/'record.json').read_text())
    validate_settings(root, proc, cfg, run)
    checks = json.loads(base.with_name(proc+'_probe_checks.json').read_text())
    with np.load(base.with_suffix('.npz')) as z:
        grid, sv, q0, empty, ids, shat, incoming, ex = [
            z[k] for k in ('tgrid', 'SV', 'q0', 'empty', 'ids', 'shat', 'idin', 'EX')]
        validate(checks, sv, q0, empty, grid, ids, endpoint=500*cfg['factor'])
        if (len(sv) != cfg['n'] or checks['production_variant'] != 2
                or np.any(z['nfinal_col'] != 0) or checks['cfg'][5] != 'F'):
            raise ValueError('wrong Born probe')
        if proc == 'dy':
            if not (np.all(incoming[:, 0] == -incoming[:, 1])
                    and np.all(np.isin(np.abs(incoming[:, 0]), [1, 2, 3, 4, 5]))
                    and min(np.sqrt(shat)) >= 100*cfg['factor']*(1.-1.e-8)):
                raise ValueError('wrong DY flavours or dilepton cut')
            keep = np.abs(incoming[:, 0]) <= 3
        else:
            if not np.all(incoming == 21) or not np.allclose(
                    np.sqrt(shat), 125*cfg['factor'], rtol=1.e-8):
                raise ValueError('wrong gg channel or Higgs mass')
            keep = np.ones(len(ids), bool)
        # The primary window has t >= 10 GeV. Only the light quark
        # sample may probe deeper, above the light-leg restart scale.
        hard = np.sqrt(shat)
        logs = window(proc, hard[keep].min())
        thresholds = hard[:, None]*np.exp(-logs)
        if np.any(thresholds[keep] <= q0[keep, None]):
            raise ValueError('threshold below restart')
        # Cross-check the raw marks against both production lists, then
        # evaluate the same competition at the event-dependent cuts.
        test = np.array([10., 50., 200., 1000.])
        use = np.isin(grid, test)
        all_cuts = np.column_stack([np.broadcast_to(test, (len(sv), len(test))), thresholds])
        p, r = scan_lists(z['mk'], 2, all_cuts)
        error = max(np.max(abs(p[:, :, :len(test), 0]+sv[:, 1][:, :, use]-1.)),
                    np.max(abs(r[:, :, :len(test), 0]-ex[:, 1][:, :, use])))
        if error > 1.e-11 or np.any(r[..., 1] != 0):
            raise ValueError('different list or unexpected FSR')
        mg = 1.-p[:, :, len(test):, 0].mean(axis=1)
        intensity = r[:, :, len(test):, 0].mean(axis=1)
    t, _, _, digest, kind = read_trials(root/'work'/(proc+'_probe')/'py', 'ref', len(ids),
                                        run['seed'], run['replicas'], with_kind=True)
    if np.any(kind == 2):
        raise ValueError('FSR on a colour-singlet Born state')
    py = np.column_stack([(t <= col[:, None]).mean(axis=1) for col in thresholds.T])
    data = np.stack([intensity, mg, py], axis=1)[keep]
    cfg.setdefault('ctiny', 7)
    cfg.setdefault('isr_cover', False)
    summary = dict(cfg, selected=len(data), mincut=thresholds[keep].min(),
                   replicas=run['replicas'], pyseed=run['seed'], check=error,
                   marks=sha(base.with_suffix('.drp.gz')), source=run['source'],
                   showers=digest, born=sha(base.with_suffix('.lhe.gz')))
    return summary, logs, data


def moments(logs, data):
    if data.shape[1:] != (3, len(logs)) or not np.isfinite(data).all() or len(data) < 2:
        raise ValueError('malformed sample')
    if (np.any(data < -1.e-13) or np.any(data[:, 1:] > 1.+1.e-13) or
            np.any(np.diff(data[:, 1:], axis=2) > 1.e-13)
            or np.any(np.diff(data[:, 0], axis=1) < -1.e-13)):
        raise ValueError('nonmonotone or invalid survival')
    # One row of data = one Born state, including all repeated showers.
    x = data.reshape(len(data), -1)
    mean = x.mean(axis=0)
    cov = np.cov(x, rowvar=False)/len(x)
    return mean, cov


def log_transform(mean, cov):
    n = len(mean)//3
    if (len(mean) != 3*n or np.any(mean[n:] <= 0) or np.any(mean[n:] > 1.)
            or cov.shape != (3*n, 3*n) or not np.isfinite(mean).all()
            or not np.isfinite(cov).all() or np.linalg.eigvalsh(cov).min() < -1.e-12):
        raise ValueError('bad moments')
    jac = np.r_[np.ones(n), -1./mean[n:]]
    return np.r_[mean[:n], -np.log(mean[n:])], jac[:, None]*cov*jac[None, :]


def series(mean, cov):
    exp, err = log_transform(mean, cov)
    base = np.eye(len(exp)).reshape(3, -1, len(exp))
    for name, mat in zip(TESTS, (*base, base[1]-base[2], base[1]-base[0])):
        yield name, mat @ exp, mat @ err @ mat.T


def fit(x, y, cov, scale):
    """GLS fit of a free constant and single log, plus the leading double log."""
    if len(x) < 4 or not (math.isfinite(scale) and scale > 0.):
        raise ValueError('too few points or nonpositive coupling')
    # Centre the design to avoid large cancellations in the intercept.
    u = x-x.mean()
    design = np.column_stack((np.ones(len(x)), u, u**2*scale))
    chol = np.linalg.cholesky(cov)
    matrix = np.linalg.solve(chol, design)
    values = np.linalg.solve(chol, y)
    v = np.linalg.inv(matrix.T @ matrix)
    beta = v @ matrix.T @ values
    residual = values-matrix @ beta
    return dict(center=x.mean(), value=beta[0], slope=beta[1], curvature=beta[2],
                se=math.sqrt(v[2, 2]), chi2=residual @ residual, ndof=len(x)-3)


def document_one(key, proc, level, logs, mean, cov):
    scale = .118*2.**-level*(8./3. if proc == 'dy' else 6.)/np.pi
    fits, lines = [], []
    for name, obs, var in series(mean, cov):
        for x, val, se in zip(logs, obs, np.sqrt(np.maximum(np.diag(var), 0.))):
            lines.append(dict(run=key, source=name, L=x, value=val, se=se, LL=scale*x*x))
        for lo, hi in WINDOWS:
            if hi > logs[-1]:
                continue
            use = (logs >= lo) & (logs <= hi)
            freq = fit(logs[use], obs[use], var[np.ix_(use, use)], scale)
            expected = 1. if name in SOURCES else 0.
            fits.append(dict(run=key, source=name, low=lo, high=hi, **freq,
                             pull=(freq['curvature']-expected)/freq['se']))
    return fits, lines


def write(file, rows):
    with file.open('w') as dest:
        w = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def table(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def export(out, keys):
    headers, joint = [], []
    seeds, mgseed = set(), set()
    for key, proc, folder in keys:
        head, logs, data = extract(folder, proc)
        streams = set(range(head['pyseed'], head['pyseed']+head['replicas']))
        if streams & seeds or head['seed'] in mgseed:
            raise ValueError('reused random seed')
        seeds |= streams
        mgseed.add(head['seed'])
        headers.append(dict(run=key, **head))
        mean, cov = moments(logs, data)
        for j, value in enumerate(mean):
            joint.append(dict(run=key, source=SOURCES[j//len(logs)], L=logs[j % len(logs)],
                              mean=value, cov=' '.join(f'{x:.17g}' for x in cov[j])))
    write(out/'first_curvature_inputs.csv', headers)
    write(out/'first_curvature_moments.csv', joint)


def review(out):
    headers = table(out/'first_curvature_inputs.csv')
    joint = table(out/'first_curvature_moments.csv')
    fits, lines = [], []
    if len(set(h['run'] for h in headers)) != len(headers):
        raise ValueError('duplicate run')
    for h in headers:
        sample = [r for r in joint if r['run'] == h['run']]
        logs = np.array([float(r['L']) for r in sample if r['source'] == 'intensity'])
        if (not len(logs) or not np.array_equal(logs, LOGS[:len(logs)]) or
                [(r['source'], float(r['L'])) for r in sample] != [(s, l) for s in SOURCES for l in logs]):
            raise ValueError('missing or misordered bins')
        mean = np.array([float(r['mean']) for r in sample])
        cov = np.array([np.fromstring(r['cov'], sep=' ') for r in sample])
        if not np.allclose(cov.T, cov, rtol=1.e-12, atol=1.e-16):
            raise ValueError('asymmetric covariance')
        f, r = document_one(h['run'], h['process'], int(h['level']), logs, mean, cov)
        fits += f
        lines += r
    write(out/'first_curvature_fits.csv', fits)
    write(out/'first_curvature_lines.csv', lines)
    for row in fits:
        if (row['low'], row['high']) == WINDOWS[0]:
            print('%s %s %.5f +/- %.5f   chi2 %.2f/%d' % (
                row['run'], row['source'], row['curvature'], row['se'], row['chi2'], row['ndof']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--run', action='append', nargs=3, metavar=('NAME', 'PROC', 'DIR'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.run:
        export(args.out, [(k, p, Path(f)) for k, p, f in args.run])
    review(args.out)
