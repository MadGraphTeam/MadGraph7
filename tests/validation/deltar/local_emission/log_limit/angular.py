#!/usr/bin/env python3
"""Does the lower FKS angular endpoint account for a deficit in the exponent?

At fixed t/Q the ISR coordinate is y = (t/Q)^2 z/(1-z)^2. The lower
limit on y introduces another moving endpoint z_-(L) = z_+(L+ln(eps)/2).
The missing integral has the same second derivative as the finite-z law
evaluated at that shifted log. Compare with a *conditional* exponent
difference before any average over Born momenta.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import curvature as c
import endpoint as e

NAMES = ('intensity', 'log_py', 'diag_loss', 'other_loss')
WINDOWS = ((3., 7.5), (5., 9.5), (3., 9.5))


def forecast(logs, x, ids, proc, alpha, compute, order, eps):
    if not 0. < eps < 1. or not np.isfinite(eps):
        raise ValueError('invalid angular endpoint')
    return e.predict(logs + .5*np.log(eps), x, ids, proc, alpha, compute, order)


def conditional(survival, replicas):
    counts = np.rint(survival*replicas).astype(int)
    if not np.allclose(counts, replicas*survival, rtol=0., atol=1.e-9):
        raise ValueError('survival is not a fraction of the stated replicas')
    return e.harmonic(counts, replicas)


def extract(folder, proc, lib, order):
    root = Path(folder)
    info, grid, data = c.extract(root, proc)
    use = grid >= 3.
    logs = grid[use]
    with np.load(root/'data'/(proc+'_probe.npz')) as z:
        keep = np.abs(z['idin'][:, 0]) <= 3 if proc == 'dy' else z['idin'][:, 0] == 21
        q = np.sqrt(z['shat'][keep])
        y = z['yx'][keep]
        x = q[:, None]*np.exp(y[:, None]*[1., -1.])/(1000.*info['factor'])
        ids = z['idin'][keep]
        start = np.minimum(z['scalup'][keep], z['dscal_min'][keep])
        if (len(x) != len(data) or np.any(start <= q*np.exp(-logs[0])) or
                np.any(z['q0'][keep] >= q*np.exp(-logs[-1]))):
            raise ValueError('truncated radiation window')
    compute = e.ratios(lib)
    ok = np.isfinite(compute(ids.ravel(), x.ravel(), np.array([.99999]))).reshape(len(x),-1).all(1)
    if np.mean(ok) < .99:
        raise ValueError('unexpected loss of Born rows in PDF evaluation')
    inp = data[ok][:, :, use]
    py = conditional(inp[:, 2], info['replicas'])
    alpha = .118*2.**-info['level']
    eps = 5.*10.**-info['ctiny']
    if info['isr_cover']:
        # For z >= x and t > q0 the angular veto is kinematically
        # unreachable. Test this prediction against the actual lists.
        loss = np.zeros((ok.sum(), 2, len(logs)))
        eps = 'adaptive'
    else:
        loss = forecast(logs, x[ok], ids[ok], proc, alpha, compute, order, eps)
    full = np.stack([inp[:, 0], py, loss[:, 0], loss[:, 1]], axis=1)
    if not np.isfinite(full).all():
        raise ValueError('invalid test row')
    scale = alpha/np.pi*(6. if proc == 'higgs' else 8./3.)
    controls = dict(info, zero_pdf=int((~ok).sum()), eps=eps, scale=scale,
                    quadrature=order, pdf=c.sha(lib))
    return controls, logs, full


def export(out, plans, lib, order):
    inputs, moments = [], []
    for label, proc, folder in plans:
        meta, logs, full = extract(folder, proc, lib, order)
        inputs.append(dict(run=label, **meta))
        raw = full.reshape(len(full), -1)
        mean = raw.mean(axis=0)
        cov = np.cov(raw.T)/len(raw)
        for i, value in enumerate(mean):
            moments.append(dict(run=label, source=NAMES[i//len(logs)], L=logs[i%len(logs)],
                                mean=value, cov=' '.join(f'{v:.17g}' for v in cov[i])))
    c.write(out/'first_angle_inputs.csv', inputs)
    c.write(out/'first_angle_moments.csv', moments)


def tests(logs, mean, cov, scale):
    n = len(logs)
    if (len(mean) != 4*n or cov.shape != (4*n, 4*n) or not np.isfinite(mean).all()
            or not np.isfinite(cov).all() or not np.allclose(cov.T, cov, atol=1.e-15, rtol=1.e-12)):
        raise ValueError('bad angular moments')
    mg, py, diag, other = np.eye(4*n).reshape(4, n, 4*n)
    gap = py-mg
    pred = diag+other
    residual = gap-pred
    forecast = pred @ mean
    for lo, hi in WINDOWS:
        if hi > logs[-1]:
            continue
        mask = (logs >= lo) & (logs <= hi)
        for key, projector in (('MG', mg), ('PY', py), ('gap', gap), ('corrected', residual)):
            m = projector[mask]
            v = m @ cov @ m.T
            coef = e.fitrow(logs[mask], m @ mean, forecast[mask], v, scale)
            # The test of a constant plus a single log uses a fixed zero
            # coefficient of L^2. The alternate adds the angular prediction.
            null = e.fitrow(logs[mask], m @ mean, 0.*forecast[mask], v, scale)
            yield dict(low=lo, high=hi, source=key, coef=coef['coef'], se=coef['se'],
                       prediction=coef['expected'], null_chi2=null['finite_chi2'],
                       ndof=null['ndof'], casimir_chi2=coef['ll_chi2'])


def increments(logs, mean, cov):
    n = len(logs)
    mg, py, diag, other = np.eye(4*n).reshape(4, n, 4*n)
    gap, forecast = py-mg, diag+other
    for i, step in enumerate(np.diff(logs)):
        row = dict(left=logs[i], right=logs[i+1])
        for label, mat in (('gap', gap), ('forecast', forecast), ('diag', diag),
                           ('other', other), ('residual', gap-forecast)):
            v = (mat[i+1]-mat[i])/step
            row[label] = v @ mean
            row[label+'_se'] = np.sqrt(max(0., v @ cov @ v))
        yield row


def review(out):
    inputs = c.table(out/'first_angle_inputs.csv')
    rec = c.table(out/'first_angle_moments.csv')
    if len({i['run'] for i in inputs}) != len(inputs):
        raise ValueError('duplicate angular run')
    fits, diff = [], []
    for meta in inputs:
        key = meta['run']
        rows = [r for r in rec if r['run'] == key]
        logs = np.array([float(r['L']) for r in rows if r['source'] == 'intensity'])
        if (len(logs) < 10 or not np.array_equal(logs, c.LOGS[4:4+len(logs)])
                or [(r['source'],float(r['L'])) for r in rows] !=
                   [(s,x) for s in NAMES for x in logs]):
            raise ValueError('wrong angle moment layout')
        mean = np.array([float(r['mean']) for r in rows])
        cov = np.array([np.fromstring(r['cov'], sep=' ') for r in rows])
        for r in tests(logs, mean, cov, float(meta['scale'])):
            fits.append(dict(run=key, **r))
            if r['source'] in ('gap','corrected') and r['low'] == 5.:
                print(key, r['source'], *(f"{k} {r[k]:.6f}" for k in
                                         ('coef','se','prediction','null_chi2')), flush=True)
        diff += [dict(run=key, **r) for r in increments(logs, mean, cov)]
    c.write(out/'first_angle_fit.csv', fits)
    c.write(out/'first_angle_slopes.csv', diff)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--run', action='append', nargs=3, metavar=('NAME', 'PROC', 'DIR'))
    parser.add_argument('--lib', type=Path)
    parser.add_argument('--order', type=int, default=6)
    opt = parser.parse_args()
    opt.dest.mkdir(parents=True, exist_ok=True)
    if opt.run:
        if not opt.lib or opt.order < 2:
            parser.error('supply the edge PDF library and quadrature order >= 2')
        export(opt.dest, opt.run, opt.lib, opt.order)
    review(opt.dest)
