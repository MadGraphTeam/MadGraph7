#!/usr/bin/env python3
"""Finite ISR phase space in the weak, fixed-PDF colour-singlet control.

For a massless leg d²I/dL² = a/π z_max'(L) sum P(z_max) F(x/z_max)/F(x),
where F = x f. Integration constants drop out after projecting out 1 and L.
No shower normalisation, scale or shape is fitted in this prediction.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import curvature as c

WINDOWS = ((3., 7.5), (4., 7.5), (5., 9.5), (3., 6.5), (3., 9.5))


def endpoint(ell):
    s = np.exp(-ell)
    z = (np.sqrt(1.+s*s/4.)-s/2.)**2
    return z, 2.*z*(1.-z)/(1.+z)


def kernels(z, gluon):
    if gluon:
        return 6.*(1.-z+z*z)**2/(z*(1.-z)), (4./3.)*(1.+(1.-z)**2)/z
    return (4./3.)*(1.+z*z)/(1.-z), .5*(z*z+(1.-z)**2)


def ratios(lib):
    module = ct.CDLL(str(lib.resolve()))
    fn = module.edgePDF
    spec = np.ctypeslib.ndpointer
    real = spec(np.float64, flags='C_CONTIGUOUS')
    fn.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, spec(np.int32, flags='C_CONTIGUOUS'),
                   real, real, real]
    fn.restype = ct.c_int
    path = Path(os.environ['PYTHIA8DATA']).parent/'pdfdata'

    def run(idin, x, z):
        if idin.shape != x.shape or idin.ndim != 1 or z.ndim != 1:
            raise ValueError('one incoming leg and one list of z values required')
        result = np.empty((len(x), len(z), 2))
        ok = fn(os.fsencode(str(path)+'/'), len(x), len(z),
                np.ascontiguousarray(idin, np.int32), np.ascontiguousarray(x, float),
                np.ascontiguousarray(z, float), result)
        if ok != 0:
            raise ValueError(f'PDF evaluation error {ok}')
        return result
    return run


def integrate(logs, density, order):
    """Integrate (L-u) density(u) by panel quadrature for every L in logs."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    if not np.all(np.diff(logs) > 0.):
        raise ValueError('non-increasing log grid')
    h = .5*np.diff(logs)
    ell = logs[:-1, None]+(nodes[None, :]+1.)*h[:, None]
    coeff = (h[:, None]*weights[None, :]).ravel()
    u = ell.ravel()
    matrix = coeff[:, None]*np.maximum(0., logs[None, :]-u[:, None])
    return density(u) @ matrix


def predict(logs, x, ids, proc, alpha, compute, order=6):
    """Return separate diagonal and off-diagonal terms for each Born row."""
    if x.shape != ids.shape or ids.shape[1] != 2:
        raise ValueError('wrong Born rows')

    def density(u):
        z, dz = endpoint(u)
        diag, off = kernels(z, proc == 'higgs')
        rates = compute(ids[:, 0], x[:, 0], z) + compute(ids[:, 1], x[:, 1], z)
        return alpha/np.pi*np.stack((dz*diag*rates[..., 0], dz*off*rates[..., 1]), axis=1)
    return integrate(logs, density, order)


def harmonic(ns, trials):
    """H_R - H_ns estimates the first R terms in -log p for ns survivors."""
    if (trials < 2 or not np.issubdtype(ns.dtype, np.integer)
            or np.any(ns < 0) or np.any(ns > trials)):
        raise ValueError('invalid survival count')
    h = np.r_[0., np.cumsum(1./np.arange(1, trials+1))]
    return h[-1]-h[ns]


def fitrow(x, avg, pred, cov, scale):
    """Use the same two free nuisance terms and the same weights in both fits."""
    use = c.fit(x, avg, cov, scale)
    expected = c.fit(x, pred, cov, scale)
    b = np.column_stack([np.ones(len(x)), x-x.mean()])
    chol = np.linalg.cholesky(cov)
    w = np.linalg.solve(chol, b)
    measured = np.linalg.solve(chol, avg-pred)
    null = np.linalg.solve(chol, avg-scale*x*x)
    def rss(y):
        d = y-w @ np.linalg.lstsq(w, y, rcond=None)[0]
        return d @ d
    return dict(coef=use['curvature'], se=use['se'], expected=expected['curvature'],
                pull=(use['curvature']-expected['curvature'])/use['se'],
                ll_chi2=rss(null), finite_chi2=rss(measured), ndof=len(x)-2)


def extract(root, proc, lib, order):
    tag = proc+'_probe'
    base = root/'data'/tag
    cfg = json.loads(base.with_suffix('.json').read_text())
    run = json.loads((root/('fixed_'+proc)/'record.json').read_text())
    c.validate_settings(root, proc, cfg, run)
    nrep = run['replicas']
    with np.load(base.with_suffix('.npz')) as z:
        mask = np.abs(z['idin'][:, 0]) <= 3 if proc == 'dy' else np.ones(len(z['ids']), bool)
        incoming = z['idin'][mask]
        q = np.sqrt(z['shat'][mask])
        y = z['yx'][mask]
        x = q[:, None]*np.exp(np.column_stack((y, -y)))/(1000.*cfg['factor'])
        floor = z['q0'][mask]
        start = np.minimum(z['dscal_min'][mask], z['scalup'][mask])
        if (len(mask) != cfg['n'] or np.any((x <= 0.) | (x >= 1.))
                or np.any(start <= q*np.exp(-3.)) or np.any(floor > 1.00001)):
            raise ValueError('outside fully active radiation interval')
    # The exploratory extension below 10 GeV is restricted to light DY.
    # On the gluon sample the q->g contributions may encounter heavy thresholds.
    logs = np.arange(3., 9.51 if proc == 'dy' else 7.51, .5)
    cuts = q[:, None]*np.exp(-logs)
    if np.any(cuts <= floor[:, None]) or (proc == 'higgs' and np.min(cuts) < 10.):
        raise ValueError('a threshold is outside the selected window')
    t, _, forced, digest, kind = c.read_trials(root/'work'/tag/'py', 'ref', len(mask),
                                              run['seed'], nrep, with_kind=True)
    if np.any(forced[mask]) or np.any(kind[mask] == 2):
        raise ValueError('unexpected first emission')
    t = t[mask]
    k = np.column_stack([(t <= col[:, None]).sum(axis=1) for col in cuts.T])
    alpha = .118*2.**-cfg['level']
    calc = ratios(lib)
    denom = calc(incoming.ravel(), x.ravel(), np.array([.99999])).reshape(len(x), -1)
    good = np.isfinite(denom).all(axis=1)
    if not good.any() or np.any((~good).mean() > .01):
        raise ValueError("unexpected loss of Born rows in PDF ratio")
    logp = harmonic(k[good], nrep)
    prediction = predict(logs, x[good], incoming[good], proc, alpha, calc, order)
    if not np.all(np.isfinite(prediction)):
        raise ValueError("invalid PDF ratio survived denominator check")
    scale = alpha/np.pi*(6. if proc == 'higgs' else 8./3.)
    V = np.stack([logp, k[good]/nrep, prediction[:, 0], prediction[:, 1]], axis=1)
    meta = dict(proc=proc, born=c.sha(base.with_suffix('.npz')), source=run['source'],
                level=cfg['level'], n=int(good.sum()), zero_pdf=int((~good).sum()), seed=run['seed'], nrep=nrep,
                Qmin=min(q), tmin=cuts.min(), start_min=min(start/q), fewest=int(k.min()),
                pdf=c.sha(lib), quadrature=order, trials=digest, scale=scale)
    return meta, logs, V


def contrasts(vals, cov):
    """Delta-method errors for same-t and same-Born differences."""
    n = vals.size//4
    if (len(vals) != 4*n or cov.shape != (4*n, 4*n) or not np.isfinite(vals).all()
            or not np.isfinite(cov).all() or not np.allclose(cov.T, cov, atol=1.e-15, rtol=1.e-12)):
        raise ValueError('invalid moments')
    cond, surv, diag, off = vals.reshape(4, n)
    if np.any(surv <= 0) or np.any(surv > 1.):
        raise ValueError('zero or invalid survival')
    basis = np.eye(4*n).reshape(4, n, 4*n)
    cond_j, surv_j, diag_j, off_j = basis
    marg_j = -surv_j/surv[:, None]
    for label, measured, prediction, derivative in (
            ('conditional', cond, diag+off, cond_j-diag_j-off_j),
            ('marginal', -np.log(surv), diag+off, marg_j-diag_j-off_j),
            ('averaging', cond+np.log(surv), np.zeros(n), cond_j-marg_j)):
        yield label, measured, prediction, derivative @ cov @ derivative.T


def pool(first, second):
    """Pair the independent shower streams *before* taking a logarithm."""
    a, grid, arows = first
    b, grid2, brows = second
    if (not np.array_equal(grid, grid2) or not np.array_equal(arows[:, 2:], brows[:, 2:])
            or any(a[k] != b[k] for k in ('proc', 'level', 'born', 'source', 'n', 'pdf'))
            or not set(range(a['seed'], a['seed']+a['nrep'])).isdisjoint(
                range(b['seed'], b['seed']+b['nrep']))):
        raise ValueError('different inputs or overlapping shower seeds')
    m, n = a['nrep'], b['nrep']
    count = np.rint(arows[:, 1]*m + brows[:, 1]*n).astype(int)
    rows = arows.copy()
    rows[:, 0] = harmonic(count,m+n)
    rows[:, 1] = count/(m+n)
    both = dict(a, seed=f"{a['seed']}+{b['seed']}", nrep=m+n, fewest=count.min(),
                trials=a['trials']+'+'+b['trials'])
    return both, grid, rows


def ensembles(plans, repeats, library, order):
    remaining = dict(repeats)
    if len(remaining) != len(repeats):
        raise ValueError('duplicate replication')
    for key, proc, directory in plans:
        original = extract(Path(directory), proc, library, order)
        yield key, original
        if key in remaining:
            replicate = extract(Path(remaining.pop(key)), proc, library, order)
            yield key+'_new', replicate
            yield key+'_both', pool(original, replicate)
            a, grid, first = original
            b, _, again = replicate
            # A direct test of identical no-emission curves. Common
            # Born fluctuations cancel in the per-row difference.
            x = first[:, 1]-again[:, 1]
            v = np.cov(x.T)/len(x)
            print(key, 'paired survival chi2', x.mean(0) @ np.linalg.solve(v, x.mean(0)),
                  'ndof', len(grid))
    if remaining:
        raise ValueError('replication without a primary run')


def export(out, plans, library, order, repeats=()):
    tables, samples = [], []
    for key, (meta, logs, obs) in ensembles(plans, repeats, library, order):
        tables.append(dict(run=key, **meta))
        raw = obs.reshape(len(obs), -1)
        ave, cov = raw.mean(axis=0), np.cov(raw.T)/len(raw)
        for j, value in enumerate(ave):
            samples.append(dict(run=key, source=('log','survival','diagonal','other')[j//len(logs)],
                                L=logs[j%len(logs)], value=value,
                                cov=' '.join(f'{a:.17g}' for a in cov[j])))
    c.write(out/'first_edge_inputs.csv', tables)
    c.write(out/'first_edge_moments.csv', samples)


def review(out):
    tables = c.table(out/'first_edge_inputs.csv')
    samples = c.table(out/'first_edge_moments.csv')
    output = []
    for meta in tables:
        key = meta['run']
        rows = [r for r in samples if r['run'] == key]
        grid = np.array([float(r['L']) for r in rows if r['source'] == 'log'])
        if (not len(grid) or [(r['source'],float(r['L'])) for r in rows] !=
                [(name,x) for name in ('log','survival','diagonal','other') for x in grid]):
            raise ValueError('wrong moment layout')
        mean = np.array([float(r['value']) for r in rows])
        cov = np.array([np.fromstring(r['cov'], sep=' ') for r in rows])
        scale = float(meta['scale'])
        for label, value, prediction, var in contrasts(mean, cov):
            for lo, hi in WINDOWS:
                if hi > grid[-1]:
                    continue
                mask = (grid >= lo) & (grid <= hi)
                result = fitrow(grid[mask], value[mask], prediction[mask], var[np.ix_(mask, mask)],
                                scale)
                if label == 'averaging':
                    result['ll_chi2'] = ''
                if label == 'conditional' and (lo,hi) in (WINDOWS[0], WINDOWS[2]):
                    print(f'{key} {lo}-{hi}', *(f'{k} {v:.5g}' for k,v in result.items()))
                output.append(dict(run=key, source=label, low=lo, high=hi, **result))
    c.write(out/'first_edge_fits.csv', output)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dest', type=Path)
    ap.add_argument('--run', action='append', nargs=3, metavar=('NAME', 'PROC', 'DIR'))
    ap.add_argument('--replicate', action='append', nargs=2, metavar=('NAME','DIR'), default=[])
    ap.add_argument('--lib', type=Path)
    ap.add_argument('--order', type=int, default=6)
    opt = ap.parse_args()
    opt.dest.mkdir(parents=True, exist_ok=True)
    if opt.run:
        if not opt.lib or opt.order < 2:
            ap.error('supply the edge PDF library and quadrature order >= 2')
        export(opt.dest, opt.run, opt.lib, opt.order, opt.replicate)
    review(opt.dest)
