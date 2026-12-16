"""Predetermined fixed-coupling checks for a stable top Born of order two."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2


def linear(x, y, se):
    """Independent-normal estimate of B + C x with known errors."""
    x, y, se = map(np.asarray, (x, y, se))
    if not np.isfinite([x, y, se]).all() or np.any(se <= 0) or len(np.unique(x)) < 2:
        raise ValueError('invalid integration errors or repeated abscissas')
    a = np.column_stack([np.ones_like(x), x])/se[:, None]
    cov = np.linalg.inv(a.T @ a)
    beta = cov @ a.T @ (y/se)
    return (*beta, *np.sqrt(cov.diagonal()), float(np.sum((a@beta-y/se)**2)))


def power(x, y, se):
    """Fit A λ^p to original signed measurements, profiling out signed A."""
    x, y, se = map(np.asarray, (x, y, se))
    if (not np.isfinite([x, y, se]).all() or np.any(se <= 0) or
            np.any(x <= 0) or len(np.unique(x)) < 3):
        raise ValueError('invalid power observations')
    z = np.log(x/x.max())
    def residual(p):
        f = np.exp(p*z)/se
        pred = (f@(y/se))/(f@f)*f
        return float(np.sum((y/se-pred)**2))
    # A sign crossing can give more than one minimum. Search both signs.
    grid = np.linspace(-10, 10, 401)
    k = np.argmin([residual(x) for x in grid])
    fit = minimize_scalar(residual, bounds=(grid[max(0, k-1)], grid[min(len(grid)-1, k+1)]),
                          method='bounded')
    if not fit.success:
        raise ValueError('power fit failed')
    def crossing(p):
        return residual(p)-fit.fun-1
    def limit(side):
        grid = np.linspace(fit.x, side, 301)
        for j, end in enumerate(grid[1:]):
            if crossing(end) >= 0:
                return brentq(crossing, grid[j], end)
        return ''
    return dict(slope=fit.x, lower=limit(-10), upper=limit(10),
                slope_chi2=fit.fun, signs_differ=int(np.min(y) <= 0 <= np.max(y)),
                fixed_chi2=residual(2), linear_chi2=residual(1))


def summarize(samples, rows, window=(4, 5, 6)):
    """See criteria.md for the fixed weak window and the diagnostic thresholds."""
    x, y, se = (np.array([s[key] for s in samples]) for key in ('lam', 'reduced_I', 'reduced_dI'))
    b, c, db, dc, chi = linear(x, y, se)
    n = len(x)
    yield dict(observable='I_over_lam2', n=n, born=b, born_error=db, nlo=c, nlo_error=dc,
               fixed_chi2=chi, fixed_ndf=n-2, fixed_p=chi2.sf(chi,n-2), linear_chi2='',
               slope='', lower='', upper='', slope_chi2='', slope_ndf='', signs_differ='', compatible='')
    for key in ['pt30', 'jet30', 'pt100', 'moved', 'drop']:
        use = samples if key == 'drop' else [r for r in rows if r['observable'] == key]
        use = sorted([r for r in use if r['level'] in window], key=lambda r: r['level'])
        if [r['level'] for r in use] != list(window):
            raise ValueError('missing a weak point')
        result = power(*[np.array([r[k] for r in use]) for k in
                         (('lam', 'drop', 'drop_error') if key == 'drop' else ('lam', 'rate', 'error'))])
        prob = chi2.sf(result['fixed_chi2'], 2)
        valid = (not result['signs_differ'] and result['lower'] != '' and result['upper'] != ''
                 and result['slope'] >= 1.7 and prob >= .05)
        yield dict(observable=key, n=3, born='', born_error='', nlo='', nlo_error='',
                   fixed_ndf=2, fixed_p=prob, slope_ndf=1, compatible=int(valid), **result)
