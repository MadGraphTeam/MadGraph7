#!/usr/bin/env python3
"""Check the joint weak-coupling scan. Every level has independent shifted grids and events."""
import argparse
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyse import sample, write
from analyse_histories import audit
from analyse_sources import check_run, marks
from analyse_paired import transfer_drop
from joint_scan.generate import case_for


def ratio(values, denom):
    """Paired influence function of a ratio of sample means."""
    value = values.mean()/denom.mean()
    influence = (values-value*denom)/denom.mean()
    return value, influence.std(ddof=1)/np.sqrt(len(influence))


def thresholds(data, lam, fixed_only=False):
    # A global recoil veto. The 1/2 factor keeps the smallest threshold
    # above 3 GeV for stable tops, including the weakest coupling.
    m, pt, j1 = (data[k] for k in ('tt_m', 'tt_pt', 'j1_pt'))
    if (not np.isfinite([m, pt]).all() or np.any(pt < 0) or np.any(m < 340.)):
        raise ValueError('bad top pair')
    yield 'pt30', pt >= 30., 30.
    yield 'pt100', pt >= 100., 100.
    yield 'jet30', j1 >= 30., 30.
    if fixed_only:
        return
    cut = .5*m*np.exp(-.5/np.sqrt(lam))
    if cut.min() <= 3.:
        raise ValueError('moving recoil cut approaches the trial floor')
    yield 'moving', pt >= cut, cut


def measurements(d, keep, lam, correction, fixed_only=False):
    """Rate changes divided by the signed inclusive cross section of each sample.

    The veto shift equals minus the shift in the resolved complement since
    the transfer is inclusive-rate conserving. Also retain the unconstrained
    measurements, with correlated errors, as a null test. No event is dropped.
    """
    signs = np.sign(d['w'])
    unity = np.ones_like(signs)
    m = 1.-keep
    hard = np.asarray(d['isorh']) == 2
    if (not np.isin(d['isorh'], [1, 2]).all() or not np.isin(signs, [-1, 1]).all()
            or not np.isfinite([keep, correction]).all() or np.any((keep < 0) | (keep > 1))
            or np.any(correction <= 0)):
        raise ValueError('missing or invalid transfer inputs')
    moved_h = m*hard
    moved_s = m*(~hard)
    adjusted = signs*correction
    def contributors(y):
        # A spike can dominate the estimated variance even in a large file.
        # Counts are hard events, with all trial marks averaged in keep.
        size = abs(y)
        scale = size.sum()
        return dict(nonzero=np.count_nonzero(size), positive=np.count_nonzero(y > 0),
                    negative=np.count_nonzero(y < 0),
                    largest_abs_share=size.max()/scale if scale else '',
                    effective_abs=scale*scale/(size@size) if scale else '')
    for key, y, den in [('moved', m, unity), ('signed', -m*signs, signs),
                        ('moved_signed_norm', m, signs)]:
        raw, error = ratio(y, den)
        corrected, _ = ratio(y*correction, den*correction)
        yield dict(observable=key, rate=raw, error=error, estimated_clip_change=corrected-raw,
                   **contributors(y),
                   delta_over_lam2=raw/lam**2, error_over_lam2=error/lam**2,
                   threshold_min='', threshold_median='', threshold_max='', pass_fraction='',
                   direct='', direct_error='', h_part='', h_error='', s_part='', s_error='',
                   bound_share='', bound_share_error='', delta_over_sqrt_lam='', error_over_sqrt_lam='')
    for key, fail, cut in thresholds(d, lam, fixed_only):
        y = m*signs*fail
        raw, error = ratio(y, signs)
        direct, direct_error = ratio(-m*signs*(~fail), signs)
        corrected, _ = ratio(y*correction, adjusted)
        h_part, h_error = ratio(moved_h*signs*fail, signs)
        s_part, s_error = ratio(moved_s*signs*fail, signs)
        # sum |dH| + |dS| is twice the one-sided bound for acceptances.
        portion, se = ratio(y, .5*m)
        yield dict(observable=key, rate=raw, error=error, estimated_clip_change=corrected-raw,
                   **contributors(y),
                   delta_over_lam2=raw/lam**2 if key != 'moving' else '',
                   error_over_lam2=error/lam**2 if key != 'moving' else '',
                   threshold_min=np.min(cut), threshold_median=np.median(cut),
                   threshold_max=np.max(cut), pass_fraction=ratio(signs*(~fail), signs)[0],
                   direct=direct, direct_error=direct_error,
                   h_part=h_part, h_error=h_error, s_part=s_part, s_error=s_error,
                   bound_share=portion, bound_share_error=se,
                   delta_over_sqrt_lam=raw/np.sqrt(lam), error_over_sqrt_lam=error/np.sqrt(lam))


def event_couplings(lhe):
    with lhe.open() as events:
        for line in events:
            if line.strip() == '<event>':
                yield float(next(events).split()[5])


def check_couplings(base, directory, case, alpha, expected_n, trials):
    """Validate hard AQCDUP and both shower readbacks for a private export."""
    label = base.name
    summary = base.with_suffix('.summary.txt').read_text()
    expected = ['deltar_mode=1', 'deltar_damping=True', 'deltar_guard=True',
                f'deltar_trials={trials} ', 'deltar_profile=1', 'deltar_cap=0.0',
                'deltar_strength=1.0', f'seed = {case.seed+22000}\n']
    if any(key not in summary for key in expected):
        raise ValueError(f'{label}: inconsistent settings')
    for shower in ['SpaceShower', 'TimeShower']:
        for name, v in [('alphaSorder', 0.), ('alphaSvalue', alpha)]:
            val, = re.findall(rf'{shower}:{name} = (\S+)\s+ok', summary)
            if abs(float(val)-v) > 1.e-12:
                raise ValueError(f'{label}: output coupling mismatch')
    log = (directory/'alllogs_2.html').read_text()
    aux = np.array(re.findall(r'MG7_JOINT alpha =\s*(\S+)', log), dtype=float)
    if len(aux) == 0 or not np.allclose(aux, alpha, rtol=1.e-6, atol=0.):
        raise ValueError(f'{label}: auxiliary coupling mismatch')
    reject = [sum(map(int, re.findall(r'Total phase-space points rejected for [^:\n]+:\s+(\d+)',
                  (directory/f'alllogs_{step}.html').read_text()))) for step in range(3)]
    lhe = base.with_suffix('.lhe')
    hard = np.fromiter(event_couplings(lhe), dtype=float)
    if len(hard) != expected_n or not np.allclose(hard, alpha, rtol=1.e-6, atol=0.):
        raise ValueError(f'{label}: AQCDUP mismatch {hard.min()} .. {hard.max()}')
    return lhe, reject


def study(work, level, expected_n, trials, extension=False):
    case = case_for(level, expected_n, extension)
    lam = 2.**(-level)
    alpha = .118*lam
    label = 'top_'+case.name
    folder = work/label
    directory = folder/'Events'/case.name
    d, info = sample(work, 'top', case.name, ['tt_m', 'tt_pt', 'j1_pt'], directory=directory)
    nv, _ = check_run(directory, case, info['n'])
    if (info['n'] != expected_n or nv or info['failed'] or info['flagged']
            or info['trials'] <= 0 or info['trials'] % trials):
        raise ValueError(f'{label}: unexpected event count, virtual stream or failed run')
    lhe, reject = check_couplings(work/'observables'/label, directory, case, alpha, expected_n, trials)
    groups, r = audit(folder, lhe, info, nv)
    weights = r.copy()
    for g in np.unique(groups):
        ids = groups == g
        weights[ids] /= weights[ids].mean()
    keep, _ = marks(lhe, d)
    drop, err = transfer_drop(d['w'] < 0., keep)
    hn = (d['isorh'] == 2) & (d['w'] < 0)
    sp = (d['isorh'] == 1) & (d['w'] > 0)
    info.update(hn_touched=int(np.sum(hn & (keep < 1.))), sp=int(sp.sum()),
                sp_touched=int(np.sum(sp & (keep < 1.))),
                mean_hn_loss=(1-keep[hn]).mean() if hn.any() else '',
                mean_sp_loss=(1-keep[sp]).mean() if sp.any() else '',
                level=level, lam=lam, alpha=alpha, ntrials=trials, seed=case.seed,
                reduced_I=info['I']/lam**2, reduced_dI=info['dI']/lam**2,
                drop=drop, drop_error=err, n_moved=np.count_nonzero(keep < 1.),
                max_ratio=r.max(), mean_excess=r.mean()-1.,
                rejected0=reject[0], rejected1=reject[1], rejected2=reject[2])
    rows = [dict(level=level, lam=lam, alpha=alpha, **item)
            for item in measurements(d, keep, lam, weights, extension)]
    return info, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--levels', type=int, nargs='+')
    p.add_argument('--extension', action='store_true')
    p.add_argument('--events', type=int, default=100000)
    p.add_argument('--trials', type=int, default=8)
    a = p.parse_args()
    target = range(6, 9) if a.extension else range(7)
    if a.levels is None:
        a.levels = target
    if len(set(a.levels)) != len(a.levels):
        p.error('repeated coupling')
    samples, rows = [], []
    for level in sorted(a.levels):
        info, res = study(a.work, level, a.events, a.trials, a.extension)
        samples.append(info)
        rows.extend(res)
        print(level, info['I'], info['fraction'], info['drop'], info['n_moved'])
    a.out.mkdir(parents=True, exist_ok=True)
    prefix = 'fixed' if a.extension else 'joint'
    write(a.out/f'{prefix}_samples.csv', samples)
    write(a.out/f'{prefix}_response.csv', rows)
    if set(target) == set(a.levels):
        from joint_scan.fits import summarize
        write(a.out/f'{prefix}_fits.csv', list(summarize(samples, rows, list(target)[-3:])))


if __name__ == '__main__':
    main()
