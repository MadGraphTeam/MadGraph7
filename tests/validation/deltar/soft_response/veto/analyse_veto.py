#!/usr/bin/env python3
"""Compare the S first-emission veto to the same hard events without it.

Keep signed rates and all within-event correlations. The forced-veto file
needs both the ordinary shower and its first-candidate probability column.
It is a conditional estimator, never a sample to use on its own.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
from analyse import load_table, matrix, moments, write
from analyse_guarded import get_run
from analyse_histories import conditional_shift
from analyse_sources import compare, observables
from paired_analysis import VIEWS, weights
from pilot import pilot
from replicas import ratios

CUTOFF = {'025': .025, '05': .05}
FIELDS = ['ievt', 'isorh', 'status', 'w_lhe']
VARIABLES = list(observables('top')) + ['j1_y']
LEDGER = ('ievt isorh channel first gluon scale x rho p tries veto_isr veto_fsr '
          'accepted steps subsequent sum_p var_p force').split()


def shower(prefix, original, info, seed, names=VARIABLES):
    settings = prefix.with_suffix('.summary.txt').read_text().splitlines()
    expected = ['event_seeds = on', f'seed = {seed}', 'exit_status = 0',
                'lhe_fnv1a64 = ' + info['hash'], 'event_norm = average',
                'events_failed = 0', 'events_skipped_by_pythia = 0',
                'events_weight_sign_mismatch = 0', 'events_bad_observables = 0']
    if not all(item in settings for item in expected):
        raise ValueError(f'{prefix}: mismatched shower metadata')
    data = load_table(prefix.with_suffix('.csv'), FIELDS + names)
    for name in FIELDS:
        np.testing.assert_array_equal(data[name], original[name], err_msg=str(prefix))
    if data['status'].any():
        raise ValueError(f'{prefix}: incomplete shower')
    data['w'] = data['w_lhe']
    return data


def first_probability(log, c, alpha=0.):
    """Recompute the gate from the recorded candidate, including beam Casimirs."""
    p = np.zeros_like(log['x'])
    mask = (log['x'] > 0.) & (log['x'] < 1.) & (log['gluon'] == 1)
    x = log['x'][mask]
    colour = np.where(log['channel'][mask] == 21, 3., 4./3.)
    a = alpha or .118/(1.+.118*23./(6.*np.pi)*np.log(log['scale'][mask]/91.1876))
    if c:
        p[mask] = ((1.-np.clip(log['rho'][mask], 0., 1.))*x*x/(x*x+c*c)
                   * -np.expm1(-2.*colour*a/np.pi*np.log(x)**2))
    return p


def ledger(prefix, data, c, forced, alpha=0.):
    log = load_table(prefix.with_suffix('.veto.csv'), LEDGER)
    for name in ('ievt', 'isorh'):
        np.testing.assert_array_equal(log[name], data[name])
    if not all(np.all(np.isfinite(v)) for v in log.values()):
        raise ValueError(f'{prefix}: nonfinite ledger')
    s, first, p = log['isorh'] == 1, log['first'], log['p']
    veto = log['veto_isr'] + log['veto_fsr']
    if (np.any(log['force'] != int(forced)) or np.any(log['tries'][~s])
            or np.any((p < 0) | (p >= 1)) or np.any((first == 0) != (log['tries'] == 0))
            or np.any(log['accepted'] != log['steps']) or np.any(log['steps'] > 1)
            or np.any(log['tries'] != veto + log['steps'])
            or np.any((veto > 0) & (p == 0))
            or (forced and np.any((veto > 0) != (p > 0)))):
        raise ValueError(f'{prefix}: first-branch identity failed')
    np.testing.assert_allclose(p, first_probability(log, c, alpha), rtol=2.e-12, atol=2.e-15)
    # E[Nth veto - p_N | having reached trial N] = 0. Exclude forced decisions.
    random = veto - int(forced)*(p > 0)
    expectation, variance = log['sum_p'].sum(), log['var_p'].sum()
    pull = (random.sum()-expectation)/np.sqrt(variance) if variance else 0.
    out = dict(file=prefix.name, c=c, fixed_alpha=alpha, force=int(forced), n=len(p),
               nS=s.sum(), nH=(~s).sum(), no_trial=(s & (first == 0)).sum(),
               first_quark=((first > 0) & (log['gluon'] == 0)).sum(),
               first_gISR=((first == 1) & (log['gluon'] == 1)).sum(),
               first_gFSR=((first == 2) & (log['gluon'] == 1)).sum(),
               nonzero=(p > 0).sum(), sum_p1=p.sum(), max_p1=p.max(),
               rejected_events=(veto > 0).sum(), multiple=(veto > 1).sum(),
               isr_veto=log['veto_isr'].sum(), fsr_veto=log['veto_fsr'].sum(),
               attempts=log['tries'].sum(), random_rejected=random.sum(),
               random_expected=expectation, random_variance=variance, pull=pull,
               no_branch=(s & (log['accepted'] == 0)).sum())
    return log, out


def equal_untouched(data, other, mask):
    for key in data:
        np.testing.assert_array_equal(data[key][mask], other[key][mask], err_msg=key)


def check_pair(base, draw, split, ld, ls):
    """Reject changes outside the first decision's support.

    The two runs use the same auxiliary variates after trial one. A literal
    draw must therefore agree with exactly one of the two paths.
    """
    for key in LEDGER[:9]:
        np.testing.assert_array_equal(ld[key], ls[key], err_msg=key)
    rejected = (ld['veto_isr']+ld['veto_fsr']) > 0
    equal_untouched(draw, base, ~rejected)
    equal_untouched(draw, split, rejected)
    equal_untouched(split, base, ls['p'] == 0)


def mixed(base, split, p):
    if base.shape != split.shape or p.shape != (len(base),):
        raise ValueError('shape mismatch')
    if not np.all((0. <= p) & (p <= 1.)):
        raise ValueError('invalid mixing probabilities')
    return base + p[:, None]*(split-base)


def hist(d, var, edges):
    if var == 'central':
        # Central leading accepted jet above 30 GeV, not a rapidity gap.
        m = (d['j1_pt'] >= 30.) & (abs(d['j1_y']) < 1.)
        return d['w'][:, None]*np.column_stack((~m, m))
    return matrix(d, var, edges)


def add_bins(rows, label, edges, var, base, hard, final, random, rel, group, bound):
    """Shared hard event is the sampling unit, including the split paths."""
    mean, cov = moments(final, rel)
    delta, dcov = moments(final-base, rel)
    clip, cliperr = conditional_shift(final-base, group, bound, rel)
    estimates = {name: ratios(base, a) for name, a in [
        ('hard', hard-base), ('shower', final-hard), ('combined', final-base),
        ('draw', random-base), ('draw_minus_split', random-final)]}
    for i, edge in enumerate(edges):
        row = dict(**label, observable=var, edge=edge, reference_pb=base[:, i].mean(),
                   final_pb=mean[i], error_pb=np.sqrt(cov[i, i]), delta_pb=delta[i],
                   delta_error_pb=np.sqrt(dcov[i, i]), clip_change_pb=clip[i],
                   clip_error_pb=cliperr[i])
        for name, (value, error) in estimates.items():
            row[name+'_pct'], row[name+'_err'] = value[i], error[i]
        rows.append(row)


def compare_draw(draw, split):
    diff, cov = moments(draw-split, 0.)
    return compare((diff, cov), (np.zeros_like(diff), np.zeros_like(cov)))


def run(work, showers, out, paired_only=False):
    proposal = pilot('anglepaired')
    original, info, group, bound, path = get_run(work, 'top', proposal, VARIABLES)
    if info['n'] != proposal.n or info['V']:
        raise ValueError('invalid positive envelope')
    scores = weights(work/'top_anglepaired', path, original)
    seed = proposal.seed+22000
    base = shower(showers/'plain', original, info, seed)
    rel = info['dJ']/info['J']
    bins, checks, audit = [], [], []
    for key, c in CUTOFF.items():
        inputs = {}
        for name in ('draw', 'split'):
            prefix = showers/(name+key)
            data = shower(prefix, original, info, seed)
            log, row = ledger(prefix, data, c, name == 'split')
            audit.append(row)
            inputs[name] = data, log
        draw, ld = inputs['draw']
        split, ls = inputs['split']
        check_pair(base, draw, split, ld, ls)
        prob = ld['p']
        if not paired_only:
            case = pilot('joint'+key)
            gen, meta, _, _, _ = get_run(work, 'top', case, VARIABLES)
            prefix = showers/case.name
            direct = shower(prefix, gen, meta, {'025': 31237, '05': 31236}[key])
            _, row = ledger(prefix, direct, c, False)
            audit.append(row)
            direct_rel = meta['dJ']/meta['J']
        for var, edges in {**observables('top'), 'central': [0, 1]}.items():
            x, y, z = [hist(d, var, edges) for d in (base, draw, split)]
            candidate = mixed(x, z, prob)
            np.testing.assert_allclose(candidate.sum(axis=1), x.sum(axis=1), rtol=2.e-15)
            native = x*scores[:, :1]
            for transfer in (False, True):
                idx = VIEWS.index((c, transfer))
                wt = scores[:, idx:idx+1]
                hard, final, random = x*wt, candidate*wt, y*wt
                label = dict(c=c, transfer=int(transfer))
                checks.append(dict(**label, observable=var, test='draw_vs_split',
                                   **compare_draw(random, final)))
                if transfer and not paired_only:
                    obs = hist(direct, var, edges)
                    checks.append(dict(**label, observable=var, test='independent',
                                       **compare(moments(obs, direct_rel), moments(final, rel))))
                arrays = (native, hard, final, random)
                add_bins(bins, label, edges, var, *arrays, rel, group, bound)
                if var in ('tt_pt', 'j1_pt', 'j2_pt'):
                    sums = (np.cumsum(a, axis=1)[:, :-1] for a in arrays)
                    add_bins(bins, label, edges[1:], var+'_below', *sums, rel, group, bound)
    out.mkdir(exist_ok=True, parents=True)
    write(out/'veto_bins.csv', bins)
    write(out/'veto_checks.csv', checks)
    write(out/'veto_counters.csv', audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('showers', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--paired-only', action='store_true')
    args = parser.parse_args()
    run(args.work, args.showers, args.out, args.paired_only)
