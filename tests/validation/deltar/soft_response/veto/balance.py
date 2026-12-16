#!/usr/bin/env python3
"""Separate the angular change from the transfer in the single-retry test.

Only integrated H increments and first-candidate totals determine the
coefficients. All recoil and jet measurements are made afterwards.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
from analyse import moments, write
from analyse_guarded import get_run
from analyse_sources import compare, observables
from analyse_veto import (CUTOFF, LEDGER, VARIABLES, equal_untouched,
                          first_probability, hist, shower)
from paired_analysis import VIEWS, se
from pilot import pilot
from replicas import ratios
from restart import (RESTART_SEED, change, checks, prepare, profile_factors)


SEEDS = {**{'joint'+k: v for k, v in RESTART_SEED.items()},
         'angle025': 39814, 'angle05': 39815}


def fit(gain, capacity):
    if capacity.mean() <= 0.:
        raise ValueError('nonpositive signed capacity')
    raw = gain.mean()/capacity.mean()
    influence = (gain-raw*capacity)/capacity.mean()
    if raw <= 0.:
        raise ValueError('expected an increase of H')
    # Stay inside the original bounded probability, including away from
    # the calibration sample. Never use a derivative across the boundary.
    return min(raw, 1.), raw, influence


def prepare_shaped(work, showers, checked):
    inputs = prepare(work, showers)
    logs = []
    for i, name in enumerate(('passive_a', 'passive_b')):
        prefix = checked/name
        # The two passive shaped runs print extra columns but must use
        # the same events as the original unmodified showers.
        reference = inputs[i]
        data = shower(prefix, reference, inputs[2], (27888, 883432)[i])
        equal_untouched(data, reference, slice(None))
        log, _ = checks(prefix, data, 0., 2, False, shaped=True)
        for label in LEDGER[:8]:
            np.testing.assert_array_equal(log[label], inputs[6+i][label])
        logs.append(log)
    np.testing.assert_array_equal(logs[0]['aqcd'], logs[1]['aqcd'])
    return inputs, logs


def models(inputs, logs):
    a, b, info, _, _, scores, _, _ = inputs
    h = a['isorh'] == 2
    factors = [profile_factors(log) for log in logs]
    for key, c in CUTOFF.items():
        p = [first_probability(log, c) for log in logs]
        for transfer in (False, True):
            score = scores[:, VIEWS.index((c, transfer))]
            reference = scores[:, VIEWS.index((0., transfer))]
            w = a['w']*score
            raw = .5*(p[0]+p[1])
            soft = .5*sum(v*g for v, (g, _) in zip(p, factors))
            shaped = [v*g*coupling for v, (g, coupling) in zip(p, factors)]
            both = .5*(shaped[0]+shaped[1])
            # The full increment also compensates the change made by Δr.
            same = a['w']*h*(score-reference)
            own = a['w']*h*(reference-scores[:, 0])
            masses = np.column_stack([same, own, w*raw, w*soft, w*both])
            mean, cov = moments(masses, info['dJ']/info['J'])
            rates = dict(c=c, transfer=int(transfer))
            for j, name in enumerate(('angle', 'transfer_gain', 'raw', 'soft', 'both')):
                rates[name+'_pb'] = mean[j]
                rates[name+'_error'] = np.sqrt(cov[j, j])
            for name, target, probs in [('same_raw', same, p), ('same', same, shaped),
                                        ('combined', same+own, shaped)]:
                if not transfer and name == 'combined':
                    continue
                capacity = w*.5*(probs[0]+probs[1])
                r, raw_r, deriv = fit(target, capacity)
                label = dict(c=c, transfer=int(transfer), balance=name)
                result = dict(**rates, balance=name, unconstrained=raw_r, rate=r,
                              rate_se=se(deriv), at_bound=int(raw_r >= 1.),
                              max_p=r*max(q.max() for q in probs),
                              restart_fraction=r*np.mean(abs(capacity))/np.mean(abs(w)))
                yield key, label, score, reference, probs, r, deriv, result


def measure(label, edges, x, y, probs, score, baseline, same, rate, influence, at_bound):
    avg, correction = change(x, y, *probs)
    base, control = avg*baseline[:, None], avg*same[:, None]
    hard = avg*score[:, None]
    unit = correction*score[:, None]
    np.testing.assert_allclose(unit.sum(axis=1), 0., atol=1.e-12)
    pred = hard+rate*unit
    # Always supply conditional errors for the fixed, bounded rate.
    # For interior rates include the calibration covariance as well.
    shifts = {'total': (base, pred), 'versus_same': (control, pred),
              'hard_versus_same': (control, hard), 'retry_only': (hard, pred)}
    if not at_bound:
        full = pred+influence[:, None]*unit.mean(axis=0)
        shifts.update(total_fit=(base, full), versus_same_fit=(control, full))
    stats = {k: ratios(ref, obs-ref) for k, (ref, obs) in shifts.items()}
    rows = []
    for i, edge in enumerate(edges):
        row = dict(**label, edge=edge, reference_pb=base[:, i].mean(),
                   same_pb=control[:, i].mean(), prediction_pb=pred[:, i].mean())
        for col in ('total', 'versus_same', 'hard_versus_same', 'retry_only',
                    'total_fit', 'versus_same_fit'):
            if col in stats:
                values, errors = stats[col]
                row[col+'_pct'], row[col+'_err'] = values[i], errors[i]
            else:
                row[col+'_pct'], row[col+'_err'] = '', ''
        rows.append(row)
    return rows, pred, rate*unit


def direct_run(work, checked, case_name, c, rate, shape):
    case = pilot(case_name)
    ref, meta, _, _, _ = get_run(work, 'top', case, VARIABLES)
    if meta['n'] != 200000 or meta['V']:
        raise ValueError('expected 200k direct events and the virtual in S')
    prefix = checked/('ref_'+case_name)
    native = shower(prefix, ref, meta, SEEDS[case_name])
    passive, _ = checks(prefix, native, 0., 2, False, shaped=True)
    prefix = checked/(('shape_' if shape else 'retry_')+case_name)
    result = shower(prefix, ref, meta, SEEDS[case_name])
    log, count = checks(prefix, result, c, 2, False, rate, shaped=shape)
    for k in LEDGER[:8]+['u1', 'first_pt']:
        np.testing.assert_array_equal(log[k], passive[k])
    if shape:
        for k in ('xi', 'pt_evol', 'aqcd'):
            np.testing.assert_array_equal(log[k], passive[k])
    equal_untouched(native, result, log['discard'] == 0)
    count.update(negH=meta['negH'], negS=meta['negS'], signed_pb=result['w'].mean())
    return native, result, meta['dJ']/meta['J'], count


def audit(rows, label, direct, name, edges, reference, delta, rel):
    plain, data, dr, _ = direct
    y = hist(data, name, edges)
    change_d = y-hist(plain, name, edges)
    for kind, actual, estimated in [('full', y, reference), ('retry_only', change_d, delta)]:
        # Both runs use exactly the same *frozen* coefficient r.
        result = compare(moments(actual, dr), moments(estimated, rel))
        rows.append(dict(**label, variable=name, test=kind, **result))


def run(work, showers, checked, out, fit_only=False, predict_only=False):
    inputs, logs = prepare_shaped(work, showers, checked)
    a, b, info, _, _, scores, _, _ = inputs
    params = list(models(inputs, logs))
    out.mkdir(exist_ok=True, parents=True)
    write(out/'balance_rates.csv', [p[-1] for p in params])
    if fit_only:
        return
    rel = info['dJ']/info['J']
    plots, tests, counters = [], [], []
    for key, label, score, same, probs, rate, influence, result in params:
        independent = None
        if not predict_only and label['balance'] == 'same':
            case = ('joint' if label['transfer'] else 'angle')+key
            independent = direct_run(work, checked, case, label['c'], rate, True)
            counters.append(independent[-1])
        for name, edges in {**observables('top'), 'central': [0, 1]}.items():
            x, y = (hist(d, name, edges) for d in (a, b))
            rows, pred, delta = measure(dict(**label, variable=name), edges, x, y, probs,
                                       score, scores[:, 0], same, rate, influence, result['at_bound'])
            plots.extend(rows)
            if independent is not None:
                audit(tests, label, independent, name, edges, pred, delta, rel)
    if not predict_only:
        # Same-seed test of the original unshaped policy.
        for key, c in CUTOFF.items():
            v = scores[:, VIEWS.index((c, True))]
            p = [first_probability(log, c) for log in logs]
            gain = a['w']*(v-scores[:, 0])*(a['isorh'] == 2)
            rate = fit(gain, a['w']*v*.5*(p[0]+p[1]))[0]
            case = 'joint'+key
            independent = direct_run(work, checked, case, c, rate, False)
            counters.append(independent[-1])
            label = dict(c=c, transfer=1, balance='combined_raw')
            for name, edges in {**observables('top'), 'central': [0, 1]}.items():
                avg, unit = change(hist(a, name, edges), hist(b, name, edges), *p)
                pred = (avg+rate*unit)*v[:, None]
                audit(tests, label, independent, name, edges, pred, rate*unit*v[:, None], rel)
        write(out/'balance_counters.csv', counters)
        write(out/'balance_checks.csv', tests)
    write(out/'balance_bins.csv', plots)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('work', 'showers', 'checked', 'out'):
        parser.add_argument(arg, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument('--fit-only', action='store_true')
    g.add_argument('--predict-only', action='store_true')
    args = parser.parse_args()
    run(args.work, args.showers, args.checked, args.out, args.fit_only, args.predict_only)
