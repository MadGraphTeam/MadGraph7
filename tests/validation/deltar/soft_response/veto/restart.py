#!/usr/bin/env python3
"""Replace a vetoed shower by *one* independent draw for the same S event.

The scalar rate is fixed using the integrated hard H increment and first
candidate mass only. It never sees a measured jet, recoil, or analysis cut.
The independent unweighted test uses the fitted constant without refitting.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
from analyse import load_table, moments, write
from analyse_guarded import get_run
from analyse_histories import conditional_shift
from analyse_sources import compare, observables
from analyse_veto import CUTOFF, LEDGER, VARIABLES, equal_untouched, first_probability, hist, ledger, shower
from paired_analysis import VIEWS, se, weights
from pilot import pilot
from replicas import ratios

EXTRA = 'rule mix u1 discard local_fsr global_fsr repeat parton_tries first_pt'.split()
RESTART_SEED = {'025': 39812, '05': 39813}


def calibration(gain, capacity):
    """Bound the global coefficient and propagate the paired ratio error."""
    if capacity.mean() <= 0:
        raise ValueError('no positive S capacity')
    raw = gain.mean()/capacity.mean()
    if not 0. < raw < 1.:
        raise ValueError('the benchmark requires an interior mixture')
    return raw, (gain-raw*capacity)/capacity.mean()


def change(a, b, p1, p2):
    """Symmetrise two independent showers without using their measured bins."""
    # Conditional mean of (1-p1)*a+p1*b and (1-p2)*b+p2*a.
    avg = .5*(a+b)
    correction = .5*(p1-p2)[:, None]*(b-a)
    return avg, correction


def prepare(work, showers):
    case = pilot('anglepaired')
    original, info, group, bound, path = get_run(work, 'top', case, VARIABLES)
    if info['n'] != case.n or info['V']:
        raise ValueError('invalid proposal')
    scores = weights(work/'top_anglepaired', path, original)
    data1 = shower(showers/'plain', original, info, 22000+case.seed)
    data2 = shower(showers/'retry', original, info, 883432)
    # Read a passive record of the first candidate from the stochastic
    # run on stream one. Its probability is evaluated before any veto.
    log1, _ = ledger(showers/'draw05', data1, .05, False)
    log2, _ = ledger(showers/'retry', data2, 0., False)
    return data1, data2, info, group, bound, scores, log1, log2


def calibrate(inputs):
    a, _, info, _, _, scores, log1, log2 = inputs
    rows = []
    for key, c in CUTOFF.items():
        p1, p2 = (first_probability(log, c) for log in (log1, log2))
        p = .5*(p1+p2)
        for transfer in (False, True):
            v = scores[:, VIEWS.index((c, transfer))]
            h = (a['isorh'] == 2)
            gain = a['w']*(v-scores[:, 0])*h
            capacity = a['w']*v*p
            rate, influence = calibration(gain, capacity)
            masses = np.column_stack((gain, capacity, a['w']*v*p1, a['w']*v*p2))
            means, cov = moments(masses, info['dJ']/info['J'])
            rows.append(dict(c=c, transfer=int(transfer), rate=rate, rate_error=se(influence),
                             gain_pb=means[0], gain_err=np.sqrt(cov[0, 0]),
                             candidate_pb=means[1], candidate_err=np.sqrt(cov[1, 1]),
                             stream1_pb=means[2], stream2_pb=means[3],
                             stream_pull=(masses[:, 2]-masses[:, 3]).mean()/se(masses[:, 2]-masses[:, 3]),
                             fraction_restarted=np.dot(abs(v), p)*rate/abs(v).sum(),
                             max_probability=max(p1.max(), p2.max())*rate))
            yield key, c, transfer, v, rate, influence, p1, p2, rows[-1]


PROFILE = 'xi pt_evol aqcd soft_factor running_factor'.split()


def profile_factors(log):
    """Independent reconstruction from the trial kinematics and LHE alpha_s."""
    selected = log['gluon'] == 1
    if np.any(log['xi'][selected] <= 0.) or np.any(log['pt_evol'][selected] <= 0.):
        raise ValueError('missing gluon trial scales')
    xi = log['xi'][selected]
    t = np.minimum(1., 10.*xi)
    soft = np.ones(len(selected))
    soft[selected] = np.where(xi <= .01, 0., t*t/(t*t+(1.-t)**2))
    running = np.ones(len(selected))
    inverse = 1./.118 + 23./(6.*np.pi)*np.log(log['pt_evol'][selected]/91.1876)
    running[selected] = np.clip(log['aqcd'][selected]*inverse, 0., 1.)
    for x, label in ((soft, 'soft_factor'), (running, 'running_factor')):
        np.testing.assert_allclose(x, log[label], rtol=2.e-13, atol=2.e-15)
    return soft, running


def checks(prefix, d, c, policy, forced, rate=1., shaped=False):
    """Distinguish Pythia's parton-level retry from an ordinary rejected emission."""
    l = load_table(prefix.with_suffix('.veto.csv'), LEDGER+EXTRA+(PROFILE if shaped else []))
    for col in ('ievt', 'isorh'):
        np.testing.assert_array_equal(l[col], d[col])
    if not all(np.isfinite(x).all() for x in l.values()):
        raise ValueError('nonfinite first-branch record')
    probability = first_probability(l, c)*rate
    if shaped:
        soft, running = profile_factors(l)
        probability *= soft*running
    np.testing.assert_allclose(l['p'], probability, rtol=2.e-12, atol=2.e-15)
    discard = l['discard'] > 0
    v = l['veto_isr']+l['veto_fsr']
    s = l['isorh'] == 1
    once = int(policy == 2)
    need = (l['p'] > 0) & ((l['u1'] < l['p']) | forced)
    if (np.any(l['mix'] != rate) or np.any(l['rule'] != policy)
            or np.any(l['force'] != int(forced)) or np.any(discard != need)
            or np.any((v > 0) != discard) or np.any(l['repeat'] != once*discard)
            or np.any(l['parton_tries'] != 1+l['repeat']) or np.any(l['steps'] > 1)
            or np.any(l['steps'] != l['accepted']) or np.any(l['tries'][~s])
            or np.any(l['tries'] != l['steps']+v) or (once and v.max() > 1)):
        raise ValueError(f'bad shower or veto counting in {prefix}')
    z = l['sum_p'].sum()
    var = l['var_p'].sum()
    random = (v - int(forced)*discard).sum()
    row = dict(file=prefix.name, c=c, policy=policy, forced=int(forced), rate=rate,
               n=len(s), S=s.sum(), H=(~s).sum(), discarded=discard.sum(),
               multiple=(v > 1).sum(), restarted=l['repeat'].sum(),
               eligible=(l['p'] > 0).sum(), expected=z, random=random, variance=var,
               pull=(random-z)/np.sqrt(var) if var else 0.,
               local_fsr=l['local_fsr'].sum(), global_fsr=l['global_fsr'].sum(),
               local_after=l['local_fsr'][discard].sum(), global_after=l['global_fsr'][discard].sum(),
               no_branch=(s & (l['steps'] == 0)).sum())
    return l, row


def independent(work, checked, key, c, rate):
    case = pilot('joint'+key)
    ref, meta, group, bound, _ = get_run(work, 'top', case, VARIABLES)
    prefix = checked/('retry_joint'+key)
    data = shower(prefix, ref, meta, RESTART_SEED[key])
    record, counts = checks(prefix, data, c, 2, False, rate)
    if meta['V'] or meta['n'] != case.n or not np.array_equal(ref['w'], data['w']):
        raise ValueError('invalid independent sample')
    counts.update(negH=meta['negH'], negS=meta['negS'], signed_pb=data['w'].mean())
    return data, meta['dJ']/meta['J'], counts


def estimate(label, native, hard, unit, rate, influence, group, bound, rel):
    """Treat the normalization as an estimated ratio on the same events.

    With rate held fixed, 'pred' predicts the unweighted, independently
    generated run. For the fitted-policy shift propagate the uncertainty in
    rate, keeping the covariance with the two terms and the reference.
    """
    pred = hard + rate*unit
    full = pred + influence[:, None]*unit.mean(axis=0)
    shift = full-native
    central, cov = moments(full, rel)
    delta, dcov = moments(shift, rel)
    adjust, adjust_err = conditional_shift(shift, group, bound, rel)
    ratios_by_name = {
        name: ratios(native, values-native) for name, values in [
            ('hard', hard), ('full_restart', hard+unit),
            ('fixed', pred), ('fitted', full)]}
    for i, low in enumerate(label['edges']):
        row = dict(c=label['c'], transfer=label['transfer'], observable=label['name'],
                   edge=low, native_pb=native[:, i].mean(), pred_pb=central[i],
                   pred_err=np.sqrt(cov[i, i]), change_pb=delta[i],
                   change_err=np.sqrt(dcov[i, i]), clip_pb=adjust[i], clip_err=adjust_err[i])
        for k, (value, error) in ratios_by_name.items():
            row[k+'_pct'], row[k+'_err'] = value[i], error[i]
        yield row


def run(work, showers, checked, out, only_fit=False, predict_only=False):
    inputs = prepare(work, showers)
    _, _, info, group, bound, scores, _, _ = inputs
    rel = info['dJ']/info['J']
    params = list(calibrate(inputs))
    out.mkdir(exist_ok=True, parents=True)
    write(out/'restart_rates.csv', [row[-1] for row in params])
    if only_fit:
        return
    bins, tests, audit = [], [], []
    for key, c, transfer, v, rate, influence, p1, p2, _ in params:
        label = dict(c=c, transfer=int(transfer))
        if transfer and not predict_only:
            direct, direct_rel, counts = independent(work, checked, key, c, rate)
            audit.append(counts)
        for name, edges in {**observables('top'), 'central': [0, 1]}.items():
            x, y = [hist(d, name, edges) for d in inputs[:2]]
            ordinary, unit = change(x, y, p1, p2)
            native, hard = ordinary*scores[:, :1], ordinary*v[:, None]
            change1 = unit*v[:, None]
            np.testing.assert_allclose(change1.sum(axis=1), 0., atol=1.e-12)
            if transfer and not predict_only:
                obs = hist(direct, name, edges)
                # Both the prediction and the direct run use this measured
                # value of rate. Its fit uncertainty cancels from the residual.
                pred = hard + rate*change1
                tests.append(dict(**label, observable=name,
                                  **compare(moments(obs, direct_rel), moments(pred, rel))))
            arrays = (native, hard, change1)
            nuisance = (rate, influence, group, bound, rel)
            bins.extend(estimate(dict(**label, name=name, edges=edges), *arrays, *nuisance))
            if name in ('tt_pt', 'j1_pt', 'j2_pt'):
                sums = (np.cumsum(a, axis=1)[:, :-1] for a in arrays)
                bins.extend(estimate(dict(**label, name=name+'_below', edges=edges[1:]),
                                     *sums, *nuisance))
    write(out/'restart_bins.csv', bins)
    if tests:
        write(out/'restart_checks.csv', tests)
        write(out/'restart_counters.csv', audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('showers', type=Path)
    parser.add_argument('checked', type=Path)
    parser.add_argument('out', type=Path)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument('--only-fit', action='store_true')
    stage.add_argument('--predict-only', action='store_true')
    a = parser.parse_args()
    run(a.work, a.showers, a.checked, a.out, a.only_fit, a.predict_only)
