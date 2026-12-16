#!/usr/bin/env python3
"""Test the bounded estimator against independently generated physical samples."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from analyse import matrix, moments, write
from analyse_guarded import get_run
from analyse_histories import conditional_shift
from analyse_sources import compare, observables
from analyse_start import independent_ratio
from analyse_pilot import check_module
from paired_analysis import VIEWS, fraction, se, weights
from pilot import PROFILES, pilot
from sources import confirmation_cases


def predict(data, info, strata, excess, score=1.):
    """Keep the proposal normalization and the true variance of signed scores."""
    rel = info['dJ'] / info['J']
    results = {}
    for var, edges in observables('top').items():
        events = matrix(data, var, edges) * np.asarray(score).reshape(-1, 1)
        shift, _ = conditional_shift(events, strata, excess, rel)
        results[var] = (*moments(events, rel), shift)
    f, influence = fraction(data['w_lhe'] * score)
    correction, _ = conditional_shift(influence[:, None], strata, excess)
    return results, (f, se(influence), correction[0])


def compare_pair(label, estimate, observed, totals, checks, bins):
    """Errors are for independent runs. Different comparisons reuse events."""
    est, (f, df, fc) = estimate
    obs, (g, dg, gc) = observed
    totals.append(dict(**label, predicted=f, predicted_error=df, observed=g, observed_error=dg,
                       pull=(g-f)/np.hypot(df, dg), clip_predicted=fc, clip_observed=gc))
    for var, edges in observables('top').items():
        a, b = obs[var], est[var]
        checks.append(dict(**label, observable=var, **compare(a, b)))
        diff, err = independent_ratio(a[:2], b[:2])
        for i, low in enumerate(edges):
            bins.append(dict(**label, observable=var, low=low, predicted=b[0][i],
                             predicted_error=np.sqrt(b[1][i, i]), observed=a[0][i],
                             observed_error=np.sqrt(a[1][i, i]), percent=diff[i],
                             percent_error=err[i], clip_observed=a[2][i], clip_predicted=b[2][i]))


def generate(reference, work, out):
    definitions = [(reference, case, 0.) for case in confirmation_cases()]
    for name in ('angle10', 'angle05', 'angle025', 'joint05', 'joint025', 'anglefree'):
        definitions.append((work, pilot(name), PROFILES[name][0]))
    proposal = pilot('anglepaired')
    if len({case.seed for _, case, _ in definitions} | {proposal.seed}) != 1+len(definitions):
        raise ValueError('independent samples must have different seeds')

    def sample(root, case):
        data = get_run(root, 'top', case, list(observables('top')))
        if data[1]['n'] != case.n or data[1]['V']:
            raise ValueError(f'invalid count or stream in {case.name}')
        return data

    common = sample(work, proposal)
    scores = weights(work/'top_anglepaired', common[-1], common[0])
    names, totals, checks, bins = {}, [], [], []
    for root, case, c in definitions:
        if case.name not in ('repinspect', 'repdirect'):
            check_module(root/('top_'+case.name), case.name)
        direct = predict(*sample(root, case)[:4])
        if case.name in ('angle05', 'anglefree'):
            names[case.name] = direct
        if case.name == 'anglefree':
            continue
        transfer = case.mode == 2
        view = VIEWS.index((c, transfer))
        estimate = predict(*common[:4], scores[:, view])
        label = dict(reference='proposal', run=case.name, c=c, transfer=int(transfer))
        compare_pair(label, estimate, direct, totals, checks, bins)
    # Keep this comparison separate. The common proposal freezes the owner law.
    label = dict(reference='angle05', run='anglefree', c=.05, transfer=0)
    compare_pair(label, names['angle05'], names['anglefree'], totals, checks, bins)
    out.mkdir(parents=True, exist_ok=True)
    for tag, rows in (('rates', totals), ('checks', checks), ('bins', bins)):
        write(out/f'pilot_closure_{tag}.csv', rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path, help='contains top_repinspect and top_repdirect')
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    generate(args.reference, args.work, args.out)
