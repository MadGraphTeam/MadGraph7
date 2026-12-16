#!/usr/bin/env python3
"""Independent hard events. See dev/plans/deltar_hard_repeat.md for the primary tests."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
from analyse import moments, write
from analyse_guarded import get_run
from analyse_pilot import check_module
from analyse_sources import observables
from compare_pilot import compare_pair, predict
from paired_analysis import VIEWS, fraction, se, weights
from pilot import PROFILES, pilot
from recoil_replicas import EDGES, draw_pair, generate, recipe, summarize
from run_study import coefficients

INDEX = 4  # Seeds 390013, 390014 and 390015. Independent of the four previous replicas.
CASES = ('anglepaired', 'angle05', 'joint025')


def savings(before, after):
    """Fraction of unweighted events saved at equal inclusive effective count.

    Both scores belong to the same hard draws. Differentiate the cost ratio
    before estimating its error, so the covariance includes common signs.
    """
    a, u = fraction(before)
    b, v = fraction(after)
    if max(a, b) >= .5:
        raise ValueError('expected a positive signed cross section')
    q = (1.-2.*a)/(1.-2.*b)
    influence = 4.*q*(u-q*v)/(1.-2.*b)
    return dict(before=a, before_error=se(u), after=b, after_error=se(v),
                drop=a-b, drop_error=se(u-v), saving=1.-q*q, saving_error=se(influence))


def efficiencies(data, scores):
    """Separate the angular gain over Δr from the total gain over Δ."""
    for base, c, transfer in [(False, 0., True), (False, .05, False),
                              (False, .025, True), (True, .025, True)]:
        a = data['w_lhe']*scores[:, VIEWS.index((0., base))]
        b = data['w_lhe']*scores[:, VIEWS.index((c, transfer))]
        yield dict(reference_transfer=int(base), c=c, transfer=int(transfer),
                   n=len(b), **savings(a, b))


def born_recoil(lhe, data):
    """Sum the transverse momenta of the two stable tops in each Les Houches record."""
    pts = []
    with lhe.open('rb') as f:
        for line in f:
            if line.strip() != b'<event>':
                continue
            n, _, w, *_ = next(f).split()
            k = len(pts)
            if int(n) != 3 + data['isorh'][k] or float(w) != data['w_lhe'][k]:
                raise ValueError('hard-event header does not match the shower record')
            legs = [next(f).split() for _ in range(int(n))]
            tops = [leg for leg in legs if abs(int(leg[0])) == 6 and int(leg[1]) == 1]
            if len(tops) != 2 or {int(leg[0]) for leg in tops} != {-6, 6}:
                raise ValueError('expected two stable tops')
            px, py = [sum(float(leg[i]) for leg in tops) for i in (6, 7)]
            pts.append(np.hypot(px, py))
    x = np.array(pts)
    if (len(x) != len(data['w']) or not np.all(np.isfinite(x))
            or (x[data['isorh'] == 1] > 1.e-5).any()):
        raise ValueError('unexpected recoil or missing event')
    return x


def decompose(files, scores, vectors, rel):
    """Signed upper bin before retry, split by event type and hard recoil.

    Combine components at event level before computing the total error.
    """
    outputs = []
    for (data, _, _, _, path), scale, (before, _) in zip(
            files, (scores[:, VIEWS.index((.05, False))], 1.), vectors):
        h = data['isorh'] == 2
        hard = born_recoil(path, data) >= EDGES[-1]
        x = before[:, -1]
        pieces = dict(lhe=data['w_lhe'] * scale * hard,
                      kept=hard * x, migrated_h=(~hard & h) * x, radiated_s=~h * x,
                      post_shower=x)
        np.testing.assert_allclose(pieces['kept'] + pieces['migrated_h'] + pieces['radiated_s'], x)
        outputs.append(pieces)
    for key in outputs[0]:
        (a, va), (b, vb) = [moments(d[key][:, None], r) for d, r in zip(outputs, rel)]
        err = np.sqrt(va[0, 0] + vb[0, 0])
        yield dict(component=key, edge=EDGES[-1], prediction_pb=a[0], direct_pb=b[0],
                   prediction_error=np.sqrt(va[0, 0]), direct_error=np.sqrt(vb[0, 0]),
                   residual_pb=b[0]-a[0], residual_error=err, pull=(b[0]-a[0])/err)


def analyse(work, showers, out, rate, *, original=False):
    label = 'original' if original else 'repeat'
    files, summary = {}, []
    for k in CASES:
        case = pilot(k, repeat=not original)
        sample = get_run(work, 'top', case, list(observables('top')))
        data, info, _, _, path = sample
        if info['n'] != case.n or info['V'] or info['failed'] or info['flagged']:
            raise ValueError('wrong event count, virtual stream or failed shower')
        if k != 'anglepaired':
            check_module(work/('top_'+k), k)
        files[k] = sample
        summary.append({key: info[key] for key in (
            'run', 'seed', 'n', 'negS', 'negH', 'I', 'dI', 'J', 'dJ', 'attempts',
            'over_novi', 'over_virt', 'failed', 'flagged', 'hash')})
    common = files['anglepaired']
    score = weights(work/'top_anglepaired', common[-1], common[0])
    efficiency = list(efficiencies(common[0], score))
    rates, checks, bins = [], [], []
    for k in CASES[1:]:
        c, transfer = PROFILES[k][0], k == 'joint025'
        view = score[:, VIEWS.index((c, transfer))]
        compare_pair(dict(run=k, c=c, transfer=int(transfer)),
                     predict(*common[:4], view), predict(*files[k][:4]), rates, checks, bins)
    # Use the frozen coefficient from the first pilot in both samples.
    i = -1 if original else INDEX
    pair = {k: files[k] for k in CASES[:2]}
    rel = [s[1]['dJ']/s[1]['J'] for s in pair.values()]
    vectors, counts = draw_pair(i, recipe(i, showers, showers, rate), pair, score, rate)
    recoil = list(summarize(label, vectors, rel))
    split = list(decompose(pair.values(), score, vectors, rel))
    out.mkdir(exist_ok=True, parents=True)
    for suffix, rows in [('samples', summary), ('rates', rates), ('checks', checks),
                         ('bins', bins), ('recoil', recoil), ('counters', [counts]),
                         ('tail', split), ('efficiency', efficiency)]:
        write(out/f'hard_{label}_{suffix}.csv', rows)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for arg in ('work', 'showers', 'rates', 'out'):
        p.add_argument(arg, type=Path)
    p.add_argument('--generate', type=Path, help='create new showers with shower_veto')
    p.add_argument('--original', action='store_true',
                   help='cross-check and decompose the original hard samples')
    a = p.parse_args()
    rate = coefficients(a.rates, shaped=True)[.05, 0]
    if a.generate:
        if a.original:
            p.error('use the original checked showers with --original')
        generate(a.generate.resolve(), a.work, a.showers, rate, indices=(INDEX,))
    analyse(a.work, a.showers, a.out, rate, original=a.original)
