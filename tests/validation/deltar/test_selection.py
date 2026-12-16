"""For fixed weights, replicating an output shower must not add hard events."""
import numpy as np
import pytest

import analyse_selection as s


def test_repeat_and_retention():
    # Two negative H, one positive H, two positive S and one negative V.
    d = dict(kind=np.array([2, 2, 2, 1, 1, 1]), raw=np.array([-1., -1., 1., 1., 1., -1.]),
             stream=np.array([2, 2, 2, 2, 2, 1]), keep=np.array([0., .5, 1., 0., .5, 1.]))
    x = s.memberships(np.array([np.nan, 10., 30., 50., 29., 32.]))
    y = s.memberships(np.array([30., 12., np.nan, 51., 29., 55.]))
    mean = (x+y)/2
    def run(count):
        return {(r['region'], r['prediction']): r
                for r in s.summarize('dy', 'symminspect', d, mean, count)}
    r, more = run(2), run(24)
    assert r['all', 0]['selected'] == r['all', 1]['selected'] == 6
    totals = ('totalH', 'totalOrdinaryS', 'totalV')
    assert [r['all', 0][k] for k in totals] == [3, 2, 1]
    assert [r['all', 1][k] for k in totals] == [3, 1, 2]
    assert [r['30_inf', 0][k] for k in totals] == [1, 1, 1]
    assert [r['30_inf', 1][k] for k in totals] == [1, 0, 2]
    assert r['all', 0]['fraction'] == r['all', 1]['fraction'] == .5
    assert r['all', 1]['negV'] == 2
    assert r['all', 1]['saved'] == r['all', 1]['saved_error'] == ''
    assert r['30_inf', 0]['selected'] == 3.
    assert r['30_inf', 0]['negH'] == .5
    assert r['30_inf', 0]['negV'] == 1.
    assert r['30_inf', 1]['negH'] == 0.
    assert r['30_inf', 1]['fraction'] == pytest.approx(2/3)
    assert r['30_inf', 1]['drop'] == pytest.approx(-1/6)
    assert r['30_inf', 1]['drop_error'] == more['30_inf', 1]['drop_error']
    assert r['30_inf', 1]['effective_per_generated'] == pytest.approx(.5/9)
    direct = list(s.summarize('dy', 'symmetric', d, mean, 2))
    assert not any(row['prediction'] for row in direct)
    assert direct[0]['negH'] == 2 and direct[0]['negV'] == 1


def test_cut_membership_independent_of_sign():
    # A positive cut-only H row still contributes to the cut denominator.
    z = np.zeros(4)
    loss = np.array([1., 1., 0., 1.])
    d = dict(kind=np.array([2, 2, 2, 1]), raw=np.array([-1., 1., -1., 1.]),
             stream=np.full(4, 2), abs_jet_loss=loss, abs_born_only=loss,
             abs_real_only=z, abs_both_pass=z, jet_loss=z)
    selected, _, _ = s.fractions(s.parts('jet', d), np.array([.5, .25, 1., 1.]), np.ones(4))
    assert selected['totalH'] == 1.75 and selected['negH'] == 1.5
    assert selected['totalCutH'] == .75 and selected['cutH'] == .5
    assert selected['totalOrdinaryS'] == 1. and selected['totalV'] == 0.
    d['stream'][1] = 1
    with pytest.raises(ValueError, match='virtual stream'):
        s.parts('jet', d)


def test_selected_yield_paired_influence():
    # Different retention changes the normalization and the selected fraction.
    n = 80
    ids = np.arange(n)
    neg = ids % 7 == 0
    sign = np.where(neg, -1., 1.)
    d = dict(kind=np.full(n, 2), raw=sign, stream=np.full(n, 2),
             keep=np.where(neg, .4, .6 + .1*(ids % 5)))
    a = (ids % 13)/12.
    mean = np.array([np.ones(n), 1.-a, np.zeros(n), a, np.zeros(n), a])
    pred = next(x for x in s.summarize('dy', 'symminspect', d, mean, 12)
                if x['region'] == '30_inf' and x['prediction'])

    def saved(m):
        def effective(w):
            return ((w*a) @ sign)**2/((w @ a)*w.sum())
        return 1.-effective(m)/effective(m*d['keep'])

    assert pred['saved'] == pytest.approx(saved(np.ones(n)))
    h = 1.e-5
    grad = np.array([(saved(1.+h*u)-saved(1.-h*u))/(2*h) for u in np.eye(n)])*n
    assert pred['saved_error'] == pytest.approx(grad.std(ddof=1)/np.sqrt(n), rel=1.e-7)


def test_invalid_selected_events():
    with pytest.raises(ValueError, match='invalid selected jet'):
        s.memberships(np.array([np.nan, 9., 10.]))
    with pytest.raises(ValueError, match='retention'):
        s.fractions({}, np.ones(2), np.array([1., 1.01]))
    with pytest.raises(ValueError, match='empty selection'):
        s.fractions({}, np.array([0., 1.]), np.array([1., 0.]))
