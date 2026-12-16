"""Fast, export-independent checks of the shower response diagnostics."""
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
from analyse_veto import check_pair, first_probability, mixed, LEDGER
from build_veto import source
from compare_pilot import predict
from restart import calibration, change, profile_factors
from balance import fit
from run_study import coefficients, check_null
from analyse_repeats import repeat_scores
from analyse_sources import observables


@pytest.mark.parametrize('fixed', [False, True])
def test_private_driver(fixed):
    driver = source(fixed)
    assert driver.count('hook->reset(') == driver.count('hook->finish();') == 1
    assert 'reader->nRead() != before+1' in driver
    assert 'MG7_ANGULAR_POLICY' in driver
    assert 'MG7_ANGULAR_RATE' in driver
    assert 'UncertaintyBands:doVariations' in driver
    assert '8.318' in driver
    assert ('MG7_JOINT_ALPHA' in driver) == fixed


def test_candidate_probability():
    log = dict(x=np.array([.01, .1, .1, .1, .1, 0., 1., .1, .1]),
               scale=np.full(9, 500.), gluon=np.array([1, 1, 1, 1, 1, 1, 1, 0, 1]),
               channel=np.array([21, 21, 2, 21, 21, 21, 21, 21, 21]),
               rho=np.array([0., .25, .25, 1., 1.4, .5, .5, .1, -.2]))
    np.testing.assert_array_equal(first_probability(log, 0.), np.zeros(9))
    p = first_probability(log, .05, .118)
    assert 0 < p[2] < p[1] < p[8] < 1
    assert p[0] <= .01**2/(.05**2+.01**2)
    assert np.all(p[3:8] == 0.)
    np.testing.assert_allclose(p[1], .75*p[8])
    np.testing.assert_allclose(first_probability(log, .05, 1.e-7),
                               2.*first_probability(log, .05, .5e-7), rtol=2.1e-6)


def test_one_retry_discrete_law_and_normalisation():
    # Probability, conditional on the Born, of three shower outcomes.
    law = np.array([.25, .50, .25])
    p = np.array([0., .75, .3])
    r = .68
    a, b = np.indices((3, 3)).reshape(2, -1)
    pair_weight = law[a]*law[b]
    for w in (-1., 1.):
        original, second = w*np.eye(3)[a], w*np.eye(3)[b]
        native, unit = change(original, second, p[a], p[b])
        np.testing.assert_allclose(native.sum(axis=1), w)
        np.testing.assert_allclose(unit.sum(axis=1), 0.)
        expected = w*law*(1.+r*(law@p-p))
        np.testing.assert_allclose(pair_weight@(native+r*unit), expected)
        np.testing.assert_allclose(pair_weight@mixed(original, second, r*p[a]), expected)
        np.testing.assert_allclose(change(second, original, p[b], p[a])[1], unit)


def test_rate_influence_and_bounds():
    gain = np.array([.1, .8, -.2, 0.])
    capacity = np.array([-.3, .4, 2., 0.])
    r, infl = calibration(gain, capacity)
    assert r == pytest.approx(1/3)
    assert infl.sum() == pytest.approx(0., abs=1e-14)
    eps = 1.e-7
    for j in range(len(gain)):
        new = (gain.mean()+eps*gain[j])/(capacity.mean()+eps*capacity[j])
        assert (new-r)/eps == pytest.approx(infl[j], abs=1.e-6)
    for invalid in (0., 1., 2., -1.):
        with pytest.raises(ValueError):
            calibration(invalid*capacity, capacity)
    with pytest.raises(ValueError):
        calibration(gain, np.zeros_like(gain))


def test_forced_and_random_support():
    ref = {'x': np.array([0., 1., 2.])}
    split = {'x': np.array([0., 2., 3.])}
    draw = {'x': np.array([0., 1., 3.])}
    log = {name: np.zeros(3) for name in LEDGER}
    log['p'] = np.array([0., .2, .8])
    log['veto_isr'][-1] = 1.
    check_pair(ref, draw, split, log, log)
    with pytest.raises(AssertionError):
        check_pair(ref, ref, split, log, log)
    with pytest.raises(ValueError):
        mixed(np.eye(3), np.eye(3), np.array([0., -.01, .5]))
    with pytest.raises(ValueError):
        mixed(np.eye(3), np.eye(3), np.array([0., 1.1, .5]))


def test_signed_proposal_prediction():
    scores = np.array([0., .5, 1., -.25])
    data = {k: np.arange(4.) for k in observables('top')}
    data['w'] = data['w_lhe'] = np.full(4, 10.)
    hist, (rate, _, clip) = predict(data, {'dJ': 0., 'J': 10.}, np.zeros(4), np.ones(4), scores)
    assert rate == pytest.approx(.25/1.75)
    assert clip == 0.
    for avg, cov, shift in hist.values():
        assert avg.sum() == pytest.approx(10.*scores.mean())
        assert cov.sum() == pytest.approx(100.*scores.var(ddof=1)/len(scores))
        assert np.all(shift == 0.)


def test_soft_and_running_factors():
    x = np.array([.005, .01, .025, .05, .075, .1, .2, 0.])
    g = np.array([0., 0., .1, .5, .9, 1., 1., 1.])
    a = np.array([.059, .118, .236, .059, .118, .118, .118, .118])
    running = np.array([.5, 1., 1., .5, 1., 1., 1., 1.])
    log = dict(gluon=(x > 0.), xi=x, pt_evol=np.full(len(x), 91.1876),
               aqcd=a, soft_factor=g, running_factor=running)
    soft, ratio = profile_factors(log)
    np.testing.assert_allclose(soft, g)
    np.testing.assert_allclose(ratio, running)
    log['pt_evol'][0] = 0.
    with pytest.raises(ValueError):
        profile_factors(log)


def test_bounded_coefficient():
    g = np.array([.7, .4, .1])
    cap = np.array([-.1, .2, .5])
    r, raw, influence = fit(g, cap)
    assert r == 1 and raw == pytest.approx(2.)
    assert influence.sum() == pytest.approx(0.)
    with pytest.raises(ValueError):
        fit(g, -cap)
    with pytest.raises(ValueError):
        fit(-g, cap)


def test_independent_repeated_scores():
    original = np.arange(1, 6, dtype=float)*.1
    before = np.vstack((original, -original))
    scores = np.hstack((before, before*.9))
    blocks = np.zeros((2, 19))
    blocks[:, 4:9] = -.1*before
    blocks[:, 9:14] = -.4*before
    blocks[:, 14:] = -.8*before
    rebuilt = repeat_scores(scores, blocks)
    np.testing.assert_array_equal(rebuilt[:, :5], before)
    np.testing.assert_allclose(rebuilt[:, 5:], .4*before)
    np.testing.assert_array_equal(scores[:, 5:], .9*before)
    for bad in (2., -3.):
        blocks[:, 14:] = bad*before
        with pytest.raises(ValueError):
            repeat_scores(scores, blocks)


def test_replay_recipe_inputs(tmp_path):
    p = tmp_path/'rates.csv'
    p.write_text('c,transfer,balance,rate\n.05,1,combined,.3\n'
                 '.05,1,same,.4\n.025,1,same,.5\n.025,0,same,.6\n.05,0,same,.7\n')
    assert coefficients(p, True)[.05, 1] == .4
    with pytest.raises(ValueError):
        coefficients(p, False)
    with p.open('a') as f:
        f.write('.05,1,same,.4\n')
    with pytest.raises(ValueError):
        coefficients(p, True)
    (tmp_path/'plain.csv').write_text('id\n0\n1\n2\n')
    (tmp_path/'null.csv').write_text('id\n0\n1\n')
    check_null(tmp_path, 2)
    (tmp_path/'null.csv').write_text('id\n0\n2\n')
    with pytest.raises(ValueError):
        check_null(tmp_path, 2)
