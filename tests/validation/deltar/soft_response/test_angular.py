"""Checks on the angular diagnostic, independent of large generator exports."""
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from analyse_pilot import check_module
from insertion import instrument
from pilot import PROFILES, pilot, weak_case
from weak_angle import fit_power, measurements
from paired_analysis import check_scores, fraction
from paired_export import paired_export, fixed_angle
import replay_observer
from run_soft_response import Est, VARIANTS, gated_factor, rho_table


def test_gate_bounds_and_collinear_limit():
    x = np.geomspace(1.e-6, 1., 201)
    rho = np.full(len(x), .4)
    status = np.zeros(len(x), int)
    def factor(scale):
        return gated_factor(rho, status, x*500, 500., 'P0_gg_ttx', .05, scale)
    np.testing.assert_array_equal(factor(0.), np.ones(len(x)))
    w = factor(1.)
    assert np.all((w >= rho) & (w <= 1.))
    assert np.all(w <= factor(.5))
    assert np.all(1-w <= .6*x**2/.05**2 + 2.e-16)
    assert w[-1] == 1. and w.min() < .85
    # The extra factor of alpha_s, at fixed positive resolution.
    np.testing.assert_allclose(1-factor(2.e-5), 2*(1-factor(1.e-5)), rtol=5.e-4, atol=3.e-16)


def test_gate_support():
    m, k = np.array([500.]*7), np.array([50., 50., 50., 50., 500., 501., 0.])
    status = np.array([0, 1, 2, 3, 0, 0, 0])
    def gate(x, c=.1, lam=1.):
        return gated_factor(np.full(7, x), status, k, m, 'P0_uux_ttx', c, lam)
    np.testing.assert_array_equal(gate(-1), gate(0))
    np.testing.assert_array_equal(gate(0)[1:], 1.)
    np.testing.assert_array_equal(gate(1.5), 1.)
    assert 0 < gate(0)[0] < 1
    for c, lam in [(-.01, 1.), (np.nan, 1.), (.05, -1.), (.05, np.inf)]:
        with pytest.raises(ValueError):
            gate(.4, c, lam)
    with pytest.raises(ValueError):
        gate(np.nan)


def test_native_and_gate_diagnostics():
    # Quark or out-of-domain calls retain the exact native coefficient.
    data = dict(status=np.arange(4), ELCF=np.array([.8, 0., 0., np.nan]),
                msum=np.array([1., 0., 0., np.nan]), kt=np.full(4, 50.),
                sqrts=np.full(4, 550.), omega=np.full(4, 100.))
    a = rho_table(data, 'P0_gg_ttx/GF1.0')
    assert a.shape == (len(VARIANTS), 4)
    np.testing.assert_array_equal(a[0], 1.)
    np.testing.assert_array_equal(a[:, 1:], 1.)
    assert .8 < a[VARIANTS.index('gate_c0.05'), 0] < 1.
    assert a[VARIANTS.index('veto'), 0] == .8


def test_paired_trial_statistics():
    # First column is the normalizer. Virtual and ordinary streams are
    # distinct strata and correlated variants share each proposal.
    x = np.array([.25, .5, 1., 2.])
    f = np.array([.125, .1, .1, .2])
    e = Est(1, 2)
    e.add(0, np.column_stack((x, f)), x, 2., .75)
    e.add(1, np.column_stack((x, .3*x)), x, 4., 1.)
    den = np.array([1., 0., 1., 0.])
    num = np.array([0., 1., 0., 1.])
    v, err, grad = e.ratio(num, den)
    r = f.sum()/x.sum()
    assert v == pytest.approx((1.5*r+1.2)/5.5)
    expected = 1.5/5.5*np.std(f-r*x, ddof=1)/np.sqrt(len(x))/x.mean()
    assert err == pytest.approx(expected)
    assert grad @ e.z == pytest.approx(0.)
    assert e.ratio(den, den)[:2] == pytest.approx((1., 0.))
    with pytest.raises(ValueError, match='stratum'):
        e.add(0, np.array([[1., .5]]), np.array([1.]), 1., 1.)


@pytest.mark.parametrize('name', [k for k in PROFILES if k != 'anglepaired'])
def test_private_source_and_settings(tmp_path, name):
    sub = tmp_path/'SubProcesses'
    sub.mkdir()
    src = HERE.parents[3]/'Template/NLO/SubProcesses'
    shutil.copy(src/'fks_singular.f', sub)
    cutoff, freeze, seed = PROFILES[name]
    instrument(sub, cutoff=cutoff, freeze=freeze)
    check_module(tmp_path, name)
    case = pilot(name)
    assert case.seed == seed and case.profile == 1 and case.n == 200000
    assert case.mode == (2 if name.startswith('joint') else 1)
    assert case.fks()['MCVirtualInS'] == '.true.'
    source = (sub/'fks_singular.f').read_text()
    assert source.count('angular_owner_weight(ict)') == 4
    assert 'call angular_apply(angular_first,p,p_born,i_fks,j_fks)' in source
    assert 'if (native_mc_capacity.ne.1)' in source
    assert 'angular pilot requires MCSFoldCopies=1' in source
    with pytest.raises(ValueError, match='reference'):
        check_module(tmp_path, 'repinspect')


def test_passive_hook_anchors(tmp_path):
    src = HERE.parents[3]/'Template/NLO/SubProcesses'
    for name in replay_observer.SOURCES:
        shutil.copy(src/name, tmp_path)
    replay_observer.instrument(tmp_path)
    content = (tmp_path/'mint_module.f90').read_text()
    assert content.count('call so_begin_hook()') == 1
    assert content.count('call so_trial_hook(') == 1


def test_refuse_links_and_undeclared_settings(tmp_path):
    src = tmp_path/'fks_singular.f'
    src.symlink_to(HERE.parents[3]/'Template/NLO/SubProcesses/fks_singular.f')
    with pytest.raises(ValueError, match='private'):
        instrument(tmp_path)
    with pytest.raises(ValueError, match='unexpected'):
        instrument(tmp_path, cutoff=-1.)



def test_private_envelope_and_scale_labels(tmp_path):
    sub = tmp_path/'SubProcesses'
    sub.mkdir()
    src = HERE.parents[3]/'Template/NLO/SubProcesses'
    for name in ['fks_singular.f', 'driver_mintMC.f', 'deltar_mint.f', 'makefile_fks_dir']:
        shutil.copy(src/name, sub)
    paired_export(sub)
    case = pilot('anglepaired')
    assert case.n == 400000 and case.mode == case.profile == 1
    assert case.ordinary_factor == 2 and isinstance(case.ordinary_factor, int)
    assert case.fks()['MCVirtualInS'] == '.true.'
    assert PROFILES['anglepaired'][:2] == (None, True)
    driver = (sub/'driver_mintMC.f').read_text()
    assert 'call clear_tags()' in driver
    assert (driver.index('call set_view(iview)') < driver.index('call local_combine(')
            < driver.index('call sum_identical_contributions')
            < driver.index('call save_view(iview)'))
    assert 'if (cached_rc(js).lt.0)' in (sub/'deltar_mint.f').read_text()
    assert 'deltar_mint.o: fks_singular.o' in (sub/'makefile_fks_dir').read_text()
    generated = (sub/'fks_singular.f').read_text()
    assert 'call paired_output(' in generated and 'call paired_map(' in generated
    assert 'any(wgt(2:3,k).ne.0d0)' in generated
    assert 'wgt(1,l)=wgt(1,l)*f' not in generated
    assert 'angular pilot requires MCSFoldCopies=1' in generated


def test_bound_support_and_influence():
    # The candidate can contribute at exact zeros of the native measure.
    w = np.array([[.2, -.9, -1., -.6, -.5], [0., 1., .5, .25, .1],
                  [-1., -.8, -.7, -.35, -.19], [1., .5, .2, .3, .4]])
    d = np.abs(w).max(axis=1)
    scores = w/d[:, None]
    check_scores(np.column_stack((scores, .8*scores)))
    p, influence = fraction(w[:, 0])
    assert p == pytest.approx(1/2.2)
    assert influence.mean() == pytest.approx(0.)
    # Finite difference with respect to a single relative proposal count.
    for k in range(len(w)):
        q = np.ones(len(w))
        q[k] += 1e-6
        assert (fraction(w[:, 0]*q)[0]-p)*1e6*len(w) == pytest.approx(influence[k], abs=1e-6)
    assert fraction(.1*w[:, 0])[0] == pytest.approx(p)
    for bad in [scores, scores.flatten(), np.column_stack((.99*scores, .5*scores)),
                np.column_stack((scores, -scores)), np.column_stack((scores, scores*1.01)),
                np.column_stack((scores, scores*np.nan))]:
        with pytest.raises(ValueError):
            check_scores(bad)
    with pytest.raises(ValueError, match='mass'):
        fraction(np.zeros(3))



def test_fixed_angle_control(tmp_path):
    src = HERE.parents[3]/'Template/NLO/SubProcesses'
    for name in ['fks_singular.f', 'driver_mintMC.f', 'deltar_mint.f', 'makefile_fks_dir']:
        shutil.copy(src/name, tmp_path)
    paired_export(tmp_path, level=4)
    source = (tmp_path/'fks_singular.f').read_text()
    assert f'alpha={.118/16:.16f}d0' in source
    assert 'w(nmodel)=1d0-loss*x**2/(x**2+cuts(3)**2)' in source
    assert 'if (x.gt.0d0.and.x.lt.1d0)' in source
    assert weak_case(8).seed == 6808
    assert weak_case(4).n == 100000
    assert weak_case(6).mode == 1
    with pytest.raises(ValueError):
        fixed_angle(source, 70)
    with pytest.raises(ValueError):
        weak_case(1)


def test_paired_power_scan():
    levels = 2.**-np.arange(4, 9)
    for p in (1, 2):
        y = levels**p*(.82+.45*levels)
        result = fit_power(levels, y, .01*y, p)
        assert result['A'] == pytest.approx(.82)
        assert result['B'] == pytest.approx(.45)
        assert result['chi2'] < 1e-18
        if p == 1:
            assert result['other_chi2'] > 100.
        else:
            # A quadratic is nested in the alternative with zero linear coefficient.
            assert abs(result['other_A']) < 2*result['other_A_error']
    with pytest.raises(ValueError):
        fit_power(levels[1:3], levels[1:3], levels[1:3], 1)
    scores = np.full((6, 10), .5)
    scores[0:3, 0] = -.1
    scores[:3, 4], scores[3:, 4] = .05, .35
    lam = .25
    scores[:, 2] = scores[:, 0]+lam*(scores[:, 4]-scores[:, 0])
    data = dict(isorh=np.array([2, 2, 2, 1, 1, 1]), tt_pt=np.arange(6)*10.,
                j1_pt=np.arange(6)*9.)
    rows = list(measurements(scores, data, lam, np.ones(6)))
    assert len(rows) == 34
    for row in rows:
        assert row['clip_shift'] == pytest.approx(0.)
        if row['model'] == 'c05_over_first_over_lam':
            assert row['change'] == pytest.approx(1.)
            assert row['error'] < 1.e-14
        if row['model'] in ('first', 'c05') and row['observable'] == 'inclusive':
            assert row['change'] == pytest.approx(0.)
