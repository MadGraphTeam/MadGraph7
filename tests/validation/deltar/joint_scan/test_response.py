"""Checks of the fixed-coupling validation. Does not run MadGraph."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joint_scan import generate, response


def test_adapt_only_private_files(tmp_path):
    master = tmp_path/'master'
    master.write_text('old')
    work = tmp_path/'private'
    work.mkdir()
    a = work/'x'
    a.symlink_to(master)
    with pytest.raises(ValueError, match='not a private'):
        generate.private_edit(work, 'x', 'old', 'modified')
    a.unlink()
    a.hardlink_to(master)
    generate.private_edit(work, 'x', 'old', 'modified')
    assert a.read_text() == 'modified' and master.read_text() == 'old'
    with pytest.raises(ValueError, match='expected one copy'):
        generate.change('repeat repeat', 'repeat', 'other')


def test_couplings_aligned(tmp_path):
    from shutil import copy2
    nlo = Path(__file__).resolve().parents[4]/'Template/NLO'
    for rel in ['Source/alfas_functions.f', 'SubProcesses/montecarlocounter.f',
                'SubProcesses/deltar_shower.cc']:
        (tmp_path/rel).parent.mkdir(exist_ok=True)
        copy2(nlo/rel, tmp_path/rel)
    generate.deform(tmp_path, 4)
    assert 'ALPHAS=0.0073750000000000d0' in (tmp_path/'Source/alfas_functions.f').read_text()
    assert 'probne=probne**0.062500000d0' in (tmp_path/'SubProcesses/montecarlocounter.f').read_text()
    shower = (tmp_path/'SubProcesses/deltar_shower.cc').read_text()
    assert shower.count('alphaSvalue force = 0.0073750000000000') == 2
    assert shower.count('alphaSorder = 0') == 2


def test_exclusive_and_inclusive_transfer():
    data = dict(w=np.array([1., -1., 1., 1.]), isorh=np.array([1, 2, 2, 1]), tt_m=np.full(4, 400.),
                tt_pt=np.array([15., 40., 31., 18.]), j1_pt=np.array([np.nan, 42., 34., 19.]))
    reduced = np.array([.75, .75, 1., 1.])
    corr = np.ones(4)
    rows = {r['observable']: r for r in response.measurements(data, reduced, .25, corr)}
    assert rows['signed']['rate'] == 0
    assert rows['moved']['rate'] == .125
    assert rows['moved_signed_norm']['rate'] == .25
    for key in ['pt30', 'jet30']:
        assert rows[key]['rate'] == rows[key]['direct'] == -.125
        assert rows[key]['delta_over_lam2'] == -2.
        assert rows[key]['estimated_clip_change'] == 0.
        assert rows[key]['s_part'] == 0.
        assert rows[key]['h_part'] == -.125
        assert rows[key]['bound_share'] == -1.
    assert rows['moving']['delta_over_lam2'] == ''
    assert rows['moving']['threshold_min'] == pytest.approx(200./np.e)
    reduced[0] = 1.
    rows = {r['observable']: r for r in response.measurements(data, reduced, .25, corr)}
    assert rows['signed']['rate'] == pytest.approx(.125)
    assert rows['pt30']['direct']-rows['pt30']['rate'] == rows['signed']['rate']


def test_trajectory_and_bound():
    data = dict(tt_m=np.array([346., 480.]), tt_pt=np.array([20., 70.]),
                j1_pt=np.array([np.nan, 13.]))
    for level in range(7):
        lam = 2.**(-level)
        tag, _, cut = list(response.thresholds(data, lam))[-1]
        assert tag == 'moving' and cut.min() > 3.
        np.testing.assert_allclose(lam*np.log(2*cut/data['tt_m'])**2, .25)
    with pytest.raises(ValueError, match='floor'):
        list(response.thresholds(data, 1./128.))

def test_profiled_power():
    from joint_scan.fits import linear, power
    x = 2.**-np.arange(4, 7)
    y = -.17*x**2
    sigma = -.08*y
    fit = power(x, y, sigma)
    assert fit['slope'] == pytest.approx(2., abs=1.e-5)
    assert fit['lower'] < 2 < fit['upper']
    assert fit['fixed_chi2'] < 1.e-15
    assert fit['linear_chi2'] > 5.99
    assert power(x, y * [-1, 1, 1], sigma)['signs_differ']
    with pytest.raises(ValueError):
        power(x, y, 0.*sigma)
    b, c, db, dc, chi = linear(x, 85+26*x, np.ones_like(x))
    np.testing.assert_allclose([b, c], [85., 26.])
    assert db > 0 and dc > 0 and chi < 1.e-14

def test_extension_has_its_own_inputs_and_no_moving_cut():
    orig = generate.case_for(6)
    extra = generate.case_for(6, 200000, True)
    assert (orig.seed, extra.seed) == (5756, 5856)
    assert orig.name != extra.name and extra.n == 200000
    with pytest.raises(ValueError):
        generate.case_for(7)
    with pytest.raises(ValueError):
        generate.case_for(5, extension=True)
    d = dict(w=np.array([1., -1., 1., 1.]), isorh=np.array([1, 2, 1, 1]),
             tt_m=np.full(4, 480.), tt_pt=np.array([15., 40., 40., 20.]),
             j1_pt=np.array([np.nan, 40., 40., 20.]))
    keep = np.array([.75, .5, .75, 1.])
    rows = {q['observable']: q for q in response.measurements(d, keep, 1/256, np.ones(4), True)}
    assert 'moving' not in rows
    r = rows['pt30']
    assert r['nonzero'] == 2 and r['positive'] == r['negative'] == 1
    assert r['largest_abs_share'] == pytest.approx(2/3)
    assert r['effective_abs'] == pytest.approx(1.8)
    assert r['rate'] == r['direct'] == -.125


def test_conditional_bound_counts_each_pair_once():
    from joint_scan.conditional import report, local_power
    w = np.array([1., -1., 1., 1.])
    pt = np.array([[0., 100., 0., 0.]] * 2)
    marks = [np.array([.25, .25, 0., 0.]), np.array([.125, .125, 0., 0.])]
    rows = [r for r in report(w, w > 0, marks, [pt, pt])
            if r['mode']=='fixed' and r['parameter']==30.]
    assert len(rows) == 2
    assert rows[1]['delta_pb'] == -1/64
    assert rows[1]['bound_share'] == -1.
    # S and H are distinct sampled events even if the central ratio saturates.
    assert rows[1]['share_error'] == pytest.approx(np.sqrt(2./3.))
    assert rows[1]['local_power'] == rows[1]['s_power'] == 2.
    assert local_power(w, -w) == ('', '')


def test_power_window_is_explicit():
    from joint_scan.fits import summarize
    samples, rows = [], []
    for level in range(6, 9):
        x = 2.**-level
        samples.append(dict(level=level, lam=x, drop=x*x, drop_error=x*x/10,
                            reduced_I=45+33*x, reduced_dI=.1))
        for obs in ('pt30', 'jet30', 'pt100', 'moved'):
            rows.append(dict(observable=obs, level=level, lam=x, rate=-x*x,
                             error=x*x/10))
    with pytest.raises(ValueError, match='missing a weak point'):
        list(summarize(samples, rows))
    fits = list(summarize(samples, rows, (6, 7, 8)))
    assert fits[0]['fixed_ndf'] == 1
    assert all(r['compatible'] for r in fits[1:])
