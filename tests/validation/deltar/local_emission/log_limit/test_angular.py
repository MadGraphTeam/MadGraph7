"""Regression tests for moving ISR boundaries and statistical controls."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import angular as a
import endpoint as e
from scale_probe import set_angle_floor


def test_moving_lower_bound():
    eps = 5.e-7
    logs = np.linspace(3.,9.5,47)
    z, _ = e.endpoint(logs+.5*np.log(eps))
    np.testing.assert_allclose(np.exp(-2.*logs)*z/(1.-z)**2,
                               np.full(len(logs), eps), rtol=2.e-12)
    # A smaller z fails the angular cut. The energy requirement has
    # the opposite sense since t at fixed angle then grows.
    assert np.all(np.exp(-2.*logs)*(.9*z)/(1.-.9*z)**2 < eps)


def test_endpoint_losses_vanish_outside_the_beams():
    def fake(ids, x, z):
        valid = z[None, :] > x[:, None]
        return np.stack([valid, .15*valid],axis=-1)
    def pred(eps):
        return a.forecast(np.arange(3.,9.51,.5), np.array([[.12,.3]]),
                          np.array([[2,-2]]), 'dy', .0125, fake, 12, eps)
    assert pred(5.e-7).sum() > 0
    assert np.all(pred(1.e-10) == 0)
    for eps in (-1., 0., 1., np.nan):
        with pytest.raises(ValueError):
            pred(eps)


def test_angular_fit_uses_the_paired_prediction():
    x = np.arange(3.,9.51,.5)
    cov0 = np.minimum.outer(x,x)*1.e-8
    s = .01
    diag, other = 3.e-4*x**2, 2.e-5*np.exp(.75*x)
    py = s*x*x + .01*x
    mg = py-diag-other-.02*x+.1
    mean = np.r_[mg,py,diag,other]
    joint = np.eye(4)
    joint[0,1] = joint[1,0] = .85
    cov = np.kron(joint,cov0)
    results = list(a.tests(x,mean,cov,s))
    corrected = [d for d in results if d['source'] == 'corrected']
    assert len(corrected) == 3
    assert all(d['null_chi2'] < 1.e-16 and abs(d['coef']) < 1.e-11 for d in corrected)
    assert all(d['null_chi2'] > 1000 for d in results if d['source'] == 'gap')
    inc = list(a.increments(x,mean,cov))
    assert len(inc) == 13
    for r in inc:
        assert r['residual'] == pytest.approx(.02)
        assert r['gap_se']**2 == pytest.approx(.3*1.e-8/.5)
        assert r['residual_se']**2 == pytest.approx(2.3*1.e-8/.5)
    cov[1,2] = .2
    with pytest.raises(ValueError):
        list(a.tests(x,mean,cov,s))


def test_harmonic_requires_a_count():
    np.testing.assert_allclose(a.conditional(np.array([1., .5]), 2), [0., .5])
    with pytest.raises(ValueError):
        a.conditional(np.array([.534]), 100)


def test_probe_does_not_patch_shared_file(tmp_path):
    export = tmp_path/'private'
    outer = tmp_path/'original'
    outer.write_text('isr_stiny=1d-6,isr_ctiny=5d-7\n')
    private = export/'SubProcesses/genps_fks_radiation.f'
    private.parent.mkdir(parents=True)
    private.symlink_to(outer)
    with pytest.raises(ValueError):
        set_angle_floor(export, 9)
    private.unlink()
    private.write_text(outer.read_text())
    set_angle_floor(export,7)
    assert private.read_text() == outer.read_text()
    set_angle_floor(export,10)
    assert 'isr_ctiny=5d-10' in private.read_text()
    assert 'isr_ctiny=5d-7' in outer.read_text()
