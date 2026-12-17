"""Analytic and failure controls for the frozen-PDF finite-z calculation."""
from math import comb
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import endpoint as e


def test_derivative_and_constraint():
    logs = np.linspace(1., 10., 34)
    z, dz = e.endpoint(logs)
    assert np.all((z > .5) & (z < 1.) & (dz > 0.))
    np.testing.assert_allclose((1.-z)**2, z*np.exp(-2.*logs), rtol=2.e-11)
    h = 1.e-5
    exact = (e.endpoint(logs+h)[0]-e.endpoint(logs-h)[0])/(2.*h)
    np.testing.assert_allclose(dz, exact, rtol=3.e-7)


@pytest.mark.parametrize('gluon,colour', [(False, 4./3.), (True, 3.)])
def test_massless_limit(gluon, colour):
    z, dz = e.endpoint(23.)
    diag, other = e.kernels(z, gluon)
    assert diag*dz == pytest.approx(2.*colour, rel=5.e-10)
    assert 0. < dz*other < 2.e-10


def test_integrated_constant_and_linear():
    logs = np.array([3., 3.75, 3.89, 6.5, 8.])
    actual = e.integrate(logs, lambda u: np.array([np.ones_like(u), u]), 2)
    v = logs-logs[0]
    np.testing.assert_allclose(actual[0], v**2/2., atol=1.e-14)
    np.testing.assert_allclose(actual[1], v**3/6. + logs[0]*v**2/2., atol=2.e-14)
    with pytest.raises(ValueError):
        e.integrate(logs[::-1], lambda u: u, 3)


@pytest.mark.parametrize('proc', ['dy', 'higgs'])
def test_endpoint_against_direct_integral(proc):
    """Differentiate the double primitive and compare with a z integral.

    The mock PDF F(x) = x^(-1/4)(1-x)^4 makes each beam distinct. Evaluate
    as one wide z integration, separately from the L-panel calculation.
    """
    x = np.array([[.11, .26], [.065, .21]])
    ids = np.full(x.shape, 21) if proc == 'higgs' else np.array([[1, -1], [-2, 2]])
    def fake(partons, beam, z):
        a = (1. - beam[:, None]/z[None, :])/(1.-beam[:, None])
        f = (z**.25)[None, :]*a**4
        return np.stack([f, .3*f], axis=-1)
    h = 1.e-5
    log = np.array([3., 4.-h, 4.+h])
    rate = e.predict(log, x, ids, proc, np.pi, fake, order=12)
    diff = (rate[:, :, 2]-rate[:, :, 1])/(2*h)
    z1, z2 = e.endpoint(np.array([3., 4.]))[0]
    ab, w = np.polynomial.legendre.leggauss(64)
    nodes = .5*(z2-z1)*ab + .5*(z2+z1)
    ratios = sum(fake(ids[:, i], x[:, i], nodes) for i in range(2))
    ref = (ratios.transpose(0, 2, 1)*np.array(e.kernels(nodes, proc == 'higgs'))) @ w
    np.testing.assert_allclose(diff, .5*(z2-z1)*ref, rtol=2.e-9)


@pytest.mark.parametrize('n,p', [(4, .15), (7, .7), (24, .03), (384, .4)])
def test_harmonic_binomial_identity(n, p):
    weights = [comb(n,k)*p**k*(1.-p)**(n-k) for k in range(n+1)]
    estimate = e.harmonic(np.arange(n+1),n)
    exact = sum((1.-p)**k/k for k in range(1,n+1))
    assert weights @ estimate == pytest.approx(exact, abs=5.e-14)
    with pytest.raises(ValueError):
        e.harmonic(np.array([n+1]),n)


def test_finite_result_and_wrong_coefficient():
    l = np.arange(3., 8., .5)
    scale = .02
    pred = scale*(l*l*.96+.6*np.exp(3-l))
    cov = .000001*np.minimum.outer(l,l)
    obs = pred+1.9-l*.11
    fit = e.fitrow(l, obs, pred, cov, scale)
    assert fit['finite_chi2'] < 1.e-18
    assert fit['ndof'] == len(l)-2
    assert fit['ll_chi2'] > 8
    assert fit['pull'] == pytest.approx(0., abs=1.e-9)
    assert e.fitrow(l, obs, pred*.93, cov, scale)['finite_chi2'] > 20


def test_covariance_matches_linear_influence():
    rng = np.random.default_rng(132)
    a = rng.uniform(.6,.99,(240,6))
    d, o = rng.uniform(.01,.02,(2,240,6))
    log = -np.log(a)
    rows = np.hstack([log,a,d,o])
    tests = list(e.contrasts(rows.mean(0), np.cov(rows.T)/len(a)))
    for pos, actual in enumerate([log-d-o, -a/a.mean(0)-d-o, log+a/a.mean(0)]):
        np.testing.assert_allclose(tests[pos][-1], np.cov(actual.T)/len(a),
                                   rtol=2.e-10, atol=5.e-19)
    rows[:, 6] = 0.
    with pytest.raises(ValueError):
        list(e.contrasts(rows.mean(0), np.cov(rows.T)/len(a)))

def test_harmonic_pooling_counts_paired_observations():
    l = np.array([3.,4.,5.])
    x = dict(source='frozen', proc='dy', level=3, born='common', n=2, pdf='A',
             seed=10, nrep=4, trials='a')
    y = dict(x, seed=15, nrep=8, trials='b')
    a = np.zeros((2,4,len(l)))
    b = a.copy()
    a[:,1] = [1.,.5,.25]
    b[:,1] = [.875,.75,.25]
    a[:,0] = e.harmonic(np.rint(4*a[:,1]).astype(int),4)
    b[:,0] = e.harmonic(np.rint(8*b[:,1]).astype(int),8)
    d, _, rows = e.pool((x,l,a), (y,l,b))
    np.testing.assert_allclose(rows[0,1], np.array([11.,8.,3.])/12.)
    np.testing.assert_allclose(rows[0,0], e.harmonic(np.array([11,8,3]),12))
    assert d['nrep'] == 12 and d['n'] == 2
    assert not np.allclose(rows[0,0], (a[0,0]+2*b[0,0])/3)
    with pytest.raises(ValueError):
        e.pool((x,l,a), (dict(y,seed=13),l,b))
    with pytest.raises(ValueError):
        e.pool((x,l,a), (dict(y,born='other'),l,b))
