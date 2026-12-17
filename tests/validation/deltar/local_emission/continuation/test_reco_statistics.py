"""Tests of overlapping seed windows, paired migrations and shower replicas."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reco_statistics as r


def test_exact_stream_check():
    r.unique_streams([(90, 3, 4), (90+3*r.SEED_STRIDE, 2, 4)])
    with pytest.raises(ValueError, match="overlap"):
        r.unique_streams([(90, 3, 4), (93+2*r.SEED_STRIDE, 2, 4)])
    # The overlapping seeds are on opposite sides of the modulo boundary.
    with pytest.raises(ValueError, match="overlap"):
        r.unique_streams([(r.NSEED-r.SEED_STRIDE+1, 2, 1), (1, 5, 1)])
    with pytest.raises(ValueError, match="bad event"):
        r.unique_streams([(r.NSEED, 1, 2)])


def test_all_partitions():
    hard = dict(x=np.array([0, 4, 5, 2]), cls=np.array(["S0", "W", "F", "W"]))
    trial = dict(bin=np.array([5, 3, 2, 1]), forced=np.array([False, False, True, False]),
                 isr=np.array([False, False, True, True]), fsr=np.array([True, False, True, False]))
    vals = dict(zip(r.KINDS, r.components(hard, trial, 2).T))
    np.testing.assert_equal(vals["net"], [1, 0, -1, 0])
    np.testing.assert_equal(vals["absolute"], [1, 0, 1, 0])
    np.testing.assert_equal(vals["F"], vals["forced"])
    np.testing.assert_equal(vals["regular"], vals["S0"])
    trial["isr"][2] = False
    with pytest.raises(ValueError, match="forced"):
        r.components(hard, trial, 2)


def test_same_hard_event_is_one_statistical_unit():
    rng = np.random.default_rng(477)
    x = rng.normal(size=(100, 1, 4))+rng.normal(size=(100, 10, 4))
    avg = x.mean(axis=1)
    second = (x**2).sum(axis=0).mean(axis=0)
    y, err, cond, hard = r.uncertainty(avg, second, 10, .01)
    direct = avg.var(axis=0, ddof=1)/100
    np.testing.assert_allclose(y, x.mean(axis=(0, 1)))
    np.testing.assert_allclose(err**2, direct+.01**2*y**2)
    np.testing.assert_allclose(cond**2, x.var(axis=1, ddof=1).mean(0)/1000)
    np.testing.assert_allclose(hard**2, direct-cond**2)
    with pytest.raises(ValueError):
        r.uncertainty(avg, second, 1, 0.)


def test_covariance_and_known_intercept():
    levels = [2, 3, 4, 5, 6]
    x = 2.**(-np.asarray(levels))
    cov = .001*np.eye(5)+.002*np.ones((5, 5))
    assert r.identifiable(cov)
    assert not r.identifiable(np.zeros_like(cov))
    assert not r.identifiable(np.ones_like(cov)+1e-16*np.eye(5))
    fit = r.gls(levels, 1.3-2*x+11*x*x, cov, 2)
    assert fit["intercept"] == pytest.approx(1.3)
    assert fit["slope"] == pytest.approx(-2)
    assert fit["chi2"] < 1e-20
    assert fit["se"] > .002**.5
    with pytest.raises(ValueError):
        r.gls(levels[:2], x[:2], cov[:2, :2], 1)
