"""Checks of paired recoil migrations with signed weights and repeated levels."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from migrations import accounting, combine, limits
from analyse import moments


def test_crossings_with_both_signs_and_missing_jet():
    src = np.array([0., 10., 50., 70., 30., 90.])
    dest = np.array([34., 60., 3., 32., 30., np.nan])
    w = np.array([1., -1., 1., -1., 1., -1.])
    all_rows = np.ones(6, bool)
    obs, up, down = accounting(src, dest, w, all_rows, 30.)
    np.testing.assert_array_equal(obs[:, 2], [1., -1., -1., 0., 0., 1.])
    np.testing.assert_array_equal(obs[:, 3], [1., 1., 1., 0., 0., 1.])
    assert up == down == 2
    # Zero net effect is compatible with large opposing changes.
    mu, cov = moments(obs, .02)
    assert mu[2] == 0 and mu[3] == pytest.approx(2/3)
    assert cov[2, 2] == pytest.approx(cov[0, 0]+cov[1, 1]-2*cov[0, 1])
    a, _, _ = accounting(src, dest, w, w>0, 30.)
    b, _, _ = accounting(src, dest, w, w<0, 30.)
    np.testing.assert_array_equal(a+b, obs)


def test_unchanged_before_after():
    v = np.array([34., 0., 50., 15.])
    w = np.array([3., 3., -3., 3.])
    x, _, _ = accounting(v, v, w, w != 0, 30.)
    mean, cov = moments(x, .1)
    assert mean[2] == 0 and cov[2, 2] == 0
    assert cov[0, 1] == cov[0, 0] > 0


def test_unpaired():
    a = np.ones(5)
    with pytest.raises(ValueError, match="unpaired"):
        accounting(a[:3], a, a, a>0, 50)
    with pytest.raises(ValueError, match="bad weights"):
        accounting(a, a, a*np.nan, a>0, 50)


def test_repeated_points_and_power():
    data = []
    for k in [2, 3, 4, 5, 5, 6]:
        x = 2.**-k
        data.append(dict(process='dy', mode=3, cls='all', cut_GeV=30, lam=x, net=3*x,
                         net_se=.05, abs_change=6*x, abs_se=.07, up=15, down=11))
    # Exclude rare crossings from Gaussian fits.
    data.append(dict(data[0], up=1, down=7, net=1e5))
    out = list(limits(data))
    assert len(out) == 4
    for row in out:
        assert row['intercept_pb'] == pytest.approx(0, abs=1e-12)
        assert row['n'] == 5
        assert row['slope_pb'] == pytest.approx(3 if row['measure']=='net' else 6)
    assert combine([(2, 5), (4, 5)]) == pytest.approx((3, 5/np.sqrt(2)))
    with pytest.raises(ValueError):
        combine([(2, 0)])
