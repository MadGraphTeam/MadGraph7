"""Unit tests for the first-order shower response comparison."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from measure import CUTS, actual_starts, eventwise, matrix_rows, projection, scale_fit
from reference_limit import predictions, read_fit, shape_checks, table, transition
from scale_law import law_survival_u, legendre_coefficients


def test_cluster_records_and_remove_forbidden_weights():
    s = SimpleNamespace(ie=np.array([0, 0, 2, 3]), pt=np.array([20., 55., 30., 500.]),
                        n=4, w=np.array([5., 3., -4., 0.]), kscale=2.)
    x = eventwise(s, np.array([.5, .8, .25, 1.]))
    assert x.shape == (4, 8)
    assert np.allclose(x[0], [13, 8, 8, 8, 0, 0, 0, 0])
    assert np.allclose(x[2], [-2, -2, 0, 0, 0, 0, 0, 0])
    assert np.array_equal(x[[1, 3]], np.zeros((2, 8)))


def test_legendre_covariance_including_small_channels():
    u = np.linspace(.01, .99, 500)
    w = np.where(np.arange(500) % 4, 1., -.1)
    ch = np.where(u > .95, "tiny", "qq")
    names, c, cov = scale_fit(u, w, ch, minimum=80)
    assert names == ["all", "qq"]
    for i, key in enumerate(names):
        m = ch == key if i else np.ones(len(u), bool)
        v, e = legendre_coefficients(u[m], w[m])
        assert np.allclose(c[i*4:(i+1)*4], v)
        assert np.allclose(np.diag(cov)[i*4:(i+1)*4], e*e)
    assert np.any(abs(cov[:4, 4:]) > .001)
    assert np.linalg.eigvalsh(cov)[0] > -1.e-12


@pytest.mark.parametrize("value", [np.nan, 2., -.01])
def test_scale_fit_domain(value):
    with pytest.raises(ValueError):
        scale_fit(np.array([value, .3]), np.ones(2), np.array(["gg", "qq"]))


def test_analytic_derivatives_of_averaged_survival():
    rng = np.random.default_rng(42)
    tail = rng.random(2000)
    pt = rng.random(len(tail))*230
    w = rng.normal(0., .2, len(pt))
    ch = np.where(pt % 3 < 1, "all", "gg")
    names = ["all", "gg"]
    coeff = np.array([.05, .03, -.01, 0., -.003, .02, -.1, .02])
    d = projection(tail, ch, names, 4, np.searchsorted(CUTS, pt), w)
    v = np.where(ch == "gg", law_survival_u(1-tail, coeff[4:]), law_survival_u(1-tail, coeff[:4]))
    direct = [np.sum(((v-tail)*w)[pt > t]) for t in CUTS]
    assert np.allclose(d @ coeff, direct, atol=1.e-12)


def test_exact_actual_scale_calibration_per_channel():
    s = SimpleNamespace(ie=np.array([0, 1, 2, 2, 3]), pt=np.array([45., 20., 110., 39., 2.]),
                        n=4, w=np.array([12., 6., 2., 8.]), kscale=1.,
                        bornb=np.zeros(4, bool), bornch=np.array(["gg", "gg", "qq", "qq"]))
    b = SimpleNamespace(n=2, w=np.array([40., 2.]), bornb=np.zeros(2, bool),
                        bornch=np.array(["gg", "qq"]))
    val, cov = actual_starts(b, s)
    assert val[0] == pytest.approx(20.4)
    assert val[2] == pytest.approx(20.*2/3+.4)
    assert np.allclose(val[-2:], 0.)
    assert (np.diag(cov) >= 0.).all()


def test_transform_open_last_bin():
    a = transition([30, 50, 75, 100])
    assert np.array_equal(a.sum(axis=0), np.eye(8)[2])
    assert np.array_equal(a @ np.arange(8)[::-1], [1, 1, 1, 2])
    assert np.allclose(a @ np.eye(8) @ a.T, [[2, -1, 0, 0], [-1, 2, -1, 0],
                                              [0, -1, 2, -1], [0, 0, -1, 1]])
    for edges in ([31, 50], [30, 30], [50, 30]):
        with pytest.raises(ValueError):
            transition(edges)


def test_reference_uses_direct_h_not_r_minus_m():
    chunks = dict(H=5., H_zero=1., M=10., R=16., M_B=10.5, p13=8., p15=8., p13fz=9.,
                  p15fz=10.5, uniform_p15fz=9., actual=7.)
    rows = [row for name, v in chunks.items() for row in matrix_rows("top", name, v*np.ones(8), np.eye(8))]
    tree = [dict(sigma_fixed_pb=16.5, err_pb=.5, cut_GeV=t) for t in CUTS]
    pred = predictions(table(rows, "top"), tree)
    assert np.all(pred["ref"][0] == 13.)
    assert np.all(pred["diff"][0] == 3.5)
    assert np.allclose(pred["diff"][1], 2.25*np.eye(8))
    assert np.all(pred["common_gap"][0] == 0.)
    rows[0]["pb"] += .1
    with pytest.raises(ValueError, match="recorded real"):
        table(rows, "top")


def test_joint_shape_uses_all_covariances():
    cfg = dict(process="top", start="30", stage="PS", degree="1", highest=".25")
    fits, c = [], []
    for mode in (0, 3):
        vals = (3., 10.) if not mode else (5., 9.)
        fits += [dict(cfg, mode=mode, low=k, high=h, intercept_pb=v, se_pb=2.)
                 for k, h, v in zip((30, 50), (50, "inf"), vals)]
        c += [dict(cfg, mode=mode, low_i=i, low_j=j, fit_cov_pb2=4 if i == j else -1.)
              for i, j in [(30, 30), (30, 50), (50, 50)]]
    expected = {}
    for key, val in {"tree": (14., 9.), "ref": (13., 10.), "diff": (1., -1.), "null": (0., 0.)}.items():
        v = np.zeros(8)
        v[2:4] = val
        expected[key] = v, np.zeros((8, 8))
    tests, rows = shape_checks("top", expected, fits, c)
    assert len(rows) == 10
    test = {r["target"]: r for r in tests if r["mode"] == "3-0"}
    assert test["diff"]["chi2"] == 0.
    d = np.array([2., -1.])
    assert test["null"]["chi2"] == pytest.approx(d @ np.linalg.solve([[8, -2], [-2, 8]], d))
    with pytest.raises(ValueError):
        read_fit(fits[:2], c[:2])
