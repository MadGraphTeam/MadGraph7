"""Resolved Sudakov controls. Statistical checks use one row per Born state."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curvature as c
from scale_shower import driver


def data():
    r = np.random.default_rng(197)
    logs = c.LOGS
    k = r.gamma(10, .002, size=(500, len(logs))).cumsum(axis=1)
    mg = np.exp(-k)
    py = np.exp(-k-r.gamma(4, .001, size=k.shape).cumsum(axis=1))
    return logs, np.stack([k, mg, py], axis=1)


def test_moments_and_paired_error():
    logs, points = data()
    mean, cov = c.moments(logs, points)
    val = {name: (q, err) for name, q, err in c.series(mean, cov)}
    mg = points[:, 1]
    py = points[:, 2]
    # E(log S) and log E(S) differ for a mixture of Born kinematics.
    np.testing.assert_allclose(val['MG'][0], -np.log(mg.mean(axis=0)))
    assert np.max(abs(val['MG'][0]-val['intensity'][0])) > 1.e-5
    direct = py/py.mean(axis=0)-mg/mg.mean(axis=0)
    np.testing.assert_allclose(val['MG-PY'][1], np.cov(direct.T)/len(py), atol=1.e-17)
    assert val['MG-PY'][1][-1, -1] < val['PY'][1][-1, -1]/3


@pytest.mark.parametrize('source,value', [(0, -.2), (1, np.nan), (2, 1.1), (1, .1)])
def test_bad_values(source, value):
    logs, points = data()
    points[14, source, 1] = value
    with pytest.raises(ValueError):
        c.moments(logs, points)


@pytest.mark.parametrize('a', [-.4, 0., .9, 1., 1.3])
def test_curvature_with_single_logs(a):
    x = c.LOGS
    s = (8./3.)*.118/np.pi
    y = 2.3 - .11*x + s*a*x**2
    # Unequal, correlated errors.
    cov = np.minimum.outer(x, x)*.0001
    m = c.fit(x, y, cov, s)
    assert m['curvature'] == pytest.approx(a, abs=1.e-12)
    assert m['chi2'] < 1.e-20
    assert m['ndof'] == len(x)-3
    xx = np.array([x*0+1, x, x*x*s]).T
    ref = np.linalg.inv(xx.T @ np.linalg.inv(cov) @ xx)[2, 2]
    assert m['se']**2 == pytest.approx(ref)
    assert c.fit(x, y, cov, 2*s)['curvature'] == pytest.approx(a/2., abs=1.e-12)


def test_fixed_coupling_beams():
    for level in (2, 3, 4):
        src = driver(level)
        a = str(.118 * 2.**-level)
        assert src.count('alphaSvalue", "'+a+'"') == 2
        assert 'new BRFrozenPDF' in src or 'make_shared<BRFrozenPDF>' in src
        assert 'brState.q2 = 100. * 100.;' in src
        assert 'kv.first == "SpaceShower:pT0Ref" ? " force = "' in src


def test_curvature_uses_colour_and_resolves_leading_power():
    logs, obs = data()
    avg, cov = c.moments(logs, obs)
    args = ('run', 'dy', 3, logs, avg, cov)
    dy, d = c.document_one(*args)
    gg, g = c.document_one('run', 'higgs', 3, logs, avg, cov)
    weak, w = c.document_one('run', 'dy', 4, logs, avg, cov)
    assert len(dy) == len(c.WINDOWS)*len(c.TESTS)
    assert gg[0]['se'] == pytest.approx(dy[0]['se']*4/9)
    assert weak[0]['se'] == pytest.approx(2*dy[0]['se'])
    assert d[0]['LL'] == pytest.approx(w[0]['LL']*2)
    assert g[0]['LL'] == pytest.approx(.118/8*6/np.pi)


def test_deep_window_is_light_dy_only():
    assert c.window('dy', 20000.)[-1] == 9.5
    assert c.window('higgs', 25000.)[-1] == 7.5
    with pytest.raises(ValueError):
        c.window('jet', 25000.)
    assert 5000.*np.exp(-c.window('dy', 5000.)[-1]) >= 10.


def test_illegal_fit_rejected():
    with pytest.raises(ValueError):
        c.fit(c.LOGS[:3], np.zeros(3), np.eye(3), 1.)
    with pytest.raises(ValueError):
        c.fit(c.LOGS, np.zeros(len(c.LOGS)), np.eye(len(c.LOGS)), -1.)
    with pytest.raises(np.linalg.LinAlgError):
        c.fit(c.LOGS, np.zeros(len(c.LOGS)), np.ones((len(c.LOGS),)*2), 1.)
    with pytest.raises(ValueError):
        c.log_transform(np.array([0., 0., 1.]), np.eye(3))


def test_readback_and_wrong_grid(tmp_path):
    logs, obs = data()
    avg, cov = c.moments(logs, obs)
    c.write(tmp_path/'first_curvature_inputs.csv', [dict(run='run', process='dy', level=3)])
    rows = [dict(run='run', source=c.SOURCES[i//len(logs)], L=logs[i % len(logs)],
                 mean=avg[i], cov=' '.join(map(str, cov[i]))) for i in range(len(avg))]
    f = tmp_path/'first_curvature_moments.csv'
    c.write(f, rows)
    c.review(tmp_path)
    ref = c.document_one('run', 'dy', 3, logs, avg, cov)[0][0]
    out = c.table(tmp_path/'first_curvature_fits.csv')[0]
    assert float(out['curvature']) == ref['curvature']
    rows[2]['L'] = rows[1]['L']
    c.write(f, rows)
    with pytest.raises(ValueError):
        c.review(tmp_path)
