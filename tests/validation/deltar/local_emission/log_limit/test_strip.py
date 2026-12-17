from pathlib import Path
import gzip
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import strip as s
import strip_probe as p


def test_instrument_real_source():
    src = (HERE.parents[4]/'Template/NLO/SubProcesses/deltar_local.f').read_text()
    result = p.instrument(p.patch.patch_local(src))
    assert result.count('probe_raw(v,lo:hi,p,ib)') == 1
    assert 'probe_g(v,p),probe_coord(:,p),probe_raw(v,a,p,ib)' in result
    assert max(map(len, result.splitlines())) <= 132


def test_map_and_threshold():
    x = np.array([[.5, .02]])
    q = np.array([1300.])
    y, z = 4.e-7, .3
    t = q[0]*(1.-z)*np.sqrt(y/z)
    m = np.array([[0., 2., 1., 1., 2., t, .1], [0., 1., 1., 1., 2., t*np.sqrt(1-y), .2]])
    a = np.array([[y, z, .1], [y, z, .2]])
    assert s.validate(q, x, m, a) < 1.e-12
    assert t <= s.maximum(q, x).max() <= s.ECM*np.sqrt(s.EPS)
    m[0, 5] *= 1.001
    with pytest.raises(ValueError, match='wrong ISR'):
        s.validate(q, x, m, a)
    a[1, 1] = .01
    with pytest.raises(ValueError, match='chart'):
        s.validate(q, x, m, a)
    with pytest.raises(ValueError, match='Born'):
        s.maximum(q, np.zeros_like(x))


def test_competition_same_site_and_empty():
    row = np.array([0, 0, 0, 1, 3])
    site = np.array([1, 1, 3, 1, 2])
    k = np.array([.2, .1, .4, .6, .35])
    np.testing.assert_allclose(s.survival(2, row, site, k), [[.42, .4], [1., .65]])
    k[1] = .95
    with pytest.raises(ValueError, match='site mass'):
        s.survival(2, row, site, k)
    np.testing.assert_array_equal(s.survival(1, row[:0], site[:0], k[:0]), [[1., 1.]])


def test_fixed_cut_restriction(monkeypatch):
    # First and second marks belong to the same removed ISR site. Keep
    # an FSR site with zero coordinates and an ISR site right at epsilon.
    m = np.array([[0, 1, 1, 1, 1, 2, .1], [0, 1, 1, 1, 1, 2, .3],
                  [0, 1, 1, 2, 3, 3, .5], [0, 1, 2, 3, 2, 3, .1]])
    a = np.array([[.4e-6, .3, .3], [.4e-6, .3, .5], [0, 0, .6], [.5e-6, .6, .2]])
    g = np.array([1., 2.])
    monkeypatch.setattr(s, 'CUTS', g)
    sv = np.array([[[.3, .5], [.9, .9]]])
    ex = np.array([[[.9, .5], [.1, .1]]])
    rows = list(s.measure(1, m, a, g, sv, ex))
    assert rows[0][:3] == ('bounded', 1., 2)
    np.testing.assert_allclose(np.array(rows[0][3:]).ravel(), [.6, .7, .2])
    np.testing.assert_allclose(np.array(rows[2][3:]).ravel(), [.44, .6, .4])
    assert rows[1][2] == rows[3][2] == 0
    np.testing.assert_array_equal(rows[1][3], rows[1][4])
    with pytest.raises(AssertionError):
        list(s.measure(1, m, a, g, sv+.05, ex))


def test_raw_join(tmp_path):
    a = tmp_path/'in.gz'
    with gzip.open(a, 'wt') as f:
        f.write('EV id2\nMK 1 1 1 2 4 1.5 .1 2 .25 .3 .2\nEV id1\n')
    rows = np.array([[1., 1., 1., 1., 2., 1.5, .1]])
    np.testing.assert_array_equal(s.read_extra(a, ['id1', 'id2'], rows), [[.25, .3, .2]])
    rows[0, 4] = 1
    with pytest.raises(ValueError, match='misaligned'):
        s.read_extra(a, ['id1', 'id2'], rows)
