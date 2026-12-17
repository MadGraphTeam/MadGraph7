"""Unit tests of the born-response tools. Run: python3 -m pytest -q test_born_response.py
Data-dependent tests skip when the local samples are absent."""
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scale_law as sl  # noqa: E402
from br_analyse import Sample  # noqa: E402

ROOT = HERE.parents[5]
D4 = ROOT / 'local_radiation/ref_limit/data/top_d4.lhe'
BORN = ROOT / 'local_radiation/born_response/data/top_born.lhe'


def test_bounds_top_like():
    smin, smax = sl.scale_bounds(250.)
    assert smin == pytest.approx(25.) and smax == pytest.approx(250.)
    smin, smax = sl.scale_bounds(10.)  # floors: smin >= 3, smax >= smin + 3
    assert smin == pytest.approx(3.) and smax == pytest.approx(10.)
    smin, smax = sl.scale_bounds(2.)
    assert smin == pytest.approx(3.) and smax == pytest.approx(6.)


def test_damping_inverse_and_survival():
    u = np.linspace(0, 1, 101)
    assert np.allclose(sl.emscafun(sl.damping_inv(u)), u)
    rng = np.random.default_rng(1)
    q = sl.native_scale(rng.random(400000), 20., 200.)
    for t in (10., 20., 50., 110., 150., 199., 250.):
        assert np.mean(q > t) == pytest.approx(float(sl.damping_survival(t, 20., 200.)), abs=3e-3)
    assert sl.damping_survival(19., 20., 200.) == 1. and sl.damping_survival(201., 20., 200.) == 0.


def test_recover_u_roundtrip():
    u = np.array([1e-4, 0.3, 0.5, 0.9])
    assert np.allclose(sl.recover_u(sl.native_scale(u, 7., 70.), 7., 70.), u)


def test_dipole_cap_massless_and_massive():
    # massless back-to-back pair of mass 100: bound = 50
    assert sl.dipole_cap([0, 0, 50, 50], [0, 0, -50, 50], 0., 0.) == pytest.approx(50.)
    # massive radiator at threshold: no phase space
    assert sl.dipole_cap([0, 0, 0, 173.], [0, 0, 0, 0.0], 173., 0.) == pytest.approx(0.)


def _events(path, n):
    with open(path) as f:
        k = 0
        for line in f:
            if line.strip() != '<event>':
                continue
            h = next(f).split()
            parts = [next(f).split() for _ in range(int(h[0]))]
            tag, sc = 0, {}
            for l2 in f:
                if l2.startswith('#aMCatNLO'):
                    tag = int(l2.split()[1])
                if '<scales' in l2:
                    for kv in l2.replace('>', ' ').split()[1:]:
                        if '=' in kv:
                            a, b = kv.split('=')
                            sc[a] = float(b.strip("'"))
                if l2.strip() == '</event>':
                    break
            yield float(h[3]), parts, tag, sc
            k += 1
            if k >= n:
                return


@pytest.mark.skipif(not D4.exists(), reason='d4 S sample absent')
def test_d4_s_events_follow_native_law():
    """S events of the lambda = 1/16 sample: ISR scales = SCALUP within the
    damped range [0.1, 1] H_T/2, FSR scales = min(SCALUP, dipole cap)."""
    n = 0
    for scal, parts, tag, sc in _events(D4, 3000):
        if tag != 1:
            continue
        p = [np.array([float(x) for x in q[6:10]]) for q in parts]
        ids = [int(q[0]) for q in parts]
        # Incoming partons massless at fixed s-hat and rapidity (MG's Born
        # momenta; the LHE puts light quarks on a 0.33 GeV shell).
        e, pz = p[0][3] + p[1][3], p[0][2] + p[1][2]
        rs, y = np.sqrt(e * e - pz * pz), 0.5 * np.log((e + pz) / (e - pz))
        s1 = 1. if p[0][2] > 0 else -1.
        p[0][2:4] = [s1 * 0.5 * rs * np.exp(s1 * y), 0.5 * rs * np.exp(s1 * y)]
        p[1][2:4] = [-s1 * 0.5 * rs * np.exp(-s1 * y), 0.5 * rs * np.exp(-s1 * y)]
        mass = [173. if abs(i) == 6 else 0. for i in ids]
        ht2 = sum(np.hypot(np.hypot(q[0], q[1]), m) for q, m in zip(p[2:], mass[2:])) / 2
        smin, smax = sl.scale_bounds(ht2)
        assert smin * (1 - 1e-6) <= scal <= smax * (1 + 1e-6)
        for k, v in sc.items():
            if not k.startswith('scalup_'):
                continue
            i, j = map(int, k[7:].split('_'))
            want = scal if i <= 2 else min(scal, sl.dipole_cap(p[i - 1], p[j - 1], mass[i - 1], mass[j - 1]))
            assert v == pytest.approx(want, rel=2e-7, abs=1e-6)  # 8-digit LHE
        n += 1
    assert n > 1000


@pytest.mark.skipif(not BORN.exists(), reason='Born sample absent')
def test_born_scalup_is_reference_scale():
    """Born-only (LO) events carry SCALUP = max(global_ref_scale, 3) = H_T/2 for tt."""
    for scal, parts, tag, sc in _events(BORN, 2000):
        p = [np.array([float(x) for x in q[6:11]]) for q in parts]
        ht2 = sum(np.hypot(np.hypot(q[0], q[1]), q[4]) for q in p[2:]) / 2
        assert scal == pytest.approx(ht2, rel=2e-7)


def _write(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_sample_coefficients_synthetic():
    """Two Born events (w = 2 pb * lambda^2) with known records; analytic-u
    weights and unit weights reproduce hand-computed coefficients."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        lam2 = (2. ** -4) ** 2
        _write(out / 'x.csv', ['ievt', 'isorh', 'w_lhe'], [[0, 1, 2 * lam2], [1, 1, 2 * lam2]])
        evt_h = ['ievt', 'id1', 'id2', 'muf', 'ref', 'smin', 'smax', 'u', 'q', 'mpair', 'ypair']
        _write(out / 'x.evt.csv', evt_h, [[0, 21, 21, 200, 200, 20, 200, 1, 200, 400, 0],
                                          [1, 2, -2, 200, 100, 10, 100, 1, 100, 400, 0]])
        rec_h = ['ievt', 'kind', 't', 'ptpair', 'in1', 'in2', 'a', 'b', 'ptemit', 'global', 'forced']
        _write(out / 'x.rec.csv', rec_h, [[0, 1, 110., 40., 21, 21, 21, 21, 40., -1, 0],
                                          [0, 2, 15., 15., 21, 21, 6, 21, 15., 0, 0],
                                          [1, 1, 55., 60., 2, 21, 2, 21, 60., -1, 0],
                                          [1, 1, 5., 3., 21, -2, 21, 21, 3., -1, 1]])
        s = Sample(out, 'x', 'top', 4, 0.118)
        assert s.rb and s.nforced == 1
        m, _ = s.coef(s.selections()['all'], 30.)
        want = 0.5 * 2 * (float(sl.damping_survival(110., 20., 200.)) + float(sl.damping_survival(55., 10., 100.)))
        assert m == pytest.approx(want)
        m, _ = s.coef(s.selections()['FSR'], 10.)
        assert m == pytest.approx(0.5 * 2 * 1.)
        m, _ = s.coef(s.selections()['all'], 30., omega=None)
        assert s.born()[0] == pytest.approx(2.)
