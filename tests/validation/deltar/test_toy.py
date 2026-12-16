"""Tests for the MC@NLO-Delta_r two-leg toy validation (toy.py).

Run:  python -m pytest -q MadGraph7/tests/validation/deltar/test_toy.py
Reference numbers are quoted from MCatNLO_Delta_toy_model_v009.pdf and
dev/notes/amcatnlo_deltar.
"""

import json
import math
import os
import sys

import numpy as np
import pytest
from scipy.integrate import quad

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy  # noqa: E402

N = 32  # quadrature order for tests


@pytest.fixture(scope="module", params=[0.1, 0.3])
def setup(request):
    m = toy.Model(request.param)
    return m, toy.AuxLaw(m, N)


@pytest.fixture(scope="module")
def setup01():
    m = toy.Model(0.1)
    return m, toy.AuxLaw(m, N)


def test_multiplicity_closed_form():
    m = toy.Model(0.3)
    for T, c in ((1.0, 0.01), (0.3, 0.05), (0.7, 0.25), (0.02, 0.01), (0.005, 0.01)):
        U = min(T, 1 - c)
        ref = m.a * quad(lambda t: math.log(1 / (t + c)) / t, c, U, epsabs=1e-14)[0] if U > c else 0.0
        assert abs(float(m.n(T, c)) - ref) < 1e-12


def test_measure_and_first_emission_normalisation(setup):
    """Unit-square measure; Table 8.1: P(empty) + sum_i int dP_i^first = 1; eq. (152)."""
    m, _ = setup
    t1, t2, w = toy.build_nodes(m, None, N)
    K = m.kin(t1, t2)
    W = w / K["x"]
    assert abs(W.sum() - 1) < 1e-12
    first = sum(np.dot(W, K["res"][i] * K["k"][i]) for i in (0, 1))
    assert abs(first + m.p_empty - 1) < 1e-10
    eq152 = sum(np.dot(W, K["res"][i] * m.a / (t1, t2)[i] * K["dl"]) for i in (0, 1))
    ref = {0.3: 1.196089911, 0.1: 1.423642730}[m.a]
    assert abs(eq152 - ref) < 2e-9
    assert m.p_empty == pytest.approx({0.3: 1.35544e-25, 0.1: 5.13681e-9}[m.a], rel=1e-5)


def test_table_6_2_and_6_1(setup):
    m, aux = setup
    rows = toy.negative_fractions(m, aux, N, rs=(1.0,))
    get = lambda p, ch, c: next(r for r in rows if r["prescription"] == p and r["choice"] == ch and r["cls"] == c)
    ref = {0.3: dict(mc_sep_JH=0.9880136, mc_sep_JS=2.3754386, d_IH=0.0704440, d_sum_JH=0.1032982,
                     d_sep_JH=0.3666366, fH_sep=40.3932, fH_sum=15.9026),
           0.1: dict(mc_sep_JH=0.3293379, mc_sep_JS=2.1090350, d_IH=0.0210210, d_sum_JH=0.0597912,
                     d_sep_JH=0.2124423, fH_sep=45.0525, fH_sum=32.4213)}[m.a]
    assert get("mcatnlo_summed", "ordinary", "H")["J"] == pytest.approx(m.aB / 2, abs=1e-12)
    assert get("mcatnlo_separate", "ordinary", "H")["J"] == pytest.approx(ref["mc_sep_JH"], abs=1e-7)
    assert get("mcatnlo_separate", "ordinary", "S")["J"] == pytest.approx(ref["mc_sep_JS"], abs=1e-7)
    assert get("delta_summed", "ordinary", "H")["I"] == pytest.approx(ref["d_IH"], abs=1e-7)
    assert get("delta_summed", "ordinary", "H")["J"] == pytest.approx(ref["d_sum_JH"], abs=1e-7)
    assert get("delta_separate", "ordinary", "H")["J"] == pytest.approx(ref["d_sep_JH"], abs=1e-7)
    assert 100 * get("delta_separate", "ordinary", "H")["f"] == pytest.approx(ref["fH_sep"], abs=1e-4)
    assert 100 * get("delta_separate", "redistributed", "H")["f"] == pytest.approx(ref["fH_sum"], abs=1e-4)


def test_table_8_2_and_6_3_at_a01(setup01):
    """Inclusive (sect. 8) and joint (sect. 5) integrals at a = 0.1, incl. empty and below-cutoff."""
    m, aux = setup01
    rows = toy.negative_fractions(m, aux, N)
    get = lambda p, ch, r, c: next(x for x in rows if x["prescription"] == p and x["choice"] == ch
                                   and x["r"] == r and x["cls"] == c)
    for ch, jmi, f in (("ordinary", 1.59195e-10, 3.7904e-9), ("redistributed", 1.39131e-10, 3.3126e-9)):
        s8 = get("sec8_full", ch, 1.0, "nonempty")
        assert s8["I"] == pytest.approx(2.0999999893, abs=2e-10)
        assert s8["J_minus_I"] == pytest.approx(jmi, rel=1e-4)
        assert 100 * get("sec8_full", ch, 1.0, "all")["f"] == pytest.approx(f, rel=1e-4)
        assert get("sec8_full", ch, 1.0, "resolved_H+S1")["J_minus_I"] == 0.0  # all from t_i <= t0
        assert get("v009_sec5_joint", ch, None, "nonempty")["J_minus_I"] == pytest.approx(jmi, rel=1e-4)
    assert get("sec8_full", "ordinary", 1.0, "empty_S")["I"] == pytest.approx(1.06793e-8, rel=1e-5)
    assert get("v009_sec5_joint", "ordinary", None, "below_cutoff_H")["I"] == pytest.approx(-6.080e-11, rel=1e-3)


def test_deltar_absolute_weight_identities(setup):
    """r = 1 equals the sect. 8 absolute integral on the same pairs; J is linear in r."""
    m, aux = setup
    rows = toy.negative_fractions(m, aux, N)
    for ch in toy.CHOICES:
        get = lambda p, r, c: next(x for x in rows if x["prescription"] == p and x["choice"] == ch
                                   and x["r"] == r and x["cls"] == c)
        J = {r: get("deltar", r, "nonempty")["J"] for r in toy.R_VALUES}
        assert J[1.0] == pytest.approx(get("sec8_full", 1.0, "nonempty")["J"], rel=1e-13)
        assert J[0.5] == pytest.approx(0.5 * (J[0.0] + J[1.0]), rel=1e-13)
        for r in toy.R_VALUES:
            assert get("deltar", r, "nonempty")["I"] == pytest.approx(m.sigma_tot - m.p_empty * aux.mean, abs=1e-9)
        # r = 0 resolved H is the separate-sector MC@NLO-Delta H class
        sep = next(x for x in rows if x["prescription"] == "delta_separate" and x["choice"] == ch and x["cls"] == "H")
        assert get("deltar", 0.0, "resolved_H")["J"] == pytest.approx(sep["J"], abs=1e-9)
        assert abs(get("deltar", 1.0, "resolved_S1")["J_minus_I"]) < 1e-14


def test_transfer_against_explicit_auxiliary_grid(setup):
    """z'-integrated d from the sorted law equals a brute-force sum over z' nodes."""
    m, aux = setup
    pts = np.array([[1e-5, 0.3], [2e-6, 0.6], [0.05, 0.2], [0.2, 0.25], [3e-6, 0.9]])
    K = m.kin(pts[:, 0], pts[:, 1])
    for ch in toy.CHOICES:
        D = toy.transfer(m, aux, K, ch, "min")
        for i in (0, 1):
            h, k = toy.m_h(K, ch, i), K["k"][i]
            s = k[:, None] * aux.sig[None, :]
            d = np.where(h[:, None] * s < 0, np.sign(h)[:, None] * np.minimum(np.abs(h)[:, None], np.abs(s)), 0.0)
            brute = np.where(K["res"][i], d @ aux.wt, 0.0)
            assert np.allclose(D[i], brute, rtol=1e-12, atol=1e-300)


def test_closure_and_controlled_transfer(setup):
    """r = 0 decomposed path reproduces direct Delta; formula == explicit events; linear in r."""
    m, aux = setup
    for v in (0.02, 0.1, 0.5, 1.0):
        out, parts = toy.cumulants(m, aux, v / 2, N)
        for o in ("Y", "Z"):
            for ch in toy.CHOICES:
                assert out[f"deltar_{ch}_r0"][o] == pytest.approx(out["delta"][o], abs=1e-10)
                o0, o5, o1 = (out[f"deltar_{ch}_r{r:g}"][o] for r in toy.R_VALUES)
                assert o5 == pytest.approx(0.5 * (o0 + o1), abs=1e-13)
                for nm in (f"deltar_{ch}_r1", f"sec8_full_{ch}"):
                    p = parts[nm][o]
                    assert p["delta_formula"] == pytest.approx(p["decomposed_minus_delta_r0"], abs=1e-12)
        if v == 1.0:
            for nm, val in out.items():
                assert val["Y"] == pytest.approx(m.sigma_tot, abs=1e-10), nm  # total rate unchanged
                assert val["Z"] == 0.0


def test_table_6_5(setup):
    m, aux = setup
    _, parts = toy.cumulants(m, aux, 0.01, N)
    ref = {0.3: {"mcatnlo": (0.0064614, -0.0165572), "delta": (0.0062635, -0.0000218)},
           0.1: {"mcatnlo": (0.2963146, -0.0084950), "delta": (0.2933485, -0.0008172)}}[m.a]
    for nm, (S, H) in ref.items():
        assert parts[nm]["Y"]["S"] == pytest.approx(S, abs=6e-8)
        assert parts[nm]["Y"]["H"] == pytest.approx(H, abs=6e-8)


@pytest.mark.parametrize("a", [0.3, 0.1, 0.03, 0.01, 0.001])
def test_table_8_3_and_6_6(a):
    m = toy.Model(a)
    s = toy.shifts_at(m, toy.AuxLaw(m, N), 0.5, N)
    for obs, key in (("Y>v", "Y>0.5"), ("Z>v", "Z>0.5")):
        for ch in toy.CHOICES:
            assert s[f"sec8_full_{ch}"][obs] / a ** 2 == pytest.approx(toy.PAPER["table_8_3"][key][a], abs=6e-6)
            assert s[f"deltar_{ch}_r0.5"][obs] == pytest.approx(0.5 * s[f"deltar_{ch}_r1"][obs], rel=1e-12)
            assert s[f"deltar_{ch}_r0"][obs] == 0.0
        assert s["delta_minus_mcatnlo"][obs] / a ** 2 == pytest.approx(toy.PAPER["table_6_6"][key][a], abs=6e-6)


def test_design_table_a01(setup01):
    m, aux = setup01
    s = toy.shifts_at(m, aux, 0.5, N)
    ref = toy.PAPER["design_a0.1"]
    for nm, key in (("sec8_full_ordinary", "sec8_full"), ("deltar_ordinary_r1", "deltar_r1_ordinary"),
                    ("deltar_redistributed_r1", "deltar_r1_redistributed")):
        assert s[nm]["Y>v"] / m.a ** 2 == pytest.approx(ref[key][0], abs=6e-7)
        assert s[nm]["Z>v"] / m.a ** 2 == pytest.approx(ref[key][1], abs=6e-7)


def test_small_coupling_limit():
    lim = toy.limit_coeffs(toy.Model(0.1), 0.25, N)
    assert lim["sec8_full_ordinary"]["Y>v"] == pytest.approx(-0.07741, abs=6e-6)
    assert lim["sec8_full_redistributed"]["Z>v"] == pytest.approx(-0.08673, abs=6e-6)
    assert lim["delta_minus_mcatnlo"]["Y>v"] == pytest.approx(-0.164377, abs=1e-6)  # eq. (107)
    m = toy.Model(0.001)
    s = toy.shifts_at(m, toy.AuxLaw(m, N), 0.5, N)
    for nm in ("deltar_ordinary_r1", "deltar_redistributed_r1", "sec8_full_ordinary"):
        for obs in ("Y>v", "Z>v"):
            assert s[nm][obs] / m.a ** 2 == pytest.approx(lim[nm][obs],
                                                          rel=0.02)


def test_run_quick(tmp_path):
    s = toy.run(str(tmp_path), n=16, quick=True)
    for f in ("spectra.csv", "cumulative.csv", "negative_fractions.csv", "scaling.csv", "summary.json"):
        assert (tmp_path / f).stat().st_size > 0
    assert json.loads((tmp_path / "summary.json").read_text())["parameters"]["t0"] == 1e-6
    assert s["spectra"]["0.1"]["closure"]["r0_vs_delta_abs"] < 1e-8
