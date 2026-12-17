"""Regression tests for the H+j integration ledger."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import weighted_moments as probe
from probe import replace


def iteration(data):
    mean = data.mean(0).reshape(7, 9)
    ab = np.abs(data.reshape(len(data), 7, 9)[:, [3, 4, 6]]).sum() / len(data)
    sg = mean[[3, 4, 6]].sum()
    raw = np.vstack((data.sum(0), np.abs(data).max(0), data.T@data))
    return [f"{len(data)} {ab} {sg}"] + [" ".join(map(str, line)) for line in raw]


@pytest.fixture
def draws():
    rng = np.random.default_rng(13055)
    data = rng.normal(size=(120, 7, 9))
    data[:, 6, 1:] = 0
    # Pointwise W+F=Y+F0 plus a small residual, strongly correlated.
    data[:, 4] = data[:, 2] + data[:, 1] - data[:, 3] + .01*data[:, 4]
    return data.reshape(len(data), -1)


def test_paired_covariance(draws):
    obs = probe.read_iteration(iteration(draws))
    matrix = probe.matrices((30, 50, 75, 100), False)
    x, cov = obs.projection(matrix["rem"], .5)
    parts = draws.reshape(-1, 7, 9)
    raw = 8*(parts[:, 4] + parts[:, 3] - parts[:, 1] - parts[:, 2])
    expect = np.column_stack((raw[:, 3:6], raw[:, 6:].sum(axis=1)))
    np.testing.assert_allclose(x, expect.mean(0), atol=1e-12)
    np.testing.assert_allclose(cov, np.cov(expect.T)/len(draws), atol=1e-13)
    # Treating the individual entries as independent loses the cancellation.
    assert cov.trace()*1000 < sum(obs.projection(matrix[k], .5)[1].trace()
                                  for k in ("w", "f", "y", "f0"))


def test_decomposition(draws):
    obs = probe.read_iteration(iteration(draws))
    m = probe.matrices(probe.CUTS, True)
    np.testing.assert_array_equal(m["rx"]+m["xy"]+m["rem"], m["full"])
    np.testing.assert_array_equal(m["rem_f"]+m["rem_w"], m["rem"])
    np.testing.assert_array_equal(m["first"]+m["rem"], m["full"])
    np.testing.assert_array_equal(m["w"]+m["f"], m["full"])
    np.testing.assert_allclose(obs.projection(m["rx"], 1)[0][-1], draws[:, 8].mean())
    np.testing.assert_allclose(obs.projection(m["rx"], 1)[0][0], draws[:, 1:9].sum(1).mean())


def test_repeated_iterations(tmp_path, draws):
    path = tmp_path/"integrands.dat"
    path.write_text("\n".join(iteration(draws)*2))
    single = probe.read_iteration(iteration(draws))
    twice = probe.read_moments(path, 2)
    np.testing.assert_allclose(twice.mean, single.mean)
    np.testing.assert_allclose(twice.covariance, single.covariance/2)
    assert twice.n == 2*len(draws)
    with pytest.raises(ValueError, match="incomplete"):
        probe.read_moments(path, 3)


def test_damage(draws):
    for bad in ["1 1 1", "120 nan 0", "120 3 4", "120 1 .9"]:
        with pytest.raises(ValueError):
            probe.read_iteration([bad] + iteration(draws)[1:])
    for i, j in [(1, 3), (3, 3), (3, 4)]:
        damaged = iteration(draws)
        row = damaged[i].split()
        row[j] = "100000"
        damaged[i] = " ".join(row)
        with pytest.raises(ValueError):
            probe.read_iteration(damaged)
    draws[:, -1] += 1
    with pytest.raises(ValueError, match="empty-state"):
        probe.read_iteration(iteration(draws))


def test_analysis(tmp_path, draws):
    (tmp_path/"integrands.dat").write_text("\n".join(iteration(draws)))
    (tmp_path/"provenance.json").write_text(json.dumps(dict(iterations=1, seed=8, level=5,
        points=len(draws), export="example")))
    tree = HERE.parent / "real_control/higgs/results_prod.csv"
    rows, tests, cov = probe.analyse([tmp_path], tree)
    assert len(rows) == 12 and len(tests) == 3
    assert len(cov) == 16*(len(probe.VECTORS)+2)
    for row in rows:
        assert row["control"] == pytest.approx(row["tree"] + row["rem"])
        assert row["coef"] == pytest.approx(32*row["rem"])
    with pytest.raises(ValueError, match="repeated seed"):
        probe.analyse([tmp_path, tmp_path], tree)


def test_source_guard():
    assert replace("abc", "b", "x") == "axc"
    for v in ("acc", "abbc"):
        with pytest.raises(ValueError):
            replace(v, "b", "x")


def test_repeat_pool():
    import repeats
    s = (.125, np.array([2., 0.]), np.eye(2), np.zeros(2), np.array([20, 25]))
    t = (.125, np.array([1., 1.]), 4*np.eye(2), np.zeros(2), np.array([32, 50]))
    lam, v, c, _, counts = repeats.pool([(100, s), (300, t)])
    assert lam == .125
    np.testing.assert_allclose(v, [1.25, .75])
    np.testing.assert_allclose(c, np.eye(2)*37/16)
    np.testing.assert_equal(counts, [52, 75])
    with pytest.raises(ValueError):
        repeats.pool([(100, s), (300, (.25, *t[1:]))])


def test_repeated_seeds_and_files():
    import repeats
    one = ([dict(seed=1, tag="one", lhe="x")], [dict(seed=3)])
    two = ([dict(seed=2, tag="two", lhe="y")], [dict(seed=4)])
    repeats.independent([one, two])
    for i in (0, 1):
        for field, x in one[i][0].items():
            sample = [[dict(r[0])] for r in two]
            sample[i][0][field] = x
            with pytest.raises(ValueError, match="non-independent"):
                repeats.independent([one, sample])
