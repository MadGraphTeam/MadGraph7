"""Independent checks for the paired kernel and infrared projection integrals."""
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_analysis as pa


def ledger(projection, n=41, seed=391):
    # Individual draws at unit Born coefficient. The two estimators of
    # T differ by a zero-mean fluctuation and a common component.
    rng = np.random.default_rng(seed)
    draw = rng.uniform(size=(n, pa.WIDTH))
    empty = np.zeros_like(draw)
    empty[:, 0] = rng.normal(size=n)
    common = rng.normal(size=draw.shape)*.02
    row = dict(R=draw, empty=empty)
    if projection:
        row.update(floor=.1*draw, mass=.03*draw, regulator=.02*draw, heavy_floor=.04*draw,
                   proj_F=.25*draw, keep_F=.27*draw, proj_X=.60*draw, keep_X=.63*draw,
                   proj_Y=.60*draw+common, keep_Y=.63*draw+common+.001,
                   positive_W=.65*draw+common, positive_F=.2*draw,
                   keep_defect=empty*0., proj_defect=empty*0.)
    else:
        row.update(F1=.25*draw, W1=.75*draw+common, F_survival=-.2*draw, W_survival=-.4*draw,
                   debit=.6*draw, running=.3*draw, bounded=.4*draw, defect=empty*0.)
        for i in range(9):
            # The stored contrast has already been divided by lambda^2.
            row[f"D{2**i}"] = .30*draw+common/(2**i)+.05*draw/(4**i)
        row["positive"] = row["bounded"] + row["D1"]
    return row


def raw(row):
    names = pa.PROJECTION if "mass" in row else pa.BOUNDS
    w = np.concatenate([row[k] for k in names], axis=-1)
    total = row['empty'] + (row['positive_W']+row['positive_F'] if 'mass' in row else row['positive'])
    signed = total.sum(1).mean()
    absolute = abs(total).sum(1).mean()
    z = np.vstack([w.sum(0), abs(w).max(0), w.T@w])
    return [f"{len(w)} {absolute} {signed}"] + [" ".join(map(str, r)) for r in z]


@pytest.mark.parametrize("projected", [True, False])
def test_correlations_survive_integration_and_cumulative_sum(projected):
    w = ledger(projected)
    y = pa.check_iteration(raw(w), projected)
    rows, tests = pa.report("top", y)
    assert len(rows) == 2*(pa.WIDTH-1)
    assert {r["min_pt"] for r in tests} == {2, 10, 30}
    for r in rows:
        first = pa.EDGES.index(r["low"])
        span = slice(first, None if r["cumulative"] else first+1)
        if projected:
            expected = w["keep_F"] + w["keep_Y"] - w["proj_F"] - w["proj_Y"]
            key = "sample_loss"
            assert r["sample_test"] == pytest.approx(.001*len(w["R"][0, span]))
            assert r["loss_pct"] == pytest.approx(5.)
            assert r["loss_pct_se"] < 5.e-7
            assert r["ordinary_floor"] == pytest.approx(.06*r["R"])
        else:
            expected = w["F1"]+w["W1"]-w["R"]
            key = "first_shift"
            assert r["analytic"] == pytest.approx(.30*r["R"])
            assert r["rich128"] == pytest.approx(-.05*r["R"]/(2*128**2))
        avg = expected[:, span].sum(1)
        assert r[key] == pytest.approx(avg.mean())
        assert r[key+"_se"] == pytest.approx(avg.std(ddof=1)/np.sqrt(len(avg)), abs=2.e-12)


@pytest.mark.parametrize("projected", [True, False])
def test_channel_sum_versus_unequal_iterations(projected, tmp_path):
    x = pa.check_iteration(raw(ledger(projected, 29)), projected)
    y = pa.check_iteration(raw(ledger(projected, 58, 333)), projected)
    ans = pa.merge([x, y], True)
    assert ans.n == 87
    np.testing.assert_allclose(ans.mean, (x.mean + 2*y.mean)/3, atol=1.e-14)
    np.testing.assert_allclose(ans.cov, (x.cov + 4*y.cov)/9, atol=1.e-14)
    total = pa.merge([x, y], False)
    np.testing.assert_allclose(total.mean, x.mean+y.mean)
    np.testing.assert_allclose(total.cov, x.cov+y.cov)
    f = tmp_path/"integrands.dat"
    f.write_text("\n".join(raw(ledger(projected, 29)) + raw(ledger(projected, 29, 184)))+"\n")
    assert pa.integration(f, 2, 29, projected).n == 58
    with pytest.raises(ValueError, match="draw count"):
        pa.integration(f, 2, 30, projected)
    with pytest.raises(ValueError, match="incomplete"):
        pa.integration(f, 3, 29, projected)


@pytest.mark.parametrize("n", ["empty", "D1", "defect", "proj_defect", "mass", "regulator", "floor", "keep_X"])
def test_signed_sum_and_local_checks_detect_missing_terms(n):
    projected = n not in ("empty", "D1", "defect")
    d = ledger(projected)
    d[n][5, 4] += .01
    with pytest.raises(ValueError):
        pa.check_iteration(raw(d), projected)


def test_corrupt_moments_are_refused():
    good = raw(ledger(True))
    for i in (1, 2, 3):
        bad = list(good)
        bad[i] = "nan " + bad[i].split(maxsplit=1)[1]
        with pytest.raises(ValueError, match="nonfinite"):
            pa.check_iteration(bad, True)
    with pytest.raises(ValueError, match="cannot merge"):
        pa.merge([pa.check_iteration(raw(ledger(p)), p) for p in (True, False)], True)
    with pytest.raises(ValueError, match="covariance"):
        pa.chi(np.ones(2), np.diag([-1., 2.]))
    assert pa.chi(np.array([4., 0.]), np.diag([2., 0.])) == pytest.approx((8., 1))


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("traced", [True, False])
def test_guard_provenance_and_probe_separation(enabled, traced):
    import support
    src = support.MARK+"\n"+support.TRACE_MARK+"\n"
    code = support.change(src, enabled, traced)
    meta = dict(support=enabled, trace=traced)
    pa.validate_variant(code, meta, False, enabled)
    with pytest.raises(ValueError, match="support"):
        pa.validate_variant(code, meta, False, not enabled)
    with pytest.raises(ValueError, match="trace"):
        pa.validate_variant(code, dict(meta, trace=not traced), False, enabled)
    if enabled or traced:
        with pytest.raises(ValueError):
            pa.validate_variant(code, meta, True, enabled)
    if enabled:
        with pytest.raises(ValueError, match="unmodified"):
            support.change(code, True)
        with pytest.raises(ValueError, match="support"):
            pa.validate_variant(src, meta, False, True)
    else:
        assert ("shower_floor(" not in code)
    if not enabled and not traced:
        book = {}
        pa.validate_variant(src, book, False, False)
        assert not book["support"] and not book["trace"]
