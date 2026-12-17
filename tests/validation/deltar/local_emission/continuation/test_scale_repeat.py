"""Check paired differences and pooling across independent signed samples."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scale_repeat as sr


def test_four_samples():
    c = np.array([[3., -1.], [-1., 2.]])
    samples = [(np.array(x), (i+1)*c)
               for i, x in enumerate(([10., 8.], [14., 8.], [12., 9.], [13., 6.]))]
    data = {name: (cols, score) for name, cols, score in
            sr.contrasts(samples, [10, 20, 30, 20])}
    assert len(data) == 6
    d, score = data["change"]
    np.testing.assert_allclose(d["delta"], [-3., -3.])
    np.testing.assert_allclose(d["delta_se"], np.sqrt(10.*c.diagonal()))
    assert d["ratio"] == ["", ""]
    assert score["rank"] == 2
    assert score["chi2"] == pytest.approx(d["delta"] @ np.linalg.solve(10.*c, d["delta"]))
    pooled, _ = data["pooled"]
    np.testing.assert_allclose(pooled["ref"], [11.5, 8.75])
    np.testing.assert_allclose(pooled["cand"], [13.5, 7.])
    np.testing.assert_allclose(pooled["ref_se"]**2, (.25**2+3*.75**2)*c.diagonal())
    np.testing.assert_allclose(pooled["cand_se"]**2, 1.5*c.diagonal())
    with pytest.raises(ValueError):
        list(sr.contrasts(samples[:3], [2, 3, 4]))


def test_shared_normalisation():
    base = (np.array([4., 7.]), np.outer([.4, .7], [.4, .7]))
    entries = list(sr.contrasts([base]*4, [50]*4))
    for _, fields, score in entries:
        np.testing.assert_allclose(fields["delta"], 0.)
        assert score["rank"] == 1 and score["chi2"] == 0.
