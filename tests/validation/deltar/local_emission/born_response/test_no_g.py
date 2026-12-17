"""Checks on the covariance and independent G-off samples."""
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from no_g import compare, joint, statistic
from reference_limit import read


def test_chi2_singular_covariance():
    chi, rank = statistic(np.array([1., 2., 0.]), np.array([[1., 2., 0.], [2., 4., 0.], [0., 0., 0.]]))
    assert rank == 1 and chi == pytest.approx(1.)
    with pytest.raises(ValueError, match="null component"):
        statistic(np.array([1., 0.]), np.ones((2, 2)))
    with pytest.raises(ValueError, match="without uncertainty"):
        statistic(np.array([0., 1.]), np.diag([1., 0.]))
    with pytest.raises(ValueError, match="indefinite"):
        statistic(np.array([0., 1.]), np.array([[1., 2.], [2., 1.]]))


@pytest.mark.parametrize("proc", ["dy", "higgs", "top"])
def test_archived_results_and_shared_recorder(proc):
    base = HERE.parents[4]/"dev/notes/amcatnlo_deltar/data"
    get = lambda k: read(base/("first_response_"+k+".csv"))
    controls, main, reg, tree = [get(k) for k in ("nog_moments", "moments", "regulator", "cuts")]
    result = list(compare(controls, main, reg, tree, proc))
    for r, ref in zip(result, [x for x in get("nog") if x["process"] == proc], strict=True):
        assert r["before_pct"]-r["shift_pct"] == pytest.approx(r["after_pct"])
        assert r["after_se"] == pytest.approx(float(ref["after_se"]))
    splits = get("nog_split") if proc == "top" else ()
    tests = list(joint(controls, main, reg, proc, splits))
    for r, ref in zip(tests, [x for x in get("nog_tests") if x["process"] == proc], strict=True):
        assert r["test"] == ref["test"] and r["rank"] == int(ref["rank"])
        assert float(r["chi2"]) == pytest.approx(float(ref["chi2"]))
    next(x for x in reg if x["process"] == proc)["to_zero"] = "1e8"
    with pytest.raises(ValueError, match="regulator moments"):
        list(joint(controls, main, reg, proc, splits))
