"""Independent checks of the density error bound and its sample covariance."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from density_analysis import crossing, parse, sha


def test_crossing_independent_replicas():
    # One site type, Poisson mean g, unscreened K/g=3.1. Average the
    # paired estimator by summing the full count distributions. The
    # same-list version is identically zero: the first site saturates.
    g, ratio = .77, 3.1
    n = np.arange(27)
    weight = np.array([math.exp(-g)*g**int(i)/math.factorial(int(i)) for i in n])
    jumps = n[:, None]*np.array([0., ratio, ratio-1, ratio-2, 0.])
    jumps[0, 0] = 1.
    a, b = np.meshgrid(n, n)
    data = np.stack([jumps[a.ravel()], jumps[b.ravel()]], axis=1)[:, :, None, :]
    values = crossing(data)
    mean = {k: float(np.outer(weight, weight).ravel()@v[:, 0]) for k, v in values.items()}
    assert mean['one_to_two'] == pytest.approx(g*math.exp(-g))
    assert mean['limit1'] == pytest.approx((ratio-1)*g*math.exp(-g))
    assert mean['limit2'] == pytest.approx((ratio-2)*g*math.exp(-g))
    assert mean['limit4'] == 0.
    for d in [1, 2, 4]:
        assert mean['limit'+str(d)] >= math.exp(-min(d, ratio)*g)-math.exp(-ratio*g)
    assert (jumps[:, 0]*jumps[:, 2]).sum() == 0.


@pytest.mark.parametrize("bad", ["nonfinite","negative","screen","wrong_shape","cut","ordering"])
def test_invalid_rates(bad):
    good = np.array([[.5, 2., .4, .2, 0.], [.8, 1., .2, 0., 0.]])
    x = np.tile(good, (1, 2, 1, 1))
    crossing(x)
    if bad == "nonfinite":
        x[0,0,0,2] = np.inf
    if bad == "negative":
        x[0,1,1,1] = -.1
    if bad == "screen":
        x[0,0,1,0] = 1.1
    if bad == "wrong_shape":
        x = x[:,0]
    if bad == "cut":
        x[0,1,1,0] = .3
    if bad == "ordering":
        x[0,1,0,2] = 3.
    with pytest.raises(ValueError):
        crossing(x)


def test_join_and_coverage(tmp_path):
    p = tmp_path/"SubProcesses"/"channel"
    p.mkdir(parents=True)
    f = p/"data"
    event = p/"events.lhe"
    event.write_text("lhe")
    grid = np.array([0., 2., 400.])
    def setup(rows):
        f.write_text("TGRID 0. 2. 400.\nEV 1 x\n"+rows+"END\n")
        info = dict(group="channel", name="data", drp=sha(f), events=sha(event),
                    local=["1"], ids=["key"])
        (tmp_path/"checks.json").write_text(json.dumps([info]))
    rows = [f"DS {law} {rep}"+(" 0.5 2 1 0 0"*3)+"\n"
            for law in (1, 2) for rep in (1, 2)]
    setup(''.join(rows))
    assert parse(tmp_path, grid, ["key"]).shape == (1, 2, 2, 2, 5)
    with pytest.raises(ValueError, match="duplicate input"):
        parse(tmp_path, grid, ["key", "key"])
    with pytest.raises(ValueError, match="incomplete"):
        parse(tmp_path, grid, ["key", "missing"])
    setup(''.join(rows[:-1]))
    with pytest.raises(ValueError, match="incomplete"):
        parse(tmp_path, grid, ["key"])
    setup(''.join(rows+rows[:1]))
    with pytest.raises(ValueError, match="duplicate list"):
        parse(tmp_path, grid, ["key"])
    f.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        parse(tmp_path, grid, ["key"])
