"""Contract for the private X/Y observer and the signed transfer sampler."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_transfer as paired
import transfer_events as flow


def test_signed_transfer_moments():
    # F decreases by 2 pb. W increases by 0.5 and S0 by 1.5.
    m = np.zeros((7, 9))
    m[0, 3], m[1, 5], m[2, 5] = -2., .5, .1
    m[3, 4], m[4, 5], m[6, 0] = 4., 7., 2.
    m[5] = [2., 1.5, .5, 8., 5., 12., .4, 0., 14.]
    cov = np.zeros((63, 63))
    # A common normalization must cancel from the negative fraction.
    cov += np.outer(m.ravel(), m.ravel()) * .02**2
    data = {r["name"]: r for r in paired.project(m.ravel(), cov)}
    for key, expected in dict(signed=13., absolute=14., before_abs=14.4,
                              W_delta=.5, S0_delta=1.5, F_delta=-2.,
                              W_neg_reduction=.1, F_delta_3=-2.).items():
        assert data[key]["value"] == pytest.approx(expected)
        assert data[key]["se"] == pytest.approx(.02 * abs(expected))
    for label, j in [("negative_absolute", 14.), ("negative_before_abs", 14.4)]:
        assert data[label]["value"] == pytest.approx((j-13.)/(2*j))
        assert data[label]["se"] < 1e-9
    for k in [(0, 3), (1, 5), (5, 1), (5, 7)]:
        changed = m.copy()
        changed[k] += .001
        with pytest.raises(ValueError, match='support check'):
            paired.project(changed.ravel(), cov)
    m[1, 7], m[1, 8] = .01, -.01
    with pytest.raises(ValueError, match='support check'):
        paired.project(m.ravel(), cov)


@pytest.mark.parametrize("common", [False, True])
def test_observer_private(tmp_path, common):
    proc = paired.TEMPLATE / "SubProcesses"
    assert (flow.MG / "Template/NLO/SubProcesses").samefile(proc)
    (tmp_path / "Source").mkdir()
    (tmp_path / "Source/run_card.inc").write_text(
        "      DELTAR_MODE=3\n"
        f"      DELTAR_EVOLUTION={1 if common else 3}\n"
        f"      DELTAR_BORN_SCALES={'.TRUE.' if common else '.FALSE.'}\n")
    tmp_path = tmp_path / "SubProcesses"
    tmp_path.mkdir()
    for f in paired.PIN:
        shutil.copyfile(proc/f, tmp_path/f)
    local = tmp_path / 'deltar_local.f'
    if common:
        with pytest.raises(ValueError, match='unexpected export'):
            paired.observe(tmp_path)
        local.write_text(paired.same_grid.change(local.read_text()))
    log = paired.observe(tmp_path)
    assert log["native"]["deltar_local.f"] != log["observer"] == paired.sha(local)
    assert "profile escaped" not in local.read_text()
    assert "escaped restoration window" in local.read_text()
    with pytest.raises(ValueError, match='unexpected export'):
        paired.observe(tmp_path)
    # The observer checks hashes and symlinks before rewriting anything.
    local.unlink()
    local.symlink_to(proc / 'deltar_local.f')
    with pytest.raises(ValueError, match='unexpected export'):
        paired.observe(tmp_path)
    assert local.is_symlink()
    assert paired.sha(local) == paired.sha(proc / 'deltar_local.f')


def test_response_fails_closed():
    original = (paired.TEMPLATE / 'SubProcesses/deltar_local.f').read_text()
    edited = flow.inject(original)
    assert max(map(len, edited.splitlines())) <= 132
    for token in ("strength(:,p)=k", "fin(a)=-credit", "projected(a)-plain",
                  "reference=reference+2d0*base", "return differs from removed mass"):
        assert edited.count(token) == 1
    with pytest.raises(ValueError):
        flow.inject(edited)
    with pytest.raises(ValueError):
        flow.inject(original + '\n         base=nlo(ib)\n')
    guard = "if (average_labels) error stop 'Transfer test needs sampled labels'"
    assert edited.count(guard) == 1
    assert edited.index(guard) < edited.index('projected(a)-plain')
    for marker in ('average_labels=deltar_label_average', 'call ordered%restore(',
                   'fin(a)=fin(a)+credit'):
        with pytest.raises(ValueError, match="unknown observer insertion"):
            flow.inject(original.replace(marker, 'renamed'))


def test_analysis_refuses_missing_or_mislabelled_draws(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(records=[])))
    with pytest.raises(ValueError, match="missing channels"):
        paired.analyze(tmp_path)
    manifest.write_text(json.dumps(dict(records=[dict(file='wrong')]*8)))
    with pytest.raises(ValueError, match="invalid paired archive"):
        paired.analyze(tmp_path)
