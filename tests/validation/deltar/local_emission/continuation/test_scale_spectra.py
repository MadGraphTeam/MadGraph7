"""Signed bins, disjoint selections and export provenance for the scale tests."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scale_spectra as sc


def example():
    return {k: np.array(x, float) for k, x in dict(
        w=[8, -8, 8, 8], ll_pt=[1, 0, 2, 110], ll_y=[-.7, .1, -.3, 1.3],
        j2_pt=[np.nan, 30, np.nan, 40], nj=[1, 2, 0, 3]).items()}


def test_selected_moments():
    data = example()
    edges = dict(ll_pt=[0, 2, 30], absy=[0., .5, 1.], j2_pt=[-1, 10, 30])
    x = {k: v for k, _, v in sc.spectra(data, "ll_pt", "ll_y", edges, .1, 2)}
    np.testing.assert_equal(data["w"], [8, -8, 8, 8])
    np.testing.assert_equal(x["ll_pt"][0], [0, 2, 2])
    np.testing.assert_equal(x["j2_pt"][0], [4, 0, 0])
    np.testing.assert_equal(x["absy"][0], [-2, 2, 0])
    for k, expected in (("below", 0.), ("above", 2.), ("hard", 2.), ("two_jets", 0.)):
        assert x[k][0].item() == expected
    # Shared J uncertainty cancels between the two opposite signs.
    assert x["absy"][1].sum() == pytest.approx((64.+64.)/12.)
    assert x["absy"][1].sum() == pytest.approx(x["below"][1].item())
    assert x["absy"][1][0, 1] == pytest.approx(4/3-.04)


@pytest.mark.parametrize('key,i,wrong', [
    ('nj', 0, 2.), ('j2_pt', 1, np.inf), ('j2_pt', 3, np.nan),
    ('ll_pt', 1, np.nan), ('ll_pt', 3, -1.), ('ll_y', 3, np.inf)])
def test_invalid_observation(key, i, wrong):
    data = example()
    data[key][i] = wrong
    with pytest.raises(ValueError):
        list(sc.spectra(data, "ll_pt", "ll_y", {}, .1, 2.))


def configuration(run, suffix, monkeypatch):
    sub = run/"SubProcesses"
    sub.mkdir()
    events = run/"Events"/"first"
    events.mkdir(parents=True)
    (events/"events.lhe.gz").touch()
    (events/"first_banner.txt").write_text("  340 = iseed ! hard events\n")
    (sub/"randinit").write_text("r=340")
    options = dict(sc.BASE, **sc.CONTROL[suffix])
    readings = {"deltar_"+k: str(v) for k, v in options.items()}
    info = dict(readings, settings_source="RunMaterial", folding="2 2 1", mcatnlo_delta="True")
    monkeypatch.setattr(sc, "run_settings", lambda *_: info)
    src = sub/"deltar_local.f"
    src.write_text("fac(a)=fac(a)*transport(\n")
    (run/"transport.json").write_text(json.dumps(
        dict(born=False, alpha=True, pdf=13, files={src.name: sc.sha(src)})))
    if suffix == "psrestore":
        digest = sc.sha(src)
        src.write_text(src.read_text()+"call recover_double(\n")
        (run/"recovery.json").write_text(json.dumps(dict(source=digest, restored=sc.sha(src))))
    return info


@pytest.mark.parametrize("suffix", ("pscale", "psrestore"))
def test_verified_settings(tmp_path, monkeypatch, suffix):
    info = configuration(tmp_path, suffix, monkeypatch)
    assert sc.settings(tmp_path, suffix)["generation_seed"] == 340
    info["deltar_ordering"] = '1'
    with pytest.raises(ValueError, match="ordering"):
        sc.settings(tmp_path, suffix)
    info["deltar_ordering"] = "2"
    (tmp_path/"SubProcesses/deltar_local.f").write_text("fac(a)=fac(a)*transport(foo)\n")
    with pytest.raises(ValueError):
        sc.settings(tmp_path, suffix)


@pytest.mark.parametrize("what", ("wrong_seed", "before", "after", "pdf", "no_source"))
def test_forged_chain(tmp_path, monkeypatch, what):
    configuration(tmp_path, "psrestore", monkeypatch)
    if what == "wrong_seed":
        (tmp_path/"SubProcesses/randinit").write_text("r=341")
    else:
        f = tmp_path/("transport.json" if what in {"pdf", "no_source"} else "recovery.json")
        data = json.loads(f.read_text())
        data[dict(before="source", after="restored", pdf="pdf", no_source="files")[what]] = (
            {} if what == "no_source" else 15)
        f.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        sc.settings(tmp_path, "psrestore")
