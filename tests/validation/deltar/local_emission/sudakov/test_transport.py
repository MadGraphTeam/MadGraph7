"""Tests of the conditional survival comparison and the isolated scale switches."""
import itertools
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import transport_analysis as ta
import transport_export as ex
import transport_probe as tp

ROOT = HERE.parents[4]
PROFILE = ROOT/"dev/notes/amcatnlo_deltar/data/first_profile.txt"
TEMPLATE = ROOT/"Template/NLO/SubProcesses/deltar_local.f"


def test_thresholds_are_eventwise():
    grid = np.array([1., 2., 3., 5., 10.])
    cut = np.array([1., np.sqrt(2)*4.8])
    stop = ta.thresholds(cut, grid)
    np.testing.assert_array_equal(stop[0], grid)
    assert (stop[1, :4] == cut[1]).all()
    table = np.ones((2, 3, 5, 4))/stop[:, None, :, None]
    np.testing.assert_array_equal(ta.verify_resolution(table, grid, cut), stop)
    table[1, 2, 1, 3] = 0.
    with pytest.raises(ValueError, match="below"):
        ta.verify_resolution(table, grid, cut)
    for bad in ([1., 1.], [3., 2.], [-.3, 3.], [1., np.nan]):
        with pytest.raises(ValueError):
            ta.thresholds(cut, np.array(bad))
    with pytest.raises(ValueError):
        ta.thresholds(np.array([0.]), grid)


def test_paired_statistics_keep_correlations():
    rng = np.random.default_rng(777)
    n = 23
    common = rng.uniform(size=(n, 1, 3, 4))*.3
    table = common + .001*np.arange(len(ta.NAMES))[None, :, None, None]
    py = {k: common[:, 0, :, :2] for k in ("py13", "py15", "py15nlo")}
    output = ta.statistics(table, py)
    a = output["transport13_py13"]
    np.testing.assert_allclose(a['sv'], -.014, atol=1.e-14)
    np.testing.assert_allclose(output['pdf13']['sv'], -.004, atol=1.e-14)
    assert set(a) == {"sv", "isr", "fsr"}
    rows = list(ta.summary('dy', 'light', np.ones(n, bool), range(3), output))
    assert all(x['sv_se'] < 1.e-14 and x['iisr'] == '' for x in rows if x['test']=='transport13_py13')
    assert all(x['sv_se'] > .001 for x in rows if x['test']=='transport13')
    assert list(ta.summary("dy", "bottom", np.zeros(n, bool), range(3), output)) == []


@pytest.mark.parametrize("key", ["isr.alphaSvalue", "fsr.alphaSvalue", "fsr.Lambda5",
                                  "isr.alphaSorder", "isr.factorMultFac", "isr.pT0"])
def test_validate_profile(key):
    bad = "\n".join((key+" = 4" if r.startswith(key+" = ") else r)
                    for r in PROFILE.read_text().splitlines())
    with pytest.raises(ValueError):
        tp.profile(bad.encode())


@pytest.mark.parametrize("born,alpha,pdf", list(itertools.product([False, True], [False, True], [0, 13, 15])))
def test_independent_scales(born, alpha, pdf):
    native = TEMPLATE.read_text()
    if not (born or alpha or pdf):
        with pytest.raises(ValueError, match="at least"):
            ex.patch(native, None, born, alpha, pdf)
        return
    text = ex.patch(native, PROFILE.read_bytes(), born, alpha, pdf)
    assert ("*spec_ratio(" in text) == born
    assert ("fac(a)=profile_alpha" in text) == alpha
    assert ("fac(a)=fac(a)*transport(" in text) == bool(pdf)
    assert ("function transport(" in text) == bool(pdf)
    assert ("function profile_alpha(" in text) == alpha
    if pdf:
        assert f"res(a),i,j,is,jb,{8 if pdf == 13 else 6})" in text
    for anchor in ("call split_real(", "call combine_first(", "deltar_screen,pt0,deltar_project"):
        assert text.count(anchor) == native.count(anchor) == 1
    assert max(map(len, text.splitlines())) <= 132


@pytest.mark.parametrize("arg", ["", "history_flavours"])
def test_probes_preserve_combine_signature(arg):
    # The original study had no argument. Current exports pass the KL map.
    entry = f"      subroutine local_combine({arg})"
    native = TEMPLATE.read_text().replace("      subroutine local_combine(history_flavours)", entry)
    assert native.count(entry) == 1
    controls = tp.rp.instrument(native)
    profile = PROFILE.read_bytes()
    for patched in (controls, tp.instrument(controls, tp.profile(profile)),
                    ex.patch(native, profile, True, True, 13)):
        assert patched.count(entry) == 1


def test_prepare_isolates_exports(tmp_path):
    sp = tmp_path/"SubProcesses"
    sp.mkdir()
    f = sp/TEMPLATE.name
    f.symlink_to(TEMPLATE)
    with pytest.raises(ValueError, match="fresh"):
        ex.prepare(tmp_path, None, None, True, False, 0)
    f.unlink()
    shutil.copy(TEMPLATE, f)
    ex.prepare(tmp_path, None, None, True, False, 0)
    with pytest.raises(ValueError, match="fresh"):
        ex.prepare(tmp_path, None, None, True, False, 0)


@pytest.mark.skipif(not shutil.which("gfortran"), reason="Fortran compiler unavailable")
def test_profile_compiles_and_uses_correct_active_flavours(tmp_path):
    data = PROFILE.read_bytes()
    code = tp.profile(data)
    fn = code[code.index("      double precision function profile_alpha"):]
    src = tmp_path/"test.f"
    src.write_text("""      program check
      implicit none
      integer i
      double precision q,profile_alpha
      do i=1,8
         q=2d0**(i-1)
         write(*,*) profile_alpha(q,0d0),profile_alpha(q,2d0)
      enddo
      end
""" + fn)
    subprocess.run(["gfortran", "-ffixed-line-length-132", str(src), "-o", "alpha"],
                   cwd=tmp_path, check=True)
    out = subprocess.check_output(["./alpha"], cwd=tmp_path, text=True)
    keys = tp.ir_profile.read_record(data)
    for i, line in enumerate(out.splitlines()):
        t = 2.**i
        nf = 3 + int(t > float(keys["isr.mc"])) + int(t > float(keys["isr.mb"]))
        lam = float(keys["isr.Lambda"+str(nf)])
        pred = [12*np.pi/((33-2*nf)*np.log((t*t+d*d)/lam**2)) for d in (0., 2.)]
        np.testing.assert_allclose([float(x) for x in line.split()], pred, rtol=1.e-13)


def test_mass_paired_by_state_and_kind():
    src = tp.rp.instrument(TEMPLATE.read_text())
    rates = tp.profile(PROFILE.read_bytes())
    a = tp.instrument(src, rates)
    b = tp.instrument(src, rates, .5)
    ta.check_mass_sources(a, b)
    for altered in (a, b+" ", tp.instrument(src, rates, .49)):
        with pytest.raises(ValueError, match="source"):
            ta.check_mass_sources(a, altered)
    original = np.zeros((20, len(tp.NAMES), 5, 4))
    original[:, :, :, 1] = .3
    cut = original.copy()
    cut[0, 7, 2, 1] -= .2
    cut[0, 7, 2, 0] += .12
    v = ta.mass_displacements(original, cut)["mass_transport13"]
    assert v["sv"][0, 2] == pytest.approx(.08)
    assert v["fsr"][0, 2] == pytest.approx(-.2)
    for j, k in ((0, 0), (7, 2)):
        bad = cut.copy()
        bad[0, j, 3, k] += 1.e-9
        with pytest.raises(ValueError):
            ta.mass_displacements(original, bad)


def test_absolute_rapidity_and_paired_error():
    # The signed rapidity reaches both edges and includes the upper overflow.
    y = np.array([-.25, .22, -.5, .58, 3.5, -4.4, 1., -1.2])
    fl = np.tile([1, -1], (len(y), 1))
    fl[-2:, 0] = 5
    t = np.array([2., 5.])
    same = np.arange(16).reshape(8, 2)/100.
    stats = {key: dict(sv=same) for key in (*tp.NAMES, "py13", "py15", "py15nlo")}
    stats["transport13"] = dict(sv=same + .05)
    stats["py15"] = dict(sv=same + .1)
    rows = list(ta.by_rapidity(y, fl, t, stats, "dy"))
    central = [r for r in rows if r["subset"] == "all" and r["choice"] == "transport13"
               and r["t"] == 2.]
    assert [r["low"] for r in central] == [0., .5, 1., 3.5]
    assert all(r["n"] == 2 and abs(r["gap"]-.05)<1.e-12 and r["gap_se"]<1.e-12 for r in central)
    assert central[-1]["high"] == "" and np.isclose(central[-1]["ref"], .09)
    assert {r["subset"] for r in rows if r["low"] == 1.} == {"all", "heavy"}
    assert all(np.isclose(r["gap"], -.1) for r in rows if r["reference"] == "py15")
    y[0] = np.nan
    with pytest.raises(ValueError, match="rapidity"):
        list(ta.by_rapidity(y, fl, t, stats, "dy"))
