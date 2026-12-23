"""Conventional FxFx grids must preserve the full weak-jet support."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grid18_tools as grid


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    if not shutil.which("gfortran"):
        pytest.skip("requires gfortran")
    work = tmp_path_factory.mktemp("grid21")
    source = grid.harness_source().replace("  deltar_qfactor=2.5d0", """
  logical :: merged
  integer :: support(5)
  common /c_fxfx_delta/ merged
  common /c_fxfx_delta_marker/ support
  deltar_qfactor=2.5d0""")
    index = source.index("  if (action=='write')")
    (work / "check.f90").write_text(source[:index] + """
  open(91,file='support',status='old')
  read(91,*) native_fxfx_marker
  read(91,*) merged,support
  close(91)
""" + source[index:])
    subprocess.run(["gfortran", "-fcheck=all", "check.f90", "-o", "check"],
                   check=True, cwd=work)

    def run(directory, n, cut=10., action="read", imode=2, mode=None, evolution=3, top=False):
        directory.mkdir(exist_ok=True)
        marker = [6 if top else 5, n, *grid.words(cut)] if n and mode is None else [0]*4
        joint = [8 if top else 7, mode or 0, n-(5 if top else 4), *grid.words(cut)]
        (directory / "support").write_text(" ".join(map(str, marker)) + "\n" +
            grid.fortran_logical(mode is not None) + " " + " ".join(map(str, joint)) + "\n")
        settings = dict(kernel=2, pt0=2., screen=1, ordering=2, evolution=evolution,
                        pdf=True, isr_cover=True, isr_restore=True,
                        hf_guard=True, isr_shape=2, lattice=True, folds=(4, 4, 2),
                        label_average=True, isr_control=3) if mode == 3 else {}
        return grid.run_harness(work / "check", directory, action, imode, mode or 0, s=settings)
    return run


def accepted(result):
    assert result.returncode == 0, result.stdout + result.stderr


def rejected(result):
    assert result.returncode != 0 and "FxFx" in result.stderr, result.stdout + result.stderr


@pytest.mark.parametrize("imode", [0, 1])
@pytest.mark.parametrize("n", [4, 5, 6])
def test_ordinary_fxfx_restart(harness, tmp_path, imode, n):
    accepted(harness(tmp_path, n, action="write", imode=imode))
    file = tmp_path / "mint_grids"
    data = file.read_text()
    row, = [r for r in data.splitlines() if r.startswith("IDE 21")]
    assert list(map(int, row.split()[2:])) == [5, n, *grid.words(10.)]
    assert "IDE 19" not in data and "IDE 18" not in data
    accepted(harness(tmp_path, n, imode=imode + 1))
    rejected(harness(tmp_path, n, 9.999, imode=imode + 1))
    rejected(harness(tmp_path, n+1, imode=imode + 1))
    rejected(harness(tmp_path, 0, imode=imode + 1))
    for invalid in ("", row.replace("IDE 21 5 ", "IDE 21 1 "), "IDE 21 0 0 0 0", row+"\n"+row, row+" 1", row+"/", row[:-2], "IDE 21 1"):
        file.write_text(data.replace(row+"\n", (invalid+"\n") if invalid else ""))
        rejected(harness(tmp_path, n, imode=imode + 1))
    accepted(harness(tmp_path, 0, action="write", imode=imode))
    assert "IDE 21" not in file.read_text()
    accepted(harness(tmp_path, 0, imode=imode + 1))
    rejected(harness(tmp_path, n, imode=imode + 1))


def test_split_restart(harness, tmp_path):
    grid.combiner()
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOError

    a, b, c = [tmp_path / name for name in ("all_G1_1", "all_G1_2", "all_G1")]
    for f in (a, b):
        accepted(harness(f, 5, action="write", imode=1))
    assert grid.combine([a, b], c).count("IDE 21") == 1
    accepted(harness(c, 5))
    for n, cut in ((6, 10.), (5, 7.5), (0, 0.)):
        accepted(harness(b, n, cut, action="write", imode=1))
        for order in ([a, b], [b, a]):
            with pytest.raises(aMCatNLOError):
                grid.combine(order, c)


@pytest.mark.parametrize("mode", [None, 0, 3])
@pytest.mark.parametrize("imode", [0, 1])
def test_fxfx_history_version_is_required_even_for_identical_old_grids(harness, tmp_path, mode, imode):
    grid.combiner()
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOError

    a, b, c = [tmp_path / name for name in ("all_G1_1", "all_G1_2", "all_G1")]
    prefix = "IDE 21 5 " if mode is None else "IDE 19 7 "
    marker, number = prefix.rsplit(maxsplit=1)
    previous = [f"{marker} {v} " for v in range(1, int(number))]
    for f in (a, b):
        accepted(harness(f, 5, action="write", imode=imode, mode=mode))
    data = grid.combine([a, b], c)
    assert data.count(prefix) == 1
    if mode is not None:
        row, = [r for r in data.splitlines() if r.startswith(prefix)]
        assert list(map(int, row.split()[3:])) == [mode, 1, *grid.words(10.)]
    accepted(harness(c, 5, imode=imode+1, mode=mode))
    rejected(harness(c, 6, imode=imode+1, mode=mode))
    # Reject a stale worker even when all workers use the same old version.
    original = [(f / "mint_grids").read_text() for f in (a, b)]
    for old in previous:
        for f, text in zip((a, b), original):
            (f / "mint_grids").write_text(text)
        for f, text in zip((a, b), original):
            (f / "mint_grids").write_text(text.replace(prefix, old))
            rejected(harness(f, 5, imode=imode+1, mode=mode))
            for order in ([a, b], [b, a]):
                with pytest.raises(aMCatNLOError):
                    grid.combine(order, c)


@pytest.mark.parametrize("selector", [1, 3])
def test_fxfx_evolution_envelopes_do_not_mix(harness, tmp_path, selector):
    grid.combiner()
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOError

    a, b, c = [tmp_path / name for name in ("all_G1_1", "all_G1_2", "all_G1")]
    for f in (a, b):
        accepted(harness(f, 5, action="write", imode=1, mode=3, evolution=selector))
    data = grid.combine([a, b], c)
    assert "IDE 19 7 " in data and "IDE 18 " in data
    accepted(harness(c, 5, mode=3, evolution=selector))
    failure = harness(c, 5, mode=3, evolution=4-selector)
    assert failure.returncode and "DeltaR mode 3 settings differ" in failure.stderr
    assert "evolution=1" in failure.stdout and "evolution=3" in failure.stdout
    accepted(harness(b, 5, action="write", imode=1, mode=3, evolution=4-selector))
    for order in ([a, b], [b, a]):
        with pytest.raises(aMCatNLOError, match="IDE 18"):
            grid.combine(order, c)


@pytest.mark.parametrize("mode", [None, 0, 3])
@pytest.mark.parametrize("imode", [0, 1])
@pytest.mark.parametrize("jets", [0, 1])
def test_stable_top_pair_grids(harness, tmp_path, jets, imode, mode):
    """A W+ job may have either the same nexternal or the same npNLO."""
    grid.combiner()
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOError

    a, b, c = [tmp_path / name for name in ("all_G1_1", "all_G1_2", "all_G1")]
    n = 5 + jets
    for f in (a, b):
        accepted(harness(f, n, action="write", imode=imode, mode=mode, top=True))
    data = grid.combine([a, b], c)
    marker = [21, 6, n] if mode is None else [19, 8, mode, jets]
    expected = "IDE " + " ".join(map(str, marker + grid.words(10.)))
    assert data.splitlines().count(expected) == 1
    accepted(harness(c, n, imode=imode+1, mode=mode, top=True))
    rejected(harness(c, n, cut=5., imode=imode+1, mode=mode, top=True))
    rejected(harness(c, 11-n, imode=imode+1, mode=mode, top=True))
    for w in (n-1, n):
        rejected(harness(c, w, imode=imode+1, mode=mode))
        accepted(harness(b, w, action="write", imode=imode, mode=mode))
        for order in ([a, b], [b, a]):
            with pytest.raises(aMCatNLOError):
                grid.combine(order, c)
    for wrong in (marker[:-1] + [7 if mode is None else 2],
                  [marker[0], 99, *marker[2:]]):
        for file in (a, b):
            (file / "mint_grids").write_text(data.replace(expected,
                "IDE " + " ".join(map(str, wrong + grid.words(10.)))))
        with pytest.raises(aMCatNLOError):
            grid.combine([a, b], c)
        rejected(harness(a, n, imode=imode+1, mode=mode, top=True))
