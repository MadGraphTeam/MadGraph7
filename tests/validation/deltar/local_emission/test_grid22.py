"""Grids of the summed hard remainder: settings (IDE 22) and counts (IDE 23)."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grid18_tools as grid

SETTINGS = {**grid.SETTINGS, "kl_sum": True}
OFF, ON = (0, 0, 0, 0), (1, 1, 0, 0)


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    if not shutil.which("gfortran"):
        pytest.skip("requires gfortran")
    work = tmp_path_factory.mktemp("grid22")
    source = grid.harness_source()
    index = source.index("  if (action=='write')")
    (work / "check.f90").write_text(source[:index] + """
  open(91,file='hard',status='old')
  read(91,*) hard_marker,hard_counts
  close(91)
""" + source[index:])
    subprocess.run(["gfortran", "-fcheck=all", "check.f90", "-o", "check"], check=True, cwd=work)

    def run(directory, marker=ON, counts=(0, 0, 0), action="read", imode=2):
        directory.mkdir(exist_ok=True)
        (directory / "hard").write_text(" ".join(map(str, (*marker, *counts))) + "\n")
        return grid.run_harness(work / "check", directory, action, imode, 3, s=SETTINGS)
    return run


def accepted(result):
    assert result.returncode == 0, result.stdout + result.stderr


def rejected(result, reason):
    assert result.returncode != 0 and reason in result.stderr, result.stdout + result.stderr


def test_settings_are_compared(harness, tmp_path):
    accepted(harness(tmp_path, counts=(7, 1, 0), action="write", imode=1))
    file = tmp_path / "mint_grids"
    data = file.read_text()
    assert "IDE 22 1 1 0 0\n" in data and "IDE 23 7 1 0\n" in data and "IDE 18 12 " in data
    accepted(harness(tmp_path))
    for other in ((1, 1, 1, 0), (1, 1, 0, 1), OFF):
        rejected(harness(tmp_path, other), "rerun integration")
    for old, new in (("IDE 22 1 1 0 0\n", ""), ("IDE 23 7 1 0\n", ""), ("IDE 22 1 1 0 0", "IDE 22 1 1 0 3"),
                     ("IDE 22 1 1 0 0", "IDE 22 1 1 0"), ("IDE 23 7 1 0", "IDE 23 7 1 0 0"),
                     ("IDE 23 7 1 0", "IDE 23 7 -1 0"), ("IDE 18 12 ", "IDE 18 11 ")):
        file.write_text(data.replace(old, new))
        rejected(harness(tmp_path), "mint_grids")


def test_grids_without_the_sum_have_no_marker(harness, tmp_path):
    accepted(harness(tmp_path, OFF, action="write", imode=1))
    data = (tmp_path / "mint_grids").read_text()
    assert "IDE 18 11 " in data and "IDE 22" not in data and "IDE 23" not in data
    accepted(harness(tmp_path, OFF))
    rejected(harness(tmp_path, ON), "rerun integration")


def test_split_jobs_add_their_counts(harness, tmp_path):
    grid.combiner()
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOError

    a, b, c = [tmp_path / name for name in ("all_G1_1", "all_G1_2", "all_G1")]
    accepted(harness(a, counts=(7, 1, 0), action="write", imode=1))
    accepted(harness(b, counts=(5, 0, 2), action="write", imode=1))
    data = grid.combine([a, b], c)
    assert data.count("IDE 22 ") == 1 and "IDE 23 12 1 2" in " ".join(data.split())
    accepted(harness(c))
    for other in (OFF, (1, 1, 2, 0)):
        accepted(harness(b, other, action="write", imode=1))
        for order in ([a, b], [b, a]):
            with pytest.raises(aMCatNLOError):
                grid.combine(order, c)
