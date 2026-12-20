"""IDE 20 is required only for mode 3 envelopes restricted to a single sample."""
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
    work = tmp_path_factory.mktemp("grid20")
    # Supply the marker normally set by local_setup without changing the
    # existing IDE 18 harness input format or either grid procedure.
    source = grid.harness_source()
    index = source.index("  if (action=='write')")
    (work / "check.f90").write_text(source[:index] + """
  open(91,file='settings',status='old')
  read(91,*) outer_marker
  close(91)
""" + source[index:])
    subprocess.run(["gfortran", "-fcheck=all", "check.f90", "-o", "check"], cwd=work, check=True)

    def run(directory, sample, action="read", imode=2):
        directory.mkdir(exist_ok=True)
        (directory / "settings").write_text(fields(marker(sample)) + "\n")
        return grid.run_harness(work / "check", directory, action, imode, 3)
    return run


def marker(sample):
    if not sample:
        return [0] * 13
    return [2 if sample >= 4 else 1, sample, 4, *(word for x in (20., 30., -1., .4, 2.5) for word in grid.words(x))]


def fields(values):
    return " ".join(map(str, values))


def write(harness, directory, sample, imode=1):
    result = harness(directory, sample, "write", imode)
    assert result.returncode == 0 and "HARNESS WROTE" in result.stdout, result.stderr
    text = (directory / "mint_grids").read_text()
    rows = [line for line in text.splitlines() if line.startswith("IDE 20")]
    assert rows == (["IDE 20 " + fields(marker(sample))] if imode and sample else [])
    return text


def accepted(result):
    assert result.returncode == 0 and "HARNESS READ" in result.stdout, result.stdout + result.stderr


def rejected(result, message="DeltaR outer jet partition differs"):
    assert result.returncode != 0 and message in result.stderr, result.stdout + result.stderr


@pytest.mark.parametrize("sample", range(6))
def test_envelope(harness, tmp_path, sample):
    write(harness, tmp_path, sample, imode=0)
    accepted(harness(tmp_path, sample, imode=1))
    write(harness, tmp_path, sample)
    for requested in range(6):
        result = harness(tmp_path, requested)
        if sample == requested:
            accepted(result)
        else:
            rejected(result)


def changed_cuts(text):
    row = "IDE 20 " + fields(marker(1))
    for i in range(2, 13):
        changed = marker(1)
        changed[i] ^= 1
        yield text.replace(row, "IDE 20 " + fields(changed))


def test_each_cut_word(harness, tmp_path):
    for changed in changed_cuts(write(harness, tmp_path, 1)):
        (tmp_path / "mint_grids").write_text(changed)
        rejected(harness(tmp_path, 1))


def test_malformed_markers(harness, tmp_path):
    text = write(harness, tmp_path, 1)
    row = "IDE 20 " + fields(marker(1))
    for bad, reason in [
        (row + "\n" + row, "Duplicate"),
        (row + " 0", "Extra fields in"),
        (row.rsplit(" ", 1)[0], "Invalid"),
        (row.replace("20 1 1", "20 2 1"), "Invalid"),
        (row.replace("20 1 1", "20 1 0"), "Invalid"),
        (row.replace("20 1 1", "20 1 4"), "Invalid"),
        (row.replace("20 1 1", "20 2 6"), "Invalid"),
        (row.replace("20 1 1", "20 1,1"), "Malformed"),
        (row + "/", "Malformed"),
    ]:
        (tmp_path / "mint_grids").write_text(text.replace(row, bad))
        for imode in (1, 2):
            rejected(harness(tmp_path, 1, imode=imode), reason + " DeltaR outer marker")


def test_split_grids(harness, tmp_path):
    grid.combiner()
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOError

    left, right, target = [tmp_path / name for name in ("all_G1_1", "all_G1_2", "all_G1")]
    write(harness, left, 1)
    write(harness, right, 1)
    combined = grid.combine([left, right], target)
    assert combined.count("IDE 20") == 1
    accepted(harness(target, 1))
    rejected(harness(target, 2))
    for changed in changed_cuts((left / "mint_grids").read_text()):
        (right / "mint_grids").write_text(changed)
        with pytest.raises(aMCatNLOError):
            grid.combine([left, right], target)
    for sample in (0, 2, 4, 5):
        write(harness, right, sample)
        for order in ([left, right], [right, left]):
            with pytest.raises(aMCatNLOError):
                grid.combine(order, target)

    write(harness, left, 5)
    write(harness, right, 5)
    grid.combine([left, right], target)
    accepted(harness(target, 5))
    rejected(harness(target, 4))
