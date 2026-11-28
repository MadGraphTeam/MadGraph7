# SPDX-License-Identifier: 0BSD
"""The MadGraph reference tools never remove or replace their input model.

``madgraph_colour_dipoles.py`` writes into a fresh directory of its own under
``--work`` and refuses a ``--model`` inside ``--work`` (or containing it)
before it writes anything; ``madgraph_split_orders.py`` refuses a model
directory that overlaps a process directory MadGraph's ``output -f``
replaces. Both refusals leave the model as it was.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.developer import madgraph_colour_dipoles, madgraph_split_orders


def _model(directory: Path) -> Path:
    directory.mkdir(parents=True)
    (directory / "coupling_orders.py").write_text("HIG = 1\n")
    return directory


def _kept(model: Path) -> bool:
    return (model / "coupling_orders.py").read_text() == "HIG = 1\n"


def _dipoles(tmp_path: Path, model: Path, work: Path) -> list[str]:
    points = tmp_path / "points.json"
    points.write_text("[]")
    return [
        "--madgraph",
        str(tmp_path / "madgraph"),
        "--model",
        str(model),
        "--process",
        "g g > t t~",
        "--name",
        "g g > t t~",
        "--orders-json",
        "{}",
        "--points",
        str(points),
        "--work",
        str(work),
        "--output",
        str(tmp_path / "dipoles.json"),
    ]


@pytest.mark.parametrize("where", ["inside", "same", "containing"])
def test_the_dipole_tool_refuses_a_model_overlapping_its_work_directory(
    tmp_path: Path, where: str
) -> None:
    if where == "inside":
        work = tmp_path / "work"
        model = _model(work / "heft")
    elif where == "same":
        model = work = _model(tmp_path / "heft")
    else:
        model = _model(tmp_path / "heft")
        work = model / "work"
    arguments = _dipoles(tmp_path, model, work)
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))
    with pytest.raises(SystemExit, match="lies inside --work"):
        madgraph_colour_dipoles.main(arguments)
    assert _kept(model)
    # Nothing was written: no private directory, no output.
    after = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))
    assert after == before
    assert not (tmp_path / "dipoles.json").exists()


@pytest.mark.parametrize("where", ["process-directory", "inside-process-directory"])
def test_the_split_order_tool_refuses_a_model_madgraph_would_replace(
    tmp_path: Path, where: str
) -> None:
    work = tmp_path / "work"
    model = _model(
        work / "process-0" if where == "process-directory" else work / "process-0" / "m"
    )
    points = tmp_path / "points.json"
    points.write_text(json.dumps({"g g > t t~": []}))
    with pytest.raises(SystemExit, match="overlaps the process directory"):
        madgraph_split_orders.main(
            [
                "--madgraph",
                str(tmp_path / "madgraph"),
                "--model",
                str(model),
                "--points",
                str(points),
                "--process",
                "g g > t t~",
                "--work",
                str(work),
                "--output",
                str(tmp_path / "references.json"),
            ]
        )
    assert _kept(model)
    assert not (tmp_path / "references.json").exists()


def test_overlap_is_decided_on_resolved_paths(tmp_path: Path) -> None:
    overlapping = madgraph_split_orders.overlapping
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "c").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "a")
    assert overlapping(tmp_path / "a", tmp_path / "a" / "b")
    assert overlapping(tmp_path / "a" / "b", tmp_path / "a")
    assert overlapping(tmp_path / "link" / "b", tmp_path / "a")
    assert overlapping(tmp_path / "a" / ".." / "a", tmp_path / "a")
    assert not overlapping(tmp_path / "a", tmp_path / "c")
