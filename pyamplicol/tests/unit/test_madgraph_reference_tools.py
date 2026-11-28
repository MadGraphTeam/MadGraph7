# SPDX-License-Identifier: 0BSD
"""The MadGraph reference tools never write their inputs.

Each run of ``madgraph_split_orders.py`` and ``madgraph_colour_dipoles.py``
writes into one fresh directory of its own under ``--work`` (the MadGraph
command file, every process directory, copies of the model and points) and,
outside it, only the declared ``--output``: an output that is an input or
lies inside one is refused, an existing output must be a fixture of the
tool's own kind (only its entries are replaced, every other key kept), and
the write is atomic. MadGraph is stubbed here: its ``output ... -f``
replaces the process directory, and loading a model directory writes
``py3_model.pkl`` into it, as MadGraph does.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import shutil
from pathlib import Path

import pytest

from tools.developer import madgraph_colour_dipoles, madgraph_split_orders

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/tree"
_FOREIGN = _FIXTURES / "madgraph-split-orders-heft-traces-only-truncated-colour.json"
_DIPOLES = _FIXTURES / "madgraph-heft-line-trace-dipoles.json"
_POINT = [[500.0, 0.0, 0.0, 500.0], [500.0, 0.0, 0.0, -500.0]]


def _stub_madgraph(monkeypatch) -> None:
    """MadGraph and its compiled driver, stubbed in the split-order tool."""

    def run(args, cwd):
        if len(args) > 1 and str(args[1]).endswith("mg5_aMC"):
            card = Path(args[2]).read_text()
            output = Path(re.search(r"output standalone (\S+) -f", card).group(1))
            model = Path(re.search(r"import model (\S+)", card).group(1))
            if output.exists():  # MadGraph's -f replaces the directory
                shutil.rmtree(output)
            # Its working directory gets nsqso_born.inc, also copied above it.
            for directory in (Path(cwd), Path(cwd).parent):
                (directory / "nsqso_born.inc").write_text("      INTEGER NSQSO_BORN\n")
            (output / "SubProcesses" / "P1_gg_gg").mkdir(parents=True)
            (output / "SubProcesses" / "P1_gg_gg" / "matrix.f").write_text("stub\n")
            if model.is_dir():
                (model / "py3_model.pkl").write_text("pickled\n")
        return ""

    tool = madgraph_split_orders
    monkeypatch.setattr(tool, "_run", run)
    monkeypatch.setattr(tool, "_squared_orders", lambda source, names: [{"QCD": 2}])
    monkeypatch.setattr(tool, "_zero_colour_amplitudes", lambda source: source)
    monkeypatch.setattr(
        tool, "_evaluate", lambda directory, points: [[1.0, 1.0] for _ in points]
    )


def _stub_dipoles(monkeypatch) -> None:
    def entry(options, model, private, points):
        assert Path(private) in Path(model).parents or not Path(model).is_absolute()
        return {
            "process": options.name,
            "orders": json.loads(options.orders_json),
            "madgraph_process": options.process,
            "basis": ["Tr(1,2,3,4)"],
            "points": points,
            "born": [1.0],
            "ratios": [{"1,2": -1.5}],
        }

    monkeypatch.setattr(madgraph_colour_dipoles, "_reference_entry", entry)


def _model(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "coupling_orders.py").write_text("HIG = 1\n")
    (directory / "particles.py").write_text("particles = []\n")
    return directory


def _digests(paths) -> dict[Path, str]:
    files = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            files.extend(item for item in path.rglob("*") if item.is_file())
        elif path.is_file():
            files.append(path)
    return {
        item.resolve(): hashlib.sha256(item.read_bytes()).hexdigest() for item in files
    }


def _listing(root: Path) -> list[str]:
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


def _split(model, points, work, output) -> list[str]:
    return [
        "--madgraph", "madgraph", "--model", str(model), "--points", str(points),
        "--process", "g g > g g", "--work", str(work), "--output", str(output),
    ]  # fmt: skip


def _dipoles(model, points, work, output) -> list[str]:
    return [
        "--madgraph", "madgraph", "--model", str(model), "--points", str(points),
        "--process", "g g > g g QCD=0", "--name", "g g > g g",
        "--orders-json", '{"QCD": 0}', "--work", str(work), "--output", str(output),
    ]  # fmt: skip


# --- the reviewer's reproductions ------------------------------------------


def test_a_command_file_symlinked_to_the_model_leaves_the_model_intact(
    tmp_path: Path, monkeypatch
) -> None:
    _stub_madgraph(monkeypatch)
    model = _model(tmp_path / "heft")
    work = tmp_path / "work"
    work.mkdir()
    (work / "process-0.mg5").symlink_to(model / "coupling_orders.py")
    points = tmp_path / "points.json"
    points.write_text(json.dumps({"g g > g g": [_POINT]}))
    before = _digests([model, points])
    assert (
        madgraph_split_orders.main(_split(model, points, work, tmp_path / "o.json"))
        == 0
    )
    assert _digests([model, points]) == before
    assert (work / "process-0.mg5").is_symlink()


def test_a_file_madgraph_copies_above_its_directory_is_written_inside_the_run(
    tmp_path: Path, monkeypatch
) -> None:
    """MadGraph copies nsqso_born.inc into the directory above its working
    directory: a work/nsqso_born.inc symlinked to the model is untouched."""

    _stub_madgraph(monkeypatch)
    model = _model(tmp_path / "heft")
    work = tmp_path / "work"
    work.mkdir()
    (work / "nsqso_born.inc").symlink_to(model / "coupling_orders.py")
    points = tmp_path / "points.json"
    points.write_text(json.dumps({"g g > g g": [_POINT]}))
    before = _digests([model, points])
    assert (
        madgraph_split_orders.main(_split(model, points, work, tmp_path / "o.json"))
        == 0
    )
    assert _digests([model, points]) == before


def test_points_inside_a_process_directory_are_left_intact(
    tmp_path: Path, monkeypatch
) -> None:
    _stub_madgraph(monkeypatch)
    model = _model(tmp_path / "heft")
    work = tmp_path / "work"
    points = work / "process-0" / "points.json"
    points.parent.mkdir(parents=True)
    points.write_text(json.dumps({"g g > g g": [_POINT]}))
    before = _digests([model, points])
    assert (
        madgraph_split_orders.main(_split(model, points, work, tmp_path / "o.json"))
        == 0
    )
    assert _digests([model, points]) == before


def test_the_dipole_tool_refuses_a_split_order_fixture_as_its_output(
    tmp_path: Path, monkeypatch
) -> None:
    _stub_dipoles(monkeypatch)
    output = tmp_path / "traces-only.json"
    shutil.copyfile(_FOREIGN, output)
    original = output.read_bytes()
    points = tmp_path / "points.json"
    points.write_text(json.dumps([_POINT]))
    with pytest.raises(SystemExit, match="is not a pyamplicol-madgraph-colour-dipoles"):
        madgraph_colour_dipoles.main(
            _dipoles(_model(tmp_path / "heft"), points, tmp_path / "work", output)
        )
    assert output.read_bytes() == original
    entries = json.loads(output.read_text())["processes"]
    assert all({"lc", "nlc", "squared_orders"} <= set(entry) for entry in entries)
    assert not (tmp_path / "work").exists()


def test_the_split_order_tool_refuses_a_dipole_fixture_as_its_output(
    tmp_path: Path, monkeypatch
) -> None:
    _stub_madgraph(monkeypatch)
    output = tmp_path / "dipoles.json"
    shutil.copyfile(_DIPOLES, output)
    original = output.read_bytes()
    points = tmp_path / "points.json"
    points.write_text(json.dumps({"g g > g g": [_POINT]}))
    with pytest.raises(
        SystemExit, match="is not a pyamplicol-madgraph-split-orders-v1"
    ):
        madgraph_split_orders.main(
            _split(_model(tmp_path / "heft"), points, tmp_path / "work", output)
        )
    assert output.read_bytes() == original


def test_an_update_replaces_only_its_entry_and_keeps_every_other_key(
    tmp_path: Path, monkeypatch
) -> None:
    _stub_dipoles(monkeypatch)
    output = tmp_path / "dipoles.json"
    shutil.copyfile(_DIPOLES, output)
    before = json.loads(output.read_text())
    points = tmp_path / "points.json"
    points.write_text(json.dumps([_POINT]))
    args = _dipoles(_model(tmp_path / "heft"), points, tmp_path / "work", output)
    assert madgraph_colour_dipoles.main(args) == 0
    after = json.loads(output.read_text())
    assert {key: value for key, value in after.items() if key != "processes"} == {
        key: value for key, value in before.items() if key != "processes"
    }
    replaced = [
        e for e in before["processes"]
        if (e["process"], e["orders"]) == ("g g > g g", {"QCD": 0})
    ]  # fmt: skip
    kept = [e for e in before["processes"] if e not in replaced]
    assert after["processes"][:-1] == kept
    assert after["processes"][-1]["born"] == [1.0]


# --- every placement of model, points and output ----------------------------

_MODELS = ("outside", "inside-work", "is-work", "contains-work", "symlink", "dotdot")
_POINTS = ("outside", "inside-work", "inside-process-0", "symlink", "dotdot")
_OUTPUTS = (
    "new-outside",
    "new-inside-work",
    "is-points",
    "dotdot-to-points",
    "inside-model",
    "symlink-to-model-file",
    "foreign-kind",
    "own-kind",
)
_REFUSED_MODELS = {"is-work", "contains-work"}
_REFUSED_OUTPUTS = {
    "is-points",
    "dotdot-to-points",
    "inside-model",
    "symlink-to-model-file",
    "foreign-kind",
}


def _placement(tmp_path: Path, model_at: str, points_at: str, output_at: str, kind):
    """Model, points, work and output placed as named; returns the paths and
    the content written for the points."""

    work = tmp_path / "work"
    if model_at not in ("is-work", "contains-work"):
        work.mkdir()
    real_model = tmp_path / "models" / "heft"
    if model_at == "outside":
        model = _model(real_model)
    elif model_at == "inside-work":
        model = _model(work / "heft")
    elif model_at == "is-work":
        model = work = _model(tmp_path / "heft-work")
    elif model_at == "contains-work":
        model = _model(real_model)
        work = model / "work"
    elif model_at == "symlink":
        _model(real_model)
        model = tmp_path / "linked-model"
        model.symlink_to(real_model)
    else:  # dotdot
        _model(real_model)
        model = Path(f"{tmp_path}/work/../models/heft")
    points_content = (
        json.dumps({"g g > g g": [_POINT]}) if kind == "split" else json.dumps([_POINT])
    )
    if points_at == "outside":
        points = tmp_path / "points.json"
    elif points_at == "inside-work":
        points = work / "points.json"
    elif points_at == "inside-process-0":
        points = work / "process-0" / "points.json"
    elif points_at == "symlink":
        target = tmp_path / "points-real.json"
        target.write_text(points_content)
        points = tmp_path / "points-link.json"
        points.symlink_to(target)
    else:  # dotdot
        points = Path(f"{tmp_path}/work/../points.json")
    if points_at != "symlink":
        Path(points).parent.mkdir(parents=True, exist_ok=True)
        Path(points).write_text(points_content)
    if output_at == "new-outside":
        output = tmp_path / "out" / "new.json"
    elif output_at == "new-inside-work":
        output = work / "new.json"
    elif output_at == "is-points":
        output = points
    elif output_at == "dotdot-to-points":
        output = Path(
            f"{tmp_path}/work/../{Path(points).resolve().relative_to(tmp_path)}"
        )
    elif output_at == "inside-model":
        output = Path(model) / "out.json"
    elif output_at == "symlink-to-model-file":
        output = tmp_path / "out-link.json"
        output.symlink_to(Path(model).resolve() / "coupling_orders.py")
    elif output_at == "foreign-kind":
        output = tmp_path / "foreign.json"
        shutil.copyfile(_FOREIGN, output)
    else:  # own-kind
        output = tmp_path / "own.json"
        shutil.copyfile(
            _DIPOLES if kind == "dipoles" else _FIXTURES / (
                "madgraph-split-orders-heft-line-trace-traces-only.json"
            ),
            output,
        )  # fmt: skip
        if kind == "split":
            # The run's own settings, so that the update is accepted.
            payload = json.loads(output.read_text())
            payload.update(madgraph="madgraph", model=str(model), parameters=[],
                           colour="full", zerowidth_tchannel=False)  # fmt: skip
            output.write_text(json.dumps(payload))
    return model, points, work, output


@pytest.mark.parametrize("kind", ["split", "dipoles"])
def test_no_placement_of_inputs_and_output_writes_an_input(
    tmp_path: Path, monkeypatch, kind: str
) -> None:
    _stub_madgraph(monkeypatch)
    _stub_dipoles(monkeypatch)
    tool = madgraph_split_orders if kind == "split" else madgraph_colour_dipoles
    arguments = _split if kind == "split" else _dipoles
    cases = list(itertools.product(_MODELS, _POINTS, _OUTPUTS))
    for index, (model_at, points_at, output_at) in enumerate(cases):
        root = tmp_path / f"case-{index}"
        root.mkdir()
        model, points, work, output = _placement(
            root, model_at, points_at, output_at, kind
        )
        inputs = [model, points]
        before = _digests(inputs)
        listing = _listing(root)
        output_before = Path(output).read_bytes() if Path(output).is_file() else None
        refused = model_at in _REFUSED_MODELS or output_at in _REFUSED_OUTPUTS
        label = (kind, model_at, points_at, output_at)
        if refused:
            with pytest.raises(SystemExit) as error:
                tool.main(arguments(model, points, work, output))
            assert error.value.code not in (0, None), label
            assert _listing(root) == listing, label  # nothing written
            if output_before is not None:
                assert Path(output).read_bytes() == output_before, label
        else:
            assert tool.main(arguments(model, points, work, output)) == 0, label
            written = json.loads(Path(output).read_text())
            assert written["kind"] == tool._KIND, label
            # Nothing new outside the run's own directory but the output.
            private = [
                path
                for path in Path(work).resolve().iterdir()
                if path.name.startswith(("split-orders-", "colour-dipoles-"))
            ]
            assert len(private) == 1, label
            new = set(_listing(root)) - set(listing)
            output_entry = str(Path(output).resolve().relative_to(root.resolve()))
            stray = {
                entry
                for entry in new
                if not (root / entry).resolve().is_relative_to(private[0])
                and entry != output_entry
                and not output_entry.startswith(entry + "/")
            }
            assert not stray, (label, sorted(stray))
        assert _digests(inputs) == before, label
        # No temporary file of the atomic write is left beside the output.
        assert not list(Path(output).parent.glob(f".{Path(output).name}.*")), label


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
