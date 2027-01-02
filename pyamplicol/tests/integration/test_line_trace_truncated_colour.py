# SPDX-License-Identifier: 0BSD
"""Leading and next-to-leading colour of closed gluon traces without open lines.

``g g > g g`` and ``g g > g g g`` through Higgs exchanges (built-in SM + HEFT)
and the six-gluon three-trace ``g g > g g g g``: totals and squared-order
partials at LC and NLC equal MadGraph's ``heft`` with its colour matrix
truncated by MadGraph's own ``ColorMatrix`` at the same accuracy (the
pure-adjoint convention: NLC keeps the powers ``N^n`` and ``N^(n - 2)``), in
every mode that serves the process.

References:
``fixtures/tree/madgraph-split-orders-heft-traces-only-truncated-colour.json``
(MadGraph5_aMC 3.7.0 standalone, ``heft`` of UFOmodeldb with the ``HIG``
expansion order raised to 99 and the pseudoscalar ``h1`` decoupled, at the
parameters of ``built-in-sm-heft``).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

from pyamplicol import Generator, ModelSource, Runtime
from pyamplicol.config import (
    ColorConfig,
    EvaluatorConfig,
    EvaluatorOptimizationConfig,
    GenerationConfig,
    GenerationRelationDiscoveryConfig,
    GenerationValidationConfig,
    ModelConfig,
    ProcessConfig,
    RunConfig,
)
from pyamplicol.generation.singlet_exchange import SingletExchangeColourError

_FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures/tree/madgraph-split-orders-heft-traces-only-truncated-colour.json"
)
_MODES = ("recurrence", "compiled", "eager", "on-the-fly")
_DAG_MODES = ("compiled", "eager")
_SPLIT_MODES = ("recurrence", "compiled", "on-the-fly")
_NIGHTLY = pytest.mark.loop_nightly


def _reference(process: str, orders: dict[str, int]) -> dict[str, object]:
    payload = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    for entry in payload["processes"]:
        if entry["process"] == process and entry["orders"] == orders:
            return entry
    raise KeyError((process, orders))


def _config(
    mode: str, accuracy: str, orders: dict[str, int], **selection: object
) -> RunConfig:
    return RunConfig(
        action="generate",
        model=ModelConfig(cache=False),
        color=ColorConfig(accuracy=accuracy),
        process=ProcessConfig(
            coupling_order_policy="explicit", max_coupling_orders=orders, **selection
        ),
        generation=GenerationConfig(
            workers=1,
            emit_api_bundle=False,
            relation_discovery=GenerationRelationDiscoveryConfig(mode="off"),
            validation=GenerationValidationConfig(
                enabled=False, post_build_validation=False
            ),
        ),
        evaluator=EvaluatorConfig(
            execution_mode=mode,
            optimization=EvaluatorOptimizationConfig(cores=1),
        ),
    )


@pytest.fixture(scope="module")
def artifact_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    return tmp_path_factory.mktemp("truncated-colour")


def _label(order: dict[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((name, power) for name, power in order.items() if power))


def _real(values) -> list[float]:
    return [complex(value).real for value in values]


_CASES = (
    pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}),
    pytest.param("g g > g g", {"QCD": 2, "QED": 0, "HIG": 2}, marks=_NIGHTLY),
    pytest.param("g g > g g g", {"QCD": 1, "QED": 0, "HIG": 2}, marks=_NIGHTLY),
    pytest.param("g g > g g g g", {"QCD": 0, "QED": 1, "HIG": 3}, marks=_NIGHTLY),
)


@pytest.mark.parametrize("accuracy", ["lc", "nlc"])
@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(("process", "orders"), _CASES)
def test_truncated_colour_of_closed_traces_matches_madgraph(
    artifact_root: Path, process: str, orders, mode: str, accuracy: str
) -> None:
    """Totals and every squared-order partial at LC and NLC. The eager mode
    refuses, typed, a closed trace of three gluons (``g g > g g g``) and
    three closed traces (``g g > g g g g``)."""

    reference = _reference(process, orders)
    expected = reference[accuracy]
    name = process.replace(" ", "_")
    path = artifact_root / f"{name}-{mode}-{accuracy}-{orders['QCD']}"
    refusal = None
    if mode == "eager" and process == "g g > g g g":
        refusal = "trace of three or more gluons"
    elif mode == "eager" and process == "g g > g g g g":
        # Three closed traces, some groupings with traces of three gluons: the
        # eager mode refuses, typed, naming the first uncarried sector.
        refusal = "three or more gluon"
    if refusal is not None:
        with pytest.raises(SingletExchangeColourError, match=refusal):
            Generator(_config(mode, accuracy, orders)).generate(
                process, path, model=ModelSource.built_in_sm_heft()
            )
        return
    Generator(_config(mode, accuracy, orders)).generate(
        process, path, model=ModelSource.built_in_sm_heft()
    )
    runtime = Runtime.load(path)
    points = reference["points"]
    for point, (value, total, row) in enumerate(
        zip(
            _real(runtime.evaluate(points)),
            expected["total"],
            expected["partials"],
            strict=True,
        )
    ):
        scale = math.fsum(abs(entry) for entry in row)
        assert abs(value - total) <= 1e-12 * scale, (point, value, total)
    if mode not in _SPLIT_MODES:
        return
    split = runtime.evaluate_orders(points)
    labels = {
        _label(order): index for index, order in enumerate(reference["squared_orders"])
    }
    for label, index in labels.items():
        got = (
            _real(split.for_order(label))
            if label in split.orders
            else [0.0] * len(points)
        )
        for point, (actual, row) in enumerate(
            zip(got, expected["partials"], strict=True)
        ):
            scale = math.fsum(abs(entry) for entry in row)
            assert abs(actual - row[index]) <= 1e-12 * scale, (point, label)


@_NIGHTLY
def test_three_closed_traces_in_the_compiled_mode(tmp_path: Path) -> None:
    """``g g > g g g g`` through three Higgs bosons: the compiled mode equals
    MadGraph at full colour and the recurrence lane flow by flow at leading
    colour; a single three-trace sector, two of them and a cap keep their
    complete values."""

    process, orders = "g g > g g g g", {"QCD": 0, "QED": 1, "HIG": 3}
    reference = _reference(process, orders)
    points = reference["points"]
    model = ModelSource.built_in_sm_heft()

    def runtime(name: str, mode: str, accuracy: str, **selection: object) -> Runtime:
        path = tmp_path / name
        Generator(_config(mode, accuracy, orders, **selection)).generate(
            process, path, model=model
        )
        return Runtime.load(path)

    full = runtime("full", "compiled", "full")
    for point, (value, total, row) in enumerate(
        zip(
            _real(full.evaluate(points)),
            reference["full"]["total"],
            reference["full"]["partials"],
            strict=True,
        )
    ):
        scale = math.fsum(abs(entry) for entry in row)
        assert abs(value - total) <= 1e-12 * scale, (point, value, total)
    compiled = runtime("lc", "compiled", "lc")
    recurrence = runtime("lc-recurrence", "recurrence", "lc")
    flows = [flow.id for flow in recurrence.physics.color_flows]
    assert {flow.id for flow in compiled.physics.color_flows} == set(flows)
    values = {
        flow: _real(compiled.evaluate(points, color_flows=[flow])) for flow in flows
    }
    for flow in flows:
        for value, target in zip(
            values[flow],
            _real(recurrence.evaluate(points, color_flows=[flow])),
            strict=True,
        ):
            assert value == pytest.approx(target, rel=1e-10, abs=1e-300), flow
    # Sectors 250-264 of the 265 are the fifteen three-trace pairings.
    for index, (selection, count) in enumerate(
        (
            ({"selected_color_sector_ids": [250]}, 1),
            ({"selected_color_sector_ids": [257, 264]}, 2),
            ({"max_color_sectors": 251}, 251),
        )
    ):
        subset = runtime(f"subset-{index}", "compiled", "lc", **selection)
        kept = [flow.id for flow in subset.physics.color_flows]
        assert len(kept) == count, selection
        expected = [
            math.fsum(values[flow][point] for flow in kept)
            for point in range(len(points))
        ]
        for value, target in zip(_real(subset.evaluate(points)), expected, strict=True):
            assert value == pytest.approx(target, rel=1e-10, abs=1e-300), selection


@_NIGHTLY
@pytest.mark.parametrize(
    ("process", "orders", "fixed"),
    [
        # Sector 25 is |1,2|3,5,4: the trace through the root gluon 5.
        pytest.param("g g > g g g", {"QCD": 1, "QED": 0, "HIG": 2}, 25, id="ggggg"),
        pytest.param("t g > t g g", {"QCD": 3, "QED": 1, "HIG": 1}, 0, id="tgtgg"),
    ],
)
def test_closed_traces_of_three_gluons_in_the_compiled_mode(
    tmp_path: Path, process: str, orders, fixed: int
) -> None:
    """A closed trace of three gluons (``H g g g``, or ``H g g`` with a gluon
    splitting): the compiled mode equals the recurrence lane at LC (flow by
    flow), NLC and full colour, and a fixed sector keeps its complete value."""

    payload = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "fixtures/tree/madgraph-split-orders-heft-line-trace-hig2.json"
        ).read_text(encoding="utf-8")
    )
    points = payload["processes"][0]["points"][:2]
    model = ModelSource.built_in_sm_heft()

    def runtime(name: str, mode: str, accuracy: str, **selection: object) -> Runtime:
        path = tmp_path / name
        Generator(_config(mode, accuracy, orders, **selection)).generate(
            process, path, model=model
        )
        return Runtime.load(path)

    if process.startswith("g g"):
        points = _reference(process, orders)["points"]
    for accuracy in ("lc", "nlc", "full"):
        compiled = runtime(f"c-{accuracy}", "compiled", accuracy)
        recurrence = runtime(f"r-{accuracy}", "recurrence", accuracy)
        for value, target in zip(
            _real(compiled.evaluate(points)),
            _real(recurrence.evaluate(points)),
            strict=True,
        ):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0), accuracy
        if accuracy != "lc":
            continue
        flows = [flow.id for flow in recurrence.physics.color_flows]
        assert {flow.id for flow in compiled.physics.color_flows} == set(flows)
        values = {
            flow: _real(compiled.evaluate(points, color_flows=[flow])) for flow in flows
        }
        for flow in flows:
            for value, target in zip(
                values[flow],
                _real(recurrence.evaluate(points, color_flows=[flow])),
                strict=True,
            ):
                assert value == pytest.approx(target, rel=1e-12, abs=1e-300), flow
        subset = runtime("fixed", "compiled", "lc", selected_color_sector_ids=[fixed])
        (kept,) = [flow.id for flow in subset.physics.color_flows]
        assert any(values[kept]), kept
        for value, target in zip(
            _real(subset.evaluate(points)), values[kept], strict=True
        ):
            assert value == pytest.approx(target, rel=1e-12, abs=1e-300), kept


_COLOURLESS_FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures/tree/madgraph-split-orders-heft-colourless-truncated-colour.json"
)


def _colourless_reference(process: str) -> dict[str, object]:
    payload = json.loads(_COLOURLESS_FIXTURE.read_text(encoding="utf-8"))
    return next(entry for entry in payload["processes"] if entry["process"] == process)


_COLOURLESS = (
    pytest.param("z z > g g g"),
    pytest.param("h h > g g g"),
    pytest.param("g z > g z h", marks=_NIGHTLY),
    pytest.param("z z > h g g", marks=_NIGHTLY),
    pytest.param("h h > g g g g", marks=_NIGHTLY),
    pytest.param("h h > g g", marks=_NIGHTLY),
)


@pytest.mark.parametrize("accuracy", ["lc", "nlc", "full"])
@pytest.mark.parametrize("mode", ["recurrence", "compiled", "on-the-fly"])
@pytest.mark.parametrize("process", _COLOURLESS)
def test_colourless_states_with_gluons_match_madgraph(
    artifact_root: Path, process: str, mode: str, accuracy: str
) -> None:
    """Gluons alone carry the colour beside colourless states (a closure at a
    gluon): totals and partials at LC, NLC and full colour equal MadGraph heft
    (its colour matrix truncated at LC and NLC). Three gluons: the two
    orientations of the trace overlap by ``-2 N_c`` at NLC."""

    reference = _colourless_reference(process)
    orders = reference["orders"]
    expected = reference[accuracy]
    name = process.replace(" ", "_").replace("~", "x")
    path = artifact_root / f"colourless-{name}-{mode}-{accuracy}"
    Generator(_config(mode, accuracy, orders)).generate(
        process, path, model=ModelSource.built_in_sm_heft()
    )
    runtime = Runtime.load(path)
    points = reference["points"]
    for point, (value, total, row) in enumerate(
        zip(
            _real(runtime.evaluate(points)),
            expected["total"],
            expected["partials"],
            strict=True,
        )
    ):
        scale = math.fsum(abs(entry) for entry in row)
        assert abs(value - total) <= 1e-12 * scale, (point, value, total)
    if mode not in _SPLIT_MODES:
        return
    split = runtime.evaluate_orders(points)
    for index, order in enumerate(reference["squared_orders"]):
        label = _label(order)
        got = (
            _real(split.for_order(label))
            if label in split.orders
            else [0.0] * len(points)
        )
        for point, (actual, row) in enumerate(
            zip(got, expected["partials"], strict=True)
        ):
            scale = math.fsum(abs(entry) for entry in row)
            assert abs(actual - row[index]) <= 1e-12 * scale, (point, label)
