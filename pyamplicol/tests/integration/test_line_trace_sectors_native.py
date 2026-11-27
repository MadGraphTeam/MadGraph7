# SPDX-License-Identifier: 0BSD
"""Lines-and-traces colour sectors in the recurrence and on-the-fly modes.

A colour singlet exchanged between a group of external gluons with no quark
line and a part holding the open colour lines (built-in SM + HEFT:
``g g > t t~`` through ``g g -> H* -> t t~``, ``t g > t g``,
``u u~ > z g g``, ``t g > t g g``) has the colour of open lines times closed
gluon traces, ``delta_ij tr(T^a T^b)``. Its "lines-and-traces" sectors are
built natively: full colour equals MadGraph's ``heft`` with its split orders
(QCD, QED, HIG), the leading-colour lanes agree, every single-helicity and
single-flow selection sums to the total, and a run-time change of ``MH``,
``ymt``, ``aS`` or ``aEWM1`` equals MadGraph at the changed value.

References: MadGraph5_aMC 3.7.0 standalone split orders with the ``heft``
model of UFOmodeldb at the parameters of ``built-in-sm-heft``
(``fixtures/tree/madgraph-split-orders-heft*.json``, written by
``tools/developer/madgraph_split_orders.py --orders QCD,QED,HIG
--set-param``); the two-trace reference raises the model's ``HIG``
expansion order, which MadGraph otherwise enforces per amplitude.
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

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/tree"
_MODES = ("recurrence", "on-the-fly")
_CAPABILITY = "rusticol.color.line-trace-sectors.v1"


def _references(tag: str) -> dict[str, dict[str, object]]:
    name = f"madgraph-split-orders-heft-{tag}.json"
    payload = json.loads((_FIXTURES / name).read_text(encoding="utf-8"))
    return {entry["process"]: entry for entry in payload["processes"]}


def _config(mode: str, accuracy: str, orders: dict[str, int]) -> RunConfig:
    return RunConfig(
        action="generate",
        model=ModelConfig(cache=False),
        color=ColorConfig(accuracy=accuracy),
        process=ProcessConfig(
            coupling_order_policy="explicit", max_coupling_orders=orders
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
def generate(tmp_path_factory: pytest.TempPathFactory):
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    root = tmp_path_factory.mktemp("line-trace-sectors")
    cache: dict[tuple[object, ...], Path] = {}

    def artifact(process: str, mode: str, accuracy: str, orders) -> Path:
        key = (process, mode, accuracy, json.dumps(orders, sort_keys=True))
        if key not in cache:
            path = root / f"a{len(cache)}"
            Generator(_config(mode, accuracy, orders)).generate(
                process, path, model=ModelSource.built_in_sm_heft()
            )
            cache[key] = path
        return cache[key]

    return artifact


def _real(values) -> list[float]:
    return [complex(value).real for value in values]


def _scale(row) -> float:
    return math.fsum(abs(value) for value in row)


def _allowed(order: dict[str, int], limits: dict[str, int]) -> bool:
    return all(order.get(name, 0) <= 2 * limit for name, limit in limits.items())


def _label(order: dict[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((name, power) for name, power in order.items() if power))


def _assert_matches_madgraph(runtime: Runtime, reference, limits, mode: str) -> None:
    columns = [
        index
        for index, order in enumerate(reference["squared_orders"])
        if _allowed(order, limits)
    ]
    values = _real(runtime.evaluate(reference["points"]))
    for point, (value, row) in enumerate(
        zip(values, reference["partials"], strict=True)
    ):
        expected = math.fsum(row[index] for index in columns)
        assert abs(value - expected) <= 1e-12 * _scale(row), point
    if mode != "recurrence":
        return
    split = runtime.evaluate_orders(reference["points"])
    labels = {_label(reference["squared_orders"][index]): index for index in columns}
    assert set(split.orders) == set(labels)
    for label, index in labels.items():
        for point, (actual, row) in enumerate(
            zip(_real(split.for_order(label)), reference["partials"], strict=True)
        ):
            assert abs(actual - row[index]) <= 1e-12 * _scale(row), (point, label)


# The reference table of the lines-and-traces design: (process, order limits).
_TABLE = (
    ("g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}),
    ("g g > t t~", {"QCD": 2, "QED": 1, "HIG": 1}),
    ("t g > t g", {"QCD": 2, "QED": 1, "HIG": 1}),
    ("u u~ > z g g", {"QCD": 2, "QED": 2, "HIG": 1}),
)


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(("process", "orders"), _TABLE)
def test_full_colour_matches_madgraph_heft_with_split_orders(
    generate, process: str, orders, mode: str
) -> None:
    path = generate(process, mode, "full", orders)
    manifest = json.loads((path / "artifact.json").read_text(encoding="utf-8"))
    assert _CAPABILITY in json.dumps(manifest)
    runtime = Runtime.load(path)
    _assert_matches_madgraph(runtime, _references("line-trace")[process], orders, mode)


def test_the_three_gluon_traces_of_t_g_to_t_g_g_match_madgraph(generate) -> None:
    """Closed traces of two and of three gluons (``H g g`` and ``H g g g``)."""

    orders = {"QCD": 3, "QED": 1, "HIG": 1}
    reference = json.loads(
        (_FIXTURES / "madgraph-split-orders-heft.json").read_text(encoding="utf-8")
    )
    entry = next(p for p in reference["processes"] if p["process"] == "t g > t g g")
    for mode in _MODES:
        runtime = Runtime.load(generate("t g > t g g", mode, "full", orders))
        _assert_matches_madgraph(runtime, entry, orders, mode)
    flows = {
        flow.id
        for flow in Runtime.load(
            generate("t g > t g g", "recurrence", "lc", orders)
        ).physics.color_flows
    }
    assert {"flow:3,1|2,4,5", "flow:3,1|2,5,4", "flow:3,2,1|4,5"} <= flows


@pytest.mark.parametrize(("process", "orders"), _TABLE)
def test_leading_colour_lanes_agree_and_selections_sum_to_the_total(
    generate, process: str, orders
) -> None:
    points = _references("line-trace")[process]["points"]
    runtimes = {
        mode: Runtime.load(generate(process, mode, "lc", orders)) for mode in _MODES
    }
    expected = _real(runtimes["recurrence"].evaluate(points))
    for mode, runtime in runtimes.items():
        values = _real(runtime.evaluate(points))
        for value, target in zip(values, expected, strict=True):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0), mode
        flows = [flow.id for flow in runtime.physics.color_flows]
        assert any("|" in flow for flow in flows)
        for axis, ids in (
            ("helicities", [helicity.id for helicity in runtime.physics.helicities]),
            ("color_flows", flows),
        ):
            total = [0.0] * len(points)
            for selected in ids:
                for index, value in enumerate(
                    runtime.evaluate(points, **{axis: [selected]})
                ):
                    total[index] += complex(value).real
            for value, target in zip(total, values, strict=True):
                assert value == pytest.approx(target, rel=1e-12, abs=0.0), axis


def test_leading_colour_of_the_higgs_term_is_nine_eighths_of_full_colour(
    generate,
) -> None:
    """``g g > t t~`` through the Higgs alone: one colour structure,
    ``delta_ij tr(T^a T^b)``, whose leading-colour weight N^3/4 is 9/8 of
    the exact N (N^2 - 1)/4; only the lines-and-traces flow is non-zero."""

    process, orders = "g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}
    points = _references("line-trace")[process]["points"]
    for mode in _MODES:
        full = _real(
            Runtime.load(generate(process, mode, "full", orders)).evaluate(points)
        )
        runtime = Runtime.load(generate(process, mode, "lc", orders))
        lc = _real(runtime.evaluate(points))
        for leading, exact in zip(lc, full, strict=True):
            assert leading == pytest.approx(9 / 8 * exact, rel=1e-12, abs=0.0)
        for flow in runtime.physics.color_flows:
            values = _real(runtime.evaluate(points, color_flows=[flow.id]))
            if flow.id == "flow:3,4|1,2":
                assert values == lc
            else:
                assert values == [0.0] * len(points)


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(
    ("tag", "parameters"),
    (
        ("line-trace-mh200", {"MH": 200.0}),
        ("line-trace-ymt200", {"ymt": 200.0}),
        ("line-trace-as013", {"aS": 0.13}),
        ("line-trace-aew128", {"aEWM1": 128.0}),
    ),
)
def test_rebinding_follows_madgraph_heft(generate, tag: str, parameters, mode: str):
    """The effective coupling depends on MH, MT and alpha_s, the Higgs
    propagator on MH, the top Yukawa on ymt: a run-time change equals
    MadGraph at the changed value, as does a load with the value bound."""

    orders = {"QCD": 2, "QED": 1, "HIG": 1}
    reference = _references(tag)["g g > t t~"]
    path = generate("g g > t t~", mode, "full", orders)
    runtime = Runtime.load(path)
    for name, value in parameters.items():
        runtime.set_model_parameter(name, value)
    values = _real(runtime.evaluate(reference["points"]))
    for value, expected in zip(values, reference["total"], strict=True):
        assert value == pytest.approx(expected, rel=1e-12, abs=0.0)
    bound = Runtime.load(path, model_parameters=parameters)
    assert _real(bound.evaluate(reference["points"])) == values


def test_two_closed_traces_beside_the_top_line(generate) -> None:
    """``g g > t t~ g g`` through two Higgs bosons alone: two closed traces
    beside the open line; only the three pairings of the gluons are non-zero
    at leading colour, and every lane agrees at full and leading colour."""

    orders = {"QCD": 0, "QED": 2, "HIG": 2}
    reference = _references("line-trace-two-traces")["g g > t t~ g g QCD=0 QED=2 HIG=2"]
    points = reference["points"]
    for accuracy in ("full", "lc"):
        values = {
            mode: _real(
                Runtime.load(
                    generate("g g > t t~ g g", mode, accuracy, orders)
                ).evaluate(points)
            )
            for mode in _MODES
        }
        for value, target in zip(
            values["on-the-fly"], values["recurrence"], strict=True
        ):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0)
        if accuracy == "full":
            for value, expected in zip(
                values["recurrence"], reference["total"], strict=True
            ):
                assert value == pytest.approx(expected, rel=1e-12, abs=0.0)
    runtime = Runtime.load(generate("g g > t t~ g g", "recurrence", "lc", orders))
    nonzero = {
        flow.id
        for flow in runtime.physics.color_flows
        if any(runtime.evaluate(points, color_flows=[flow.id]))
    }
    assert nonzero == {"flow:3,4|1,2|5,6", "flow:3,4|1,5|2,6", "flow:3,4|1,6|2,5"}
