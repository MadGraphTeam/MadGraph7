# SPDX-License-Identifier: 0BSD
"""Lines-and-traces colour sectors in the recurrence and on-the-fly modes.

A colour singlet exchanged between a group of external gluons with no quark
line and a part holding the open colour lines (built-in SM + HEFT:
``g g > t t~`` through ``g g -> H* -> t t~``, ``t g > t g``,
``u u~ > z g g``, ``t g > t g g``) has the colour of open lines times closed
gluon traces, ``delta_ij tr(T^a T^b)``; with no quark line at all
(``g g > g g`` through Higgs exchanges) the colour is closed traces alone,
``tr(T^a T^b) tr(T^c T^d)``. Its "lines-and-traces" sectors (zero or more
open lines times one or more closed traces) are built natively: full colour
equals MadGraph's ``heft`` with its split orders (QCD, QED, HIG), the
leading-colour lanes agree, every single-helicity and single-flow selection
sums to the total, and a run-time change of ``MH``, ``ymt``, ``aS`` or
``aEWM1`` equals MadGraph at the changed value.

The default tier holds one process per mechanism (open line with a trace,
traces alone); the rest of the table is ``loop_nightly``.

References: MadGraph5_aMC 3.7.0 standalone split orders with the ``heft``
model of UFOmodeldb at the parameters of ``built-in-sm-heft``
(``fixtures/tree/madgraph-split-orders-heft*.json``, written by
``tools/developer/madgraph_split_orders.py --orders QCD,QED,HIG
--set-param``). The two-trace and traces-only references raise the
model's ``HIG`` expansion order from 1 (which MadGraph otherwise enforces per
amplitude) to 99; at ``HIG`` 2 MadGraph's ``heft`` also exchanges the
pseudoscalar ``h1``, which ``built-in-sm-heft`` does not have, so those
references decouple it (``MASS:9000006=1e9``), as their fixtures record.
"""

from __future__ import annotations

import importlib.util
import json
import math
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from pyamplicol import Generator, ModelSource, Runtime
from pyamplicol.api.errors import GenerationError
from pyamplicol.assets.prepared_models import (
    BUILTIN_SM_HEFT_JIT_O2,
    packaged_prepared_model_path,
)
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

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/tree"
_MODES = ("recurrence", "compiled", "eager", "on-the-fly")
_DAG_MODES = ("compiled", "eager")
_CAPABILITY = "rusticol.color.line-trace-sectors.v1"
_NIGHTLY = pytest.mark.loop_nightly


def _references(tag: str) -> dict[str, dict[str, object]]:
    name = f"madgraph-split-orders-heft-{tag}.json"
    payload = json.loads((_FIXTURES / name).read_text(encoding="utf-8"))
    return {entry["process"]: entry for entry in payload["processes"]}


def _config(mode: str, accuracy: str, orders: dict[str, int], **selection) -> RunConfig:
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


@contextmanager
def _plan_model(mode: str):
    """The model of a dry run: the compiled modes read the packaged prepared
    HEFT model (a dry run compiles no model source, and the tests keep no
    model cache); the tree modes take the source."""

    if mode in _DAG_MODES:
        with packaged_prepared_model_path(BUILTIN_SM_HEFT_JIT_O2) as path:
            yield ModelSource.from_path(path)
    else:
        yield ModelSource.built_in_sm_heft()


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
    if mode not in ("recurrence", "compiled"):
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
# The default tier keeps one entry: the Higgs exchange beside QCD.
_TABLE = (
    pytest.param("g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}, marks=_NIGHTLY),
    pytest.param("g g > t t~", {"QCD": 2, "QED": 1, "HIG": 1}),
    pytest.param("t g > t g", {"QCD": 2, "QED": 1, "HIG": 1}, marks=_NIGHTLY),
    pytest.param("u u~ > z g g", {"QCD": 2, "QED": 2, "HIG": 1}, marks=_NIGHTLY),
)


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(("process", "orders"), _TABLE)
def test_full_colour_matches_madgraph_heft_with_split_orders(
    generate, process: str, orders, mode: str
) -> None:
    path = generate(process, mode, "full", orders)
    if mode in ("recurrence", "on-the-fly"):
        # A full-colour compiled or eager artifact sums the colour in its
        # evaluator: an older reader evaluates it as it is, so it requires
        # no capability (its LC flows do, ``flow:...|...``).
        manifest = json.loads((path / "artifact.json").read_text(encoding="utf-8"))
        assert _CAPABILITY in json.dumps(manifest)
    runtime = Runtime.load(path)
    _assert_matches_madgraph(runtime, _references("line-trace")[process], orders, mode)


@_NIGHTLY
def test_the_three_gluon_traces_of_t_g_to_t_g_g_match_madgraph(generate) -> None:
    """Closed traces of two and of three gluons (``H g g`` and ``H g g g``):
    every mode but the eager one equals MadGraph; the eager mode refuses."""

    orders = {"QCD": 3, "QED": 1, "HIG": 1}
    reference = json.loads(
        (_FIXTURES / "madgraph-split-orders-heft.json").read_text(encoding="utf-8")
    )
    entry = next(p for p in reference["processes"] if p["process"] == "t g > t g g")
    for mode in _MODES:
        if mode == "eager":
            # The eager mode refuses traces of three gluons.
            with pytest.raises(SingletExchangeColourError, match="three or more"):
                generate("t g > t g g", mode, "full", orders)
            continue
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


@_NIGHTLY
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
                assert values == pytest.approx(lc, rel=1e-14, abs=0.0)
            else:
                assert values == [0.0] * len(points)


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(
    ("tag", "parameters"),
    (
        pytest.param("line-trace-mh200", {"MH": 200.0}),
        pytest.param("line-trace-ymt200", {"ymt": 200.0}, marks=_NIGHTLY),
        pytest.param("line-trace-as013", {"aS": 0.13}, marks=_NIGHTLY),
        pytest.param("line-trace-aew128", {"aEWM1": 128.0}, marks=_NIGHTLY),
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


@_NIGHTLY
def test_two_closed_traces_beside_the_top_line(generate) -> None:
    """``g g > t t~ g g`` through two Higgs bosons alone: two closed traces
    beside the open line; only the three pairings of the gluons are non-zero
    at leading colour, and the recurrence, on-the-fly and compiled lanes agree
    at leading, next-to-leading and full colour (full: MadGraph), flow by
    flow at leading colour. The eager mode refuses, typed."""

    orders = {"QCD": 0, "QED": 2, "HIG": 2}
    reference = _references("line-trace-two-traces")["g g > t t~ g g QCD=0 QED=2 HIG=2"]
    points = reference["points"]
    served = ("recurrence", "on-the-fly", "compiled")
    for accuracy in ("full", "nlc", "lc"):
        # Two closed traces beside an open line (and, in other groupings,
        # traces of four gluons): the eager mode refuses.
        with pytest.raises(SingletExchangeColourError, match="refused in the eager"):
            generate("g g > t t~ g g", "eager", accuracy, orders)
        runtimes = {
            mode: Runtime.load(generate("g g > t t~ g g", mode, accuracy, orders))
            for mode in served
        }
        values = {
            mode: _real(runtime.evaluate(points)) for mode, runtime in runtimes.items()
        }
        for mode in ("on-the-fly", "compiled"):
            for value, target in zip(values[mode], values["recurrence"], strict=True):
                assert value == pytest.approx(target, rel=1e-12, abs=0.0), mode
        if accuracy == "full":
            for value, expected in zip(
                values["recurrence"], reference["total"], strict=True
            ):
                assert value == pytest.approx(expected, rel=1e-12, abs=0.0)
        if accuracy == "lc":
            flows = [flow.id for flow in runtimes["recurrence"].physics.color_flows]
            assert {
                flow.id for flow in runtimes["compiled"].physics.color_flows
            } == set(flows)
            for flow in flows:
                for value, target in zip(
                    _real(runtimes["compiled"].evaluate(points, color_flows=[flow])),
                    _real(runtimes["recurrence"].evaluate(points, color_flows=[flow])),
                    strict=True,
                ):
                    assert value == pytest.approx(target, rel=1e-12, abs=1e-300), flow
    runtime = Runtime.load(generate("g g > t t~ g g", "recurrence", "lc", orders))
    nonzero = {
        flow.id
        for flow in runtime.physics.color_flows
        if any(runtime.evaluate(points, color_flows=[flow.id]))
    }
    assert nonzero == {"flow:3,4|1,2|5,6", "flow:3,4|1,5|2,6", "flow:3,4|1,6|2,5"}


@_NIGHTLY
def test_two_closed_traces_beside_the_top_line_compiled_subsets(
    generate, tmp_path: Path
) -> None:
    """The compiled mode serves a cap and each single sector of the
    two-trace pairings: the kept flows have their complete values and the
    selection sums them."""

    orders = {"QCD": 0, "QED": 2, "HIG": 2}
    process = "g g > t t~ g g"
    reference = _references("line-trace-two-traces")["g g > t t~ g g QCD=0 QED=2 HIG=2"]
    points = reference["points"]
    complete = Runtime.load(generate(process, "compiled", "lc", orders))
    flows = [flow.id for flow in complete.physics.color_flows]
    values = {
        flow: _real(complete.evaluate(points, color_flows=[flow])) for flow in flows
    }
    # The pairings are the plan's sectors 42, 43 and 44 (of 45).
    pairings = ("flow:3,4|1,2|5,6", "flow:3,4|1,5|2,6", "flow:3,4|1,6|2,5")
    selections: list[dict[str, object]] = [
        {"selected_color_sector_ids": [sector]} for sector in (42, 43, 44)
    ]
    selections.append({"max_color_sectors": 43})
    for index, selection in enumerate(selections):
        path = tmp_path / f"s{index}"
        Generator(_config("compiled", "lc", orders, **selection)).generate(
            process, path, model=ModelSource.built_in_sm_heft()
        )
        subset = Runtime.load(path)
        kept = [flow.id for flow in subset.physics.color_flows]
        expected = [
            math.fsum(values[flow][i] for flow in kept) for i in range(len(points))
        ]
        for value, target in zip(_real(subset.evaluate(points)), expected, strict=True):
            assert value == pytest.approx(target, rel=1e-12, abs=1e-300), selection
        for flow in kept:
            for value, target in zip(
                _real(subset.evaluate(points, color_flows=[flow])),
                values[flow],
                strict=True,
            ):
                assert value == pytest.approx(target, rel=1e-12, abs=1e-300), flow
        if "selected_color_sector_ids" in selection:
            assert kept == [pairings[index]]
        else:
            assert pairings[0] in kept and len(kept) == 43


# Traces alone (no quark line): Higgs exchanges between gluon pairs, alone and
# beside QCD, and with a third gluon on a three-gluon trace.
_TRACES_ONLY = (
    pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}),
    pytest.param("g g > g g", {"QCD": 2, "QED": 0, "HIG": 2}, marks=_NIGHTLY),
    pytest.param("g g > g g g", {"QCD": 1, "QED": 0, "HIG": 2}, marks=_NIGHTLY),
)


def _traces_only_reference(process: str, orders) -> dict[str, object]:
    limits = " ".join(f"{name}={power}" for name, power in orders.items())
    return _references("line-trace-traces-only")[f"{process} {limits}"]


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(("process", "orders"), _TRACES_ONLY)
def test_closed_traces_without_open_lines_match_madgraph(
    generate, process: str, orders, mode: str
) -> None:
    """Every gluon in a closed trace, no open line: the metric between two
    pairings is the product of their trace contractions, ``(N^2 - 1)`` between
    different pairings against ``(N^2 - 1)^2`` on the diagonal. The
    reference raises MadGraph's ``HIG`` expansion order to 99 and decouples
    the pseudoscalar ``h1`` (``MASS:9000006=1e9``)."""

    if mode == "eager" and process == "g g > g g g":
        # A closed trace of three gluons: the eager mode refuses.
        with pytest.raises(SingletExchangeColourError, match="three or more"):
            generate(process, mode, "full", orders)
        return
    path = generate(process, mode, "full", orders)
    runtime = Runtime.load(path)
    _assert_matches_madgraph(
        runtime, _traces_only_reference(process, orders), orders, mode
    )


@_NIGHTLY
def test_closed_traces_without_open_lines_at_leading_colour(generate) -> None:
    """``g g > g g`` through Higgs exchanges alone: only the three pairings
    ``flow:|1,2|3,4``, ``flow:|1,3|2,4`` and ``flow:|1,4|2,3`` are non-zero,
    the lanes agree and the single-flow selections sum to the total."""

    orders = {"QCD": 0, "QED": 0, "HIG": 2}
    points = _traces_only_reference("g g > g g", orders)["points"]
    runtimes = {
        mode: Runtime.load(generate("g g > g g", mode, "lc", orders)) for mode in _MODES
    }
    expected = _real(runtimes["recurrence"].evaluate(points))
    for mode, runtime in runtimes.items():
        values = _real(runtime.evaluate(points))
        for value, target in zip(values, expected, strict=True):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0), mode
        total = [0.0] * len(points)
        nonzero = set()
        for flow in runtime.physics.color_flows:
            selected = _real(runtime.evaluate(points, color_flows=[flow.id]))
            if any(selected):
                nonzero.add(flow.id)
            total = [a + b for a, b in zip(total, selected, strict=True)]
        assert nonzero == {"flow:|1,2|3,4", "flow:|1,3|2,4", "flow:|1,4|2,3"}
        for value, target in zip(total, values, strict=True):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0), mode


# One ordered sector list: the dry run, a fixed sector selection and the
# sector cap see the lines-and-traces sectors after the existing ones.
_SECTOR_AXIS = (
    pytest.param("g g > t t~", {"QCD": 2, "QED": 1, "HIG": 1}, 3, id="line-trace"),
    pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, 9, id="traces-only"),
)


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(("process", "orders", "count"), _SECTOR_AXIS)
def test_the_dry_run_counts_the_sectors_of_the_artifact(
    generate, process: str, orders, count: int, mode: str
) -> None:
    with _plan_model(mode) as model:
        plan = Generator(_config(mode, "lc", orders)).plan(process, model=model)
    (record,) = plan.estimated_coverage["processes"]
    runtime = Runtime.load(generate(process, mode, "lc", orders))
    assert record["color_sector_count"] == len(runtime.physics.color_flows) == count
    assert record["color_coverage"] == "complete"


@pytest.mark.parametrize(
    ("process", "orders", "count"),
    [_SECTOR_AXIS[0], pytest.param(*_SECTOR_AXIS[1].values, marks=_NIGHTLY)],
)
def test_each_sector_generated_alone_equals_its_selection(
    generate, tmp_path: Path, process: str, orders, count: int
) -> None:
    """Every sector of the public axis, the lines-and-traces ones included,
    is a recurrence artifact of its own whose value is the selection of its
    flow in the complete artifact; the sectors sum to the inclusive value.
    Beside closed traces alone a single trace without a tree at these orders
    (pure Higgs exchange) is zero in the complete artifact and refused alone
    with that reason."""

    points = (
        _references("line-trace")[process]["points"]
        if process == "g g > t t~"
        else _traces_only_reference(process, orders)["points"]
    )
    complete = Runtime.load(generate(process, "recurrence", "lc", orders))
    on_the_fly = Runtime.load(generate(process, "on-the-fly", "lc", orders))
    ids = [flow.id for flow in complete.physics.color_flows]
    assert ids == [flow.id for flow in on_the_fly.physics.color_flows]
    assert len(ids) == count and any("|" in flow for flow in ids)
    total = [0.0] * len(points)
    for index, flow in enumerate(ids):
        expected = _real(complete.evaluate(points, color_flows=[flow]))
        path = tmp_path / f"sector-{index}"
        generator = Generator(
            _config("recurrence", "lc", orders, selected_color_sector_ids=[index])
        )
        if "|" not in flow and not any(value != 0.0 for value in expected):
            # The same answer in every lane: zero at evaluation-time selection
            # (on-the-fly refuses every generation-time selection by its rule).
            assert not any(
                value != 0.0
                for value in _real(on_the_fly.evaluate(points, color_flows=[flow]))
            )
            with pytest.raises(GenerationError, match="have no tree"):
                generator.generate(process, path, model=ModelSource.built_in_sm_heft())
            continue
        generator.generate(process, path, model=ModelSource.built_in_sm_heft())
        alone = Runtime.load(path)
        assert [entry.id for entry in alone.physics.color_flows] == [flow]
        for point, (value, target) in enumerate(
            zip(_real(alone.evaluate(points)), expected, strict=True)
        ):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0), (flow, point)
            total[point] += value
    for value, target in zip(total, _real(complete.evaluate(points)), strict=True):
        assert value == pytest.approx(target, rel=1e-12, abs=0.0)


@_NIGHTLY
@pytest.mark.parametrize("mode", _MODES)
def test_the_sector_cap_counts_the_lines_and_traces_sectors(
    generate, tmp_path: Path, mode: str
) -> None:
    """``g g > g g`` through Higgs exchanges has six single-trace and three
    double-trace sectors. Each lane keeps its rule for a cap: recurrence
    refuses a truncated colour plan (a cap below the count; a cap equal to
    it leaves no sector out and truncates nothing) and
    serves the complete plan above it; the compiled mode serves a truncated
    plan as selected coverage (its DAG built on the complete plan); eager
    refuses a truncating cap; on-the-fly refuses any cap."""

    process, orders = "g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}
    points = _traces_only_reference(process, orders)["points"]
    inclusive = _real(
        Runtime.load(generate(process, mode, "lc", orders)).evaluate(points)
    )
    for cap in (7, 8, 9, 10):
        config = _config(mode, "lc", orders, max_color_sectors=cap)
        path = tmp_path / f"cap-{cap}"
        if mode == "eager" and cap < 9:
            # The eager mode (being deprecated) refuses a truncating cap of a
            # plan with closed traces, typed.
            with pytest.raises(SingletExchangeColourError, match="eager mode"):
                Generator(config).generate(
                    process, path, model=ModelSource.built_in_sm_heft()
                )
            continue
        if mode == "on-the-fly":
            with pytest.raises(GenerationError, match="max_color_sectors"):
                Generator(config).generate(
                    process, path, model=ModelSource.built_in_sm_heft()
                )
            continue
        with _plan_model(mode) as model:
            (record,) = (
                Generator(config)
                .plan(process, model=model)
                .estimated_coverage["processes"]
            )
        assert record["color_sector_count"] == min(cap, 9)
        assert record["color_coverage"] == ("complete" if cap >= 9 else "selected")
        if cap < 9 and mode in _DAG_MODES:
            # The compiled modes serve a capped plan as selected coverage: its
            # flows are the first sectors of the axis, its value their sum.
            Generator(config).generate(
                process, path, model=ModelSource.built_in_sm_heft()
            )
            capped = Runtime.load(path)
            complete = Runtime.load(generate(process, mode, "lc", orders))
            ids = [flow.id for flow in complete.physics.color_flows][: min(cap, 9)]
            assert [flow.id for flow in capped.physics.color_flows] == ids
            expected = [0.0] * len(points)
            for flow in ids:
                for index, value in enumerate(
                    _real(complete.evaluate(points, color_flows=[flow]))
                ):
                    expected[index] += value
            for value, target in zip(
                _real(capped.evaluate(points)), expected, strict=True
            ):
                assert value == pytest.approx(target, rel=1e-12, abs=1e-300)
            continue
        if cap < 9:
            with pytest.raises(GenerationError, match="truncated color plans"):
                Generator(config).generate(
                    process, path, model=ModelSource.built_in_sm_heft()
                )
            continue
        Generator(config).generate(process, path, model=ModelSource.built_in_sm_heft())
        capped = Runtime.load(path)
        assert len(capped.physics.color_flows) == 9
        for value, target in zip(
            _real(capped.evaluate(points)), inclusive, strict=True
        ):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0)


def test_the_plan_of_six_gluons_beside_a_top_line_takes_seconds(monkeypatch) -> None:
    """``g g > t t~ g g g g`` (QCD <= 6, QED <= 1, HIG <= 1) has 57 candidate
    closed-trace groups and 202 disjoint groupings of them, of which a tree
    closes only the 57 single traces (each trace needs its own HIG vertex);
    both lanes plan its 1,764 LC sectors (720 open-line words, then for each
    grouping the open-line words of the remaining gluons times the cyclic
    words of the trace) without enumerating the subsets of the candidates.
    The eager dry run refuses it as its generation does (traces of three or
    more gluons)."""

    import time

    import pyamplicol.generation.service as service

    seen: list[tuple[tuple[tuple[int, ...], ...], ...]] = []
    original = service.closed_trace_groupings

    def recorded(*args, **kwargs):
        seen.append(original(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(service, "closed_trace_groupings", recorded)
    orders = {"QCD": 6, "QED": 1, "HIG": 1}
    for mode in _MODES:
        seen.clear()
        started = time.perf_counter()
        with _plan_model(mode) as model:
            if mode == "eager":
                with pytest.raises(SingletExchangeColourError, match="three or more"):
                    Generator(_config(mode, "lc", orders)).plan(
                        "g g > t t~ g g g g", model=model
                    )
                assert time.perf_counter() - started < 300.0, mode
                continue
            (record,) = (
                Generator(_config(mode, "lc", orders))
                .plan("g g > t t~ g g g g", model=model)
                .estimated_coverage["processes"]
            )
        assert time.perf_counter() - started < 300.0, mode
        (groupings,) = set(seen)
        assert len(groupings) == 57, mode
        assert all(len(grouping) == 1 for grouping in groupings), mode
        expected = math.factorial(6) + sum(
            math.factorial(6 - sum(len(trace) for trace in grouping))
            * math.prod(math.factorial(len(trace) - 1) for trace in grouping)
            for grouping in groupings
        )
        assert record["color_sector_count"] == expected == 1764, mode
        assert record["color_coverage"] == "complete", mode


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("accuracy", ["full", pytest.param("nlc", marks=_NIGHTLY)])
def test_two_open_lines_beside_a_closed_trace_match_madgraph(
    generate, accuracy: str, mode: str
) -> None:
    """``g g > t t~ u u~`` through ``g g -> H*`` beside two open lines: the
    sectors that permute whole open strings around the same closed trace
    alias one colour tensor (one owner in the contraction, the structural-zero
    certificate and the helicity-selector companion). Full colour and NLC
    (which keeps every power of N_c here) equal MadGraph heft in recurrence
    and on-the-fly; the compiled and eager modes refuse it, typed."""

    orders = {"QCD": 2, "QED": 1, "HIG": 1}
    if mode in _DAG_MODES:
        # A colour singlet joining the two quark lines through a vertex with
        # gluons alone: the compiled colour engine refuses, typed.
        with pytest.raises(SingletExchangeColourError, match="two quark lines"):
            generate("g g > t t~ u u~", mode, accuracy, orders)
        return
    (reference,) = _references("line-trace-two-lines").values()
    runtime = Runtime.load(generate("g g > t t~ u u~", mode, accuracy, orders))
    _assert_matches_madgraph(runtime, reference, orders, mode)


@pytest.mark.parametrize("mode", ["recurrence", "on-the-fly", "compiled", "eager"])
def test_lines_and_traces_artifacts_declare_their_capability(generate, mode: str):
    """An artifact with lines-and-traces flows declares the capability on
    the runtime and on each process, so a reader without it refuses the
    artifact by that declaration instead of misreading its flows (the eager
    plan keys such a flow by its segmented ID). ``g g > g g`` through Higgs
    exchanges holds traces-only flows whose flattened words equal those of
    single traces (``flow:|1,2|3,4`` and ``flow:1,2,3,4``); each selection
    resolves to its own flow and the selections sum to the total."""

    import pyamplicol.generation.service as service

    if mode in {"compiled", "eager"} and (
        mode not in service._LINE_TRACE_EXECUTION_MODES
    ):
        pytest.skip(f"this head refuses lines-and-traces sectors in {mode}")
    process, orders = "g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}
    path = generate(process, mode, "lc", orders)
    manifest = json.loads((path / "artifact.json").read_text(encoding="utf-8"))
    for owner in (manifest["runtime"], *manifest["processes"]):
        assert _CAPABILITY in owner["required_runtime_capabilities"]
    runtime = Runtime.load(path)
    points = _traces_only_reference(process, orders)["points"]
    flows = [flow.id for flow in runtime.physics.color_flows]
    assert "flow:1,2,3,4" in flows and "flow:|1,2|3,4" in flows
    total = [0.0] * len(points)
    for flow in flows:
        for index, value in enumerate(
            _real(runtime.evaluate(points, color_flows=[flow]))
        ):
            total[index] += value
    for value, target in zip(total, _real(runtime.evaluate(points)), strict=True):
        assert value == pytest.approx(target, rel=1e-12, abs=0.0)


_CLOSED_TRACE_CLASSES = (
    pytest.param("g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}, id="trace-beside-line"),
    pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, id="two-traces"),
    pytest.param(
        "g g > t t~ g g",
        {"QCD": 0, "QED": 2, "HIG": 2},
        id="two-traces-beside-line",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "g g > g g g g",
        {"QCD": 0, "QED": 1, "HIG": 3},
        id="three-traces",
        marks=_NIGHTLY,
    ),
    pytest.param("g g > g g g", {"QCD": 1, "QED": 0, "HIG": 2}, id="three-gluon-trace"),
    pytest.param(
        "g g > u u~ d d~",
        {"QCD": 0, "QED": 3, "HIG": 1},
        id="trace-beside-two-lines",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "d~ d > t~ t g", {"QCD": 99, "QED": 99, "HIG": 1}, id="singlet-between-lines"
    ),
    pytest.param(
        "u u~ > d d~ t t~",
        {"QCD": 2, "QED": 1, "HIG": 1},
        id="virtual-gluons-into-the-vertex",
        marks=_NIGHTLY,
    ),
)


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(("process", "orders"), _CLOSED_TRACE_CLASSES)
def test_the_dry_run_lists_what_generation_serves(
    tmp_path: Path, process: str, orders, mode: str
) -> None:
    """For every closed-trace class and every mode the dry run and generation
    agree: what generation serves the dry run lists, what it refuses the dry
    run refuses with the same typed error and reason, before any work."""

    from dataclasses import replace

    config = _config(mode, "lc", orders)
    try:
        with _plan_model(mode) as model:
            Generator(replace(config, model=ModelConfig())).plan(process, model=model)
    except SingletExchangeColourError as error:
        planned: str | None = str(error)
    else:
        planned = None
    output = tmp_path / "artifact"
    if planned is None:
        Generator(config).generate(
            process, output, model=ModelSource.built_in_sm_heft()
        )
        assert Runtime.load(output).physics.color_flows
        return
    with pytest.raises(SingletExchangeColourError) as refused:
        Generator(config).generate(
            process, output, model=ModelSource.built_in_sm_heft()
        )
    assert str(refused.value).endswith(planned)
    assert not output.exists()


def test_a_trace_beside_two_lines_in_the_compiled_mode(generate) -> None:
    """``g g > u u~ d d~`` at QCD 0 (the gluons fuse into a Higgs that decays
    through Z or W pairs into both quark lines): the compiled mode equals the
    recurrence lane flow by flow at leading colour and at next-to-leading
    colour, and MadGraph at full colour; the eager mode refuses, typed."""

    orders = {"QCD": 0, "QED": 3, "HIG": 1}
    process = "g g > u u~ d d~"
    (reference,) = _references("lines-beside-trace").values()
    points = reference["points"]
    compiled = Runtime.load(generate(process, "compiled", "lc", orders))
    recurrence = Runtime.load(generate(process, "recurrence", "lc", orders))
    flows = [flow.id for flow in recurrence.physics.color_flows]
    assert {flow.id for flow in compiled.physics.color_flows} == set(flows)
    for flow in flows:
        for value, target in zip(
            _real(compiled.evaluate(points, color_flows=[flow])),
            _real(recurrence.evaluate(points, color_flows=[flow])),
            strict=True,
        ):
            assert value == pytest.approx(target, rel=1e-12, abs=1e-300), flow
    for accuracy in ("nlc", "full"):
        values = _real(
            Runtime.load(generate(process, "compiled", accuracy, orders)).evaluate(
                points
            )
        )
        targets = _real(
            Runtime.load(generate(process, "recurrence", accuracy, orders)).evaluate(
                points
            )
        )
        for value, target in zip(values, targets, strict=True):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0), accuracy
        if accuracy == "full":
            for value, total in zip(values, reference["total"], strict=True):
                assert value == pytest.approx(total, rel=1e-12, abs=0.0)
    for accuracy in ("lc", "full"):
        with pytest.raises(
            SingletExchangeColourError, match="beside two or more open colour lines"
        ):
            generate(process, "eager", accuracy, orders)


# --- the compiled lines-and-traces classes under crossing ----------------------
#
# Each class with a quark line, with that line's ends both final, one initial
# and one final, and both initial, and with identical flavours: a closed
# trace beside two open lines (the pairing whose open-line blocks the
# closure traverses in another order than the sector's word lost its trees
# at leading colour), two closed traces beside one line, and a trace of three
# gluons; also three open lines beside a trace and two traces beside two
# lines. The compiled mode equals the recurrence lane flow by flow at leading
# colour and inclusively at next-to-leading and full colour.

_CROSSING_MASSES = {"t": 173.0, "t~": 173.0, "b": 4.7, "b~": 4.7, "h": 125.0}


def _crossing_points(process: str) -> list[list[list[float]]]:
    from pyamplicol.generation.phase_space import massive_rambo_final_state

    masses = [
        _CROSSING_MASSES.get(leg, 0.0) for leg in process.replace(">", "").split()
    ]
    energy, (m1, m2) = 1310.0, masses[:2]
    p = math.sqrt((energy**2 - (m1 + m2) ** 2) * (energy**2 - (m1 - m2) ** 2))
    p /= 2 * energy
    return [
        [
            [math.hypot(p, m1), 0.0, 0.0, p],
            [math.hypot(p, m2), 0.0, 0.0, -p],
            *(
                list(momentum)
                for momentum in massive_rambo_final_state(
                    len(masses) - 2, sqrt_s=energy, masses=masses[2:], seed=seed
                )
            ),
        ]
        for seed in (2747, 5193)
    ]


def _assert_flows_equal(compiled: Runtime, recurrence: Runtime, points) -> None:
    flows = [flow.id for flow in recurrence.physics.color_flows]
    assert {flow.id for flow in compiled.physics.color_flows} == set(flows)
    scale = max(abs(value) for value in _real(recurrence.evaluate(points)))
    for flow in flows:
        for value, target in zip(
            _real(compiled.evaluate(points, color_flows=[flow])),
            _real(recurrence.evaluate(points, color_flows=[flow])),
            strict=True,
        ):
            assert abs(value - target) <= 1e-12 * scale, flow


_TRACE_BESIDE_TWO_LINES = {"QCD": 0, "QED": 3, "HIG": 1}
_CROSSINGS = (
    pytest.param("u u > u g g u", _TRACE_BESIDE_TWO_LINES, id="lines-initial-final"),
    pytest.param(
        "u d > u d g g",
        _TRACE_BESIDE_TWO_LINES,
        id="lines-initial-final-distinct",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "g t > g t t t~",
        _TRACE_BESIDE_TWO_LINES,
        id="lines-massive-crossed",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "g g > u u~ u u~",
        _TRACE_BESIDE_TWO_LINES,
        id="lines-final-identical",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "u u~ > d d~ g g",
        _TRACE_BESIDE_TWO_LINES,
        id="lines-annihilation",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "u u > u g g u",
        {"QCD": 2, "QED": 3, "HIG": 1},
        id="lines-initial-final-with-qcd",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "g g > u u~ d d~ s s~",
        {"QCD": 0, "QED": 5, "HIG": 1},
        id="three-lines-final",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "u d > u d s s~ g g",
        {"QCD": 0, "QED": 5, "HIG": 1},
        id="three-lines-initial-final",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "g g > u u~ d d~ g g",
        {"QCD": 2, "QED": 3, "HIG": 2},
        id="two-traces-beside-two-lines",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "g t > g t g g", {"QCD": 0, "QED": 2, "HIG": 2}, id="two-traces-initial-final"
    ),
    pytest.param(
        "t t~ > g g g g",
        {"QCD": 0, "QED": 2, "HIG": 2},
        id="two-traces-both-initial",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "g g > t t~ g",
        {"QCD": 3, "QED": 1, "HIG": 1},
        id="three-gluon-trace-final",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "t t~ > g g g",
        {"QCD": 3, "QED": 1, "HIG": 1},
        id="three-gluon-trace-both-initial",
        marks=_NIGHTLY,
    ),
)


@pytest.mark.parametrize(("process", "orders"), _CROSSINGS)
def test_compiled_crossings_equal_the_recurrence_lane_flow_by_flow(
    generate, process: str, orders
) -> None:
    points = _crossing_points(process)
    _assert_flows_equal(
        Runtime.load(generate(process, "compiled", "lc", orders)),
        Runtime.load(generate(process, "recurrence", "lc", orders)),
        points,
    )
    for accuracy in ("nlc", "full"):
        values = _real(
            Runtime.load(generate(process, "compiled", accuracy, orders)).evaluate(
                points
            )
        )
        targets = _real(
            Runtime.load(generate(process, "recurrence", accuracy, orders)).evaluate(
                points
            )
        )
        for value, target in zip(values, targets, strict=True):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0), accuracy


@pytest.mark.parametrize("mode", ["compiled", "eager", "recurrence"])
def test_closed_traces_beside_colourless_fermions_take_no_pairing_sign(
    generate, mode: str
) -> None:
    """``g g > g g ta+ ta-`` (QCD 2, QED 2, HIG 2): the tau pair switches on
    the Wick ordering of external fermions, and the traces-only sectors have
    no open colour line, so no pairing sign: the HIG^3 QCD^2 QED^3
    interference keeps MadGraph's sign at full colour (and the inclusive
    value at next-to-leading colour equals the recurrence lane's)."""

    orders = {"QCD": 2, "QED": 2, "HIG": 2}
    process = "g g > g g ta+ ta-"
    (reference,) = _references("line-trace-tau").values()
    runtime = Runtime.load(generate(process, mode, "full", orders))
    _assert_matches_madgraph(runtime, reference, orders, mode)
    if mode == "recurrence":
        return
    points = reference["points"]
    for value, target in zip(
        _real(Runtime.load(generate(process, mode, "nlc", orders)).evaluate(points)),
        _real(
            Runtime.load(generate(process, "recurrence", "nlc", orders)).evaluate(
                points
            )
        ),
        strict=True,
    ):
        assert value == pytest.approx(target, rel=1e-12, abs=0.0)


_GROUPING_REQUESTS = (
    pytest.param(
        "g g > u u~ d d~ g g", {"QCD": 2, "QED": 3, "HIG": 1}, id="two-pairs-hig1"
    ),
    pytest.param(
        "g g > u u~ d d~ g g", {"QCD": 2, "QED": 3, "HIG": 2}, id="two-pairs-hig2"
    ),
    pytest.param(
        "t t~ > g g g g", {"QCD": 0, "QED": 1, "HIG": 3}, id="trace-on-a-chain"
    ),
    pytest.param("t t~ > g g g g", {"QCD": 0, "QED": 2, "HIG": 2}, id="two-traces"),
    pytest.param("g g > t t~ g g", {"QCD": 2, "QED": 1, "HIG": 1}, id="one-hig"),
)


@pytest.mark.parametrize("mode", ["compiled", "recurrence"])
@pytest.mark.parametrize(("process", "orders"), _GROUPING_REQUESTS)
def test_only_groupings_proved_rootless_leave_the_plan(
    monkeypatch, process: str, orders, mode: str
) -> None:
    """The plan keeps every grouping of candidate closed traces except those
    with more traces than the coupling-order limits allow scalar-HEFT
    vertices (each trace needs its own ``H g g``-like vertex, HIG 1 each):
    under HIG <= 1 ``g g > u u~ d d~ g g`` (QCD 2, QED 3) plans no two traces
    beside its two lines, which no tree reaches (the compiled dry run refused
    them while generation served the request). A trace may close through a
    gluon between two Higgs attachments: ``t t~ > g g g g`` at QCD 0, QED 1,
    HIG 3 (``t t~ > H*``, ``H* > g3 g*``, ``g* > g4 H*``, ``H* > g5 g6``) keeps
    its two-trace grouping. The dry run and generation plan alike."""

    import pyamplicol.generation.service as service
    import pyamplicol.generation.singlet_exchange as singlet_exchange

    seen: list[tuple[object, ...]] = []
    original = service.closed_trace_groupings

    def recorded(process_ir, *, model, max_coupling_orders):
        result = original(
            process_ir, model=model, max_coupling_orders=max_coupling_orders
        )
        seen.append((process_ir, model, max_coupling_orders, result))
        return result

    monkeypatch.setattr(service, "closed_trace_groupings", recorded)
    config = _config(mode, "lc", orders)
    with _plan_model(mode) as model:
        Generator(config).plan(process, model=model)
    assert seen
    for process_ir, model, limits, groupings in seen:
        analysis = singlet_exchange._analyse(
            process_ir, model=model, max_coupling_orders=limits
        )
        candidates = singlet_exchange.disjoint_groupings(analysis.trace_groups)
        assert groupings == tuple(
            grouping for grouping in candidates if len(grouping) <= orders["HIG"]
        )
        if process == "t t~ > g g g g" and orders["HIG"] >= 2:
            # Each pairing of the four gluons into two traces closes in a
            # tree (the first pair on a gluon between two Higgs attachments).
            for pairing in (((3, 4), (5, 6)), ((3, 5), (4, 6)), ((3, 6), (4, 5))):
                assert pairing in groupings, pairing
        if process == "t t~ > g g g g" and orders == {"QCD": 0, "QED": 1, "HIG": 3}:
            assert len(groupings) == 10


# --- four-Higgs contacts whose Higgs legs end in closed gluon traces --------
#
# ``h g > g g g g g`` (QCD 0, QED 2, HIG 3) joins three two-gluon traces
# through one four-Higgs contact or two three-Higgs exchanges. A merge of two
# currents that carry closed traces (or closed quark lines) writes those
# colour factors in the order of its inputs; the contact's binary steps reach
# its result in both input orders, and the selection of one owner per contact
# saw two different colour states. The closed factors commute, so a state
# lists them in one canonical order: each of the contact's leg assignments is
# counted once (it weighted the contact 5/3 in every flow before). The
# compiled mode builds the contact by a partial and a final merge, each leg
# assignment once (it dropped one in seven pairings before, weight 2/3).
# References: MadGraph colour-flow amplitudes with a unit-weight contact
# (``fixtures/tree/madgraph-heft-four-higgs-contact.json``).

_CONTACT_MODES = (
    "recurrence",
    "compiled",
    pytest.param("on-the-fly", marks=_NIGHTLY),
)


def _contact_reference(process: str) -> dict[str, object]:
    name = "madgraph-heft-four-higgs-contact.json"
    payload = json.loads((_FIXTURES / name).read_text(encoding="utf-8"))
    (entry,) = (row for row in payload["processes"] if row["process"] == process)
    return entry


def _assert_rows_close(actual, expected, context) -> None:
    for value, target in zip(actual, expected, strict=True):
        assert value == pytest.approx(target, rel=1e-12, abs=0.0), context


@pytest.mark.parametrize("mode", _CONTACT_MODES)
def test_a_four_higgs_contact_on_three_traces_has_unit_weight_in_every_flow(
    generate, mode: str
) -> None:
    reference = _contact_reference("h g > g g g g g")
    runtime = Runtime.load(generate("h g > g g g g g", mode, "lc", reference["orders"]))
    points = reference["points"]
    for flow, expected in reference["lc_flows"].items():
        _assert_rows_close(
            _real(runtime.evaluate(points, color_flows=[flow])), expected, flow
        )


@pytest.mark.parametrize("mode", _CONTACT_MODES)
def test_identical_gluons_permute_the_flows_of_three_traces(
    generate, mode: str
) -> None:
    """Exchanging the momenta of outgoing gluons 5 and 7 leaves the total
    unchanged and maps each flow onto the flow with the two labels swapped."""

    reference = _contact_reference("h g > g g g g g")
    runtime = Runtime.load(generate("h g > g g g g g", mode, "lc", reference["orders"]))
    points = reference["points"]
    swapped = [[*point[:4], point[6], point[5], point[4]] for point in points]

    def relabelled(flow: str) -> str:
        swap = {5: 7, 7: 5}
        traces = sorted(
            tuple(
                sorted(swap.get(int(label), int(label)) for label in trace.split(","))
            )
            for trace in flow.removeprefix("flow:|").split("|")
        )
        return "flow:|" + "|".join(",".join(map(str, trace)) for trace in traces)

    _assert_rows_close(
        _real(runtime.evaluate(swapped)), _real(runtime.evaluate(points)), "total"
    )
    for flow in reference["lc_flows"]:
        _assert_rows_close(
            _real(runtime.evaluate(swapped, color_flows=[flow])),
            _real(runtime.evaluate(points, color_flows=[relabelled(flow)])),
            flow,
        )


@pytest.mark.parametrize(
    ("process", "mode"),
    [
        pytest.param("t t~ > g g g g h", "recurrence"),
        pytest.param("t t~ > g g g g h", "compiled"),
        pytest.param("t t~ > g g g g h", "on-the-fly", marks=_NIGHTLY),
        pytest.param("h g > g g g g g", "recurrence", marks=_NIGHTLY),
        pytest.param("h g > g g g g g", "compiled", marks=_NIGHTLY),
        pytest.param("h g > g g g g g", "on-the-fly", marks=_NIGHTLY),
    ],
)
def test_four_higgs_contacts_on_closed_traces_match_madgraph_at_full_colour(
    generate, process: str, mode: str
) -> None:
    """Full colour: three traces joined by the contact (``h g > g g g g g``)
    and two traces beside the top line, whose Higgs leg the contact joins
    with the external Higgs (``t t~ > g g g g h``, QCD 0, QED 3, HIG 2)."""

    reference = _contact_reference(process)
    runtime = Runtime.load(generate(process, mode, "full", reference["orders"]))
    _assert_rows_close(
        _real(runtime.evaluate(reference["points"])), reference["full"], process
    )


# Four-Higgs contacts without closed traces (one, two and three internal Higgs
# legs, and Higgs legs ending in gluon pairs without a trace beside them): the
# values of the released version, at full colour, in every mode tested (one
# value for all modes, or one per mode where the modes differ). The
# states of these processes hold no closed trace, so the canonical order of
# closed factors (and the compiled contact's leg assignments between closed
# traces) does not reach them.
_CONTACT_CONTROLS = (
    pytest.param(
        "heft",
        "g g > h h h",
        (8.610420218035171e-12, 7.205095211568768e-12, 7.12842422785397e-12),
        id="g-g-to-h-h-h",
    ),
    pytest.param(
        "sm",
        "h h > t t~ t t~",
        (2.2150780497696102e-08, 1.59835889387043e-09, 1.9200652946087653e-09),
        id="h-h-to-t-t-t-t",
    ),
    pytest.param(
        "sm",
        "z z > z z z z h",
        (4.896353187796367e-17, 4.8297018433821835e-17, 7.192569596381225e-17),
        id="z-z-to-z-z-z-z-h",
    ),
    # Regression values of the current engine, per mode. They differ between
    # modes and from MadGraph by up to 1e-6: the three-gluon kernel drops
    # terms that vanish only for a conserved parent current, and a gluon
    # current holding a top propagator with a width is not conserved; which
    # currents are parents depends on the closing leg, hence on the mode. The
    # dedicated fix of that kernel replaces them by MadGraph's value in every
    # mode.
    pytest.param(
        "sm",
        "t t~ > t t~ t t~ h",
        {
            "recurrence": (
                3.001149509279482e-14,
                7.077229434161161e-14,
                8.513556363213747e-14,
            ),
            "compiled": (
                3.00114969167641e-14,
                7.077226278088781e-14,
                8.513556091234433e-14,
            ),
            "on-the-fly": (
                3.001149509279482e-14,
                7.077229434161166e-14,
                8.513556363213753e-14,
            ),
        },
        id="t-t-to-t-t-t-t-h",
        marks=_NIGHTLY,
    ),
)
_CONTROL_MASSES = {"t": 173.0, "t~": 173.0, "h": 125.0, "z": 91.188}


def _control_points(process: str) -> list[list[list[float]]]:
    from pyamplicol.generation.phase_space import massive_rambo_final_state

    legs = process.replace(">", "").split()
    masses = [_CONTROL_MASSES.get(leg, 0.0) for leg in legs]
    energy = 1500.0 if sum(masses) < 1200 else 2.0 * sum(masses)
    m1, m2 = masses[:2]
    p = math.sqrt((energy**2 - (m1 + m2) ** 2) * (energy**2 - (m1 - m2) ** 2))
    p /= 2 * energy
    return [
        [
            [math.hypot(p, m1), 0.0, 0.0, p],
            [math.hypot(p, m2), 0.0, 0.0, -p],
            *(
                list(momentum)
                for momentum in massive_rambo_final_state(
                    len(masses) - 2, sqrt_s=energy, masses=masses[2:], seed=seed
                )
            ),
        ]
        for seed in (5322, 193, 17302)
    ]


@pytest.mark.parametrize("mode", _CONTACT_MODES)
@pytest.mark.parametrize(("model", "process", "released"), _CONTACT_CONTROLS)
def test_four_higgs_contacts_without_closed_traces_keep_their_values(
    tmp_path: Path, model: str, process: str, released, mode: str
) -> None:
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    config = _config(mode, "full", {})
    config = replace(config, process=ProcessConfig())
    Generator(config).generate(
        process,
        tmp_path / "artifact",
        model=(
            ModelSource.built_in_sm()
            if model == "sm"
            else ModelSource.built_in_sm_heft()
        ),
    )
    runtime = Runtime.load(tmp_path / "artifact")
    if isinstance(released, dict):
        released = released[mode]
    _assert_rows_close(
        _real(runtime.evaluate(_control_points(process))), released, process
    )
