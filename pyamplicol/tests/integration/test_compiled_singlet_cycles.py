# SPDX-License-Identifier: 0BSD
"""A colour singlet joining quark lines through a vertex with gluons alone,
in the compiled mode.

The HEFT ``H g g`` vertex fed by a gluon of a quark pair closes a cycle of
complete colour lines of its own: ``d~ d > t~ t g`` through
``d~ d -> g*``, ``g* g -> H*``, ``H* -> t~ t`` has the colour
``(T^g)_{d d~} delta_{t t~}``, the external gluon in the place of the virtual
one inside the d line. The compiled colour engine builds these trees
(``ColorEngine`` with ``singlet_cycles``): the quark-pair gluon's colour
string crosses the line's ends, and the closed lines leave the open-line
word. The compiled mode equals the recurrence lane flow by flow at leading
colour and inclusively at NLC and full colour, for crossings of the lines,
identical flavours on both lines, an extra gluon, two quark-pair gluons into
the vertex, an external Higgs or a closed gluon trace beside the exchange,
with order splits, selections and reference colour orders; the reference requests
equal MadGraph's ``heft`` (``fixtures/tree/madgraph-split-orders-heft*.json``).
The eager mode, being deprecated, refuses them, typed; its dry run too.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import pytest

from pyamplicol import Generator, ModelSource, Runtime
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
from pyamplicol.generation.phase_space import massive_rambo_final_state
from pyamplicol.generation.singlet_exchange import SingletExchangeColourError

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/tree"
_NIGHTLY = pytest.mark.loop_nightly
# The masses of built-in-sm-heft (GeV) by PDG code.
_MASSES = {5: 4.7, 6: 173.0, 23: 91.188, 24: 80.419, 25: 125.0, 15: 1.777}
_ONE_EACH = {"QCD": 1, "QED": 1, "HIG": 1}

# (process, order limits): the Higgs closing a d line on its own and absorbed
# by the top line, its crossings, identical flavours, an extra gluon, a
# colourless pair beside the lines, two quark-pair gluons into the vertex.
_CASES = (
    pytest.param("d~ d > t~ t g", _ONE_EACH, id="d-initial-top-final"),
    pytest.param("d g > d t t~", _ONE_EACH, id="d-line-in-out"),
    pytest.param("t~ t > d~ d g", _ONE_EACH, id="top-line-initial"),
    pytest.param("t g > t d d~", _ONE_EACH, id="top-line-in-out"),
    pytest.param("t t~ > t t~ g", _ONE_EACH, id="identical-flavours"),
    pytest.param("b b~ > b b~ g", _ONE_EACH, id="identical-massive-b"),
    pytest.param(
        "u u~ > d d~ t t~", {"QCD": 2, "QED": 1, "HIG": 1}, id="two-pair-gluons"
    ),
    pytest.param("d~ d > t~ t g g", {"QCD": 2, "QED": 1, "HIG": 1}, id="extra-gluon"),
    pytest.param(
        "g g > d d~ t t~",
        {"QCD": 2, "QED": 1, "HIG": 1},
        id="both-lines-final",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "d~ d > t~ t g e+ e-",
        {"QCD": 1, "QED": 3, "HIG": 1},
        id="colourless-pair",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "u u~ > d d~ t t~ g",
        {"QCD": 3, "QED": 1, "HIG": 1},
        id="two-pair-gluons-extra-gluon",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "g g > t t~ u u~",
        {"QCD": 2, "QED": 1, "HIG": 1},
        id="trace-beside-two-lines",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "d~ d > t~ t g h", {"QCD": 1, "QED": 2, "HIG": 1}, id="external-higgs-beside"
    ),
    pytest.param(
        "d~ d > t~ t g g",
        {"QCD": 2, "QED": 1, "HIG": 2},
        id="closed-trace-beside",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "u u~ > d d~ t t~ h",
        {"QCD": 2, "QED": 2, "HIG": 1},
        id="three-lines-external-higgs",
        marks=_NIGHTLY,
    ),
)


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
    root = tmp_path_factory.mktemp("singlet-cycles")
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


def _points(runtime: Runtime, count: int = 2) -> list[list[list[float]]]:
    masses = [
        _MASSES.get(abs(particle.pdg_id), 0.0)
        for particle in runtime.physics.external_particles
    ]
    energy = 1500.0
    momentum = math.sqrt(
        (energy**2 - (masses[0] + masses[1]) ** 2)
        * (energy**2 - (masses[0] - masses[1]) ** 2)
    ) / (2 * energy)
    return [
        [
            [math.hypot(momentum, masses[0]), 0.0, 0.0, momentum],
            [math.hypot(momentum, masses[1]), 0.0, 0.0, -momentum],
            *(
                list(vector)
                for vector in massive_rambo_final_state(
                    len(masses) - 2, sqrt_s=energy, masses=masses[2:], seed=seed
                )
            ),
        ]
        for seed in range(11, 11 + count)
    ]


def _close(values, targets, what) -> None:
    scale = max(abs(value) for value in targets) or 1.0
    for value, target in zip(values, targets, strict=True):
        assert abs(value - target) <= 1e-10 * scale, (what, value, target)


@pytest.mark.parametrize(("process", "orders"), _CASES)
def test_compiled_equals_recurrence_flow_by_flow(generate, process, orders) -> None:
    """Every leading-colour flow, the inclusive leading colour, NLC and full
    colour of the compiled mode equal the recurrence lane; the compiled
    artifact lists the recurrence lane's flows."""

    compiled = Runtime.load(generate(process, "compiled", "lc", orders))
    recurrence = Runtime.load(generate(process, "recurrence", "lc", orders))
    points = _points(recurrence)
    flows = [flow.id for flow in recurrence.physics.color_flows]
    assert {flow.id for flow in compiled.physics.color_flows} == set(flows)
    for flow in flows:
        _close(
            _real(compiled.evaluate(points, color_flows=[flow])),
            _real(recurrence.evaluate(points, color_flows=[flow])),
            flow,
        )
    for accuracy in ("lc", "nlc", "full"):
        _close(
            _real(
                Runtime.load(generate(process, "compiled", accuracy, orders)).evaluate(
                    points
                )
            ),
            _real(
                Runtime.load(
                    generate(process, "recurrence", accuracy, orders)
                ).evaluate(points)
            ),
            accuracy,
        )


@pytest.mark.parametrize(
    ("process", "orders", "fixture"),
    [
        pytest.param(
            "d~ d > t~ t g",
            {"QCD": 99, "QED": 99, "HIG": 1},
            "quark-lines",
            id="singlet-between-lines",
        ),
        pytest.param(
            "g g > t t~ u u~",
            {"QCD": 2, "QED": 1, "HIG": 1},
            "line-trace-two-lines",
            id="trace-beside-two-lines",
            marks=_NIGHTLY,
        ),
    ],
)
def test_compiled_equals_madgraph(generate, process, orders, fixture) -> None:
    """Full colour of the compiled mode equals MadGraph's ``heft``, split
    orders included; the partials sum to the total."""

    payload = json.loads(
        (_FIXTURES / f"madgraph-split-orders-heft-{fixture}.json").read_text(
            encoding="utf-8"
        )
    )
    (reference,) = (
        entry
        for entry in payload["processes"]
        if entry["process"].split(" QCD")[0] == process
    )
    runtime = Runtime.load(generate(process, "compiled", "full", orders))
    points = reference["points"]
    limits = {name: 2 * value for name, value in orders.items()}
    columns = [
        index
        for index, order in enumerate(reference["squared_orders"])
        if all(order.get(name, 0) <= limit for name, limit in limits.items())
    ]
    values = _real(runtime.evaluate(points))
    _close(
        values,
        [math.fsum(row[index] for index in columns) for row in reference["partials"]],
        "total",
    )
    split = runtime.evaluate_orders(points)
    total = [0.0] * len(points)
    for index in columns:
        order = reference["squared_orders"][index]
        label = tuple(sorted((name, power) for name, power in order.items() if power))
        partial = _real(split.for_order(label))
        _close(partial, [row[index] for row in reference["partials"]], label)
        total = [a + b for a, b in zip(total, partial, strict=True)]
    _close(total, values, "partials")


def _relabelled(flow: str, mapping: dict[int, int]) -> str:
    return re.sub(r"\d+", lambda match: str(mapping[int(match.group())]), flow)


def test_identical_gluons_permute_flow_by_flow(generate) -> None:
    """``d~ d > t~ t g g``: exchanging the momenta of the two gluons exchanges
    their labels in every leading-colour flow and leaves the full-colour value
    unchanged."""

    process, orders = "d~ d > t~ t g g", {"QCD": 2, "QED": 1, "HIG": 1}
    runtime = Runtime.load(generate(process, "compiled", "lc", orders))
    points = _points(runtime)
    swapped = [[*point[:4], point[5], point[4]] for point in points]
    flows = {flow.id for flow in runtime.physics.color_flows}
    mapping = {1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 5}
    for flow in flows:
        image = _relabelled(flow.removeprefix("flow:"), mapping)
        partner = next(
            other
            for other in flows
            if _canonical_flow(other.removeprefix("flow:")) == _canonical_flow(image)
        )
        _close(
            _real(runtime.evaluate(swapped, color_flows=[partner])),
            _real(runtime.evaluate(points, color_flows=[flow])),
            flow,
        )
    full = Runtime.load(generate(process, "compiled", "full", orders))
    _close(_real(full.evaluate(swapped)), _real(full.evaluate(points)), "full")


def _canonical_flow(word: str) -> frozenset[tuple[int, ...]]:
    """The open lines of a flow word ``f,a,...,a~`` concatenated: each line
    starts at a quark and ends at an antiquark (outgoing: labels 2 and 3 of
    ``d~ d > t~ t g g``)."""

    labels = [int(label) for label in re.findall(r"\d+", word)]
    lines: list[tuple[int, ...]] = []
    current: list[int] = []
    for label in labels:
        current.append(label)
        if label in (2, 3):
            lines.append(tuple(current))
            current = []
    return frozenset(lines)


def test_selections_sum_to_the_total(generate) -> None:
    """Every single-helicity and single-flow selection of the compiled
    artifact sums to its inclusive value, and the order split sums to it."""

    process, orders = "d~ d > t~ t g", {"QCD": 99, "QED": 99, "HIG": 1}
    runtime = Runtime.load(generate(process, "compiled", "lc", orders))
    points = _points(runtime)
    values = _real(runtime.evaluate(points))
    for axis, ids in (
        ("helicities", [helicity.id for helicity in runtime.physics.helicities]),
        ("color_flows", [flow.id for flow in runtime.physics.color_flows]),
    ):
        total = [0.0] * len(points)
        for selected in ids:
            total = [
                a + b
                for a, b in zip(
                    total,
                    _real(runtime.evaluate(points, **{axis: [selected]})),
                    strict=True,
                )
            ]
        _close(total, values, axis)
    split = runtime.evaluate_orders(points)
    total = [0.0] * len(points)
    for label in split.orders:
        total = [
            a + b for a, b in zip(total, _real(split.for_order(label)), strict=True)
        ]
    _close(total, values, "orders")


# The requests the compiled mode serves now, for the order split, the
# selections, the reference orders and the dry run.
_LIFTED = (
    pytest.param(
        "d~ d > t~ t g", {"QCD": 99, "QED": 99, "HIG": 1}, id="singlet-between-lines"
    ),
    pytest.param("t g > t d d~", _ONE_EACH, id="sink-on-the-joined-line"),
    pytest.param("u u~ > d d~ t t~", {"QCD": 2, "QED": 1, "HIG": 1}, id="three-lines"),
    pytest.param(
        "d~ d > t~ t g h", {"QCD": 1, "QED": 2, "HIG": 1}, id="external-higgs-beside"
    ),
    pytest.param(
        "d~ d > t~ t g g",
        {"QCD": 2, "QED": 1, "HIG": 2},
        id="closed-trace-beside",
        marks=_NIGHTLY,
    ),
)


@pytest.mark.parametrize(("process", "orders"), _LIFTED)
def test_order_split_and_selections_per_flow(generate, process, orders) -> None:
    """For every leading-colour flow the squared-order partials of the
    compiled mode equal the recurrence lane's and sum to the flow's value;
    single-helicity selections sum to the inclusive value; at full colour the
    partials equal the recurrence lane's and sum to the total."""

    compiled = Runtime.load(generate(process, "compiled", "lc", orders))
    recurrence = Runtime.load(generate(process, "recurrence", "lc", orders))
    points = _points(recurrence)
    for flow in (flow.id for flow in recurrence.physics.color_flows):
        split = compiled.evaluate_orders(points, color_flows=[flow])
        reference = recurrence.evaluate_orders(points, color_flows=[flow])
        for label in set(split.orders) - set(reference.orders):
            _close(_real(split.for_order(label)), [0.0] * len(points), (flow, label))
        total = [0.0] * len(points)
        for label in reference.orders:
            partial = (
                _real(split.for_order(label))
                if label in split.orders
                else [0.0] * len(points)
            )
            _close(partial, _real(reference.for_order(label)), (flow, label))
            total = [a + b for a, b in zip(total, partial, strict=True)]
        _close(total, _real(compiled.evaluate(points, color_flows=[flow])), flow)
    values = _real(compiled.evaluate(points))
    total = [0.0] * len(points)
    for helicity in compiled.physics.helicities:
        total = [
            a + b
            for a, b in zip(
                total,
                _real(compiled.evaluate(points, helicities=[helicity.id])),
                strict=True,
            )
        ]
    _close(total, values, "helicities")
    full = Runtime.load(generate(process, "compiled", "full", orders))
    target = Runtime.load(generate(process, "recurrence", "full", orders))
    split = full.evaluate_orders(points)
    reference = target.evaluate_orders(points)
    total = [0.0] * len(points)
    for label in reference.orders:
        partial = (
            _real(split.for_order(label))
            if label in split.orders
            else [0.0] * len(points)
        )
        _close(partial, _real(reference.for_order(label)), label)
        total = [a + b for a, b in zip(total, partial, strict=True)]
    _close(total, _real(full.evaluate(points)), "full")


@pytest.mark.parametrize(("process", "orders"), _LIFTED[:3])
def test_reference_colour_orders_relabel_nothing(
    tmp_path, generate, process, orders
) -> None:
    """With each of several reference colour orders (the words of the plan's
    flows) the compiled artifact lists the same flows with the same values as
    with the default order, at leading colour, and the same full-colour
    value."""

    default = Runtime.load(generate(process, "compiled", "lc", orders))
    points = _points(default)
    flows = {flow.id for flow in default.physics.color_flows}
    words = sorted(
        tuple(int(label) for label in re.findall(r"\d+", flow)) for flow in flows
    )
    full = _real(
        Runtime.load(generate(process, "compiled", "full", orders)).evaluate(points)
    )
    for index, word in enumerate(words[:3]):
        for accuracy in ("lc", "full"):
            config = _config("compiled", accuracy, orders)
            config = replace(
                config,
                process=replace(config.process, reference_color_order=word),
            )
            path = tmp_path / f"{index}-{accuracy}"
            Generator(config).generate(
                process, path, model=ModelSource.built_in_sm_heft()
            )
            runtime = Runtime.load(path)
            if accuracy == "full":
                _close(_real(runtime.evaluate(points)), full, (word, accuracy))
                continue
            assert {flow.id for flow in runtime.physics.color_flows} == flows
            for flow in flows:
                _close(
                    _real(runtime.evaluate(points, color_flows=[flow])),
                    _real(default.evaluate(points, color_flows=[flow])),
                    (word, flow),
                )


@pytest.mark.parametrize("mode", ["compiled", "eager"])
@pytest.mark.parametrize(("process", "orders"), _LIFTED)
def test_the_dry_run_agrees_with_generation(tmp_path, process, orders, mode) -> None:
    """The compiled dry run lists these requests and generation serves them;
    the eager mode refuses both with one typed error and reason."""

    from dataclasses import replace

    config = _config(mode, "lc", orders)
    output = tmp_path / "artifact"
    with packaged_prepared_model_path(BUILTIN_SM_HEFT_JIT_O2) as path:
        planner = Generator(replace(config, model=ModelConfig()))
        if mode == "eager":
            with pytest.raises(SingletExchangeColourError) as planned:
                planner.plan(process, model=ModelSource.from_path(path))
        else:
            plan = planner.plan(process, model=ModelSource.from_path(path))
            (record,) = plan.estimated_coverage["processes"]
            assert record["color_coverage"] == "complete"
    if mode == "eager":
        with pytest.raises(SingletExchangeColourError) as refused:
            Generator(config).generate(
                process, output, model=ModelSource.built_in_sm_heft()
            )
        assert str(refused.value).endswith(str(planned.value))
        assert "compiled, recurrence or on-the-fly" in str(refused.value)
        assert not output.exists()
        return
    Generator(config).generate(process, output, model=ModelSource.built_in_sm_heft())
    assert len(Runtime.load(output).physics.color_flows) == record["color_sector_count"]


# Widening the bounds admits singlet cycles; the partials that existed before
# keep their trees: two gluons closing at the effective vertex beside two
# lines joined by neutral currents (QCD^0 QED^6 HIG^2).
_WIDENING = (
    pytest.param(
        "t u > u g g t",
        {"QCD": 0, "QED": 3, "HIG": 1},
        {"QCD": 2, "QED": 3, "HIG": 1},
        id="lines-beside-a-trace",
    ),
    pytest.param(
        "g t > g t t t~",
        {"QCD": 0, "QED": 3, "HIG": 1},
        {"QCD": 2, "QED": 3, "HIG": 1},
        id="crossed-lines-beside-a-trace",
    ),
    pytest.param(
        "d~ d > t~ t g",
        {"QCD": 99, "QED": 99, "HIG": 0},
        {"QCD": 99, "QED": 99, "HIG": 1},
        id="effective-vertex-switched-on",
    ),
)


@pytest.mark.parametrize(("process", "narrow", "wide"), _WIDENING)
def test_widening_the_bounds_keeps_every_partial(
    generate, process, narrow, wide
) -> None:
    """Every squared-order partial within the narrow bounds is the same at
    the wide bounds, which admit trees with a colour singlet joining quark
    lines: per leading-colour flow and at NLC and full colour."""

    limits = {name: 2 * value for name, value in narrow.items()}
    for accuracy in ("lc", "nlc", "full"):
        before = Runtime.load(generate(process, "compiled", accuracy, narrow))
        after = Runtime.load(generate(process, "compiled", accuracy, wide))
        points = _points(before)
        selections = [None]
        if accuracy == "lc":
            selections += [flow.id for flow in before.physics.color_flows]
        for flow in selections:
            options = {} if flow is None else {"color_flows": [flow]}
            reference = before.evaluate_orders(points, **options)
            widened = after.evaluate_orders(points, **options)
            for label in reference.orders:
                if not all(
                    dict(label).get(name, 0) <= limit for name, limit in limits.items()
                ):
                    continue
                assert label in widened.orders, (accuracy, flow, label)
                _close(
                    _real(widened.for_order(label)),
                    _real(reference.for_order(label)),
                    (accuracy, flow, label),
                )


def test_crossed_lines_beside_a_trace_equal_madgraph(generate) -> None:
    """``g t > g t t t~`` at QED 3, HIG 1 with QCD raised to 2: its QCD^0
    QED^6 HIG^2 full-colour partial equals MadGraph5_aMC's split order (heft,
    the parameters of built-in-sm-heft) at a fixed point."""

    point = [
        [643.5767175572519, 0.0, 0.0, 643.5767175572519],
        [666.423282442748, 0.0, 0.0, -643.5767175572519],
        [455.6656442773678, 268.4033093716269, -217.1249708522077, -297.40139529850126],
        [451.099693190498, -270.812878918501, 213.17069577400326, 234.05249896478804],
        [190.52252766820217, -64.97591356119206, 26.58121957842911, -37.96581319677866],
        [
            212.71213486393205,
            67.38548310806608,
            -22.626944500224724,
            101.31470953049174,
        ],
    ]
    runtime = Runtime.load(
        generate("g t > g t t t~", "compiled", "full", {"QCD": 2, "QED": 3, "HIG": 1})
    )
    split = runtime.evaluate_orders([point])
    (value,) = _real(split.for_order((("HIG", 2), ("QED", 6))))
    assert value == pytest.approx(2.581954958777163e-13, rel=1e-10, abs=0.0)
