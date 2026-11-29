# SPDX-License-Identifier: 0BSD
"""Built-in SM + HEFT: a Higgs between the effective gluon vertex and the rest.

* Gluons fusing into an internal Higgs that decays into colour singlets
  (``g g > z z``, ``g g > h h``): the compiled and eager modes refused them
  ("no model-supported tree-level amplitudes"), because their colour-order
  pruning built colour-singlet-only currents on open colour lines only. They
  are now served in every mode and equal MadGraph's ``heft``.
* A colour singlet exchanged between a pure-gluon part and a quark line
  (``g g > t t~`` through ``g g -> H* -> t t~``, ``t g > t g g``,
  ``u u~ > z g g``): its colour, an open line times a closed gluon trace, is
  a "lines-and-traces" colour sector, built in every mode
  (``test_line_trace_sectors_native.py``); the compiled mode refuses, typed
  (``SingletExchangeColourError``), the shapes its colour engine does not
  carry yet (a singlet joining two quark lines), and the eager mode also
  traces beside two or more open lines, closed traces of three or more
  gluons, two or more traces beside an open line and three or more traces.
* A colourless pair turned into gluons (``z z > g g``, ``h h > g g``,
  ``ta+ ta- > g g``): the gluons close into a colour singlet, so the process
  closes at a gluon; served in every mode.

References: MadGraph5_aMC 3.7.0 standalone split orders (QCD, QED, HIG) with
the ``heft`` model of UFOmodeldb at the parameters of ``built-in-sm-heft``
(``MT = ymt = 173``, ``ymb = MB = 4.7``, ``MZ = 91.188``, ``aEWM1 = 132.507``;
``fixtures/tree/madgraph-split-orders-heft*.json``, written by
``tools/developer/madgraph_split_orders.py --orders QCD,QED,HIG --set-param``),
also after a run-time change of ``MH`` and of ``ymt``.
"""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import replace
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

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/tree"
_MODES = ("recurrence", "compiled", "eager", "on-the-fly")


def _references(tag: str = "") -> dict[str, dict[str, object]]:
    name = "madgraph-split-orders-heft" + (f"-{tag}" if tag else "") + ".json"
    payload = json.loads((_FIXTURES / name).read_text(encoding="utf-8"))
    return {entry["process"]: entry for entry in payload["processes"]}


def _config(mode: str, accuracy: str, orders: dict[str, int] | None) -> RunConfig:
    return RunConfig(
        action="generate",
        model=ModelConfig(cache=False),
        color=ColorConfig(accuracy=accuracy),
        process=(
            ProcessConfig()
            if orders is None
            else ProcessConfig(
                coupling_order_policy="explicit", max_coupling_orders=orders
            )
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
    root = tmp_path_factory.mktemp("builtin-heft-higgs")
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


# (process, order limits): every amplitude of these goes through the
# effective vertex with an internal Higgs, or interferes with one that does
# through an open colour line (t t~ > h g).
_SERVED = (
    ("g g > z z", {"QCD": 0, "QED": 1, "HIG": 1}),
    ("g g > h h", {"QCD": 0, "QED": 1, "HIG": 1}),
    ("t t~ > h g", {"QCD": 1, "QED": 1, "HIG": 1}),
)


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(("process", "orders"), _SERVED)
def test_internal_higgs_from_the_effective_vertex_matches_madgraph_heft(
    generate, process: str, orders, mode: str
) -> None:
    reference = _references()[process]
    runtime = Runtime.load(generate(process, mode, "full", orders))
    values = _real(runtime.evaluate(reference["points"]))
    for point, (value, row) in enumerate(
        zip(values, reference["partials"], strict=True)
    ):
        assert abs(value - math.fsum(row)) <= 1e-12 * _scale(row), point
    if mode != "recurrence":
        return
    split = runtime.evaluate_orders(reference["points"])
    labels = tuple(
        tuple(sorted((name, power) for name, power in order.items() if power))
        for order in reference["squared_orders"]
    )
    assert split.orders == tuple(sorted(labels))
    for point, row in enumerate(reference["partials"]):
        for label, expected in zip(labels, row, strict=True):
            actual = _real(split.for_order(label))[point]
            assert abs(actual - expected) <= 1e-12 * _scale(row), (point, label)


@pytest.mark.parametrize("mode", _MODES)
def test_leading_colour_lanes_agree(generate, mode: str) -> None:
    """MadGraph's leading colour needs a basis without external gluons;
    every mode at leading colour equals the recurrence mode's value."""

    process, orders = "g g > z z", {"QCD": 0, "QED": 1, "HIG": 1}
    points = _references()[process]["points"]
    expected = _real(
        Runtime.load(generate(process, "recurrence", "lc", orders)).evaluate(points)
    )
    values = _real(Runtime.load(generate(process, mode, "lc", orders)).evaluate(points))
    for value, target in zip(values, expected, strict=True):
        assert value == pytest.approx(target, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(
    ("process", "orders", "tag", "parameters"),
    (
        ("g g > z z", {"QCD": 0, "QED": 1, "HIG": 1}, "mh200", {"MH": 200.0}),
        ("g g > h g", {"QCD": 1, "QED": 0, "HIG": 1}, "mh200", {"MH": 200.0}),
        ("t t~ > h g", {"QCD": 1, "QED": 1, "HIG": 1}, "ymt200", {"ymt": 200.0}),
    ),
)
def test_rebinding_mh_and_the_top_yukawa_follows_madgraph_heft(
    generate, process: str, orders, tag: str, parameters, mode: str
) -> None:
    """The effective coupling depends on MH and MT, the Higgs propagator on
    MH, the top Yukawa on ymt: a run-time change equals MadGraph at the
    changed values and a load with the values bound."""

    reference = _references(tag)[process]
    path = generate(process, mode, "full", orders)
    runtime = Runtime.load(path)
    for name, value in parameters.items():
        runtime.set_model_parameter(name, value)
    values = _real(runtime.evaluate(reference["points"]))
    for value, expected in zip(values, reference["total"], strict=True):
        assert value == pytest.approx(expected, rel=1e-12, abs=0.0)
    bound = Runtime.load(path, model_parameters=parameters)
    assert _real(bound.evaluate(reference["points"])) == values


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("accuracy", ("lc", "nlc", "full"))
def test_singlet_exchange_with_a_closed_gluon_trace_is_served(
    generate, accuracy: str, mode: str
) -> None:
    """The open line times a closed gluon trace is a "lines-and-traces"
    colour sector: every mode serves it at every accuracy, equal to the
    recurrence mode (full colour against MadGraph:
    ``test_line_trace_sectors_native.py``)."""

    process, orders = "g g > t t~", {"QCD": 2, "QED": 1, "HIG": 1}
    payload = json.loads(
        (_FIXTURES / "madgraph-split-orders-heft-line-trace.json").read_text(
            encoding="utf-8"
        )
    )
    reference = next(p for p in payload["processes"] if p["process"] == process)
    points = reference["points"]
    expected = _real(
        Runtime.load(generate(process, "recurrence", accuracy, orders)).evaluate(points)
    )
    values = _real(
        Runtime.load(generate(process, mode, accuracy, orders)).evaluate(points)
    )
    for value, target in zip(values, expected, strict=True):
        assert value == pytest.approx(target, rel=1e-12, abs=0.0)
    if accuracy == "full":
        for value, row in zip(values, reference["partials"], strict=True):
            assert abs(value - math.fsum(row)) <= 1e-12 * _scale(row)


@pytest.mark.parametrize(
    ("process", "orders", "reference"),
    (
        (
            "u u~ > z g g",
            {"QCD": 2, "QED": 2, "HIG": 1},
            ("line-trace", "u u~ > z g g"),
        ),
        (
            "t g > t g g",
            {"QCD": 3, "QED": 0, "HIG": 2},
            ("line-trace-hig2", "t g > t g g QCD=3 QED=0 HIG=2"),
        ),
        (
            "g g > h t t~",
            {"QCD": 2, "QED": 2, "HIG": 1},
            ("line-trace-hig2", "g g > h t t~ QCD=2 QED=2 HIG=1"),
        ),
    ),
)
def test_the_class_through_z_bosons_and_effective_vertices_matches_madgraph(
    generate, process: str, orders, reference
) -> None:
    """Served through Z bosons and two effective vertices too, in every mode
    (MadGraph with the model's HIG expansion order raised where HIG = 2)."""

    tag, name = reference
    entry = _references(tag)[name]
    for mode in _MODES:
        values = _real(
            Runtime.load(generate(process, mode, "full", orders)).evaluate(
                entry["points"]
            )
        )
        for value, row in zip(values, entry["partials"], strict=True):
            assert abs(value - math.fsum(row)) <= 1e-12 * _scale(row), mode


@pytest.mark.parametrize("mode", _MODES)
def test_default_orders_follow_the_expansion_order_of_the_effective_coupling(
    generate, mode: str
) -> None:
    """The minimal policy works within the UFO expansion orders (HIG <= 1 per
    amplitude, as MadGraph): the default t g > t g g is its QCD tree, equal
    to the HIG = 0 request bitwise and to MadGraph's QCD^6 split order."""

    process = "t g > t g g"
    reference = _references()[process]
    points = reference["points"]
    default = _real(
        Runtime.load(generate(process, mode, "full", None)).evaluate(points)
    )
    explicit = _real(
        Runtime.load(
            generate(process, mode, "full", {"QCD": 3, "QED": 0, "HIG": 0})
        ).evaluate(points)
    )
    assert default == explicit
    column = next(
        index
        for index, order in enumerate(reference["squared_orders"])
        if order == {"QCD": 6, "QED": 0, "HIG": 0}
    )
    for value, row in zip(default, reference["partials"], strict=True):
        assert value == pytest.approx(row[column], rel=1e-12, abs=0.0)


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(
    ("process", "orders"),
    (
        ("g g > t t~", {"QCD": 2, "QED": 1, "HIG": 0}),
        ("u u~ > h g g", {"QCD": 2, "QED": 2, "HIG": 1}),
    ),
)
def test_requests_without_that_exchange_still_build(
    generate, process: str, orders, mode: str
) -> None:
    generate(process, mode, "full", orders)


def test_the_correlated_lane_serves_what_the_compiled_mode_serves(
    tmp_path: Path,
) -> None:
    """The correlated lane builds the compiled mode's amplitudes: it serves
    the Higgs exchange between the gluons and the top line (one open line
    beside a two-gluon trace, and two traces beside the line) and a singlet
    joining two quark lines through a vertex with gluons alone, each with the
    compiled mode's Born. What it refuses, by design, is a partial colour or
    helicity coverage: every correlator interferes all colour sectors and sums
    all helicities."""

    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    from pyamplicol import ColorCorrelator, CorrelatorConfig

    correlators = CorrelatorConfig(
        color_correlations=(ColorCorrelator.dipole("T1_2", 1, 2),)
    )
    orders = {"QCD": 2, "QED": 1, "HIG": 1}
    served = tmp_path / "served"
    Generator(_config("compiled", "full", orders)).generate(
        "g g > t t~",
        served,
        model=ModelSource.built_in_sm_heft(),
        correlators=correlators,
    )
    ordinary = tmp_path / "ordinary"
    Generator(_config("compiled", "full", orders)).generate(
        "g g > t t~", ordinary, model=ModelSource.built_in_sm_heft()
    )
    point = (
        (500.0, 0.0, 0.0, 500.0),
        (500.0, 0.0, 0.0, -500.0),
        (500.0, 300.0, 0.0, 367.4234614174767),
        (500.0, -300.0, 0.0, -367.4234614174767),
    )
    born = float(Runtime.load(served).evaluate_correlated((point,))[0].real)
    assert born == pytest.approx(
        complex(Runtime.load(ordinary).evaluate((point,))[0]).real,
        rel=1e-12,
        abs=0.0,
    )
    two_traces = {"QCD": 0, "QED": 2, "HIG": 2}
    (two_traces_point,) = _references("line-trace-two-traces").values()
    points = two_traces_point["points"][:1]
    for name, extra in (("two-traces", {"correlators": correlators}), ("plain", {})):
        Generator(_config("compiled", "full", two_traces)).generate(
            "g g > t t~ g g",
            tmp_path / name,
            model=ModelSource.built_in_sm_heft(),
            **extra,
        )
    assert float(
        Runtime.load(tmp_path / "two-traces").evaluate_correlated(points)[0].real
    ) == pytest.approx(
        complex(Runtime.load(tmp_path / "plain").evaluate(points)[0]).real,
        rel=1e-12,
        abs=0.0,
    )
    singlet_cycle = {"QCD": 1, "QED": 1, "HIG": 1}
    (cycle_reference,) = _references("quark-lines").values()
    cycle_points = cycle_reference["points"][:1]
    for name, extra in (("cycle", {"correlators": correlators}), ("cycle-plain", {})):
        Generator(_config("compiled", "full", singlet_cycle)).generate(
            "d~ d > t~ t g",
            tmp_path / name,
            model=ModelSource.built_in_sm_heft(),
            **extra,
        )
    assert float(
        Runtime.load(tmp_path / "cycle").evaluate_correlated(cycle_points)[0].real
    ) == pytest.approx(
        complex(Runtime.load(tmp_path / "cycle-plain").evaluate(cycle_points)[0]).real,
        rel=1e-12,
        abs=0.0,
    )
    from pyamplicol.api.errors import GenerationError, RequestFilterError

    # A partial coverage raises a plain GenerationError, also for a cap that
    # covers every sector of the plan.
    for cap in (1, 10**6):
        partial = _config("compiled", "full", two_traces)
        partial = replace(
            partial, process=replace(partial.process, max_color_sectors=cap)
        )
        with pytest.raises(
            GenerationError, match="complete colour and helicity coverage"
        ) as refused_partial:
            Generator(partial).generate(
                "g g > t t~ g g",
                tmp_path / f"partial-{cap}",
                model=ModelSource.built_in_sm_heft(),
                correlators=correlators,
            )
        assert not isinstance(refused_partial.value, SingletExchangeColourError)
        assert not (tmp_path / f"partial-{cap}").exists()
    # HIG = 0 removes the effective trees: with no other Born diagram within
    # the other bounds there is nothing to correlate.
    for process, orders in (
        ("d~ d > t~ t g", {"QCD": 1, "QED": 1, "HIG": 0}),
        ("g g > t t~ u u~", {"QCD": 2, "QED": 1, "HIG": 0}),
    ):
        with pytest.raises(RequestFilterError):
            Generator(_config("compiled", "full", orders)).generate(
                process,
                tmp_path / "no-effective-trees",
                model=ModelSource.built_in_sm_heft(),
                correlators=correlators,
            )
        assert not (tmp_path / "no-effective-trees").exists()
    Generator(_config("compiled", "full", {"QCD": 0, "QED": 1, "HIG": 1})).generate(
        "g g > z z",
        tmp_path / "served-colourless",
        model=ModelSource.built_in_sm_heft(),
        correlators=correlators,
    )


@pytest.mark.parametrize("mode", _MODES)
def test_a_singlet_between_two_quark_lines_through_the_effective_vertex(
    generate, mode: str
) -> None:
    """``d d~ > t t~ g``: a gluon of the d line and the external gluon fuse
    into a Higgs that the top line absorbs. The recurrence, on-the-fly and
    compiled modes equal MadGraph's heft, split orders included; the eager
    mode, which does not build these trees, refuses the request."""

    process, orders = "d~ d > t~ t g", {"QCD": 99, "QED": 99, "HIG": 1}
    if mode == "eager":
        with pytest.raises(
            SingletExchangeColourError, match="compiled, recurrence or on-the-fly"
        ):
            generate(process, mode, "full", orders)
        return
    payload = json.loads(
        (_FIXTURES / "madgraph-split-orders-heft-quark-lines.json").read_text(
            encoding="utf-8"
        )
    )
    reference = next(p for p in payload["processes"] if p["process"] == process)
    runtime = Runtime.load(generate(process, mode, "full", orders))
    values = _real(runtime.evaluate(reference["points"]))
    for value, row in zip(values, reference["partials"], strict=True):
        assert abs(value - math.fsum(row)) <= 1e-12 * _scale(row)
    if mode not in ("recurrence", "compiled"):
        return
    split = runtime.evaluate_orders(reference["points"])
    for index, order in enumerate(reference["squared_orders"]):
        label = tuple(sorted((name, power) for name, power in order.items() if power))
        for point, row in enumerate(reference["partials"]):
            actual = _real(split.for_order(label))[point]
            assert abs(actual - row[index]) <= 1e-12 * _scale(row), (point, label)


@pytest.mark.parametrize("mode", _MODES)
def test_a_singlet_between_two_gluon_groups_is_served(generate, mode: str) -> None:
    """``g g > g g`` through two effective vertices: the colour is a product of
    two closed traces with no open line, a lines-and-traces sector; every mode
    serves it, equal to MadGraph's heft, split orders included (its ``HIG``
    expansion order raised to 99, the pseudoscalar ``h1`` decoupled)."""

    process, orders = "g g > g g", {"QCD": 2, "QED": 0, "HIG": 2}
    reference = _references("line-trace-traces-only")["g g > g g QCD=2 QED=0 HIG=2"]
    runtime = Runtime.load(generate(process, mode, "full", orders))
    values = _real(runtime.evaluate(reference["points"]))
    for value, row in zip(values, reference["partials"], strict=True):
        assert abs(value - math.fsum(row)) <= 1e-12 * _scale(row)
    if mode not in ("recurrence", "compiled"):
        return
    split = runtime.evaluate_orders(reference["points"])
    for index, order in enumerate(reference["squared_orders"]):
        label = tuple(sorted((name, power) for name, power in order.items() if power))
        for point, row in enumerate(reference["partials"]):
            actual = _real(split.for_order(label))[point]
            assert abs(actual - row[index]) <= 1e-12 * _scale(row), (point, label)


@pytest.mark.parametrize("mode", _MODES)
def test_a_closed_trace_beside_two_quark_lines_without_gluon_couplings(
    generate, mode: str
) -> None:
    """``g g > u u~ d d~`` at QCD 0: the gluons fuse into a Higgs that decays
    through Z or W pairs into both quark lines; neither line couples to a
    gluon. Its colour is two open lines beside a closed trace (not a singlet
    joining the lines through gluons): the recurrence and on-the-fly modes
    equal MadGraph heft (its pseudoscalar ``h1`` decoupled and ``HIW = 0``,
    as the fixture records), and so does the compiled mode; the eager mode
    refuses with that reason."""

    process, orders = "g g > u u~ d d~", {"QCD": 0, "QED": 3, "HIG": 1}
    if mode == "eager":
        with pytest.raises(
            SingletExchangeColourError, match="beside two or more open colour lines"
        ):
            generate(process, mode, "full", orders)
        return
    (reference,) = _references("lines-beside-trace").values()
    runtime = Runtime.load(generate(process, mode, "full", orders))
    for value, total in zip(
        _real(runtime.evaluate(reference["points"])), reference["total"], strict=True
    ):
        assert value == pytest.approx(total, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("mode", ("compiled", "eager"))
def test_virtual_gluons_into_the_effective_vertex_in_the_dag_modes(
    generate, mode: str
) -> None:
    """``u u~ > d d~ t t~`` with no external gluon: a gluon of the u line and
    one of the d line fuse into the Higgs that the top line absorbs. The
    compiled mode equals the recurrence lane at full colour; the eager mode,
    which gave half the value, refuses."""

    process, orders = "u u~ > d d~ t t~", {"QCD": 2, "QED": 1, "HIG": 1}
    if mode == "eager":
        with pytest.raises(
            SingletExchangeColourError, match="compiled, recurrence or on-the-fly"
        ):
            generate(process, mode, "full", orders)
        return
    recurrence = Runtime.load(generate(process, "recurrence", "full", orders))
    compiled = Runtime.load(generate(process, mode, "full", orders))
    masses = {6: 173.0}
    legs = recurrence.physics.external_particles
    m = [masses.get(abs(leg.pdg_id), 0.0) for leg in legs]
    from pyamplicol.generation.phase_space import massive_rambo_final_state

    points = [
        [
            [500.0, 0.0, 0.0, 500.0],
            [500.0, 0.0, 0.0, -500.0],
            *(
                list(vector)
                for vector in massive_rambo_final_state(
                    len(m) - 2, sqrt_s=1000.0, masses=m[2:], seed=seed
                )
            ),
        ]
        for seed in (3, 4)
    ]
    for value, target in zip(
        _real(compiled.evaluate(points)),
        _real(recurrence.evaluate(points)),
        strict=True,
    ):
        assert value == pytest.approx(target, rel=1e-10, abs=0.0)


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("accuracy", ("full", "lc"))
@pytest.mark.parametrize("process", ("z z > g g", "h h > g g", "ta+ ta- > g g"))
def test_colourless_pairs_into_gluons_are_served(
    generate, process: str, accuracy: str, mode: str
) -> None:
    """A colourless pair turned into two gluons through the singlet-gluons
    vertex: every tree joins the gluons into a colour singlet, so the process
    closes at a gluon (a colourless leg closes no colour). Full colour equals
    MadGraph heft at the default orders in every mode; LC equals the
    recurrence lane."""

    reference = _references("colourless-pairs")[process]
    runtime = Runtime.load(generate(process, mode, accuracy, None))
    values = _real(runtime.evaluate(reference["points"]))
    if accuracy == "lc":
        expected = _real(
            Runtime.load(generate(process, "recurrence", "lc", None)).evaluate(
                reference["points"]
            )
        )
        for value, target in zip(values, expected, strict=True):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0)
        return
    for value, row in zip(values, reference["partials"], strict=True):
        assert abs(value - math.fsum(row)) <= 1e-12 * _scale(row)


@pytest.mark.loop_nightly
@pytest.mark.parametrize("mode", ("recurrence", "on-the-fly"))
def test_virtual_gluons_into_the_effective_vertex_match_madgraph(
    generate, mode: str
) -> None:
    payload = json.loads(
        (_FIXTURES / "madgraph-split-orders-heft-six-quark.json").read_text(
            encoding="utf-8"
        )
    )
    reference = payload["processes"][0]
    column = reference["squared_orders"].index({"QCD": 4, "HIG": 2, "QED": 2})
    runtime = Runtime.load(
        generate("u u~ > d d~ t t~", mode, "full", {"QCD": 2, "QED": 1, "HIG": 1})
    )
    for value, row in zip(
        _real(runtime.evaluate(reference["points"])), reference["partials"], strict=True
    ):
        assert value == pytest.approx(row[column], rel=1e-12, abs=0.0)


def test_an_external_higgs_with_a_photon_between_the_lines_is_served(
    generate,
) -> None:
    """``u c > u c g h``: the effective vertex emits the external Higgs, a
    photon or Z joins the quark lines; nothing to refuse, and the compiled
    mode equals the recurrence mode."""

    orders = {"QCD": 1, "QED": 2, "HIG": 1}
    process = "u c > u c g h"
    from pyamplicol.generation.phase_space import massive_rambo_final_state

    points = [
        [
            [500.0, 0.0, 0.0, 500.0],
            [500.0, 0.0, 0.0, -500.0],
            *(
                list(momentum)
                for momentum in massive_rambo_final_state(
                    4, sqrt_s=1000.0, masses=[0.0, 0.0, 0.0, 125.0], seed=seed
                )
            ),
        ]
        for seed in (31, 32)
    ]
    compiled = Runtime.load(generate(process, "compiled", "full", orders))
    recurrence = Runtime.load(generate(process, "recurrence", "full", orders))
    assert _real(compiled.evaluate(points)) == pytest.approx(
        _real(recurrence.evaluate(points)), rel=1e-12, abs=0.0
    )


@pytest.mark.parametrize(
    ("mode", "contraction"),
    (
        ("compiled", None),
        ("eager", None),
        ("recurrence", None),
        ("recurrence", "direct"),
        ("on-the-fly", None),
    ),
)
def test_a_dry_run_records_the_default_cap(mode: str, contraction: str | None) -> None:
    """The deferred dry run records the limits generation applies: at the
    default policy, HIG <= 1 (its expansion order), also when the plan builds
    no model; an explicit limit is recorded as requested."""

    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    # A compiled-mode dry run compiles no model: it takes the compiled one;
    # the other modes read the packaged prepared model.
    model = (
        ModelSource.built_in_sm_heft().compile()
        if mode == "compiled"
        else ModelSource.built_in_sm_heft()
    )
    for orders, recorded in ((None, {"HIG": 1}), ({"HIG": 2}, {"HIG": 2})):
        config = _config(mode, "full", orders)
        if contraction is not None:
            config = replace(
                config, color=ColorConfig(accuracy="full", contraction=contraction)
            )
        plan = Generator(config).plan("g g > h g", model=model)
        ((record),) = plan.estimated_coverage["processes"]
        assert dict(record["coupling_order_limits"]) == recorded


@pytest.mark.parametrize("mode", ("recurrence", "compiled", "on-the-fly"))
def test_the_default_policy_keeps_the_yukawa_route_as_madgraph(
    generate, mode: str
) -> None:
    """HIG has hierarchy 2, as in MadGraph's heft (a QED-like weight): the
    default (minimal) policy of ``t t~ > h g`` keeps the Yukawa tree
    (QCD = QED = 1) beside the effective vertex (QCD = HIG = 1), as
    MadGraph's default output of heft does; with hierarchy 1 it kept the
    effective vertex alone, 2.3e-4 of the value. The reference
    (``madgraph-split-orders-heft.json``, written by
    ``tools/developer/madgraph_split_orders.py``) generates with the
    squared-order bounds ``QCD^2<=99 QED^2<=99 HIG^2<=99``, not MadGraph's
    unqualified ``generate``; for ``t t~ > h g`` both admit the same two
    amplitude orders, which MadGraph's unqualified default keeps."""

    reference = _references()["t t~ > h g"]
    runtime = Runtime.load(generate("t t~ > h g", mode, "full", None))
    values = _real(runtime.evaluate(reference["points"]))
    for value, row in zip(values, reference["partials"], strict=True):
        assert abs(value - math.fsum(row)) <= 1e-12 * _scale(row)
    split = runtime.evaluate_orders(reference["points"])
    assert any(dict(label).get("QED", 0) == 2 for label in split.orders)


@pytest.mark.parametrize("process", ("b b~ > h g", "t g > t h", "g g > h t t~"))
def test_the_default_policy_keeps_every_route_of_the_lowest_weight(
    generate, process: str
) -> None:
    """With HIG of hierarchy 2 the effective vertex and a Yukawa coupling
    weigh the same, so the default policy keeps both routes of these
    processes (before: the effective vertex alone)."""

    from pyamplicol.generation.phase_space import massive_rambo_final_state

    runtime = Runtime.load(generate(process, "compiled", "full", None))
    masses = {6: 173.0, 25: 125.0, 5: 4.7}
    m = [masses.get(abs(p.pdg_id), 0.0) for p in runtime.physics.external_particles]
    sqrt_s = 1500.0
    s = sqrt_s * sqrt_s
    k = math.sqrt((s - (m[0] + m[1]) ** 2) * (s - (m[0] - m[1]) ** 2)) / (2 * sqrt_s)
    points = [
        [
            [math.hypot(k, m[0]), 0.0, 0.0, k],
            [math.hypot(k, m[1]), 0.0, 0.0, -k],
            *[
                [float(v) for v in q]
                for q in massive_rambo_final_state(
                    len(m) - 2, sqrt_s=sqrt_s, masses=m[2:], seed=5
                )
            ],
        ]
    ]
    labels = [dict(label) for label in runtime.evaluate_orders(points).orders]
    assert any(label.get("HIG", 0) == 2 for label in labels), labels
    assert any(label.get("HIG", 0) == 0 and label.get("QED", 0) for label in labels)
