# SPDX-License-Identifier: 0BSD
"""A cap on the colour sectors (``process.max_color_sectors``) of a plan with
closed gluon traces.

The colour rules of closed traces read every sector of the plan (which trees
close a trace, which leave it to a single trace), so the compiled mode builds
its DAG on the complete plan and keeps the capped sectors afterwards: for
every cap from one to the number of sectors, the capped artifact lists the
first sectors of the axis, each kept flow selected alone equals the same flow
of the complete artifact (a zero flow stays exactly zero), and the capped
total is the sum of the kept flows. The recurrence mode refuses a truncated
plan and the on-the-fly mode any cap, by their existing rules; the eager mode
(being deprecated) refuses any subset of such a plan, typed.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

from pyamplicol import Generator, ModelSource, Runtime
from pyamplicol.api.errors import GenerationError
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

_NIGHTLY = pytest.mark.loop_nightly
_MASSES = {6: 173.0}


def _config(mode: str, orders, **selection) -> RunConfig:
    return RunConfig(
        action="generate",
        model=ModelConfig(cache=False),
        color=ColorConfig(accuracy="lc"),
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


def _points(runtime: Runtime):
    masses = [
        _MASSES.get(abs(particle.pdg_id), 0.0)
        for particle in runtime.physics.external_particles
    ]
    sqrt_s, (m1, m2) = 1000.0, masses[:2]
    s = sqrt_s * sqrt_s
    p = math.sqrt((s - (m1 + m2) ** 2) * (s - (m1 - m2) ** 2)) / (2 * sqrt_s)
    return [
        [
            [math.hypot(p, m1), 0.0, 0.0, p],
            [math.hypot(p, m2), 0.0, 0.0, -p],
            *[
                [float(v) for v in momentum]
                for momentum in massive_rambo_final_state(
                    len(masses) - 2, sqrt_s=sqrt_s, masses=masses[2:], seed=seed
                )
            ],
        ]
        for seed in (5, 6)
    ]


def _real(values) -> list[float]:
    return [complex(value).real for value in values]


_CASES = (
    # Traces only: six single traces without a tree, three double traces.
    pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, id="traces-only"),
    # One open line and a trace beside QCD (every sector non-zero).
    pytest.param("g g > t t~", {"QCD": 2, "QED": 1, "HIG": 1}, id="line-trace"),
    # The same through the Higgs alone (the open-line sectors are zero).
    pytest.param(
        "g g > t t~",
        {"QCD": 0, "QED": 1, "HIG": 1},
        id="line-trace-higgs-only",
        marks=_NIGHTLY,
    ),
)


@pytest.fixture(scope="module")
def complete(tmp_path_factory: pytest.TempPathFactory):
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    root = tmp_path_factory.mktemp("line-trace-caps")
    cache: dict[str, Runtime] = {}

    def artifact(process: str, orders) -> Runtime:
        key = f"{process}-{sorted(orders.items())}"
        if key not in cache:
            path = root / f"complete-{len(cache)}"
            Generator(_config("compiled", orders)).generate(
                process, path, model=ModelSource.built_in_sm_heft()
            )
            cache[key] = Runtime.load(path)
        return cache[key]

    return artifact


@pytest.mark.parametrize(("process", "orders"), _CASES)
def test_every_compiled_cap_keeps_the_complete_flows(
    complete, tmp_path: Path, process: str, orders
) -> None:
    full = complete(process, orders)
    points = _points(full)
    ids = [flow.id for flow in full.physics.color_flows]
    assert any("|" in flow for flow in ids)
    values = {flow: _real(full.evaluate(points, color_flows=[flow])) for flow in ids}
    assert any(not any(row) for row in values.values()) or process != "g g > g g"
    for cap in range(1, len(ids) + 1):
        path = tmp_path / f"cap-{cap}"
        generator = Generator(_config("compiled", orders, max_color_sectors=cap))
        if not any(any(values[flow]) for flow in ids[:cap]):
            # Every kept sector is zero (no tree at these orders): refused
            # with that reason, as a fixed selection of such sectors is.
            with pytest.raises(GenerationError, match="have no tree"):
                generator.generate(process, path, model=ModelSource.built_in_sm_heft())
            continue
        generator.generate(process, path, model=ModelSource.built_in_sm_heft())
        capped = Runtime.load(path)
        kept = [flow.id for flow in capped.physics.color_flows]
        assert kept == ids[:cap], cap
        total = [
            math.fsum(values[flow][i] for flow in kept) for i in range(len(points))
        ]
        for value, target in zip(_real(capped.evaluate(points)), total, strict=True):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0), cap
        for flow in kept:
            selected = _real(capped.evaluate(points, color_flows=[flow]))
            if not any(values[flow]):
                assert selected == [0.0] * len(points), (cap, flow)
                continue
            for value, target in zip(selected, values[flow], strict=True):
                assert value == pytest.approx(target, rel=1e-12, abs=0.0), (cap, flow)


@pytest.mark.parametrize(("process", "orders"), _CASES[:2])
@pytest.mark.parametrize("mode", ["recurrence", "on-the-fly"])
def test_the_tree_modes_refuse_a_truncating_cap(
    tmp_path: Path, process: str, orders, mode: str
) -> None:
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    with pytest.raises(GenerationError, match=r"max_color_sectors|truncated"):
        Generator(_config(mode, orders, max_color_sectors=1)).generate(
            process, tmp_path / "a", model=ModelSource.built_in_sm_heft()
        )


@pytest.mark.parametrize(
    "selection", [{"max_color_sectors": 1}, {"selected_color_sector_ids": [0]}]
)
def test_the_eager_mode_refuses_a_subset_of_closed_trace_sectors(
    tmp_path: Path, selection
) -> None:
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    with pytest.raises(SingletExchangeColourError, match="eager mode"):
        Generator(
            _config("eager", {"QCD": 0, "QED": 0, "HIG": 2}, **selection)
        ).generate("g g > g g", tmp_path / "a", model=ModelSource.built_in_sm_heft())


def _orders(runtime: Runtime, points, flow: str | None) -> dict[object, list[float]]:
    split = runtime.evaluate_orders(
        points, color_flows=None if flow is None else [flow]
    )
    return {label: _real(split.for_order(label)) for label in split.orders}


_SUBSETS = (
    pytest.param({"selected_color_sector_ids": [0, 6]}, id="fixed-zero-and-trace"),
    pytest.param({"selected_color_sector_ids": [0, 6, 7]}, id="fixed-three"),
    pytest.param(
        {"selected_color_sector_ids": [0, 6], "max_color_sectors": 7},
        id="fixed-within-cap",
    ),
    pytest.param({"max_color_sectors": 7}, id="cap-seven"),
)


@pytest.mark.parametrize("subset", _SUBSETS)
def test_every_member_of_a_compiled_subset_is_its_complete_flow(
    complete, tmp_path: Path, subset
) -> None:
    """Pure-Higgs ``g g > g g`` (sectors 0-5 single traces without a tree,
    6-8 double traces): every advertised member of a fixed, capped or mixed
    subset, read alone, equals the same flow of the complete artifact (a zero
    flow is exactly zero), in total and in every squared-order partial, and
    the subset's total and partials are the sums over its members."""

    process, orders = "g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}
    full = complete(process, orders)
    points = _points(full)
    Generator(_config("compiled", orders, **subset)).generate(
        process, tmp_path / "subset", model=ModelSource.built_in_sm_heft()
    )
    part = Runtime.load(tmp_path / "subset")
    members = [flow.id for flow in part.physics.color_flows]
    ids = [flow.id for flow in full.physics.color_flows]
    expected_ids = [
        ids[index]
        for index in sorted(
            set(subset.get("selected_color_sector_ids", range(len(ids))))
            & set(range(subset.get("max_color_sectors", len(ids))))
        )
    ]
    assert members == expected_ids
    total = [0.0] * len(points)
    order_sums: dict[object, list[float]] = {}
    for flow in members:
        reference = _real(full.evaluate(points, color_flows=[flow]))
        selected = _real(part.evaluate(points, color_flows=[flow]))
        if not any(reference):
            assert selected == [0.0] * len(points), flow
        else:
            for value, target in zip(selected, reference, strict=True):
                assert value == pytest.approx(target, rel=1e-12, abs=0.0), flow
        total = [a + b for a, b in zip(total, reference, strict=True)]
        reference_orders = _orders(full, points, flow)
        for label, values in _orders(part, points, flow).items():
            target = reference_orders.get(label, [0.0] * len(points))
            for value, goal in zip(values, target, strict=True):
                assert value == pytest.approx(goal, rel=1e-12, abs=1e-300), (
                    flow,
                    label,
                )
            order_sums[label] = [
                a + b
                for a, b in zip(
                    order_sums.get(label, [0.0] * len(points)), values, strict=True
                )
            ]
    for value, target in zip(_real(part.evaluate(points)), total, strict=True):
        assert value == pytest.approx(target, rel=1e-12, abs=0.0)
    for label, values in _orders(part, points, None).items():
        for value, goal in zip(
            values, order_sums.get(label, [0.0] * len(points)), strict=True
        ):
            assert value == pytest.approx(goal, rel=1e-12, abs=1e-300), label
