# SPDX-License-Identifier: 0BSD
"""``process.reference_color_order`` in colour-correlated generation.

A correlated artifact covers the complete colour plan, and a reference order
only relabels that plan: the sector whose colour tensor the order spells
comes first, every other sector keeps its tensor. So for every reference the
coherent groups are the same set of colour words, and the correlated Born,
every colour dipole ``<T_i.T_j>`` and the ordinary value equal those of the
default order, at every colour accuracy of the correlated metric; a
reference that names no sector reorders nothing. Ordinary QCD (folded and
unfolded traces, one and two quark lines) and the lines-and-traces classes
of the built-in HEFT model. A reference that is not an ordering of the
coloured legs is a configuration error, as in every other lane.
"""

from __future__ import annotations

import importlib.util
import json
import math
from itertools import permutations
from pathlib import Path

import pytest

from pyamplicol import (
    ColorCorrelator,
    CorrelatorConfig,
    Generator,
    ModelSource,
    Runtime,
)
from pyamplicol.api.errors import ConfigurationError
from pyamplicol.config import (
    ColorConfig,
    EvaluatorConfig,
    EvaluatorOptimizationConfig,
    GenerationConfig,
    GenerationValidationConfig,
    JITConfig,
    ModelConfig,
    ProcessConfig,
    RunConfig,
)
from pyamplicol.generation.phase_space import massive_rambo_final_state

_NIGHTLY = pytest.mark.loop_nightly
_MASSES = {6: 173.0}


def _config(accuracy: str, orders, reference) -> RunConfig:
    selection: dict[str, object] = {}
    if reference is not None:
        selection["reference_color_order"] = list(reference)
    if orders is not None:
        selection.update(coupling_order_policy="explicit", max_coupling_orders=orders)
    return RunConfig(
        action="generate",
        model=ModelConfig(cache=False),
        color=ColorConfig(accuracy=accuracy),
        process=ProcessConfig(**selection),
        generation=GenerationConfig(
            workers=1,
            emit_api_bundle=False,
            validation=GenerationValidationConfig(
                enabled=False, post_build_validation=False
            ),
        ),
        evaluator=EvaluatorConfig(
            execution_mode="compiled",
            optimization=EvaluatorOptimizationConfig(cores=1, horner_iterations=1),
            jit=JITConfig(optimization_level=0),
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
        for seed in (7, 8)
    ]


@pytest.fixture(scope="module")
def generate(tmp_path_factory: pytest.TempPathFactory):
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    root = tmp_path_factory.mktemp("correlated-reference-order")
    count = [0]

    def artifact(
        model: str,
        process: str,
        accuracy: str,
        orders,
        reference,
        *,
        correlated: bool = True,
    ) -> Path:
        count[0] += 1
        path = root / f"a{count[0]}"
        legs = len(process.replace(">", "").split())
        declarations = CorrelatorConfig(
            color_correlations=tuple(
                ColorCorrelator.dipole(f"T{i}_{j}", i, j)
                for i in range(1, legs + 1)
                for j in range(i + 1, legs + 1)
            )
        )
        Generator(_config(accuracy, orders, reference)).generate(
            process,
            path,
            model=(
                ModelSource.built_in_sm()
                if model == "sm"
                else ModelSource.built_in_sm_heft()
            ),
            **({"correlators": declarations} if correlated else {}),
        )
        return path

    return artifact


def _values(path: Path, points) -> dict[str, list[float]]:
    runtime = Runtime.load(path)
    legs = len(points[0])
    values = {
        "born": [float(v.real) for v in runtime.evaluate_correlated(points)],
        "ordinary": [complex(v).real for v in runtime.evaluate(points)],
    }
    for i in range(1, legs + 1):
        for j in range(i + 1, legs + 1):
            name = f"T{i}_{j}"
            row = runtime.evaluate_correlated(points, color_correlation=name)
            values[name] = [float(v.real) for v in row]
    return values


def _words(path: Path) -> list[tuple[int, ...]]:
    """The coherent groups' colour words in sector order."""

    payload = json.loads((path / "correlators.json").read_text(encoding="utf-8"))
    (record,) = payload["processes"].values()
    groups = sorted(
        record["coherent_groups"], key=lambda group: int(group["color_sector_id"])
    )
    words: list[tuple[int, ...]] = []
    for group in groups:
        word = tuple(int(label) for label in group["color_word"])
        if word not in words:
            words.append(word)
    return words


def _rotations(word: tuple[int, ...]) -> set[tuple[int, ...]]:
    return {word[i:] + word[:i] for i in range(len(word))}


# (model, process, orders, references, first): which sector the reordered plan
# lists first. "trace": the reference's trace, up to rotation; "line": a
# reference starting at the quark (label 3) is that open line's word, one
# starting at a gluon names no sector and reorders nothing; None: the
# spellings of quark lines are checked by value and coverage only; "none":
# the references name no sector and reorder nothing.
_CASES = (
    pytest.param(
        "sm",
        "g g > g g",
        None,
        ((1, 3, 4, 2), (2, 3, 4, 1), (1, 2, 4, 3)),
        "trace",
        id="qcd",
    ),
    pytest.param(
        "sm",
        "d d~ > u u~ g",
        None,
        ((3, 4, 1, 5, 2), (1, 5, 2, 3, 4), (2, 5, 1, 3, 4), (2, 4, 3, 5, 1)),
        None,
        id="two-lines",
    ),
    pytest.param(
        "heft",
        "g g > t t~",
        {"QCD": 2, "QED": 1, "HIG": 1},
        ((3, 2, 1, 4), (3, 1, 2, 4), (1, 3, 2, 4)),
        "line",
        id="line-trace",
    ),
    pytest.param(
        "heft",
        "g g > g g",
        {"QCD": 0, "QED": 0, "HIG": 2},
        ((1, 3, 4, 2), (2, 3, 4, 1)),
        # Two two-gluon traces only: a four-gluon trace names no sector.
        "none",
        id="traces-only",
    ),
    pytest.param(
        "sm",
        "u u~ > g g g",
        None,
        ((2, 3, 4, 5, 1), (1, 5, 4, 3, 2), (2, 4, 3, 5, 1)),
        None,
        id="quark-gluons",
        marks=_NIGHTLY,
    ),
    pytest.param(
        "heft",
        "g g > g g",
        {"QCD": 2, "QED": 0, "HIG": 2},
        ((1, 3, 4, 2), (2, 3, 4, 1)),
        "trace",
        id="traces-qcd",
        marks=_NIGHTLY,
    ),
)


@pytest.mark.parametrize(
    "accuracy", ["full", "lc", pytest.param("nlc", marks=_NIGHTLY)]
)
@pytest.mark.parametrize(("model", "process", "orders", "references", "first"), _CASES)
def test_a_reference_order_relabels_and_changes_no_correlator(
    generate, model, process, orders, references, first, accuracy
) -> None:
    default = generate(model, process, accuracy, orders, None)
    points = _points(Runtime.load(default))
    expected = _values(default, points)
    words = _words(default)
    for reference in references:
        reordered = generate(model, process, accuracy, orders, reference)
        r_words = _words(reordered)
        assert sorted(r_words) == sorted(words), reference
        if first == "trace":
            assert r_words[0] in _rotations(tuple(reference)), (reference, r_words)
        elif first == "line" and reference[0] == 3:
            assert r_words[0] == tuple(reference), (reference, r_words)
        elif first in ("line", "none"):
            assert r_words == words, reference
        actual = _values(reordered, points)
        assert set(actual) == set(expected)
        scale = max(abs(value) for value in expected["born"])
        for name, values in actual.items():
            for a, b in zip(values, expected[name], strict=True):
                assert a == pytest.approx(b, rel=1e-12, abs=1e-14 * scale), (
                    name,
                    reference,
                )


def _flow_values(runtime: Runtime, points, flow: str) -> list[float]:
    """One LC flow through evaluate, evaluate_orders and evaluate_resolved
    (each must accept the id and give the same value)."""

    values = [complex(v).real for v in runtime.evaluate(points, color_flows=[flow])]
    ordered = runtime.evaluate_orders(points, color_flows=[flow])
    summed = [
        sum(complex(row[i]).real for row in map(ordered.for_order, ordered.orders))
        for i in range(len(points))
    ]
    resolved = runtime.evaluate_resolved(points, color_flows=[flow])
    assert resolved.color_ids == (flow,)
    totals = [complex(v).real for v in resolved.total()]
    for a, b, c in zip(values, summed, totals, strict=True):
        assert b == pytest.approx(a, rel=1e-12, abs=1e-300), flow
        assert c == pytest.approx(a, rel=1e-12, abs=1e-300), flow
    return values


def test_a_reference_spelling_lines_in_another_order_keeps_the_lc_flow(
    generate,
) -> None:
    """``c d > u s`` with the two lines spelled in the other order: the
    referenced correlated artifact publishes the ordinary LC artifact's flow
    ``flow:3,2,4,1`` (not ``flow:4,1,3,2``), every evaluation accepts it, and
    its coherent groups are the default order's."""

    orders = {"QCD": 0, "QED": 2}
    reference = (4, 1, 3, 2)
    default_path = generate("sm", "c d > u s", "lc", orders, None)
    referenced_path = generate("sm", "c d > u s", "lc", orders, reference)
    default = Runtime.load(default_path)
    referenced = Runtime.load(referenced_path)
    ordinary = Runtime.load(
        generate("sm", "c d > u s", "lc", orders, reference, correlated=False)
    )
    ids = referenced.physics.color_ids
    assert ids == ordinary.physics.color_ids == default.physics.color_ids
    assert "flow:3,2,4,1" in ids and "flow:4,1,3,2" not in ids
    assert _words(referenced_path) == _words(default_path) == [(3, 2, 4, 1)]
    points = _points(referenced)
    value = _flow_values(referenced, points, "flow:3,2,4,1")
    assert value[0] == pytest.approx(0.04810789484885762, rel=1e-12)
    for runtime in (ordinary, default):
        expected = _flow_values(runtime, points, "flow:3,2,4,1")
        assert value == pytest.approx(expected, rel=1e-12)


def _block_permuted_spellings(process: str, every: int) -> tuple[tuple[int, ...], ...]:
    """Every ``every``-th word of the complete plan that writes two or more
    open lines in another order than the LC plan (the references that name
    a tensor by another spelling of it)."""

    from pyamplicol.color.plan import build_color_plan
    from pyamplicol.generation.correlated import _is_lc_spelling
    from pyamplicol.models.builtin.process_ir import build_process_ir

    plan = build_color_plan(
        build_process_ir(process, color_accuracy="full"), color_accuracy="full"
    )
    words = tuple(
        tuple(sector.word_labels)
        for sector in plan.sectors
        if not _is_lc_spelling(sector)
    )
    assert words, process
    return words[::every]


# (model, process, orders, references): the correlated LC artifact publishes
# the ordinary LC artifact's flows, each with its value, under each reference
# and without one.
_FLOW_CASES = (
    pytest.param(
        "sm",
        "c d > u s",
        {"QCD": 0, "QED": 2},
        tuple(permutations((1, 2, 3, 4))),
        id="two-lines-every-order",
    ),
    pytest.param(
        "sm",
        "d d~ > u u~ g",
        None,
        (
            (1, 5, 2, 3, 4),
            (1, 2, 3, 5, 4),
            *_block_permuted_spellings("d d~ > u u~ g", 1),
        ),
        id="two-lines-gluon",
    ),
    pytest.param(
        "sm",
        "u u~ > c c~ s s~",
        None,
        _block_permuted_spellings("u u~ > c c~ s s~", 3),
        id="three-lines",
    ),
    pytest.param(
        "sm",
        "u u~ > g g g",
        None,
        ((2, 3, 4, 5, 1), (1, 5, 4, 3, 2), (2, 4, 3, 5, 1)),
        id="one-line",
    ),
)


@pytest.mark.parametrize(("model", "process", "orders", "references"), _FLOW_CASES)
def test_the_correlated_lc_artifact_publishes_the_ordinary_flows(
    generate, model, process, orders, references
) -> None:
    for reference in (None, *references):
        correlated = Runtime.load(generate(model, process, "lc", orders, reference))
        ordinary = Runtime.load(
            generate(model, process, "lc", orders, reference, correlated=False)
        )
        assert correlated.physics.color_ids == ordinary.physics.color_ids, reference
        points = _points(ordinary)
        scale = max(abs(complex(v)) for v in ordinary.evaluate(points))
        for flow in ordinary.physics.color_ids:
            actual = _flow_values(correlated, points, flow)
            expected = _flow_values(ordinary, points, flow)
            for a, b in zip(actual, expected, strict=True):
                assert a == pytest.approx(b, rel=1e-12, abs=1e-14 * scale), (
                    reference,
                    flow,
                )


@pytest.mark.parametrize(
    ("word", "problem"),
    [
        pytest.param((1, 2, 2, 3), r"repeats the labels \[2\]", id="repeated"),
        pytest.param((1, 2, 3, 5), r"names labels \[5\]", id="foreign"),
    ],
)
def test_a_malformed_reference_is_a_configuration_error(
    tmp_path: Path, word, problem: str
) -> None:
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    output = tmp_path / "artifact"
    with pytest.raises(ConfigurationError, match=problem):
        Generator(_config("full", None, word)).generate(
            "g g > g g",
            output,
            model=ModelSource.built_in_sm(),
            correlators=CorrelatorConfig(
                color_correlations=(ColorCorrelator.dipole("T1_2", 1, 2),)
            ),
        )
    assert not output.exists()
