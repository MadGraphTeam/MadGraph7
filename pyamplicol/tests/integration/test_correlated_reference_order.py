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

    def artifact(model: str, process: str, accuracy: str, orders, reference) -> Path:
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
            correlators=declarations,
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
