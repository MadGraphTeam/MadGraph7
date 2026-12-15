# SPDX-License-Identifier: 0BSD
"""Single-helicity evaluation of v2 virtuals: the public selector forms, the
per-point helicity batch and the runtime's single-helicity fast paths.

Oracles:

* the selector forms: a zero-based position, a tuple of helicity values, a
  bare string ID (``h<k>`` or ``h:<values>``), a set of
  ``HelicityConfiguration`` and their lists select the same row, bitwise;
  booleans, out-of-range positions, values of no configuration, repeated
  selectors and non-sequences are refused typed;
* ``helicity_by_point``: a mixed batch in ONE native call is bitwise each
  point's single-helicity call (Born-interfered at full colour: the union's
  liveness and per-point Born row masks; loop-induced: one output per
  distinct row on the same amplitude vectors);
* the single helicities partition the inclusive value; a complete selection
  is the inclusive evaluation bitwise;
* a structurally vanishing Born helicity (massless quarks conserve
  helicity) is flagged in ``physics`` and its virtual is exactly zero;
* the row-liveness cache: alternating helicities form each selection's
  liveness once; ``prepare(helicities=...)`` forms it before any point.
"""

from __future__ import annotations

import json
import struct
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from pyamplicol.api.errors import CompatibilityError
from pyamplicol.api.services import parse_helicity_argument

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "tests" / "fixtures" / "loop" / "legacy"
PARAMETERS = {"aS": "0.118", "MT": "173"}


@pytest.fixture(scope="module")
def born(loop_sm_colour_model, loop_native, tmp_path_factory) -> Path:
    """u u~ > d d~ at full colour (QCD corrections): massless quarks, so
    twelve of its sixteen Born helicity rows vanish structurally."""

    from tests.unit.test_loop_v2_fc_selection import generate_born

    del loop_native
    return generate_born(
        tmp_path_factory.mktemp("single-helicity"),
        loop_sm_colour_model,
        "u u~ > d d~",
        "full",
    )


@pytest.fixture(scope="module")
def induced(loop_sm_ufo, loop_native, tmp_path_factory) -> Path:
    """The loop-induced g g > h g g artifact."""

    from tests.unit.loop_v2_induced_observables_rows import generate

    del loop_native
    return generate(
        tmp_path_factory.mktemp("single-helicity-li"), "li_gg_hgg", "g g > h g g"
    )


def _born_runtime(path: Path) -> Any:
    from pyamplicol import Runtime

    return Runtime.load(path, process="p", model_parameters=PARAMETERS)


def _induced_runtime(path: Path) -> Any:
    from pyamplicol import Runtime

    return Runtime.load(path, process="p")


def _born_points() -> tuple[list[Any], list[Any]]:
    fixture = json.loads((LEGACY / "uudd.json").read_text())
    return fixture["points"], fixture["scales_squared"]


def _induced_points() -> tuple[list[Any], list[Any]]:
    from tests.unit.test_loop_v2_induced import _fixture

    fixture = _fixture("li_gg_hgg")
    return fixture["points"], [str(Fraction(mu) ** 2) for mu in fixture["mu_r"]]


def _bits(value: Any) -> Any:
    """A coefficient's IEEE bytes up to the sign of a zero."""

    if value is None:
        return None
    if isinstance(value, complex):
        return (_bits(value.real), _bits(value.imag))
    return struct.pack("<d", float(value) + 0.0)


def _rows(result: Any) -> list[tuple[Any, ...]]:
    """Each point's finite part, poles and Born, as bits."""

    out = []
    for index in range(len(result.finite)):
        values = [*result.finite[index], *result.born_values[index]]
        for poles in (result.single_pole, result.double_pole):
            if poles is not None and poles[index] is not None:
                values.extend(poles[index])
        out.append(tuple(_bits(v) for v in values))
    return out


def _floats(result: Any) -> list[list[float]]:
    return [
        [float(v) for v in (*result.finite[i], *result.born_values[i])]
        for i in range(len(result.finite))
    ]


def _runtime_and_points(kind: str, born: Path, induced: Path):
    if kind == "born":
        return _born_runtime(born), *_born_points()
    return _induced_runtime(induced), *_induced_points()


def test_command_line_helicity_selectors():
    assert parse_helicity_argument("3") == 3
    assert parse_helicity_argument("-1,+1,-1,1") == (-1, 1, -1, 1)
    assert parse_helicity_argument("(-1, 1, 0)") == (-1, 1, 0)
    assert parse_helicity_argument("h3") == "h3"
    assert parse_helicity_argument("h:-1,+1") == "h:-1,+1"
    assert parse_helicity_argument("-3") == "-3"
    assert parse_helicity_argument("(3)") == "(3)"


@pytest.mark.loop_physics
@pytest.mark.parametrize("kind", ["born", "induced"])
def test_every_helicity_selector_form_selects_the_same_row(born, induced, kind):
    runtime, points, scales = _runtime_and_points(kind, born, induced)
    configurations = runtime.physics.helicities
    chosen = next(h for h in configurations[3:] if not h.structural_zero)
    k = chosen.index

    def run(selector: Any) -> list[tuple[Any, ...]]:
        return _rows(runtime.evaluate(points, mu_r2=scales, helicities=selector))

    reference = run([chosen.id])
    assert any(any(v != _bits(0.0) for v in row) for row in reference)
    values_id = "h:" + ",".join(f"{v:+d}" for v in chosen.values)
    for selector in (
        k,
        [k],
        chosen.id,
        values_id,
        tuple(chosen.values),
        [tuple(chosen.values)],
        {chosen},
        [chosen],
    ):
        assert run(selector) == reference, selector
    other = next(h for h in configurations if h.index != k and not h.structural_zero)
    pair = run([k, other.index])
    assert pair == run([chosen.id, tuple(other.values)])
    count = len(configurations)
    for bad, error in (
        (True, TypeError),
        ([True], TypeError),
        (count, ValueError),
        (-1, ValueError),
        ([k, k], ValueError),
        ([chosen.id, k], ValueError),
        ((*chosen.values, 1), ValueError),
        (b"h0", TypeError),
        ({"h0": 1}, TypeError),
        (1.0, TypeError),
    ):
        with pytest.raises(error):
            runtime.evaluate(points, mu_r2=scales, helicities=bad)
    absent = tuple(7 for _ in chosen.values)
    with pytest.raises(ValueError, match="no helicity configuration"):
        runtime.evaluate(points, mu_r2=scales, helicities=absent)
    assert runtime.physics.selector_capabilities == ("helicity",)


@pytest.mark.loop_physics
@pytest.mark.parametrize("kind", ["born", "induced"])
def test_a_mixed_helicity_batch_is_one_call_equal_to_single_calls(
    born, induced, kind, monkeypatch
):
    runtime, points, scales = _runtime_and_points(kind, born, induced)
    configurations = [h for h in runtime.physics.helicities if not h.structural_zero]
    batch = [*points, *points]
    batch_scales = [*scales, *scales]
    chosen = [
        configurations[(5 * i + 1) % len(configurations)] for i in range(len(batch))
    ]
    singles = [
        _rows(runtime.evaluate([p], mu_r2=[s], helicities=h.id))[0]
        for p, s, h in zip(batch, batch_scales, chosen, strict=True)
    ]
    if kind == "born":
        from pyamplicol.loops.v2 import native_observables

        calls = []
        original = native_observables.StoredColumns._evaluations

        def counted(self, points, *args, **kwargs):
            calls.append(len(points))
            return original(self, points, *args, **kwargs)

        monkeypatch.setattr(native_observables.StoredColumns, "_evaluations", counted)
    else:
        executor = runtime._backend._executor
        calls = []
        original_runs = executor.runs

        def counted_runs(points, *args, **kwargs):
            calls.append(len(points))
            return original_runs(points, *args, **kwargs)

        monkeypatch.setattr(executor, "runs", counted_runs)
    mixed = _rows(
        runtime.evaluate(
            batch, mu_r2=batch_scales, helicity_by_point=[h.id for h in chosen]
        )
    )
    assert calls == [len(batch)]
    assert mixed == singles
    # Positions, values and configurations name the same rows.
    assert (
        _rows(
            runtime.evaluate(
                batch, mu_r2=batch_scales, helicity_by_point=[h.index for h in chosen]
            )
        )
        == mixed
    )
    assert (
        _rows(
            runtime.evaluate(
                batch,
                mu_r2=batch_scales,
                helicity_by_point=[tuple(h.values) for h in chosen],
            )
        )
        == mixed
    )
    # One helicity for every point is that batch-wide selection.
    same = [chosen[0].id] * len(batch)
    assert _rows(
        runtime.evaluate(batch, mu_r2=batch_scales, helicity_by_point=same)
    ) == _rows(runtime.evaluate(batch, mu_r2=batch_scales, helicities=chosen[0].id))
    with pytest.raises(ValueError, match="one helicity selector per point"):
        runtime.evaluate(batch, mu_r2=batch_scales, helicity_by_point=same[:-1])
    with pytest.raises(ValueError, match="mutually exclusive"):
        runtime.evaluate(
            batch, mu_r2=batch_scales, helicities=0, helicity_by_point=same
        )
    with pytest.raises(CompatibilityError, match="color_flow_by_point"):
        runtime.evaluate(
            batch, mu_r2=batch_scales, color_flow_by_point=["full"] * len(batch)
        )


@pytest.mark.loop_physics
@pytest.mark.parametrize("kind", ["born", "induced"])
def test_single_helicities_partition_the_inclusive_value(born, induced, kind):
    runtime, points, scales = _runtime_and_points(kind, born, induced)
    configurations = runtime.physics.helicities
    inclusive = runtime.evaluate(points, mu_r2=scales)
    totals = _floats(inclusive)
    summed = [[0.0] * len(row) for row in totals]
    for h in configurations:
        part = _floats(runtime.evaluate(points, mu_r2=scales, helicities=h.index))
        for row, values in zip(summed, part, strict=True):
            for k, value in enumerate(values):
                row[k] += value
    for row, total in zip(summed, totals, strict=True):
        scale = max(abs(v) for v in total)
        assert scale > 0.0
        assert max(abs(a - b) for a, b in zip(row, total, strict=True)) <= 1e-12 * scale
    complete = runtime.evaluate(
        points, mu_r2=scales, helicities=list(range(len(configurations)))
    )
    assert _rows(complete) == _rows(inclusive)


@pytest.mark.loop_physics
def test_a_structurally_vanishing_helicity_is_flagged_and_exactly_zero(born):
    runtime = _born_runtime(born)
    points, scales = _born_points()
    physics = runtime.physics
    zeros = [h for h in physics.helicities if h.structural_zero]
    # Massless quarks conserve the helicity along each quark line: four of
    # the sixteen rows have a Born amplitude.
    assert physics.structural_zero_helicity_count == len(zeros) == 12
    live = [h for h in physics.helicities if not h.structural_zero]
    zero = 0.0
    for h in zeros[:3]:
        result = runtime.evaluate(points, mu_r2=scales, helicities=h.id)
        assert all(v == zero for row in _floats(result) for v in row)
        for poles in (result.single_pole, result.double_pole):
            assert all(v == zero for point in poles for v in point)
    # The vanishing Born rows are short-circuited natively.
    observables = runtime._backend._observable_runtime()
    rows, _ = observables.selection_catalogue().resolve([zeros[2].id], None)
    (entry,) = [v for k, v in observables._selections.items() if k[1].rows == rows]
    report = entry.columns.last_report
    assert report["counts"].get("vanishing Born points") == len(points)
    # A live row is not.
    nonzero = runtime.evaluate(points, mu_r2=scales, helicities=live[0].id)
    assert all(row[0] != zero for row in _floats(nonzero))


def _template_executor(runtime: Any) -> Any:
    observables = runtime._backend._observable_runtime()
    columns = {id(v.columns): v.columns for _k, v in observables._selections.items()}
    (template,) = columns.values()
    (executor,) = template._native.values()
    return executor


@pytest.mark.loop_physics
def test_alternating_helicities_reuse_their_row_liveness(born, monkeypatch):
    from pyamplicol.loops.v2 import selection as lc

    monkeypatch.setenv(lc.SELECTION_CACHE_ENVIRONMENT, "8")
    runtime = _born_runtime(born)
    points, scales = _born_points()
    live = [h for h in runtime.physics.helicities if not h.structural_zero]
    first = {}
    for h in (live[0], live[1], live[0], live[1], live[0]):
        values = _rows(runtime.evaluate(points, mu_r2=scales, helicities=h.id))
        assert first.setdefault(h.id, values) == values
    kept, held, formed = _template_executor(runtime).liveness_cache()
    assert (kept, formed) == (2, 2)
    assert held > 0


@pytest.mark.loop_physics
def test_prepare_forms_a_selection_before_its_first_point(born):
    runtime = _born_runtime(born)
    points, scales = _born_points()
    live = [h for h in runtime.physics.helicities if not h.structural_zero]
    reference = _rows(
        _born_runtime(born).evaluate(points, mu_r2=scales, helicities=live[2].id)
    )
    runtime._backend.prepare(reduction="ninjars", helicities=[live[2].id])
    executor = _template_executor(runtime)
    assert executor.liveness_cache()[2] == 1
    assert _rows(runtime.evaluate(points, mu_r2=scales, helicities=live[2].id)) == (
        reference
    )
    assert executor.liveness_cache()[2] == 1
    # A complete selection prepares the inclusive executor only.
    runtime._backend.prepare(
        reduction="ninjars",
        helicities=[h.id for h in runtime.physics.helicities],
    )
    assert executor.liveness_cache()[2] == 1
