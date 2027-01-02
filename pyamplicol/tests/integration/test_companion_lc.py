# SPDX-License-Identifier: 0BSD
"""Leading colour from the selector-only full-colour companion (LC from FC).

The companion's LC(h) must equal the leading-colour artifact's helicity-fixed
sum over all colour flows, |LC_fc(h) - LC_ref(h)| <= 1e-12 max_h LC_ref(h) per
point, and its full colour must be bitwise that of the FC-only call. Quark
classes (and pure gluons in the trace basis, a missing factor 2 of folded
reflections) take the owner sum, pure gluons in the adjoint basis the
truncated colour kernel; selector-off companions have none. Flavour-union
templates give both per assignment row. Small tiles and per-helicity families
(RUSTICOL_COMPANION_TILE_LANES, RUSTICOL_COMPANION_HELICITY_BATCH, read per
runtime load) reach the multi-tile LC slices, with a short last tile.
"""

from __future__ import annotations

import json
import math
import random

import pytest
from pyamplicol._rusticol import Runtime as NativeRuntime

from pyamplicol import Generator, ModelSource, ProcessSet
from pyamplicol.assets.prepared_models import (
    BUILTIN_SM_JIT_O2,
    packaged_prepared_model_path,
)
from pyamplicol.config import (
    ColorConfig,
    EvaluatorConfig,
    EvaluatorOptimizationConfig,
    GenerationConfig,
    GenerationRelationDiscoveryConfig,
    GenerationValidationConfig,
    JITConfig,
    ProcessConfig,
    RunConfig,
)

# expression -> expected companion LC kind (1 owner sum, 2 colour kernel)
KINDS = {
    "u u~ > d d~ g": 1,
    "u u > u u g": 1,
    "u g > u g g": 1,
    "d d~ > g g": 1,
    "u u~ > d d~ s s~": 1,
    "u u~ > d d~ g g": 1,
    "g g > g g g": 2,
    "g g > g g g g": 2,
}
# pure gluons in the trace basis: all (n-1)! traces are owners
TRACE_KINDS = {"g g > g g g": 1, "g g > g g g g": 1}
TOLERANCE = 1e-12
# odd: the last tile of two lanes is short
POINTS = 5
JETS = ["g", "d", "u", "s", "c", "d~", "u~", "s~", "c~"]
UNION_EXPRESSIONS = ("j j > j j", "j j > j j g")
# (tile lanes, helicity batching) environment of a runtime load
TILINGS = {
    "default": {},
    "tiles": {"RUSTICOL_COMPANION_TILE_LANES": "2"},
    "per-helicity": {
        "RUSTICOL_COMPANION_TILE_LANES": "2",
        "RUSTICOL_COMPANION_HELICITY_BATCH": "0",
    },
}


def _config(accuracy, *, selector_only=False, fft_basis="adjoint", unions=False):
    return RunConfig(
        action="generate",
        color=ColorConfig(accuracy=accuracy, fft_basis=fft_basis),
        process=ProcessConfig(
            flavor_scheme=4,
            multiparticles={"j": JETS} if unions else {},
            flavor_blind_strict=True,
            flavor_unions=unions,
            flavor_union_crossing=unions,
            max_coupling_orders={"QED": 0},
        ),
        generation=GenerationConfig(
            workers=1,
            emit_api_bundle=False,
            selector_only_full_colour=selector_only,
            relation_discovery=GenerationRelationDiscoveryConfig(mode="off"),
            validation=GenerationValidationConfig(
                enabled=False, post_build_validation=False
            ),
        ),
        evaluator=EvaluatorConfig(
            execution_mode="recurrence",
            optimization=EvaluatorOptimizationConfig(cores=1),
            jit=JITConfig(optimization_level=2),
        ),
    )


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("companion-lc")
    expressions = tuple(KINDS)
    plan = {
        "lc": (_config("lc"), expressions),
        "full": (_config("full", selector_only=True), expressions),
        "full-trace": (
            _config("full", selector_only=True, fft_basis="trace"),
            tuple(TRACE_KINDS),
        ),
        "full-plain": (_config("full"), ("u u~ > d d~ g", "g g > g g g")),
        # unions need lc/full; an NLC selector-only companion may still carry LC
        "nlc": (_config("nlc", selector_only=True), ("u u~ > d d~ g",)),
        # as MG7: unions and crossing on both, the full colour selector-only
        "lc-unions": (_config("lc", unions=True), UNION_EXPRESSIONS),
        "full-unions": (
            _config("full", selector_only=True, unions=True),
            UNION_EXPRESSIONS,
        ),
    }
    paths = {}
    with packaged_prepared_model_path(BUILTIN_SM_JIT_O2) as prepared_model:
        for kind, (config, chosen) in plan.items():
            paths[kind] = root / kind
            names = tuple(f"p{index}" for index in range(len(chosen)))
            Generator(config).generate(
                ProcessSet.from_expressions(chosen, names=names),
                paths[kind],
                model=ModelSource.from_path(prepared_model),
            )
    return paths


@pytest.fixture(params=sorted(TILINGS))
def tiling(request, monkeypatch):
    for name, value in TILINGS[request.param].items():
        monkeypatch.setenv(name, value)
    return request.param


def _rambo_point(expression, rng: random.Random, sqrt_s: float = 1000.0):
    """Massless 2 -> n point: beams along z, a RAMBO final state (expression or
    final-state count)."""
    final = (
        expression
        if isinstance(expression, int)
        else len(expression.split(">")[1].split())
    )
    qs = []
    for _ in range(final):
        cos, phi = 2 * rng.random() - 1, 2 * math.pi * rng.random()
        energy = -math.log(rng.random() * rng.random())
        sin = math.sqrt(1 - cos * cos)
        qs.append(
            (
                energy,
                energy * sin * math.cos(phi),
                energy * sin * math.sin(phi),
                energy * cos,
            )
        )
    total = [sum(q[i] for q in qs) for i in range(4)]
    mass = math.sqrt(total[0] ** 2 - sum(total[i] ** 2 for i in (1, 2, 3)))
    b = [-total[i] / mass for i in (1, 2, 3)]
    x, gamma = sqrt_s / mass, total[0] / mass
    a = 1 / (1 + gamma)
    out = [(sqrt_s / 2, 0.0, 0.0, sqrt_s / 2), (sqrt_s / 2, 0.0, 0.0, -sqrt_s / 2)]
    for q in qs:
        bq = sum(b[i] * q[i + 1] for i in range(3))
        out.append(
            tuple(
                [x * (gamma * q[0] + bq)]
                + [x * (q[i + 1] + b[i] * q[0] + a * bq * b[i]) for i in range(3)]
            )
        )
    return out


def _helicity_ids(runtime):
    return [h.id for h in runtime.physics.helicities]


def _assert_lc_matches(lc_runtime, full_runtime, expression, seed):
    rng = random.Random(seed)
    points = [_rambo_point(expression, rng) for _ in range(POINTS)]
    reference_ids = _helicity_ids(lc_runtime)
    full_ids = _helicity_ids(full_runtime)
    shared = [h for h in full_ids if h in reference_ids]
    assert shared, expression
    reference = {
        h: lc_runtime.evaluate(
            points, helicity_by_point=[reference_ids.index(h)] * POINTS
        )
        for h in shared
    }
    largest = [max(reference[h][p] for h in shared) for p in range(POINTS)]
    assert all(value > 0.0 for value in largest), expression
    for h in shared:
        selectors = [full_ids.index(h)] * POINTS
        fc, lc = full_runtime.evaluate_with_lc(points, selectors)
        # the FC values are those of the FC-only call, bit for bit
        assert fc == full_runtime.evaluate(points, helicity_by_point=selectors)
        for p in range(POINTS):
            assert abs(lc[p] - reference[h][p]) <= TOLERANCE * largest[p], (
                expression,
                h,
                p,
                lc[p],
                reference[h][p],
                largest[p],
            )
    # mixed helicities in one call (not a homogeneous chunk)
    mixed = [full_ids.index(shared[(3 * p + 1) % len(shared)]) for p in range(POINTS)]
    fc, lc = full_runtime.evaluate_with_lc(points, mixed)
    assert fc == full_runtime.evaluate(points, helicity_by_point=mixed)
    for p, selector in enumerate(mixed):
        expected = reference[full_ids[selector]][p]
        assert abs(lc[p] - expected) <= TOLERANCE * largest[p], (expression, p)


@pytest.mark.parametrize("expression", sorted(KINDS))
def test_companion_lc_equals_the_leading_colour_artifact(artifacts, expression, tiling):
    full = NativeRuntime(artifacts["full"], process=expression)
    assert full.companion_lc_kind() == KINDS[expression]
    lc = NativeRuntime(artifacts["lc"], process=expression)
    _assert_lc_matches(lc, full, expression, seed=sorted(KINDS).index(expression))


@pytest.mark.parametrize("expression", sorted(TRACE_KINDS))
def test_trace_basis_pure_gluons_take_the_owner_sum(artifacts, expression, tiling):
    full = NativeRuntime(artifacts["full-trace"], process=expression)
    assert full.companion_lc_kind() == TRACE_KINDS[expression]
    lc = NativeRuntime(artifacts["lc"], process=expression)
    _assert_lc_matches(lc, full, expression, seed=101)


def test_companion_lc_is_refused_without_an_extraction(artifacts):
    for expression in ("u u~ > d d~ g", "g g > g g g"):
        plain = NativeRuntime(artifacts["full-plain"], process=expression)
        assert plain.companion_lc_kind() == 0
        point = _rambo_point(expression, random.Random(7))
        with pytest.raises(Exception, match=r"(?i)lc|leading|companion"):
            plain.evaluate_with_lc([point], [0])
    nlc = NativeRuntime(artifacts["nlc"], process="u u~ > d d~ g")
    if nlc.companion_lc_kind() != 0:
        lc = NativeRuntime(artifacts["lc"], process="u u~ > d d~ g")
        _assert_lc_matches(lc, nlc, "u u~ > d d~ g", seed=5)


def _union_templates(path):
    """(template id, its assignments) of every flavour-union template."""
    manifest = json.loads((path / "artifact.json").read_text(encoding="utf-8"))
    result = []
    for process in manifest["processes"]:
        runtime = NativeRuntime(path, process=process["id"])
        assignments = json.loads(runtime.flavour_union_assignments_json())
        if assignments:
            result.append((process["id"], assignments))
    return result


def _assignment_key(entry):
    return entry["process_id"], tuple(entry["permutation"]), entry.get("crossing")


def _check_assignments(call, selectors, expected):
    """FC of one with-LC call bitwise that of evaluate_assignments, LC within
    TOLERANCE * max_h LC of ``expected`` per row."""
    full, points, offsets, rows, largest = call
    fc, values = full.evaluate_assignments_with_lc(points, offsets, rows, selectors)
    assert fc == full.evaluate_assignments(
        points, offsets, rows, helicity_by_point=selectors
    ), selectors
    for r, value in enumerate(values):
        assert abs(value - expected[r]) <= TOLERANCE * largest[r], (
            selectors, r, value, expected[r], largest[r]
        )


def test_union_assignments_give_lc_beside_their_full_colour(artifacts, tiling):
    """Every assignment row (a duplicate per point too) at every helicity, and a
    mixed-helicity call: FC bitwise that of evaluate_assignments, LC within
    TOLERANCE * max_h LC of the leading-colour artifact's same assignment. A
    call takes one crossing per point, at momenta negated on its crossed slots."""
    lc_path, full_path = artifacts["lc-unions"], artifacts["full-unions"]
    templates = _union_templates(full_path)
    assert templates
    rng = random.Random(23)
    checked = 0
    for template, assignments in templates:
        full = NativeRuntime(full_path, process=template)
        assert full.companion_lc_kind() == 1, template
        lc = NativeRuntime(lc_path, process=template)
        lc_assignments = json.loads(lc.flavour_union_assignments_json())
        assert list(map(_assignment_key, lc_assignments)) == list(
            map(_assignment_key, assignments)
        ), template
        final = len(full.physics.external_particles) - 2
        physical = [_rambo_point(final, rng) for _ in range(POINTS)]
        full_ids, lc_ids = _helicity_ids(full), _helicity_ids(lc)
        shared = [h for h in full_ids if h in lc_ids]
        assert shared, template
        crossings = {}
        for index, entry in enumerate(assignments):
            signs = tuple(entry.get("momentum_signs") or (1,) * (final + 2))
            crossings.setdefault((int(entry.get("crossing", 0)), signs), []).append(
                index
            )
        for (_, signs), ids in crossings.items():
            points = [
                [
                    tuple(sign * v for v in leg)
                    for sign, leg in zip(signs, point, strict=True)
                ]
                for point in physical
            ]
            rows = (ids + ids[:1]) * POINTS
            offsets = [k * (len(ids) + 1) for k in range(POINTS + 1)]
            reference = {
                h: lc.evaluate_assignments(
                    points, offsets, rows, helicity_by_point=[lc_ids.index(h)] * POINTS
                )
                for h in shared
            }
            largest = [max(reference[h][r] for h in shared) for r in range(len(rows))]
            assert any(value > 0.0 for value in largest), template

            call = (full, points, offsets, rows, largest)
            for h in shared:
                _check_assignments(call, [full_ids.index(h)] * POINTS, reference[h])
            mixed = [shared[(3 * p + 1) % len(shared)] for p in range(POINTS)]
            point_of_row = [p for p in range(POINTS) for _ in range(len(ids) + 1)]
            _check_assignments(
                call,
                [full_ids.index(h) for h in mixed],
                [reference[mixed[point_of_row[r]]][r] for r in range(len(rows))],
            )
            checked += len(ids)
    assert checked > len(templates)
