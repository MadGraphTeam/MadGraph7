# SPDX-License-Identifier: 0BSD
"""Reweight providers with the leading colour from the full-colour companion.

With parameter lc_from_fc (default on; UMAMI_REWEIGHT_LC_FROM_FC=0 starts it
off), unswitched events take the LC of the ratio from the target's selector-only
companion, in the call that gives the full colour, instead of from the
reference artifact. For outputs generated as MG7 does (flavour unions, crossing,
selector-only full colour), every (channel, flavour, exported helicity) at RAMBO
points must give the same ratio on and off, up to the LC tolerance
|dLC(h)| <= 1e-12 max_h LC(h), and switched events the same draws and ratios bit
for bit. Pure gluons in the trace basis catch a missing factor 2; a target
without companion LC (selector off) gives bitwise equal ratios.
"""

from __future__ import annotations

import ctypes as ct
import math
import os
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from pyamplicol._rusticol import Runtime as NativeRuntime

from pyamplicol import Generator, ModelSource, ProcessSet
from pyamplicol.artifacts.umami_reweight import write_reweight_provider
from pyamplicol.artifacts.umami_reweight_data import decode_reweight_data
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
from tests.integration.test_umami_api import _config_executable, _library, _unavailable
from tests.integration.test_umami_flavor_switch import IN, OUT

JETS = ["g", "d", "u", "s", "c", "d~", "u~", "s~", "c~"]
TOLERANCE = 1e-12
SWITCH_LINES = 2


def _config(accuracy, *, unions, selector_only=False, fft_basis="adjoint"):
    # as madgraph.iolibs.amplicol_generation.generate_artifact
    return RunConfig(
        action="generate",
        color=ColorConfig(accuracy=accuracy, fft_basis=fft_basis),
        process=ProcessConfig(
            flavor_scheme=4,
            multiparticles={"j": JETS},
            flavor_blind_strict=True,
            coupling_order_policy="explicit",
            max_coupling_orders={"QED": 0},
            flavor_unions=unions,
            flavor_union_crossing=unions,
        ),
        generation=GenerationConfig(
            workers=1,
            emit_api_bundle=True,
            pack_payloads=True,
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


# artifact -> (accuracy, unions and crossing, selector-only, fft basis, expressions)
ARTIFACTS = {
    "lc-jets": ("lc", True, False, "adjoint", ("j j > j j j",)),
    "full-jets": ("full", True, True, "adjoint", ("j j > j j j",)),
    "lc-gluons": ("lc", False, False, "adjoint", ("g g > g g g", "u u~ > d d~ g")),
    "full-trace": ("full", False, True, "trace", ("g g > g g g", "u u~ > d d~ g")),
    "full-plain": ("full", False, False, "adjoint", ("g g > g g g", "u u~ > d d~ g")),
}
# provider -> (reference, target, switch lines, companion LC expected)
PROVIDERS = {
    "jets": ("lc-jets", "full-jets", SWITCH_LINES, True),
    "trace": ("lc-gluons", "full-trace", None, True),
    "plain": ("lc-gluons", "full-plain", None, False),
}


def _make(directory: Path, config_executable: str) -> None:
    completed = subprocess.run(
        ["make", "-C", str(directory), f"RUSTICOL_CONFIG={config_executable}"],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    config_executable = _config_executable()
    if shutil.which("make") is None or shutil.which(os.environ.get("CC", "cc")) is None:
        _unavailable("UMAMI integration requires make and a C compiler")
    root = tmp_path_factory.mktemp("umami-lc-from-fc")
    paths = {}
    with packaged_prepared_model_path(BUILTIN_SM_JIT_O2) as prepared_model:
        for kind, (accuracy, unions, selector, basis, expressions) in ARTIFACTS.items():
            paths[kind] = root / kind
            Generator(
                _config(
                    accuracy, unions=unions, selector_only=selector, fft_basis=basis
                )
            ).generate(
                ProcessSet.from_expressions(
                    expressions, names=tuple(f"p{i}" for i in range(len(expressions)))
                ),
                paths[kind],
                model=ModelSource.from_path(prepared_model),
            )
    providers = {}
    for kind, (reference, target, lines, _) in PROVIDERS.items():
        output = root / f"reweight-{kind}"
        ids = write_reweight_provider(
            paths[reference], paths[target], output, switch_lines=lines
        )
        _make(output, config_executable)
        providers[kind] = [
            (
                output,
                decode_reweight_data(
                    (output / f"reweight_{identifier}.rwd").read_bytes()
                ),
                _library(output / f"build/libreweight_{identifier}.so"),
            )
            for identifier in ids
        ]
    return paths, providers


def _rambo(n: int, rng: random.Random, sqrt_s: float = 1000.0):
    """Massless 2 -> n - 2 point: beams along z, a RAMBO final state."""
    qs = []
    for _ in range(n - 2):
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
    point = [(sqrt_s / 2, 0.0, 0.0, sqrt_s / 2), (sqrt_s / 2, 0.0, 0.0, -sqrt_s / 2)]
    for q in qs:
        bq = sum(b[i] * q[i + 1] for i in range(3))
        point.append(
            tuple(
                [x * (gamma * q[0] + bq)]
                + [x * (q[i + 1] + b[i] * q[0] + a * bq * b[i]) for i in range(3)]
            )
        )
    return point


def _events(tables, points):
    """Every (input point, channel, flavour, exported helicity) of a provider."""
    return [
        (point, channel, flavour, label)
        for point in points
        for channel, rows in enumerate(tables.channels)
        for flavour in range(len(rows))
        for label in range(tables.provider.exported_helicity_count)
    ]


def _reference_lc(reference_artifact, tables, points):
    """(point, channel, flavour) -> LC_ref at every runtime helicity, as side 0
    evaluates the reference (permutation, signs, assignment)."""
    by_process: dict[int, list[tuple[int, int, int]]] = {}
    for p in range(len(points)):
        for channel, rows in enumerate(tables.channels):
            for flavour, row in enumerate(rows):
                by_process.setdefault(row.reference_process, []).append(
                    (p, channel, flavour)
                )
    blocks = {}
    for process, keys in by_process.items():
        process_row = tables.reference_processes[process]
        runtime = NativeRuntime(reference_artifact, process=process_row.key)
        count = process_row.helicity_count
        momenta, helicities, assignments = [], [], []
        for p, channel, flavour in keys:
            row = tables.channels[channel][flavour]
            signs = row.reference_signs or (1,) * len(points[p])
            gathered = [
                tuple(s * value for value in points[p][slot])
                for s, slot in zip(signs, row.permutation, strict=True)
            ]
            for h in range(count):
                momenta.append(gathered)
                helicities.append(h)
                assignments.append(row.reference_assignment)
        if assignments[0] >= 0:
            values = runtime.evaluate_assignments(
                momenta,
                list(range(len(momenta) + 1)),
                assignments,
                helicity_by_point=helicities,
            )
        else:
            values = runtime.evaluate(momenta, helicity_by_point=helicities)
        for position, key in enumerate(keys):
            blocks[key] = values[position * count : (position + 1) * count]
    return blocks


def _event_lc(tables, points, events, blocks):
    """Per event (LC_ref at its helicity, max_h LC_ref)."""
    index = {id(point): p for p, point in enumerate(points)}
    result = []
    for point, channel, flavour, label in events:
        block = blocks[(index[id(point)], channel, flavour)]
        h = tables.channels[channel][flavour].reference_helicity[label]
        result.append((block[h] if h >= 0 else 0.0, max(block)))
    return result


def _call(library, handle, tables, events, densities=None, switch=False, rng=None):
    """Ratio, flavour, helicity and colour outputs of one call."""
    count, n = len(events), len(events[0][0])
    if tables.switch is not None:
        assert (
            library.umami_set_parameter(handle, b"flavor_switch", float(switch), 0.0)
            == 0
        )
    momenta = (ct.c_double * (4 * n * count))(
        *(
            float(events[event][0][leg][k])
            for k in range(4)
            for leg in range(n)
            for event in range(count)
        )
    )
    inputs = {
        IN["UMAMI_IN_MOMENTA"]: momenta,
        IN["UMAMI_IN_FLAVOR_INDEX"]: (ct.c_int * count)(*(e[2] for e in events)),
        IN["UMAMI_IN_HELICITY_INDEX"]: (ct.c_int * count)(*(e[3] for e in events)),
        IN["UMAMI_IN_CHANNEL_INDEX"]: (ct.c_uint * count)(*(e[1] for e in events)),
    }
    if switch:
        inputs[IN["UMAMI_IN_PARTON_DENSITIES"]] = (ct.c_double * (26 * count))(
            *(
                densities[leg, column]
                for column in range(13)
                for leg in range(2)
                for _ in range(count)
            )
        )
        for name in ("FLAVOR", "HELICITY", "COLOR"):
            inputs[IN[f"UMAMI_IN_RANDOM_{name}"]] = (ct.c_double * count)(
                *(rng.random() for _ in range(count))
            )
    names = [
        "UMAMI_OUT_MATRIX_ELEMENT_RATIO",
        "UMAMI_OUT_FLAVOR_INDEX",
        "UMAMI_OUT_HELICITY_INDEX",
        "UMAMI_OUT_COLOR_INDEX",
    ]
    outputs = [(ct.c_double * count)()] + [(ct.c_int * count)() for _ in range(3)]
    status = library.umami_matrix_element(
        handle,
        count,
        count,
        0,
        len(inputs),
        (ct.c_int * len(inputs))(*inputs),
        (ct.c_void_p * len(inputs))(
            *(ct.cast(v, ct.c_void_p) for v in inputs.values())
        ),
        len(outputs),
        (ct.c_int * len(outputs))(*(OUT[name] for name in names)),
        (ct.c_void_p * len(outputs))(*(ct.cast(v, ct.c_void_p) for v in outputs)),
    )
    assert status == 0
    return [np.array(list(o)) for o in outputs]


def _parameter(library, handle, name):
    real, imaginary = ct.c_double(-1.0), ct.c_double(-1.0)
    assert (
        library.umami_get_parameter(handle, name, ct.byref(real), ct.byref(imaginary))
        == 0
    )
    return real.value


def _handle(library, output):
    handle = ct.c_void_p()
    assert library.umami_initialize(ct.byref(handle), os.fsencode(output)) == 0
    return handle


def _assert_close(off, on, lc, where):
    """Ratios FC/LC with LC within TOLERANCE * max_h LC (FC bitwise equal)."""
    for i, (r0, r1) in enumerate(zip(off, on, strict=True)):
        value, largest = lc[i]
        if value == 0.0:
            # structural LC zero: never drawn; the companion's LC is roundoff there
            assert r0 == 0.0 and math.isfinite(r1), (where, i, r0, r1)
            continue
        if r0 == 0.0:
            assert r1 == r0, (where, i, r0, r1)
            continue
        bound = 2 * TOLERANCE * abs(r0) * largest / value
        assert abs(r1 - r0) <= bound, (where, i, r0, r1, value, largest)


@pytest.mark.parametrize("kind", sorted(PROVIDERS))
def test_lc_from_fc_on_and_off_give_the_same_ratios(built, kind):
    paths, providers = built
    reference, target, lines, expected = PROVIDERS[kind]
    rng = random.Random(sorted(PROVIDERS).index(kind))
    for output, tables, library in providers[kind]:
        # MG7-like outputs: both artifacts describe the same physics
        assert tables.provider.lc_from_fc_certified
        kinds = {
            NativeRuntime(paths[target], process=p.key).companion_lc_kind()
            for p in tables.target_processes
        }
        assert (kinds != {0}) is expected, kinds
        points = [_rambo(tables.provider.particle_count, rng) for _ in range(2)]
        events = _events(tables, points)
        blocks = _reference_lc(paths[reference], tables, points)
        lc = _event_lc(tables, points, events, blocks)
        handle = _handle(library, output)
        try:
            assert _parameter(library, handle, b"lc_from_fc") == 1.0
            assert library.umami_set_parameter(handle, b"lc_from_fc", 0.0, 0.0) == 0
            off = _call(library, handle, tables, events)
            assert library.umami_set_parameter(handle, b"lc_from_fc", 1.0, 0.0) == 0
            on = _call(library, handle, tables, events)
            if not expected:
                # no companion LC: side 0 as before, bit for bit
                assert np.array_equal(off[0], on[0])
            _assert_close(off[0], on[0], lc, (kind, "unswitched"))
            assert np.count_nonzero(on[0]) > 0
            if lines is None:
                continue
            densities = np.random.default_rng(3).uniform(0.2, 2.0, size=(2, 13))
            densities[:, [0, 12]] = 0.0
            results = []
            for toggle in (0.0, 1.0):
                assert (
                    library.umami_set_parameter(handle, b"lc_from_fc", toggle, 0.0) == 0
                )
                results.append(
                    _call(
                        library,
                        handle,
                        tables,
                        events,
                        densities,
                        True,
                        random.Random(11),
                    )
                )
            off, on = results
            switched = off[1] >= 0
            assert np.any(switched) and not np.all(switched)
            # switched events: the same draws and ratios, bit for bit
            for column in range(4):
                assert np.array_equal(off[column][switched], on[column][switched])
            assert np.array_equal(on[1] >= 0, switched)
            kept = np.flatnonzero(~switched)
            _assert_close(
                off[0][kept], on[0][kept], [lc[i] for i in kept], (kind, "switch")
            )
        finally:
            assert library.umami_free(handle) == 0


def test_lc_from_fc_starts_off_with_the_environment(built, monkeypatch):
    _, providers = built
    output, _, library = providers["jets"][0]
    monkeypatch.setenv("UMAMI_REWEIGHT_LC_FROM_FC", "0")
    handle = _handle(library, output)
    try:
        assert _parameter(library, handle, b"lc_from_fc") == 0.0
        assert library.umami_set_parameter(handle, b"lc_from_fc", 2.0, 0.0) == 0
        assert _parameter(library, handle, b"lc_from_fc") == 1.0
    finally:
        assert library.umami_free(handle) == 0
