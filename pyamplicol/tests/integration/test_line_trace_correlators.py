# SPDX-License-Identifier: 0BSD
"""Colour-correlated Borns of processes with lines-and-traces colour.

A colour singlet exchanged between a gluon group and the rest (built-in
SM + HEFT: ``g g -> H* -> t t~``, ``g g > g g`` through Higgs exchanges) has
colour sectors made of open quark lines times closed gluon traces. The
correlated lane builds the compiled mode's amplitudes, so it serves the
classes the compiled mode serves: a closed trace beside one or more open
lines (``g g > u u~ d d~`` through ``g g > H > Z Z``), two or more traces
beside a line or without one (``g g > t t~ g g``), a trace of three gluons
(``t g > t g g``), and a singlet that joins two quark lines through a vertex
with gluons alone, closing a cycle of complete lines (``d~ d > t~ t g``,
``g g > t t~ u u~``). For every class:

* VALUES: the correlated Born equals the recurrence mode's value of the
  same request and MadGraph heft (fixtures), on two points, and every colour
  dipole ``<T_i.T_j>/<M|M>`` equals MadGraph's colour-flow amplitudes
  contracted with explicit SU(3) matrices in MadGraph's colour basis
  (``madgraph-heft-line-trace-dipoles.json``: no amplitude or colour algebra
  of pyAmpliCol involved);
* colour conservation, ``sum_j <T_i.T_j> = 0`` for every leg ``i`` (the
  ``j = i`` term being the Casimir ``C_i <M|M>``), at full colour;
* ``g g -> H -> t t~`` alone: the gluon pair and the quark pair are each a
  colour singlet, so ``<T_1.T_2> = -C_A``, ``<T_3.T_4> = -C_F`` and the mixed
  correlators vanish, in units of the Born;
* every stored matrix entry (the Born and each dipole, between any two
  sectors) equals an independent numerical SU(3) contraction of the two
  sector tensors built from explicit Gell-Mann matrices;
* at LC and NLC the correlated Born equals ordinary compiled and recurrence
  artifacts; spin correlations keep the Ward identity and completeness.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from pyamplicol import (
    ColorCorrelator,
    CorrelatorConfig,
    Generator,
    ModelSource,
    Runtime,
)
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

_NIGHTLY = pytest.mark.loop_nightly
_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/tree"
_CASIMIR = {3: 4.0 / 3.0, -3: 4.0 / 3.0, 8: 3.0}


def _points(process: str) -> list[list[list[float]]]:
    for name in (
        "madgraph-split-orders-heft-line-trace.json",
        "madgraph-split-orders-heft-line-trace-traces-only.json",
        "madgraph-split-orders-heft.json",
        "madgraph-split-orders-heft-lines-beside-trace.json",
        "madgraph-split-orders-heft-line-trace-two-traces.json",
        "madgraph-split-orders-heft-quark-lines.json",
        "madgraph-split-orders-heft-line-trace-two-lines.json",
    ):
        payload = json.loads((_FIXTURES / name).read_text(encoding="utf-8"))
        for entry in payload["processes"]:
            if entry["process"].split(" QCD=")[0] == process:
                return entry["points"][:2]
    raise LookupError(process)


def _config(
    orders: dict[str, int], accuracy: str = "full", mode: str = "compiled"
) -> RunConfig:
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
            validation=GenerationValidationConfig(
                enabled=False, post_build_validation=False
            ),
        ),
        evaluator=EvaluatorConfig(
            execution_mode=mode,
            optimization=EvaluatorOptimizationConfig(cores=1, horner_iterations=1),
            jit=JITConfig(optimization_level=0),
        ),
    )


# A trace beside two open lines, two traces beside a line, a three-gluon trace.
_TWO_LINES = ("g g > u u~ d d~", {"QCD": 0, "QED": 3, "HIG": 1})
_TWO_TRACES = ("g g > t t~ g g", {"QCD": 0, "QED": 2, "HIG": 2})
_THREE_GLUON_TRACE = ("t g > t g g", {"QCD": 1, "QED": 1, "HIG": 1})
# A singlet joining two quark lines: alone (HIG 1, one QCD and one QED
# vertex), with every other tree, and beside a closed trace.
_SINGLET_CYCLE = ("d~ d > t~ t g", {"QCD": 1, "QED": 1, "HIG": 1})
_SINGLET_CYCLE_ALL = ("d~ d > t~ t g", {"QCD": 99, "QED": 99, "HIG": 1})
_SINGLET_CYCLE_TRACE = ("g g > t t~ u u~", {"QCD": 2, "QED": 1, "HIG": 1})

_CASES = (
    pytest.param("g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}, id="higgs-only"),
    pytest.param("g g > t t~", {"QCD": 2, "QED": 1, "HIG": 1}, id="with-qcd"),
    pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, id="traces-only"),
    pytest.param(
        "g g > g g", {"QCD": 2, "QED": 0, "HIG": 2}, id="traces-qcd", marks=_NIGHTLY
    ),
    pytest.param(*_TWO_LINES, id="trace-beside-two-lines"),
    pytest.param(*_THREE_GLUON_TRACE, id="three-gluon-trace"),
    pytest.param(*_TWO_TRACES, id="two-traces-beside-a-line", marks=_NIGHTLY),
    pytest.param(*_SINGLET_CYCLE, id="singlet-between-lines"),
    pytest.param(*_SINGLET_CYCLE_ALL, id="singlet-between-lines-all-orders"),
    pytest.param(
        *_SINGLET_CYCLE_TRACE, id="singlet-between-lines-beside-a-trace", marks=_NIGHTLY
    ),
)


@pytest.fixture(scope="module")
def correlated(tmp_path_factory: pytest.TempPathFactory):
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    root = tmp_path_factory.mktemp("line-trace-correlators")
    cache: dict[str, Path] = {}

    def artifact(process: str, orders: dict[str, int]) -> Path:
        key = process + json.dumps(orders, sort_keys=True)
        if key not in cache:
            legs = len(process.replace(">", "").split())
            declarations = CorrelatorConfig(
                color_correlations=tuple(
                    ColorCorrelator.dipole(f"T{i}_{j}", i, j)
                    for i in range(1, legs + 1)
                    for j in range(i, legs + 1)
                )
            )
            path = root / f"a{len(cache)}"
            Generator(_config(orders)).generate(
                process,
                path,
                model=ModelSource.built_in_sm_heft(),
                correlators=declarations,
            )
            cache[key] = path
        return cache[key]

    return artifact


def _dipoles(runtime: Runtime, points, legs: int):
    born = [float(value.real) for value in runtime.evaluate_correlated(points)]
    values = {}
    for i in range(1, legs + 1):
        for j in range(i, legs + 1):
            row = runtime.evaluate_correlated(points, color_correlation=f"T{i}_{j}")
            values[(i, j)] = values[(j, i)] = [float(value.real) for value in row]
    return born, values


@pytest.mark.parametrize(("process", "orders"), _CASES)
def test_colour_is_conserved_on_every_leg(correlated, process: str, orders) -> None:
    path = correlated(process, orders)
    runtime = Runtime.load(path)
    points = _points(process)
    legs = len(points[0])
    born, values = _dipoles(runtime, points, legs)
    ordinary = [complex(value).real for value in runtime.evaluate(points)]
    representations = _representations(path)
    for point, total in enumerate(born):
        assert total == pytest.approx(ordinary[point], rel=1e-13, abs=0.0)
        for i in range(1, legs + 1):
            assert values[(i, i)][point] == pytest.approx(
                _CASIMIR[representations[i]] * total, rel=1e-13, abs=0.0
            )
            assert abs(sum(values[(i, j)][point] for j in range(1, legs + 1))) <= (
                1e-13 * total
            ), (point, i)


def test_the_higgs_exchange_alone_keeps_both_pairs_singlets(correlated) -> None:
    process, orders = "g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}
    runtime = Runtime.load(correlated(process, orders))
    points = _points(process)
    born, values = _dipoles(runtime, points, 4)
    for point, total in enumerate(born):
        assert values[(1, 2)][point] == pytest.approx(-3.0 * total, rel=1e-13, abs=0.0)
        assert values[(3, 4)][point] == pytest.approx(
            -4.0 / 3.0 * total, rel=1e-13, abs=0.0
        )
        for i, j in ((1, 3), (1, 4), (2, 3), (2, 4)):
            assert abs(values[(i, j)][point]) <= 1e-13 * total


@pytest.mark.parametrize(("process", "orders"), _CASES)
def test_every_matrix_entry_equals_an_explicit_su3_contraction(
    correlated, process: str, orders
) -> None:
    path = correlated(process, orders)
    payload = json.loads((path / "correlators.json").read_text(encoding="utf-8"))
    (record,) = payload["processes"].values()
    plan = _sector_plan(process, orders)
    representations = _representations(path)
    tensors = {
        sector_id: _sector_tensor(sector, representations)
        for sector_id, sector in plan.items()
    }
    # A singlet cycle lives in open-line sectors; every other case has a
    # closed trace beside its lines or traces alone.
    singlet_cycle = (process, orders) in (_SINGLET_CYCLE, _SINGLET_CYCLE_ALL)
    kinds = {sector.kind for sector in plan.values()}
    assert ("open-lines" in kinds) if singlet_cycle else ("lines-and-traces" in kinds)
    # The rebuilt plan is the artifact's: each coherent group's colour word is
    # its sector's flattened word.
    for group in record["coherent_groups"]:
        sector = plan[int(group["color_sector_id"])]
        word = (
            [
                *sector.word_labels,
                *(label for trace in sector.closed_traces for label in trace),
            ]
            if sector.kind == "lines-and-traces"
            else list(sector.word_labels or sector.trace_labels)
        )
        assert [int(label) for label in group["color_word"]] == word
    for matrix in record["matrices"]:
        stored = {
            (entry["left_sector_id"], entry["right_sector_id"]): _exact(entry["weight"])
            for entry in matrix["entries"]
        }
        legs = _dipole_legs(matrix)
        for left, right in itertools.product(matrix["sector_ids"], repeat=2):
            ket = tensors[right]
            if legs is not None:
                ket = _insert(ket, legs[1], representations)
                ket = _insert(ket, legs[0], representations, conjugate_order=True)
                expected = complex(np.vdot(tensors[left], ket))
            else:
                expected = complex(np.vdot(tensors[left], ket))
            actual = stored.get((left, right), 0.0)
            assert abs(actual - expected) <= 1e-10 * (1 + abs(expected)), (
                matrix["id"],
                left,
                right,
            )


# --- independent SU(3) numerics -------------------------------------------


def _gell_mann() -> np.ndarray:
    lam = np.zeros((8, 3, 3), dtype=complex)
    lam[0][0, 1] = lam[0][1, 0] = 1
    lam[1][0, 1], lam[1][1, 0] = -1j, 1j
    lam[2][0, 0], lam[2][1, 1] = 1, -1
    lam[3][0, 2] = lam[3][2, 0] = 1
    lam[4][0, 2], lam[4][2, 0] = -1j, 1j
    lam[5][1, 2] = lam[5][2, 1] = 1
    lam[6][1, 2], lam[6][2, 1] = -1j, 1j
    lam[7] = np.diag([1, 1, -2]) / math.sqrt(3)
    return lam


_T = _gell_mann() / 2.0  # physical charges, tr(t^a t^b) = delta/2
_TAU = _T * math.sqrt(2.0)  # sector tensors, tr(tau^a tau^b) = delta
_F = np.array(
    [
        [
            [
                (-2j * np.trace((_T[a] @ _T[b] - _T[b] @ _T[a]) @ _T[c])).real
                for c in range(8)
            ]
            for b in range(8)
        ]
        for a in range(8)
    ]
)
_ADJOINT = -1j * _F  # (F^a)_{bc} = -i f^{abc}


def _representations(path: Path) -> dict[int, int]:
    manifest = json.loads((path / "correlators.json").read_text(encoding="utf-8"))
    (record,) = manifest["processes"].values()
    legs = record["matrices"][0]["output_legs"]
    return {
        int(leg["label"]): int(leg["representation"])
        for leg in legs
        if int(leg["label"]) > 0
    }


def _sector_plan(process: str, orders: dict[str, int]):
    """The full-colour plan the correlated lane builds (the closed-trace
    groupings of the request, trace basis, no reflection folding)."""

    from pyamplicol.api.models import _compiled_model_payload
    from pyamplicol.color.plan import build_color_plan
    from pyamplicol.generation.singlet_exchange import closed_trace_groupings
    from pyamplicol.models import CompiledUFOModel
    from pyamplicol.processes.model import build_model_process_ir

    private = _compiled_model_payload(ModelSource.built_in_sm_heft().compile())
    ir = build_model_process_ir(process, private.ir, color_accuracy="full")
    groupings = closed_trace_groupings(
        ir, model=CompiledUFOModel(private), max_coupling_orders=orders
    )
    plan = build_color_plan(
        ir,
        basis="trace",
        color_accuracy="full",
        fold_trace_reflections=False,
        line_trace_partitions=groupings,
    )
    return {int(sector.id): sector for sector in plan.sectors}


def _sector_tensor(sector, representations: dict[int, int]) -> np.ndarray:
    """The literal tensor of a sector over the external colour indices (legs
    in label order; 3 values for a quark or antiquark, 8 for a gluon) times
    the endpoint-pairing phase of the generated basis."""

    labels = sorted(representations)
    position = {label: index for index, label in enumerate(labels)}
    shape = tuple(8 if representations[label] == 8 else 3 for label in labels)
    tensor = np.zeros(shape, dtype=complex)
    lines = [
        (line.fundamental_label, list(line.adjoint_labels), line.antifundamental_label)
        for line in sector.open_color_lines
    ]
    traces = [list(trace) for trace in sector.closed_traces]
    if sector.kind == "single-trace":
        traces = [list(sector.trace_labels)]
    for index in itertools.product(*(range(size) for size in shape)):
        value = 1.0 + 0j
        for quark, adjoints, antiquark in lines:
            product = np.eye(3, dtype=complex)
            for adjoint in adjoints:
                product = product @ _TAU[index[position[adjoint]]]
            value *= product[index[position[quark]], index[position[antiquark]]]
        for trace in traces:
            product = np.eye(3, dtype=complex)
            for adjoint in trace:
                product = product @ _TAU[index[position[adjoint]]]
            value *= np.trace(product)
        tensor[index] = value
    pairing = [antiquark for _quark, _adjoints, antiquark in sorted(lines)]
    inversions = sum(
        first > second
        for offset, first in enumerate(pairing)
        for second in pairing[offset + 1 :]
    )
    return -tensor if inversions % 2 else tensor


def _charge(label: int, representations: dict[int, int], a: int) -> np.ndarray:
    representation = representations[label]
    if representation == 3:
        return _T[a]
    if representation == -3:
        return -_T[a].T
    return _ADJOINT[a]


def _insert(tensor, label, representations, *, conjugate_order=False):
    """Apply the physical charge T_label^a on the tensor's leg; the first
    insertion keeps a free adjoint index (last axis), the second contracts it."""

    labels = sorted(representations)
    axis = labels.index(label)
    if not conjugate_order:
        out = np.stack(
            [
                np.moveaxis(
                    np.tensordot(
                        _charge(label, representations, a), tensor, axes=([1], [axis])
                    ),
                    0,
                    axis,
                )
                for a in range(8)
            ],
            axis=-1,
        )
        return out
    total = np.zeros(tensor.shape[:-1], dtype=complex)
    for a in range(8):
        total += np.moveaxis(
            np.tensordot(
                _charge(label, representations, a), tensor[..., a], axes=([1], [axis])
            ),
            0,
            axis,
        )
    return total


def _dipole_legs(matrix) -> tuple[int, int] | None:
    if not matrix["order"]:
        return None
    (bra,) = matrix["bra"]
    (ket,) = matrix["ket"]
    return int(bra["emitter"]), int(ket["emitter"])


def _exact(weight) -> complex:
    real = Fraction(int(weight["real"][0]), int(weight["real"][1]))
    imag = Fraction(int(weight["imag"][0]), int(weight["imag"][1]))
    return complex(float(real), float(imag))


@pytest.mark.parametrize("accuracy", ["lc", "nlc"])
@pytest.mark.parametrize(
    ("process", "orders"),
    [
        pytest.param("g g > t t~", {"QCD": 2, "QED": 1, "HIG": 1}, id="line-trace"),
        pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, id="traces-only"),
        pytest.param(*_TWO_LINES, id="trace-beside-two-lines"),
        pytest.param(*_THREE_GLUON_TRACE, id="three-gluon-trace"),
        pytest.param(*_TWO_TRACES, id="two-traces-beside-a-line", marks=_NIGHTLY),
        pytest.param(*_SINGLET_CYCLE, id="singlet-between-lines"),
        pytest.param(*_SINGLET_CYCLE_ALL, id="singlet-between-lines-all-orders"),
        pytest.param(
            *_SINGLET_CYCLE_TRACE,
            id="singlet-between-lines-beside-a-trace",
            marks=_NIGHTLY,
        ),
    ],
)
def test_the_correlated_born_inherits_the_colour_accuracy(
    tmp_path: Path, process: str, orders, accuracy: str
) -> None:
    """At LC and NLC the correlated Born, and the correlated artifact's
    ordinary value, equal ordinary artifacts generated independently at that
    accuracy in the compiled and recurrence modes."""

    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    points = _points(process)
    model = ModelSource.built_in_sm_heft()
    config = _config(orders, accuracy)
    correlated_path = tmp_path / "correlated"
    Generator(config).generate(
        process,
        correlated_path,
        model=model,
        correlators=CorrelatorConfig(
            color_correlations=(ColorCorrelator.dipole("T11", 1, 1),)
        ),
    )
    correlated_runtime = Runtime.load(correlated_path)
    correlated = [
        float(value.real) for value in correlated_runtime.evaluate_correlated(points)
    ]
    own = [complex(value).real for value in correlated_runtime.evaluate(points)]
    for mode in ("compiled", "recurrence"):
        ordinary_path = tmp_path / mode
        Generator(_config(orders, accuracy, mode)).generate(
            process, ordinary_path, model=model
        )
        ordinary = [
            complex(value).real
            for value in Runtime.load(ordinary_path).evaluate(points)
        ]
        for value, value_own, target in zip(correlated, own, ordinary, strict=True):
            assert value == pytest.approx(target, rel=1e-12, abs=0.0), mode
            assert value_own == pytest.approx(target, rel=1e-12, abs=0.0), mode


@pytest.mark.parametrize(
    ("process", "orders"),
    [
        pytest.param("g g > t t~", {"QCD": 2, "QED": 1, "HIG": 1}, id="line-trace"),
        pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, id="traces-only"),
    ],
)
def test_spin_correlations_keep_ward_identity_and_completeness(
    tmp_path: Path, process: str, orders
) -> None:
    """The spin-correlated Born of the incoming gluon 1 (along the beam):
    its own momentum as the vector gives zero (Ward identity), also with a
    colour connection, and the two transverse vectors sum to the Born (top
    width set to zero, which the Ward identity needs)."""

    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    path = tmp_path / "artifact"
    Generator(_config(orders)).generate(
        process,
        path,
        model=ModelSource.built_in_sm_heft(),
        correlators=CorrelatorConfig(
            color_correlations=(ColorCorrelator.dipole("T1_2", 1, 2),),
            spin_correlations=((1,),),
        ),
    )
    runtime = Runtime.load(path)
    # A width in a t-channel top propagator breaks the Ward identity at
    # O(width/mass) already in pure QCD; the gauge checks use WT = 0.
    runtime.set_model_parameters({"WT": 0.0})
    (point,) = _points(process)[:1]
    assert point[0][1] == point[0][2] == 0.0
    born = float(runtime.evaluate_correlated((point,))[0].real)
    runtime.set_spin_correlation_vectors({1: point[0]})
    for identifier in ("born", "T1_2"):
        ward = runtime.evaluate_correlated((point,), color_correlation=identifier)[0]
        assert abs(complex(ward)) <= 1e-12 * born * point[0][0] ** 2
    total = 0.0
    for vector in ((0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)):
        runtime.set_spin_correlation_vectors({1: vector})
        total += float(runtime.evaluate_correlated((point,))[0].real)
    assert total == pytest.approx(born, rel=1e-12, abs=0.0)


_SERVED = (
    pytest.param("g g > t t~", {"QCD": 0, "QED": 1, "HIG": 1}, "line-trace"),
    pytest.param("g g > t t~", {"QCD": 2, "QED": 1, "HIG": 1}, "line-trace"),
    pytest.param("t g > t g", {"QCD": 2, "QED": 1, "HIG": 1}, "line-trace"),
    pytest.param("u u~ > z g g", {"QCD": 2, "QED": 2, "HIG": 1}, "line-trace"),
    pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, "line-trace-traces-only"),
    pytest.param("g g > g g", {"QCD": 2, "QED": 0, "HIG": 2}, "line-trace-traces-only"),
    pytest.param(*_TWO_LINES, "lines-beside-trace"),
    pytest.param(*_TWO_TRACES, "line-trace-two-traces"),
    pytest.param(*_SINGLET_CYCLE_ALL, "quark-lines"),
    pytest.param(*_SINGLET_CYCLE_TRACE, "line-trace-two-lines"),
)


@pytest.mark.parametrize(("process", "orders", "fixture"), _SERVED)
def test_the_correlated_born_equals_recurrence_and_madgraph(
    tmp_path: Path, process: str, orders, fixture: str
) -> None:
    if importlib.util.find_spec("pyamplicol._rusticol") is None:
        pytest.skip("the Rusticol extension has not been built")
    payload = json.loads(
        (_FIXTURES / f"madgraph-split-orders-heft-{fixture}.json").read_text(
            encoding="utf-8"
        )
    )
    limits = " ".join(f"{name}={power}" for name, power in orders.items())
    (reference,) = [
        entry
        for entry in payload["processes"]
        if entry["process"]
        in (process, f"{process} {limits}", f"{process} {limits} HIW=0")
    ]
    points = reference["points"][:2]
    columns = [
        index
        for index, order in enumerate(reference["squared_orders"])
        if all(order.get(name, 0) <= 2 * limit for name, limit in orders.items())
    ]
    madgraph = [
        math.fsum(row[index] for index in columns) for row in reference["partials"][:2]
    ]
    correlated_path = tmp_path / "correlated"
    Generator(_config(orders)).generate(
        process,
        correlated_path,
        model=ModelSource.built_in_sm_heft(),
        correlators=CorrelatorConfig(
            color_correlations=(ColorCorrelator.dipole("T1_1", 1, 1),)
        ),
    )
    recurrence_path = tmp_path / "recurrence"
    Generator(_config(orders, "full", "recurrence")).generate(
        process, recurrence_path, model=ModelSource.built_in_sm_heft()
    )
    correlated = [
        float(value.real)
        for value in Runtime.load(correlated_path).evaluate_correlated(points)
    ]
    recurrence = [
        complex(value).real for value in Runtime.load(recurrence_path).evaluate(points)
    ]
    for point in range(2):
        assert correlated[point] == pytest.approx(recurrence[point], rel=1e-12, abs=0.0)
        assert correlated[point] == pytest.approx(madgraph[point], rel=1e-11, abs=0.0)


@pytest.mark.parametrize(
    ("process", "orders"),
    [
        pytest.param("g g > t t~", {"QCD": 2, "QED": 1, "HIG": 1}, id="line-trace"),
        pytest.param("g g > g g", {"QCD": 0, "QED": 0, "HIG": 2}, id="traces-only"),
        pytest.param(*_TWO_LINES, id="trace-beside-two-lines"),
        pytest.param(*_TWO_TRACES, id="two-traces-beside-a-line"),
        pytest.param(*_THREE_GLUON_TRACE, id="three-gluon-trace"),
        pytest.param(*_SINGLET_CYCLE, id="singlet-between-lines"),
        pytest.param(*_SINGLET_CYCLE_ALL, id="singlet-between-lines-all-orders"),
        pytest.param(*_SINGLET_CYCLE_TRACE, id="singlet-between-lines-beside-a-trace"),
    ],
)
def test_the_dipoles_equal_madgraph_colour_flow_amplitudes(
    correlated, process: str, orders
) -> None:
    payload = json.loads(
        (_FIXTURES / "madgraph-heft-line-trace-dipoles.json").read_text(
            encoding="utf-8"
        )
    )
    (reference,) = [
        entry
        for entry in payload["processes"]
        if entry["process"] == process and entry["orders"] == orders
    ]
    runtime = Runtime.load(correlated(process, orders))
    points = reference["points"]
    born, values = _dipoles(runtime, points, len(points[0]))
    for point, ratios in enumerate(reference["ratios"]):
        assert born[point] == pytest.approx(
            reference["born"][point], rel=1e-11, abs=0.0
        )
        for key, expected in ratios.items():
            i, j = (int(label) for label in key.split(","))
            actual = values[(i, j)][point] / born[point]
            # A ratio MadGraph gives below 1e-12 is a colour zero (its noise),
            # held to that absolute tolerance in units of the Born; every other
            # ratio, and its unnormalised dipole, relative only.
            if abs(expected) < 1e-12:
                assert abs(actual) <= 1e-12, key
                continue
            assert actual == pytest.approx(expected, rel=1e-11, abs=0.0), key
            assert values[(i, j)][point] == pytest.approx(
                expected * reference["born"][point], rel=1e-11, abs=0.0
            ), key
