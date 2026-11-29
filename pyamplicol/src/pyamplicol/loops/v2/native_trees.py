# SPDX-License-Identifier: 0BSD
"""Native per-point inputs of the v2 executor (WP3.1 I3/I4).

The slice forms every point's block rows and Born amplitudes in Python
(``assemble._PointEvaluation``: ``TreeRows`` replays the tree program in
Decimal, the Born root closure runs per helicity row). This module exports
the same program for the native executor (``rusticol-core``
``loop_v2::trees``), which then forms them without Python per point:

* **trees**: the slice's blocks DAG as an interaction program over the
  runtime schema of ``assemble.TreeRows`` (``_interaction_program``): per
  stage, each interaction's exact colour weight times its vertex kernel on
  its input rows, summed per current, then each output slot copied or
  propagated. Kernels are the model's own component expressions, one per
  vertex and propagator shape, saved as exact Symbolica evaluators (any
  carrier; a few per process). With the runtime schema's sources, momentum
  slots and model-parameter layout. A plan block row is the Wick-signed
  state slice of its tree current. (The I2 decision, PLAN §10 item 18: this
  lane replaced the per-stage evaluators of the first native lane, which
  grew with the number of currents' outputs: about 200 GB at 8 legs.)
* **Born**: every root-closure term (``assemble._born_terms``: an ordinary
  vertex holding leg 1 closed on 2-3 blocks) as a plan kernel on its blocks'
  rows and momenta, with its sign, its coupling per N_c grade and the exact
  colour weights of its literal tensors, accumulated per Born helicity row
  into the components A0[b, Born order, grade]; with ``born_squared`` the
  Born metric per pair of components gives |A0|^2 per squared order.
* **counterterms and external fields** (``_counterterm_program``): the
  counterterm closure's terms like the Born's, into ket vectors per
  (component, epsilon power, loop orders), and the field insertions, each
  interfered with the Born per sector (``loop_v2::interference``).

* **carriers**: every kernel and the parameter program also come as a
  binary64 SymJIT plane application (storage-v4 IR: the kernels at -O2, the
  default ``jit_optimization_level``, or level 0 where -O2 fails the plane
  check; the parameter program at level 0; ``_plane_applications``),
  compiled from the saved state's own binary64 evaluator (cut arguments
  canonicalised, control flow flattened) and checked against it natively
  (``compile_v2_plane``); the native lane runs them in binary64, recompiled
  for the loading CPU, and touches no Symbolica state, so binary64 needs no
  licence (DESIGN §3.7); DoubleFloat and arbitrary precision run the exact
  states.

* **parameters**: one saved exact evaluator from the external model
  parameters to every parameter-dependent value of the native lane
  (``_parameter_program``): the tree program's derived model parameters (the
  model's own definitions), the Born, counterterm and field couplings per
  N_c grade (the slice's scalar plan, ``LoopSlice._scalar_plan``; the
  counterterm couplings per point, they read the scale) and the plan's
  kernel constants
  (``reference_executor.KernelConstants`` keys, with their mass flips),
  plus the exact mass parameters of the external spinors and the loop
  propagators. The plan's kernel constants carry the Born kernels' model
  factors.

Per batch only momenta, scales (mu_R^2 per point) and the external parameter
values cross (``batch_parameters``); the executor binds everything else
natively, the scale parameter from each point's mu_R^2.

The Born metric is per pair of Born components and squared Born order, each
weight exact (at leading and next-to-leading colour keeping the N_c powers the
projection keeps, ``_component_metric``). The exact carrier has no native
trees (wavefunctions are irrational); the slice's Python inputs remain its
path.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from types import SimpleNamespace
from typing import Any, BinaryIO, cast

from pyamplicol.color.contraction_types import NC
from pyamplicol.evaluators.symbolica_helpers import saved_evaluator

from .families import Orders, add_orders

TREE_SCHEMA = 4


@dataclass(frozen=True)
class NativeExportRefusal:
    """A feature the native export of a process does not cover
    (``NativeExportUnsupported.feature``): the generation refuses the
    process naming it (``artifact._not_storable``), since a stored plan v4
    process evaluates from its native programs and never regenerates at load
    (REQUIREMENTS_ADDENDUM G; there is no plan-only downgrade). ``owner``
    covers it with ``follow_up``. Any other exception of the export
    propagates (fail closed)."""

    key: str
    feature: str
    owner: str
    follow_up: str


_EXPORT_OWNER = "WP3.1 generation-scale (native_trees)"

NATIVE_EXPORT_REFUSALS = (
    NativeExportRefusal(
        "mass-parameter",
        "a mass that is neither an external nor a derived model parameter",
        _EXPORT_OWNER,
        "none: a UFO mass is a model parameter (derived masses are parameter "
        "program outputs, bound exactly)",
    ),
    NativeExportRefusal(
        "parameter-read",
        "a scalar plan, kernel constant, counterterm program, Weyl-line factor "
        "or derived mass reading a parameter the tree program has not",
        _EXPORT_OWNER,
        "the parameter in the tree program's inputs with the first request "
        "that reads one",
    ),
    NativeExportRefusal(
        "parameter-kind",
        "a tree or counterterm-program model parameter of another kind than an "
        "external or derived parameter or a coupling",
        _EXPORT_OWNER,
        "the kind's parameter-program output with the first model that has one",
    ),
    NativeExportRefusal(
        "whole-rule-block",
        "a whole-rule counterterm term on a non-vector block",
        _EXPORT_OWNER,
        "its polynomial in the block rows with the first model whose whole "
        "rules close on spinor or scalar blocks",
    ),
    NativeExportRefusal(
        "whole-rule-root",
        "a scaled or pole whole-rule counterterm root term",
        _EXPORT_OWNER,
        "a scaled or pole whole-rule slot with the first model that has one",
    ),
    NativeExportRefusal(
        "observable-columns",
        "stored observable columns of a process without native counterterm components",
        "WP3.1 generation-scale (native_observables)",
        "none while every native tree program forms its counterterm components",
    ),
    NativeExportRefusal(
        "plane-mismatch",
        "a tree-program kernel or parameter-program output whose binary64 "
        "SymJIT plane application disagrees with its exact evaluator at the "
        "plane check's rows, each also run as a SIMD block of its own, at "
        "the requested optimisation level and again at level 0 (complex rows "
        "off the real axis: a translation error; the parameter program's "
        "request values: a cut side or a predicate's branch the plane takes "
        "differently there; a signed zero no longer does, the plane "
        "canonicalises a cut argument's zero imaginary part), or that reads a "
        "branch-cut or discontinuous function of its inputs in a program "
        "without a real point to certify it at. A disagreement of the "
        "optimised SIMD code alone (SymJIT 2.27's complex products into "
        "aliased registers, CM05; M-SM MS-MASTERS) takes the level-0 plane "
        "instead and is not refused",
        "WP3.2 EWI-N (ew-native)",
        "a predicate branch or a rounding-level imaginary part the plane takes "
        "differently at the request's values: the exact evaluator's branch in "
        "the translation, with the first model that needs it; a SymJIT defect "
        "found by the check: an upstream fix (upstream/symjit-simd-complex-"
        "times-alias, upstream/symjit-cse-across-branches) and its release "
        "pinned",
    ),
)
_EXPORT_REFUSAL_KEYS = frozenset(refusal.key for refusal in NATIVE_EXPORT_REFUSALS)


class NativeExportUnsupported(NotImplementedError):
    """A listed feature the native export does not cover
    (``NATIVE_EXPORT_REFUSALS``); ``feature`` is its key."""

    def __init__(self, feature: str, message: str) -> None:
        if feature not in _EXPORT_REFUSAL_KEYS:
            raise ValueError(f"unknown native export refusal {feature!r}")
        super().__init__(f"{feature}: {message}")
        self.feature = feature


# Prune the exported tree program to what its outputs read
# (``prune_program``); False exports the unpruned program (the oracle of
# the pruning's bitwise equality, ``tests/unit/test_loop_v2_native_trees.py``).
PRUNE = True

# M-FINAL MF-8G-1 (rule 1 of the Rust migration: one flag, dispatched in the
# stage): the binary tree program (``NativeTrees.binary``; rusticol-core
# ``loop_v2::trees::binary``). Its large arrays are binary sections, never
# Python lists or one JSON text: the counterterm program's steps come from
# its native DAG as columns (``V2Program.step_section``) and are pruned
# natively (``tree_steps_prune``), the counterterm overlap cells are formed
# natively as a table (``_cell_section``, ``NativeCellTable.section``), and
# the trees' steps move to a section after their pruning. The process stores
# the container (``tree-program.bin``) and its executors read it; Python
# reads only its head at load. False: the JSON program, the oracle
# (``tests/unit/test_loop_v2_tree_binary.py``: equal after decoding, values
# bitwise equal).
NATIVE_SECTIONS = True

# The container's parts (``loop_v2::trees::binary``): the top-level keys
# stored as JSON sections of their own (the rest is the head), and the
# binary sections replacing one array of a JSON part.
SECTION_KEYS = (
    "interactions",
    "block_rows",
    "block_row_terms",
    "born",
    "counterterms",
    "counterterm_trees",
    "layouts",
    "weights",
)
# Every key of a tree program, in ``export_trees``'s order.
_PROGRAM_KEYS = (
    "schema",
    "legs",
    "initial",
    "state_size",
    "model_offset",
    "model_count",
    "momentum_slots",
    "source_fill",
    "interactions",
    "block_rows",
    "block_row_terms",
    "born",
    "parameters",
    "counterterms",
    "counterterm_trees",
    "layouts",
    "weights",
)
TREE_STEPS = "interactions.steps"
COUNTERTERM_STEPS = "counterterm_trees.interactions.steps"
CELLS = "counterterms.cells"
BORN_TERMS = "born.terms"
COUNTERTERM_TERMS = "counterterms.terms"


def _native() -> Any:
    """The staged loop core, verified once per process
    (``native_lowering._native``; each ``load_loop_native`` re-verifies the
    native build, 0.2-0.4 s)."""

    from .native_lowering import _native as loop_core

    return loop_core()


@dataclass(frozen=True, eq=False)
class StoredMember:
    """A zlib member of a stored process's ``loop-runtime.pacbin`` that a
    loaded process reads on demand (M-FINAL MF-8G-2 item 2): its plan, its
    companion plan and its binary tree programs
    (``artifact.load_native_process``). The loaded process holds the
    container's read-only handle (``handle``: opened once at load, its
    payload digests verified through it, kept for the process's lifetime),
    the member's place in it and its payload digest. Every read goes through
    that handle, never the path, and checks the digest (``payload``): moving,
    renaming, deleting or replacing the artifact after the load changes no
    result (the handle keeps the loaded file); a file rewritten in place is
    refused. Where no positional read is available (``os.pread``), ``data``
    holds the payload read at load instead. The native executor inflates the
    payload itself (``native()``, rusticol-core
    ``loop_artifact::inflate_loop_v2_member``); Python inflates it only where
    a caller needs the bytes (``bytes()``, ``text()``) and a tree program's
    head (``section``, which inflates no further than that section)."""

    member: str
    sha256: str
    handle: BinaryIO | None = field(default=None, repr=False)
    offset: int = 0
    length: int = 0
    data: bytes | None = field(default=None, repr=False)

    def payload(self) -> bytes:
        """The member's zlib payload, read through the handle (digest
        checked), or the one read at load."""

        if self.data is not None:
            return self.data
        if self.handle is None:
            raise ValueError(f"stored member {self.member!r} has no source")
        import os

        fileno = self.handle.fileno()
        parts = []
        done = 0
        while done < self.length:
            # One positional read per call returns at most ~2 GiB.
            size = min(self.length - done, 1 << 30)
            chunk = os.pread(fileno, size, self.offset + done)
            if not chunk:
                break
            parts.append(chunk)
            done += len(chunk)
        data = parts[0] if len(parts) == 1 else b"".join(parts)
        if len(data) != self.length or hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError(
                f"stored member {self.member!r} changed since the process was "
                "loaded (its file was rewritten in place); load it again"
            )
        return data

    def native(self) -> tuple[str, bytes]:
        """The executor's argument for the member (``V2Executor``)."""

        return (self.member, self.payload())

    def bytes(self) -> bytes:
        """The inflated member."""

        import zlib

        return zlib.decompress(self.payload())

    def text(self) -> str:
        """The plan JSON of a stored plan member (decoded from a binary plan
        member, ``native_lowering.member_json``)."""

        from .native_lowering import member_json

        return member_json(self.bytes())

    def section(self, name: str) -> bytes | None:
        """Section ``name`` of a stored binary tree program, inflating no
        further than it (None: absent)."""

        found = _native().stored_tree_program_section(
            self.member, self.payload(), name
        )
        return None if found is None else bytes(found)


# A program as the native executor reads it: a plan JSON (text), a binary plan
# member or binary tree program (bytes), or a loaded process's stored member
# of either (``StoredMember``).
Program = str | bytes | bytearray | memoryview | StoredMember


def executor_program(program: Program) -> str | bytes | tuple[str, bytes]:
    """``program`` as ``V2Executor`` reads it (``plan`` and the program of
    ``trees``): text and bytes as they are, a stored member as its compressed
    payload (``StoredMember.native``)."""

    if isinstance(program, StoredMember):
        return program.native()
    if isinstance(program, str | bytes):
        return program
    if isinstance(program, bytearray | memoryview):
        return bytes(program)
    raise TypeError(f"not a stored program: {type(program).__name__}")


def program_bytes(program: Program) -> bytes:
    """The bytes of ``program``: a JSON's text encoded, a binary member's
    bytes, a stored member inflated."""

    if isinstance(program, StoredMember):
        return program.bytes()
    if isinstance(program, str):
        return program.encode()
    if isinstance(program, bytes | bytearray | memoryview):
        return bytes(program)
    raise TypeError(f"not a stored program: {type(program).__name__}")


def _dumps(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()


def _with_key(record: Mapping[str, Any], key: str, value: Any, after: str) -> dict:
    """``record`` with ``key`` set to ``value`` right after ``after`` (the
    oracle's key order)."""

    out: dict[str, Any] = {}
    for name, item in record.items():
        if name == key:
            continue
        out[name] = item
        if name == after:
            out[key] = value
    if key not in out:
        out[key] = value
    return out


def decoded_program(
    program: Mapping[str, Any], sections: Mapping[str, bytes]
) -> dict[str, Any]:
    """The JSON program (the oracle's form) of a program whose arrays
    ``sections`` holds (``NativeTrees.sections``): the steps decoded from
    their columns, the overlap cells listed from their table (b-major over
    the basis's own tensors, then over the other ket tensors)."""

    native = _native()
    out = dict(program)
    if TREE_STEPS in sections:
        steps = json.loads(native.tree_steps_json(sections[TREE_STEPS]))
        out["interactions"] = _with_key(
            out["interactions"], "steps", steps, "propagators"
        )
    if COUNTERTERM_STEPS in sections:
        ct = dict(out["counterterm_trees"])
        steps = json.loads(native.tree_steps_json(sections[COUNTERTERM_STEPS]))
        ct["interactions"] = _with_key(ct["interactions"], "steps", steps, "propagators")
        out["counterterm_trees"] = ct
    if CELLS in sections:
        cells = [list(cell) for cell in native.tree_cells_list(sections[CELLS])]
        out["counterterms"] = _with_key(out["counterterms"], "cells", cells, "tensors")
    if BORN_TERMS in sections:
        terms = json.loads(native.tree_terms_json(sections[BORN_TERMS]))
        out["born"] = _with_key(out["born"], "terms", terms, "couplings")
    if COUNTERTERM_TERMS in sections:
        terms = json.loads(native.tree_terms_json(sections[COUNTERTERM_TERMS]))
        out["counterterms"] = _with_key(out["counterterms"], "terms", terms, "born")
    return out


@dataclass(frozen=True)
class NativeTrees:
    """A tree program for ``V2Executor(trees=...)`` and its batch layout."""

    program: dict[str, Any]
    # The interaction program's saved kernel evaluators (vertex kernels, then
    # propagator kernels).
    kernels: tuple[bytes, ...]
    couplings: tuple[tuple[str, int], ...]
    born_orders: tuple[Orders, ...]
    squared_orders: tuple[Orders, ...]
    masses: tuple[tuple[int, str], ...]
    # Every Born component (basis element, Born order, N_c grade), in the
    # order of the executor's ``amplitudes`` per Born row.
    components: tuple[tuple[int, Orders, int], ...] = ()
    # The parameter program's saved exact evaluator.
    parameters: bytes = b""
    # (component, sector, epsilon power) of each native counterterm and
    # external-field output (``_counterterm_program``); empty without them.
    counterterm_outputs: tuple[tuple[str, Orders, int], ...] = ()
    # The binary64 SymJIT plane application of each saved evaluator: the
    # kernels, then the parameter program (``_plane_applications``).
    planes: tuple[bytes, ...] = ()
    # The literal colour tensors of the counterterm closure's ket tensors
    # (generation only, not stored: ``native_observables`` forms the stored
    # columns' overlaps from them).
    ket_tensors: tuple[Any, ...] = ()
    # The binary sections (name, payload) of the arrays ``program`` omits
    # (``NATIVE_SECTIONS``: ``TREE_STEPS``, ``COUNTERTERM_STEPS``,
    # ``CELLS``); empty for a JSON program.
    sections: tuple[tuple[str, bytes], ...] = ()
    # A loaded binary tree program's container; ``program`` then holds its
    # head only (the parts Python reads: parameters, sources, layout). A
    # process loaded by ``artifact.load_native_process`` holds the
    # container's compressed member (``StoredMember``) instead, which its
    # executors inflate natively (M-FINAL MF-8G-2 item 2).
    container: bytes | StoredMember | None = None
    # (component, epsilon power, loop orders) of each counterterm ket vector
    # (``_Counterterms.vectors``; generation only): with ``ket_tensors`` and
    # the program's ket layout a loop-induced point's native kets project
    # onto its amplitude basis (``induced.native_kets``).
    ket_vectors: tuple[tuple[str, int, Orders], ...] = ()

    @property
    def is_binary(self) -> bool:
        """Whether the program is a binary tree program (``binary``)."""

        return self.container is not None or bool(self.sections)

    def binary(self) -> bytes:
        """The binary tree program (``loop_v2::trees::binary``): the head,
        one JSON section per moved key, then the binary sections."""

        if isinstance(self.container, StoredMember):
            return self.container.bytes()
        if self.container is not None:
            return self.container
        program = self.program
        parts = [
            ("head", 0, _dumps({k: v for k, v in program.items() if k not in SECTION_KEYS}))
        ]
        parts += [(key, 0, _dumps(program[key])) for key in SECTION_KEYS if key in program]
        parts += [(name, 1, bytes(payload)) for name, payload in self.sections]
        return bytes(_native().tree_program_container(parts))

    def full_program(self) -> dict[str, Any]:
        """The program in the oracle's JSON form (decoded where binary)."""

        if not self.is_binary:
            return self.program
        if self.container is None:
            return decoded_program(self.program, dict(self.sections))
        native = _native()
        container = self.binary()
        index = native.tree_program_index(container)
        program = json.loads(native.tree_program_section(container, "head"))
        sections = {}
        for name, encoding in index:
            if name == "head":
                continue
            payload = bytes(native.tree_program_section(container, name))
            if encoding == 0:
                program[name] = json.loads(payload)
            else:
                sections[name] = payload
        program = {key: program[key] for key in _PROGRAM_KEYS if key in program}
        return decoded_program(program, sections)

    def json(self) -> str:
        return json.dumps(self.full_program(), separators=(",", ":"))

    def executor_argument(
        self,
    ) -> tuple[str | bytes | tuple[str, bytes], list[bytes], list[bytes] | None]:
        if self.planes and len(self.planes) != len(self.kernels) + 1:
            raise ValueError("a plane application per saved evaluator")
        if isinstance(self.container, StoredMember):
            program: str | bytes | tuple[str, bytes] = self.container.native()
        elif self.is_binary:
            program = self.binary()
        else:
            program = self.json()
        return (
            program,
            [*self.kernels, self.parameters],
            list(self.planes) if self.planes else None,
        )

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(self.program["parameters"]["names"])


# The SymJIT optimisation level of the tree kernels' plane applications: -O2,
# the default ``jit_optimization_level`` (``evaluators.symbolica_settings``),
# whatever the run's ``evaluator.jit.optimization_level`` says
# (docs/user/configuration.md). A plane whose -O2 code fails the plane check
# at a probe row is compiled at level 0 instead and kept if that passes
# (``loop_v2::trees::compile_plane_application_checked``: SymJIT's AVX/AVX-512
# complex-product defect, ``upstream/symjit-simd-complex-times-alias``). The
# parameter program (the state with real points) always compiles at level 0:
# it runs once per batch (or scale), and level 0 has no peephole pass, so its
# code does not depend on the defect on any CPU class it is relocated to.
# Both levels are storage-v4 IR recompiled at load at their stored level
# (DESIGN §15 risk 13).
_PLANE_OPTIMIZATION_LEVEL = 2
_PARAMETER_PLANE_OPTIMIZATION_LEVEL = 0
# Plane applications by saved state (SHA-256): the generation and staged
# validation of a run export the same kernels repeatedly.
_PLANES: OrderedDict[bytes, bytes] = OrderedDict()
_PLANES_KEPT = 4096


def _plane_applications(
    states: Sequence[bytes],
    where: Callable[[int, int], str] | None = None,
    real_points: Mapping[int, Sequence[Sequence[float]]] | None = None,
) -> tuple[bytes, ...]:
    """The binary64 SymJIT plane application of each saved exact evaluator
    (storage-v4 IR; the native ``compile_v2_plane`` checks it against the
    evaluator off the real axis, which certifies the translation whatever
    the inputs' order and names, and at the state's ``real_points``, rows of
    the real inputs it runs at, which certify its real-axis evaluation
    there: the parameter program's are the request's parameter values,
    ``_request_points``). A disagreement, or an output reading a branch-cut or
    discontinuous function of its inputs in a state without real points, is
    the listed refusal ``plane-mismatch`` naming the output: ``where(state
    index, output index)`` describes it (``_PlaneOutputs.where`` for a tree
    program's states; by default the indices)."""

    from pyamplicol.loops.native import load_loop_native

    native = load_loop_native()
    points = real_points or {}
    out = []
    for index, state in enumerate(states):
        rows = [[float(x) for x in row] for row in points.get(index, ())]
        digest = hashlib.sha256(state)
        digest.update(json.dumps([[x.hex() for x in row] for row in rows]).encode())
        key = digest.digest()
        plane = _PLANES.get(key)
        if plane is None:
            try:
                level = (
                    _PARAMETER_PLANE_OPTIMIZATION_LEVEL
                    if rows
                    else _PLANE_OPTIMIZATION_LEVEL
                )
                compiled, _inputs, _outputs = native.compile_v2_plane(
                    bytes(state), level, False, rows or None
                )
            except native.PlaneMismatchError as error:
                message, output, *_probe = error.args
                described = (
                    where(index, output)
                    if where is not None
                    else f"output {output} of saved evaluator {index}"
                )
                raise NativeExportUnsupported(
                    "plane-mismatch", f"{described}: {message}"
                ) from error
            plane = _PLANES[key] = bytes(compiled)
            while len(_PLANES) > _PLANES_KEPT:
                _PLANES.popitem(last=False)
        else:
            _PLANES.move_to_end(key)
        out.append(plane)
    return tuple(out)


def _request_points(
    slice_: Any, parameters: Mapping[str, Any]
) -> list[tuple[float, ...]]:
    """The parameter program's real points (the plane check's real-axis
    rows): its inputs at the request's parameter values in binary64, each
    external parameter's value fixed at generation
    (``LoopSlice.fixed_parameters``), else its default (the batch's values
    without a caller's, ``batch_parameters``); with pole regulators
    (``LoopSlice.pole_regulators``) also those values with the IR regulator
    at 0, the values of the split pole selections' regulated pass
    (``plan_export._regulated``)."""

    fixed = slice_.fixed_parameters
    names = list(parameters["names"])
    point = tuple(
        float(Fraction(fixed.get(name, default)))
        for name, default in zip(names, parameters["defaults"], strict=True)
    )
    points = [point]
    regulators = slice_.pole_regulators
    if regulators is not None and regulators.ir in names:
        regulator = names.index(regulators.ir)
        if point[regulator] != 0.0:
            points.append(
                tuple(0.0 if i == regulator else x for i, x in enumerate(point))
            )
    return points


@dataclass(frozen=True)
class _PlaneOutputs:
    """What the plane check's refusal names (``_plane_applications``) for the
    states of a tree program (``NativeTrees.planes``: the trees' vertex and
    propagator kernels, the counterterm program's, then the parameter
    program): the kernel by its class and index in the (pruned)
    ``program``, or the parameter-program output by its key
    (``_parameter_program``), a derived coupling by its UFO coupling and
    vertex in ``models`` (the trees' compiled model, then the counterterm
    program's). Read on a refusal only."""

    program: Mapping[str, Any]
    parameter_outputs: Sequence[Any]
    models: tuple[Any, Any]

    def where(self, index: int, output: int) -> str:
        programs = [("tree program", self.program["interactions"])]
        ct = self.program.get("counterterm_trees")
        if ct is not None:
            programs.append(("counterterm program", ct["interactions"]))
        for name, interactions in programs:
            for kind in ("kernels", "propagators"):
                count = len(interactions[kind])
                if index < count:
                    label = "vertex" if kind == "kernels" else "propagator"
                    return f"output {output} of {label} kernel {index} of the {name}"
                index -= count
        if index == 0 and output < len(self.parameter_outputs):
            label = _output_label(self.parameter_outputs[output], self.models)
            return f"parameter-program output {output} ({label})"
        return f"output {output} of saved evaluator {index}"


# A derived model parameter that is a vertex term's coupling
# (``CompiledVertexTerm.id``; ``symbols.runtime_model_parameter``).
_DERIVED_COUPLING = re.compile(r"derived_coupling_([0-9]+)")


def _output_label(key: Any, models: tuple[Any, Any] = (None, None)) -> str:
    """A parameter-program output's key (``_parameter_program``'s ``output``:
    kind, then the coupling, parameter or constant it forms) as text, the one
    naming of the plane check's refusal and of the scale-dependence record
    (``_scale_outputs``): a derived coupling (``derived_coupling_<term id>``)
    of the trees' model (kind ``model``) or the counterterm program's
    (``ct-model``) by its UFO coupling, vertex and particles; a Born coupling
    with its N_c grade; a counterterm coefficient with its epsilon power and
    N_c grade; a kernel constant by its value's form (coefficient and model
    factors, ``_constant_text``); a derived mass by its parameter."""

    kind, *rest = key
    model = models[kind == "ct-model"] if kind in ("model", "ct-model") else None
    derived = None if model is None else _DERIVED_COUPLING.fullmatch(str(rest[0]))
    if derived is not None:
        term_id = int(derived.group(1))
        for term in model.ir.vertex_terms:
            if term.id == term_id:
                return (
                    f"{kind} coupling {term.coupling} of vertex {term.vertex} "
                    f"({' '.join(term.particles)})"
                )
    if kind in ("counterterm", "diagnostic") and len(rest) == 3:
        name, power, grade = rest
        return f"{kind} {name}, epsilon power {power}, N_c grade {grade}"
    if kind == "scaled" and len(rest) == 4:
        name, power, grade, _scale = rest
        return f"scaled counterterm {name}, epsilon power {power}, N_c grade {grade}"
    if kind == "coupling" and len(rest) == 2:
        return f"Born coupling {rest[0]}, N_c grade {rest[1]}"
    if kind == "derived-mass" and len(rest) == 1:
        return f"mass {rest[0]}"
    if kind == "photon-ratio" and len(rest) == 1:
        return f"external-photon scale alpha(0)/alpha (1/alpha(0) = {rest[0]})"
    if kind == "constant" and len(rest) == 2:
        return f"kernel constant {_constant_text(*rest)}"[:200]
    if kind == "positive" and len(rest) == 2:
        factor, flips = rest
        return f"kernel constant base {_factor_text(factor)}{_flips_text(flips)}"[:200]
    if kind == "whole" and len(rest) == 3:
        degree, text, _scalars = rest
        return f"whole-rule counterterm {text}, N_c grade {degree}"[:200]
    return " ".join([str(kind), *(str(part) for part in rest)])[:200]


def _factor_text(factor: Any) -> str:
    """A kernel constant's model factor (``reference_executor.Factor``) as
    text: a parameter by name, a prime, pi, or a parameter expression with
    its parameters' names."""

    kind, value = factor
    if kind in ("param", "prime"):
        return str(value)
    if kind == "pi":
        return "pi"
    text, pairs = value
    for symbol, name in sorted(pairs, key=lambda pair: -len(str(pair[0]))):
        text = text.replace(str(symbol), str(name))
    return f"({text})"


def _flips_text(flips: Any) -> str:
    flipped = sorted(str(name) for name, sign in flips if sign < 0)
    return f" (sign of {', '.join(flipped)} flipped)" if flipped else ""


def _constant_text(key: Any, flips: Any) -> str:
    """A kernel constant's value form from its key (``plan_export.
    ExportedPlan.constants``: complex rational coefficient, exact and
    irrational model factors with their exponents; ``reference_executor.
    KernelConstants``) and the reading's mass flips, e.g. ``-1/2*i*GC_11^2``."""

    coefficient, exact, irrational, _bases = key
    real, imag = (Fraction(part) for part in coefficient)
    if imag == 0:
        text = _fraction_text(real)
    elif real == 0:
        text = f"{_fraction_text(imag)}*i"
    else:
        sign = "+" if imag > 0 else "-"
        text = f"({_fraction_text(real)}{sign}{_fraction_text(abs(imag))}*i)"
    for factor, exponent in (*exact, *irrational):
        power = Fraction(exponent)
        base = _factor_text(factor)
        if power == 1:
            text += f"*{base}"
        elif power.denominator == 1:
            text += f"*{base}^{power.numerator}"
        else:
            text += f"*{base}^({power})"
    return text + _flips_text(flips)


def _fraction_text(value: Fraction) -> str:
    if type(value) is not Fraction:
        value = Fraction(value)
    return str(value.numerator if value.denominator == 1 else value)


def export_trees(
    slice_: Any,
    exporter: Any,
    rows: tuple[tuple[tuple[int, int], ...], ...],
    *,
    born_squared: bool,
    with_counterterms: bool = True,
    keep_kets: bool = False,
) -> NativeTrees:
    """The tree program of ``slice_`` for the plan ``exporter`` is lowering.

    Call after the exporter's seed records (the plan's Born components are
    numbered there); the Born kernels and their constants join the plan, as
    do the counterterm closure kernels with ``with_counterterms``
    (``_counterterm_program``).
    """

    # A5's tree part (``NATIVE_SECTIONS``): the trees' interaction program
    # from the slice's native blocks DAG, its steps a section, without the
    # Python ``TreeRows`` and its runtime schema (``_native_tree_program``);
    # the Python rows stay the oracle (and the path of a tree-engine DAG).
    from pyamplicol.generation.progress import step

    from .assemble import LAURENT_POWERS, _BlockRows, _single
    from .refusals import require_nc_exact

    with step("tree-program", "Lowering the tree program"):
        native_trees = _native_tree_program(slice_) if NATIVE_SECTIONS else None
    tree_steps = None
    if native_trees is None:
        trees = slice_.tree_rows
        schema = trees.schema
    else:
        trees, interactions, saved, tree_steps = native_trees
        schema = None
    process = slice_.blocks.process
    labels = sorted(leg.label for leg in process.legs)
    if labels != list(range(1, len(labels) + 1)):
        raise ValueError("native trees need legs labelled 1..n")
    initial = [
        any(leg.label == label and leg.is_initial for leg in process.legs)
        for label in labels
    ]
    value_count = trees._value_count
    model_count = len(trees._records)
    state_size = max(trees._size, trees._offset + model_count)
    slots: Mapping[tuple[int, str], tuple[int, int]]
    if schema is None:
        slots = trees.slots
    else:
        slots = {}
        for record in schema["value_storage"]["value_slots"]:
            key = (int(record["current_id"]), str(record["variant"]))
            slots.setdefault(
                key, (int(record["component_start"]), int(record["dimension"]))
            )

    # The counterterm program (WP2.2, ``ct_closure``): a second interaction
    # program on a state of its own, which follows the trees' state in the
    # closure's index space (``loop_v2::trees``).
    ct_program = slice_.counterterm_program if with_counterterms else None
    if ct_program is not None:
        # Its LC/NLC counterterm projections need N_c-exact blocks too (the
        # slice's own are asserted by ``export_plan``, the only caller).
        require_nc_exact(
            ct_program.blocks.blocks, slice_.request.accuracy, slice_.request.process
        )
    ct = None if ct_program is None else _CountertermTrees.of(ct_program, state_size)

    def slot(block: Any, entry: Any) -> tuple[int, int]:
        """(state component start, dimension) of a block row; a block of the
        counterterm program reads its state, after the trees' state."""

        variant = "source" if block.is_source else "propagated"
        if ct is not None and id(block) in ct.blocks:
            found = ct.slots.get((entry.current_id, variant))
            if found is not None:
                found = (state_size + found[0], found[1])
        else:
            found = slots.get((entry.current_id, variant))
        if found is None:
            raise ValueError(f"tree current {entry.current_id} has no {variant} row")
        return found

    if schema is None:
        momentum_slots = trees.momentum_slots
        source_fill = trees.source_fill
    else:
        momentum_slots = []
        for record in schema["momentum_slots"]:
            mask = 0
            for label in record["external_labels"]:
                mask |= 1 << (int(label) - 1)
            momentum_slots.append([value_count + int(record["component_start"]), mask])
        source_fill = schema["source_fill"]
        interactions, saved = _interaction_program(trees)
    index = _BlockRows(slice_, None)._index
    block_rows = []
    # A row whose block current the tree engine splits into several trees
    # (``_BlockRows``): its first tree is the row's slot, each further one a
    # (row, start, Wick sign) term the executor adds in order.
    block_row_terms = []
    for current, word, chirality, row, dimension in exporter.block_rows:
        entries = index[(current.mask, current.field, current.orders, word)][chirality][
            row
        ]
        for k, (tree, entry) in enumerate(entries):
            start, size = slot(tree, entry)
            if size != dimension:
                raise ValueError(
                    "a block row's dimension differs from its tree current"
                )
            if k == 0:
                block_rows.append([start, dimension, tree.wick_sign])
            else:
                block_row_terms.append([len(block_rows) - 1, start, tree.wick_sign])
    # ---------------------------------------------------------------- Born
    _plan, layout = slice_._scalar_plan(LAURENT_POWERS)
    couplings: dict[tuple[str, int], int] = {}
    components: dict[tuple[int, Orders, int], int] = {}
    basis_index = {tensor: b for b, tensor in enumerate(slice_.basis.tensors)}
    legs = slice_.basis.legs
    block_ids: dict[int, int] = {}
    block_starts: list[list[int | None]] = []
    block_dimensions: list[int] = []
    block_masks: list[int] = []

    unread: set[int] = set()
    # Per Born row, leg label -> helicity (read for every block registered).
    row_helicities = [{leg + 1: h for leg, h in born_row} for born_row in rows]

    def block_id(block: Any) -> int | None:
        """The block's closure record; None for a block without a row on any
        Born row (a helicity selection, ``selection.restrict_rows``, keeps
        rows the counterterm program's blocks still have)."""

        found = block_ids.get(id(block))
        if found is not None:
            return found
        if id(block) in unread:
            return None
        if ct is not None and id(block) in ct.blocks:
            by_helicity = {}
            for row in block.rows:
                by_helicity.setdefault(row.helicities, row)
        else:
            by_helicity = {row.helicities: row for row in block.rows}
        starts: list[int | None] = []
        dimensions = set()
        labels = block.key.labels
        for helicity in row_helicities:
            want = tuple(sorted((leg, helicity[leg]) for leg in labels))
            entry = by_helicity.get(want)
            if entry is None:
                starts.append(None)
                continue
            start, dimension = slot(block, entry)
            starts.append(start)
            dimensions.add(dimension)
        selection = slice_.request.selection
        if not dimensions and selection is not None and selection.helicities:
            unread.add(id(block))
            return None
        if len(dimensions) != 1:
            raise ValueError("a closure block's rows differ in dimension")
        found = block_ids[id(block)] = len(block_starts)
        block_starts.append(starts)
        block_dimensions.append(dimensions.pop())
        block_masks.append(block.key.external_mask)
        return found

    # Closure terms share their input layouts and colour weights (interned).
    layouts: dict[tuple[tuple[Any, ...], ...], int] = {}
    weights: dict[tuple[str, str, int], int] = {}
    # The kernel of a whole-rule term's Lorentz structure, per (block count,
    # metric pairings): the expansion depends on nothing else, and the few
    # vertex structures repeat over every block choice (M-FINAL MF-8G-1:
    # 13 of 27 s of the 6-gluon LC export expanded them once per term).
    whole_kernels: dict[tuple[int, Any], int] = {}
    closure_inputs: dict[tuple[Any, ...], list[list[Any]]] = {}
    whole_inputs: dict[int, list[list[Any]]] = {}
    layout_of: dict[int, tuple[list[list[Any]], int]] = {}

    def record(
        term: Any,
        kernel: int,
        inputs: list[list[Any]],
        contributions: list[list[Any]],
        ids: list[int],
    ) -> dict[str, Any]:
        """A closure term's record: its kernel on the layout of its inputs,
        and per contribution (coupling, component, weight); ``contributions``
        are (coupling, component, weight re, weight im, sqrt(2) power)."""

        found = layout_of.get(id(inputs))
        if found is None or found[0] is not inputs:
            layout = layouts.setdefault(
                tuple(tuple(item) for item in inputs), len(layouts)
            )
            # Kept with its list, so the id stays that list's.
            layout_of[id(inputs)] = (inputs, layout)
        else:
            layout = found[1]
        return {
            "kernel": kernel,
            "layout": layout,
            "blocks": ids,
            "masks": [block_masks[i] for i in ids],
            "sign": term.sign,
            "contributions": [
                [
                    coupling,
                    component,
                    weights.setdefault((real, imag, power), len(weights)),
                ]
                for coupling, component, real, imag, power in contributions
            ],
        }

    def term_ids(term: Any) -> list[int] | None:
        """The closure records of a term's blocks, in order; None when a
        block has no Born row (a term on a block without one vanishes on every
        kept row; the blocks after it are not registered, as before)."""

        ids = []
        for block in term.blocks:
            found = block_id(block)
            if found is None:
                return None
            ids.append(found)
        return ids

    def closure_term(
        term: Any, contributions: list[list[Any]]
    ) -> dict[str, Any] | None:
        """A root-closure term (``ct_sites.SiteTerm``: a vertex closed on
        tree blocks) as a plan kernel on its blocks' rows and momenta; None
        for a term on a block without a Born row (``term_ids``)."""

        ids = term_ids(term)
        if ids is None:
            return None

        kernel = exporter._kernel(term.binding, ())
        dimensions = tuple(block_dimensions[ids[i]] for i in term.kernel_legs)
        # The inputs follow from the kernel, its legs and their dimensions
        # (shared by the terms of one vertex over its block choices).
        key = (kernel, tuple(term.kernel_legs), dimensions)
        inputs = closure_inputs.get(key)
        if inputs is None:
            current_slots = [
                (term.kernel_legs[leg], k)
                for leg, dimension in enumerate(dimensions)
                for k in range(dimension)
            ]
            inputs = []
            for kind, component, _ in exporter.kernel_records[kernel]["inputs"]:
                if kind == "current":
                    inputs.append(["current", *current_slots[component]])
                elif kind == "momentum":
                    # Kernel leg l takes the momentum of the block whose row it
                    # takes (``ct_sites.SiteClosure._reading_sign``).
                    inputs.append(
                        ["momentum", term.kernel_legs[component // 4], component % 4]
                    )
                else:
                    raise ValueError(f"a closure kernel reads a {kind} input")
            closure_inputs[key] = inputs
        return record(term, kernel, inputs, contributions, ids)

    def whole_term(term: Any, contributions: list[list[Any]]) -> dict[str, Any] | None:
        """A whole-rule continuation term (``assemble.WholeRuleTerm``): its
        sum of products of Minkowski contractions of block rows as a plan
        kernel on the blocks' four components."""
        ids = term_ids(term)
        if ids is None:
            return None

        if any(block_dimensions[i] != 4 for i in ids):
            raise NativeExportUnsupported(
                "whole-rule-block", "a whole-rule term on a non-vector block"
            )
        inputs = whole_inputs.get(len(ids))
        if inputs is None:
            inputs = whole_inputs[len(ids)] = [
                ["current", slot, k] for slot in range(len(ids)) for k in range(4)
            ]
        found = whole_kernels.get((len(ids), term.pairings))
        if found is not None:
            return record(term, found, inputs, contributions, ids)
        polynomial: dict[tuple[int, ...], Fraction] = defaultdict(Fraction)
        for coefficient, pairs in term.pairings:
            partial = {(): Fraction(coefficient)}
            for a, b in pairs:
                expanded: dict[tuple[int, ...], Fraction] = defaultdict(Fraction)
                for monomial, value in partial.items():
                    for mu, metric in ((0, 1), (1, -1), (2, -1), (3, -1)):
                        key = tuple(sorted((*monomial, 4 * a + mu, 4 * b + mu)))
                        expanded[key] += value * metric
                partial = expanded
            for monomial, value in partial.items():
                polynomial[monomial] += value
        entries = tuple(
            (monomial, value) for monomial, value in sorted(polynomial.items()) if value
        )
        key = ("whole-rule", len(ids), entries)
        kernel = exporter.kernels.get(key)
        if kernel is None:
            outputs = []
            for monomial, value in entries:
                constant = exporter.constants.setdefault(
                    (((value, Fraction(0)), (), (), ()), ()), len(exporter.constants)
                )
                powers: dict[int, int] = defaultdict(int)
                for index in monomial:
                    powers[index] += 1
                outputs.append([constant, [[i, e] for i, e in sorted(powers.items())]])
            kernel = exporter.kernels[key] = len(exporter.kernel_records)
            exporter.kernel_records.append(
                {
                    "inputs": [["current", k, 0] for k in range(4 * len(ids))],
                    "outputs": [outputs],
                }
            )
        whole_kernels[len(ids), term.pairings] = kernel
        return record(term, kernel, inputs, contributions, ids)

    terms = []
    born_orders = tuple(sorted(slice_.born_terms))
    for order, order_terms in sorted(slice_.born_terms.items()):
        for term in order_terms:
            contributions = []
            grades = layout.get((term.entry.coupling.name, 0), ())
            power = term.colour.normalization_power
            for grade, _column in grades:
                coupling = couplings.setdefault(
                    (term.entry.coupling.name, grade), len(couplings)
                )
                for item in term.colour.terms:
                    b = basis_index[_single(item.tensor, legs)]
                    component = components.setdefault(
                        (b, order, item.nc_power + grade), len(components)
                    )
                    contributions.append(
                        [
                            coupling,
                            component,
                            _fraction_text(item.coefficient.real),
                            _fraction_text(item.coefficient.imag),
                            power,
                        ]
                    )
            terms.append(closure_term(term, contributions))
    plan_components = [components.get(key) for key in exporter.born_components]
    orders_index = {order: o for o, order in enumerate(born_orders)}
    amplitudes: list[list[list[Any]]] = [
        [] for _ in range(len(slice_.basis.tensors) * len(born_orders))
    ]
    for (b, order, grade), j in components.items():
        amplitudes[b * len(born_orders) + orders_index[order]].append(
            [j, _fraction_text(Fraction(NC) ** grade)]
        )
    squared: dict[Orders, list[list[int]]] = defaultdict(list)
    for left in born_orders:
        for right in born_orders:
            squared[add_orders(left, right)].append(
                [orders_index[left], orders_index[right]]
            )
    squared_orders = tuple(sorted(squared))
    # The Born metric per pair of Born components, each weight exact (the
    # Gram cell times N_c to the components' powers, at N_c = 3): a colour-
    # orthogonal interference (u u~ > d d~'s QCD x QED order) cancels
    # exactly, as in ``assemble._interfere``, instead of leaving the rounding
    # of N_c^-1 folded into an amplitude.
    metric = (
        _component_metric(slice_, components, squared_orders) if born_squared else None
    )
    counterterms = None
    # MF-8G-1: the counterterm closure terms go straight into a native term
    # section (no Python record list kept, no JSON), pruned natively.
    ct_terms = _native().TreeTermBuilder() if NATIVE_SECTIONS else None
    if with_counterterms:
        with step("counterterms", "Exporting the counterterm program"):
            counterterms = _counterterm_program(
                slice_, closure_term, whole_term, components, born_orders, ct_terms
            )
        if not counterterms.record["ket"] and not counterterms.record["entries"]:
            # No counterterm term and no field insertion reaches the request
            # (an exact colour zero's program): nothing to evaluate.
            counterterms = ct = None
    masses = _external_masses(slice_)
    with step("parameters", "Building the model-parameter program") as building:
        parameters, parameter_evaluator, parameter_outputs = _parameter_program(
            slice_,
            exporter,
            trees,
            tuple(couplings),
            masses,
            () if counterterms is None else counterterms.couplings,
            ct,
        )
        building.summary = f"{len(parameter_outputs):,} outputs"
    program = {
        "schema": TREE_SCHEMA,
        "legs": len(labels),
        "initial": initial,
        "state_size": state_size,
        "model_offset": trees._offset,
        "model_count": model_count,
        "momentum_slots": momentum_slots,
        "source_fill": source_fill,
        "interactions": interactions,
        "block_rows": block_rows,
        **({"block_row_terms": block_row_terms} if block_row_terms else {}),
        "born": {
            "rows": len(rows),
            "components": len(components),
            "plan_components": plan_components,
            "blocks": block_starts,
            "couplings": len(couplings),
            "terms": terms,
            "amplitudes": amplitudes,
            "orders": len(born_orders),
            "squared": [squared[order] for order in squared_orders],
            "metric": metric,
            "average": str(slice_.normalisation.average),
        },
        "parameters": parameters,
        "counterterms": None if counterterms is None else counterterms.record,
        "counterterm_trees": None if ct is None else ct.record,
        # Per closure-term layout its kernel inputs: ("current", slot,
        # component) or ("momentum", slot, mu); per colour weight (re, im,
        # sqrt(2) power p): the weight times 2^(-p/2).
        "layouts": [[list(item) for item in layout] for layout in layouts],
        "weights": [list(weight) for weight in weights],
    }
    ct_saved = () if ct is None else ct.saved
    # The binary sections (``NATIVE_SECTIONS``): the counterterm program's
    # steps and overlap cells as formed natively, then the trees' steps.
    sections: dict[str, bytes] = {}
    if tree_steps is not None:
        sections[TREE_STEPS] = tree_steps
    if ct is not None and ct.steps is not None:
        sections[COUNTERTERM_STEPS] = ct.steps
    if counterterms is not None and counterterms.cells is not None:
        sections[CELLS] = counterterms.cells
    if counterterms is not None and ct_terms is not None:
        sections[COUNTERTERM_TERMS] = bytes(ct_terms.section())
    del ct_terms
    if PRUNE:
        program, saved, ct_saved = prune_program(
            program, saved, ct_saved, keep_kets=keep_kets, sections=sections
        )
    if NATIVE_SECTIONS and TREE_STEPS not in sections:
        # The Python rows' steps (a tree-engine DAG): a section from here on.
        steps = program["interactions"].pop("steps")
        sections[TREE_STEPS] = bytes(_native().tree_steps_from_json(_dumps(steps)))
        del steps
    if NATIVE_SECTIONS:
        # The closure terms (the Born's and the counterterm closure's, built
        # in Python until A6's generation side is native) as sections once
        # pruned: the program keeps no Python term record.
        terms = program["born"].pop("terms")
        sections[BORN_TERMS] = bytes(_native().tree_terms_from_json(_dumps(terms)))
        del terms
    # The kernels the pruned program still uses; their plane applications
    # are compiled after the pruning, so a dropped kernel compiles none.
    kernels = (*saved, *ct_saved)
    return NativeTrees(
        program,
        kernels,
        tuple(couplings),
        born_orders,
        squared_orders,
        masses,
        tuple(components),
        parameter_evaluator,
        () if counterterms is None else counterterms.outputs,
        _stepped_plane_applications(
            (*kernels, parameter_evaluator),
            _PlaneOutputs(
                program,
                parameter_outputs,
                (trees.compiled, None if ct is None else ct.rows.compiled),
            ).where,
            {len(kernels): _request_points(slice_, parameters)},
        ),
        () if counterterms is None else counterterms.tensors,
        tuple(sections.items()),
        ket_vectors=() if counterterms is None else counterterms.vectors,
    )


def _stepped_plane_applications(*arguments: Any) -> Any:
    """``_plane_applications`` as a progress step."""

    from pyamplicol.generation.progress import step

    with step("planes", "Exporting the plane applications"):
        return _plane_applications(*arguments)


def _native_tree_program(slice_: Any) -> tuple[Any, dict[str, Any], tuple[bytes, ...], bytes] | None:
    """A5's tree part: the slice's tree rows view (``dag_input.
    NativeTreeRows``), interaction program (without steps), saved kernels
    and steps section, from its native blocks DAG (``dag_input.
    native_tree_rows``, ``native_interaction_program``: every current
    propagated, as ``LoopSlice.tree_rows``'s ``TreeRows`` propagates them);
    None where the DAG is the tree engine's or ``dag_input.NATIVE_PROGRAM``
    is off (the Python ``TreeRows``, the oracle). Released columns are
    released again after."""

    from . import dag_input

    dag = slice_.blocks.blocks_dag
    if not dag_input.NATIVE_PROGRAM or type(dag) is not dag_input.NativeDag:
        return None
    released = dag.released
    rows, native = dag_input.native_tree_rows(dag, slice_.compiled)
    interactions, saved, steps = dag_input.native_interaction_program(
        rows, native, (), section=True
    )
    del native
    if released:
        dag.release()
    assert steps is not None
    return rows, interactions, saved, steps


@dataclass(frozen=True)
class _CountertermTrees:
    """The counterterm program of a slice (``ct_closure.CountertermProgram``,
    WP2.2) as the native lane's second interaction program.

    Its tree rows (``CountertermProgram.rows``) run like the trees', on a
    state of their own (sources, momentum slots, model parameters); its
    model parameters are the model's and the request's CT multiplicities and
    slot switches (``fixed``, every slot on). Its blocks' rows are read by
    the counterterm root terms at ``offset`` (the trees' state size) plus
    their start in its state.
    """

    rows: Any
    record: dict[str, Any]
    saved: tuple[bytes, ...]
    # (current id, variant) -> (state component start, dimension).
    slots: Mapping[tuple[int, str], tuple[int, int]]
    # ``id`` of every block of the program.
    blocks: frozenset[int]
    fixed: Mapping[str, int]
    # ``NATIVE_SECTIONS``: the steps' binary section (``record``'s
    # interaction program omits them); None: they are in ``record``.
    steps: bytes | None = None

    @classmethod
    def of(cls, program: Any, offset: int) -> _CountertermTrees:
        # A5: the interaction program of a native CT DAG, without its decode
        # and runtime schema (``dag_input.NATIVE_PROGRAM``); ``_program`` on
        # the Python rows stays the oracle. Both give the rows, value slots,
        # momentum slots, source fill, interaction program and saved kernels;
        # under ``NATIVE_SECTIONS`` the steps as a binary section (the native
        # DAG's columns, never Python lists; the oracle's lists encoded).
        from .dag_input import native_counterterm_trees

        native = native_counterterm_trees(program, section=NATIVE_SECTIONS)
        steps = None
        if native is None:
            rows, slots, momentum_slots, source_fill, interactions, saved = (
                cls._program(program)
            )
            if NATIVE_SECTIONS:
                steps = bytes(
                    _native().tree_steps_from_json(_dumps(interactions.pop("steps")))
                )
        else:
            rows, slots, momentum_slots, source_fill, interactions, saved, steps = (
                native
            )
        model_count = len(rows._records)
        record = {
            "offset": offset,
            "state_size": max(rows._size, rows._offset + model_count),
            "model_offset": rows._offset,
            "model_count": model_count,
            "momentum_slots": momentum_slots,
            "source_fill": source_fill,
            # The slot table (``counterterm_slots``) of the program's masks.
            "slots": counterterm_slots(program.recursion),
            "interactions": interactions,
        }
        return cls(
            rows,
            record,
            tuple(saved),
            slots,
            frozenset(id(block) for block in program.blocks.blocks.blocks),
            dict(program.recursion.parameter_values(poles=True)),
            steps,
        )

    def full_record(self) -> dict[str, Any]:
        """``record`` with its steps (decoded from ``steps``: the oracle's
        form)."""

        if self.steps is None:
            return self.record
        steps = json.loads(_native().tree_steps_json(self.steps))
        return _with_key(
            self.record,
            "interactions",
            _with_key(self.record["interactions"], "steps", steps, "propagators"),
            "slots",
        )

    @staticmethod
    def _program(program: Any) -> tuple[Any, ...]:
        """The parts of ``of`` from the program's Python ``TreeRows``."""

        rows = program.rows
        schema = rows.schema
        value_count = rows._value_count
        slots: dict[tuple[int, str], tuple[int, int]] = {}
        for record in schema["value_storage"]["value_slots"]:
            key = (int(record["current_id"]), str(record["variant"]))
            slots.setdefault(
                key, (int(record["component_start"]), int(record["dimension"]))
            )
        momentum_slots = []
        for record in schema["momentum_slots"]:
            mask = 0
            for label in record["external_labels"]:
                mask |= 1 << (int(label) - 1)
            momentum_slots.append([value_count + int(record["component_start"]), mask])
        # Per-slot reachability (``_interaction_program``): finite-only
        # evaluations skip the currents only pole slots read.
        interactions, saved = _interaction_program(
            rows, counterterm_slots(program.recursion)
        )
        return rows, slots, momentum_slots, schema["source_fill"], interactions, saved


@dataclass(frozen=True)
class _Counterterms:
    record: dict[str, Any]
    # Per coupling slot ("scalar", coupling name, epsilon power, N_c grade),
    # or ("whole", N_c grade, coefficient expression, its scalar names) for
    # a whole-rule continuation's coefficient (``assemble.WholeRuleTerm``).
    couplings: tuple[tuple[Any, ...], ...]
    # (component, sector, epsilon power) per output.
    outputs: tuple[tuple[str, Orders, int], ...]
    # The literal colour tensor of every ket tensor (the Born basis first):
    # stored observable columns form their overlaps (``native_observables``).
    tensors: tuple[Any, ...] = ()
    # ``NATIVE_SECTIONS``: the overlap cells' binary section (``record``
    # then omits ``cells``; ``_cell_section``).
    cells: bytes | None = None
    # (component, epsilon power, loop orders) of each ket vector, in index
    # order: a loop-induced point's kets project onto its amplitude basis
    # from them (``induced.native_kets``).
    vectors: tuple[tuple[str, int, Orders], ...] = ()


def _counterterm_program(
    slice_: Any,
    closure_term: Any,
    whole_term: Any,
    components: Mapping[tuple[int, Orders, int], int],
    born_orders: Sequence[Orders],
    terms_sink: Any = None,
) -> _Counterterms:
    """The counterterm and external-field components of the native lane, as
    ``assemble._PointEvaluation._born_and_counterterms`` forms them.

    * **Counterterm amplitudes**: every term of the slice's counterterm
      closure (``LoopSlice.site_terms``: a counterterm vertex closed on tree
      blocks, ``ct_sites.SiteTerm``) is a closure term like the Born's; per
      epsilon power its coupling's N_c grades (the scalar plan) are coupling
      slots, and its literal colour tensors accumulate, times the site's
      multiplicity, into the ket components (tensor, vector, N_c power), one
      vector per (component, epsilon power, loop orders). The closure is the
      same for WP2.2's counterterm recursion, whose root terms are site terms
      on the counterterm program's blocks.
    * **Interferences**: per output (component, sector, epsilon power) the
      entries ``2 Re(c <A0(order)|M|ket>)`` of every Born order of the
      sector: a counterterm vector (c = 1), or an external-field insertion
      (``LoopSlice.fields``: the loop-side Born of its Born order, c its
      field coefficient per epsilon power and N_c grade). ``M`` is the exact
      overlap of the Born basis with the ket tensors, each cell's N_c power
      kept as the request's projection keeps it (``colour.kept``) below the
      sector's degree, at N_c = 3 (``assemble._interfere``).

    Whole-rule colour continuations (``assemble.WholeRuleTerm``, leading
    and next-to-leading colour) are closure terms whose kernel is their
    polynomial in the block rows (``whole_term``) and whose coupling slots
    are their N_c-graded coefficients.
    """

    from pyamplicol.color.connections import overlap_traces

    from .assemble import LAURENT_POWERS, WholeRuleTerm, _single
    from .colour import _DEPTH, _literal_tensor_overlap_nc_terms, _trace_overlaps
    from .fields import FIELD_COMPONENT

    _plan, layout = slice_._scalar_plan(LAURENT_POWERS)
    legs = slice_.basis.legs
    basis = slice_.basis.tensors
    tensors: dict[Any, int] = {tensor: b for b, tensor in enumerate(basis)}
    # The literal tensor of each ket tensor (``LoopSlice.overlaps`` reads
    # literal tensors).
    literal = [tensor.terms[0].tensor for tensor in basis]
    # Coupling slots: per key its index; per slot its value (``specs``) and
    # the epsilon power of the terms it weights (finite-only evaluations skip
    # the others).
    couplings: dict[tuple[Any, ...], int] = {}
    specs: list[tuple[Any, ...]] = []
    term_powers: list[int] = []

    def coupling_slot(key: tuple[Any, ...], spec: tuple[Any, ...], power: int) -> int:
        found = couplings.get(key)
        if found is None:
            found = couplings[key] = len(specs)
            specs.append(spec)
            term_powers.append(power)
        return found

    def scalar_slot(name: str, power: int, grade: int, term_power: int) -> int:
        """The slot of a coupling's (epsilon power, N_c grade) coefficient
        weighting terms of epsilon power ``term_power``."""

        spec = ("scalar", name, power, grade)
        return coupling_slot((*spec, term_power), spec, term_power)

    def scaled_slot(
        name: str, power: int, grade: int, term_power: int, scale: str
    ) -> int:
        """The slot of a coupling's coefficient times a Weyl line's factor
        ``kappa`` (``ct_closure.ClosureTerm.scale``, a model expression of
        the counterterm-lowered model)."""

        spec = ("scaled", name, power, grade, scale)
        return coupling_slot((*spec, term_power), spec, term_power)

    def whole_slot(term: Any, degree: int, expression: Any) -> int:
        """The slot of a whole-rule coefficient's N_c grade ``degree``."""

        parameters = tuple(term.parameters)
        key = ("whole", degree, expression.to_canonical_string(), parameters)
        return coupling_slot(key, ("whole", degree, expression, parameters), 0)

    vectors: dict[tuple[str, int, Orders], int] = {}
    ket: dict[tuple[int, int, int], int] = {}
    # The closure terms: records, or appended to ``terms_sink`` (a native
    # ``TreeTermBuilder``, ``NATIVE_SECTIONS``; the record then has no
    # ``terms`` and ``export_trees`` takes the builder's section).
    terms: Any = [] if terms_sink is None else terms_sink

    # Ket tensor index per literal tensor (one ``_single`` per distinct one).
    index_of: dict[Any, int] = {}

    def tensor_index(tensor: Any) -> int:
        found = index_of.get(tensor)
        if found is None:
            found = index_of[tensor] = tensors.setdefault(
                _single(tensor, legs), len(tensors)
            )
            if found == len(literal):
                literal.append(tensor)
        return found

    # The closures share their closed colours (``SiteClosure._closed``), so
    # most terms repeat a (colour, multiplicity); the colour is kept with
    # its items so that its id stays its own.
    items_of: dict[tuple[int, int], tuple[Any, list[tuple[Any, ...]]]] = {}

    def colour_items(colour: Any, multiplicity: int) -> list[tuple[Any, ...]]:
        """(ket tensor, N_c power, weight re, weight im) per literal tensor."""

        found = items_of.get((id(colour), multiplicity))
        if found is not None:
            return found[1]
        items = [
            (
                tensor_index(item.tensor),
                item.nc_power,
                _fraction_text(item.coefficient.real * multiplicity),
                _fraction_text(item.coefficient.imag * multiplicity),
            )
            for item in colour.terms
        ]
        items_of[(id(colour), multiplicity)] = (colour, items)
        return items

    def contribute(out, slot, vector, grade, items, power2) -> None:
        for t, nc_power, real, imag in items:
            k = ket.setdefault((t, vector, nc_power + grade), len(ket))
            out.append([slot, k, real, imag, power2])

    for site, site_terms in slice_.site_terms.items():
        multiplicity = len(site.alternatives)
        for term in site_terms:
            contributions: list[list[Any]] = []
            items = colour_items(term.colour, multiplicity)
            power2 = term.colour.normalization_power
            if isinstance(term, WholeRuleTerm):
                # Only the eps^0 coefficient exists; its N_c grades are model
                # expressions of the named scalars' grade-0 values.
                vector = vectors.setdefault(
                    (site.component, 0, site.orders), len(vectors)
                )
                for degree, expression in term.grades:
                    slot = whole_slot(term, degree, expression)
                    contribute(contributions, slot, vector, degree, items, power2)
                if (
                    contributions
                    and (record := whole_term(term, contributions)) is not None
                ):
                    terms.append(record)
                continue
            name = term.entry.coupling.name
            for power in LAURENT_POWERS:
                grades = layout.get((name, power), ())
                if not grades:
                    continue
                vector = vectors.setdefault(
                    (site.component, power, site.orders), len(vectors)
                )
                for grade, _column in grades:
                    slot = scalar_slot(name, power, grade, power)
                    contribute(contributions, slot, vector, grade, items, power2)
            if (
                contributions
                and (record := closure_term(term, contributions)) is not None
            ):
                terms.append(record)
    program = slice_.counterterm_program
    for item in () if program is None else program.closure.terms:
        # A root term of the counterterm recursion (``ct_closure.ClosureTerm``)
        # on the counterterm program's blocks: into the vector of its
        # (component, epsilon power, orders), with its multiplicity and its
        # coupling's N_c grades shifted by the inserted current's.
        term = item.term
        contributions = []
        items = colour_items(term.colour, item.multiplicity)
        power2 = term.colour.normalization_power
        vector = vectors.setdefault(
            (item.component, item.power, item.orders), len(vectors)
        )
        if isinstance(term, WholeRuleTerm):
            if item.scale is not None or item.power != 0:
                raise NativeExportUnsupported(
                    "whole-rule-root", "a scaled or pole whole-rule CT root term"
                )
            for degree, expression in term.grades:
                slot = whole_slot(term, degree, expression)
                contribute(
                    contributions, slot, vector, degree + item.grade, items, power2
                )
            if (
                contributions
                and (record := whole_term(term, contributions)) is not None
            ):
                terms.append(record)
            continue
        name, power = item.coupling
        for grade, _column in layout.get(item.coupling, ()):
            # A Weyl line's root copy carries its factor kappa (g u > w+ d):
            # the slot's coupling times kappa.
            slot = (
                scalar_slot(name, power, grade, item.power)
                if item.scale is None
                else scaled_slot(name, power, grade, item.power, item.scale)
            )
            contribute(contributions, slot, vector, grade + item.grade, items, power2)
        if contributions and (record := closure_term(term, contributions)) is not None:
            terms.append(record)
    born_index = {order: o for o, order in enumerate(born_orders)}
    sector_of = {
        pair: s for s, (_sector, pairs) in enumerate(slice_.sectors) for pair in pairs
    }
    accuracy = slice_.request.accuracy
    degrees = slice_.degrees()["virtual"] if accuracy != "full" else None

    def degree(s: int) -> int | None:
        return None if degrees is None else degrees[slice_.sectors[s][0]]

    outputs: dict[tuple[str, int, int], int] = {}
    entries = []
    for (component, power, loop_order), vector in vectors.items():
        for order in born_orders:
            s = sector_of.get((order, loop_order))
            if s is None:
                continue
            out = outputs.setdefault((component, s, power), len(outputs))
            entries.append(
                ["vector", born_index[order], vector, None, 0, out, degree(s)]
            )
    field_names = slice_.field_names
    for insertion in slice_.fields:
        name = field_names[insertion.identity]
        ket_order = born_index.get(insertion.born_order)
        if ket_order is None:
            continue
        for order in born_orders:
            s = sector_of.get((order, insertion.orders))
            if s is None:
                continue
            for power in LAURENT_POWERS:
                for grade, _column in layout.get((name, power), ()):
                    slot = scalar_slot(name, power, grade, power)
                    out = outputs.setdefault((FIELD_COMPONENT, s, power), len(outputs))
                    entries.append(
                        [
                            "born",
                            born_index[order],
                            ket_order,
                            slot,
                            grade,
                            out,
                            degree(s),
                        ]
                    )
    # Exact overlaps of the Born basis with every ket tensor, per N_c power:
    # the basis Gram, and the other ket tensors' overlaps counted natively
    # in one batch (``colour.contract_colour`` of unit literal tensors).
    # Under ``NATIVE_SECTIONS`` all of them natively as one table, never
    # Python objects (``_cell_section``); the list below is its oracle.
    cell_section = _cell_section(slice_, literal) if NATIVE_SECTIONS else None
    gram = slice_.basis.gram
    cells = []
    for b in range(len(basis) if cell_section is None else 0):
        for t in range(len(basis)):
            for power, cell in gram[b][t].items():
                if cell:
                    cells.append(
                        [
                            b,
                            t,
                            power,
                            _fraction_text(cell.real),
                            _fraction_text(cell.imag),
                        ]
                    )
    pairs = [
        (b, t)
        for b in range(len(basis) if cell_section is None else 0)
        for t in range(len(basis), len(literal))
    ]
    if pairs:
        counted = _trace_overlaps()(
            [overlap_traces(literal[b], literal[t]) for b, t in pairs]
        )
        for (b, t), laurent in zip(pairs, counted, strict=True):
            nc_terms = (
                _literal_tensor_overlap_nc_terms(literal[b], literal[t]).items()
                if laurent is None
                else ((power, Fraction(value)) for power, value in laurent)
            )
            found: dict[int, Fraction] = defaultdict(Fraction)
            for power, value in nc_terms:
                found[power] += value
            cells.extend(
                [b, t, power, _fraction_text(value), "0"]
                for power, value in sorted(found.items())
                if value
            )
    record = {
        "couplings": len(specs),
        "coupling_powers": term_powers,
        "ket": [list(key) for key in ket],
        "vectors": len(vectors),
        "tensors": len(tensors),
        **({"cells": cells} if cell_section is None else {}),
        "born": [[b, born_index[order], grade] for b, order, grade in components],
        **({"terms": terms} if terms_sink is None else {}),
        "entries": entries,
        "outputs": [power for _component, _s, power in outputs],
        "depth": None if accuracy == "full" else _DEPTH[accuracy],
    }
    return _Counterterms(
        record,
        tuple(specs),
        tuple(
            (component, slice_.sectors[s][0], power) for component, s, power in outputs
        ),
        tuple(literal),
        cell_section,
        tuple(vectors),
    )


# Ket tensors per native cell table of ``_cell_section``: the engine keeps
# every generic (structure, basis element) overlap it forms, about 1 kB a
# cell (g g > 6g LC: 5,040 x ~14 k cells, +30 GB in one table, the export's
# peak), so the cells are formed in chunks, each on a fresh engine, and the
# chunks' sections joined (``_join_cell_sections``).
_CELL_CHUNK = 256


def _cell_section(slice_: Any, literal: Sequence[Any]) -> bytes:
    """The overlap cells of ``_counterterm_program`` as a binary cell
    section (``loop_v2::trees::binary::CellTable``): ``<b|t>`` of the literal
    Born basis with every literal ket tensor ``literal`` (the basis first),
    formed natively (``native_cells.NativeCells``, package C's engine, as
    ``native_observables._Metrics`` forms a column's) in chunks of
    ``_CELL_CHUNK`` ket tensors, never decoded to Python."""

    from dataclasses import replace

    from .assemble import _single
    from .native_cells import NativeCells

    legs = slice_.basis.legs
    count = len(slice_.basis.tensors)
    basis = replace(
        slice_.basis, tensors=tuple(_single(tensor, legs) for tensor in literal[:count])
    )
    kets = [_single(tensor, legs) for tensor in literal]
    # (A program without ket tensors, e.g. an exact colour zero's, has one
    # empty table.)
    parts = [
        bytes(NativeCells(basis).table(kets[start : start + _CELL_CHUNK]).section())
        for start in range(0, max(len(kets), 1), _CELL_CHUNK)
    ]
    return parts[0] if len(parts) == 1 else _join_cell_sections(parts)


def _join_cell_sections(parts: Sequence[bytes]) -> bytes:
    """The cell section of the concatenated rows of cell sections on one
    basis (``CellTable``'s layout: u32 version, u64 basis, u64 tensors, u64
    distinct cells each a u32 count of (i32 power, text re, text im), then
    the ids column): the distinct cells renumbered in first-seen order over
    the joined rows, as one table's section numbers them, so the result is
    that section byte for byte."""

    import struct

    import numpy as np

    def text(data: bytes, at: int) -> tuple[bytes, int]:
        (length,) = struct.unpack_from("<I", data, at)
        return data[at + 4 : at + 4 + length], at + 4 + length

    version = basis = None
    tensors = 0
    index: dict[bytes, int] = {}
    cells: list[bytes] = []
    ids = []
    for data in parts:
        part_version, part_basis, part_tensors, count = struct.unpack_from("<IQQQ", data, 0)
        at = 28
        if version is None:
            version, basis = part_version, part_basis
        elif (part_version, part_basis) != (version, basis):
            raise ValueError("cell sections of different bases or versions")
        local = []
        for _ in range(count):
            start = at
            (entries,) = struct.unpack_from("<I", data, at)
            at += 4
            for _ in range(entries):
                at += 4
                _re, at = text(data, at)
                _im, at = text(data, at)
            cell = data[start:at]
            found = index.get(cell)
            if found is None:
                found = index[cell] = len(cells)
                cells.append(cell)
            local.append(found)
        width = data[at]
        (length,) = struct.unpack_from("<Q", data, at + 1)
        dtype = "<u4" if width == 4 else "<u8"
        column = np.frombuffer(data, dtype=dtype, count=length, offset=at + 9)
        if at + 9 + length * width != len(data):
            raise ValueError("trailing bytes in a cell section")
        ids.append(np.asarray(local, dtype=np.uint64)[column])
        tensors += part_tensors
    # First-seen order over the joined ids: renumber by first occurrence.
    joined = np.concatenate(ids) if ids else np.zeros(0, dtype=np.uint64)
    _unique, first = np.unique(joined, return_index=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(cells), dtype=np.uint64)
    rank[_unique[order]] = np.arange(len(order), dtype=np.uint64)
    kept = [cells[int(i)] for i in _unique[order]]
    renumbered = rank[joined] if len(joined) else joined
    narrow = len(kept) <= 0xFFFFFFFF and (renumbered.max(initial=0) <= 0xFFFFFFFF)
    out = [struct.pack("<IQQQ", version, basis, tensors, len(kept)), *kept]
    out.append(struct.pack("<BQ", 4 if narrow else 8, len(renumbered)))
    out.append(renumbered.astype("<u4" if narrow else "<u8").tobytes())
    return b"".join(out)


@dataclass(frozen=True)
class _CountertermReferences:
    """The reference parameters of a slice's counterterm program (WP3.2
    EWI-3) on the parameter program's inputs.

    ``parameters`` maps every reference parameter of the CT model
    (``CountertermModel.coefficients``) to its coefficient-plan output
    (CT scalar, epsilon power) and whether it is the imaginary part;
    ``columns`` holds every such output's (value, active diagnostic), the
    plan's inputs replaced by the program's; ``library`` is the scalar
    library whose helper functions they call (``None`` without references).
    """

    parameters: Mapping[str, tuple[tuple[str, int], bool]]
    columns: Mapping[tuple[str, int], tuple[Any, Any]]
    library: Any

    @classmethod
    def of(
        cls, slice_: Any, index: Mapping[str, int], symbol_of: Mapping[str, Any]
    ) -> _CountertermReferences:
        from symbolica import Replacement

        model = slice_.counterterm_program.recursion.model
        if not model.coefficients:
            return cls({}, {}, None)
        plan = model.coefficient_plan
        inputs = []
        for name, symbol in zip(plan.external_names, plan.input_symbols, strict=True):
            if name not in index:
                raise NativeExportUnsupported(
                    "parameter-read",
                    f"the counterterm coefficient plan reads {name!r}, which the "
                    "tree program has not",
                )
            inputs.append(Replacement(symbol, symbol_of[name]))
        columns = {
            output: (
                expression.value.replace_multiple(inputs),
                expression.diagnostic.replace_multiple(inputs),
            )
            for output, expression in zip(plan.outputs, plan.expressions, strict=True)
        }
        parameters = {
            name: ((scalar, power), part == "im")
            for name, (scalar, power, part) in model.coefficients.items()
        }
        return cls(parameters, columns, plan.program.library)

    def part(self, name: str) -> Any:
        """The reference parameter ``name`` as a real expression: the real
        or imaginary part of its output (the scalar library's projection,
        which every carrier evaluates exactly)."""

        key, imaginary = self.parameters[name]
        projection = self.library.predicates[
            "imaginary_part" if imaginary else "real_part"
        ]
        return projection(self.columns[key][0])

    def finiteness(self, diagnostic: Any) -> Any:
        """1 for a finite active ``diagnostic``, NaN otherwise (the scalar
        library's ``equal(d, d)``): what the executor checks. The diagnostic's
        own value only marks the singularities of the active branches and
        need not be well conditioned (e.g. the electroweak helpers' 1e-10
        regulators), so it is not an output the binary64 plane application
        must reproduce."""

        return self.library.predicates["equal"](diagnostic, diagnostic)


# The parameter program's canonical stage (``assemble._canonical_stage``)
# renames its symbols in Symbolica's binary export instead of on text: the
# stage's outputs and helper bodies are saved by the wheel in one holder call
# (``Expression.save``), the export's symbol table is rewritten natively
# (``rusticol_core::loop_v2::generate::state_rename`` through the loop
# extension's ``loop_rename_export``: each renamed symbol's entry becomes its
# canonical target's) and the holder is loaded back (``Expression.load``,
# which maps the table onto the interpreter's symbols by name and normalises
# there). No expression is printed or parsed: the text round trip of
# ``_renamed_text`` cost 22 s of the electroweak 2->3 export (its 634 MB
# printed, renamed and parsed back). The renaming is ``_canonical_stage``'s
# (parameters, then the function heads without attributes, then the
# function arguments, positionally onto the canonical symbols), and the
# loaded expressions are the ones its parse gives (M-FINAL MF-RUST);
# ``_canonical_stage`` stays the oracle (``native_parameter_stage(False)``).
NATIVE_PARAMETER_STAGE = True
# Brotli quality of the transfer files (temporary: the fastest).
_TRANSFER_QUALITY = 0


def native_parameter_stage(enabled: bool) -> Any:
    """``NATIVE_PARAMETER_STAGE`` set to ``enabled`` for a ``with`` block and
    restored after it: ``native_parameter_stage(False)`` is the oracle lane."""

    from contextlib import contextmanager

    @contextmanager
    def switch():
        global NATIVE_PARAMETER_STAGE
        before = NATIVE_PARAMETER_STAGE
        NATIVE_PARAMETER_STAGE = bool(enabled)
        try:
            yield
        finally:
            NATIVE_PARAMETER_STAGE = before

    return switch()


def _parameter_stage(stage: Any) -> tuple[list[Any], list[Any], list[Any]]:
    """``assemble._canonical_stage(stage)``: outputs, parameters and function
    definitions on canonical symbols, renamed in the binary export when
    ``NATIVE_PARAMETER_STAGE`` is on."""

    import os
    import tempfile

    from pyamplicol._internal.physics.reservation import load_expression
    from pyamplicol._internal.physics.symbols import symbols

    from .assemble import _canonical_stage, _canonical_symbols, _loop_native

    if not NATIVE_PARAMETER_STAGE:
        return _canonical_stage(stage)
    parameters = list(stage.parameter_symbols)
    definitions = list(stage.symbolica_functions)
    heads = [
        function
        for function, _arguments, _body in definitions
        if not function.get_attributes()
    ]
    arguments = list(
        dict.fromkeys(
            argument for _function, items, _body in definitions for argument in items
        )
    )
    old = [*parameters, *heads, *arguments]
    renamed = dict(zip(old, _canonical_symbols(len(old)), strict=True))
    outputs = list(stage.output_expressions)
    holder = symbols.qualified("pyamplicol_v2_transfer::stage")(
        *outputs, *(body for _head, _items, body in definitions)
    )
    with tempfile.TemporaryDirectory(prefix="pyamplicol-stage-") as directory:
        before = os.path.join(directory, "stage.dat")
        after = os.path.join(directory, "renamed.dat")
        holder.save(before, _TRANSFER_QUALITY)
        _loop_native().loop_rename_export(
            before,
            after,
            [(key.get_name(), value.get_name()) for key, value in renamed.items()],
            _TRANSFER_QUALITY,
        )
        items = list(load_expression(after))
    if len(items) != len(outputs) + len(definitions):
        raise RuntimeError("the renamed parameter stage lost expressions")
    return (
        items[: len(outputs)],
        [renamed[parameter] for parameter in parameters],
        [
            (
                renamed.get(head, head),
                tuple(renamed[argument] for argument in arguments_),
                body,
            )
            for (head, arguments_, _body), body in zip(
                definitions, items[len(outputs) :], strict=True
            )
        ],
    )


def _parameter_program(
    slice_: Any,
    exporter: Any,
    trees: Any,
    couplings: Sequence[tuple[str, int]],
    masses: Sequence[tuple[int, str]],
    counterterm_couplings: Sequence[tuple[Any, ...]] = (),
    counterterm_trees: _CountertermTrees | None = None,
) -> tuple[dict[str, Any], bytes, tuple[Any, ...]]:
    """The parameter program of the native lane: its record, its saved
    exact evaluator (``loop_v2::trees`` binds a batch with it) and the key of
    each output (what the plane check's refusal names, ``_plane_applications``).

    Inputs are the tree runtime schema's external model parameters (real),
    in the schema's order. Outputs are complex: per derived model parameter
    of the tree program its definition (``TreeRows._definitions``, as
    ``TreeRows._model_values`` evaluates them in Decimal), per Born coupling
    slot (name, N_c grade) its scalar-plan coefficient, per counterterm or
    field coupling slot (name, epsilon power, N_c grade) its scalar-plan
    coefficient and the coefficient's active diagnostic (the executor checks
    it finite, as ``scalar_bindings.NativeScalarBindings`` does; the model's
    helper functions, e.g. ``cond`` and ``reglog``, are the scalar library's
    definitions), per whole-rule coefficient slot its grade expression on the
    named scalars' grade-0 coefficients (``assemble.WholeRuleTerm
    .coefficients``), per plan kernel constant its key's value (coefficient,
    exact and irrational factors, with the reading's mass flips, as
    ``reference_executor.KernelConstants`` forms it in Python) and every base
    a fractional power was distributed over (the executor checks it
    positive, as ``KernelConstants`` does). The evaluator is compiled on
    canonical symbols (``assemble._canonical_stage``): its term order does
    not depend on the process history. The counterterm program's reference
    parameters (``ct_recursion.CoefficientLowering``, WP3.2 EWI-3) are
    outputs too: per referenced CT scalar coefficient its coefficient-plan
    expression (``CountertermModel.coefficient_plan``, the helpers again the
    scalar library's functions) and its active diagnostic; a reference reads
    its real or imaginary part, as ``CountertermModel.coefficient_values``
    binds it in Python.
    """

    from symbolica import E, Expression, FunctionDefinition, Replacement

    from pyamplicol._internal.physics.symbols import symbols

    from .assemble import LAURENT_POWERS

    records = trees._records
    names = [str(r["name"]) for r in records if r["kind"] == "external_parameter"]
    # The plan's defaults are written by the function that writes a
    # specialisation guard's exact generation values, so an exact reader
    # compares one text with itself.
    from pyamplicol.models.specialization_guards import exact_generation_value

    defaults = [
        _fraction_text(exact_generation_value(r["default"]))
        for r in records
        if r["kind"] == "external_parameter"
    ]
    inputs = [
        symbols.qualified(f"pyamplicol_v2_parameters::e{i}") for i in range(len(names))
    ]
    index = {name: i for i, name in enumerate(names)}
    symbol_of = dict(zip(names, inputs, strict=True))
    outputs: list[Any] = []
    output_of: dict[Any, int] = {}

    def output(key: Any, build) -> int:
        found = output_of.get(key)
        if found is None:
            found = output_of[key] = len(outputs)
            outputs.append(build())
        return found

    # Derived model parameters, in the model's own symbols.
    model_symbols = symbols.model(slice_.compiled.name)
    externals = [
        Replacement(E(model_symbols.symbol(name).to_canonical_string()), symbol)
        for name, symbol in symbol_of.items()
    ]
    from pyamplicol.generation.progress import step

    model = []
    with step(
        "model", "Substituting the model parameters", total=len(records)
    ) as substituting:
        for done, record in enumerate(records, start=1):
            kind = record["kind"]
            if kind == "external_parameter":
                model.append(["input", index[str(record["name"])], False])
            elif kind == "derived_parameter_component":
                name = str(record["runtime_name"])
                o = output(
                    ("model", name),
                    lambda name=name: E(trees._definitions[name]).replace_multiple(
                        externals
                    ),
                )
                model.append(["output", o, record["complex_component"] == "imag"])
            else:
                raise NativeExportUnsupported(
                    "parameter-kind", f"a tree model parameter of kind {kind!r}"
                )
            substituting.update(done)
    # The counterterm program's model parameters: the model's, plus the CT
    # multiplicities and slot switches of the request (integers fixed per
    # process; every slot on, finite-only evaluations skip the pole terms)
    # and the referenced CT scalars' coefficients (per card).
    counterterm_model = []
    finite: list[int] = []
    helpers: dict[Any, Any] = {}
    ct_externals: list[Any] = []
    if counterterm_trees is not None:
        ct_rows = counterterm_trees.rows
        fixed = counterterm_trees.fixed
        with step("references", "Lowering the counterterm coefficients"):
            references = _CountertermReferences.of(slice_, index, symbol_of)
        ct_symbols = symbols.model(ct_rows.compiled.name)
        for record in ct_rows._records:
            if record["kind"] != "external_parameter":
                continue
            name = str(record["name"])
            symbol = E(ct_symbols.symbol(name).to_canonical_string())
            if name in symbol_of:
                ct_externals.append(Replacement(symbol, symbol_of[name]))
            elif name in fixed:
                ct_externals.append(Replacement(symbol, Expression.num(fixed[name])))
            elif name in references.parameters:
                ct_externals.append(Replacement(symbol, references.part(name)))
            else:
                raise NativeExportUnsupported(
                    "parameter-read",
                    f"the counterterm program reads {name!r}, which the trees have not",
                )
        for record in ct_rows._records:
            kind = record["kind"]
            if kind == "external_parameter":
                name = str(record["name"])
                if name in index:
                    counterterm_model.append(["input", index[name], False])
                    continue
                if name in references.parameters:
                    key, imaginary = references.parameters[name]
                    value, diagnostic = references.columns[key]
                    o = output(("ct-reference", key), lambda v=value: v)
                    counterterm_model.append(["output", o, imaginary])
                    if diagnostic != 0:
                        finite.append(
                            output(
                                ("ct-reference-diagnostic", key),
                                lambda d=diagnostic: references.finiteness(d),
                            )
                        )
                    continue
                o = output(("ct-fixed", name), lambda v=fixed[name]: Expression.num(v))
                counterterm_model.append(["output", o, False])
            elif kind == "derived_parameter_component":
                name = str(record["runtime_name"])
                o = output(
                    ("ct-model", name),
                    lambda name=name: E(ct_rows._definitions[name]).replace_multiple(
                        ct_externals
                    ),
                )
                counterterm_model.append(
                    ["output", o, record["complex_component"] == "imag"]
                )
            else:
                raise NativeExportUnsupported(
                    "parameter-kind",
                    f"a counterterm program model parameter of kind {kind!r}",
                )

    # Born couplings per N_c grade, from the slice's scalar plans (the Born's
    # and the others', their columns concatenated in the layout).
    plans, layout = slice_._scalar_plan(LAURENT_POWERS)
    located = [
        (p, column)
        for p, plan in enumerate(plans)
        for column in range(len(plan.expressions))
    ]
    plan_inputs = []
    for plan in plans:
        replacements = []
        for name, symbol in zip(plan.external_names, plan.input_symbols, strict=True):
            if name not in index:
                raise NativeExportUnsupported(
                    "parameter-read",
                    f"the scalar plan reads {name!r}, which the tree program has not",
                )
            replacements.append(Replacement(symbol, symbol_of[name]))
        plan_inputs.append(replacements)

    # The counterterm and field couplings take MadLoop's side of every branch
    # cut whose argument is manifestly real and not manifestly non-negative,
    # as the counterterm lowering does (``ct_recursion._RealArguments``, here
    # ``signed``): such an argument is exactly on the cut at real masses
    # (the Z's (MZ^2 (MZ^2 - 4 MW^2))^(1/2) of the G_mu UFO's B0 helpers), and
    # its zero imaginary part is the sign of a negated real's, -0 in the
    # binary64 plane application and +0 in Symbolica's evaluator (the plane
    # check's real point, ``_request_points``). The projection keeps every
    # value; the arguments that are not manifestly real keep their form,
    # except that under the complex-mass scheme one real wherever some of
    # the run-time widths vanish reads its real projection when they do
    # (``_RealArguments.zero_width_cases``: its exactly zero imaginary part
    # may come out as a rounding residue of either sign otherwise, CM01 at
    # WZ = WT = 0 with WW != 0).
    sides: dict[int, Any] = {}
    from ..model_cms import scheme_metadata

    scheme = scheme_metadata(slice_.compiled) or {}
    width_names = set(scheme.get("widths", {}).values())

    def madloop_side(p: int, value: Any) -> Any:
        found = sides.get(p)
        if found is None:
            from .ct_recursion import _RealArguments

            plan = plans[p]
            reals = {
                symbol
                for symbol, kind in zip(
                    plan.input_symbols, plan.external_types, strict=True
                )
                if kind == "real"
            }
            widths = [
                symbol
                for symbol, name in zip(
                    plan.input_symbols, plan.external_names, strict=True
                )
                if name in width_names and symbol in reals
            ]
            found = sides[p] = _RealArguments(
                reals, plan.program.library, signed=True, widths=widths
            )
        return found(value)

    def column_value(
        column: int, diagnostic: bool = False, counterterm: bool = False
    ) -> Any:
        """A scalar-plan column (or its diagnostic) on the program's inputs;
        a counterterm or field coupling's on MadLoop's side of its cuts."""

        p, local = located[column]
        expression = plans[p].expressions[local]
        value = expression.diagnostic if diagnostic else expression.value
        if counterterm:
            value = madloop_side(p, value)
        return value.replace_multiple(plan_inputs[p])

    coupling_outputs = []
    for name, grade in couplings:
        (column,) = [c for degree, c in layout[(name, 0)] if degree == grade]
        coupling_outputs.append(
            output(
                ("coupling", name, grade), lambda column=column: column_value(column)
            )
        )

    # Counterterm and field couplings per epsilon power and N_c grade; they
    # may read the renormalisation scale (one value per point).
    counterterm_outputs = []
    used: set[int] = set()

    def scalar(name: str, power: int, grade: int) -> Any:
        """The scalar-plan coefficient on the program's inputs (and its
        diagnostic, checked finite)."""

        (column,) = [c for degree, c in layout[(name, power)] if degree == grade]
        p, local = located[column]
        used.add(p)
        if plans[p].expressions[local].diagnostic != 0:
            finite.append(
                output(
                    ("diagnostic", name, power, grade),
                    lambda column=column: column_value(
                        column, diagnostic=True, counterterm=True
                    ),
                )
            )
        return column_value(column, counterterm=True)

    every_input = [item for replacements in plan_inputs for item in replacements]
    for slot in counterterm_couplings:
        if slot[0] == "scalar":
            _kind, name, power, grade = slot
            value = scalar(name, power, grade)
            counterterm_outputs.append(
                output(("counterterm", name, power, grade), lambda v=value: v)
            )
            continue
        if slot[0] == "scaled":
            _kind, name, power, grade, scale = slot
            value = scalar(name, power, grade)
            counterterm_outputs.append(
                output(
                    ("scaled", name, power, grade, scale),
                    lambda v=value, scale=scale: (
                        v
                        * _line_factor(
                            cast(_CountertermTrees, counterterm_trees).rows.compiled,
                            scale,
                            ct_externals,
                        )
                    ),
                )
            )
            continue
        _kind, degree, coefficient, scalars = slot
        bound = coefficient.replace_multiple(
            [
                Replacement(symbols.qualified(f"UFO::{name}"), scalar(name, 0, 0))
                for name in scalars
            ]
        )
        counterterm_outputs.append(
            output(
                ("whole", degree, coefficient.to_canonical_string(), scalars),
                lambda v=bound: v.replace_multiple(every_input),
            )
        )

    # The scalar library's helper functions (e.g. ``cond``, ``reglog``, the
    # UFO function library's ``complexconjugate`` and ``re``), each library
    # registered whole (a body may call another helper): here the libraries
    # of the plans the counterterm and field couplings read and the CT
    # references' library. The Born couplings call helpers too (G_mu's re()
    # through Gfbar, a CKM coupling's complexconjugate), and a program
    # without counterterm or field slots (the certified-scaleless companion,
    # exported without counterterms) reads no plan here: the libraries its
    # outputs call are registered once every output exists, below.
    def register(library: Any) -> None:
        for head, body in library._bodies.items():
            if helpers.setdefault(head, body) != body:
                raise ValueError(f"the scalar plans define {head!r} differently")

    libraries = [plans[p].program.library for p in sorted(used)]
    if counterterm_trees is not None and references.library is not None:
        libraries.append(references.library)
    for library in libraries:
        register(library)

    # Derived model parameters (internal), on the program's inputs.
    derived = {
        record.name
        for record in slice_.compiled.ir.parameters
        if record.nature == "internal"
    }
    derived_values: dict[str, Any] = {}

    def derived_value(name: str) -> Any:
        if name not in derived_values:
            derived_values[name] = _derived_parameter(
                slice_.compiled, name, index, externals
            )
        return derived_values[name]

    # Plan kernel constants (a loop propagator's kernel reads its mass, a
    # derived one on the inputs as the plan masses below).
    def base(factor: Any, flips: Mapping[str, int]) -> Any:
        kind, value = factor
        if kind == "param":
            if value in index:
                return symbol_of[value] * flips.get(value, 1)
            if value in derived:
                return derived_value(value) * flips.get(value, 1)
            raise NativeExportUnsupported(
                "parameter-read",
                f"a kernel constant reads {value!r}, which is no model parameter",
            )
        if kind == "prime":
            return Expression.num(int(value))
        if kind == "pi":
            return Expression.PI
        text, pairs = value
        return E(text).replace_multiple(
            [
                Replacement(E(symbol), base(("param", name), flips))
                for symbol, name in pairs
            ]
        )

    def power(factor: Any, exponent: Fraction, flips: Mapping[str, int]) -> Any:
        return base(factor, flips) ** E(f"{exponent.numerator}/{exponent.denominator}")

    constants, positive = [], []
    for key, flips in exporter.constants:
        coefficient, exact_factors, irrational, bases = key
        signs = dict(flips)

        def build(
            coefficient=coefficient,
            exact_factors=exact_factors,
            irrational=irrational,
            signs=signs,
        ):
            real, imag = coefficient
            value = (
                E(_fraction_text(Fraction(real)))
                + E(_fraction_text(Fraction(imag))) * Expression.I
            )
            for factor, exponent in exact_factors:
                value = value * power(factor, Fraction(exponent), signs)
            for factor, exponent in irrational:
                value = value * power(factor, Fraction(exponent), signs)
            return value

        constants.append(output(("constant", key, flips), build))
        for factor in bases:
            positive.append(
                output(
                    ("positive", factor, flips),
                    lambda factor=factor, signs=signs: base(factor, signs),
                )
            )
    # Masses: external spinors and loop propagators. A mass that is an
    # external parameter is exact (an input); one that is a derived model
    # parameter (loop_sm's MW: irrational) is a carrier output of the
    # program on the inputs, checked real and positive per point, which the
    # native binder reads exactly (its carrier value's rational): its legs'
    # invariants and its propagators take its square, the value its sources
    # take (DESIGN §11.1), as ``assemble._model_masses`` binds them. A loop
    # propagator's mass of complex type (a complex-mass scheme's pole mass,
    # sqrt(M^2 - i M Gamma) of MG5_aMC's ``CMASS_<M>``) is such an output too,
    # bound to the square of its carrier value's exact complex rational
    # (``["complex", o]``, not checked real); an external leg's mass stays
    # real and positive (stable external states).
    exact_masses, derived_masses = [], []
    complex_types = {
        record.name
        for record in slice_.compiled.ir.parameters
        if record.nature == "internal" and record.parameter_type == "complex"
    }

    def derived_mass(name: str, complex_value: bool = False) -> int:
        o = output(("derived-mass", name), lambda name=name: derived_value(name))
        if not complex_value:
            positive.append(o)
        return o

    for pdg, name in masses:
        if name in index:
            exact_masses.append([int(pdg), index[name]])
        elif name in derived:
            derived_masses.append([int(pdg), derived_mass(name)])
        else:
            raise NativeExportUnsupported(
                "mass-parameter", f"the external mass {name!r} is no model parameter"
            )
    plan_masses: list[Any] = []
    for mass in exporter.masses:
        if mass.massless:
            plan_masses.append(None)
        elif mass.mass in index:
            plan_masses.append(index[mass.mass])
        elif mass.mass in complex_types:
            plan_masses.append(["complex", derived_mass(mass.mass, True)])
        elif mass.mass in derived:
            plan_masses.append(["output", derived_mass(mass.mass)])
        else:
            raise NativeExportUnsupported(
                "mass-parameter", f"the loop mass {mass.mass!r} is no model parameter"
            )
    # Tagged on-shell external photons of an electroweak request couple with
    # alpha(0) (WP3.2 EWI-6b, ``LoopSlice.external_photons``: the tagged legs
    # only since MS-PHOTON; no record without a tagged photon): the output
    # alpha(0) / alpha, with alpha the photon couplings' (``poles.qed_coupling``,
    # as ``_PointEvaluation._qed_alpha`` evaluates it) and 1/alpha(0) the
    # model's adjustable parameter (an input; added when the trees do not
    # read it). The native trees scale every source of those legs by its
    # square root (``loop_v2::trees``, ``ParameterFile::photons``), so every
    # output takes (alpha(0) / alpha)^n, as the Python lane's scaled average
    # gives it; the conversion term is a field insertion of the photon legs
    # (``assemble._alpha0_field_rules``), exported as every field coupling.
    photons = getattr(slice_, "external_photons", None)
    photon_record = None
    if photons is not None and photons.conversion is not None:
        from .ew_policy import is_photon
        from .poles import qed_coupling

        compiled = slice_.compiled
        by_name = {record.name: record for record in compiled.ir.parameters}
        fixed_values = slice_.request.fixed_parameters
        coupling = qed_coupling(
            compiled, lambda record: is_photon(record, by_name, fixed_values)
        )
        if coupling is None:
            # The generation refuses such a request (``ew_policy``).
            raise ValueError("on-shell external photons without a QED coupling")
        for name in (photons.alpha0_inverse, *(name for _s, name in coupling[1])):
            if name not in index:
                index[name] = len(names)
                names.append(name)
                defaults.append(
                    _fraction_text(exact_generation_value(compiled.parameter_defaults[name][0]))
                )
                symbol = symbols.qualified(f"pyamplicol_v2_parameters::e{len(inputs)}")
                inputs.append(symbol)
                symbol_of[name] = symbol

        def photon_ratio() -> Any:
            value = 1 / (
                symbol_of[photons.alpha0_inverse] * base(("expr", coupling), {})
            )
            if value.contains(Expression.I):
                # A complex-mass scheme's alpha (complex pole masses, real
                # by construction, e.g. the G_mu UFO's Gfbar, up to the
                # carrier's rounding): its real part, as MG5_aMC assigns the
                # tagged photons' rescaling to a double-precision function
                # (``rescale_alpha_tagged.inc``).
                value = plans[0].program.library.predicates["real_part"](value)
            return value

        ratio = output(("photon-ratio", photons.alpha0_inverse), photon_ratio)
        positive.append(ratio)
        photon_record = [ratio, sorted(int(leg) for leg in photons.legs)]
    # Every plan library (each distinct one, in plan order) of which an
    # output calls a helper that is not registered yet (the outputs' symbols,
    # function heads included): registered whole, under the same rule.
    # Digest-neutral: a program that compiled without this has no output
    # calling an unregistered helper (Symbolica refuses one), so no library
    # qualifies there and its helpers, hence every byte, stay as they were.
    distinct = {id(plan.program.library): plan.program.library for plan in plans}
    pending = [
        library
        for library in distinct.values()
        if any(head not in helpers for head in library._bodies)
    ]
    if pending:
        called = {symbol for value in outputs for symbol in value.get_all_symbols(True)}
        for library in pending:
            if any(head in called and head not in helpers for head in library._bodies):
                register(library)
    # The helpers in the order of their names, not the library's (which
    # follows the model's function bindings: a model compiled from its UFO
    # source and the same model read from the cache list them in different
    # orders), so their canonical names and the saved state do not depend on
    # how the model was obtained. (The scalar predicates the program keeps
    # by name are aligned when created, ``scalar_frontend.scalar_predicates``.)
    with step("transfer", "Transferring the parameter expressions"):
        canonical, parameters, functions = _parameter_stage(
            SimpleNamespace(
                output_expressions=outputs,
                parameter_symbols=inputs,
                symbolica_functions=[
                    (head, tuple(arguments), body)
                    for head, (arguments, body) in sorted(
                        helpers.items(), key=lambda item: item[0].to_canonical_string()
                    )
                ],
            )
        )
    # Helper calls stay calls, as in the scalar library's own evaluator.
    with step(
        "evaluator",
        "Building the parameter evaluator (Symbolica)",
        details={"output_count": len(canonical)},
    ):
        evaluator = Expression.evaluator_multiple(
            canonical,
            parameters,
            functions=[
                FunctionDefinition(head, list(arguments), body, inlining="never")
                for head, arguments, body in functions
            ],
            jit_compile=False,
        )
    scale = index.get(slice_.scale_parameter)
    guards = _counterterm_guards(
        slice_, inputs, index, scale, externals, helpers, derived_value
    )
    record = {
        "names": names,
        "defaults": defaults,
        # The renormalisation scale's parameter: sqrt(mu_R^2) per point.
        "scale": scale,
        # Every output that depends on it (genericity audit 2, m3): the
        # runtime partitions a batch by mu_R^2 when a Born coupling, kernel
        # constant or mass is among them (a running-coupling or MSbar-mass
        # model; the usual NLO models' scale enters the counterterms only).
        "scale_outputs": _scale_outputs(
            outputs,
            output_of,
            None if scale is None else inputs[scale],
            (
                trees.compiled,
                None if counterterm_trees is None else counterterm_trees.rows.compiled,
            ),
        ),
        "outputs": len(outputs),
        "model": model,
        "counterterm_model": counterterm_model,
        "couplings": coupling_outputs,
        "counterterm_couplings": counterterm_outputs,
        "finite": finite,
        "constants": constants,
        "positive": sorted(set(positive)),
        "masses": exact_masses,
        "plan_masses": plan_masses,
    }
    if derived_masses:
        # Written only when present: an older native refuses the record
        # (unknown field) instead of reading the legs as massless.
        record["derived_masses"] = derived_masses
    if photon_record is not None:
        # Likewise: an older native would leave the photons at alpha.
        record["photons"] = photon_record
    if guards is not None:
        # Likewise: an older native would serve a point on the other branch.
        record["counterterm_guards"] = guards
    keys: list[Any] = [None] * len(outputs)
    for key, index in output_of.items():
        keys[index] = key
    return record, saved_evaluator(evaluator), tuple(keys)


def _counterterm_guards(
    slice_: Any,
    inputs: Sequence[Any],
    index: Mapping[str, int],
    scale: int | None,
    externals: Sequence[Any],
    helpers: Mapping[Any, Any],
    derived_value: Any,
) -> dict[str, Any] | None:
    """The branch guards of the lowered counterterms the request reads
    (``ct_assumptions``; ``rusticol_core::loop_v2::trees::guards``), or None
    without any: per base of each assumption of the request
    (``CountertermModel.request_assumptions``) its expression in the model's
    parameters, the external parameter it is (if it is one), the inputs it
    reads and its saved exact evaluator, one output on the parameter
    program's inputs, built as the program's outputs are (derived parameters
    by their resolved definitions, the scalar library's helper functions),
    except that the renormalisation scale's input is the point's mu_R^2 (the
    value a caller gives), its parameter sqrt(mu_R^2). A guard Symbolica
    cannot build an evaluator of cannot be decided at run time: refused
    (``counterterm-parameter-branch``)."""

    import base64

    from symbolica import E, Expression, FunctionDefinition, Replacement

    from pyamplicol._internal.physics.symbols import symbols
    from pyamplicol.evaluators.symbolica_helpers import saved_evaluator

    from . import ct_assumptions
    from .refusals import LoopRequestUnsupportedValue

    program = getattr(slice_, "counterterm_program", None)
    texts = getattr(getattr(program, "recursion", None), "request_assumptions", None)
    if not texts:
        return None
    compiled = slice_.compiled
    model_symbols = symbols.model(compiled.name)
    namespace = model_symbols.symbol("X").to_canonical_string()[:-1]
    internal = {
        record.name for record in compiled.ir.parameters if record.nature == "internal"
    }
    on_inputs = list(externals)
    functions = [
        (head, tuple(arguments), body)
        for head, (arguments, body) in sorted(
            helpers.items(), key=lambda item: item[0].to_canonical_string()
        )
    ]
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    # Per guard base, its index in ``found`` (``products``).
    position: dict[str, int] = {}
    for text in texts:
        for base in ct_assumptions.bases(E(text.replace("UFO::{}::", namespace))):
            key = base.to_canonical_string()
            if key in seen:
                continue
            seen.add(key)
            position[key] = len(found)
            shown = ct_assumptions.display(base)
            read = ct_assumptions.parameters_of([base])
            try:
                guard = base.replace_multiple(
                    on_inputs
                    + [
                        Replacement(
                            E(model_symbols.symbol(name).to_canonical_string()),
                            derived_value(name),
                        )
                        for name in read
                        if name in internal
                    ]
                )
                # The rational form (the scale's input its parameter), decided
                # natively in rational arithmetic, with no Symbolica state.
                rational = _rational_form(guard, inputs)
                if scale is not None:
                    # The evaluator's scale input is mu_R^2: its parameter is
                    # the root.
                    guard = guard.replace(inputs[scale], inputs[scale] ** E("1/2"))
                reads = sorted(
                    i for i, symbol in enumerate(inputs) if guard.contains(symbol)
                )
                canonical, parameters, definitions = _parameter_stage(
                    SimpleNamespace(
                        output_expressions=[guard],
                        parameter_symbols=list(inputs),
                        symbolica_functions=functions,
                    )
                )
                evaluator = Expression.evaluator_multiple(
                    canonical,
                    parameters,
                    functions=[
                        FunctionDefinition(
                            head, list(arguments), body, inlining="never"
                        )
                        for head, arguments, body in definitions
                    ],
                    jit_compile=False,
                )
            except (NativeExportUnsupported, ValueError, TypeError) as error:
                raise LoopRequestUnsupportedValue(
                    ct_assumptions.REFUSAL_KEY,
                    f"the counterterms of the model {str(compiled.name)!r} were "
                    f"lowered with {shown} nonzero (the nonzero branch of a UFO cond "
                    "or reglog), but that condition cannot be decided at run time "
                    f"(no evaluator of it on the parameter program's inputs: {error}); "
                    "fix the parameters it reads at generation "
                    "([loop.preparation] fixed_parameters)",
                ) from error
            parameter = shown if shown in index and shown not in internal else None
            entry: dict[str, Any] = {
                "expression": shown,
                "parameter": parameter,
                "reads": reads,
                "saved": base64.b64encode(saved_evaluator(evaluator)).decode(),
            }
            if rational is not None:
                entry["rational"] = rational
            found.append(entry)
    if not found:
        return None
    # Each condition as the program computes it: the product of its guards'
    # bases to their powers (``MB^2*MU_R^-2`` of ``reglog(MB**2/MU_R**2)``).
    # A binary64 or double-double evaluation needs each power of a guard
    # that does not read the scale, and their product, in the carrier's
    # normal range, else the program's own arithmetic underflows (or
    # overflows) to the other branch or to a non-finite value: refused
    # there as undecided at the evaluation's precision
    # (``rusticol_core::loop_v2::trees::guards``).
    from symbolica import AtomType

    products: list[list[list[Any]]] = []
    for text in texts:
        product = []
        expression = E(text.replace("UFO::{}::", namespace))
        factors = (
            list(expression) if expression.get_type() == AtomType.Mul else [expression]
        )
        for factor in factors:
            base, exponent = (
                tuple(factor) if factor.get_type() == AtomType.Pow else (factor, E("1"))
            )
            index_ = position.get(base.to_canonical_string())
            if index_ is None or exponent.get_type() != AtomType.Num:
                continue
            if scale is not None and scale in found[index_]["reads"]:
                continue
            product.append([index_, str(exponent)])
        if product and product not in products:
            products.append(product)
    record: dict[str, Any] = {"model": str(compiled.name), "guards": found}
    if products:
        record["products"] = products
    return record


def _rational_form(expression: Any, inputs: Sequence[Any]) -> list[Any] | None:
    """``expression`` (on the parameter program's inputs) as a rational
    function of them, where it is one: per term of its numerator and of its
    denominator the integer coefficient (text) and the (input, power) pairs;
    None where it reads anything else (a function, a fractional power, the
    imaginary unit)."""

    try:
        function = expression.to_rational_polynomial()
    except (ValueError, TypeError):
        return None
    position = {symbol.to_canonical_string(): i for i, symbol in enumerate(inputs)}
    form = []
    for polynomial in (function.numerator(), function.denominator()):
        indices = []
        for variable in polynomial.get_variables():
            index = position.get(variable.to_canonical_string())
            if index is None:
                return None
            indices.append(index)
        form.append(
            [
                [
                    str(coefficient),
                    [
                        [indices[k], int(power)]
                        for k, power in enumerate(powers)
                        if power
                    ],
                ]
                for powers, coefficient in polynomial.coefficient_list()
            ]
        )
    return form


def _scale_outputs(
    outputs: Sequence[Any],
    keys: Mapping[Any, int],
    scale: Any,
    models: tuple[Any, Any] = (None, None),
) -> list[list[Any]]:
    """``[output index, name]`` of every parameter-program output that
    depends on the renormalisation scale's input ``scale`` (none: the program
    does not read it), by structure: the output's expression contains the
    input symbol. The outputs are on the program's input symbols (derived
    parameters and the scalar plans' coefficients substituted); the helper
    functions they call are functions of their arguments only, so a helper
    call depends on the scale exactly when an argument does. Names are the
    plane check's (``_output_label`` on the trees' and the counterterm
    program's ``models``)."""

    if scale is None:
        return []
    names = {o: _output_label(key, models) for key, o in keys.items()}
    return [
        [o, names[o]]
        for o, expression in enumerate(outputs)
        if bool(expression.contains(scale))
    ]


def _line_factor(compiled: Any, scale: str, externals: Sequence[Any]) -> Any:
    """A Weyl line's factor ``kappa`` (``ct_closure.ClosureTerm.scale``, a
    payload expression of the counterterm-lowered model, which
    ``ct_closure.model_value`` evaluates in Python) on the parameter
    program's inputs: its internal parameters resolved
    (``ct_sites.resolved_internal_parameters``), its external ones replaced
    as the counterterm program's (``externals``); one they do not bind is
    refused."""

    from symbolica import E

    from pyamplicol._internal.physics.symbols import symbols

    from .ct_sites import resolved_internal_parameters

    model_symbols = symbols.model(compiled.name)
    value = E(scale)
    for record in compiled.ir.parameters:
        payload = E(f"UFO::{{}}::{record.name}")
        if value.contains(payload):
            value = value.replace(
                payload, E(model_symbols.symbol(record.name).to_canonical_string())
            )
    value = resolved_internal_parameters(compiled, value).replace_multiple(
        list(externals)
    )
    missing = sorted(
        record.name
        for record in compiled.ir.parameters
        if value.contains(E(model_symbols.symbol(record.name).to_canonical_string()))
    )
    if missing:
        raise NativeExportUnsupported(
            "parameter-read",
            f"a Weyl line's factor reads {missing}, which the counterterm "
            "program has not",
        )
    return value


def _derived_parameter(
    compiled: Any, name: str, index: Mapping[str, int], externals: Sequence[Any]
) -> Any:
    """The derived (internal) model parameter ``name`` (a mass) on the
    parameter program's inputs: its resolved definition
    (``ct_sites.resolved_internal_parameters``: in the model's external
    parameters alone), each external parameter
    replaced by its input (``externals``); one the tree program has not is
    refused."""

    from symbolica import E

    from pyamplicol._internal.physics.symbols import symbols

    from .ct_sites import resolved_internal_parameters

    model_symbols = symbols.model(compiled.name)

    def symbol(parameter: str) -> Any:
        return E(model_symbols.symbol(parameter).to_canonical_string())

    value = resolved_internal_parameters(compiled, symbol(name))
    missing = sorted(
        record.name
        for record in compiled.ir.parameters
        if record.nature == "external"
        and record.name not in index
        and value.contains(symbol(record.name))
    )
    if missing:
        raise NativeExportUnsupported(
            "parameter-read",
            f"the mass {name!r} reads {missing}, which the tree program has not",
        )
    return value.replace_multiple(list(externals))


# ------------------------------------------------- interaction-program kernels
#
# The kernel recipe of the interaction programs, shared by the oracle
# (``_interaction_program``) and the native emission of a counterterm
# program's (``dag_input.native_interaction_program``, WP3.1 A5), so the two
# cannot drift apart.


def _kernel_symbols(name: str, count: int) -> list[Any]:
    """The formal symbols ``pyamplicol_v2_trees::<name><i>``, ``i < count``."""

    from pyamplicol._internal.physics.symbols import symbols as registry

    return [registry.qualified(f"pyamplicol_v2_trees::{name}{i}") for i in range(count)]


def _kernel_model(
    model: Any, records: Sequence[dict[str, Any]]
) -> tuple[list[Any], Any]:
    """The model block's symbols (``m<i>`` for the ``i``-th parameter
    record) and ``model`` reading its runtime parameters from them."""

    from pyamplicol.generation.stage_parameters import (
        _logical_model_parameter_symbols,
    )

    model_symbols = _kernel_symbols("m", len(records))
    return model_symbols, model.with_runtime_parameters(
        _logical_model_parameter_symbols(
            records,
            {
                str(r["name"]): sym
                for r, sym in zip(records, model_symbols, strict=True)
            },
        )
    )


def _vertex_kernel(
    model: Any, key: tuple[int, ...], coupling: Any
) -> tuple[list[Any], Sequence[Any]]:
    """The formal inputs ``[left, right, p_left, p_right]`` and the
    components (``vertex_component_expression``) of the vertex kernel
    ``key``: (vertex kind, result particle id, result chirality, left
    chirality, right chirality, left dimension, right dimension)."""

    lhs, rhs = _kernel_symbols("l", key[5]), _kernel_symbols("r", key[6])
    pl, pr = _kernel_symbols("pl", 4), _kernel_symbols("pr", 4)
    return [*lhs, *rhs, *pl, *pr], model.vertex_component_expression(
        key[0],
        lhs,
        rhs,
        result_particle_id=key[1],
        result_chirality=key[2],
        left_chirality=key[3],
        right_chirality=key[4],
        coupling=coupling,
        left_momentum=pl,
        right_momentum=pr,
    )


def _propagator_kernel(
    model: Any,
    particle_id: int,
    chirality: int,
    dimension: int,
    propagator: Mapping[str, Any],
) -> tuple[list[Any], Sequence[Any]]:
    """The formal inputs ``[value, p]`` and the components
    (``propagator_component_expression``) of a propagator kernel."""

    from pyamplicol.models._physics_ir import PropagatorIR

    value, momentum = _kernel_symbols("v", dimension), _kernel_symbols("p", 4)
    return [*value, *momentum], model.propagator_component_expression(
        particle_id,
        value,
        momentum,
        chirality=chirality,
        propagator=PropagatorIR.from_json_dict(dict(propagator)),
    )


def _saved_kernel(
    model_symbols: Sequence[Any],
    inputs: Sequence[Any],
    outputs: Sequence[Any],
    retained: Sequence[tuple[Any, Any, Any]],
) -> tuple[bytes, list[Any]]:
    """A kernel saved as an exact Symbolica evaluator, and its shape
    ``[inputs, outputs, model inputs]`` (TREE_SCHEMA 3): ``outputs`` are its
    components with the model's kernel functions inlined
    (``_specialize_stage_symbolica_functions``), ``retained`` the functions
    they still call; the evaluator reads ``inputs`` and then the model
    parameters the expressions hold (``model inputs``: their indices into
    ``model_symbols``, the model block)."""

    from symbolica import Expression, FunctionDefinition

    from .assemble import _canonical_stage

    # The kernel reads the model parameters its expressions hold, in the
    # model block's order: a counterterm program's model block holds every
    # coupling, multiplicity and slot switch of the request (160-190 at
    # six legs), a kernel a few, and each kernel row copied all of them.
    held = {
        symbol.to_canonical_string()
        for expression in (*outputs, *(body for _f, _a, body in retained))
        for symbol in expression.get_all_symbols()
    }
    model_inputs = [
        k
        for k, symbol in enumerate(model_symbols)
        if symbol.to_canonical_string() in held
    ]
    # On canonical symbols the kernel's term order, and so its binary64
    # rounding, does not depend on the symbols created earlier in the
    # interpreter (``assemble._canonical_stage``).
    canonical, parameters, functions = _canonical_stage(
        SimpleNamespace(
            output_expressions=list(outputs),
            parameter_symbols=[
                *inputs,
                *(model_symbols[k] for k in model_inputs),
            ],
            symbolica_functions=list(retained),
        )
    )
    evaluator = Expression.evaluator_multiple(
        canonical,
        parameters,
        functions=[
            FunctionDefinition(function, arguments, body, inlining="always")
            for function, arguments, body in functions
        ],
        jit_compile=False,
    )
    return saved_evaluator(evaluator), [
        len(inputs) + len(model_inputs),
        len(canonical),
        model_inputs,
    ]


def _interaction_program(
    trees: Any, slots: Sequence[Sequence[Any]] = ()
) -> tuple[dict[str, Any], tuple[bytes, ...]]:
    """The blocks DAG of ``trees`` (a ``TreeRows``) as an interaction program.

    Per runtime-schema stage, every interaction adds its exact colour weight
    times its vertex kernel, evaluated on its two input rows and momenta, to
    its result current; each output slot then copies the sum or applies the
    current's propagator kernel. Kernels are the model's own component
    expressions (``vertex_component_expression``,
    ``propagator_component_expression``, as the stage program sums them per
    current) on formal inputs ``[left, right, p_left, p_right, model]`` and
    ``[value, p, model]``, where ``model`` is the model parameters the
    kernel's expressions hold (their indices into the state's model block,
    at ``model_offset``, are the third entry of the kernel's shape), one
    per distinct shape, saved as exact Symbolica evaluators. The program's
    size is that of the DAG; the saved evaluators come first for the
    kernels, then for the propagators.

    ``slots`` is a counterterm program's slot table (``counterterm_slots``:
    per CT slot its pseudo-order, component, epsilon power and N_c grade;
    empty for the trees). The program then records per-slot reachability
    (``slot_masks``): ``masks`` lists slot sets (``masks[0]`` every slot,
    ``masks[1 + s]`` slot ``s`` alone) and each step's
    ``accumulator_masks`` the set of slots its result current reaches: a
    current with one insertion carries its slot's order and reaches that
    slot only, one without an insertion (CT = 0) feeds every slot. An
    evaluation skips every interaction and output whose current reaches no
    slot it computes (finite-only: no slot of epsilon power 0, the native
    runtime's skip). The kernels follow the shared recipe
    (``_vertex_kernel``, ``_propagator_kernel``, ``_saved_kernel``)."""

    from pyamplicol.generation.stage_parameters import (
        _model_symbolica_functions,
        _specialize_stage_symbolica_functions,
    )

    dag, schema = trees.dag, trees.schema
    model_symbols, model = _kernel_model(trees.model, trees._records)
    value_count = trees._value_count
    value_slots = {
        int(slot["value_slot_id"]): slot
        for slot in schema["value_storage"]["value_slots"]
    }
    current_slots = {
        int(slot["current_id"]): slot
        for slot in schema["current_storage"]["current_slots"]
    }
    momentum_start = {
        int(slot["momentum_mask"]): value_count + int(slot["component_start"])
        for slot in schema["momentum_slots"]
    }
    saved: dict[str, list[bytes]] = {"kernels": [], "propagators": []}
    shapes: dict[str, list[list[Any]]] = {"kernels": [], "propagators": []}
    ids: dict[tuple, int] = {}

    def compile_kernel(kind: str, key: tuple, build) -> int:
        found = ids.get((kind, key))
        if found is not None:
            return found
        inputs, components = build()
        # The model's kernel functions materialise with their first use.
        outputs, retained = _specialize_stage_symbolica_functions(
            list(components), _model_symbolica_functions(model)
        )
        kernel, shape = _saved_kernel(model_symbols, inputs, outputs, retained)
        found = ids[(kind, key)] = len(saved[kind])
        saved[kind].append(kernel)
        shapes[kind].append(shape)
        return found

    # Per current: (particle id, chirality, dimension) and its momentum
    # start; per stored colour weight: its exact (real, imaginary) texts. A
    # program repeats them for most of its interactions (g g > g g g g's
    # counterterm program: 0.5 M interactions, a handful of weights).
    current_keys: dict[int, tuple[int, int, int]] = {}
    momenta: dict[int, int] = {}
    weight_texts: dict[tuple[float, float], tuple[str, str]] = {}

    def current_key(current_id: int) -> tuple[int, int, int]:
        found = current_keys.get(current_id)
        if found is None:
            current = dag.currents[current_id]
            found = current_keys[current_id] = (
                int(current.index.particle_id),
                int(current.index.chirality),
                int(current.dimension),
            )
        return found

    def momentum_of(current_id: int) -> int:
        found = momenta.get(current_id)
        if found is None:
            mask = dag.currents[current_id].index.momentum_mask
            found = momenta[current_id] = momentum_start[mask]
        return found

    slot_of = {str(slot[0]): s for s, slot in enumerate(slots)}
    current_masks: dict[int, int] = {}

    def mask_of(current_id: int) -> int:
        """The current's ``masks`` index (``slot_masks``)."""

        found = current_masks.get(current_id)
        if found is None:
            found = current_masks[current_id] = slot_masks(
                dag.currents[current_id].index.coupling_orders, slot_of
            )
        return found

    def weight_text(color_weight: tuple[float, float]) -> tuple[str, str]:
        found = weight_texts.get(color_weight)
        if found is None:
            weight = _exact_weight(complex(*color_weight))
            found = (_fraction_text(weight.real), _fraction_text(weight.imag))
            # Equal binary64 pairs (0.0 and -0.0 included) give equal texts.
            weight_texts[color_weight] = found
        return found

    def vertex(interaction: Any) -> int:
        left_key = current_key(interaction.left_id)
        right_key = current_key(interaction.right_id)
        result_key = current_key(interaction.result_id)
        key = (
            int(interaction.vertex_kind),
            result_key[0],
            result_key[1],
            left_key[1],
            right_key[1],
            left_key[2],
            right_key[2],
        )
        found = ids.get(("kernels", key))
        if found is not None:
            return found
        return compile_kernel(
            "kernels", key, lambda: _vertex_kernel(model, key, interaction.coupling)
        )

    def propagator(current_id: int, slot: Mapping[str, Any]) -> int:
        current = current_slots[current_id]
        dimension = int(current["dimension"])
        key = (
            int(current["particle_id"]),
            int(current["chirality"]),
            dimension,
            json.dumps(slot["propagator"], sort_keys=True),
        )

        return compile_kernel(
            "propagators",
            key,
            lambda: _propagator_kernel(
                model, key[0], key[1], dimension, slot["propagator"]
            ),
        )

    steps = []
    for stage in schema["stages"]:
        if not stage.get("interactions_compacted"):
            raise ValueError("native trees read compacted runtime stages only")
        inputs = {
            int(value_slots[int(slot)]["current_id"]): value_slots[int(slot)]
            for slot in stage["input_value_slot_ids"]
        }
        accumulators: dict[int, int] = {}
        dimensions: list[int] = []
        for current in sorted(
            {
                int(value_slots[int(slot)]["current_id"])
                for slot in stage["output_value_slot_ids"]
            }
        ):
            accumulators[current] = len(dimensions)
            dimensions.append(int(current_slots[current]["dimension"]))
        rows = []
        for item in stage["interaction_ids"]:
            interaction = dag.interactions[int(item)]
            if complex(*interaction.evaluation_factor) == 0j:
                continue  # a certified zero attachment (as the stage program)
            left, right = inputs[interaction.left_id], inputs[interaction.right_id]
            real, imag = weight_text(tuple(interaction.color_weight))
            rows.append(
                [
                    vertex(interaction),
                    int(left["component_start"]),
                    int(left["dimension"]),
                    int(right["component_start"]),
                    int(right["dimension"]),
                    momentum_of(interaction.left_id),
                    momentum_of(interaction.right_id),
                    accumulators[int(interaction.result_id)],
                    real,
                    imag,
                ]
            )
        outputs = []
        for slot_id in stage["output_value_slot_ids"]:
            slot = value_slots[int(slot_id)]
            current = int(slot["current_id"])
            variant = str(slot["variant"])
            if variant not in ("propagated", "unpropagated"):
                raise ValueError(f"a stage output of variant {variant!r}")
            outputs.append(
                [
                    accumulators[current],
                    propagator(current, slot) if variant == "propagated" else -1,
                    momentum_start[int(current_slots[current]["momentum_mask"])],
                    int(slot["component_start"]),
                    int(slot["dimension"]),
                ]
            )
        step = {"interactions": rows, "accumulators": dimensions, "outputs": outputs}
        if slots:
            step["accumulator_masks"] = [mask_of(current) for current in accumulators]
        steps.append(step)
    program = {
        "kernels": shapes["kernels"],
        "propagators": shapes["propagators"],
        "steps": steps,
    }
    if slots:
        program["masks"] = slot_mask_table(len(slots))
    return program, (*saved["kernels"], *saved["propagators"])


def counterterm_slots(recursion: Any) -> list[list[Any]]:
    """The slot table of a counterterm program (``ct_recursion.
    CountertermRecursion.slots``, sorted): per CT slot its pseudo-order
    (``counterterm_slot_order``), component, epsilon power and N_c grade.
    Slot ``s`` of the program's ``masks`` is entry ``s``."""

    from pyamplicol.models.loading import counterterm_slot_order

    return [
        [counterterm_slot_order(*slot), str(slot[0]), int(slot[1]), int(slot[2])]
        for slot in recursion.slots
    ]


def slot_mask_table(count: int) -> list[list[int]]:
    """The slot sets of a counterterm program with ``count`` slots: every
    slot (index 0, the currents without an insertion), then each slot alone
    (index ``1 + s``)."""

    return [list(range(count)), *([s] for s in range(count))]


def slot_masks(orders: Any, slot_of: Mapping[str, int]) -> int:
    """The ``slot_mask_table`` index of a current with coupling ``orders``:
    its one insertion's slot, or every slot without an insertion. A current
    with insertions of two slots is refused (the program inserts exactly
    one counterterm)."""

    found = {slot_of[name] for name, power in orders if power and name in slot_of}
    if len(found) > 1:
        raise ValueError("a counterterm program current carries two slot orders")
    return 0 if not found else 1 + found.pop()


# ---------------------------------------------------------------- pruning


def prune_program(
    program: dict[str, Any],
    saved: Sequence[bytes],
    ct_saved: Sequence[bytes],
    *,
    keep_kets: bool = False,
    sections: dict[str, bytes] | None = None,
) -> tuple[dict[str, Any], tuple[bytes, ...], tuple[bytes, ...]]:
    """``program`` without the work no output of it reads; with the saved
    kernel evaluators ``saved`` (the trees') and ``ct_saved`` (the
    counterterm program's) of the kernels it still uses. ``program`` is
    pruned in place (``export_trees`` builds it for this call) and returned.

    1. **Counterterm ket components** no interference reads
       (``_live_ket``: at leading and next-to-leading colour every
       component whose N_c powers lie below the kept ones; at any accuracy
       a ket tensor without an overlap cell): their contributions leave the
       closure terms, and terms without contributions leave the closure.
    2. **Currents** no closure term (Born or counterterm, with their input
       layouts) and no plan block row reads, also through other currents:
       their interactions and output slots leave both interaction programs
       (``_prune_interactions``), then the kernels no interaction uses.

    Every value the executor returns is bitwise unchanged: a dropped ket
    component meets only zero metric cells (it adds ``0 * value``), every
    kept current sums the same interactions in the same order (kernel
    groups keep their order, kernel rows are independent), and the kept
    terms add their kept contributions in the same order. Only the work
    shrinks: at leading colour the counterterm program's N_c-graded slots
    that the projection drops (design §7.5).

    One linear pass over the program: a closure block's rows are read up to
    the widest slot of any term on it, marked once per block and Born row
    (not per term), and the interactions are filtered and renumbered
    without copies, so the pass costs a small fraction of the export
    (design §7.5, Table 7.5c).

    ``sections`` (``NATIVE_SECTIONS``) holds the arrays the program omits:
    the counterterm overlap cells (``CELLS``) are read from their table and
    the counterterm program's steps (``COUNTERTERM_STEPS``) pruned natively
    (``tree_steps_prune``), the section replaced in place."""

    sections = {} if sections is None else sections
    counterterms = program.get("counterterms")
    if counterterms is not None and not keep_kets:
        # With stored observable columns (``keep_kets``) every ket component
        # stays: a component the inclusive metric does not read can enter a
        # colour history's interference.
        _prune_counterterm_terms(counterterms, sections.get(CELLS), sections)
    state_size = int(program["state_size"])
    ct = program.get("counterterm_trees")
    offset = state_size if ct is None else int(ct["offset"])
    tree_live = bytearray(state_size)
    ct_live = bytearray(0 if ct is None else int(ct["state_size"]))

    def read(start: int, length: int) -> None:
        if start < offset:
            _mark(tree_live, start, length)
        else:
            _mark(ct_live, start - offset, length)

    for start, size, _sign in program["block_rows"]:
        read(int(start), int(size))
    for row, start, _sign in program.get("block_row_terms", ()):
        read(int(start), int(program["block_rows"][int(row)][1]))
    # Per closure block the widest prefix of its rows a term reads: per
    # layout the width of each slot (its largest current component + 1).
    born_blocks = program["born"]["blocks"]
    widths = []
    for layout in program["layouts"]:
        found: list[int] = []
        for kind, slot, component in layout:
            if kind != "current":
                continue
            if len(found) <= slot:
                found.extend([0] * (slot + 1 - len(found)))
            found[slot] = max(found[slot], int(component) + 1)
        widths.append(found)
    block_width = [0] * len(born_blocks)
    terms = program["born"]["terms"]
    if counterterms is not None and COUNTERTERM_TERMS in sections:
        # The counterterm closure terms as their section (``export_trees``).
        block_width = list(
            _native().tree_terms_block_widths(
                sections[COUNTERTERM_TERMS], widths, len(born_blocks)
            )
        )
    elif counterterms is not None:
        terms = [*terms, *counterterms["terms"]]
    for term in terms:
        blocks = term["blocks"]
        layout = widths[term["layout"]]
        if len(layout) > len(blocks):
            raise ValueError("a closure term's layout reads a slot it has no block for")
        for block, width in zip(blocks, layout, strict=False):
            if width > block_width[block]:
                block_width[block] = width
    for block, width in enumerate(block_width):
        if width:
            for start in born_blocks[block]:
                if start is not None:
                    read(start, width)
    tree_count = len(program["interactions"]["kernels"]) + len(
        program["interactions"]["propagators"]
    )
    if len(saved) != tree_count:
        raise ValueError("the trees' saved kernels and their program differ")
    if TREE_STEPS in sections:
        saved = _prune_step_section(
            program["interactions"], tuple(saved), tree_live, sections, TREE_STEPS
        )
    else:
        saved = _prune_interactions(program["interactions"], tuple(saved), tree_live)
    if ct is not None and COUNTERTERM_STEPS in sections:
        ct_saved = _prune_step_section(
            ct["interactions"], tuple(ct_saved), ct_live, sections, COUNTERTERM_STEPS
        )
    elif ct is not None:
        ct_saved = _prune_interactions(ct["interactions"], tuple(ct_saved), ct_live)
    return program, tuple(saved), tuple(ct_saved)


def _prune_step_section(
    interactions: dict[str, Any],
    saved: tuple[bytes, ...],
    live: bytearray,
    sections: dict[str, bytes],
    name: str,
) -> tuple[bytes, ...]:
    """``_prune_interactions`` of an interaction program whose steps are the
    binary section ``sections[name]`` (pruned natively, ``tree_steps_prune``,
    and replaced): the kernel shapes and saved evaluators kept as there."""

    vertex_kernels = len(interactions["kernels"])
    found = _native().tree_steps_prune(
        sections[name], live, vertex_kernels, len(interactions["propagators"])
    )
    if found is None:
        return saved
    section, used, propagators = found
    sections[name] = bytes(section)
    interactions["kernels"] = [interactions["kernels"][k] for k in used]
    interactions["propagators"] = [interactions["propagators"][p] for p in propagators]
    return (
        *(saved[k] for k in used),
        *(saved[vertex_kernels + p] for p in propagators),
    )


def _mark(live: bytearray, start: int, length: int) -> None:
    """Mark state components ``start .. start + length`` of ``live``."""

    if start < 0 or start + length > len(live):
        raise ValueError("a tree program read lies outside its state")
    live[start : start + length] = b"\x01" * length


class _Ones(dict[int, bytes]):
    """``b"\\x01" * n`` per length ``n``, built once."""

    def __missing__(self, length: int) -> bytes:
        found = self[length] = b"\x01" * length
        return found


def _kept_exponent(exponent: int, degree: int | None, depth: int | None) -> bool:
    """``loop_v2::interference::kept``: whether a cell of N_c exponent
    ``exponent`` survives the projection of a sector of degree ``degree``
    (``depth`` None: full colour; 0: LC; 2: NLC)."""

    if depth is None:
        return True
    return degree is not None and degree - depth <= exponent <= degree


def _live_ket(record: Mapping[str, Any]) -> list[bool]:
    """Per ket component (tensor ``t``, vector, N_c power ``q``) of a
    counterterm record whether an interference can read it: an entry of its
    vector (bra order, grade ``g``, degree ``P``), a Born component (basis
    element ``b``, power ``p``) of that order and an overlap cell
    ``<b|t>`` of power ``n`` that the projection keeps at ``n + p + q + g``
    (``loop_v2::interference``). Any other component meets only zero metric
    cells. Conservative: cells that cancel in a class count as kept."""

    bra: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for b, order, power in record["born"]:
        bra[int(order)].add((int(b), int(power)))
    cells: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    for b, t, power, _real, _imag in record["cells"]:
        cells[int(t)][int(b)].add(int(power))
    entries: dict[int, set[tuple[int, int, int | None]]] = defaultdict(set)
    for kind, order, vector, _coupling, grade, _output, degree in record["entries"]:
        if kind == "vector":
            entries[int(vector)].add((int(order), int(grade), degree))
    depth = record["depth"]
    # Per (tensor, vector) the distinct (n + p + g, P) of its cells.
    exponents: dict[tuple[int, int], set[tuple[int, int | None]]] = {}
    live = []
    for t, vector, q in record["ket"]:
        key = (int(t), int(vector))
        found = exponents.get(key)
        if found is None:
            overlaps = cells.get(key[0], {})
            found = exponents[key] = {
                (n + p + grade, degree)
                for order, grade, degree in entries.get(key[1], ())
                for b, p in bra.get(order, ())
                for n in overlaps.get(b, ())
            }
        live.append(
            any(
                _kept_exponent(exponent + int(q), degree, depth)
                for exponent, degree in found
            )
        )
    return live


def _prune_counterterm_terms(
    record: dict[str, Any],
    cells: bytes | None = None,
    sections: dict[str, bytes] | None = None,
) -> None:
    """Drop from ``record`` (in place) the ket components no interference
    reads (``_live_ket``; with ``cells``, the record's overlap cells as a
    binary section, its native twin), their contributions and the terms
    left without any; unchanged if every component is read. Terms held as
    ``sections[COUNTERTERM_TERMS]`` are pruned there (``tree_terms_prune_ket``,
    the same rule)."""

    if cells is None:
        live = _live_ket(record)
    else:
        live = list(
            _native().tree_cells_live_ket(
                cells,
                [tuple(x) for x in record["born"]],
                [tuple(x) for x in record["entries"]],
                [tuple(x) for x in record["ket"]],
                record["depth"],
            )
        )
    if sections is not None and COUNTERTERM_TERMS in sections:
        sections[COUNTERTERM_TERMS] = bytes(
            _native().tree_terms_prune_ket(
                sections[COUNTERTERM_TERMS], [bool(x) for x in live]
            )
        )
        record["ket"] = [
            c for c, alive in zip(record["ket"], live, strict=True) if alive
        ]
        return
    if all(live) and all(term["contributions"] for term in record["terms"]):
        return
    index = [-1] * len(live)
    ket = []
    for k, (component, alive) in enumerate(zip(record["ket"], live, strict=True)):
        if alive:
            index[k] = len(ket)
            ket.append(component)
    terms = []
    for term in record["terms"]:
        contributions = [
            [coupling, index[component], weight]
            for coupling, component, weight in term["contributions"]
            if index[component] >= 0
        ]
        if contributions:
            term["contributions"] = contributions
            terms.append(term)
    record["ket"] = ket
    record["terms"] = terms


def _prune_interactions(
    interactions: dict[str, Any], saved: tuple[bytes, ...], live: bytearray
) -> tuple[bytes, ...]:
    """Drop from an interaction program (``_interaction_program``; in place)
    the outputs no state component marked in ``live`` (the program's
    readers' reads; marked further here) needs, directly or through the
    interactions of the outputs it needs; per step only the accumulators of
    kept outputs and their interactions stay, then only the kernels and
    propagators they use: their saved evaluators (``saved``: kernels, then
    propagators) are returned. Unchanged if a state component is the output
    of two slots (each is written once)."""

    steps = interactions["steps"]
    size = len(live)
    written = bytearray(size)
    for step in steps:
        for _accumulator, _propagator, _momentum, start, dimension in step["outputs"]:
            if written.find(1, start, start + dimension) >= 0:
                return saved
            _mark(written, start, dimension)
    # Backward: a step's outputs that a later reader reads, then the
    # interactions summed into their accumulators, whose inputs are read
    # (marked in place: a read past the state would grow ``live``).
    ones = _Ones()
    kept: list[tuple[list[int], list[int]]] = [([], [])] * len(steps)
    for index in reversed(range(len(steps))):
        step = steps[index]
        outputs = [
            k
            for k, (_a, _p, _m, start, dimension) in enumerate(step["outputs"])
            if live.find(1, start, start + dimension) >= 0
        ]
        wanted = bytearray(len(step["accumulators"]))
        for k in outputs:
            wanted[step["outputs"][k][0]] = 1
        interaction_rows = step["interactions"]
        rows = [k for k, row in enumerate(interaction_rows) if wanted[row[7]]]
        for k in rows:
            row = interaction_rows[k]
            live[row[1] : row[1] + row[2]] = ones[row[2]]
            live[row[3] : row[3] + row[4]] = ones[row[4]]
        kept[index] = (rows, outputs)
    if len(live) != size:
        raise ValueError("an interaction reads a current outside its state")
    vertex_kernels = len(interactions["kernels"])
    used = sorted(
        {
            row[0]
            for step, (rows, _outputs) in zip(steps, kept, strict=True)
            for row in (step["interactions"][k] for k in rows)
        }
    )
    propagators = sorted(
        {
            output[1]
            for step, (_rows, outputs) in zip(steps, kept, strict=True)
            for output in (step["outputs"][k] for k in outputs)
            if output[1] >= 0
        }
    )
    kernel_of = [-1] * vertex_kernels
    for new, old in enumerate(used):
        kernel_of[old] = new
    propagator_of = [-1] * len(interactions["propagators"])
    for new, old in enumerate(propagators):
        propagator_of[old] = new
    for step, (rows, outputs) in zip(steps, kept, strict=True):
        accumulators = sorted({step["outputs"][k][0] for k in outputs})
        accumulator_of = [-1] * len(step["accumulators"])
        for new, old in enumerate(accumulators):
            accumulator_of[old] = new
        new_rows = []
        for k in rows:
            row = step["interactions"][k]
            row[0] = kernel_of[row[0]]
            row[7] = accumulator_of[row[7]]
            new_rows.append(row)
        new_outputs = []
        for k in outputs:
            output = step["outputs"][k]
            output[0] = accumulator_of[output[0]]
            if output[1] >= 0:
                output[1] = propagator_of[output[1]]
            new_outputs.append(output)
        step["interactions"] = new_rows
        step["accumulators"] = [step["accumulators"][a] for a in accumulators]
        if "accumulator_masks" in step:
            masks = step["accumulator_masks"]
            step["accumulator_masks"] = [masks[a] for a in accumulators]
        step["outputs"] = new_outputs
    interactions["kernels"] = [interactions["kernels"][k] for k in used]
    interactions["propagators"] = [interactions["propagators"][p] for p in propagators]
    return (
        *(saved[k] for k in used),
        *(saved[vertex_kernels + p] for p in propagators),
    )


@dataclass(frozen=True)
class _ExactComplex:
    real: Fraction
    imag: Fraction


def _exact_weight(value: complex) -> _ExactComplex:
    """A stored binary64 colour weight, exactly: the U(1)-subtraction weight
    +-1/N_c as the rational (``assemble._exact_u1_subtraction_weights``),
    every other weight as its binary64 value (``models.expressions.
    _exact_complex_expression``)."""

    for sign in (1, -1):
        if value == complex(sign / NC):
            return _ExactComplex(Fraction(sign, NC), Fraction(0))
    return _ExactComplex(
        Fraction(*value.real.as_integer_ratio()),
        Fraction(*value.imag.as_integer_ratio()),
    )


def _component_metric(
    slice_: Any,
    components: dict[tuple[int, Orders, int], int],
    squared_orders: Sequence[Orders],
) -> list[list[Any]]:
    """The Born colour metric over Born components (b, Born order, N_c
    power), per squared Born order: <b|b'> keeping the N_c powers the
    projection keeps (``colour.kept``: every power at full colour) below the
    order's leading degree, at N_c = 3, as the Python inputs' Born
    interference (``assemble._interfere``)."""

    from .colour import kept

    accuracy = slice_.request.accuracy
    degrees = slice_.degrees()["born"] if accuracy != "full" else {}
    index = {order: s for s, order in enumerate(squared_orders)}
    gram = slice_.basis.gram
    # The projected value of a Gram cell depends only on the cell, the
    # components' N_c powers and the squared order's degree: each distinct
    # (cell, p + q, degree) is formed and formatted once (the Gram's cells
    # are shared objects, ``native_cells._Decoder``; g g > 6g full colour:
    # 25.4 M pairs). The output is the loop's below, entry for entry.
    texts: dict[tuple[int, int, int | None], tuple[str, str] | None] = {}
    squared_of: dict[tuple[Orders, Orders], Orders] = {}
    out = []
    for (b, left, p), j in components.items():
        row = gram[b]
        for (b2, right, q), j2 in components.items():
            squared = squared_of.get((left, right))
            if squared is None:
                squared = squared_of[(left, right)] = add_orders(left, right)
            degree = degrees.get(squared)
            cell_map = row[b2]
            key = (id(cell_map), p + q, degree)
            found = texts.get(key, False)
            if found is False:
                value = _zero_colour()
                for power, cell in cell_map.items():
                    exponent = power + p + q
                    if kept(exponent, degree, accuracy):
                        value = value + cell.scaled(Fraction(NC) ** exponent)
                found = texts[key] = (
                    (_fraction_text(value.real), _fraction_text(value.imag))
                    if value
                    else None
                )
                # The cell stays referenced by the Gram, so its id is not
                # reused while ``texts`` lives.
            if found is not None:
                out.append([index[squared], j, j2, *found])
    return out


def _zero_colour():
    from pyamplicol.color.connections import ExactColorCoefficient

    return ExactColorCoefficient()


def _external_masses(slice_: Any) -> tuple[tuple[int, str], ...]:
    """(PDG code, mass parameter) of every massive external particle."""

    data = slice_.data
    by_pdg = {int(entry["pdg_code"]): entry for entry in data["particles"]}
    out = {}
    for leg in slice_.blocks.process.legs:
        entry = by_pdg[int(leg.pdg)]
        mass = entry.get("mass")
        if mass not in (None, "ZERO", "0"):
            out[abs(int(leg.pdg))] = str(mass)
    return tuple(sorted(out.items()))


def scale_dependent_shared(trees: NativeTrees) -> tuple[str, ...]:
    """The names of a tree program's batch-shared parameter-program outputs
    (Born couplings, kernel constants, derived external and loop masses) that
    depend on the renormalisation scale (``_scale_outputs``; the native
    ``TreeProgram::scale_dependent_shared``): empty for the usual NLO models,
    whose scale enters the counterterm couplings only. A batch of mixed
    mu_R^2 of a model that has some runs per scale. A program written before
    the record has none recorded (its batches are checked per point)."""

    record = trees.program["parameters"]
    dependent = record.get("scale_outputs") or ()
    shared = {
        *record["couplings"],
        *record["constants"],
        *(o for _pdg, o in record.get("derived_masses", ())),
        *(mass[1] for mass in record["plan_masses"] if isinstance(mass, list)),
    }
    return tuple(name for o, name in dependent if o in shared)


def batch_parameters(trees: NativeTrees, evaluations: Sequence[Any]) -> list[str]:
    """The exact values of the tree program's external parameters for a
    batch (``inputs["parameters"]``): the points' values (``LoopSlice.
    _point_parameters``: the caller's and those fixed at generation,
    ``LoopSlice.fixed_parameters``: the request's and the model
    preparation's), else the parameter's default. The renormalisation
    scale's parameter is formed natively from each point's mu_R^2
    (``TreeProgram::bind``), so it is the one parameter the points may differ
    in."""

    record = trees.program["parameters"]
    scale = record["scale"]
    out = None
    for evaluation in evaluations:
        values = evaluation.parameters
        point = [
            "0" if index == scale else values.get(name, default)
            for index, (name, default) in enumerate(
                zip(record["names"], record["defaults"], strict=True)
            )
        ]
        if out is None:
            out = point
        elif point != out:
            raise ValueError("the points of one batch need equal model parameters")
    if out is None:
        raise ValueError("a batch needs points")
    return out
