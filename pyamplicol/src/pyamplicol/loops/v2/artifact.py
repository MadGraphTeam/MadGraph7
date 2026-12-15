# SPDX-License-Identifier: 0BSD
"""Plan v4 loop artifacts and their public runtime (design §12, WP2.6).

Format. A v2 virtual process is published in the ordinary schema-v3 artifact
envelope under the runtime capability ``rusticol.loop-runtime.v4``:

* ``processes/<id>/loop-runtime.pacbin`` holds a member of kind
  ``LOOP_RUNTIME_PLAN``, ``schedule/loop-plan-v4.bin.zlib``: the plan v4
  program of ``plan_export`` (its binary columnar member, zlib-compressed,
  M-FINAL MF-8G-1 item 5; schedule B; the forward oracle F is not stored)
  that the native ``V2Executor`` validates and runs. The oracle switch
  ``native_lowering.BINARY_PLAN = False`` stores the plan JSON instead,
  ``schedule/loop-plan-v4.json.zlib``, which the readers therefore also read
  (the oracle's form, not a compatibility promise: AGENTS.md keeps no old
  internal artifact formats).
  Its kernels are exact polynomial term lists interpreted natively
  (``loop_v2/dress.rs``): no compiled code, so nothing depends on the build
  host's CPU features or paths. A process with certified-scaleless families
  also stores their companion plan (``LoopSlice.scaleless``),
  ``schedule/loop-plan-v4-scaleless.bin.zlib`` (or ``.json.zlib``), which
  only the ``"uv"``
  and ``"ir"`` pole selections run (design §12.4): one artifact serves all
  four selections.
* ``processes/<id>/execution.json`` (schema 4) records the plan's SHA-256
  (of the stored plan's bytes, the member or the JSON; and the companion's,
  or null), ``point_inputs`` and the generation
  request (process, coupling orders,
  corrections, fixed parameters, colour accuracy and continuation, seed
  contraction, the resolved correlator declarations);
  ``processes/<id>/physics.json`` (schema 2) the public catalogue
  (``generation.loop_artifact.LoopV2ExecutionMetadata``: Born orders,
  sectors, families and reduction buckets, colour degrees, declared colour
  histories and spin classes, carriers, legs and helicity rows).
* ``model/compiled-model.json`` is the compiled loop model; flavour members
  served by a representative are listed in ``process-groups.json``
  (basis ``exact-loop-flavor``).

The artifact is relocatable: every reference is relative to its root, and no
absolute path, user or host name is stored (``tests/unit/test_loop_v2_artifact
.py`` scans it).

Point inputs. Every point needs the block rows of the trees, the Born
amplitudes and the counterterm and external-field components. With
``point_inputs = "native-v2"`` (WP3.1) the PACBIN also holds the process's
native program (``native_process.NativeProcess``): its assembly record and
tree program (``point-inputs/*.json.zlib``: the interaction program, the Born
and counterterm closures, the interferences), its saved exact evaluators
(``point-inputs/*.state``: the parameter program and the interaction
kernels, run by DoubleFloat and arbitrary precision) and their binary64
SymJIT plane applications (``point-inputs/*.symjit``: storage-v4 IR,
recompiled for the loading CPU; binary64 then touches no Symbolica state,
DESIGN §3.7). A load then regenerates nothing: the native executor binds
every parameter-dependent value from the external parameters and forms all
of it per point. Correlated, spin-correlated and resolved calls run the
stored observable columns (``native_observables.StoredObservables``) and a
flavour member served by a representative its stored identity-port
substitution, so no call of a loaded process regenerates anything
(REQUIREMENTS_ADDENDUM G). A process whose point inputs or observable
columns cannot be exported natively is refused at generation, never stored
for a regeneration at load; the former ``point_inputs =
"regenerated-at-load"`` declaration is refused at load like ``native-v1``.
Generation does not depend on the interpreter's Symbolica symbol history:
tree stages use canonical symbols (``assemble._canonical_stage``) and kernel
terms a canonical order (``reference_executor.ExactKernel``).

Evaluation returns the public result types: Born per squared Born order, the
complete virtual per squared coupling-order sector with its three Laurent
coefficients (finite only on request), and, when stability checks were asked
for, one ``VirtualStabilityEstimate`` per point. Correlated (colour and spin)
and resolved outputs and flavour members run through the observables package
(``runtime.virtual.V2ObservablesRuntime`` over the stored columns,
``native_observables.StoredObservableSlice``). Binary64,
double-double and arbitrary precision run natively. Escalation of the
arithmetic is the caller's decision (requirements addendum C).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import zlib
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from functools import cached_property
from pathlib import Path
from threading import RLock
from typing import Any, Literal, cast

from pyamplicol._internal.physics.reservation import reserving
from pyamplicol.api.errors import (
    ArtifactError,
    CompatibilityError,
    EvaluationError,
    ReductionUnavailable,
)
from pyamplicol.api.protocols import ModelParameters, Momenta, ScalarInput
from pyamplicol.api.results import (
    BornAnchoredColorComponent,
    ContractedColorComponent,
    ExternalParticle,
    HelicityConfiguration,
    PhysicsReduction,
    ProcessPhysics,
)
from pyamplicol.api.virtual_results import (
    POLE_COMPONENTS,
    POLE_ORIGINS,
    LaurentCoefficients,
    VirtualColorContraction,
    VirtualEvaluation,
    VirtualFailureDiagnostic,
    VirtualLaneDiagnostic,
    VirtualLaneRescue,
    VirtualPoleParts,
    VirtualReduction,
    VirtualReductionRescue,
    VirtualRescuePolicy,
    VirtualStabilityChecks,
    VirtualStabilityEstimate,
    best_effort_detail,
    computes_poles,
    reduction_rescue_text,
    rescue_text,
    served_by_lane_rescue,
    splits_poles,
    uncertified_detail,
    uncertified_reasons,
)
from pyamplicol.config import PoleSelection, R2Strategy
from pyamplicol.config.models import lane_rescue as lane_rescue_value
from pyamplicol.config.models import reduction_request
from pyamplicol.config.models import reduction_target as reduction_target_value
from pyamplicol.config.models import reduction_unchecked as reduction_unchecked_value
from pyamplicol.generation.evaluator_container import (
    PacbinMemberKind,
    PacbinMemberSource,
    PacbinReader,
    write_pacbin,
)
from pyamplicol.loops.orders import BornLoopPair, VirtualOrderSector, canonical_order
from pyamplicol.loops.strategy import R2Selection

# ``reduction.SUMMED`` / ``RESOLVED`` are read through the module at call
# time (its PEP 562 attributes load the native policy on first use, not at
# this module's import).
from . import reduction as _routes
from .families import Orders, add_orders
from .native_trees import Program, StoredMember, program_bytes
from .reduction import Route
from .stability import CROSS

PLAN_MEMBER = "schedule/loop-plan-v4.json.zlib"
# The binary plan member (``ExportedPlan.binary()``, M-FINAL MF-8G-1 item 5),
# which a process stores instead of the plan JSON (zlib stream; rusticol-core
# ``loop_runtime::LOOP_PROGRAM_V4_BINARY_MEMBER``); likewise the companion's.
PLAN_BINARY_MEMBER = "schedule/loop-plan-v4.bin.zlib"
SCALELESS_PLAN_BINARY_MEMBER = "schedule/loop-plan-v4-scaleless.bin.zlib"
# The native point inputs (``native_process.NativeProcess``): its assembly
# record and tree program (zlib JSON) and saved exact evaluators.
NATIVE_RECORD_MEMBER = "point-inputs/native-process.json.zlib"
NATIVE_INPUTS_PREFIX = "point-inputs/"
# Under ``NATIVE_INPUTS_PREFIX`` (and ``NATIVE_SCALELESS_PREFIX``, the
# certified-scaleless companion's tree program, ``native_process.
# NativeCompanion``): the tree program, the parameter program's saved exact
# evaluator and the kernels', and their binary64 SymJIT plane applications
# (storage-v4 IR).
NATIVE_TREES_MEMBER = "tree-program.json.zlib"
# The binary tree program (``native_trees.NativeTrees.binary``, M-FINAL
# MF-8G-1), which a process stores instead of its JSON (zlib stream).
NATIVE_TREES_BINARY_MEMBER = "tree-program.bin.zlib"
# C4 (M-FINAL MF-8G-1 item 7): the IR dipole operators per relabelling orbit
# (``native_process.NativeProcess.dipoles``; zlib JSON, ``dipoles.FORMAT``).
NATIVE_DIPOLES_MEMBER = "dipoles.json.zlib"
NATIVE_PARAMETERS_MEMBER = "parameters.state"
NATIVE_PARAMETERS_PLANE_MEMBER = "parameters.symjit"
NATIVE_KERNEL_MEMBER = "kernel-{}.state"
NATIVE_KERNEL_PLANE_MEMBER = "kernel-{}.symjit"
NATIVE_SCALELESS_PREFIX = "point-inputs/scaleless/"
# The stored observable columns (``native_observables.StoredObservables``):
# zlib JSON members ``point-inputs/observables*.json.zlib``.
NATIVE_OBSERVABLES_PREFIX = "point-inputs/"
# The companion plan of the certified-scaleless families (rusticol-core
# ``loop_runtime::LOOP_PROGRAM_V4_SCALELESS_MEMBER``).
SCALELESS_PLAN_MEMBER = "schedule/loop-plan-v4-scaleless.json.zlib"
ENGINE = "v2"


# --------------------------------------------------------------------- request


def _orders_record(orders: Mapping[str, int]) -> dict[str, int]:
    return dict(sorted(orders.items()))


def _encode_field(name: str, value: Any) -> Any:
    """One ``SliceRequest`` field as JSON: mappings sorted, tuples as lists,
    the colour declaration as its dictionary; anything else must already be
    a JSON scalar (a new field of another type fails here, not silently)."""

    if name == "colour_declaration":
        return None if value is None else value.to_dict()
    if name == OPTIONAL_REQUEST_FIELD:
        return value.record()
    if name == "loop_orders" and not isinstance(value, Mapping):
        return [_orders_record(orders) for orders in value]
    if isinstance(value, Mapping):
        return _orders_record(value)
    if isinstance(value, tuple):
        return list(value)
    if value is None or isinstance(value, str | bool | int | float):
        return value
    raise TypeError(f"SliceRequest field {name!r} has no JSON record ({value!r})")


def _decode_field(name: str, value: Any) -> Any:
    """The inverse of ``_encode_field``."""

    if name == "colour_declaration":
        from pyamplicol.models.loop_color_declaration import LoopColorDeclaration

        return None if value is None else LoopColorDeclaration.from_dict(value)
    if name == OPTIONAL_REQUEST_FIELD:
        from .selection import Selection

        return Selection.from_record(value)
    if name == "loop_orders" and isinstance(value, list):
        return tuple(dict(orders) for orders in value)
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, list):
        return tuple(value)
    return value


# The request field recorded only when set: a leading-colour selection
# (``selection.Selection``), so requests without one keep their records'
# bytes.
OPTIONAL_REQUEST_FIELD = "selection"
# The request fields recorded only when they differ from their default
# (``request_record``), with that default: the selection and the external
# photons' tags (MS-PHOTON), so records of requests that keep them keep their
# bytes, and records written before a field existed keep their meaning.
OPTIONAL_REQUEST_DEFAULTS: dict[str, object] = {
    OPTIONAL_REQUEST_FIELD: None,
    # The card's leading-colour selectors, named only when the card sets one.
    "colour_selectors": None,
    "external_photons": "final",
    "alpha0_conversion": "eCoup_DGmua0_UV_EW",
    "alpha0_inverse": None,
    # m-lit LIT-REQ: the served contribution, named only for a loop-induced
    # request (Born-interfered records keep their bytes).
    "contribution": "virtual",
    # m-lit LIT-API: the generation default of the reduction backend (Q17),
    # named only when not "auto".
    "reduction": "auto",
    # ux-process: the squared-order selection, named only when set.
    "squared_orders": (),
}


def request_record(request: Any, correlators: Any = None) -> dict[str, object]:
    """The JSON record of a ``SliceRequest`` (every dataclass field, so a new
    request field is recorded and restored without an edit here; the
    ``OPTIONAL_REQUEST_DEFAULTS`` fields only when not at their default) and
    its resolved correlator declarations: the artifact's generation recipe."""

    from dataclasses import fields

    record: dict[str, object] = {
        item.name: _encode_field(item.name, getattr(request, item.name))
        for item in fields(request)
        if item.name not in OPTIONAL_REQUEST_DEFAULTS
        or getattr(request, item.name) != OPTIONAL_REQUEST_DEFAULTS[item.name]
    }
    record["correlators"] = None if correlators is None else correlators.to_json_dict()
    return record


def request_from_record(record: Mapping[str, Any]) -> Any:
    """The ``SliceRequest`` of a request record, which must name exactly the
    request's fields (a missing field would silently take its default) except
    the ``OPTIONAL_REQUEST_DEFAULTS`` ones."""

    from dataclasses import fields

    from .assemble import SliceRequest

    known = {item.name for item in fields(SliceRequest)}
    for name in OPTIONAL_REQUEST_DEFAULTS:
        if name not in record:
            known.discard(name)
    if set(record) != known | {"correlators"}:
        raise ArtifactError(
            "the loop request record does not match this pyAmpliCol build "
            f"(unknown {sorted(set(record) - known - {'correlators'})}, missing "
            f"{sorted(known - set(record))}); regenerate the artifact"
        )
    return SliceRequest(
        **{name: _decode_field(name, record[name]) for name in sorted(known)}
    )


def correlators_from_record(record: Mapping[str, Any]) -> Any:
    """The resolved ``CorrelatorConfig`` of a request record, or ``None``."""

    from pyamplicol.correlators import CorrelatorConfig

    value = record.get("correlators")
    return None if value is None else CorrelatorConfig.from_json_dict(value)


# --------------------------------------------------------------------- preflight


def born_amplitude_orders(
    compiled: Any,
    process: str,
    bounds: Mapping[str, int],
    particle_veto: Sequence[int] = (),
) -> tuple[tuple[Orders, ...], Any]:
    """The Born amplitude orders of ``process`` within the coupling-order
    ``bounds`` and the Born DAG they are read from, before any loop
    generation: one tree DAG, compiled as ``blocks.build_tree_blocks``
    compiles the Born of a slice (``blocks.loop_born_dag``, shared with it
    in an open ``blocks.born_dag_scope``) (without the vetoed |PDG| codes
    ``particle_veto``; a loop Born DAG, ``loop_born``: a Dirac current
    closing on a Weyl sink is a root, ``dag_ordering.DIRAC_WEYL_CLOSURE``)."""

    from pyamplicol.models.external import CompiledUFOModel
    from pyamplicol.processes.model import build_model_process_ir

    from .blocks import _born_roots, loop_born_dag, vetoed_particle_ids

    model = CompiledUFOModel(compiled)
    # In an open ``blocks.born_dag_scope`` (the public route's generation)
    # the slice's ``build_tree_blocks`` reuses this DAG.
    dag = loop_born_dag(
        build_model_process_ir(process, compiled.ir, color_accuracy="full"),
        model,
        max_coupling_orders=dict(bounds),
        ignored_particle_ids=vetoed_particle_ids(particle_veto),
    )
    orders = {root.coupling_orders for root in _born_roots(dag, model)}
    return tuple(sorted(orders)), dag


def coloured_widths(
    dags: Sequence[Any], compiled: Any, fixed_parameters: Mapping[str, str]
) -> dict[str, str]:
    """``{particle: width parameter}`` of the coloured particles that a tree
    current of ``dags`` propagates with a width that is not zero: neither
    ``ZERO``, a compile-time zero nor fixed to zero by ``fixed_parameters``.
    Source currents (external legs), auxiliary currents and currents of all
    legs but one do not count: the latter carry an external momentum and are
    amputated (a Born root contracts them with the remaining leg; a loop
    attached to one would be an external self-energy). The counterterm
    recursion (WP2.2) chooses full tree kernels for coloured widths by a
    criterion of its own that also counts model-supplied propagators; the
    two are to be one criterion (DESIGN WP2.6, "widths")."""

    from pyamplicol.models.compiler_kernels import _is_compile_time_zero_parameter

    from .blocks import propagated_species

    particles = {int(record.pdg_code): record for record in compiled.ir.particles}
    parameters = {record.name: record for record in compiled.ir.parameters}
    out: dict[str, str] = {}
    for dag in dags:
        # The current scan (native for a ``dag_input.NativeDag``: no decode).
        for particle_id, amputated in propagated_species(dag):
            if amputated:
                continue
            record = particles.get(particle_id)
            if record is None or abs(int(record.color)) == 1:
                continue
            width = str(record.width)
            if _is_compile_time_zero_parameter(width, parameters):
                continue
            fixed = fixed_parameters.get(width)
            if fixed is not None and Decimal(str(fixed)) == 0:
                continue
            out[str(record.name)] = width
    return out


def require_zero_coloured_widths(
    process: str,
    dags: Sequence[Any],
    compiled: Any,
    fixed_parameters: Mapping[str, str],
) -> None:
    """Refuse a request whose tree currents propagate a coloured particle
    with a width (``coloured_widths``).

    v2 virtuals are real on-shell: loop propagators carry no width and the
    model counterterms renormalise the real mass, so a width in the tree
    currents (Born and the blocks feeding the loop) would mix two schemes;
    for g g > t t~ at loop_sm's default top width the single pole then no
    longer follows the colour-correlated Borns (O(Gamma), not O(Gamma^2)).
    Fixing the width to zero is the legacy engine's convention (its
    propagators carry no width); a resonant coloured particle needs the
    complex-mass scheme (``loops.model_cms``: its model propagates the
    particle with its complex pole mass and width zero, which passes here)."""

    from .refusals import LoopRequestUnsupported

    widths = coloured_widths(dags, compiled, fixed_parameters)
    if not widths:
        return
    named = ", ".join(f"{name} ({width})" for name, width in sorted(widths.items()))
    fixed = ", ".join(f'{width} = "0"' for width in sorted(set(widths.values())))
    raise LoopRequestUnsupported(
        "coloured-width",
        f"{process}: tree currents propagate coloured particles whose width "
        f"is not fixed to zero: {named}; fix it in [loop.preparation] "
        f"fixed_parameters ({fixed}), take a restriction whose widths are "
        'zero (model.restriction = "no_widths"), or take the complex-mass '
        'scheme ([loop.model.scheme] mass_scheme = "complex-mass")',
    )


# --------------------------------------------------------------------- plan file


def _plan_bytes(plan: Program) -> bytes:
    """A stored plan's bytes: a JSON's text encoded, a binary member's bytes,
    or a loaded process's stored member inflated (``StoredMember``)."""

    return program_bytes(plan)


def plan_digest(plan: Program) -> str:
    """SHA-256 of a stored plan's bytes: its binary plan member, or its JSON
    (text) for a plan stored as JSON."""

    return hashlib.sha256(_plan_bytes(plan)).hexdigest()


def _plan_member(plan: Program, scaleless: bool = False) -> tuple[str, bytes]:
    """(logical path, bytes) of a stored plan: the binary member's path for a
    binary plan member, the JSON's for a JSON."""

    from .native_lowering import is_member

    if isinstance(plan, StoredMember):
        plan = plan.bytes()
    if is_member(plan):
        name = SCALELESS_PLAN_BINARY_MEMBER if scaleless else PLAN_BINARY_MEMBER
    else:
        name = SCALELESS_PLAN_MEMBER if scaleless else PLAN_MEMBER
    return name, _plan_bytes(plan)


def write_plan(
    plan: str | bytes,
    destination: Path,
    native: Any = None,
    scaleless: str | bytes | None = None,
) -> None:
    """Write the plan v4 PACBIN (its digest is ``GeneratedProcess.plan_sha256``,
    computed once from the same bytes), with the companion plan of the
    certified-scaleless families when the process has one and, with
    ``native`` (a ``native_process.NativeProcess`` of that plan), its native
    point inputs. A plan is its binary plan member (``ExportedPlan.
    stored()``, stored as ``PLAN_BINARY_MEMBER``) or a plan JSON (text,
    ``PLAN_MEMBER``)."""

    from io import BytesIO

    if native is not None:
        if _plan_member(native.plan) != _plan_member(plan):
            raise ValueError("the native point inputs belong to another plan")
        companion = native.scaleless
        if (companion is None) != (scaleless is None) or (
            companion is not None
            and _plan_member(companion.plan, scaleless=True)
            != _plan_member(cast(Any, scaleless), scaleless=True)
        ):
            raise ValueError(
                "the native point inputs store the companion of the stored "
                "companion plan"
            )
    plan_kind = PacbinMemberKind.LOOP_RUNTIME_PLAN
    state = PacbinMemberKind.SYMBOLICA_EXACT_STATE
    symjit = PacbinMemberKind.SYMJIT_APPLICATION
    # (logical path, kind, bytes); plan and JSON members are zlib streams.
    name, data = _plan_member(plan)
    members = [(name, plan_kind, zlib.compress(data, 6))]
    if scaleless is not None:
        name, data = _plan_member(scaleless, scaleless=True)
        members.append((name, plan_kind, zlib.compress(data, 6)))
    del data
    if native is not None:
        stored = native.members()
        members.append(
            (
                NATIVE_RECORD_MEMBER,
                plan_kind,
                zlib.compress(stored["native-process.json"], 6),
            )
        )
        prefixes = [("", NATIVE_INPUTS_PREFIX)]
        if companion is not None:
            from .native_process import SCALELESS

            prefixes.append((SCALELESS, NATIVE_SCALELESS_PREFIX))
        for prefix, path in prefixes:
            binary = stored.get(f"{prefix}tree-program.bin")
            members += [
                (
                    f"{path}{NATIVE_TREES_MEMBER}",
                    plan_kind,
                    zlib.compress(stored[f"{prefix}tree-program.json"], 6),
                )
                if binary is None
                else (
                    f"{path}{NATIVE_TREES_BINARY_MEMBER}",
                    plan_kind,
                    zlib.compress(binary, 6),
                ),
                (
                    f"{path}{NATIVE_PARAMETERS_MEMBER}",
                    state,
                    stored[f"{prefix}parameters.bin"],
                ),
                (
                    f"{path}{NATIVE_PARAMETERS_PLANE_MEMBER}",
                    symjit,
                    stored[f"{prefix}parameters.symjit"],
                ),
            ]
            k = 0
            while f"{prefix}kernel-{k}.bin" in stored:
                members.append(
                    (
                        path + NATIVE_KERNEL_MEMBER.format(k),
                        state,
                        stored[f"{prefix}kernel-{k}.bin"],
                    )
                )
                members.append(
                    (
                        path + NATIVE_KERNEL_PLANE_MEMBER.format(k),
                        symjit,
                        stored[f"{prefix}kernel-{k}.symjit"],
                    )
                )
                k += 1
        if "dipoles.json" in stored:
            members.append(
                (
                    f"{NATIVE_INPUTS_PREFIX}{NATIVE_DIPOLES_MEMBER}",
                    plan_kind,
                    zlib.compress(stored["dipoles.json"], 6),
                )
            )
        for name in sorted(stored):
            if name.startswith("observables"):
                members.append(
                    (
                        f"{NATIVE_OBSERVABLES_PREFIX}{name}.zlib",
                        plan_kind,
                        zlib.compress(stored[name], 6),
                    )
                )
    write_pacbin(
        destination,
        tuple(
            PacbinMemberSource(name, kind, BytesIO(payload))
            for name, kind, payload in members
        ),
    )


def read_plan(path: Path, member: str = PLAN_MEMBER) -> str | bytes | None:
    """The stored plan v4 of a ``loop-runtime.pacbin`` (payload digests
    checked): the process plan, or with ``member=SCALELESS_PLAN_MEMBER`` the
    companion plan (None when absent); its binary plan member (bytes) where
    the PACBIN stores one (``PLAN_BINARY_MEMBER``), else its JSON (text).
    ``read_plan_json`` gives the JSON of either."""

    binary = {
        PLAN_MEMBER: PLAN_BINARY_MEMBER,
        SCALELESS_PLAN_MEMBER: SCALELESS_PLAN_BINARY_MEMBER,
    }.get(member)
    with PacbinReader.open(path) as reader:
        names = {item.logical_path for item in reader.members}
        if binary in names:
            found_name = cast(str, binary)
        elif member != PLAN_MEMBER and member not in names:
            return None
        else:
            found_name = member
        found = reader.member(found_name)
        if found.kind != PacbinMemberKind.LOOP_RUNTIME_PLAN:
            raise ArtifactError("loop runtime member is not a plan v4")
        compressed = reader.read_member(found_name, length=found.length)
    data = zlib.decompress(compressed)
    del compressed
    if found_name == binary:
        return data
    return data.decode()


def read_plan_json(path: Path, member: str = PLAN_MEMBER) -> str | None:
    """``read_plan``'s plan as its JSON (a binary plan member's written by the
    native model, ``native_lowering.member_json``)."""

    from .native_lowering import member_json

    found = read_plan(path, member)
    return None if found is None else member_json(found)


def _read_member(reader: Any, name: str, kind: PacbinMemberKind) -> bytes:
    """The payload of member ``name`` of an open container, of kind ``kind``."""

    member = reader.member(name)
    if member.kind != kind:
        raise ArtifactError(f"loop runtime member {name!r} has the wrong kind")
    return bytes(reader.read_member(name, length=member.length))


def _native_members(
    reader: Any,
    companion: bool,
    binary_trees: Callable[[str], bytes | StoredMember],
) -> dict[str, bytes | StoredMember]:
    """The native point-input members of an open ``loop-runtime.pacbin``
    (``NativeProcess.from_members``), the one enumeration of both readers
    (``read_native_process``, ``load_native_process``): the assembly record;
    per prefix (the process, and its certified-scaleless companion when
    ``companion``) the tree program (a binary one as ``binary_trees`` reads
    it, a JSON one, an older build's, inflated), the parameter program and
    the kernels with their plane applications; the dipole operators and the
    observable columns."""

    from .native_process import SCALELESS

    names = {member.logical_path for member in reader.index.members}
    json_kind = PacbinMemberKind.LOOP_RUNTIME_PLAN
    state = PacbinMemberKind.SYMBOLICA_EXACT_STATE
    symjit = PacbinMemberKind.SYMJIT_APPLICATION
    members: dict[str, bytes | StoredMember] = {}
    members["native-process.json"] = zlib.decompress(
        _read_member(reader, NATIVE_RECORD_MEMBER, json_kind)
    )
    prefixes = [("", NATIVE_INPUTS_PREFIX)]
    if companion:
        prefixes.append((SCALELESS, NATIVE_SCALELESS_PREFIX))
    for prefix, base in prefixes:
        if base + NATIVE_TREES_BINARY_MEMBER in names:
            members[f"{prefix}tree-program.bin"] = binary_trees(
                base + NATIVE_TREES_BINARY_MEMBER
            )
        else:
            members[f"{prefix}tree-program.json"] = zlib.decompress(
                _read_member(reader, base + NATIVE_TREES_MEMBER, json_kind)
            )
        members[f"{prefix}parameters.bin"] = _read_member(
            reader, base + NATIVE_PARAMETERS_MEMBER, state
        )
        members[f"{prefix}parameters.symjit"] = _read_member(
            reader, base + NATIVE_PARAMETERS_PLANE_MEMBER, symjit
        )
        k = 0
        while base + NATIVE_KERNEL_MEMBER.format(k) in names:
            members[f"{prefix}kernel-{k}.bin"] = _read_member(
                reader, base + NATIVE_KERNEL_MEMBER.format(k), state
            )
            members[f"{prefix}kernel-{k}.symjit"] = _read_member(
                reader, base + NATIVE_KERNEL_PLANE_MEMBER.format(k), symjit
            )
            k += 1
    dipoles = f"{NATIVE_INPUTS_PREFIX}{NATIVE_DIPOLES_MEMBER}"
    if dipoles in names:
        members["dipoles.json"] = zlib.decompress(
            _read_member(reader, dipoles, json_kind)
        )
    start = f"{NATIVE_OBSERVABLES_PREFIX}observables"
    for name in sorted(names):
        if name.startswith(start) and name.endswith(".json.zlib"):
            members[name[len(NATIVE_OBSERVABLES_PREFIX) : -len(".zlib")]] = (
                zlib.decompress(_read_member(reader, name, json_kind))
            )
    return members


def read_native_process(
    path: Path, plan: str | bytes, scaleless: str | bytes | None = None
) -> Any:
    """The native point inputs of a ``loop-runtime.pacbin`` written with them
    (``write_plan(..., native)``), for its stored plan ``plan`` (``read_plan``)
    and, when the process has certified-scaleless families, its companion
    plan ``scaleless`` (whose native tree program it also holds; read from
    the PACBIN when not given), every member inflated in memory (the oracle
    of ``load_native_process``)."""

    from .native_process import NativeProcess

    if scaleless is None:
        scaleless = read_plan(path, SCALELESS_PLAN_MEMBER)

    with PacbinReader.open(path) as reader:
        members = _native_members(
            reader,
            scaleless is not None,
            lambda name: zlib.decompress(
                _read_member(reader, name, PacbinMemberKind.LOOP_RUNTIME_PLAN)
            ),
        )
    try:
        return NativeProcess.from_members(plan, members, scaleless)
    except ValueError as error:
        raise ArtifactError(f"unreadable native point inputs: {error}") from error


def load_native_process(path: Path) -> Any:
    """The native point inputs of a ``loop-runtime.pacbin`` written with them,
    as ``read_native_process`` reads them (``_native_members``), but the
    plan, the companion plan and the binary tree programs are read on demand
    (``StoredMember``, M-FINAL MF-8G-2 item 2): the executors inflate them
    natively, and the process's Python view inflates the small members only
    (assembly record, saved evaluators, plane applications, observable
    columns, dipole operators) and each tree program's head. The container
    is opened once, here: its payload digests are verified through that
    handle, which the stored members keep for the process's lifetime and
    read through (digest checked), so the loaded process does not depend on
    ``path`` (moving, renaming, deleting or replacing the artifact changes no
    result; a file rewritten in place is refused). Without positional reads
    (``os.pread``) the stored members are read here. A JSON tree program (an
    older build's store) is inflated as ``read_native_process`` inflates
    it."""

    import os

    from .native_process import NativeProcess

    handle = Path(path).open("rb")  # noqa: SIM115 - kept by the stored members
    try:
        with PacbinReader.open(handle) as reader:
            index = {member.logical_path: member for member in reader.index.members}

            def stored(name: str) -> StoredMember:
                member = index[name]
                if member.kind != PacbinMemberKind.LOOP_RUNTIME_PLAN:
                    raise ArtifactError(
                        f"loop runtime member {name!r} has the wrong kind"
                    )
                if not hasattr(os, "pread"):
                    kind = PacbinMemberKind.LOOP_RUNTIME_PLAN
                    data = _read_member(reader, name, kind)
                    return StoredMember(name, member.sha256, data=data)
                return StoredMember(
                    name, member.sha256, handle, member.offset, member.length
                )

            # The binary plan members where stored (M-FINAL MF-8G-1 item 5),
            # else the JSON ones (as ``read_plan``).
            plan_name = (
                PLAN_BINARY_MEMBER if PLAN_BINARY_MEMBER in index else PLAN_MEMBER
            )
            if plan_name not in index:
                raise ArtifactError("the loop runtime has no plan v4")
            plan = stored(plan_name)
            scaleless_name = (
                SCALELESS_PLAN_BINARY_MEMBER
                if SCALELESS_PLAN_BINARY_MEMBER in index
                else SCALELESS_PLAN_MEMBER
            )
            scaleless = stored(scaleless_name) if scaleless_name in index else None
            members = _native_members(reader, scaleless is not None, stored)
    except BaseException:
        handle.close()
        raise
    try:
        return NativeProcess.from_members(plan, members, scaleless)
    except ValueError as error:
        raise ArtifactError(f"unreadable native point inputs: {error}") from error


# --------------------------------------------------------------------- generation


@dataclass(frozen=True)
class GeneratedProcess:
    """One process generated through v2: its observables (and slice), plan
    and public catalogue, and the companion plan of its certified-scaleless
    families (``LoopSlice.scaleless``; None without them). Frozen: the
    digests are cached from the stored plans. A stored plan (``plan``,
    ``scaleless_plan``) is its binary plan member (``ExportedPlan.stored()``,
    M-FINAL MF-8G-1 item 5) or a plan JSON (text); ``plan_json`` and
    ``scaleless_plan_json`` give their JSON."""

    observables: Any
    exported: Any
    request: Mapping[str, Any]
    plan: str | bytes
    # The native point inputs (``native_process.NativeProcess``; None only for
    # generation objects that are never stored).
    native: Any = None
    scaleless_exported: Any = None
    scaleless_plan: str | bytes | None = None

    @property
    def slice(self) -> Any:
        return self.observables.slice

    @property
    def point_inputs(self) -> str:
        from pyamplicol.generation.loop_artifact import LOOP_V2_NATIVE_POINT_INPUTS

        if self.native is None:
            raise ArtifactError(
                "the generated process has no native point inputs; it cannot be stored"
            )
        return LOOP_V2_NATIVE_POINT_INPUTS

    @property
    def plan_json(self) -> str:
        """The plan's JSON (formed from a binary member on each call)."""

        from .native_lowering import member_json

        return member_json(self.plan)

    @property
    def scaleless_plan_json(self) -> str | None:
        """The companion plan's JSON, or None without one."""

        from .native_lowering import member_json

        return None if self.scaleless_plan is None else member_json(self.scaleless_plan)

    @cached_property
    def plan_sha256(self) -> str:
        return plan_digest(self.plan)

    @cached_property
    def scaleless_plan_sha256(self) -> str | None:
        if self.scaleless_plan is None:
            return None
        return plan_digest(self.scaleless_plan)

    def executor(self, inputs: str = "python") -> Any:
        """A native executor of the slice on the stored plans; ``inputs=
        "native"`` forms the point inputs from the plan's tree program (the
        stored native process's lane, ``native_process``)."""

        from .plan_export import NativeExecutor

        scaleless = None
        if self.scaleless_exported is not None:
            scaleless = (self.scaleless_exported, cast(Any, self.scaleless_plan))
        return NativeExecutor(
            self.slice,
            exported=self.exported,
            plan_json=self.plan,
            scaleless=scaleless,
            inputs=inputs,
        )

    def contribution(self) -> dict[str, Any]:
        """The metadata of a loop-induced process (``contribution_kind``,
        ``interference`` and the pole selections it serves; m-lit PLAN
        §2.a.9), empty for a Born-interfered one (its metadata keeps the
        defaults and its bytes)."""

        if getattr(self.slice, "amplitude", None) is None:
            return {}
        from pyamplicol.generation.loop_artifact import (
            LOOP_INDUCED_INTERFERENCE,
            LOOP_INDUCED_POLES,
        )

        return {
            "contribution_kind": "loop-induced",
            "interference": LOOP_INDUCED_INTERFERENCE,
            "poles": LOOP_INDUCED_POLES,
        }

    def born_orders(self) -> tuple[tuple[tuple[str, int], ...], ...]:
        amplitudes = tuple(self.slice.blocks.born_orders)
        return tuple(
            sorted(
                {
                    canonical_order(add_orders(a, b))
                    for a in amplitudes
                    for b in amplitudes
                }
            )
        )

    def sectors(self) -> tuple[VirtualOrderSector, ...]:
        return tuple(
            VirtualOrderSector(
                canonical_order(sector),
                tuple(BornLoopPair(born, loop) for born, loop in sorted(pairs)),
            )
            for sector, pairs in self.slice.sectors
        )

    def buckets(self) -> list[list[int]]:
        """(N, R, families) per reduction bucket of the plan."""

        counts: dict[tuple[int, int], int] = {}
        for family in self.exported.program["families"]:
            key = (len(family["sequence"]), family["rank"])
            counts[key] = counts.get(key, 0) + 1
        return [[n, r, count] for (n, r), count in sorted(counts.items())]

    def reductions(self) -> tuple[str, ...] | None:
        """The reduction backends the process admits when it is TIR-only
        (``("tirust",)``: a family beyond NinjaRS's rank <= N + 2, m-lit
        lit-eft; generated only where TIRust reduces it,
        ``families.family_rank_refusal``), else None (every backend). A
        generation default naming NinjaRS (``[loop] reduction``) cannot serve
        a TIR-only process and is refused typed."""

        from .families import tir_only

        if not tir_only(self.buckets()):
            return None
        if self.slice.request.reduction == "ninjars":
            raise ReductionUnavailable(
                f"{self.slice.request.process}: the generation default reduction "
                "'ninjars' cannot serve this process: a family is beyond NinjaRS's "
                "rank <= N+2, so the artifact admits the reduction 'tirust' only "
                "(m-lit lit-eft); generate with reduction 'auto' or 'tirust'"
            )
        return ("tirust",)

    def colour_degrees(self) -> dict[str, int | None] | None:
        if self.slice.request.accuracy == "full":
            return None
        degrees = self.slice.degrees()["virtual"]
        return {
            _order_text(sector): degrees[sector]
            for sector, _pairs in self.slice.sectors
        }

    def state_legs(self) -> list[dict[str, object]]:
        return [
            {"pdg": int(leg.pdg), "incoming": bool(leg.is_initial)}
            for leg in sorted(self.slice.blocks.process.legs, key=lambda x: x.label)
        ]

    def helicities(self) -> list[list[int]]:
        return [[h for _leg, h in row] for row in self.exported.rows]

    def color_correlations(self) -> tuple[str, ...]:
        return tuple(history.id for history in self.observables.histories)

    def spin_correlations(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(legs) for legs in self.observables.spin_classes)

    def inert_counterterms(self) -> dict[str, str]:
        """The CT rules the request admits that contribute nothing, by name,
        with the reason (``CountertermRecursion.inert``, REQUIREMENTS_ADDENDUM
        J): the generation record's ``counterterms_inert``. Rule names and
        reasons come from the model, so the record holds no path."""

        program = self.slice.counterterm_program
        if program is None:
            return {}
        return dict(sorted(program.recursion.inert.items()))

    def anomalous_veto_counterterms(self) -> dict[str, list[str]]:
        """The CT rules of the request with a Levi-Civita cell its
        ``particle_veto`` keeps from cancelling that cancels without it
        (``ct_recursion``, "Anomalous vetoes"; [U2]), by name, with those
        cells: lowered under ``allow_anomalous_veto``, the generation
        record's ``counterterms_anomalous_veto``."""

        from .ct_recursion import rule_key

        program = self.slice.counterterm_program
        if program is None:
            return {}
        recursion = program.recursion
        anomalous = recursion.model.anomalous_veto
        return {
            name: sorted(str(cell) for cell in anomalous[rule_key(rule)])
            for name, rule in sorted(recursion.rules.items())
            if rule_key(rule) in anomalous
        }

    def conventions(self) -> dict[str, object] | None:
        """The conventions of the request's virtual (WP3.2 EWI-7,
        ``ew_policy.scheme_conventions``: for an electroweak request
        regularisation and lambda_HV, the gamma-five reading, gauge, UV, mass
        and electroweak input schemes, the external-photon convention; the
        complex-mass record; a loop-induced request's width policy, m-lit
        Q7): the generation record's ``conventions`` (``Runtime.inspect`` and
        the artifact inspection read it there); None for a Born-interfered
        request that is neither electroweak nor complex-mass (its record then
        has no entry, so such artifacts keep their bytes)."""

        from .ew_policy import scheme_conventions

        return scheme_conventions(self.slice)

    def native_fallbacks(self) -> dict[str, str]:
        """The generation stages that took the tree engine instead of the
        native loop-request DAG builder, each with the listed feature it
        does not cover (``dag_input.fallback_record``, RUST-MIGRATION rule
        2): the generation record's ``native_fallbacks``; empty when every
        stage was native (the record then has no entry)."""

        from .dag_input import fallback_record

        return fallback_record(self.slice)

    def binary64_exact_engine(self) -> dict[str, Any]:
        """The routing of light masses in binary64 (genericity audit 2,
        G2-M3; DESIGN §11.2 'Absolute thresholds'): the masses of the process
        (loop lines of both plans, external legs) whose binary64 square at the
        generation parameters (the model's defaults and the request's fixed
        parameters) lies strictly between 0 and the fast engine's absolute
        threshold in the model's units (``V2_FAST_ENGINE_THRESHOLD`` of the
        loop module), by mass parameter, with that square and the threshold.
        Binary64 lanes with such a mass take the exact generic engine
        (``v2_reduce::reaches_fast_threshold``); the runtime decides per lane
        again, on the point's invariants and any parameter override. The
        generation record's ``binary64_exact_engine``; empty when no mass is
        that light (the record then has no entry, so such artifacts keep
        their bytes)."""

        from .assemble import Precision, _leg_masses, _mass_values

        slice_ = self.slice
        threshold = float(slice_.native.V2_FAST_ENGINE_THRESHOLD)
        parameters = slice_.request.fixed_parameters
        digits = Precision.double().working_digits
        lines = {
            mass
            for plan in (self.exported, self.scaleless_exported)
            if plan is not None
            for mass in plan.masses
            if not mass.massless
        }
        squares = {
            mass.mass: _threshold_size(value)
            for mass, value in _mass_values(
                slice_.compiled, parameters, lines, digits
            ).items()
        }
        for leg, value in zip(
            slice_.families.legs, _leg_masses(slice_, parameters, digits), strict=True
        ):
            squares[leg.mass.mass] = float(value)
        light = {
            name: repr(value)
            for name, value in sorted(squares.items())
            if 0 < abs(value) < threshold
        }
        if not light:
            return {}
        return {"threshold": repr(threshold), "squared_masses": light}


def _threshold_size(square: Any) -> float:
    """A squared mass's size as the binary64 fast engine's threshold reads
    it (``v2_reduce::squared_mass_reaches_fast_threshold``): |re| + |im| in
    binary64, the value of a real (non-negative) square; a complex-mass
    scheme's pole mass squared is complex."""

    if isinstance(square, int | Fraction):
        return float(square)
    from .reference_executor import exact

    value = exact(square)
    return abs(float(value.real)) + abs(float(value.imag))


def _order_text(order: Orders) -> str:
    return " ".join(f"{name}^{power}" for name, power in canonical_order(order))


@reserving
def generate_process(
    compiled: Any,
    request: Any,
    native: Any,
    correlators: Any = None,
    *,
    memo: Any = None,
) -> GeneratedProcess:
    """Generate one process through v2 with its declared observables. The
    returned ``GeneratedProcess`` holds the generation objects (the slice,
    the exported plans); nothing keeps them after the caller drops it, and
    no load reads them (a stored process evaluates from its native program).

    Without colour histories or spin classes this is the inclusive slice
    (``LoopSlice.generate``, colour-pruned at LC/NLC for the inclusive table);
    with them, ``ObservableSlice.generate`` (full tree kernels for spin
    sources; LC/NLC pruning keeps every skeleton live in the declared
    histories' complete-family tables). The stored plan is the inclusive plan
    of that slice; with native point inputs the correlated and resolved
    column sets are exported here too and stored with the native process
    (``native_observables.StoredObservables``), so no call of a loaded
    process regenerates. ``memo`` (a generation's
    ``preparation_cache.PreparationMemo``) shares the model preparation.
    """

    from pyamplicol.generation.progress import step

    from .assemble import LoopSlice, resolve_request
    from .observables import ObservableSlice

    if request.counterterms != "recursion":
        # Site closure (with its loop matching) is the O6 test oracle only.
        raise ArtifactError(
            "plan v4 processes take their counterterms from the tree recursion; "
            f"counterterms={request.counterterms!r} is a test oracle"
        )
    # The recorded recipe names the corrections the slice takes (a request
    # that names none takes the model's strong correction).
    request = resolve_request(compiled, request)
    declared = _declared(correlators)
    from .native_trees import NativeExportUnsupported

    with step("slice", "Assembling loop families, skeletons and counterterms"):
        try:
            # A listed feature the native point inputs do not cover is refused as
            # soon as the generation knows it (``native_inputs``), before the
            # trees are built.
            if declared and request.contribution == "loop-induced":
                # Loop-induced observables are quadratic forms on the amplitude
                # vector (m-lit LIT-OBS, ``induced_observables``): the slice is
                # the inclusive one, its declared histories' matrices are stored
                # with its amplitude basis.
                from .induced_observables import declare

                slice_ = LoopSlice.generate(
                    compiled, request, native, native_inputs=True, memo=memo
                )
                declare(slice_, compiled, request, correlators)
                observables = ObservableSlice.of(slice_)
            elif declared:
                observables = ObservableSlice.generate(
                    compiled,
                    request,
                    native,
                    correlators=correlators,
                    native_inputs=True,
                    memo=memo,
                )
            else:
                observables = ObservableSlice.of(
                    LoopSlice.generate(
                        compiled, request, native, native_inputs=True, memo=memo
                    )
                )
        except NativeExportUnsupported as error:
            raise _not_storable(request, "native point inputs", error) from error
    return export_process(observables, request, declared)


def reexport_process(
    process: GeneratedProcess, compiled: Any, request: Any, correlators: Any = None
) -> GeneratedProcess:
    """``process`` exported again from its own slice (``export_process``), as
    ``generate_process`` exported it for ``request`` and ``correlators``."""

    from .assemble import resolve_request

    return export_process(
        process.observables, resolve_request(compiled, request), _declared(correlators)
    )


def _declared(correlators: Any) -> bool:
    """Whether ``correlators`` declares colour or spin observables."""

    return correlators is not None and bool(
        correlators.color_correlations
        or correlators.spin_correlations
        or correlators.all_color_through_order is not None
    )


def export_process(observables: Any, request: Any, declared: bool) -> GeneratedProcess:
    """The stored plans and native point inputs of a generated slice
    (``generate_process``'s export): exported again, on the same slice, when
    the exact helicity-zero filter of a loop-induced process drops rows
    (``LoopSlice.zero_rows``, ``helicity_filter``)."""

    from pyamplicol.correlators import CorrelatorConfig
    from pyamplicol.generation.progress import step

    from .native_trees import NativeExportUnsupported
    from .plan_export import export_plan

    # Schedule F (the forward oracle) is not stored: the runtime dresses by
    # schedule B, and F's section is over half of the plan (gg -> gggg: 52 of
    # 98 MB of JSON).
    blocks = observables.slice.blocks
    if request.contribution != "loop-induced":
        # A loop-induced request admits fixed widths in its tree propagators
        # (m-lit Q7: no Born, so no Catani mismatch; the UV counterterm
        # vertices multiply the same widthful tree propagators).
        require_zero_coloured_widths(
            repr(request.process),
            (blocks.blocks_dag, blocks.born_dag),
            observables.slice.compiled,
            request.fixed_parameters,
        )
    # The plan carries the native point inputs (``native_process``): the tree
    # program with the Born, counterterm and field components, so a load
    # needs no regeneration. A process whose tree program cannot be exported
    # natively is refused: a stored process never regenerates at load
    # (REQUIREMENTS_ADDENDUM G).
    native = None
    # The observable column sets (``native_observables``): their seed records
    # are formed on the plan's own export (``column_sets``) and stored with
    # the native process, so no correlated, resolved or catalogue call of a
    # loaded process regenerates.
    from .native_observables import column_plans

    # A loop-induced process has no Born and stores no observable columns:
    # its colour and spin correlations and resolved outputs are quadratic
    # forms on the amplitude vector (``induced_observables``).
    induced = getattr(observables.slice, "amplitude", None) is not None
    plans = {} if induced else column_plans(observables)
    try:
        # With declared observables every counterterm ket component stays in
        # the tree program (``native_observables``: a colour history can read
        # a component the inclusive metric does not).
        with step("plan", "Exporting the loop plan") as exporting:
            exported = export_plan(
                observables.slice,
                forward=False,
                trees=True,
                born_squared=True,
                keep_kets=declared,
                column_sets=None
                if induced
                else {kind: plan.seed_columns for kind, plan in plans.items()},
            )
            exporting.summary = f"{len(exported.families):,} families"
    except NativeExportUnsupported as error:
        raise _not_storable(request, "native point inputs", error) from error
    # The stored plan (``ExportedPlan.stored()``: the binary plan member).
    stored_plan = exported.stored()
    # The companion plan of the certified-scaleless families, which the "uv"
    # and "ir" pole selections run (design §12.4). With native point inputs
    # it is exported with its own tree program (no Born or counterterm
    # outputs: it adds only lanes), stored with the process, so no pole
    # selection of a loaded process regenerates; with the seed records of the
    # column plans' twins on it.
    companion = observables.slice.scaleless
    scaleless = None
    if companion is not None:
        twins = {}
        if exported.trees is not None:
            for kind, plan in plans.items():
                twin = plan.scaleless()
                if twin is not None and twin.slice is companion:
                    twins[kind] = twin.seed_columns
        try:
            with step("scaleless", "Exporting the scaleless companion plan"):
                scaleless = export_plan(
                    companion,
                    forward=False,
                    trees=exported.trees is not None,
                    born_squared=False,
                    counterterms=False,
                    column_sets=twins or None,
                )
        except NativeExportUnsupported as error:
            raise _not_storable(request, "companion point inputs", error) from error
    scaleless_plan = None if scaleless is None else scaleless.stored()
    if exported.trees is not None:
        from .native_process import NativeProcess

        with step("native", "Lowering the native process"):
            native = NativeProcess.export(
                observables.slice,
                exported,
                stored_plan,
                None if scaleless is None else (scaleless, cast(Any, scaleless_plan)),
            )
        # A column set the native trees cannot form (no native counterterm
        # components) is refused like the point inputs: a correlated or
        # resolved call of a stored process never regenerates.
        from dataclasses import replace

        from .native_observables import StoredObservables

        if not induced:
            try:
                with step("observables", "Exporting the observable columns"):
                    stored_columns = StoredObservables.export(
                        observables, exported, native, plans, scaleless
                    )
            except NativeExportUnsupported as error:
                raise _not_storable(request, "observable columns", error) from error
            native = replace(native, observables=stored_columns)
    resolved = CorrelatorConfig(
        tuple(observables.histories), tuple(observables.spin_classes)
    )
    record = request_record(request, resolved if declared else None)
    generated = GeneratedProcess(
        observables,
        exported,
        record,
        stored_plan,
        native=native,
        scaleless_exported=scaleless,
        scaleless_plan=scaleless_plan,
    )
    return generated


def _not_storable(request: Any, what: str, error: Exception) -> Exception:
    """The generation refusal of a process whose ``what`` cannot be exported
    natively (a listed feature, ``native_trees.NATIVE_EXPORT_REFUSALS``, its
    key first): a plan v4 process is stored with them, so no call of a
    loaded process regenerates it. There is no plan-only downgrade; any other
    exception of the export propagates (fail closed)."""

    from .refusals import NativeExportRefused

    # Typed with the export refusal's key (m-sm MS-MODEL), not as text
    # inside a plain GenerationError.
    feature = getattr(error, "feature", None) or "native-export"
    return NativeExportRefused(
        feature,
        f"{feature}: {request.process}: its {what} cannot be exported natively "
        f"({error}); a stored plan v4 process evaluates from them and never "
        "regenerates at load (REQUIREMENTS_ADDENDUM G)",
    )


# --------------------------------------------------------------------- runtime


def admit(
    native: Any, root: Path, process_id: str, threads: int | None = None
) -> dict[str, Any]:
    """Admit one plan v4 process through the native artifact loader.

    ``rusticol_core::loop_artifact::load_loop_v2_artifact`` checks the
    envelope, the execution and physics declarations, the plan member's
    digest, and validates the program, whose families, reduction buckets,
    legs, helicity rows and sectors must equal the declarations. Returns its
    description (identity, plan digest and size, buckets, program shape,
    metadata and request). ``threads`` bounds the load's threads (None:
    rayon's rule).
    """

    try:
        return cast(
            dict[str, Any],
            json.loads(
                native.admit_v2_artifact(str(root), process_id, threads=threads)
            ),
        )
    except ValueError as error:
        raise ArtifactError(f"plan v4 admission failed: {error}") from error


def admit_programs(
    native: Any, root: Path, process_id: str, threads: int | None = None
) -> tuple[dict[str, Any], Any, Any]:
    """``admit``, also returning the programs the admission loaded (the
    plan's and its certified-scaleless companion's, or None): native
    ``V2AdmittedPlan``s an executor takes instead of loading the plan member
    again (``native_process.AdmittedPlan``), so a loaded process reads and
    derives its plan once."""

    try:
        described, plan, scaleless = native.admit_v2_artifact_program(
            str(root), process_id, threads=threads
        )
    except ValueError as error:
        raise ArtifactError(f"plan v4 admission failed: {error}") from error
    return cast(dict[str, Any], json.loads(described)), plan, scaleless


def _select(
    manifest: Any,
    process: str | None,
    *,
    groups: Any = None,
    any_basis: bool = False,
) -> tuple[Mapping[str, Any], Any]:
    """The selected stored process record and, for a process it serves
    through a leg mapping (``mapping``: a permutation alias or a process-group
    member), that process as a ``GroupMember`` (its id, expression, PDGs and
    representative-to-public leg permutation; else ``None``).

    The precedence is the artifact selector's (rusticol-core
    ``select_process_with_groups``): a stable process id, an alias id, a
    stored expression, an alias expression, the unique stored expression
    equal up to a permutation within each side (the least displaced among
    several), then a process-group member (basis ``exact-loop-flavor``, a
    relation proved exactly at generation): its id, its expression, the
    unique permutation of it within each side. Expressions compare
    whitespace-normalised, exactly and then letter-case-insensitively.

    ``groups`` (a process-group map) replaces the artifact's stored one and
    ``any_basis`` admits a member of any basis: the resolution of a
    hypothetical artifact, as the append check builds it
    (``generation.artifact_writer._validate_append_invariant``)."""

    from dataclasses import replace

    from pyamplicol.api.errors import ProcessSelectionError
    from pyamplicol.artifacts.process_groups import read_process_groups

    from .mapping import permuted_expression, side_permutation

    records = cast(tuple[Mapping[str, Any], ...], manifest.processes)
    if process is None:
        if manifest.default_process_id is not None:
            process = manifest.default_process_id
        elif len(records) == 1:
            return records[0], None
        else:
            raise ProcessSelectionError(
                "this artifact holds several processes; select one with process=",
                key="process-ambiguous",
            )
    for record in records:
        if record["id"] == process:
            return record, None
        for alias in record.get("aliases", ()):
            if alias["id"] == process:
                return record, _alias_member(record, alias)
    # The public spelling rule of requests (processes.model.
    # resolve_model_particle_name): the exact spelling first, then a unique
    # letter-case-insensitive match, as the tree artifacts' selector compares
    # lower-cased tokens (rusticol-core normalize_process_expression). The
    # artifact records the model's spelling (loop_sm's gluon is ``G``), so
    # ``g g > t t~`` selects ``G G > t t~``.
    for fold in (False, True):
        wanted = _selector_text(process, fold=fold)
        matches = [
            record
            for record in records
            if _selector_text(str(record["expression"]), fold=fold) == wanted
        ]
        # Two stored processes of one expression (overlapping requests) are
        # ambiguous in every spelling, as in the tree artifacts' selector.
        if len(matches) > 1:
            choices = ", ".join(sorted(str(record["id"]) for record in matches))
            raise ProcessSelectionError(
                f"process expression {process!r} is ambiguous; select one of "
                f"these stable ids: {choices}",
                key="process-ambiguous",
            )
        if matches:
            return matches[0], None
        aliases = [
            (record, alias)
            for record in records
            for alias in record.get("aliases", ())
            if _selector_text(str(alias["expression"]), fold=fold) == wanted
        ]
        if len(aliases) > 1:
            choices = ", ".join(sorted(str(alias["id"]) for _r, alias in aliases))
            raise ProcessSelectionError(
                f"process expression {process!r} is ambiguous; select one of "
                f"these alias ids: {choices}",
                key="process-ambiguous",
            )
        if aliases:
            return aliases[0][0], _alias_member(*aliases[0])
    permuted = [
        (record, permutation)
        for record in records
        if (permutation := side_permutation(str(record["expression"]), process))
        is not None
    ]
    if len(permuted) > 1:
        # As the artifact selector: the representative that already agrees
        # with the requested order in the most slots.
        least = min(_displacement(permutation) for _r, permutation in permuted)
        permuted = [item for item in permuted if _displacement(item[1]) == least]
    if len(permuted) > 1:
        choices = ", ".join(sorted(str(record["id"]) for record, _p in permuted))
        raise ProcessSelectionError(
            f"process expression {process!r} is permutation-ambiguous; select "
            f"one of these stable ids: {choices}",
            key="process-ambiguous",
        )
    if permuted:
        return permuted[0][0], _permuted_member(*permuted[0])
    if groups is None:
        groups = read_process_groups(manifest.root)
    members = [
        (representative, member)
        for representative, group in (groups.groups if groups else {}).items()
        for member in group.members
        if member.process_id != representative and not member.generated
    ]
    for representative, member in members:
        if member.process_id == process:
            return _group_record(records, representative, member, process, any_basis)
    # As the native selector: one member of an expression, else the ids of
    # every member it names (a process stored twice is ambiguous in every
    # spelling); then the least displaced side permutation, likewise.
    for fold in (False, True):
        found = [
            (representative, member)
            for representative, member in members
            if _selector_text(member.expression, fold=fold)
            == _selector_text(process, fold=fold)
        ]
        if len(found) > 1:
            choices = ", ".join(sorted(member.process_id for _r, member in found))
            raise ProcessSelectionError(
                f"process expression {process!r} is ambiguous; select one of "
                f"these process-group member ids: {choices}",
                key="process-ambiguous",
            )
        if found:
            return _group_record(records, *found[0], process, any_basis)
    permuted_members = [
        (representative, member, permutation)
        for representative, member in members
        if (permutation := side_permutation(member.expression, process)) is not None
    ]
    if len(permuted_members) > 1:
        least = min(_displacement(item[2]) for item in permuted_members)
        permuted_members = [
            item for item in permuted_members if _displacement(item[2]) == least
        ]
    if len(permuted_members) > 1:
        choices = ", ".join(sorted(item[1].process_id for item in permuted_members))
        raise ProcessSelectionError(
            f"process expression {process!r} is permutation-ambiguous; select "
            f"one of these process-group member ids: {choices}",
            key="process-ambiguous",
        )
    if permuted_members:
        representative, member, permutation = permuted_members[0]
        # Representative leg r -> member leg -> public leg.
        composed = replace(
            member,
            expression=permuted_expression(member.expression, permutation),
            pdgs=_permuted(member.pdgs, permutation),
            permutation=tuple(permutation[m] for m in member.permutation),
        )
        return _group_record(records, representative, composed, process, any_basis)
    raise ProcessSelectionError(f"artifact has no process {process!r}")


def _group_record(
    records: Sequence[Mapping[str, Any]],
    representative: str,
    member: Any,
    process: str,
    any_basis: bool = False,
) -> tuple[Mapping[str, Any], Any]:
    """The stored representative of a process-group member a loop artifact
    serves: a relation proved exactly at generation (basis
    ``exact-loop-flavor``, factor 1, no charge conjugation). A relation of
    any other basis (a numerical process-group analysis) is refused."""

    if not any_basis and (
        str(member.basis) != "exact-loop-flavor"
        or member.factor != 1
        or (member.conjugated)
    ):
        from pyamplicol.api.errors import ProcessSelectionError

        raise ProcessSelectionError(
            f"process {process!r} is a process-group member of basis "
            f"{str(member.basis)!r} (factor {member.factor}"
            + (", charge-conjugated" if member.conjugated else "")
            + "); a loop artifact serves exact species-substitution members "
            "(basis 'exact-loop-flavor', process.flavor_blind) only, never a "
            "numerical process-group relation; generate the process itself"
        )
    for record in records:
        if record["id"] == representative:
            return record, member
    raise ArtifactError(
        f"process-group representative {representative!r} is not stored"
    )


def _alias_member(record: Mapping[str, Any], alias: Mapping[str, Any]) -> Any:
    """A stored process's permutation alias (its manifest alias record) as a
    group member of basis identity."""

    from pyamplicol.generation.process_grouping import GroupMember

    expression = str(alias["expression"])
    return GroupMember(
        process_id=str(alias["id"]),
        expression=expression,
        pdgs=tuple(int(pdg) for pdg in alias["external_pdgs"]),
        initial_count=len(expression.split(">")[0].split()),
        permutation=tuple(int(leg) for leg in alias["external_permutation"]),
        generated=False,
    )


def _permuted_member(record: Mapping[str, Any], permutation: Sequence[int]) -> Any:
    """A stored process in another order within each side: no member for the
    identity, else a group member of basis identity that keeps the stored
    process's id (as the artifact selector's inferred permutation)."""

    from pyamplicol.generation.process_grouping import GroupMember

    from .mapping import permuted_expression

    if tuple(permutation) == tuple(range(len(permutation))):
        return None
    expression = permuted_expression(str(record["expression"]), permutation)
    return GroupMember(
        process_id=str(record["id"]),
        expression=expression,
        pdgs=_permuted(record["external_pdgs"], permutation),
        initial_count=len(expression.split(">")[0].split()),
        permutation=tuple(permutation),
        generated=False,
    )


def _permuted(values: Sequence[Any], permutation: Sequence[int]) -> tuple[int, ...]:
    out = [0] * len(values)
    for representative, public in enumerate(permutation):
        out[public] = int(values[representative])
    return tuple(out)


def _displacement(permutation: Sequence[int]) -> int:
    return sum(1 for index, image in enumerate(permutation) if index != image)


def _selector_text(expression: str, *, fold: bool) -> str:
    """A process expression as ``_select`` compares it: whitespace-normalised
    and, with ``fold``, lower-cased per token."""

    tokens = expression.split()
    return " ".join(token.lower() for token in tokens) if fold else " ".join(tokens)


def _json_payload(manifest: Any, path: str) -> dict[str, Any]:
    # A payload may be packed in payloads.pacbin (generation.pack_payloads).
    from pyamplicol.artifacts.manifest import ArtifactPayloads

    try:
        return cast(
            dict[str, Any], json.loads(ArtifactPayloads(manifest).read_bytes(path))
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactError(
            f"unreadable loop artifact payload {path}: {error}"
        ) from error


def _require_bound_validation_point(
    manifest: Any, process_id: str, runtime: V2VirtualRuntime
) -> None:
    """Refuse a stored process whose validation point is off the mass shells
    its amplitude binds at the artifact's own parameters (the fixed ones, no
    caller's): an artifact generated before the kinematics took the bound
    masses (pyAmpliCol 1.0.3 and older drew the validation point, and so the
    flat phase-space points of ``evaluate`` and ``profile``, on the model's
    masses although ``[loop.preparation] fixed_parameters`` changed an
    external mass). Its records contradict its binding (the point,
    ``model/parameters.json``, an API bundle's validation points), and every
    reader of them would evaluate off shell: it is refused, to be
    regenerated, rather than re-derived here, which would mend this
    runtime's readers only. The stored record is the representative's, in
    its leg order: it is measured against the representative's bound masses
    (``_bound_leg_masses(caller=False)``, no executor built) by the
    shell-consistency screen at the default target (``kinematics.
    shell_check``). A process without a readable, available point, or with
    an external mass that runs with the scale, is not checked."""

    from pyamplicol.kinematics import input_roundoff, shell_check

    from .assemble import Precision, RunningExternalMass
    from .reduction import default_target

    try:
        record = _json_payload(
            manifest, f"processes/{process_id}/validation-momenta.json"
        )
    except ArtifactError:
        return
    if not record.get("available") or not record.get("points"):
        return
    point = [entry["momentum"] for entry in record["points"][0]]
    if len(point) != runtime.external_count:
        return
    try:
        masses = runtime._bound_leg_masses(Precision.double(), {}, None, caller=False)
    except RunningExternalMass:
        return
    shell = shell_check(
        [point],
        ["1"],
        Precision.double(),
        lambda *_: masses,
        default_target(),
        input_roundoff([point]),
    )
    if 0 not in shell.reasons:
        return
    raise ArtifactError(
        f"{process_id}: the stored validation point is off the mass shells the "
        f"amplitude binds ({shell.reasons[0]}): the artifact was generated "
        "before the kinematics took the parameters it fixes "
        "([loop.preparation] fixed_parameters) and its validation records and "
        "flat phase-space points are on other masses; regenerate the artifact"
    )


def _real_parameters(mapping: ModelParameters | None) -> dict[str, str]:
    from pyamplicol.runtime.virtual import _parameters

    parameters = _parameters(mapping)
    if parameters is None:
        return {}
    out = {}
    for name, (real, imaginary) in parameters.items():
        if Decimal(imaginary) != 0:
            raise CompatibilityError(
                f"parameter {name!r}: v2 loop runtimes take real external parameters"
            )
        out[name] = real
    return out


def _precision_bits(carrier: str, digits: int | None) -> int:
    if carrier == "double":
        return 53
    if carrier == "double-double":
        return 106
    return math.ceil(cast(int, digits) * math.log2(10))


def _readable(values: Mapping[str, Any] | None, name: str) -> dict[str, Any]:
    """``values``' entry ``name`` when it is a decimal number the parameter
    reader takes (``runtime.virtual._number``), else nothing (the reader
    refuses it in its own words)."""

    from pyamplicol.runtime.virtual import _number

    if not values or name not in values:
        return {}
    try:
        _number(values[name], f"parameter {name!r} real part")
    except (TypeError, ValueError):
        return {}
    return {name: values[name]}


class V2VirtualRuntime:
    """Runtime of one v2 virtual process (the public ``Runtime`` backend).

    ``process`` selects a process record or a process the artifact serves
    through a stored representative (``mapping``: a permutation alias, a
    side-permuted expression or a process-group member of
    ``process-groups.json``): its momenta, colour histories, spin legs and
    helicity rows are read on the representative (generation proved a
    species substitution, ``observables.admit_member``; ``_stored_member``).

    ``stability`` (a ``VirtualRescuePolicy``) is the default rescue of
    ``evaluate`` (``loops.v2.rescue``; off by default), used by every call
    that names neither its own policy nor an arithmetic, a precision or
    stability checks.

    ``reduction`` (``"auto"``, ``"ninjars"`` or ``"tirust"``) is the
    reduction backend every call requests that names none, by default the
    artifact's generation default (``[loop] reduction``, the request
    record's ``reduction``; ``"auto"`` when absent). Each call resolves it
    once per carrier (``loops.v2.reduction.resolve``) and records the
    requested and effective backends and the reason in its lane
    diagnostics.
    """

    # The class default; a loaded runtime reads its process's kind from the
    # artifact metadata ("virtual" or "loop-induced", m-lit Q36).
    contribution_kind: Literal["virtual", "loop-induced"] = "virtual"
    execution_mode = "loop_recurrence"

    def __init__(
        self,
        path: Path,
        *,
        process: str | None = None,
        model_parameters: ModelParameters | None = None,
        mute_warnings: bool = False,
        arithmetic: str | None = None,
        precision: int | None = None,
        r2_strategy: str | None = None,
        stability: VirtualRescuePolicy | None = None,
        reduction: str | None = None,
        reduction_target: float | None = None,
        reduction_unchecked: bool | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        lane_rescue: bool | None = None,
        threads: int | None = None,
    ) -> None:
        from pyamplicol.artifacts import MANIFEST_NAME, load_manifest
        from pyamplicol.generation.loop_artifact import LOOP_V2_NATIVE_POINT_INPUTS
        from pyamplicol.loops.native import load_loop_native
        from pyamplicol.models.loading import CompiledModel
        from pyamplicol.runtime.virtual import v2_r2_strategy

        from .native_process import AdmittedPlan
        from .rescue import rescue_policy
        from .selection import outgoing_colours

        # A default policy owns the carriers: refused with load-time ones.
        self._rescue = rescue_policy(
            stability, arithmetic=arithmetic, precision=precision
        )
        self._default_r2 = v2_r2_strategy(r2_strategy)
        # The load's own request (a process member is loaded with it) and the
        # digits that select the load-time arithmetic for a call naming none:
        # the load's digits, else binary64's 16 (the convention before the
        # default arbitrary digits; ``_carrier``).
        self._load_request = (_arithmetic(arithmetic), precision)
        self._carrier_digits = 16 if precision is None else _digits(precision)
        if precision is None and _arithmetic(arithmetic) == "arbitrary":
            # Arbitrary precision without digits: the default arbitrary-
            # precision digits (500, USER 2026-11-18); binary64's 16 else.
            from .reduction import default_arbitrary_digits

            precision = default_arbitrary_digits()
        self.default_precision = 16 if precision is None else _digits(precision)
        self.default_arithmetic = _arithmetic(arithmetic) or (
            "double" if self.default_precision == 16 else "arbitrary"
        )
        root = Path(path)
        if root.name == MANIFEST_NAME and root.is_file():
            root = root.parent
        started = time.perf_counter()
        # Payload digests are not recomputed on the runtime path (as for every
        # artifact, ``runtime.backend``): the native admission below checks
        # the execution and physics declarations and the plan member against
        # its declared digest.
        manifest = load_manifest(root)
        selected, group_member = _select(manifest, process)
        process_id = str(selected["id"])
        native = load_loop_native()
        # The native threads of the load and of every evaluation (None:
        # rayon's rule, RAYON_NUM_THREADS else every core): the admission's
        # decode and every executor's pool (``evaluation.threads``).
        # A requested count is clamped to the threads the process may use
        # (the native rule, ``effective_threads``: the affinity mask and the
        # cgroup quota); ``_threads`` is the effective count.
        self._threads_requested = None if threads is None else _threads(threads)
        self._threads = (
            None
            if self._threads_requested is None
            # (a count beyond the native integer is clamped anyway)
            else int(native.effective_threads(min(self._threads_requested, 2**64 - 1)))
        )
        # The admitted plan program is kept for the executors, which take it
        # instead of loading the plan member again (one load per process).
        # The certified-scaleless companion's is not: only the "uv" and "ir"
        # pole selections run it, and its executor loads it on their first
        # call, as before (it would stay resident otherwise: 7 gluons
        # +0.18 GiB after a poles="all" point).
        admission, plan, _companion = admit_programs(
            native, root, process_id, self._threads
        )
        del _companion
        execution = _json_payload(manifest, f"processes/{process_id}/execution.json")
        physics = _json_payload(manifest, str(selected["physics_path"]))
        model_payload = _json_payload(manifest, "model/compiled-model.json")
        self._lock = RLock()
        # The legs' bound squared masses by carrier digits and parameters
        # (``_bound_leg_masses``).
        self._bound_masses: dict[tuple[Any, ...], list[Any]] = {}
        self._native = native
        self._plan_sha256 = str(admission["plan_sha256"])
        self._scaleless_plan_sha256 = admission["scaleless_plan_sha256"]
        self._group_member = group_member
        self._member = None
        self._mapping = (
            None if group_member is None else _mapping_kind(selected, group_member)
        )
        self._observables: Any = None
        self._execution = execution
        compiled = CompiledModel.from_dict(model_payload, validate_fingerprint=False)
        self._externals = {
            record.name
            for record in compiled.ir.parameters
            if record.nature == "external"
        }
        # The model's specialisation guards: a binding under which what its
        # compile specialised (a coupling restriction simplification removed)
        # no longer holds is refused (``_checked_parameters``).
        self._specialization_guards = compiled.specialization_guards
        del model_payload
        if execution["point_inputs"] != LOOP_V2_NATIVE_POINT_INPUTS:
            # The native admission refuses every other declaration first.
            raise ArtifactError(
                f"plan v4 point inputs {execution['point_inputs']!r} are not "
                "supported; regenerate the artifact"
            )
        # The stored native program evaluates every point in every pole
        # selection (with the stored companion of the certified-scaleless
        # families): no slice is regenerated (WP3.1 I6). A mapped process is
        # evaluated by its representative at permuted momenta (``mapping``);
        # correlated and resolved calls run the stored observable columns
        # (``native_observables``). Nothing of a loaded process regenerates
        # (REQUIREMENTS_ADDENDUM G).
        runtime = root / "processes" / process_id / str(execution["runtime_path"])
        # File-backed (M-FINAL MF-8G-2 item 2): the plans and binary tree
        # programs stay in the PACBIN, read by the native executors.
        self._native_process = replace(
            load_native_process(runtime), admitted=AdmittedPlan(plan)
        )
        del plan
        # A loop-induced process stores no observable columns: its
        # observables are quadratic forms on the amplitude vector
        # (``induced_observables``).
        self._induced = "amplitude" in self._native_process.record
        # The structurally vanishing Born helicity rows (``_structural_zeros``),
        # read on first use.
        self._structural: frozenset[tuple[int, ...]] | None = None
        # A loop-induced process's colour-zero record (m-lit Q13: the one
        # exact zero, by colour algebra alone: no colour coefficient of the
        # loop amplitude and no counterterm colour tensor is nonzero at
        # N_c = 3, ``induced.bind``).
        self._colour_zero: dict[str, object] | None = None
        if self._induced:
            from .induced import StoredAmplitude

            stored = StoredAmplitude.from_record(
                self._native_process.record["amplitude"]
            )
            self._colour_zero = {
                "exact_colour_zero": stored.colour_zero,
                "colour_zero_loop_orders": [
                    dict(order) for order in sorted(stored.colour_zero_orders)
                ],
                # M-LIT lit-fold: the fold zero's record (USER ~22:39: an
                # exact zero proven by the exact test), stored only with one.
                **(
                    {
                        "exact_fold_zero": stored.fold_zero["exact_fold_zero"],
                        "fold_zero_loop_orders": [
                            dict(order)
                            for order in stored.fold_zero["fold_zero_loop_orders"]
                        ],
                        "fold_certificate": dict(stored.fold_zero["certificate"]),
                    }
                    if stored.fold_zero is not None
                    else {}
                ),
            }
        if self._native_process.observables is None and not self._induced:
            raise ArtifactError(
                "the stored process has no observable columns (an older "
                "build's artifact); regenerate the artifact"
            )
        if group_member is not None:
            self._member = _stored_member(group_member, str(selected["expression"]))
        # The stored legs' outgoing colour representations: a mapped
        # process's leading-colour flows are read on its own labels in the
        # tree engine's spelling and plan order (``selection.member_flows``).
        self._colours = outgoing_colours(
            [(int(leg["pdg"]), bool(leg["incoming"])) for leg in physics["state_legs"]],
            {
                int(record.pdg_code): int(record.color)
                for record in compiled.ir.particles
            },
        )
        # A mapped process of a request whose colour selectors shape the flow
        # list (``reference_color_order``, ``max_color_sectors``,
        # ``selected_color_sector_ids``): a fresh artifact of the mapped
        # spelling generated with the same card applies them to the plan of
        # ITS legs (the reference names the legs of the spelling it is written
        # for; a cap and a sector id count positions in that plan). The card's
        # selectors are the artifact's effective configuration's (the stored
        # request keeps a cap only where it removed a stored flow); the fresh
        # flow list is rebuilt as generation builds it
        # (``loop_service._slice_selection``: ``selection.leading_colour_plan``
        # with the reference and the cap, ``plan_flows``, kept by sector id).
        # ``_public_flows`` lists the mapped flows in that order when the two
        # lists hold the same flows; otherwise ordinals are refused.
        self._fresh_flow_order: tuple[str, ...] | None = None
        card = self._card_selectors = _card_colour_selectors(
            manifest, execution["request"]
        )
        if (
            group_member is not None
            and self._member is not None
            and self._member.alias
            and physics["metadata"]["color_accuracy"] == "lc"
            and card
        ):
            from .selection import leading_colour_plan, plan_flows

            try:
                plan = leading_colour_plan(
                    compiled,
                    str(group_member.expression),
                    max_sectors=card.get("max_color_sectors"),
                    reference_color_order=card.get("reference_color_order"),
                )
                wanted = card.get("selected_color_sector_ids")
                self._fresh_flow_order = tuple(
                    flow.id
                    for flow in plan_flows(plan, ())
                    if wanted is None or flow.sector in wanted
                )
            except (ValueError, KeyError, TypeError):
                self._fresh_flow_order = None
        record = self._native_process.record
        self._fixed = dict(record["fixed_parameters"])
        self._prepared_fixed = frozenset(record.get("preparation_fixed_parameters", ()))
        # The branch guards of the lowered counterterms (``ct_assumptions``),
        # stored with the parameter program: the native core decides them at
        # every binding (``_check_counterterm_binding``) and every evaluation.
        self._guarded = (
            "counterterm_guards" in self._native_process.trees.program["parameters"]
        )
        self._parameter_refusals = dict(record.get("parameter_refusals", {}))
        self._scale_parameter = record["scale_parameter"]
        if self._specialization_guards:
            from pyamplicol.models.specialization_guards import (
                admit_loop_specialization_guards,
            )

            admit_loop_specialization_guards(
                self._specialization_guards, self._fixed, self._scale_parameter
            )
        # The mass-shell guard's mass evaluator (``_bound_leg_masses``): the
        # model's parameter records and each leg's mass parameter (the
        # representative's legs); the rest of the compiled model is read
        # here only, not kept (~60 k tracked objects that every full pass of
        # the cyclic collector walks).
        from types import SimpleNamespace

        self._mass_model = SimpleNamespace(
            name=compiled.name,
            parameter_defaults=dict(compiled.parameter_defaults),
            ir=SimpleNamespace(
                parameters=tuple(compiled.ir.parameters),
                particles=tuple(compiled.ir.particles),
            ),
        )
        del compiled
        self._executor = self._native_process.executor(
            native, externals=self._externals, **self._thread_options()
        )
        with self._lock:
            parameters = self._checked_parameters(model_parameters)
            if parameters:
                # The card's defaults passed at generation: only a binding
                # given here is decided.
                self._check_counterterm_binding(parameters)
            self._parameters = parameters
        self._load_seconds = time.perf_counter() - started
        self._admission = admission
        self._manifest = manifest
        # WP3.2 EWI-7: the conventions of an electroweak virtual, from the
        # generation record (None when none is recorded).
        from pyamplicol.generation.loop_artifact import recorded_conventions

        self._conventions = recorded_conventions(
            manifest.extensions, str(selected["id"])
        )
        self._process_id = process_id
        self._expression = str(selected["expression"])
        self._physics = physics
        self._execution = execution
        self._metadata = physics["metadata"]
        self.contribution_kind = cast(
            Literal["virtual", "loop-induced"], self._metadata["contribution_kind"]
        )
        # The reduction backends the artifact admits: those its declarations
        # name (a TIR-only process, m-lit lit-eft: TIRust), else every one.
        admitted = self._metadata.get("reductions")
        self._admitted: frozenset[str] | None = (
            None if admitted is None else frozenset(admitted)
        )
        # The reduction backend a call requests when it names none: the
        # load-time one, else the artifact's generation default (m-lit Q17).
        self._reduction_request = reduction_request(
            execution["request"].get("reduction", "auto")
            if reduction is None
            else reduction
        )
        self._reductions: dict[tuple[str, str, Route], VirtualReduction] = {}
        # The target accuracy of a call that sets none (m-lit F3 (a); None:
        # the native policy's default).
        self._reduction_target = (
            None
            if reduction_target is None
            else reduction_target_value(reduction_target)
        )
        # The lane rescue of a call that sets none (USER 2026-11-18; None:
        # the native policy's default, on).
        self._lane_rescue = (
            None if lane_rescue is None else lane_rescue_value(lane_rescue)
        )
        # The unchecked setting of a call that sets none (m-lit lit-unchecked;
        # None: the native policy's default, off).
        self._reduction_unchecked = (
            None
            if reduction_unchecked is None
            else reduction_unchecked_value(reduction_unchecked)
        )
        # The kinematics improvement of a call that sets none (m-lit
        # lit-psimprove; None: the native policy's defaults, MadLoop's
        # variant above binary64 and off in binary64).
        from pyamplicol import kinematics as _kinematics

        self._kinematics_setting = (
            None
            if kinematics_improvement is None
            else _kinematics.setting_value(kinematics_improvement)
        )
        self._kinematics_binary64 = (
            None
            if kinematics_improvement_binary64 is None
            else _kinematics.binary64_value(kinematics_improvement_binary64)
        )
        self._born_orders = tuple(
            canonical_order(tuple((n, p) for n, p in order))
            for order in self._metadata["born_orders"]
        )
        self._sectors = tuple(
            VirtualOrderSector(
                canonical_order(tuple((n, p) for n, p in item["order"])),
                tuple(
                    BornLoopPair(
                        tuple((n, p) for n, p in pair["born"]),
                        tuple((n, p) for n, p in pair["loop"]),
                    )
                    for pair in item["pairs"]
                ),
            )
            for item in self._metadata["sectors"]
        )
        # An artifact whose stored kinematics are off the shells it binds
        # (generated before the bound masses) is refused.
        _require_bound_validation_point(manifest, process_id, self)

    def _runtime_options(self) -> dict[str, object]:
        """The load-time runtime options in effect (``inspect``)."""

        from pyamplicol import kinematics

        from .reduction import default_lane_rescue, default_target, default_unchecked

        def given(value: object, default: object) -> object:
            return default if value is None else value

        return {
            "arithmetic": self.default_arithmetic,
            "precision": (
                self.default_precision
                if self.default_arithmetic == "arbitrary"
                else None
            ),
            "reduction": self._reduction_request,
            "reduction_target": given(self._reduction_target, default_target()),
            "reduction_unchecked": given(
                self._reduction_unchecked, default_unchecked()
            ),
            "lane_rescue": given(self._lane_rescue, default_lane_rescue()),
            "kinematics_improvement": given(
                self._kinematics_setting, kinematics.default_setting()
            ),
            "kinematics_improvement_binary64": given(
                self._kinematics_binary64, kinematics.default_binary64()
            ),
            "threads": self._threads,
            # The requested count when it was clamped (None otherwise).
            "threads_requested": (
                None
                if self._threads_requested == self._threads
                else self._threads_requested
            ),
        }

    def _thread_options(self) -> dict[str, int]:
        """The executors' thread bound (``threads=``; none: rayon's rule)."""

        return {} if self._threads is None else {"threads": self._threads}

    def _kinematics(self, setting: str | None, binary64: bool | None) -> Any:
        """A call's kinematics improvement settings (``pyamplicol.
        kinematics``): its own, else the runtime's, else the defaults."""

        from pyamplicol.kinematics import resolve

        return resolve(
            setting,
            binary64,
            default_setting_=self._kinematics_setting,
            default_binary64_=self._kinematics_binary64,
        )

    def _kinematics_masses(
        self,
        precision: Any,
        point: Any,
        scale: Any,
        count: int,
        parameters: Mapping[str, str] | None = None,
    ) -> list[Any]:
        """The squared masses the evaluation binds for each leg of a
        caller-order ``point`` (``NativeExecutor.leg_masses`` of the
        representative's executor, on the caller's legs): the improvement's
        targets."""

        from .native_trees import scale_dependent_shared

        member = self._member
        representative = point if member is None else member.point(point)
        with self._lock:
            # The caller's snapshot of the call (``parameters``), else the
            # runtime's current parameters.
            own = dict(self._parameters if parameters is None else parameters)
            # The binding depends on the carrier and the parameters only
            # (never on the point; on the scale too for a program whose
            # masses run with it, which is bound per call): bound once. A
            # program written before its record of scale-dependent outputs
            # (no "scale_outputs") does not state that independence: bound
            # per call.
            key = (
                "native",
                precision.arithmetic,
                precision.working_digits,
                tuple(sorted(own.items())),
            )
            masses = self._bound_masses.get(key)
            if masses is None:
                masses = self._executor.leg_masses(
                    representative, scale, own, precision, count
                )
                trees = self._native_process.trees
                if "scale_outputs" in trees.program[
                    "parameters"
                ] and not scale_dependent_shared(trees):
                    self._bound_masses[key] = masses
            masses = list(masses)
        if member is None:
            return masses
        return [masses[leg] for leg in member.legs]

    def _shell(
        self,
        momenta: Any,
        points: list[Any],
        scales: list[str],
        precision: Any,
        choice: VirtualReduction,
        parameters: Mapping[str, str] | None = None,
    ) -> Any:
        """The shell-consistency screen (``kinematics.shell_check``) of one
        carrier's points (``points``, the caller's legs after the
        improvement; ``momenta`` as supplied) at the call's point target, or
        None in the unchecked mode (which measures nothing)."""

        from functools import partial

        from pyamplicol.kinematics import input_roundoff, shell_check

        from .reduction import default_target

        if choice.unchecked:
            return None
        target = default_target() if choice.target is None else choice.target
        return shell_check(
            points,
            scales,
            precision,
            partial(self._shell_masses, parameters=parameters),
            float(target),
            input_roundoff(momenta),
        )

    def _shell_masses(
        self,
        precision: Any,
        point: Any,
        scale: Any,
        count: int,
        parameters: Mapping[str, str] | None = None,
    ) -> list[Any]:
        """The squared masses the shell-consistency screen measures each
        caller leg against (``kinematics.shell_check``'s provider): those the
        evaluation's own executor binds in its carrier (``_kinematics_masses``:
        ``NativeExecutor.leg_masses``, the native tree program's binding),
        at the call's parameters (``parameters``, its snapshot) and scale."""

        return self._kinematics_masses(precision, point, scale, count, parameters)

    def _native_leg_masses(
        self, precision: Any, parameters: Mapping[str, str] | None = None
    ) -> list[Fraction | None]:
        """The squared mass each leg binds in the process's own executor at
        ``precision`` (``NativeExecutor.leg_masses``: the native binding the
        amplitude takes), in the representative's leg order, at the
        runtime's parameters (or ``parameters``) and at no particular scale:
        refused (``assemble.RunningExternalMass``) when an external mass runs
        with the scale. The flat points' masses (``flat_points.
        runtime_binding``)."""

        from .assemble import RunningExternalMass, scale_dependent_legs

        legs = sorted(
            self._executor.slice.blocks.process.legs, key=lambda leg: int(leg.label)
        )
        pdgs = [int(leg.pdg) for leg in legs]
        if scale_dependent_legs(self._mass_model, pdgs, self._scale_parameter):
            raise RunningExternalMass(
                "an external mass runs with the renormalisation scale: give "
                "the points' momenta (a scale-dependent shell is not drawn "
                "automatically)"
            )
        with self._lock:
            own = dict(self._parameters if parameters is None else parameters)
        zero = [[0, 0, 0, 0] for _ in legs]
        return list(self._executor.leg_masses(zero, "1", own, precision, 1))

    def _bound_leg_masses(
        self,
        precision: Any,
        parameters: Mapping[str, str],
        scale: Any,
        *,
        caller: bool = True,
    ) -> list[Fraction | None]:
        """Each leg's bound squared mass at ``parameters`` (the caller's)
        over the fixed parameters: THE shared evaluator
        (``assemble.bound_leg_masses``, which generation and the flat points
        use too) on the stored model's records, from the exact texts at
        ``validation.BOUND_MASS_DIGITS`` (or the carrier's working digits
        when more), with no executor built; a mass that runs with the scale
        at ``scale`` (mu_R^2). In the caller's leg order (``caller``), else
        the representative's (its stored records'). Cached per digits and
        parameters (and scale, for a running mass)."""

        from pyamplicol.generation.validation import BOUND_MASS_DIGITS

        from .assemble import bound_leg_masses, scale_dependent_legs

        digits = max(BOUND_MASS_DIGITS, int(precision.working_digits))
        values = {**dict(parameters), **self._fixed}
        legs = sorted(
            self._executor.slice.blocks.process.legs, key=lambda leg: int(leg.label)
        )
        pdgs = [int(leg.pdg) for leg in legs]
        key = (digits, tuple(sorted(values.items())))
        with self._lock:
            found = self._bound_masses.get(key)
        if found is None:
            running = scale_dependent_legs(
                self._mass_model, pdgs, self._scale_parameter
            )
            found = bound_leg_masses(
                self._mass_model,
                pdgs,
                values,
                digits,
                scale_parameter=self._scale_parameter,
                scale=scale,
            )
            if not running:
                with self._lock:
                    self._bound_masses[key] = found
        member = self._member
        if member is None or not caller:
            return list(found)
        return [found[leg] for leg in member.legs]

    def improved_points(
        self,
        momenta: Momenta,
        *,
        arithmetic: str | None = None,
        precision: int | None = None,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None = None,
        variant: str | None = None,
        fallback: bool = True,
    ) -> tuple[list[Any], list[Any]]:
        """The points an evaluation in the call's carrier evaluates under the
        kinematics improvement ``variant`` (default: the runtime's setting,
        else MadLoop's; ``fallback=False`` runs the variant alone, without
        MadLoop's fallback: a forced variant), in the caller's leg order, and
        each point's record (``VirtualKinematics``): the exact decimal texts
        of the carrier values, toward the masses the evaluation binds. An
        evaluation of these points with ``kinematics_improvement="off"``
        equals the improving evaluation bitwise (m-lit lit-psimprove; the
        acceptance's forced variants)."""

        from pyamplicol.api.virtual_results import VirtualKinematics
        from pyamplicol.kinematics import improve, initial_count, resolve
        from pyamplicol.runtime.virtual import _inputs

        carrier, setting = self._carrier(arithmetic, precision)
        chosen = (
            variant if variant is not None else self._kinematics(None, None).setting
        )
        resolve(chosen, None)
        points, scales = _inputs(momenta, mu_r2, self.external_count)
        if chosen == "off" or not points:
            return list(points), [None] * len(points)
        n_initial = initial_count(self._executor.slice.blocks.process.legs)
        out: list[Any] = list(points)
        records: list[Any] = [None] * len(points)
        # One parameter snapshot for the call.
        with self._lock:
            parameters = dict(self._parameters)
        for index, (point, scale) in enumerate(zip(points, scales, strict=True)):
            masses = self._kinematics_masses(setting, point, scale, 1, parameters)
            digits = setting.working_digits if carrier == "arbitrary" else None
            (improved,), (record,) = improve(
                [point], n_initial, masses, carrier, digits, chosen, fallback=fallback
            )
            out[index] = improved
            records[index] = VirtualKinematics.from_record(record)
        return out, records

    def _improver(
        self, settings: Any, parameters: Mapping[str, str] | None = None
    ) -> Any:
        """A call's level-by-level improvement (``kinematics.LevelImprover``)
        of its caller-order points, at the call's parameter snapshot
        (``parameters``; None: the runtime's current ones)."""

        from functools import partial

        from pyamplicol.kinematics import LevelImprover, initial_count

        return LevelImprover(
            settings,
            initial_count(self._executor.slice.blocks.process.legs),
            partial(self._kinematics_masses, parameters=parameters),
        )

    def _executor_for(self, poles: PoleSelection) -> Any:
        """The executor of a pole selection: one executor serves all of them
        (a stored native process holds the companion of its
        certified-scaleless families, which "uv" and "ir" also dress)."""

        del poles
        return self._executor

    def _observable_runtime(self) -> Any:
        """The correlated and resolved outputs' runtime (``runtime.virtual.
        V2ObservablesRuntime``), built on first use on the stored observable
        columns of the native process (nothing regenerates). A loop-induced
        process's (m-lit LIT-OBS; ``V2InducedObservablesRuntime``) are
        quadratic forms on the amplitude vectors of the process's own
        executor, with the declared histories' stored matrices; they run the
        runtime's current executor (``clear`` replaces it) under the
        runtime's lock (the inclusive calls share the executor). A permuted
        mapped process reads the histories and spin classes on its labels."""

        from pyamplicol.runtime.virtual import (
            V2InducedObservablesRuntime,
            V2ObservablesRuntime,
        )

        from .induced_observables import InducedObservables
        from .native_observables import StoredObservableSlice
        from .observables import FORCED_FFT_OBSERVABLES
        from .selection import member_colours

        if self._induced:
            kind: Any = V2InducedObservablesRuntime

            def observables() -> Any:
                return InducedObservables(
                    self._executor, current=lambda: self._executor, lock=self._lock
                )

        else:
            if self._execution["request"]["colour_contraction"] == "fft":
                # The stored observable columns are contracted directly.
                raise CompatibilityError(FORCED_FFT_OBSERVABLES)
            kind = V2ObservablesRuntime

            def observables() -> Any:
                correlators = correlators_from_record(self._execution["request"])
                return StoredObservableSlice(
                    self._native_process,
                    self._native_process.observables,
                    () if correlators is None else correlators.color_correlations,
                    self._native,
                )

        with self._lock:
            if self._observables is None:
                found = observables()
                if self._member is not None and self._member.alias:
                    from .mapping import MappedObservables

                    found = MappedObservables(found, self._member)
                runtime = kind(
                    found,
                    member=self._member,
                    mapping=self._mapping,
                    flows=None if self._induced else self._public_flows(),
                    flow_reference=self._ordinals_refused(),
                    flow_colours=(
                        None
                        if self._member is None or not self._member.alias
                        else member_colours(self._member.legs, self._colours)
                    ),
                    arithmetic=self._load_request[0] or self.default_arithmetic,
                    precision=self._load_request[1],
                    **self._thread_options(),
                )
                runtime.set_model_parameters(self._parameters)
                # The kinematics improvement's targets: the masses this
                # runtime's executor binds (m-lit lit-psimprove).
                runtime.kinematics_masses = self._kinematics_masses
                # The mass-shell guard's (no executor built).
                runtime.shell_masses = self._shell_masses
                self._observables = runtime
            return self._observables

    # -- identity and metadata ------------------------------------------------

    @property
    def artifact_id(self) -> str:
        return self._manifest.artifact_id

    @property
    def representative_process_key(self) -> str:
        return self._process_id

    @property
    def _public_id(self) -> str:
        member = self._group_member
        return self._process_id if member is None else str(member.process_id)

    @property
    def external_count(self) -> int:
        return len(self._physics["state_legs"])

    @property
    def external_permutation(self) -> tuple[int, ...]:
        member = self._group_member
        if member is None:
            return tuple(range(self.external_count))
        return tuple(int(leg) for leg in member.permutation)

    @property
    def physics(self) -> ProcessPhysics:
        accuracy = cast(Literal["lc", "nlc", "full"], self._metadata["color_accuracy"])
        member = self._group_member
        # A mapped process's resolved components are the stored basis
        # elements; it is anchored to the stored flows read on its own legs.
        anchors = (
            tuple(
                BornAnchoredColorComponent(
                    flow.id,
                    index,
                    (flow.basis,),
                    f"leading-colour flow {flow.word} (Born basis element "
                    f"{flow.basis})",
                )
                for index, flow in enumerate(self._public_flows())
                if flow.basis is not None
            )
            if accuracy == "lc"
            else ()
        )
        kind = "born-anchored-interference" if anchors else "contracted-color"
        zeros = self._structural_zeros()
        # A generation-time selection (the request's ``selection``) keeps
        # some helicity rows or flows: coverage 'selected', as the tree
        # engine reports it.
        chosen = self._execution["request"].get(OPTIONAL_REQUEST_FIELD) or {}
        helicity_coverage = "selected" if chosen.get("helicities") else "all"
        color_coverage = "selected" if chosen.get("flows") is not None else "all"
        pdgs = (
            [int(leg["pdg"]) for leg in self._physics["state_legs"]]
            if member is None
            else list(member.pdgs)
        )
        expression = self._expression if member is None else str(member.expression)
        # The model's particle names, as tree runtimes give them: the tokens
        # of the served expression, in leg order (artifacts store no names).
        initial, _, final = expression.partition(">")
        names = [*initial.split(), *final.split()]
        if len(names) != len(pdgs):
            names = [str(pdg) for pdg in pdgs]
        return ProcessPhysics(
            process_id=self._public_id,
            process=expression,
            color_accuracy=accuracy,
            helicity_coverage=helicity_coverage,
            color_coverage=color_coverage,
            color_kind=kind,
            structural_zero_helicity_count=len(zeros),
            external_particles=tuple(
                ExternalParticle(
                    index=i,
                    label=i + 1,
                    name=name,
                    pdg_id=pdg,
                    state="incoming" if leg["incoming"] else "outgoing",
                    momentum_slot=i,
                )
                for i, (leg, pdg, name) in enumerate(
                    zip(self._physics["state_legs"], pdgs, names, strict=True)
                )
            ),
            helicities=tuple(
                HelicityConfiguration(
                    f"h{i}", i, tuple(h), True, tuple(h) in zeros, f"h{i}", 1.0
                )
                for i, h in enumerate(self._helicity_rows())
            ),
            color_flows=(),
            contracted_color_components=()
            if anchors
            else (
                ContractedColorComponent(
                    accuracy, 0, f"{accuracy} colour interference"
                ),
            ),
            # Leading colour: the flows ``evaluate(color_flows=...)`` selects
            # (``selection``: tree-engine IDs and order), each anchored to
            # its Born basis element (``evaluate_resolved``'s ``basis-<i>``).
            born_anchored_color_components=anchors,
            contribution_kind=self.contribution_kind,
            reduction=PhysicsReduction(kind, ()),
            model_parameters=(),
            # A mapped process selects its own helicity rows and flows
            # (``V2ObservablesRuntime.selection_catalogue``); NLC, full
            # colour and loop-induced processes their helicity rows only.
            selector_capabilities=("helicity", "color_flow")
            if anchors
            else ("helicity",),
        )

    def _structural_zeros(self) -> frozenset[tuple[int, ...]]:
        """The helicity configurations (values on the process's own legs,
        as ``_helicity_rows``) whose Born amplitude vanishes structurally at
        every point: no Born term of the tree program reaches their row
        (``structural_born_rows``, read from the program's Born part without
        loading it). A Born-interfered virtual of such a configuration is
        exactly zero. A loop-induced process has no Born, none."""

        with self._lock:
            if self._structural is not None:
                return self._structural
            zeros: frozenset[tuple[int, ...]] = frozenset()
            reader = getattr(self._native, "structural_born_rows", None)
            observables = self._native_process.observables
            if not self._induced and reader is not None and observables is not None:
                flags = reader(self._native_process.trees.executor_argument()[0])
                rows = [
                    tuple(int(h) for _leg, h in sorted(row))
                    for row in observables.record["rows"]
                ]
                if flags is not None and len(flags) == len(rows):
                    stored = {
                        tuple(int(h) for h in r) for r in self._physics["helicities"]
                    }
                    dead = [
                        row for row, live in zip(rows, flags, strict=True) if not live
                    ]
                    if all(row in stored for row in dead):
                        member = self._member
                        if member is not None and member.alias:
                            dead = [
                                tuple(row[leg] for leg in member.legs) for row in dead
                            ]
                        zeros = frozenset(dead)
            self._structural = zeros
            return zeros

    def _helicity_rows(self) -> list[tuple[int, ...]]:
        """The stored helicity rows, on a mapped process's legs in its own
        sorted order (as its resolved rows, ``V2ObservablesRuntime``)."""

        rows = [tuple(int(h) for h in row) for row in self._physics["helicities"]]
        if self._member is None or not self._member.alias:
            return rows
        legs = self._member.legs
        return sorted(tuple(row[leg] for leg in legs) for row in rows)

    def _flows(self) -> tuple[Any, ...]:
        """The stored leading-colour flows (none below leading colour)."""

        from .selection import Flow

        record = self._native_process.observables.record
        return tuple(Flow.from_record(flow) for flow in record.get("color_flows", ()))

    def _public_flows(self) -> tuple[Any, ...]:
        """The stored leading-colour flows on the selected process's legs: a
        permuted mapped process reads each word through its member legs
        (representative label ``legs[i] + 1`` is its label ``i + 1``), in
        the spelling and order a single-process artifact of its own
        expression gives them (``selection.member_flows``)."""

        from .selection import member_flows

        flows = self._flows()
        if self._member is None or not self._member.alias:
            return flows
        if not self._color_reference():
            return member_flows(flows, self._member.legs, self._colours)
        # Colour selectors that shape the flow list: the order of the
        # spelling's own plan with the card's selectors (``_fresh_flow_order``),
        # when it lists exactly these flows; else the stored order, selected by
        # ID only (``_ordinals_refused``).
        found = member_flows(flows, self._member.legs, self._colours, keep_order=True)
        order = self._fresh_flow_order
        if order is None or sorted(order) != sorted(flow.id for flow in found):
            return found
        position = {identifier: k for k, identifier in enumerate(order)}
        return tuple(sorted(found, key=lambda flow: position[flow.id]))

    def _color_reference(self) -> bool:
        """Whether the card's colour selectors may shape the flow list (a
        reference colour order, a sector cap or fixed sector ids, from the
        artifact's verified effective configuration), or cannot be
        established (no verified configuration): the mapped process's flows
        then keep the stored order and are selected by ID
        (``_ordinals_refused``)."""

        if self._card_selectors is None:
            return True
        return bool(self._card_selectors)

    def _ordinals_refused(self) -> bool:
        """Whether a mapped process's flow ordinals are refused: its
        request's colour selectors shape the flow list and the plan of its
        own spelling with those selectors does not list exactly the stored
        flows (they keep other flows on its legs), so no listing reproduces
        a fresh artifact's ordinals; flows are then selected by ID
        (``selection.Catalogue.ordinals``)."""

        if self._member is None or not self._member.alias:
            return False
        if not self._color_reference():
            return False
        order = self._fresh_flow_order
        return order is None or sorted(order) != sorted(
            flow.id for flow in self._public_flows()
        )

    @cached_property
    def _notices(self) -> tuple[str, ...]:
        """The process's notices (``qcd_subset``), from its stored request
        and model on the first ``inspect``."""

        from .qcd_subset import stored_model, stored_notice

        notice = stored_notice(
            self._execution["request"],
            self._expression,
            lambda: stored_model(self._manifest.root),
        )
        return () if notice is None else (notice,)

    def inspect(self) -> Mapping[str, object]:
        with self._lock:
            return deepcopy(
                {
                    "artifact_id": self.artifact_id,
                    "process_id": self._public_id,
                    "representative_process_id": self._process_id,
                    **(
                        {"external_permutation": list(self.external_permutation)}
                        if self._group_member is not None
                        else {}
                    ),
                    "process": self._expression,
                    "engine": ENGINE,
                    **self._metadata,
                    "plan_sha256": self._execution["plan_sha256"],
                    "scaleless_plan_sha256": self._admission["scaleless_plan_sha256"],
                    "plan_bytes": self._admission["plan_bytes"],
                    "point_inputs": self._execution["point_inputs"],
                    # The certified symmetric-group FFT of the stored seeds
                    # (design §7.3): its orbit pairs, 0 without a record.
                    "seed_fourier_pairs": sum(
                        len(job["pairs"])
                        for job in (
                            self._native_process.record.get("fourier") or {}
                        ).get("jobs", ())
                    ),
                    "native_admission": {
                        key: self._admission[key]
                        for key in ("runtime_capability", "legs", "rows", "columns")
                    },
                    "request": self._execution["request"],
                    "load_seconds": self._load_seconds,
                    "default_arithmetic": self.default_arithmetic,
                    "default_precision": self.default_precision,
                    "requested_r2_strategy": self._default_r2.value,
                    "effective_r2_strategy": "model",
                    # The reduction backend (m-lit Q17 / Q18): the request of
                    # a call that names none, the artifact's generation
                    # default, the per-type default of "auto" and what the
                    # native extension serves (backend -> carriers).
                    "reduction": self._reduction_summary(),
                    # The load-time runtime options in effect (their
                    # defaults where none was given; ``threads`` None:
                    # rayon's rule); ``Runtime.inspect`` adds the call options.
                    "runtime_options": self._runtime_options(),
                    **({} if self._colour_zero is None else self._colour_zero),
                    "parameter_overrides": dict(self._parameters),
                    "scale_input": "explicit positive mu_r2, scalar or per point",
                    "stability_checks": (
                        "rotations (count or exact rotations) and the "
                        "reduction-direction check, optionally rescaled; none "
                        "by default"
                    ),
                    # The built-in rescue (``loops.v2.rescue``): a
                    # VirtualRescuePolicy per evaluate call or at load.
                    "rescue_available": True,
                    "default_rescue_levels": (
                        None if self._rescue is None else len(self._rescue.levels)
                    ),
                    "accuracy_established": False,
                    **(
                        {"conventions": self._conventions}
                        if self._conventions is not None
                        else {}
                    ),
                    # What a QCD-only request leaves out (absent otherwise).
                    **(
                        {"notices": list(notices)} if (notices := self._notices) else {}
                    ),
                }
            )

    # -- evaluation ---------------------------------------------------------------

    def _carrier(
        self, arithmetic: str | None, precision: int | None
    ) -> tuple[str, Any]:
        """(public arithmetic, v2 ``Precision``) of one call: an explicit
        arithmetic, else the load-time default at the digits that select it
        (the load's, 16 when it named none: ``_carrier_digits``), else
        binary64 at 16 digits and arbitrary precision otherwise."""

        from .assemble import Precision

        digits = self.default_precision if precision is None else _digits(precision)
        carrier = _arithmetic(arithmetic) or (
            self.default_arithmetic if digits == self._carrier_digits else None
        )
        carrier = carrier or ("double" if digits == 16 else "arbitrary")
        if carrier == "double":
            return carrier, Precision.double()
        if carrier == "double-double":
            return carrier, Precision.double_double()
        return carrier, Precision.arbitrary(digits)

    def _lane_rescue_of(self, chosen: object) -> bool:
        """A call's lane rescue: its own (``lane_rescue=``), else the
        runtime's (``Runtime.load``), else the native policy's default
        (``reduction.default_lane_rescue``: on)."""

        from .reduction import default_lane_rescue

        if chosen is not None:
            return lane_rescue_value(chosen)
        return default_lane_rescue() if self._lane_rescue is None else self._lane_rescue

    def evaluate(self, momenta: Momenta, **options: Any) -> VirtualEvaluation:
        """``_evaluate`` (the virtual of every point) with the call's lane
        rescue (``lane_rescue``: the call's, else the runtime's, else on;
        ``reduction.lane_rescue``)."""

        from .reduction import lane_rescue

        chosen = options.pop("lane_rescue", None)
        on = self._lane_rescue_of(chosen)
        with lane_rescue(on):
            return self._evaluate(momenta, **options)

    def _evaluate(
        self,
        momenta: Momenta,
        *,
        helicities: Sequence[str] | None = None,
        color_flows: Sequence[str] | None = None,
        precision: int | None = None,
        arithmetic: str | None = None,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None = None,
        r2_strategy: str | None = None,
        stability: VirtualRescuePolicy | None = None,
        poles: PoleSelection | str | None = None,
        stability_checks: VirtualStabilityChecks | None = None,
        on_failure: Literal["best-effort", "return", "raise"] = "best-effort",
        reduction: str | None = None,
        reduction_target: float | None = None,
        reduction_unchecked: bool | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        inherited_floor_weight: float | None = None,
        helicity_by_point: Sequence[str] | None = None,
        color_flow_by_point: Sequence[str] | None = None,
    ) -> VirtualEvaluation:
        """The virtual of every point in one carrier, or under a rescue
        policy (``stability``, else the load-time default; ``loops.v2.
        rescue``) level by level from the original exact inputs.
        ``inherited_floor_weight``: the runtime options' floor weight for
        empty per-call checks, which still select a plain call (applied
        after the policy is decided, ``Runtime._v2_options``).
        ``reduction`` overrides the runtime's reduction-backend request for
        the call (resolved once per carrier, before any point is
        evaluated), ``reduction_target`` its target accuracy (a rescue
        level's own target drives its level), ``reduction_unchecked`` its
        unchecked setting (every level's and the per-point fallback's
        reductions; m-lit lit-unchecked). With the default policy
        (``VirtualRescuePolicy()``) a loop-induced call requesting ``"auto"``
        runs the loop-induced default stack (``rescue.default_stack``).
        ``kinematics_improvement`` and ``kinematics_improvement_binary64``
        (default: the runtime's, else MadLoop's variant above binary64, off
        in binary64; ``pyamplicol.kinematics``) improve each carrier's
        points from the caller's exact inputs before anything is evaluated
        in that carrier, in the caller's leg order; each lane diagnostic
        records it (``VirtualLaneDiagnostic.kinematics``).
        ``helicity_by_point`` selects one helicity per point, the batch in
        one native call (``V2ObservablesRuntime._evaluate_selected``); a
        selection of every helicity configuration and no colour flow is the
        inclusive evaluation (``_selection``)."""

        from pyamplicol.kinematics import with_kinematics
        from pyamplicol.runtime.virtual import _inputs, v2_options

        from .rescue import default_stack, rescue, rescue_policy

        if color_flow_by_point is not None:
            raise CompatibilityError(
                "color_flow_by_point is not served by v2 virtual runtimes; "
                "select colour flows for the whole batch (color_flows=...)"
            )
        if helicity_by_point is not None and len(helicity_by_point) != len(momenta):
            raise ValueError(
                "helicity_by_point needs one helicity selector per point: "
                f"{len(helicity_by_point)} for {len(momenta)} points"
            )
        helicities, helicity_by_point = self._selection(
            helicities, color_flows, helicity_by_point
        )

        kinematics = self._kinematics(
            kinematics_improvement, kinematics_improvement_binary64
        )
        # ONE immutable parameter snapshot for the whole call, taken at its
        # entry: every route (the selected one passes it down) and every
        # rescue level, the improvement, the screen and the evaluation take
        # it (a concurrent set_model_parameters acts on later calls only).
        with self._lock:
            entry_parameters = dict(self._parameters)

        policy = rescue_policy(
            stability,
            default=self._rescue,
            arithmetic=arithmetic,
            precision=precision,
            default_precision=self.default_precision,
            stability_checks=stability_checks,
        )
        if (
            policy is None
            and inherited_floor_weight is not None
            and stability_checks is not None
            and stability_checks.floor_weight is None
        ):
            stability_checks = replace(
                stability_checks, floor_weight=inherited_floor_weight
            )
        selected = bool(helicities or color_flows or helicity_by_point)
        if policy is not None:
            requested = self._requested(reduction)
            policy = default_stack(
                policy,
                self.contribution_kind,
                requested,
                self._reduction(
                    requested,
                    "double",
                    _routes.RESOLVED if selected else _routes.SUMMED,
                ).fallback,
            )
        choices = self._reduction_choices(
            reduction,
            arithmetic,
            precision,
            policy,
            _routes.RESOLVED if selected else _routes.SUMMED,
            stability_checks,
            reduction_target,
            reduction_unchecked,
        )
        if selected:
            # A leading-colour selection (``selection``): one summed output
            # of the stored resolved columns.
            carrier_options = (
                self._observable_options(precision, arithmetic, {})
                if policy is None
                else {}
            )
            return cast(
                VirtualEvaluation,
                self._observable_runtime().evaluate(
                    momenta,
                    helicities=helicities,
                    color_flows=color_flows,
                    helicity_by_point=helicity_by_point,
                    mu_r2=mu_r2,
                    r2_strategy=r2_strategy,
                    stability=policy,
                    poles=poles,
                    stability_checks=stability_checks,
                    on_failure=on_failure,
                    reductions=choices,
                    kinematics_improvement=kinematics.setting,
                    kinematics_improvement_binary64=kinematics.binary64,
                    _parameters=entry_parameters,
                    **carrier_options,
                ),
            )
        selection, checks = v2_options(
            r2_strategy=r2_strategy,
            poles=poles,
            stability_checks=stability_checks,
            on_failure=on_failure,
        )
        if selection.value not in self._metadata["poles"]:
            # A loop-induced process serves "all" and "none" (its UV and IR
            # parts are not additive in |A|^2, m-lit PLAN §2.a.7).
            raise CompatibilityError(
                f"the pole selection {selection.value!r} is not served by this "
                f"{self._metadata['contribution_kind']} process (it serves "
                f"{list(self._metadata['poles'])})"
            )
        # v2_options refused direct R2.
        r2 = self._default_r2 if r2_strategy is None else R2Strategy(r2_strategy)
        carrier, setting = (
            self._carrier(arithmetic, precision) if policy is None else (None, None)
        )
        # The caller's exact inputs, in the caller's leg order: each carrier
        # improves them (m-lit lit-psimprove) before the member's map to the
        # representative's legs.
        caller, scales = _inputs(momenta, mu_r2, self.external_count)
        improver = self._improver(kinematics, entry_parameters)

        def mapped(points: list[Any]) -> list[Any]:
            if self._member is None:
                return points
            return [self._member.point(point) for point in points]

        with self._lock:
            parameters = entry_parameters
            if policy is None:
                points, records = improver.level(caller, scales, setting)
                # The shell-consistency screen on the points this carrier
                # evaluates (``kinematics``), in the caller's legs.
                choice = choices[cast(str, carrier)]
                shell = self._shell(
                    momenta, points, scales, setting, choice, parameters
                )
                return with_kinematics(
                    self._evaluate_level(
                        mapped(points),
                        scales,
                        parameters,
                        cast(str, carrier),
                        setting,
                        r2,
                        selection,
                        checks,
                        on_failure,
                        choice,
                        shell=shell,
                    ),
                    records,
                )

            last = policy.levels[-1]

            def level(indices: tuple[int, ...], rung: Any) -> VirtualEvaluation:
                carrier, setting = self._carrier(rung.arithmetic, rung.precision)
                # Every level from the original exact inputs (never an
                # improved point of another level).
                points, records = improver.level(
                    [caller[i] for i in indices], [scales[i] for i in indices], setting
                )
                level_scales = [scales[i] for i in indices]
                shell = self._shell(
                    [momenta[i] for i in indices],
                    points,
                    level_scales,
                    setting,
                    choices[rung],
                    parameters,
                )
                return with_kinematics(
                    self._evaluate_level(
                        mapped(points),
                        level_scales,
                        parameters,
                        carrier,
                        setting,
                        r2,
                        selection,
                        rung.checks,
                        # Only the last level serves best-effort values
                        # (``on_failure="best-effort"``); the earlier ones
                        # return their refused points to the next level.
                        (
                            "best-effort"
                            if on_failure == "best-effort" and rung is last
                            else "return"
                        ),
                        choices[rung],
                        shell=shell,
                    ),
                    records,
                )

            return rescue(policy, len(caller), level, on_failure=on_failure)

    def _selection(
        self,
        helicities: Sequence[str] | None,
        color_flows: Sequence[str] | None,
        helicity_by_point: Sequence[str] | None,
    ) -> tuple[Sequence[str] | None, Sequence[str] | None]:
        """The call's (helicities, helicity_by_point): a per-point selection
        naming one helicity for every point is that batch-wide selection,
        and a selection of every helicity configuration with no colour
        flow is no selection (the inclusive executor, as tree runtimes
        treat a complete selector set). IDs are compared by the rows they
        name (``h<k>`` and ``h:<values>`` alike)."""

        if helicity_by_point is not None:
            if helicities:
                raise ValueError(
                    "helicities and helicity_by_point are mutually exclusive"
                )
            if len(set(helicity_by_point)) == 1 and helicity_by_point:
                helicities, helicity_by_point = (helicity_by_point[0],), None
            elif helicity_by_point:
                catalogue = self._observable_runtime().selection_catalogue()
                rows = [
                    catalogue.resolve([name], None)[0] for name in helicity_by_point
                ]
                if len(set(rows)) == 1:
                    helicities, helicity_by_point = (helicity_by_point[0],), None
        if helicities and not color_flows:
            catalogue = self._observable_runtime().selection_catalogue()
            rows, _ = catalogue.resolve(helicities, None)
            if rows is not None and rows >= frozenset(catalogue.rows):
                helicities = None
        return helicities, helicity_by_point

    def _reduction(
        self, requested: str, carrier: str, route: Route
    ) -> VirtualReduction:
        """The reduction backend of ``requested`` at ``carrier`` on ``route``
        (``loops.v2.reduction.resolve`` for this process's contribution kind,
        the native extension and the backends the route's executor runs;
        fixed per runtime, so cached)."""

        key = (requested, carrier, route)
        found = self._reductions.get(key)
        if found is None:
            from .reduction import resolve

            found = resolve(
                requested,
                contribution=self.contribution_kind,
                carrier=carrier,
                native=self._native,
                route=route,
                admitted=self._admitted,
            )
            self._reductions[key] = found
        return found

    def _reduction_summary(self) -> dict[str, object]:
        """``inspect``'s reduction-backend record."""

        from .reduction import (
            BACKENDS,
            auto_default,
            default_target,
            default_unchecked,
            native_backends,
        )

        return {
            "requested": self._reduction_request,
            "artifact_default": self._execution["request"].get("reduction", "auto"),
            # The one helper (``reduction_policy::auto_default``).
            "auto_default": auto_default(self.contribution_kind, self._admitted),
            # The target accuracy of a call that sets none (m-lit F3).
            "target": (
                default_target()
                if self._reduction_target is None
                else self._reduction_target
            ),
            # The unchecked setting of a call that sets none (m-lit
            # lit-unchecked).
            "unchecked": (
                default_unchecked()
                if self._reduction_unchecked is None
                else self._reduction_unchecked
            ),
            # The backends the artifact admits (m-lit lit-eft: TIR-only).
            "admitted": sorted(BACKENDS if self._admitted is None else self._admitted),
            "native": {
                name: sorted(carriers)
                for name, carriers in native_backends(self._native).items()
            },
        }

    def _requested(self, reduction: str | None) -> str:
        """A call's reduction request: its own, else the runtime's."""

        return (
            self._reduction_request
            if reduction is None
            else reduction_request(reduction)
        )

    def _reduction_choices(
        self,
        reduction: str | None,
        arithmetic: str | None,
        precision: int | None,
        policy: VirtualRescuePolicy | None,
        route: Route,
        checks: VirtualStabilityChecks | None = None,
        target: float | None = None,
        unchecked: bool | None = None,
    ) -> dict[Any, VirtualReduction]:
        """The reduction backend of a call on ``route``, resolved before any
        point is evaluated: keyed by the call's carrier, or under a rescue
        policy by each ``VirtualRescueLevel``, resolved once per level for
        its carrier from the level's own request (``VirtualRescueLevel.
        reduction``; ``"auto"`` takes the call's; m-lit Q17 / Q22). The
        effective backend is one the route's executor runs (the guard of
        every route, ``reduction.Route``): an explicit backend that cannot
        serve one of them is refused typed, ``auto`` falls back with its
        reason (m-lit Q17 / Q18; never a silent switch). With the
        cross-backend check (``checks``) the other backend must serve the
        carrier as well (refused typed otherwise). Each choice carries its
        target accuracy (``VirtualReduction.target``): a level's own target
        under a policy, else the call's ``target``, else the runtime's
        (m-lit F3 (a)), and the unchecked setting (``VirtualReduction.
        unchecked``): the call's ``unchecked``, else the runtime's, else
        off, for every level (m-lit lit-unchecked)."""

        from .reduction import default_unchecked

        requested = self._requested(reduction)
        call_unchecked = (
            reduction_unchecked_value(unchecked)
            if unchecked is not None
            else self._reduction_unchecked
            if self._reduction_unchecked is not None
            else default_unchecked()
        )
        if policy is not None:
            # The levels own their checks (``rescue.RESCUE_OWNS_CARRIER``)
            # and their targets.
            levels = {
                level: replace(
                    self._reduction(
                        level.backend_request(requested),
                        self._carrier(level.arithmetic, level.precision)[0],
                        route,
                    ),
                    target=level.target,
                    unchecked=call_unchecked,
                )
                for level in policy.levels
            }
            # The policy refuses a repeated (precision bits, reduction) pair
            # of its levels' requests; an "auto" level may resolve to the
            # backend another level at its precision names (e.g. a binary64
            # "auto" and a binary64 "ninjars" level on a Born-interfered
            # call), which would evaluate the same points again on the same
            # backend and carrier: refused the same way, before any point.
            pairs = [
                (level.precision_bits, choice.effective)
                for level, choice in levels.items()
            ]
            if len(set(pairs)) != len(pairs):
                raise ValueError(
                    "two rescue levels at the same precision differ in their "
                    "reduction backend: repeated (precision bits, backend) pair "
                    f"in this call's resolved levels {pairs}"
                )
            return levels
        carrier = self._carrier(arithmetic, precision)[0]
        from .reduction import default_target

        # The call's target, else the runtime's, else the policy's default.
        call_target = (
            reduction_target_value(target)
            if target is not None
            else self._reduction_target
            if self._reduction_target is not None
            else default_target()
        )
        choice = replace(
            self._reduction(requested, carrier, route),
            target=call_target,
            unchecked=call_unchecked,
        )
        # (A checks value of another type is refused by ``v2_options``.)
        if getattr(checks, "cross_backend", False) is True:
            from .reduction import cross, text

            try:
                self._reduction(cross(choice.effective), carrier, route)
            except ReductionUnavailable as error:
                raise ReductionUnavailable(text("cross", detail=str(error))) from error
        return {carrier: choice}

    def _evaluate_level(
        self,
        points: list[list[list[str]]],
        scales: list[str],
        parameters: dict[str, str],
        carrier: str,
        setting: Any,
        r2: R2Strategy,
        selection: PoleSelection,
        checks: VirtualStabilityChecks,
        on_failure: str,
        reduction: VirtualReduction,
        shell: Any = None,
    ) -> VirtualEvaluation:
        """One batch of exact points in one carrier with one set of checks
        (the whole ``evaluate`` without a rescue policy, and each level of
        one), on the ``reduction`` backend (one the native executor runs,
        ``_reduction_choices`` on ``reduction.SUMMED``) at its target, with
        its per-point fallback (``reduction.with_fallback``: the points it
        refuses or fails again on NinjaRS at ``carrier``, each served one
        guarded by its reduction-direction check against the target,
        recorded per point; a fallback point's cross-backend check is not
        run, m-lit R6). ``shell``: the call's shell-consistency screen in
        this carrier (``kinematics.ShellCheck``; None in the unchecked mode),
        which every lane records and whose marks the served lanes carry."""

        from .reduction import with_fallback

        def run(
            indices: list[int] | None, own: VirtualStabilityChecks
        ) -> tuple[list[Any], dict[int, list[str]]]:
            if indices is None:
                return self._run(points, scales, parameters, setting, selection, own)
            return self._run(
                [points[i] for i in indices],
                [scales[i] for i in indices],
                parameters,
                setting,
                selection,
                own,
            )

        results, failures, served = with_fallback(
            run,
            reduction,
            len(points),
            checks,
            carrier,
            best_effort=on_failure == "best-effort",
        )
        if failures and on_failure == "raise":
            index = min(failures)
            raise EvaluationError(
                f"v2 virtual evaluation failed at point {index}: "
                + "; ".join(failures[index])
            )
        return self._result(
            results,
            failures,
            setting,
            carrier,
            r2,
            selection,
            checks,
            reduction,
            served,
            shell,
        )

    def _run(
        self,
        points: list[list[list[str]]],
        scales: list[str],
        parameters: dict[str, str],
        setting: Any,
        poles: PoleSelection,
        checks: VirtualStabilityChecks,
    ) -> tuple[list[Any], dict[int, list[str]]]:
        """One batch through the native executor in the pole mode ``poles``
        (``loops.v2.poles``): the per-point results (``None`` for a failed
        point) and the failures (a failed point fails alone,
        ``plan_export.FailedPoints``; so do the points of a mu_R^2 at which a
        counterterm coupling is not finite, ``isolate_scale_failures``)."""

        from pyamplicol.runtime.virtual import isolate_scale_failures

        from .plan_export import FailedPoints

        if not points:
            return [], {}
        # (Equal texts are one scale: the exact values are compared only when
        # the texts differ.)
        if (
            len(set(scales)) > 1
            and len({Fraction(scale) for scale in scales}) > 1
            and self._scale_partitioned(poles)
        ):
            return self._run_per_scale(
                points, scales, parameters, setting, poles, checks
            )

        def batch(indices: list[int]) -> tuple[list[Any], dict[int, list[str]]]:
            try:
                return (
                    list(
                        self._executor_for(poles).evaluate(
                            [points[i] for i in indices],
                            [scales[i] for i in indices],
                            parameters=parameters,
                            precision=setting,
                            poles=poles.value,
                            stability=checks.to_checks() if checks.enabled else None,
                        )
                    ),
                    {},
                )
            except FailedPoints as failed:
                return list(failed.results), dict(failed.failures)

        return isolate_scale_failures(batch, scales)

    def _scale_partitioned(self, poles: PoleSelection) -> bool:
        """Whether a batch of mixed mu_R^2 runs per scale: the stored tree
        program (or, for "uv" and "ir", its certified-scaleless companion's)
        has Born couplings, kernel constants or masses that depend on the
        renormalisation scale (``native_trees.scale_dependent_shared``, a
        running-coupling or MSbar-mass model), as the SDK's
        ``V2Runtime::evaluate`` partitions."""

        from .native_trees import scale_dependent_shared

        process = self._native_process
        trees = [process.trees]
        if splits_poles(poles) and process.scaleless is not None:
            trees.append(process.scaleless.trees)
        return any(scale_dependent_shared(item) for item in trees)

    def _run_per_scale(
        self,
        points: list[list[list[str]]],
        scales: list[str],
        parameters: dict[str, str],
        setting: Any,
        poles: PoleSelection,
        checks: VirtualStabilityChecks,
    ) -> tuple[list[Any], dict[int, list[str]]]:
        """``_run`` per exact mu_R^2 (first-seen order), each part a batch of
        one scale; results and failures in the caller's point order."""

        parts: dict[Fraction, list[int]] = {}
        for index, scale in enumerate(scales):
            parts.setdefault(Fraction(scale), []).append(index)
        results: list[Any] = [None] * len(points)
        failures: dict[int, list[str]] = {}
        for indices in parts.values():
            found, failed = self._run(
                [points[i] for i in indices],
                [scales[i] for i in indices],
                parameters,
                setting,
                poles,
                checks,
            )
            for local, index in enumerate(indices):
                results[index] = found[local]
            failures.update({indices[local]: v for local, v in failed.items()})
        return results, failures

    def _result(
        self,
        results: list[Any],
        failures: Mapping[int, Sequence[str]],
        setting: Any,
        carrier: str,
        r2: R2Strategy,
        poles: PoleSelection,
        checks: VirtualStabilityChecks,
        reduction: VirtualReduction | None = None,
        served: Mapping[int, VirtualReduction] | None = None,
        shell: Any = None,
    ) -> VirtualEvaluation:
        """The public result of a batch; ``served`` maps the points the
        per-point fallback evaluated again to their own reduction record;
        ``shell`` the mass-shell measure every lane records."""

        from pyamplicol.runtime.virtual import v2_public_estimate

        from .reduction import rescued_checks

        with_poles = computes_poles(poles)
        bits = _precision_bits(carrier, setting.digits)
        detail = (
            "accuracy is estimated only by the requested stability checks"
            if checks.enabled
            else "no stability check was requested, so the accuracy is not estimated"
        )
        if self._colour_zero is not None and self._colour_zero["exact_colour_zero"]:
            # The colour-zero record (m-lit Q13): exactly 0, not a numerical
            # zero.
            detail = (
                "exact colour zero: every colour coefficient of the loop "
                "amplitude vanishes at N_c = 3 (colour algebra), the value is "
                "exactly 0"
            )
        elif self._colour_zero is not None and self._colour_zero.get("exact_fold_zero"):
            # The fold zero (M-LIT lit-fold, USER ~22:39): exactly 0 by the
            # engine's exact algebra, with the certificate's failure bound.
            certificate = self._colour_zero["fold_certificate"]
            detail = (
                "exact fold zero: the exact test certified the loop chains "
                "proportional and their weights cancel exactly (F_p, p = "
                f"{certificate['prime']}, {certificate['points']} point(s), "
                f"{certificate['identities']} identities, failure bound "
                f"{certificate['failure_bound']:.3g} <= "
                f"{certificate['failure_probability']:.3g}), the value is "
                "exactly 0"
            )
        arithmetic = cast(Literal["double", "double-double", "arbitrary"], carrier)
        contraction = self._contraction(results)
        born_values: list[tuple[Any, ...] | None] = []
        values: list[tuple[LaurentCoefficients, ...] | None] = []
        diagnostics: list[VirtualLaneDiagnostic] = []
        estimates: list[VirtualStabilityEstimate | None] = []
        parts: list[VirtualPoleParts | None] = []
        # The canonical form of each order, once per call (every point has
        # the same orders).
        orders: dict[Any, Any] = {}

        def canonical(order: Any) -> Any:
            found = orders.get(order)
            if found is None:
                found = orders[order] = canonical_order(order)
            return found

        # A Born order a point lacks reads the carrier's zero.
        zero = _zero(carrier)

        for index, result in enumerate(results):
            if result is None:
                reason = "; ".join(failures.get(index, ["failed"]))
                born_values.append(None)
                values.append(None)
                estimates.append(None)
                parts.append(None)
                diagnostics.append(
                    VirtualLaneDiagnostic(
                        "failed",
                        arithmetic,
                        bits,
                        False,
                        reason,
                        failures=(
                            VirtualFailureDiagnostic(
                                index, None, None, None, "v2-evaluation", reason
                            ),
                        ),
                        primary_color_contraction=contraction,
                        reduction=(served or {}).get(index, reduction),
                        mass_shell=None if shell is None else shell.defects[index],
                    )
                )
                continue
            born = {canonical(order): value for order, value in result.born.items()}
            virtual = {
                canonical(sector): laurent
                for sector, laurent in result.components["virtual"].items()
            }
            born_values.append(
                tuple(born.get(order, zero) for order in self._born_orders)
            )
            values.append(
                tuple(
                    LaurentCoefficients(*virtual[sector.order].coefficients)
                    if with_poles
                    else LaurentCoefficients(
                        virtual[sector.order].finite, *_ABSENT_POLES
                    )
                    for sector in self._sectors
                )
            )
            own = (served or {}).get(index)
            estimate = v2_public_estimate(
                result.stability,
                with_poles,
                contribution=self.contribution_kind,
                sectors=[sector.order for sector in self._sectors],
            )
            if own is not None and estimate is not None and checks.cross_backend:
                # The fallback point's cross-backend check is not run (R6).
                estimate = replace(
                    estimate, not_run=(*estimate.not_run, (CROSS, own.reason))
                )
            estimates.append(estimate)
            parts.append(self._pole_parts(result) if splits_poles(poles) else None)
            best = None if own is None else own.best_effort
            rescue = (
                VirtualLaneRescue.of(result.lane_rescue)
                if served_by_lane_rescue(result.lane_rescue)
                else None
            )
            own_rescue = VirtualReductionRescue.of(result.lane_rescue)
            # A rescued point names its lane rescue (review B2), as the
            # observables runtime's diagnostics do.
            text = (
                detail
                if rescue is None
                # The clause on the estimate only when the rescaled check was
                # added (review m-a: not with a reduction check of the call's).
                else detail
                + "; "
                + rescue_text(rescue, rescued_checks(checks) is not None)
            )
            if own_rescue is not None:
                text += "; " + reduction_rescue_text(own_rescue)
            # Lanes served without accuracy evidence (below the resolution of
            # their own terms; outside NinjaRS's rescue domain without refined
            # kinematics): the value is returned, its accuracy is not
            # established.
            uncertified = uncertified_reasons(result.lane_rescue)
            if shell is not None and index in shell.reasons:
                # The shell-consistency screen's mark (``kinematics``), with
                # every other reason.
                uncertified = (*uncertified, shell.reasons[index])
            text += uncertified_detail(uncertified)
            diagnostics.append(
                VirtualLaneDiagnostic(
                    "success" if best is None else "best-effort",
                    arithmetic,
                    bits,
                    False,
                    text if best is None else best_effort_detail(best),
                    failures=(
                        ()
                        if best is None
                        else (
                            VirtualFailureDiagnostic(
                                index, None, None, None, "v2-evaluation", best.refusal
                            ),
                        )
                    ),
                    primary_color_contraction=contraction,
                    reduction=(served or {}).get(index, reduction),
                    finiteness=result.finiteness,
                    lane_rescue=rescue,
                    reduction_rescue=own_rescue,
                    uncertified=uncertified,
                    mass_shell=None if shell is None else shell.defects[index],
                )
            )
        return VirtualEvaluation(
            tuple(born_values),
            tuple(values),
            self._born_orders,
            self._sectors,
            tuple(diagnostics),
            R2Selection(r2, R2Strategy.MODEL, "v2 artifacts carry model R2 rules"),
            color_accuracy=cast(
                Literal["lc", "nlc", "full"], self._metadata["color_accuracy"]
            ),
            poles=poles,
            stability=tuple(estimates) if checks.enabled else None,
            pole_parts=tuple(parts) if splits_poles(poles) else None,
            contribution=self.contribution_kind,
        )

    def _contraction(self, results: Sequence[Any]) -> VirtualColorContraction:
        """The seed contraction a batch ran (design §7.3): the certified
        symmetric-group orbit pairs of the stored seed Fourier record by the
        FFT (``PointResult.colour_contraction``), or every weight directly."""

        from .colour import SYMMETRIC_GROUP_FFT

        requested = self._execution["request"]["colour_contraction"]
        requested = {"fft": SYMMETRIC_GROUP_FFT}.get(requested, requested)
        algorithm = next(
            (result.colour_contraction for result in results if result is not None),
            "direct",
        )
        fourier = self._native_process.record.get("fourier")
        if algorithm == SYMMETRIC_GROUP_FFT and fourier is not None:
            return VirtualColorContraction(
                requested,
                SYMMETRIC_GROUP_FFT,
                "the certified symmetric-group orbit pairs of the native seeds "
                "are contracted by the FFT in the carrier, the other colour "
                "weights K[c, b] directly",
                regular_kernels=sum(len(job["pairs"]) for job in fourier["jobs"]),
            )
        reason = (
            "native seeds contract the exact colour weights K[c, b] directly"
            if fourier is None
            else "the requested contraction is direct"
        )
        return VirtualColorContraction(requested, "direct", reason)

    def _pole_parts(self, result: Any) -> VirtualPoleParts:
        """Both origins' parts of a split result by component
        (``PointResult.pole_origins``), per public sector."""

        origins = result.pole_origins

        def sectors(origin: str, name: str) -> tuple[LaurentCoefficients, ...]:
            laurents = {
                canonical_order(sector): laurent
                for sector, laurent in origins[origin][name].items()
            }
            return tuple(
                LaurentCoefficients(*laurents[sector.order].coefficients)
                for sector in self._sectors
            )

        return VirtualPoleParts(
            *(
                {name: sectors(origin, name) for name in POLE_COMPONENTS}
                for origin in POLE_ORIGINS
            )
        )

    # -- observables (``runtime.virtual.V2ObservablesRuntime``) -----------------

    def _observable_options(
        self, precision: int | None, arithmetic: str | None, options: dict[str, Any]
    ) -> dict[str, Any]:
        """The arithmetic of one observable call (``_carrier``'s rule) and the
        options ``V2ObservablesRuntime`` validates itself."""

        carrier, setting = self._carrier(arithmetic, precision)
        digits = None if carrier != "arbitrary" else setting.digits
        return {
            **options,
            "arithmetic": carrier,
            "precision": 16 if digits is None else digits,
        }

    def _observable_call(
        self,
        name: str,
        args: tuple[Any, ...],
        precision: int | None,
        arithmetic: str | None,
        reduction: str | None,
        options: dict[str, Any],
    ) -> Any:
        """One observable call (``V2ObservablesRuntime``) on the call's
        reduction backend, resolved before it runs (``_reduction_choices`` on
        ``reduction.RESOLVED``, with the call's target accuracy) and recorded
        in its lane diagnostics as they are built (``reductions``)."""

        target = options.pop("reduction_target", None)
        unchecked = options.pop("reduction_unchecked", None)
        chosen = options.pop("lane_rescue", None)
        rescue = self._lane_rescue_of(chosen)
        kinematics = self._kinematics(
            options.pop("kinematics_improvement", None),
            options.pop("kinematics_improvement_binary64", None),
        )
        options["kinematics_improvement"] = kinematics.setting
        options["kinematics_improvement_binary64"] = kinematics.binary64
        choices = self._reduction_choices(
            reduction,
            arithmetic,
            precision,
            options.get("stability"),
            _routes.RESOLVED,
            options.get("stability_checks"),
            target,
            unchecked,
        )
        operation = getattr(self._observable_runtime(), name)
        from .reduction import lane_rescue

        with lane_rescue(rescue):
            return operation(
                *args,
                reductions=choices,
                **self._observable_options(precision, arithmetic, options),
            )

    def evaluate_resolved(
        self,
        momenta: Momenta,
        *,
        precision: int | None = None,
        arithmetic: str | None = None,
        reduction: str | None = None,
        **options: Any,
    ) -> Any:
        """Per Born helicity row; the colour axis holds one entry per Born
        basis element at LC (``basis-<i>``) and one contracted component at
        NLC and full colour (design §8.5). A loop-induced process resolves
        its own helicity rows with one contracted component (``"full"``) or,
        with ``color_resolution="amplitude-basis"``, its amplitude-basis
        anchors (``amplitude-<t>``; ``runtime.virtual.
        V2InducedObservablesRuntime``)."""

        return self._observable_call(
            "evaluate_resolved", (momenta,), precision, arithmetic, reduction, options
        )

    def evaluate_correlated(
        self,
        momenta: Momenta,
        *,
        precision: int | None = None,
        arithmetic: str | None = None,
        reduction: str | None = None,
        **options: Any,
    ) -> VirtualEvaluation:
        return cast(
            VirtualEvaluation,
            self._observable_call(
                "evaluate_correlated",
                (momenta,),
                precision,
                arithmetic,
                reduction,
                options,
            ),
        )

    def evaluate_correlated_many(
        self,
        momenta: Momenta,
        requests: Any,
        *,
        precision: int | None = None,
        arithmetic: str | None = None,
        reduction: str | None = None,
        **options: Any,
    ) -> dict[str, VirtualEvaluation]:
        return cast(
            dict[str, VirtualEvaluation],
            self._observable_call(
                "evaluate_correlated_many",
                (momenta, requests),
                precision,
                arithmetic,
                reduction,
                options,
            ),
        )

    def available_color_correlations(self) -> tuple[Any, ...]:
        return self._observable_runtime().available_color_correlations()

    def set_spin_correlation_vectors(self, vectors: Any) -> None:
        self._observable_runtime().set_spin_correlation_vectors(vectors)

    def _checked_parameters(self, mapping: ModelParameters | None) -> dict[str, str]:
        """Real values of external model parameters, read and checked by
        name (the SDK's order, ``v2_runtime::checked_parameters``: values
        first, then names). Unknown names, the renormalisation scale
        (``mu_r2`` sets it per point) and a value other than the one a
        parameter was fixed to at generation (the record's
        ``fixed_parameters``: the request's and those the model preparation
        fixes) are refused. Other known parameters are accepted even where
        this process does not use them, as by the legacy engine: e.g. a width
        that only loop propagators carry does not enter (v2 virtuals are real
        on-shell)."""

        from .assemble import check_model_parameters

        if isinstance(mapping, Mapping) and all(isinstance(n, str) for n in mapping):
            mapping = {name: mapping[name] for name in sorted(mapping)}
        checked = check_model_parameters(
            _real_parameters(mapping),
            self._externals,
            self._scale_parameter,
            self._fixed,
            self._prepared_fixed,
            self._parameter_refusals,
        )

        if self._specialization_guards:
            from pyamplicol.models.specialization_guards import (
                exact_decimal_binding_refusal,
            )

            # Exact: the decimal value as bound against the exact value of
            # the recorded binary64 (no narrowing of the binding).
            # A float binding is compared as a binary64 (the value it is),
            # any other as the exact decimal the checks read.
            raw = mapping if isinstance(mapping, Mapping) else {}
            refusal = exact_decimal_binding_refusal(
                self._specialization_guards,
                {
                    name: raw[name] if isinstance(raw.get(name), float) else value
                    for name, value in checked.items()
                },
            )
            if refusal is not None:
                raise ValueError(refusal)
        return checked

    def _check_counterterm_binding(self, binding: Mapping[str, str]) -> None:
        """Refuse a binding (``binding``: the merged caller's values) at
        which a branch guard of the lowered counterterms that does not read
        the scale breaks, as the native core decides it at every binding of
        every runtime (``V2Executor.check_counterterm_binding``, refusal
        ``counterterm-parameter-branch``): the exact values an evaluation's
        batch binds (``native_trees.batch_parameters``: the fixed values,
        then the caller's, else the defaults). Decided by an executor the
        process holds already, else by one made for the check
        (``NativeProcess.counterterm_checker``): a binding builds no executor
        that stays, so it leaves the admitted plan program untaken."""

        if not self._guarded:
            return
        from types import SimpleNamespace

        from pyamplicol.loops.native import load_loop_native

        from .ct_assumptions import from_native
        from .native_trees import batch_parameters

        values = batch_parameters(
            self._native_process.trees,
            [SimpleNamespace(parameters={**binding, **self._fixed})],
        )
        executor = self._executor.tree_executor()
        if executor is None:
            executor = self._native_process.counterterm_checker(self._native)
        try:
            executor.check_counterterm_binding(values)
        except load_loop_native().CountertermBranchError as error:
            raise from_native(str(error)) from None

    def set_model_parameters(self, mapping: ModelParameters) -> None:
        # Validated and committed under one lock, on the merged binding: two
        # concurrent updates cannot each pass a guard their union breaks.
        with self._lock:
            parameters = self._checked_parameters(mapping)
            self._check_counterterm_binding({**self._parameters, **parameters})
            self._parameters.update(parameters)
            if self._observables is not None:
                self._observables.set_model_parameters(parameters)

    def prepare(
        self,
        *,
        arithmetic: str | None = None,
        precision: int | None = None,
        reduction: str = "auto",
        unchecked: bool = False,
        poles: str | bool = "all",
        helicities: Sequence[str] | None = None,
    ) -> None:
        """Build most of what the first evaluation in a carrier
        (``arithmetic`` and ``precision`` as for ``evaluate``) with
        ``reduction`` builds lazily, without evaluating a point (the warm
        entry, ``V2Executor.warm``): the carrier's native executor and tree
        runtime, the families' walk data, the reduction backend and, through
        one synthetic lane per (propagators, rank) class, what its first
        reductions build (TIRust: its plans and workspaces; NinjaRS: its engine
        of each class its lanes reach by the plan, ``runtime::warm_classes``,
        in double-double and arbitrary precision the generic engine with the
        cut expansions its first evaluation builds), in the ``unchecked``
        mode of the calls to come (the binary64 engine keeps one per mode).

        Left to the first call that needs it: a NinjaRS lane whose top
        coefficients vanish at its point falls into a lower class, built then;
        in binary64 the fast engine's exact fallback (the generic engine of
        the lanes at its absolute thresholds) is built on its first such lane.
        ``reduction`` is "ninjars" or "tirust", or "auto": every backend that
        both the artifact admits and the native module serves in the carrier
        (an "auto" call may run either). ``poles`` "uv" or "ir" also prepares
        the certified-scaleless companion those selections run. Values are
        unchanged; ``clear`` drops what it built. A backend the native module
        does not serve in the carrier is ``ReductionUnavailable``.
        ``helicities`` (IDs, as ``evaluate``'s) also warms that selection's
        native columns: its executor, reduction engines and row liveness
        (``V2ObservablesRuntime.prepare_selection``), so a timed loop of
        selected calls starts warm; a selection of every configuration is
        the inclusive evaluation, prepared above."""

        from .reduction import BACKENDS, native_backends

        carrier, setting = self._carrier(arithmetic, precision)
        served = native_backends(self._native)
        if reduction == "auto":
            admitted = BACKENDS if self._admitted is None else self._admitted
            backends = [
                name for name in sorted(admitted) if carrier in served.get(name, ())
            ]
        elif reduction in BACKENDS:
            if carrier not in served.get(reduction, ()):
                raise ReductionUnavailable(
                    f"reduction {reduction!r} is not built into this native "
                    f"module for the {carrier} carrier"
                )
            backends = [reduction]
        else:
            raise ValueError(
                f"reduction must be 'auto' or one of {sorted(BACKENDS)}; "
                f"got {reduction!r}"
            )
        with self._lock:
            for backend in backends:
                self._executor.prepare(
                    setting,
                    backend,
                    unchecked=bool(unchecked),
                    scaleless=poles in ("uv", "ir"),
                )
        if helicities is not None and not isinstance(helicities, str):
            helicities = list(helicities)
        elif helicities is not None:
            helicities = [helicities]
        selected, _ = self._selection(helicities, None, None)
        if selected:
            self._observable_runtime().prepare_selection(
                selected,
                arithmetic=arithmetic,
                precision=precision,
                backends=backends,
                unchecked=bool(unchecked),
            )

    def clear(self) -> None:
        """Drop the native executors (and their master caches)."""
        with self._lock:
            # The admitted plan program is released: the next executor loads
            # the plan member (``AdmittedPlan.release``).
            if self._native_process.admitted is not None:
                self._native_process.admitted.release()
            self._executor = self._native_process.executor(
                self._native, externals=self._externals, **self._thread_options()
            )
            if self._observables is not None:
                self._observables.clear()

    def mute_warnings(self) -> None:
        """No effect: v2 runtimes emit no runtime warnings."""

    def unmute_warnings(self) -> None:
        """No effect: v2 runtimes emit no runtime warnings."""


def _card_colour_selectors(
    manifest: Any, request: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The card's leading-colour selectors (``reference_color_order``,
    ``max_color_sectors``, ``selected_color_sector_ids``, those that are
    set): the request record's ``colour_selectors`` (written by this build
    whenever the card sets one; the record is covered by the artifact's
    identity); for a record without it, the artifact's effective
    configuration as the manifest declares it (the ``configuration-
    effective`` payload at the manifest's ``configuration.effective_path``,
    read only after its size and digest match the manifest's record,
    ``artifacts.manifest.verify_payload``). None when that payload is not
    declared, cannot be read, differs from
    its record or does not parse: the card's selectors cannot be
    established then (a mapped process's ordinals are refused)."""

    import tomllib

    from pyamplicol.artifacts.manifest import verify_payload

    recorded = request.get("colour_selectors")
    if isinstance(recorded, Mapping):
        return _colour_selectors(recorded)
    # The manifest names its effective configuration's path; the payload
    # declared there must be the configuration-effective record.
    path_name = (manifest.configuration or {}).get("effective_path")
    records = [
        item
        for item in manifest.payloads
        if item.role == "configuration-effective" and item.path == path_name
    ]
    if not isinstance(path_name, str) or len(records) != 1:
        return None
    record = records[0]
    try:
        path = verify_payload(manifest, record)
        process = tomllib.loads(path.read_text()).get("process", {})
    except (OSError, ArtifactError, tomllib.TOMLDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(process, dict):
        return None
    return _colour_selectors(process)


def _colour_selectors(process: Mapping[str, Any]) -> dict[str, Any]:
    """The set leading-colour selectors of a ``[process]`` table or of a
    request record's ``colour_selectors``."""

    out: dict[str, Any] = {}
    order = process.get("reference_color_order")
    if order:
        out["reference_color_order"] = tuple(int(x) for x in order)
    if process.get("max_color_sectors") is not None:
        out["max_color_sectors"] = int(process["max_color_sectors"])
    wanted = process.get("selected_color_sector_ids")
    if wanted:
        out["selected_color_sector_ids"] = frozenset(int(x) for x in wanted)
    return out


def _mapping_kind(record: Mapping[str, Any], group_member: Any) -> str:
    """How the stored process ``record`` serves the selected mapped process
    (``_select``), for messages: a manifest permutation alias, the stored
    process selected in another leg order within each side, or a
    process-group (flavour) member, possibly in permuted leg order."""

    process_id = str(group_member.process_id)
    if process_id == str(record["id"]):
        return "a side permutation of the stored process"
    if any(str(alias["id"]) == process_id for alias in record.get("aliases", ())):
        return "a permutation alias"
    permutation = tuple(int(leg) for leg in group_member.permutation)
    permuted = permutation != tuple(range(len(permutation)))
    return "a process-group flavour member" + (
        " in permuted leg order" if permuted else ""
    )


def _stored_member(group_member: Any, representative: str) -> Any:
    """The mapped process (``mapping``) of a selected alias, side-permuted
    expression or process-group member (``_select``) as a ``FlavourMember``
    of its stored representative: ``legs`` inverts the group member's
    representative-to-public permutation. A species substitution was proved
    on the representative at generation (``observables.admit_member``,
    ``loop_service._v2_member``), so a load reads it without regenerating."""

    from .mapping import inverse
    from .observables import FlavourMember

    legs = inverse(tuple(int(leg) for leg in group_member.permutation))
    return FlavourMember(str(group_member.expression), representative, legs, {})


def _zero(carrier: str) -> Any:
    return 0.0 if carrier == "double" else Decimal(0)


def _threads(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("threads must be a positive integer")
    return value


def _digits(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("precision must be a positive decimal digit count")
    return value


def _arithmetic(value: str | None) -> str | None:
    if value is None:
        return None
    if value not in ("double", "double-double", "arbitrary"):
        raise ValueError("unknown virtual arithmetic")
    return value


# Finite-only Laurent coefficients carry explicitly absent poles.
_ABSENT_POLES = cast(tuple[Any, Any], (None, None))
