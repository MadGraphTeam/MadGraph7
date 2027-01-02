# SPDX-License-Identifier: 0BSD
"""Native evaluation of a v2 process without its ``LoopSlice`` (WP3.1 I6).

``NativeExecutor(slice_, inputs="native")`` evaluates a point from the plan
v4 program and its native tree program alone: the executor binds every
parameter-dependent value from the external model parameters and forms the
trees, the Born, the counterterm and external-field components and the loop
natively (``native_trees``). What it still reads from the generated slice
is small and structural: the process legs, the squared-order sectors and
their (Born, loop) pairs, the normalisation, the request's fixed
parameters, scale parameter, colour accuracy and contraction, and the lane
labels of the plan's families, loop orders and columns.

``NativeProcess`` holds exactly that: the plan (its binary member, M-FINAL
MF-8G-1 item 5, or a plan JSON), the tree program
(``native_trees.NativeTrees``: its JSON, saved kernels and parameter
evaluator) and an assembly record, all serialisable, so a stored process
evaluates without regenerating its slice. ``NativeProcess.executor`` builds
the ``NativeExecutor`` of a loaded process on a structural view of the
record (``_ProcessView``); its results equal those of the slice's own
native executor bitwise (``tests/unit/test_loop_v2_native_process.py``).
Lane labels are the family indices of the plan (the slice's family keys are
labels only: the bare virtual and the stability budgets read the sector).

A process with certified-scaleless families also stores their companion
(``LoopSlice.scaleless``, design §12.4): its plan (the artifact's companion
plan member) and its own tree program, exported without Born or counterterm
outputs (it adds only lanes). The "uv" and "ir" pole selections of a loaded
process run it, so no pole selection regenerates the slice.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from types import SimpleNamespace
from typing import Any

from .families import Orders
from .native_trees import NativeTrees, Program, StoredMember, program_bytes
from .poles import PoleRegulators

SCHEMA = 2
# Member-name prefix of the certified-scaleless companion's members (its plan
# and tree program).
SCALELESS = "scaleless-"


def _orders(orders: Orders) -> list[list[Any]]:
    return [[name, power] for name, power in orders]


def _orders_of(record: Any) -> Orders:
    return tuple((str(name), int(power)) for name, power in record)


def _trees_record(trees: NativeTrees) -> dict[str, Any]:
    """The tree program's batch layout (``NativeTrees`` fields besides the
    program, the saved evaluators and their plane applications)."""

    return {
        "couplings": [list(slot) for slot in trees.couplings],
        "born_orders": [_orders(orders) for orders in trees.born_orders],
        "squared_orders": [_orders(o) for o in trees.squared_orders],
        "masses": [list(mass) for mass in trees.masses],
        "components": [
            [b, _orders(orders), grade] for b, orders, grade in trees.components
        ],
        "counterterm_outputs": [
            [component, _orders(sector), power]
            for component, sector, power in trees.counterterm_outputs
        ],
    }


def _trees_members(trees: NativeTrees, prefix: str = "") -> dict[str, bytes]:
    """A tree program as named byte members: its JSON (or its binary form,
    ``tree-program.bin``, ``native_trees.NATIVE_SECTIONS``), its saved
    kernels and parameter evaluator, and their binary64 SymJIT plane
    applications."""

    if len(trees.planes) != len(trees.kernels) + 1:
        raise ValueError("a native process stores a plane application per state")
    program = (
        {f"{prefix}tree-program.bin": trees.binary()}
        if trees.is_binary
        else {f"{prefix}tree-program.json": trees.json().encode()}
    )
    out = {
        **program,
        f"{prefix}parameters.bin": bytes(trees.parameters),
        f"{prefix}parameters.symjit": bytes(trees.planes[-1]),
    }
    for k, saved in enumerate(trees.kernels):
        out[f"{prefix}kernel-{k}.bin"] = bytes(saved)
        out[f"{prefix}kernel-{k}.symjit"] = bytes(trees.planes[k])
    return out


def _trees_from_members(
    members: Mapping[str, bytes | StoredMember],
    meta: Mapping[str, Any],
    prefix: str = "",
) -> NativeTrees:
    container = members.get(f"{prefix}tree-program.bin")
    if container is not None:
        # A binary tree program: Python reads its head only (the executor
        # reads the container, ``NativeTrees.executor_argument``). A stored
        # member (``StoredMember``, ``artifact.load_native_process``) stays
        # compressed: only the head is inflated (M-FINAL MF-8G-2 item 2).
        if isinstance(container, StoredMember):
            head = container.section("head")
        else:
            from pyamplicol.loops.native import load_loop_native

            container = bytes(container)
            head = load_loop_native().tree_program_section(container, "head")
        if head is None:
            raise ValueError("a binary tree program without its head")
        program = json.loads(head)
    else:
        program = json.loads(members[f"{prefix}tree-program.json"])
    kernels = []
    while f"{prefix}kernel-{len(kernels)}.bin" in members:
        kernels.append(bytes(members[f"{prefix}kernel-{len(kernels)}.bin"]))
    planes = [bytes(members[f"{prefix}kernel-{k}.symjit"]) for k in range(len(kernels))]
    planes.append(bytes(members[f"{prefix}parameters.symjit"]))
    return NativeTrees(
        program,
        tuple(kernels),
        tuple((str(name), int(grade)) for name, grade in meta["couplings"]),
        tuple(_orders_of(o) for o in meta["born_orders"]),
        tuple(_orders_of(o) for o in meta["squared_orders"]),
        tuple((int(pdg), str(name)) for pdg, name in meta["masses"]),
        tuple(
            (int(b), _orders_of(orders), int(grade))
            for b, orders, grade in meta["components"]
        ),
        bytes(members[f"{prefix}parameters.bin"]),
        tuple(
            (str(component), _orders_of(sector), int(power))
            for component, sector, power in meta["counterterm_outputs"]
        ),
        tuple(planes),
        container=container,
    )


def _stored_dipoles(slice_: Any) -> str | None:
    """C4's stored form for a slice (``dipoles.stored(dipoles.build(slice_))``:
    one exact entry per relabelling orbit, built and checked in
    rusticol-core at generation), or None for a Born basis with fewer than
    two coloured legs (no dipole; the basis lists the colour singlets
    too)."""

    if sum(leg.representation != 1 for leg in slice_.basis.legs) < 2:
        return None
    from . import dipoles

    return dipoles.stored(dipoles.build(slice_))


def _plan_view(
    record: Mapping[str, Any],
    columns: Any,
    trees: NativeTrees,
    first: int = 0,
    *,
    rows: tuple = (),
    amplitude: int | None = None,
) -> Any:
    """The ``ExportedPlan`` view a native executor reads: lane labels (plan
    family indices from ``first``, loop orders, sector columns), the tree
    program and the plan's seed Fourier record (``plan_export.
    fourier_record``; the record's ``fourier``, absent when every seed is
    contracted directly). The companion's families are numbered after the
    process's, so the lanes of both stay distinct in one evaluation
    (``assemble._PointEvaluation.set_lanes``). A loop-induced process's
    view also has its helicity ``rows`` and amplitude basis size
    (``amplitude``; ``induced.read_native``)."""

    from .plan_export import ExportedPlan

    fourier = record.get("fourier")
    return ExportedPlan(
        program={},
        rows=rows,
        born_components=(),
        block_rows=(),
        constants=(),
        masses=(),
        orders=tuple(_orders_of(o) for o in record["orders"]),
        families=tuple(range(first, first + record["families"])),
        columns=columns,
        trees=trees,
        fourier=None if fourier is None else json.dumps(fourier, separators=(",", ":")),
        amplitude=amplitude,
    )


def _plan_json(plan: Program) -> str:
    from .native_lowering import member_json

    if isinstance(plan, str):
        return member_json(plan)
    # A binary plan member's bytes, or a stored member's inflated
    # (``StoredMember``).
    return member_json(program_bytes(plan))


class AdmittedPlan:
    """The plan program an artifact's admission loaded
    (``artifact.admit_programs``: a native ``V2AdmittedPlan``), held for the
    executors of the process that load the stored plan with the rule kernel
    forms and no seed overlay (``NativeExecutor``'s first native executor,
    an observable column set whose seeds are the plan's own), so the plan
    member is read and derived once. ``release`` drops it (``clear``; a column
    set with seeds of its own built before the process's executor took it):
    the executors then load the plan member as before, and nothing holds a
    program that no executor uses."""

    def __init__(self, program: Any):
        self._program = program
        # Whether an executor took the program (it then holds it itself).
        self.taken = False

    def get(self) -> Any:
        """The admitted program (marked taken), or None once released."""

        if self._program is not None:
            self.taken = True
        return self._program

    @property
    def program(self) -> Any:
        """The admitted program (None once released), not marked taken: for
        an executor that is dropped before the call that reads it returns
        (``NativeProcess.counterterm_checker``)."""

        return self._program

    def release(self) -> None:
        self._program = None


@dataclass(frozen=True)
class NativeCompanion:
    """The certified-scaleless companion of a native process: its plan (the
    artifact's companion plan: a binary plan member or a JSON, or, loaded
    by ``artifact.load_native_process``, the ``StoredMember`` of either), its
    tree program
    (no Born or counterterm outputs) and its lane labels (``record``: plan
    family count and loop orders; its columns are the process's sectors)."""

    plan: str | bytes | StoredMember
    trees: NativeTrees
    record: Mapping[str, Any]

    @property
    def plan_json(self) -> str:
        """The companion plan's JSON (formed from a binary member, or read
        from a stored member, on each call, ``native_lowering.member_json``)."""

        return _plan_json(self.plan)


@dataclass(frozen=True)
class NativeProcess:
    """The native evaluation of one v2 process: plan, tree program and the
    assembly record (module docstring), with the native companion of its
    certified-scaleless families when it has them. ``plan`` is the stored
    plan as the native loader reads it: its binary plan member (M-FINAL
    MF-8G-1 item 5; ``ExportedPlan.binary()``) or a plan JSON (text), or,
    for a process loaded by ``artifact.load_native_process``, the compressed
    ``StoredMember`` of either, which the executors inflate natively (M-FINAL
    MF-8G-2 item 2)."""

    plan: str | bytes | StoredMember
    trees: NativeTrees
    record: Mapping[str, Any]
    scaleless: NativeCompanion | None = None
    # The stored observable columns (``native_observables.StoredObservables``)
    # of a process generated with declared colour histories or spin classes.
    observables: Any = None
    # C4 (M-FINAL MF-8G-1 item 7): the IR dipole operators of the Born basis
    # per relabelling orbit in their portable stored form (``dipoles.FORMAT``,
    # kB; ``_stored_dipoles``), for a loaded process's Catani prediction
    # (``dipole_orbits``); None without two coloured legs.
    dipoles: str | None = None
    # The plan program the artifact's admission loaded (``AdmittedPlan``), or
    # None: the executors load ``plan``.
    admitted: AdmittedPlan | None = field(default=None, compare=False)

    @property
    def plan_json(self) -> str:
        """The plan's JSON (formed from a binary member, or read from a
        stored member, on each call, ``native_lowering.member_json``): for the
        Python readers of plan records; the executor reads ``plan`` itself."""

        return _plan_json(self.plan)

    @classmethod
    def of(cls, executor: Any) -> NativeProcess:
        """The process of a slice's native executor
        (``NativeExecutor(slice_, inputs="native")``, sector columns)."""

        if executor.inputs != "native":
            raise ValueError("a native process needs an executor with native inputs")
        companion = executor.scaleless
        return cls.export(
            executor.slice,
            executor.exported,
            executor._plan_json,
            None if companion is None else (companion.exported, companion._plan_json),
        )

    @classmethod
    def export(
        cls,
        slice_: Any,
        exported: Any,
        plan: str | bytes,
        scaleless: tuple[Any, str | bytes] | None = None,
    ) -> NativeProcess:
        """The process of a plan exported with its tree program
        (``export_plan(slice_, trees=True, born_squared=True)``, sector
        columns); ``plan`` is ``exported.binary()`` (or ``exported.json()``).
        ``scaleless`` is the (exported plan, its binary member or JSON) of the
        slice's certified-scaleless companion,
        exported with its tree program (``trees=True, born_squared=False,
        counterterms=False``); required when the slice has one."""

        trees = exported.trees
        born = None if trees is None else trees.program["born"]
        sectors = [sector for sector, _pairs in slice_.sectors]
        if getattr(slice_, "amplitude", None) is not None:
            # Loop-induced (amplitude mode, ``induced``): no Born; the plan's
            # columns are (row, t).
            from . import induced

            if trees is None or exported.amplitude is None:
                raise ValueError(
                    "a loop-induced native process needs an amplitude-mode plan "
                    "exported with trees"
                )
            if tuple(exported.columns) != induced.column_labels(
                exported.rows, exported.amplitude
            ):
                raise ValueError(
                    "a loop-induced native process evaluates its (row, t) columns"
                )
        elif born is None or born["metric"] is None:
            raise ValueError(
                "a native process needs a plan exported with trees and |A0|^2"
            )
        elif tuple(exported.columns) != tuple(sectors):
            raise ValueError("a native process evaluates the sector columns")
        request = slice_.request
        record = {
            "schema": SCHEMA,
            "legs": [
                [int(leg.label), bool(leg.is_initial), int(leg.pdg)]
                for leg in sorted(slice_.blocks.process.legs, key=lambda x: x.label)
            ],
            "sectors": [
                [
                    _orders(sector),
                    [[_orders(born), _orders(loop)] for born, loop in sorted(pairs)],
                ]
                for sector, pairs in slice_.sectors
            ],
            "average": int(slice_.normalisation.average),
            "accuracy": request.accuracy,
            "colour_contraction": request.colour_contraction,
            # Every parameter fixed at generation (the request's and those
            # the model preparation fixes): refused at another value and
            # applied by every runtime (``LoopSlice.fixed_parameters``).
            "fixed_parameters": slice_.fixed_parameters,
            # Those of them the model preparation fixed (scheme constants),
            # which a refusal names as such (``assemble.fixed_refusal``).
            "preparation_fixed_parameters": sorted(slice_.preparation_fixed_parameters),
            # The model's external parameters (those a caller may set): every
            # view of the stored process refuses another name
            # (``_ProcessView``), as the Python API and the SDKs do.
            "externals": sorted(slice_._external_parameters()),
            "scale_parameter": slice_.scale_parameter,
            "alpha_s_parameter": slice_.alpha_s_parameter,
            "families": len(exported.families),
            "orders": [_orders(orders) for orders in exported.orders],
            "trees": _trees_record(trees),
            "scaleless": None,
        }
        refusals = slice_.parameter_refusals
        if refusals:
            # The typed run-time refusals of preparation-fixed parameters
            # (``model_cms.parameter_refusals``), absent where there are none
            # (every other record keeps its bytes).
            record["parameter_refusals"] = refusals
        if exported.amplitude is not None:
            # A loop-induced process's amplitude record (absent for a
            # Born-interfered one, whose records keep their bytes).
            from . import induced

            record["amplitude"] = induced.amplitude_record(slice_, exported)
        regulators = slice_.pole_regulators
        if regulators is not None:
            # The model's pole regulators (``poles.pole_regulators``): the
            # split selections evaluate the counterterms at the IR regulator
            # 0 too. Absent for a model without them (loop_sm records keep
            # their bytes).
            record["pole_regulators"] = regulators.record()
        if exported.fourier is not None:
            # The certified seed FFT of the plan's seeds (design §7.3): its
            # structural record, certified again by the native loader.
            record["fourier"] = json.loads(exported.fourier)
        companion = None
        if (slice_.scaleless is None) != (scaleless is None):
            raise ValueError(
                "a native process stores the certified-scaleless companion "
                "exactly when its slice has one"
            )
        if scaleless is not None:
            twin, twin_json = scaleless
            if twin.trees is None:
                raise ValueError(
                    "the stored companion needs its plan exported with trees"
                )
            if tuple(twin.columns) != tuple(sectors):
                raise ValueError("the companion evaluates the sector columns")
            twin_record = {
                "families": len(twin.families),
                "orders": [_orders(orders) for orders in twin.orders],
                "trees": _trees_record(twin.trees),
            }
            if twin.fourier is not None:
                twin_record["fourier"] = json.loads(twin.fourier)
            record["scaleless"] = twin_record
            companion = NativeCompanion(twin_json, twin.trees, twin_record)
        # What Catani's QCD operator reads of the slice (``dipoles.
        # catani_record``; M-FINAL MF-8G-3); absent where the stored route
        # makes no prediction.
        from . import dipoles

        # A loop-induced process has no Born, hence no Catani prediction and
        # no dipole operators (its poles vanish: the finiteness cross-check).
        induced = exported.amplitude is not None
        catani = None if induced else dipoles.catani_record(slice_)
        if catani is not None:
            record["catani"] = catani
        # A slice on the full tree kernels (``ward.ward_slice``): its stored
        # process serves the Ward mode (``ward.require_full_kernels``).
        if getattr(slice_.blocks, "kernel_variant", None) == "full":
            from .ward import gauge_legs

            record["kernel_variant"] = "full"
            # Its massless vector legs (``ward.gauge_legs``): the stored view
            # has no model data.
            record["gauge_legs"] = list(gauge_legs(slice_))
        return cls(
            plan,
            trees,
            record,
            companion,
            dipoles=None if induced else _stored_dipoles(slice_),
        )

    # -- storage -------------------------------------------------------------

    def members(self) -> dict[str, bytes]:
        """The process as named byte members: the assembly record and the
        tree program (JSON), the tree program's saved kernels and its
        parameter evaluator, and their binary64 SymJIT plane applications
        (the plan is stored on its own)."""

        out = {
            "native-process.json": json.dumps(
                self.record, separators=(",", ":"), sort_keys=True
            ).encode(),
            **_trees_members(self.trees),
        }
        if self.scaleless is not None:
            plan = self.scaleless.plan
            if isinstance(plan, str):
                out[f"{SCALELESS}plan.json"] = plan.encode()
            else:
                out[f"{SCALELESS}plan.bin"] = bytes(plan)
            out.update(_trees_members(self.scaleless.trees, SCALELESS))
        if self.observables is not None:
            out.update(self.observables.members())
        if self.dipoles is not None:
            out["dipoles.json"] = self.dipoles.encode()
        return out

    @classmethod
    def from_members(
        cls,
        plan: str | bytes | StoredMember,
        members: Mapping[str, bytes | StoredMember],
        scaleless: str | bytes | StoredMember | None = None,
    ) -> NativeProcess:
        """The process of ``members`` (``members``) for its plan and, when it
        has certified-scaleless families, its companion plan (by default the
        one ``members`` holds); a plan is a binary plan member or a JSON. The
        plans and binary tree programs may be stored members
        (``StoredMember``, ``artifact.load_native_process``)."""

        record = json.loads(members["native-process.json"])
        if record.get("schema") != SCHEMA:
            raise ValueError(
                "unsupported native process schema; regenerate the artifact"
            )
        trees = _trees_from_members(members, record["trees"])
        companion = None
        twin = record["scaleless"]
        if scaleless is None and f"{SCALELESS}plan.bin" in members:
            scaleless = bytes(members[f"{SCALELESS}plan.bin"])
        if scaleless is None and f"{SCALELESS}plan.json" in members:
            scaleless = bytes(members[f"{SCALELESS}plan.json"]).decode()
        if twin is not None:
            if scaleless is None:
                raise ValueError("the native process's companion plan is missing")
            companion = NativeCompanion(
                scaleless,
                _trees_from_members(members, twin["trees"], SCALELESS),
                twin,
            )
        elif scaleless is not None:
            raise ValueError("a companion plan without its native tree program")
        observables = None
        if "observables.json" in members:
            from .native_observables import StoredObservables

            observables = StoredObservables.from_members(members)
        dipoles = members.get("dipoles.json")
        return cls(
            plan,
            trees,
            record,
            companion,
            observables,
            None if dipoles is None else bytes(dipoles).decode(),
        )

    def dipole_orbits(self) -> Any:
        """The stored IR dipole operators (``dipoles.load``: a
        ``NativeDipoleOrbits``, validated; ``dipoles.operators`` and
        ``matrices`` expand them by index arithmetic, no Symbolica), or None
        when the process stores none."""

        if self.dipoles is None:
            return None
        from . import dipoles

        return dipoles.load(self.dipoles)

    # -- evaluation ----------------------------------------------------------

    def executor(
        self,
        native: Any,
        *,
        externals: Collection[str] | None = None,
        **options: Any,
    ) -> Any:
        """The native executor of the process (``plan_export.NativeExecutor``
        with native inputs) on its structural view; ``native`` is the loaded
        loop native module, ``externals`` the external parameters of the
        process's model (the caller's parameters are checked against them,
        ``_ProcessView._point_parameters``; the public runtime passes its
        artifact model's; by default the record's ``externals``),
        ``options`` the executor's (lanes, threads, forms). The first native
        executor takes the plan program the admission loaded (``admitted``,
        ``AdmittedPlan``) instead of loading the plan member again."""

        from .plan_export import NativeExecutor

        record = self.record
        columns = tuple(_orders_of(sector) for sector, _pairs in record["sectors"])
        view = _ProcessView(record, native, externals)
        rows: tuple = ()
        size = None
        if view.amplitude is not None:
            # Loop-induced: the (row, t) columns of the amplitude-mode plan.
            from . import induced

            rows, size = view.amplitude.rows, len(view.amplitude)
            columns = induced.column_labels(rows, size)
        # The stored dipole orbits: Catani's colour input when the executor
        # forms the prediction (``NativeExecutor(catani=True)``).
        view.stored_dipoles = self.dipoles
        companion = None
        if self.scaleless is not None:
            twin = self.scaleless
            companion = (
                _plan_view(twin.record, columns, twin.trees, record["families"]),
                twin.plan,
            )
            view.scaleless = _ProcessView(record, native, externals)
        return NativeExecutor(
            view,
            forward=False,
            exported=_plan_view(record, columns, self.trees, rows=rows, amplitude=size),
            plan_json=self.plan,
            inputs="native",
            scaleless=companion,
            program=None if self.admitted is None else self.admitted.get,
            **options,
        )

    def counterterm_checker(self, native: Any) -> Any:
        """A native executor of the process on its tree program, for one
        ``V2Executor.check_counterterm_binding`` call; the caller drops it
        (the runtime holds no executor for a binding's check). It reads the
        plan program the admission loaded without taking it
        (``AdmittedPlan.program``), else loads the plan for the call."""

        from .native_trees import executor_program

        admitted = None if self.admitted is None else self.admitted.program
        plan = admitted if admitted is not None else executor_program(self.plan)
        return native.V2Executor(
            plan, "double", trees=self.trees.executor_argument(), lanes=1, threads=1
        )


class _ProcessView:
    """The structural attributes of a ``LoopSlice`` the native executor and
    ``assemble._NativePoint`` read, from a native process record."""

    def __init__(
        self,
        record: Mapping[str, Any],
        native: Any,
        externals: Collection[str] | None = None,
    ):
        self.native = native
        # The plan's highest-point loop, set by the native executor
        # (``plan_export.NativeExecutor.native``).
        self.largest_loop: int | None = None
        # The caller's names, else the record's (a record of an older build
        # has none: its views then do not check names; regenerate it).
        if externals is None:
            externals = record.get("externals")
        self.externals = None if externals is None else frozenset(externals)
        self.preparation_fixed = frozenset(
            record.get("preparation_fixed_parameters", ())
        )
        self.parameter_refusals = dict(record.get("parameter_refusals", {}))
        # The last caller mapping checked and its values (one per batch).
        self._checked: tuple[Any, dict[str, str]] | None = None
        self.request = SimpleNamespace(
            accuracy=record["accuracy"],
            colour_contraction=record["colour_contraction"],
            fixed_parameters=dict(record["fixed_parameters"]),
        )
        self.sectors = tuple(
            (
                _orders_of(sector),
                frozenset((_orders_of(born), _orders_of(loop)) for born, loop in pairs),
            )
            for sector, pairs in record["sectors"]
        )
        self.normalisation = SimpleNamespace(average=int(record["average"]))
        # A loop-induced process's stored amplitude basis
        # (``induced.StoredAmplitude``), None for a Born-interfered one.
        self.amplitude = None
        self.colour_zero_orders: frozenset = frozenset()
        if "amplitude" in record:
            from .induced import StoredAmplitude

            self.amplitude = StoredAmplitude.from_record(record["amplitude"])
            self.colour_zero_orders = self.amplitude.colour_zero_orders
        # The certified-scaleless companion's view (``NativeProcess.
        # executor``): the same process, sectors and parameters.
        self.scaleless: _ProcessView | None = None
        self.scale_parameter = record["scale_parameter"]
        self.alpha_s_parameter = record["alpha_s_parameter"]
        # Catani's stored QCD record (``dipoles.catani_record``) or None.
        self.catani = record.get("catani")
        # The massless vector legs of a process stored from a Ward slice
        # (``ward.gauge_legs``) or None.
        self.gauge_legs = record.get("gauge_legs")
        self.pole_regulators = PoleRegulators.from_record(record.get("pole_regulators"))
        self.blocks = SimpleNamespace(
            process=SimpleNamespace(
                legs=tuple(
                    SimpleNamespace(label=label, is_initial=initial, pdg=pdg)
                    for label, initial, pdg in record["legs"]
                )
            ),
            # "full" for a process stored from a Ward slice (the Ward mode).
            kernel_variant=record.get("kernel_variant"),
        )

    def _point_parameters(
        self, parameters: Mapping[str, str], scale: Fraction, precision: Any
    ) -> dict[str, str]:
        """The caller's parameters, validated as by the Python API and the
        live slice (``assemble.check_model_parameters``: the scale parameter,
        a fixed parameter at another value and a name that is not an external
        parameter of the model, the record's or ``NativeProcess.executor(...,
        externals=...)``, are refused), and the fixed
        parameters (the record's: every one fixed at generation); the scale
        parameter is formed natively from each point's mu_R^2
        (``batch_parameters``)."""

        from .assemble import check_model_parameters

        key = tuple(sorted(parameters.items()))
        if self._checked is None or self._checked[0] != key:
            fixed = self.request.fixed_parameters
            values = check_model_parameters(
                parameters,
                self.externals,
                self.scale_parameter,
                fixed,
                self.preparation_fixed,
                self.parameter_refusals,
            )
            values.update(fixed)
            self._checked = (key, values)
        return dict(self._checked[1])
