# SPDX-License-Identifier: 0BSD
"""Typed Python transport for the native, source-owned virtual runtime.

Python formats inputs and immutable outputs. The native coordinator evaluates
one complete batch, including source parameters, counterterms and reduction.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from numbers import Integral, Real
from threading import RLock
from typing import Any, Literal, TypeVar, cast

from pyamplicol.api.errors import (
    ArtifactError,
    CompatibilityError,
    EvaluationError,
)
from pyamplicol.api.protocols import ModelParameters, Momenta, ScalarInput
from pyamplicol.api.virtual_results import (
    POLE_COMPONENTS,
    POLE_ORIGINS,
    LaurentCoefficients,
    ResolvedVirtualEvaluation,
    VirtualEvaluation,
    VirtualFailureDiagnostic,
    VirtualLaneDiagnostic,
    VirtualLaneRescue,
    VirtualPoleParts,
    VirtualReduction,
    VirtualRescuePolicy,
    VirtualScalar,
    VirtualStabilityChecks,
    VirtualStabilityEstimate,
    best_effort_detail,
    computes_poles,
    pole_selection,
    rescue_text,
    splits_poles,
)
from pyamplicol.config import PoleSelection, R2Strategy
from pyamplicol.config.errors import SymbolTableError
from pyamplicol.config.models import ON_FAILURE
from pyamplicol.correlators import (
    ColorCorrelator,
    CorrelatedRequest,
    CorrelatedValue,
)
from pyamplicol.loops.orders import BornLoopPair, VirtualOrderSector, canonical_order
from pyamplicol.loops.strategy import R2Selection
from pyamplicol.runtime.correlated_exact import (
    _copy_spin_vectors,
    _prepare_spin_vectors,
)

# --------------------------------------------------------- stage profile

# The per-stage split of a v2 virtual call (``pyamplicol profile`` of a loop
# artifact, ``benchmarking.profile_virtual``): groups of the native
# executor's always-on stage report (``NativeExecutor.last_report
# ["seconds"]``, top-level stages only; "x: y" names are sub-stages), in
# order; ``REST`` is every other stage plus the call's untimed remainder.
# A Born-interfered call's dressing is its seeds, factors and dressing; a
# loop-induced call's (whose seeds and factors are the amplitude basis's
# few) is the dressing stage, as the report's loop-induced bars read it.
PROFILE_TREES = "trees"
PROFILE_DRESSING = "dressing"
PROFILE_SCATTER = "scatter"
PROFILE_REDUCTION = "reduction"
PROFILE_REST = "rest"
PROFILE_GROUPS = (
    PROFILE_TREES,
    PROFILE_DRESSING,
    PROFILE_SCATTER,
    PROFILE_REDUCTION,
    PROFILE_REST,
)

# The lane detail of an evaluation without stability checks (the same text
# as ``loops.v2.artifact``'s).
_NO_CHECK_DETAIL = "no stability check was requested, so the accuracy is not estimated"
# The uncertified reason of every NinjaRS-reduced point of the Python
# reference executor (``V2ObservablesRuntime._diagnostic``).
PYTHON_REFERENCE_UNCERTIFIED = (
    "the Python reference executor does not report the reduction's certification"
)


def profile_stage_names(contribution: str) -> dict[str, tuple[str, ...]]:
    """The native stages of each timed group of a ``contribution`` call
    ("virtual" or "loop-induced"); every other stage is ``PROFILE_REST``."""

    dressing = (
        ("seeds", "factors", "dressing") if contribution == "virtual" else ("dressing",)
    )
    return {
        PROFILE_TREES: ("trees",),
        PROFILE_DRESSING: dressing,
        PROFILE_SCATTER: ("scatter",),
        # The lane rescue's reductions (``V2Options::rescue``) are
        # reductions too.
        PROFILE_REDUCTION: ("reduction", "lane rescue"),
    }


def profile_stages(
    seconds: Mapping[str, float], wall: float, contribution: str
) -> dict[str, float]:
    """The call's wall time ``wall`` split into ``PROFILE_GROUPS`` from the
    executor's stage report ``seconds``: each group the sum of its stages,
    ``PROFILE_REST`` the remainder (never negative)."""

    out = {
        group: sum(float(seconds.get(name, 0.0)) for name in names)
        for group, names in profile_stage_names(contribution).items()
    }
    out[PROFILE_REST] = max(wall - sum(out.values()), 0.0)
    return out


class StageTotals(dict[str, float]):
    """The stage seconds ``collected_stage_seconds`` adds up, and the native
    threads of the latest report it saw (``threads``; None: none
    reported)."""

    threads: int | None = None


# The totals of the active ``collected_stage_seconds`` context, which the
# selection columns' native calls (``publish_native_report``) also feed.
_REPORT_SINK: ContextVar[StageTotals | None] = ContextVar(
    "pyamplicol_native_report_sink", default=None
)


def _add_report(totals: StageTotals, report: Any) -> None:
    """Add a native report's stage seconds (and threads) to ``totals``."""

    if not isinstance(report, Mapping):
        return
    seconds = report.get("seconds")
    if isinstance(seconds, Mapping):
        for name, value in seconds.items():
            totals[str(name)] = totals.get(str(name), 0.0) + float(value)
    threads = report.get("threads")
    if isinstance(threads, int) and not isinstance(threads, bool) and threads > 0:
        totals.threads = threads


def publish_native_report(report: Any) -> None:
    """Record the report of a native call outside the runtime's own
    executor (a helicity selection's columns, ``native_observables.
    StoredColumns``) in the active ``collected_stage_seconds`` context;
    nothing outside one."""

    totals = _REPORT_SINK.get()
    if totals is not None:
        _add_report(totals, report)


@contextmanager
def collected_stage_seconds(runtime: Any) -> Iterator[StageTotals | None]:
    """Collect the stage seconds of every native call a loaded v2 virtual
    runtime makes while the context is active: each call's always-on stage
    report (``NativeExecutor.last_report["seconds"]``) is added to the
    yielded mapping, so a public call that runs several native batches (a
    per-point fallback, a rescue level, one batch per scale) counts every
    one, and so does a helicity selection's columns' call
    (``publish_native_report``); ``threads`` keeps the latest report's
    native threads. Nothing is timed for it, and only this runtime's
    executor records, for the duration of the context (its class is switched
    to a recording subclass and back); None is yielded for a runtime without
    a native executor report."""

    backend = getattr(runtime, "_backend", runtime)
    executor = getattr(backend, "_executor", None)
    if not hasattr(executor, "last_report") or not hasattr(executor, "__dict__"):
        yield None
        return
    original = type(executor)
    totals = StageTotals()
    executor.__class__ = _recording_executor(original)
    executor.__dict__[_STAGE_TOTALS] = totals
    token = _REPORT_SINK.set(totals)
    try:
        yield totals
    finally:
        _REPORT_SINK.reset(token)
        executor.__class__ = original
        executor.__dict__.pop(_STAGE_TOTALS, None)


_STAGE_TOTALS = "_collected_stage_seconds"
_RECORDING: dict[type, type] = {}


def _recording_executor(base: type) -> type:
    """``base`` with a ``last_report`` that also adds each assigned report's
    stage seconds to the instance's collected totals (``_STAGE_TOTALS``)."""

    found = _RECORDING.get(base)
    if found is not None:
        return found

    def get(self: Any) -> Any:
        return self.__dict__.get("last_report")

    def put(self: Any, report: Any) -> None:
        self.__dict__["last_report"] = report
        totals = self.__dict__.get(_STAGE_TOTALS)
        if totals is not None:
            _add_report(totals, report)

    recording = type(base.__name__, (base,), {"last_report": property(get, put)})
    recording.__qualname__ = base.__qualname__
    recording.__module__ = base.__module__
    _RECORDING[base] = recording
    return recording


_EvaluationT = TypeVar("_EvaluationT")


def with_kinematics(evaluation: _EvaluationT, records: Sequence[Any]) -> _EvaluationT:
    """``kinematics.with_kinematics`` (each lane diagnostic's kinematics
    record); the evaluation's type is kept (``dataclasses.replace``)."""

    from pyamplicol.kinematics import with_kinematics as attach

    return cast(_EvaluationT, attach(evaluation, records))


def _number(value: object, description: str) -> str:
    """Validate a real decimal input without a binary64 round trip: a number
    or ASCII decimal text (``Decimal``'s syntax; other digits and whitespace
    than ASCII are refused, as by the native SDKs'
    ``v2_runtime::decimal_parameter``)."""
    kind = type(value)
    if kind is float:
        # (A float's text is always ASCII decimal syntax.)
        if not math.isfinite(cast(float, value)):
            raise ValueError(f"{description} must be finite")
        return str(Decimal(str(value)))
    if (
        kind is not float
        and kind is not str
        and (
            isinstance(value, bool)
            or not isinstance(value, (str, Integral, Real, Decimal))
        )
    ):
        raise TypeError(f"{description} must be a real number or decimal string")
    text = str(value)
    if not text.isascii():
        raise ValueError(f"{description} is not a decimal number")
    try:
        decimal = Decimal(text)
    except InvalidOperation as error:
        raise ValueError(f"{description} is not a decimal number") from error
    if not decimal.is_finite():
        raise ValueError(f"{description} must be finite")
    return str(decimal)


def _parameters(mapping: ModelParameters | None) -> dict[str, list[str]] | None:
    if mapping is None:
        return None
    if not isinstance(mapping, Mapping):
        raise TypeError("model parameters must be a mapping")
    result = {}
    for name, value in mapping.items():
        real: object
        imaginary: object
        if not isinstance(name, str) or not name:
            raise TypeError("model parameter names must be nonempty strings")
        if isinstance(value, complex):
            real, imaginary = value.real, value.imag
        elif isinstance(value, (tuple, list)):
            if len(value) != 2:
                raise ValueError(f"parameter {name!r} needs a real/imaginary pair")
            real, imaginary = value
        else:
            real, imaginary = value, 0
        result[name] = [
            _number(real, f"parameter {name!r} real part"),
            _number(imaginary, f"parameter {name!r} imaginary part"),
        ]
    return result


def _setting_text(setting: str | None, binary64: bool | None) -> str:
    """A call's resolved kinematics improvement setting (``"z-shift"``,
    ``"rescaling"``, ``"projection"`` or ``"off"``), as its evaluations in
    the carriers above binary64 apply it."""

    from pyamplicol.kinematics import resolve

    return resolve(setting, binary64).setting


def _inputs(
    momenta: Momenta, mu_r2: object, legs: int
) -> tuple[list[list[list[str]]], list[str]]:
    points = []
    for point in momenta:
        if len(point) != legs or any(len(vector) != 4 for vector in point):
            raise ValueError(f"momenta require {legs} four-vectors per point")
        points.append(
            [
                [_number(value, "momentum component") for value in vector]
                for vector in point
            ]
        )
    if mu_r2 is None:
        raise CompatibilityError(
            "virtual evaluation currently requires explicit positive mu_r2 "
            "(the renormalization scale squared)"
        )
    if isinstance(mu_r2, Mapping):
        raise TypeError("mu_r2 must be a scalar or ordered sequence, not a mapping")
    if not isinstance(mu_r2, (str, Integral, Real, Decimal)):
        try:
            scales: list[object] = list(cast(Iterable[object], mu_r2))
        except TypeError as error:
            raise TypeError(
                "mu_r2 must be a real scalar or one-dimensional sequence"
            ) from error
        if len(scales) != len(points):
            raise ValueError("mu_r2 must have one entry per point")
    else:
        # Validate even for an empty batch.
        scalar = _number(mu_r2, "mu_r2")
        if Decimal(scalar) <= 0:
            raise ValueError("mu_r2 must be positive")
        scales = [scalar] * len(points)
    formatted_scales = [_number(value, "mu_r2") for value in scales]
    if any(Decimal(value) <= 0 for value in formatted_scales):
        raise ValueError("mu_r2 must be positive")
    return points, formatted_scales


def isolate_scale_failures(
    run: Callable[[list[int]], tuple[list[Any], dict[int, list[str]]]],
    scales: Sequence[str],
) -> tuple[list[Any], dict[int, list[str]]]:
    """``run(indices)``, the per-point results and failures of the points
    ``indices`` evaluated as one batch, for every point. If a counterterm
    coupling is not finite at some mu_R^2 (the native parameter binding
    refuses the whole batch with the typed ``NonFiniteCountertermError``, a
    ``ValueError``: ``rusticol-core`` ``loop_v2/trees.rs``
    ``nonfinite_counterterm``; e.g. mu_r2 = "1e-400" underflows in binary64),
    the batch runs again per exact mu_R^2, and the points of a failing scale
    fail alone with that reason, a numerical failure of their own (as the
    Python reference path fails them, ``scalar_bindings.SourceBindingFailure``);
    the other points keep their results. So with a branch guard of the
    lowered counterterms that a point's scale breaks (the binding refuses the
    batch with the typed ``CountertermBranchError``, refusal
    ``counterterm-parameter-branch``, ``loop_v2/trees_guards.rs``): those
    points fail alone with the refusal as their reason."""

    from fractions import Fraction

    def scale_failure(error: ValueError) -> bool:
        from pyamplicol.loops.native import load_loop_native

        native = load_loop_native()
        return isinstance(
            error, (native.NonFiniteCountertermError, native.CountertermBranchError)
        )

    try:
        return run(list(range(len(scales))))
    except ValueError as error:
        if not scale_failure(error):
            raise
        first = error
    parts: dict[Fraction, list[int]] = {}
    for index, scale in enumerate(scales):
        parts.setdefault(Fraction(scale), []).append(index)
    results: list[Any] = [None] * len(scales)
    failures: dict[int, list[str]] = {}
    for indices in parts.values():
        failure: ValueError | None = first if len(parts) == 1 else None
        if failure is None:
            try:
                found, failed = run(indices)
            except ValueError as error:
                if not scale_failure(error):
                    raise
                failure = error
            else:
                for local, index in enumerate(indices):
                    results[index] = found[local]
                failures.update({indices[k]: reasons for k, reasons in failed.items()})
                continue
        from pyamplicol.loops.native import load_loop_native

        # A branch guard's refusal names the scale itself (one text in
        # every runtime); another failure is prefixed with it.
        reason = (
            str(failure)
            if isinstance(failure, load_loop_native().CountertermBranchError)
            else f"mu_r2 = {scales[indices[0]]}: {failure}"
        )
        failures.update({index: [reason] for index in indices})
    return results, failures


def _invoke(
    module: Any, operation: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    try:
        return operation(*args, **kwargs)
    except SymbolTableError:
        raise
    except Exception as error:
        for name, public in (
            ("VirtualArtifactError", ArtifactError),
            ("VirtualCompatibilityError", CompatibilityError),
            ("VirtualEvaluationError", EvaluationError),
        ):
            native = getattr(module, name, None)
            if isinstance(native, type) and isinstance(error, native):
                raise public(str(error)) from error
        raise


def _rows(
    batch: Any, count: int, width: int, arithmetic: str, *, correlated: bool = False
) -> tuple[tuple[VirtualScalar, ...], ...]:
    if (
        batch.rows != count
        or batch.columns != width
        or list(batch.row_ids) != list(range(count))
    ):
        raise EvaluationError(
            "native virtual output has inconsistent shape or lane IDs"
        )
    flat = batch.to_decimal()
    if len(flat) != count * width:
        raise EvaluationError("native virtual output has inconsistent scalar count")
    values: list[VirtualScalar] = []
    for real, imaginary in flat:
        real, imaginary = Decimal(real), Decimal(imaginary)
        if not real.is_finite() or not imaginary.is_finite():
            raise EvaluationError("virtual output must be finite")
        if correlated:
            values.append(
                complex(float(real), float(imaginary))
                if arithmetic == "double"
                else CorrelatedValue(real, imaginary)
            )
        else:
            if imaginary != 0:
                raise EvaluationError("ordinary virtual output must be finite and real")
            values.append(float(real) if arithmetic == "double" else real)
    return tuple(
        tuple(values[start : start + width]) for start in range(0, len(values), width)
    )


def _ratio(error: float, scale: float) -> float:
    """E / S (0 for an exact zero estimate, inf for E > 0 at S = 0)."""

    if not error:
        return 0.0
    return float(error / scale) if scale else math.inf


def v2_public_estimate(
    estimate: Any,
    with_poles: bool,
    *,
    contribution: str = "virtual",
    sectors: Sequence[Any] | None = None,
) -> VirtualStabilityEstimate | None:
    """The public record of a v2 ``stability.StabilityEstimate``: the
    relative estimates, and the absolute estimate E with the scale S it is
    measured against per sector (``sectors``: the public sector orders, by
    default the estimate's) and their largest ratio E / S. For a
    loop-induced result the pole estimates are E / S too (its poles vanish;
    m-lit PLAN §2.a.7, "Pole shape")."""

    if estimate is None:
        return None
    coefficients = tuple(float(x) for x in estimate.coefficients)
    width = 3 if with_poles else 1
    errors = {canonical_order(key): item for key, item in estimate.absolute.items()}
    scales = {canonical_order(key): item for key, item in estimate.scale.items()}
    keys = (
        list(errors)
        if sectors is None
        else [canonical_order(sector) for sector in sectors]
    )

    def sizes(found: Any) -> list[Any]:
        # As the estimate holds them: binary64 floats, or exponent-safe
        # ``loops.v2.wide.Wide`` magnitudes in arbitrary precision.
        return [
            0.0 if found is None else abs(found.coefficients[k]) for k in range(width)
        ]

    def floats(values: list[Any]) -> list[float]:
        return [float(value) for value in values]

    def laurent(values: list[float]) -> LaurentCoefficients:
        absent = cast(VirtualScalar, None)
        return LaurentCoefficients(*values, *([absent] * (3 - width)))

    error_values = [sizes(errors.get(key)) for key in keys]
    scale_values = [sizes(scales.get(key)) for key in keys]
    # The public E and S are binary64 floats (below its range: 0.0); every
    # ratio below is formed from the exact sizes first.
    absolute = tuple(laurent(floats(values)) for values in error_values)
    magnitude = tuple(laurent(floats(values)) for values in scale_values)
    ratios = [
        [
            _ratio(error[k], size[k])
            for error, size in zip(error_values, scale_values, strict=True)
        ]
        for k in range(width)
    ]
    single = coefficients[1] if with_poles else None
    double = coefficients[2] if with_poles else None
    if contribution == "loop-induced" and with_poles:
        single, double = max(ratios[1], default=0.0), max(ratios[2], default=0.0)
    return VirtualStabilityEstimate(
        float(estimate.relative),
        coefficients[0],
        single,
        double,
        tuple((name, float(value)) for name, value in estimate.checks.items()),
        scale=max((value for row in ratios for value in row), default=0.0),
        absolute=absolute,
        magnitude=magnitude,
        # A requested check that did not run at the point, with its reason
        # (the cross-backend check where the other backend fails the point).
        not_run=tuple(getattr(estimate, "not_run", {}).items()),
        floor_weight=getattr(estimate, "floor_weight", None),
    )


def v2_r2_strategy(value: R2Strategy | str | None) -> R2Strategy:
    """The R2 strategy of a v2 virtual runtime: v2 artifacts carry the
    model-supplied R2 rules only, so ``direct`` is refused."""

    strategy = R2Strategy.AUTO if value is None else R2Strategy(value)
    if strategy is R2Strategy.DIRECT:
        raise CompatibilityError("v2 virtual artifacts carry model-supplied R2 only")
    return strategy


def _rescaled_added(checks: Any) -> bool:
    """Whether a rescued point's estimate gets the rescaled
    reduction-direction check added to ``checks`` (``reduction.
    rescued_checks``; the lane diagnostic's text, review m-a)."""

    from pyamplicol.loops.v2.reduction import rescued_checks

    return rescued_checks(checks) is not None


def v2_options(
    *,
    helicities: Sequence[str] | None = None,
    color_flows: Sequence[str] | None = None,
    r2_strategy: str | None = None,
    stability: VirtualRescuePolicy | None = None,
    poles: PoleSelection | str | None = None,
    stability_checks: VirtualStabilityChecks | None = None,
    on_failure: str = "best-effort",
) -> tuple[PoleSelection, VirtualStabilityChecks]:
    """Validate the public options a v2 virtual runtime does not forward
    unchanged; returns (pole selection, stability checks). A rescue policy
    reaches this check only from the calls that take none (``evaluate``
    runs it before, ``loops.v2.rescue``)."""

    if on_failure not in ON_FAILURE:
        raise ValueError("on_failure must be 'best-effort', 'return' or 'raise'")
    if helicities or color_flows:
        # ``evaluate`` and ``evaluate_resolved`` take them (Born-interfered:
        # helicities at every colour accuracy, colour flows at leading
        # colour, ``loops.v2.selection``; loop-induced: helicities at full
        # colour, ``V2InducedObservablesRuntime``) and remove them before
        # this check; the correlated evaluations reach it (the v2 rule of
        # both process types, MQ-SELECT and lit-sdk-b).
        raise CompatibilityError(
            "v2 correlated virtual evaluations take no helicity or colour-flow "
            "selection; select with evaluate or evaluate_resolved "
            "(Born-interfered processes select helicities at every colour "
            "accuracy and colour flows at leading colour, color.accuracy='lc'; "
            "loop-induced processes select helicities at full colour)"
        )
    v2_r2_strategy(r2_strategy)
    if stability is not None:
        from pyamplicol.loops.v2.rescue import RESCUE_SCOPE

        raise CompatibilityError(RESCUE_SCOPE)
    selection = PoleSelection.ALL if poles is None else pole_selection(poles)
    checks = stability_checks or VirtualStabilityChecks()
    if not isinstance(checks, VirtualStabilityChecks):
        raise TypeError("stability_checks requires VirtualStabilityChecks")
    return selection, checks


def _mapping_kind(member: Any) -> str:
    """How a ``loops.v2.observables.FlavourMember`` is served: a species
    substitution (a flavour member, possibly in permuted leg order) or a
    leg permutation alone (a permutation alias)."""

    if member.species:
        return "a flavour member" + (" in permuted leg order" if member.alias else "")
    return "a permutation alias" if member.alias else "a flavour member"


def _require_backend(native: Any, backend: str) -> None:
    """Refuse typed (``ReductionUnavailable``) a reduction backend the
    native extension does not serve (its capability query,
    ``loops.v2.reduction.native_backends``)."""

    from pyamplicol.api.errors import ReductionUnavailable
    from pyamplicol.loops.v2.reduction import NAMES, native_backends

    if backend not in native_backends(native):
        raise ReductionUnavailable(
            f"reduction {backend!r} was requested, but {NAMES[backend]} is not "
            "built into this native extension (its reduction-backend capability "
            "query)"
        )


class V2ObservablesRuntime:
    """The public virtual-runtime calls over a generated v2 slice's
    observables; the artifact runtime (``loops.v2.artifact.V2VirtualRuntime``)
    delegates its correlated, resolved and flavour-member calls here.

    It answers ``evaluate``, ``evaluate_resolved``, ``evaluate_correlated`` and
    ``evaluate_correlated_many`` with the public result types from an
    ``loops.v2.observables.ObservableSlice``: the colour histories and spin
    classes declared at its generation, optionally for an admitted flavour
    ``member`` (``loops.v2.observables.admit_member``) evaluated by the
    representative. ``executor="native"`` (the default) dresses and reduces
    every batch in the native v2 executor (binary64, ``double-double`` or
    MPFR arbitrary precision; one native plan per output column set, built
    once); ``"python"`` runs the Python reference executor (binary64 or
    arbitrary precision). Resolved output is per Born helicity row; at
    leading colour also per Born colour component, a Born basis element
    (``born-basis-anchored-interference``, design §1.6 decision 3) with ID
    ``basis-<index>`` (a member's are its representative's elements on the
    member's labels). At NLC and full colour the colour is contracted: one
    component per row, with the accuracy as its ID (the documented public
    shape of ``Runtime.evaluate_resolved``).

    Every call takes ``poles`` (a ``PoleSelection``; ``"none"`` is the finite
    part only, poles explicitly absent; ``"uv"`` and ``"ir"`` return the
    ultraviolet or infrared parts, with both origins by component in
    ``pole_parts``) and ``stability_checks`` (rotations
    and/or the reduction-direction check; requirements addendum C): a
    correlated evaluation then carries one estimate per point and output, a
    resolved one per point and entry (helicity row and colour component);
    without checks no estimate exists. ``on_failure="return"`` keeps failed
    points as ``None`` with their reasons. Accuracy is not otherwise
    established and nothing is escalated automatically.
    """

    contribution_kind: Literal["virtual", "loop-induced"] = "virtual"
    execution_mode = "loop_v2"
    # The kinematics improvement's targets (m-lit lit-psimprove,
    # ``kinematics.MassProvider``): the artifact runtime sets its executor's
    # bound masses; None: the masses the slice's native column executors
    # bind from their Python inputs (``assemble._leg_masses``).
    kinematics_masses: Any = None
    # The shell-consistency screen's masses (``kinematics.shell_check``'s
    # provider; an artifact runtime's ``_shell_masses``, which builds no
    # executor): None, the slice's (``_slice_masses``).
    shell_masses: Any = None

    def __init__(
        self,
        observables: Any,
        *,
        model_parameters: ModelParameters | None = None,
        arithmetic: str | None = None,
        precision: int | None = None,
        executor: Literal["native", "python"] = "native",
        member: Any = None,
        mapping: str | None = None,
        flows: Sequence[Any] | None = None,
        flow_reference: bool | None = None,
        flow_colours: Mapping[int, int] | None = None,
        lanes: int | None = None,
        threads: int | None = None,
    ) -> None:
        if executor not in ("native", "python"):
            raise ValueError(f"unknown v2 executor {executor!r}")
        self._observables = observables
        self._catalogue: Any = None
        self._member = member
        # How the member is served, for messages (the artifact's selector
        # knows it; ``_mapping_kind`` otherwise).
        self._mapping = mapping
        # The leading-colour flows a selection names, on the member's labels
        # when given (an artifact runtime's ``_public_flows``); None: the
        # observables' own, read on the member's labels (``_member_flows``).
        self._flows = None if flows is None else tuple(flows)
        # Whether a mapped process's flow ordinals are refused (given with
        # ``flows`` by an artifact runtime; None: read from the slice).
        self._flow_reference = flow_reference
        # A mapped process's legs' colour representations (an artifact
        # runtime's): a flow ID in another valid spelling selects the flow.
        self._flow_colours = None if flow_colours is None else dict(flow_colours)
        self._executor = executor
        self._native_options = {
            key: value
            for key, value in (("lanes", lanes), ("threads", threads))
            if value is not None
        }
        self._native: dict[tuple[Any, ...], Any] = {}
        # Evaluation-time leading-colour selections: the most recently used
        # only (``loops.v2.selection.SelectionCache``).
        self._selections: Any = None
        self._parameters = {
            name: real
            for name, (real, _imaginary) in (
                _parameters(model_parameters) or {}
            ).items()
        }
        # The digits that select the load-time arithmetic for a call naming
        # none: the load's digits, else binary64's 16 (``_precision``).
        self._carrier_digits = 16 if precision is None else precision
        if precision is None and arithmetic == "arbitrary":
            # Arbitrary precision without digits: the default arbitrary-
            # precision digits (500, USER 2026-11-18); binary64's 16 else.
            from pyamplicol.loops.v2.reduction import default_arbitrary_digits

            precision = default_arbitrary_digits()
        self.default_arithmetic = arithmetic or (
            "double" if precision in (None, 16) else "arbitrary"
        )
        self.default_precision = precision if precision is not None else 16
        self._spin_vectors: dict[int, object] = {}
        self._lock = RLock()
        slice_ = observables.slice
        self._sectors = tuple(
            VirtualOrderSector(
                canonical_order(sector),
                tuple(BornLoopPair(born, loop) for born, loop in sorted(pairs)),
            )
            for sector, pairs in slice_.sectors
        )

    # -- declarations ---------------------------------------------------------

    @property
    def external_count(self) -> int:
        return len(self._observables.slice.blocks.process.legs)

    def available_color_correlations(self) -> tuple[ColorCorrelator, ...]:
        return (ColorCorrelator("born"), *self._observables.histories)

    def set_spin_correlation_vectors(
        self, vectors: Mapping[int, object] | None
    ) -> None:
        copied = _copy_spin_vectors(vectors, self._observables.spin_classes)
        with self._lock:
            self._spin_vectors = copied

    def set_model_parameters(self, parameters: Mapping[str, str]) -> None:
        """Update real external parameter overrides (decimal text)."""

        with self._lock:
            self._parameters.update(parameters)

    def clear(self) -> None:
        """Release the native executors; the spin vectors set by
        ``set_spin_correlation_vectors`` stay (the public contract,
        docs/user/correlations.md)."""
        with self._lock:
            self._native = {}
            self._selections = None

    # -- executors --------------------------------------------------------------

    def _runner(self) -> Any:
        """The Python reference evaluation of the slice or of the member."""

        from pyamplicol.loops.v2.observables import MemberObservables

        if self._member is None:
            return self._observables
        return MemberObservables(self._observables, self._member)

    def _native_columns(self, key: tuple[Any, ...]) -> Any:
        """The native executor of one output column set (built once):
        ``("correlated", histories)``, ``("resolved", resolution)`` or
        ``("selection", column)`` (a leading-colour selection, kept while it
        is among the most recently used, ``selection.SelectionCache``)."""

        from pyamplicol.loops.v2 import selection as lc
        from pyamplicol.loops.v2.observables import NativeObservables

        with self._lock:
            if key[0] in (lc.SELECTION, lc.POINT_SELECTION) or (
                key[0] == "resolved" and not isinstance(key[1], str)
            ):
                # An evaluation-time selection, or a resolved selection's
                # own columns (``_resolved_key``).
                if self._selections is None:
                    self._selections = lc.SelectionCache()
                return self._selections.get(key, lambda: self._selection_columns(key))
            found = self._native.get(key)
            if found is None:
                kind, value = key
                options = {"member": self._member, **self._native_options}
                stored = getattr(self._observables, "native_columns", None)
                if stored is not None:
                    # A loaded process's stored columns (no slice).
                    found = self._native[key] = stored(kind, value, **options)
                    return found
                if kind == "correlated":
                    found = NativeObservables.correlated(
                        self._observables, value, **options
                    )
                else:
                    found = NativeObservables.resolved(
                        self._observables, value, **options
                    )
                self._native[key] = found
            return found

    def _selection_columns(self, key: tuple[Any, ...]) -> Any:
        """A selection's native runner: a loaded process's column set formed
        from its stored records, or a slice's executor of the selection's
        column (a resolved selection: of its kept resolved columns)."""

        from pyamplicol.loops.v2.observables import NativeObservables

        kind, column = key
        options = {"member": self._member, **self._native_options}
        stored = getattr(self._observables, "native_columns", None)
        if stored is not None:
            return stored(*key, **options)
        if kind == "resolved":
            resolution, rows, basis = column
            columns = [
                item
                for item in self._observables.resolved_columns(resolution)
                if (rows is None or item.key[0] in rows)
                and (basis is None or item.key[1] in basis)
            ]
            return NativeObservables(self._observables, columns, **options)
        return NativeObservables(self._observables, [column], **options)

    def _run(
        self,
        native_key: tuple[Any, ...],
        python: Callable[[Any, Any, Any], Any],
        points: Sequence[Any],
        scales: Sequence[Any],
        spins: Sequence[Any],
        options: Mapping[str, Any],
        reduction: VirtualReduction | None = None,
        best_effort: bool = False,
        kinematics: tuple[str | None, bool | None] | None = None,
        point_rows: Sequence[Any] | None = None,
    ) -> tuple[list[Any], dict[int, list[str]], dict[int, VirtualReduction]]:
        """Per-point outputs (``None`` for a failed point), the failures and
        the per-point fallback's records; ``reduction`` is the call's backend
        at its carrier (the artifact
        runtime's choice; None: a direct runtime, NinjaRS): the native
        columns reduce on its effective backend at its target
        (``reduction.running``) and take the options of ``_column_options``;
        with its per-point fallback the points it refuses or fails are
        evaluated again on the fallback (``reduction.with_fallback``), whose
        record of each such point (by point index) is returned for the call's
        lane diagnostics and estimates (``_evaluation``, ``_diagnostic``,
        ``_estimate``; per call, never runtime state, so concurrent calls on
        one runtime keep their own records). ``kinematics``: the call's
        kinematics improvement settings (setting, binary64 switch), whose
        resolved variant the rescues' improved points follow
        (``kinematics.calling``), for this call only. ``point_rows``: per
        point the Born row mask the native columns keep
        (``StoredColumns.evaluate``; ``helicity_by_point``)."""

        from pyamplicol.kinematics import calling

        text = (
            _setting_text(*kinematics)
            if kinematics is not None and self._executor == "native"
            else None
        )
        with calling(text):
            return self._run_in(
                native_key,
                python,
                points,
                scales,
                spins,
                options,
                reduction,
                best_effort,
                point_rows,
            )

    def _run_in(
        self,
        native_key: tuple[Any, ...],
        python: Callable[[Any, Any, Any], Any],
        points: Sequence[Any],
        scales: Sequence[Any],
        spins: Sequence[Any],
        options: Mapping[str, Any],
        reduction: VirtualReduction | None,
        best_effort: bool,
        point_rows: Sequence[Any] | None = None,
    ) -> tuple[list[Any], dict[int, list[str]], dict[int, VirtualReduction]]:
        """``_run`` within the call's kinematics setting."""

        from pyamplicol.loops.v2.plan_export import FailedPoints
        from pyamplicol.loops.v2.reduction import current, running, with_fallback

        if not points:
            # An empty batch is valid (as for ``evaluate``): no native call.
            return [], {}, {}
        effective = None if reduction is None else reduction.effective
        if self._executor == "native":

            def batch(
                indices: list[int], chosen: list[int] | None, options: Mapping[str, Any]
            ) -> tuple[list[Any], dict[int, list[str]]]:
                # The backend of the current context (the call's, or its
                # fallback's).
                extra = self._column_options(current() if reduction else None)
                if chosen is not None:
                    indices = [chosen[i] for i in indices]
                if point_rows is not None:
                    extra = {**extra, "point_rows": [point_rows[i] for i in indices]}
                try:
                    return (
                        list(
                            self._native_columns(native_key).evaluate(
                                [points[i] for i in indices],
                                [scales[i] for i in indices],
                                spin=[spins[i] for i in indices],
                                **options,
                                **extra,
                            )
                        ),
                        {},
                    )
                except FailedPoints as failed:
                    return list(failed.results), dict(failed.failures)

            def run(
                chosen: list[int] | None, checks: Any
            ) -> tuple[list[Any], dict[int, list[str]]]:
                # ``checks``: the call's (every point), or the per-point
                # fallback's (``with_fallback``: the call's less the
                # cross-backend check, m-lit R6, ``_estimate`` records why;
                # or its guard's reduction-direction check).
                own = {**options, "stability": checks}
                subset = scales if chosen is None else [scales[i] for i in chosen]
                return isolate_scale_failures(
                    lambda indices: batch(indices, chosen, own), subset
                )

            checks = options.get("stability")
            if reduction is None:
                with running(None):
                    return (*run(None, checks), {})
            # The guard decides on the outputs this call returns, from the
            # fallback's evaluation of those outputs alone (DECISIONS
            # 2026-11-09 14:30 Q7; the selected rows only are dressed).
            return with_fallback(
                run,
                reduction,
                len(points),
                checks,
                self._carrier(options),
                best_effort=best_effort,
            )
        if effective is not None:
            # The Python reference executor reduces on the backends the
            # native extension serves (``reduction.native_backends``: its
            # capability query; TIRust through ``V2TirReducer``).
            _require_backend(self._observables.slice.native, effective)
        out: list[Any] = []
        failures: dict[int, list[str]] = {}
        for index, (point, scale, spin) in enumerate(
            zip(points, scales, spins, strict=True)
        ):
            try:
                with running(effective):
                    out.append(python(point, scale, spin))
            except ArithmeticError as error:
                out.append(None)
                failures[index] = [str(error)]
        return out, failures, {}

    def _improve(
        self,
        points: list[Any],
        scales: list[str],
        precision: Any,
        setting: str | None,
        binary64: bool | None,
        parameters: Mapping[str, str] | None = None,
    ) -> tuple[list[Any], list[Any]]:
        """One carrier's points of a call and their kinematics records
        (m-lit lit-psimprove, ``kinematics.LevelImprover``): the caller's
        exact inputs improved in the carrier of ``precision`` (the native
        executor's; the Python reference executor, an oracle lane, is not
        improved)."""

        from pyamplicol.kinematics import LevelImprover, initial_count, resolve

        if self._executor != "native":
            return points, [None] * len(points)
        settings = resolve(setting, binary64)
        if settings.variant(precision.arithmetic) is None and not settings.records(
            precision.arithmetic
        ):
            return points, [None] * len(points)
        from functools import partial

        # The call's one parameter snapshot (``parameters``).
        provider = partial(
            self.kinematics_masses or self._slice_masses, parameters=parameters
        )
        legs = self._observables.slice.blocks.process.legs
        improver = LevelImprover(settings, initial_count(legs), provider)
        return improver.level(points, scales, precision)

    def _shell(
        self,
        momenta: Any,
        points: list[Any],
        scales: list[str],
        precision: Any,
        reduction: VirtualReduction | None,
        parameters: Mapping[str, str] | None = None,
        native_key: tuple[Any, ...] | None = None,
    ) -> Any:
        """The shell-consistency screen (``kinematics.shell_check``) on one
        carrier's points of a call (the caller's legs, after ``_improve``;
        ``momenta`` as supplied) against the masses the call binds, at the
        call's point target; None in the unchecked mode (nothing measured)."""

        from pyamplicol.kinematics import input_roundoff, shell_check
        from pyamplicol.loops.v2.reduction import default_target

        if reduction is not None and reduction.unchecked:
            return None
        target = (
            default_target()
            if reduction is None or reduction.target is None
            else reduction.target
        )
        from functools import partial

        # The call's one parameter snapshot (``parameters``): the masses the
        # evaluation binds at the parameters it evaluates with.
        provider: Any = partial(
            self.shell_masses or self._slice_masses, parameters=parameters
        )
        bind = None
        if self._executor == "native" and native_key is not None:
            # The masses the call's own column executor binds (``leg_masses``:
            # its native tree program's binding, read in the carrier of the
            # evaluation; the set is the one ``_run`` evaluates, built once).
            bind = getattr(self._native_columns(native_key), "leg_masses", None)
        if callable(bind):

            def provider(
                precision: Any, point: Any, scale: Any, count: int
            ) -> list[Any]:
                del count
                return list(bind(point, scale, parameters, precision))

        return shell_check(
            points,
            scales,
            precision,
            provider,
            float(target),
            input_roundoff(momenta),
        )

    def _slice_masses(
        self,
        precision: Any,
        point: Any,
        scale: Any,
        count: int,
        parameters: Mapping[str, str] | None = None,
    ) -> list[Any]:
        """The legs' squared masses the slice's native column executors
        bind (their Python inputs, ``assemble._leg_masses``), on the caller's
        legs."""

        from pyamplicol.loops.v2.assemble import _fraction, _leg_masses

        del point, count
        slice_ = self._observables.slice
        if parameters is None:
            with self._lock:
                parameters = dict(self._parameters)
        values = slice_._point_parameters(dict(parameters), _fraction(scale), precision)
        masses = list(_leg_masses(slice_, values, precision.working_digits))
        member = self._member
        return masses if member is None else [masses[leg] for leg in member.legs]

    def _estimate(
        self,
        result: Any,
        with_poles: bool,
        index: int,
        checks: VirtualStabilityChecks | None,
        served: Mapping[int, VirtualReduction] | None = None,
    ) -> VirtualStabilityEstimate | None:
        """A point's public estimate; a point the per-point fallback served
        (``served``, the call's records from ``_run``) records its
        cross-backend check as not run, with the fallback's reason (m-lit
        R6)."""

        from pyamplicol.loops.v2.stability import CROSS

        estimate = v2_public_estimate(
            result.stability,
            with_poles,
            contribution=self.contribution_kind,
            sectors=[sector.order for sector in self._sectors],
        )
        own = (served or {}).get(index)
        if (
            own is not None
            and estimate is not None
            and checks is not None
            and checks.cross_backend
        ):
            estimate = replace(
                estimate, not_run=(*estimate.not_run, (CROSS, own.reason))
            )
        return estimate

    @staticmethod
    def _carrier(options: Mapping[str, Any]) -> str:
        """The call's carrier (``reduction.CARRIERS``): its options' v2
        ``Precision`` (``_precision``; absent: binary64, as the native column
        runners read it), which the per-point fallback and its guard keep
        (``reduction.with_fallback``)."""

        precision = options.get("precision")
        return "double" if precision is None else str(precision.arithmetic)

    def _column_options(self, backend: str | None) -> dict[str, Any]:
        """The native column runners' options for the effective ``backend``
        of the call (or of its per-point fallback; None: a direct runtime):
        none for the Born-interfered stored columns (they read the effective
        backend from ``reduction.running``, set by ``_run``)."""

        del backend
        return {}

    # -- evaluation -----------------------------------------------------------

    def _precision(
        self, arithmetic: str | None, precision: int | None
    ) -> tuple[str, Any]:
        """(public arithmetic, v2 ``Precision`` carrier)."""

        from pyamplicol.loops.v2.assemble import Precision

        precision = self.default_precision if precision is None else precision
        arithmetic = arithmetic or (
            self.default_arithmetic if precision == self._carrier_digits else None
        )
        arithmetic = arithmetic or ("double" if precision == 16 else "arbitrary")
        if arithmetic == "double":
            return arithmetic, Precision.double()
        if arithmetic == "arbitrary":
            return arithmetic, Precision.arbitrary(precision)
        if arithmetic == "double-double" and self._executor == "native":
            return arithmetic, Precision.double_double()
        raise CompatibilityError(
            f"the v2 {self._executor} executor does not evaluate in {arithmetic!r}"
        )

    def _scalar(self, value: Any, arithmetic: str, correlated: bool) -> VirtualScalar:
        if arithmetic == "double":
            return complex(value) if correlated else float(value)
        if correlated:
            real, imaginary = (
                (value.real, value.imag)
                if not isinstance(value, Decimal)
                else (value, Decimal(0))
            )
            return CorrelatedValue(Decimal(real), Decimal(imaginary))
        return Decimal(value)

    def _laurent(
        self, laurent: Any, arithmetic: str, correlated: bool, with_poles: bool = True
    ) -> LaurentCoefficients:
        if not with_poles:
            absent = cast(VirtualScalar, None)
            return LaurentCoefficients(
                self._scalar(laurent.finite, arithmetic, correlated), absent, absent
            )
        if laurent.single_pole is None:
            raise CompatibilityError("public virtual results carry all three poles")
        return LaurentCoefficients(
            *(
                self._scalar(value, arithmetic, correlated)
                for value in laurent.coefficients
            )
        )

    def _diagnostic(
        self,
        arithmetic: str,
        precision: Any,
        checked: bool,
        index: int = 0,
        reasons: Sequence[str] | None = None,
        reductions: Mapping[str, VirtualReduction] | None = None,
        served: Mapping[int, VirtualReduction] | None = None,
        lane_rescue: tuple[tuple[str, int], ...] = (),
        added: bool = False,
        shell: Any = None,
    ) -> VirtualLaneDiagnostic:
        # The shell-consistency screen's measure and mark of the point
        # (``kinematics.shell_check``), in every lane as it is built.
        mass_shell = None if shell is None else shell.defects[index]
        mark = (
            ()
            if shell is None or index not in shell.reasons
            else (shell.reasons[index],)
        )
        bits = {"double": 53, "double-double": 106}.get(arithmetic) or math.ceil(
            precision.digits * math.log2(10)
        )
        executor = "native" if self._executor == "native" else "Python reference"
        # The call's reduction backend at this carrier (``reductions``: the
        # artifact runtime's resolved choices; none for a direct runtime), or
        # the point's own when the per-point fallback evaluated it again
        # (``served``: the call's records from ``_run``).
        reduction = None if reductions is None else reductions[arithmetic]
        reduction = (served or {}).get(index, reduction)
        if reasons is not None:
            reason = "; ".join(reasons)
            return VirtualLaneDiagnostic(
                "failed",
                arithmetic,  # type: ignore[arg-type]
                bits,
                False,
                f"v2 {executor} executor: {reason}",
                failures=(
                    VirtualFailureDiagnostic(
                        index, None, None, None, "v2-evaluation", reason
                    ),
                ),
                reduction=reduction,
                mass_shell=mass_shell,
            )
        best = None if reduction is None else reduction.best_effort
        if best is not None:
            # Every configured alternative refused the point; its value is
            # the unchecked reduction's (``on_failure="best-effort"``).
            return VirtualLaneDiagnostic(
                "best-effort",
                arithmetic,  # type: ignore[arg-type]
                bits,
                False,
                f"v2 {executor} executor; {best_effort_detail(best)}"
                + "".join(f"; accuracy not established: {r}" for r in mark),
                failures=(
                    VirtualFailureDiagnostic(
                        index, None, None, None, "v2-evaluation", best.refusal
                    ),
                ),
                reduction=reduction,
                mass_shell=mass_shell,
                uncertified=mark,
            )
        from pyamplicol.api.virtual_results import (
            VirtualReductionRescue,
            reduction_rescue_text,
            served_by_lane_rescue,
            uncertified_detail,
            uncertified_reasons,
        )

        rescue = (
            VirtualLaneRescue.of(lane_rescue)
            if served_by_lane_rescue(lane_rescue)
            else None
        )
        own_rescue = VirtualReductionRescue.of(lane_rescue)
        # Lanes served without accuracy evidence, as on the summed route
        # (``artifact._result``): the reasons kept, accuracy not established.
        uncertified = uncertified_reasons(lane_rescue)
        if self._executor != "native" and (
            reduction is None or reduction.effective == "ninjars"
        ):
            # The Python reference executor's NinjaRS reductions do not carry
            # the reduction's own record of lanes served without accuracy
            # evidence: its values are returned, never certified.
            uncertified = (*uncertified, PYTHON_REFERENCE_UNCERTIFIED)
        uncertified = (*uncertified, *mark)
        return VirtualLaneDiagnostic(
            "success",
            arithmetic,  # type: ignore[arg-type]
            bits,
            False,
            f"v2 {executor} executor; "
            + (
                "accuracy is estimated only by the requested stability checks"
                if checked
                else _NO_CHECK_DETAIL
            )
            + ("" if rescue is None else "; " + rescue_text(rescue, added))
            + ("" if own_rescue is None else "; " + reduction_rescue_text(own_rescue))
            + uncertified_detail(uncertified),
            reduction=reduction,
            lane_rescue=rescue,
            mass_shell=mass_shell,
            reduction_rescue=own_rescue,
            uncertified=uncertified,
        )

    def _failed(self, failures: Mapping[int, Sequence[str]], on_failure: str) -> None:
        if failures and on_failure == "raise":
            index = min(failures)
            raise EvaluationError(
                f"v2 virtual evaluation failed at point {index}: "
                + "; ".join(failures[index])
            )

    def _evaluation(
        self,
        results: Sequence[Any],
        failures: Mapping[int, Sequence[str]],
        arithmetic: str,
        precision: Any,
        correlated: bool,
        poles: PoleSelection = PoleSelection.ALL,
        checks: VirtualStabilityChecks | None = None,
        reductions: Mapping[str, VirtualReduction] | None = None,
        served: Mapping[int, VirtualReduction] | None = None,
        rescues: Sequence[Any] | None = None,
        shell: Any = None,
    ) -> VirtualEvaluation:
        """``results``: one output per point; ``rescues``: per point its lane
        rescue when ``results`` are outputs taken from each point's mapping
        (``plan_export.RescuedOutputs``; else read from the result);
        ``shell``: the call's mass-shell measure (``kinematics.ShellCheck``)."""

        born_orders = self._default_born_orders()
        checked = checks is not None and checks.enabled
        with_poles = computes_poles(poles)
        born_values: list[Any] = []
        values: list[Any] = []
        diagnostics: list[VirtualLaneDiagnostic] = []
        estimates: list[VirtualStabilityEstimate | None] = []
        split = splits_poles(poles)
        parts: list[VirtualPoleParts | None] = []
        for index, result in enumerate(results):
            if result is None:
                born_values.append(None)
                values.append(None)
                estimates.append(None)
                parts.append(None)
                diagnostics.append(
                    self._diagnostic(
                        arithmetic,
                        precision,
                        checked,
                        index,
                        failures.get(index, ["failed"]),
                        reductions,
                        served,
                        shell=shell,
                    )
                )
                continue
            born_values.append(
                tuple(
                    self._scalar(result.born.get(order, 0), arithmetic, correlated)
                    for order in born_orders
                )
            )
            values.append(
                tuple(
                    self._laurent(
                        result.components["virtual"][sector.order],
                        arithmetic,
                        correlated,
                        with_poles,
                    )
                    for sector in self._sectors
                )
            )
            estimates.append(self._estimate(result, with_poles, index, checks, served))
            if split:
                origins = result.pole_origins
                parts.append(
                    VirtualPoleParts(
                        *(
                            {
                                name: tuple(
                                    self._laurent(
                                        origins[origin][name][sector.order],
                                        arithmetic,
                                        correlated,
                                    )
                                    for sector in self._sectors
                                )
                                for name in POLE_COMPONENTS
                            }
                            for origin in POLE_ORIGINS
                        )
                    )
                )
            diagnostics.append(
                self._diagnostic(
                    arithmetic,
                    precision,
                    checked,
                    index,
                    reductions=reductions,
                    served=served,
                    shell=shell,
                    lane_rescue=(
                        getattr(result, "lane_rescue", ())
                        if rescues is None
                        else rescues[index]
                    ),
                    added=_rescaled_added(checks),
                )
            )
        return VirtualEvaluation(
            born_values=tuple(born_values),
            values=tuple(values),
            born_orders=born_orders,
            sectors=self._sectors,
            diagnostics=tuple(diagnostics),
            r2=R2Selection(R2Strategy.MODEL, R2Strategy.MODEL, "model-supplied R2"),
            correlated=correlated,
            color_accuracy=self._observables.slice.request.accuracy,
            poles=poles,
            stability=tuple(estimates) if checked else None,
            pole_parts=tuple(parts) if split else None,
            contribution=self.contribution_kind,
        )

    def _default_born_orders(self) -> tuple[tuple[tuple[str, int], ...], ...]:
        """The squared Born orders (the keys of ``PointResult.born``)."""

        from pyamplicol.loops.v2.families import add_orders

        orders = self._observables.slice.blocks.born_orders
        return tuple(
            sorted({canonical_order(add_orders(a, b)) for a in orders for b in orders})
        )

    def selection_catalogue(self) -> Any:
        """The helicity rows and leading-colour flows a selection names
        (``loops.v2.selection.Catalogue``; no flows below leading colour).
        A mapped process names its own: its rows in its resolved order
        (``evaluate_resolved``) and its flows read on its labels
        (``_member_flows``); ``_stored_rows`` reads its rows back on the
        representative's legs, its flows keep their Born basis elements."""

        from pyamplicol.loops.v2 import selection

        with self._lock:
            if self._catalogue is None:
                rows = tuple(self._observables.rows)
                if self._member is not None:
                    rows = tuple(sorted(self._member.row(row) for row in rows))
                self._catalogue = selection.Catalogue(
                    rows,
                    self._member_flows(),
                    ordinals=not self._referenced_member(),
                    colours=self._flow_colours,
                )
            return self._catalogue

    def _referenced_member(self) -> bool:
        """Whether a mapped process's flow ordinals are refused (given by an
        artifact runtime, ``V2VirtualRuntime._ordinals_refused``; a slice's
        member with a reference colour order keeps the stored order): its
        flows are then selected by ID only (``Catalogue.ordinals``)."""

        member = self._member
        if member is None or not member.alias:
            return False
        if self._flow_reference is not None:
            return self._flow_reference
        chosen = self._observables.slice.request.selection
        return chosen is not None and chosen.color_order is not None

    def _member_flows(self) -> tuple[Any, ...]:
        """The leading-colour flows on the selected process's labels: the
        given ones (``flows``), else the observables' (a slice's,
        ``selection.slice_flows``), read on a permuted member's labels in the
        tree engine's spelling and order (``selection.member_flows``)."""

        from pyamplicol.loops.v2 import selection

        if self._flows is not None:
            return self._flows
        observables = self._observables
        flows = getattr(observables, "flows", None)
        if flows is None:
            flows = selection.slice_flows(observables.slice)
        member = self._member
        if member is None or not member.alias:
            return tuple(flows)
        slice_ = observables.slice
        # The process legs' colour roles (``processes.ir.ProcessLegIR``) as
        # outgoing representations.
        roles = {"fundamental": 3, "antifundamental": -3, "adjoint": 8}
        colours = {
            int(leg.label): roles.get(str(leg.color_role), 1)
            for leg in slice_.blocks.process.legs
        }
        chosen = slice_.request.selection
        return selection.member_flows(
            flows,
            member.legs,
            colours,
            keep_order=chosen is not None and chosen.color_order is not None,
        )

    def _stored_rows(self, rows: frozenset[Any] | None) -> frozenset[Any] | None:
        """A mapped process's selected helicity rows (its own legs) as the
        representative's rows they relabel (``FlavourMember.row``)."""

        member = self._member
        if rows is None or member is None:
            return rows
        stored = {member.row(row): row for row in self._observables.rows}
        return frozenset(stored[row] for row in rows)

    def evaluate(
        self,
        momenta: Momenta,
        *,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None = None,
        precision: int | None = None,
        arithmetic: str | None = None,
        helicities: Sequence[str] | None = None,
        color_flows: Sequence[str] | None = None,
        stability: VirtualRescuePolicy | None = None,
        reductions: Mapping[str, VirtualReduction] | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        helicity_by_point: Sequence[str] | None = None,
        **options: Any,
    ) -> VirtualEvaluation:
        """The virtual of every point; at leading colour ``helicities`` and
        ``color_flows`` select Born helicity rows and colour flows with the
        tree engine's IDs and ordinals (``loops.v2.selection``): the sum of
        their Born-anchored entries, Born included. ``helicity_by_point``
        selects one helicity row per point instead, in one batch
        (``_evaluate_selected``). ``stability`` runs a
        rescue policy (``loops.v2.rescue``) over these evaluations.
        ``reductions`` (every call): the reduction backend per carrier that
        each lane diagnostic records (the artifact runtime's resolved
        choices, ``V2VirtualRuntime._reduction_choices``).
        ``kinematics_improvement`` / ``kinematics_improvement_binary64``:
        the kinematics improvement (``pyamplicol.kinematics``) of every
        carrier's points."""

        options["kinematics_improvement"] = kinematics_improvement
        options["kinematics_improvement_binary64"] = kinematics_improvement_binary64
        if stability is not None:
            return self._rescued(
                momenta,
                stability,
                mu_r2=mu_r2,
                precision=precision,
                arithmetic=arithmetic,
                helicities=helicities,
                color_flows=color_flows,
                reductions=reductions,
                helicity_by_point=helicity_by_point,
                **options,
            )
        if helicities or color_flows or helicity_by_point:
            return self._evaluate_selected(
                momenta,
                helicities,
                color_flows,
                mu_r2=mu_r2,
                precision=precision,
                arithmetic=arithmetic,
                reductions=reductions,
                helicity_by_point=helicity_by_point,
                **options,
            )
        return self.evaluate_correlated_many(
            momenta,
            {"born": CorrelatedRequest("born", {})},
            mu_r2=mu_r2,
            precision=precision,
            arithmetic=arithmetic,
            _correlated=False,
            reductions=reductions,
            **options,
        )["born"]

    def _rescued(
        self,
        momenta: Momenta,
        stability: VirtualRescuePolicy,
        *,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None,
        precision: int | None,
        arithmetic: str | None,
        helicities: Sequence[str] | None,
        color_flows: Sequence[str] | None,
        on_failure: Literal["best-effort", "return", "raise"] = "best-effort",
        # Keyed by the call's carrier, or under a rescue policy by each
        # ``VirtualRescueLevel`` (``V2VirtualRuntime._reduction_choices``).
        reductions: Mapping[Any, VirtualReduction | None] | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        helicity_by_point: Sequence[str] | None = None,
        **options: Any,
    ) -> VirtualEvaluation:
        """``evaluate`` under a rescue policy: each level one ``evaluate``
        of the points it receives, from their original exact inputs (each
        level improves them in its own carrier, m-lit lit-psimprove), with
        their own ``helicity_by_point`` selectors."""

        from pyamplicol.loops.v2.rescue import rescue, rescue_policy

        policy = cast(
            VirtualRescuePolicy,
            rescue_policy(
                stability,
                arithmetic=arithmetic,
                precision=precision,
                default_precision=self.default_precision,
                stability_checks=options.pop("stability_checks", None),
            ),
        )
        # The entry's parameter snapshot (``_snapshot``), if passed down.
        given = options.pop("_parameters", None)
        v2_options(on_failure=on_failure, **options)
        points, scales = _inputs(momenta, mu_r2, self.external_count)
        if reductions is None and any(
            item.reduction != "auto" for item in policy.levels
        ):
            # A direct runtime resolves each level's EXPLICIT backend for its
            # carrier from the native extension's capability query
            # (``reduction.resolve`` on the summed route, as the artifact
            # runtime does): an explicit backend it cannot serve is refused
            # typed. Its "auto" levels keep the direct runtime's own rule,
            # as an all-"auto" policy and a call without a policy do (no
            # resolved choice: NinjaRS), so that a level's backend does not
            # depend on its neighbours' requests (DECISIONS 2026-11-09 02:02
            # (c); the artifact runtime resolves every level,
            # ``V2VirtualRuntime._reduction_choices``).
            from pyamplicol.loops.v2.reduction import SUMMED, resolve

            native = self._observables.slice.native
            reductions = {
                item: None
                if item.reduction == "auto"
                else resolve(
                    item.reduction,
                    contribution=self.contribution_kind,
                    carrier=item.arithmetic,
                    native=native,
                    route=SUMMED,
                )
                for item in policy.levels
            }

        # Every level from the caller's own representation (a float stays a
        # binary64 for the shell screen's input roundoff, ``kinematics.
        # input_roundoff``; the values are those of ``points``), and on ONE
        # parameter snapshot taken at the policy's entry (every rung, every
        # route: a concurrent set_model_parameters acts on later calls only).
        supplied = list(momenta)
        snapshot = self._snapshot(given)

        def level(indices: tuple[int, ...], rung: Any) -> VirtualEvaluation:
            chosen = None if reductions is None else reductions[rung]
            return self.evaluate(
                [supplied[i] for i in indices],
                mu_r2=[scales[i] for i in indices],
                arithmetic=rung.arithmetic,
                precision=rung.precision,
                helicities=helicities,
                color_flows=color_flows,
                helicity_by_point=(
                    None
                    if helicity_by_point is None
                    else [helicity_by_point[i] for i in indices]
                ),
                stability_checks=rung.checks,
                # Only the last level serves best-effort values; the earlier
                # ones return their refused points to the next level.
                on_failure=(
                    "best-effort"
                    if on_failure == "best-effort" and rung is policy.levels[-1]
                    else "return"
                ),
                # The level's own backend (the artifact runtime resolves one
                # per level, ``V2VirtualRuntime._reduction_choices``).
                reductions=None if chosen is None else {rung.arithmetic: chosen},
                kinematics_improvement=kinematics_improvement,
                kinematics_improvement_binary64=kinematics_improvement_binary64,
                _parameters=snapshot,
                **options,
            )

        return rescue(policy, len(points), level, on_failure=on_failure)

    def _snapshot(self, given: Mapping[str, str] | None = None) -> dict[str, str]:
        """The call's one immutable parameter snapshot: the one taken at the
        public entry (``given``: an artifact runtime's, or a rescue
        policy's, passed down as the private option ``_parameters`` to every
        level), else the runtime's current parameters."""

        if given is not None:
            return dict(given)
        with self._lock:
            return dict(self._parameters)

    def _require_selection(
        self,
        helicities: Sequence[str] | None,
        color_flows: Sequence[str] | None,
        *,
        resolved: bool = False,
    ) -> None:
        """Refuse a selection the process cannot serve: helicity rows are
        selectable at every colour accuracy, colour flows at leading colour
        only (NLC and full colour contract the colour,
        ``selection.require_colour_flows``)."""

        from pyamplicol.loops.v2 import selection as lc

        del helicities, resolved
        lc.require_colour_flows(self._observables.slice.request.accuracy, color_flows)

    def _resolution(self, color_resolution: str | None) -> tuple[Any, tuple[Any, ...]]:
        """(the resolved column set's key, its colour components) of
        ``evaluate_resolved``: at leading colour one entry per Born basis
        element, else one contracted component."""

        if color_resolution is not None:
            raise CompatibilityError(
                "color_resolution selects the colour axis of a loop-induced "
                "process's resolved output; a Born-interfered virtual resolves "
                "its colour by its accuracy"
            )
        if self._observables.slice.request.accuracy == "lc":
            return "helicity-colour", tuple(self._observables.components)
        return "helicity", (None,)

    def _resolved_key(
        self,
        resolution: Any,
        kept: frozenset[Any] | None,
        basis: frozenset[int] | None = None,
    ) -> tuple[Any, ...]:
        """The native column set of ``evaluate_resolved``: every resolved
        column, or a selection's kept rows' (and at leading colour the kept
        basis elements') columns only, so an unselected row's column is
        neither formed, dressed nor reduced (lit-fc-hel (G3); its own column
        set, kept among the runtime's evaluation-time selections)."""

        if kept is None and basis is None:
            return ("resolved", resolution)
        return ("resolved", (resolution, kept, basis))

    def _colour_ids(
        self, components: Sequence[Any]
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """(Born, virtual) colour IDs of the resolved components: a Born
        basis element's ``basis-<i>`` at leading colour, else the accuracy."""

        accuracy = self._observables.slice.request.accuracy
        if accuracy == "lc":
            ids = tuple(f"basis-{b}" for b in components)
            return ids, ids
        return (str(accuracy),), (str(accuracy),)

    def prepare_selection(
        self,
        helicities: Sequence[str],
        *,
        arithmetic: str | None,
        precision: int | None,
        backends: Sequence[str],
        unchecked: bool,
    ) -> None:
        """Warm a helicity selection's native columns in a carrier without
        evaluating a point: the selection's runner (kept among the
        runtime's evaluation-time selections), its executor and reduction
        engines, and its row liveness (``StoredColumns.prepare``), so the
        first selected call does not form them. Nothing for the reference
        executor or a runner without a warm entry."""

        from pyamplicol.loops.v2 import selection as lc

        self._require_selection(helicities, None)
        rows, basis = self.selection_catalogue().resolve(helicities, None)
        column = lc.column(self._stored_rows(rows), basis)
        if self._executor != "native":
            return
        runner = self._native_columns((lc.SELECTION, column))
        warm = getattr(runner, "prepare", None)
        if warm is None:
            return
        _, carrier = self._precision(arithmetic, precision)
        warm(carrier, backends, unchecked)

    def _point_selection(
        self, helicity_by_point: Sequence[str], basis: frozenset[int] | None
    ) -> tuple[Any, tuple[Any, ...], list[Any], list[Any] | None]:
        """A ``helicity_by_point`` batch's (union column, native key, each
        point's own column, each point's Born row mask): the native columns
        of the union of the points' rows (the masks of their selection, the
        families any of them reaches), the tree fill keeping each point's
        own row only (``StoredColumns.evaluate(point_rows=...)``), so one
        native call evaluates the batch. A loop-induced process forms one
        output per distinct column on the same amplitude vectors (its
        executor dresses their union, ``lc.POINT_SELECTION``)."""

        from pyamplicol.loops.v2 import selection as lc

        catalogue = self.selection_catalogue()
        resolved: dict[str, frozenset[Any]] = {}
        point_columns = []
        for name in helicity_by_point:
            rows = resolved.get(name)
            if rows is None:
                found, _ = catalogue.resolve([name], None)
                rows = resolved[name] = cast(frozenset[Any], self._stored_rows(found))
            point_columns.append(lc.column(rows, basis))
        union = frozenset().union(*(c.rows for c in point_columns))
        column = lc.column(union, basis)
        if self.contribution_kind == "loop-induced":
            distinct = tuple(sorted(set(point_columns), key=lambda c: c.key))
            return column, (lc.POINT_SELECTION, distinct), point_columns, None
        if self._executor == "native":
            runner = self._native_columns((lc.SELECTION, column))
            if not getattr(runner, "point_rows", False):
                raise CompatibilityError(
                    "helicity_by_point runs on a loaded process's native columns; "
                    "select one helicity set per call (helicities=...) here"
                )
        stored = self._observables.rows
        point_rows = [tuple(row in c.rows for row in stored) for c in point_columns]
        return column, (lc.SELECTION, column), point_columns, point_rows

    def _evaluate_selected(
        self,
        momenta: Momenta,
        helicities: Sequence[str] | None,
        color_flows: Sequence[str] | None,
        *,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None = None,
        precision: int | None = None,
        arithmetic: str | None = None,
        on_failure: Literal["best-effort", "return", "raise"] = "best-effort",
        reductions: Mapping[str, VirtualReduction] | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        helicity_by_point: Sequence[str] | None = None,
        **options: Any,
    ) -> VirtualEvaluation:
        """One selection column (``selection.column``) of every point; with
        ``helicity_by_point`` each point's own helicity row, the batch in
        one native call (``_point_selection``)."""

        from pyamplicol.loops.v2 import selection as lc

        # The entry's parameter snapshot (``_snapshot``), if passed down.
        given = options.pop("_parameters", None)
        poles, checks = v2_options(on_failure=on_failure, **options)
        observables = self._observables
        self._require_selection(helicities, color_flows)
        # A mapped process names its own rows and flows; the column reads
        # the representative's rows and Born basis elements.
        rows, basis = self.selection_catalogue().resolve(helicities, color_flows)
        column = lc.column(self._stored_rows(rows), basis)
        arithmetic, carrier = self._precision(arithmetic, precision)
        points, scales = _inputs(momenta, mu_r2, self.external_count)
        native_key: tuple[Any, ...] = (lc.SELECTION, column)
        point_columns: list[Any] | None = None
        point_rows: list[Any] | None = None
        if helicity_by_point is not None:
            if len(helicity_by_point) != len(points):
                raise ValueError(
                    "helicity_by_point needs one helicity selector per point: "
                    f"{len(helicity_by_point)} for {len(points)} points"
                )
            column, native_key, point_columns, point_rows = self._point_selection(
                helicity_by_point, basis
            )
        # One immutable parameter snapshot for the call (the entry's, passed
        # down, else taken here): the improvement, the screen and the
        # evaluation all take it.
        parameters = self._snapshot(given)
        points, kinematics = self._improve(
            points,
            scales,
            carrier,
            kinematics_improvement,
            kinematics_improvement_binary64,
            parameters,
        )
        shell = self._shell(
            momenta,
            points,
            scales,
            carrier,
            None if reductions is None else reductions[arithmetic],
            parameters,
            (lc.SELECTION, column),
        )
        settings = {
            "parameters": parameters,
            "precision": carrier,
            "poles": poles.value,
            "stability": checks.to_checks() if checks.enabled else None,
        }

        member = self._member

        def python(point: Any, scale: Any, own: Any) -> Any:
            # ``own``: the point's column under ``helicity_by_point`` (the
            # reference executor evaluates each point's own selection).
            return observables._run(
                [column if own is None else own],
                point if member is None else member.point(point),
                scale,
                settings["parameters"],
                settings["precision"],
                settings["poles"],
                None,
                None,
                settings["stability"],
            )

        native = self._executor == "native"
        own_columns = (
            point_columns
            if point_columns is not None and not native
            else [None] * len(points)
        )
        per_point, failures, served = self._run(
            native_key,
            python,
            points,
            scales,
            own_columns,
            settings,
            None if reductions is None else reductions[arithmetic],
            best_effort=on_failure == "best-effort",
            kinematics=(kinematics_improvement, kinematics_improvement_binary64),
            point_rows=point_rows if native else None,
        )
        self._failed(failures, on_failure)
        # Each point's output key: its own column's on a loop-induced batch
        # and the reference executor, else the batch's union column.
        keys = [
            column.key
            if point_columns is None or (native and native_key[0] == lc.SELECTION)
            else point_columns[index].key
            for index in range(len(points))
        ]
        return with_kinematics(
            self._evaluation(
                [
                    None if result is None else result[keys[index]]
                    for index, result in enumerate(per_point)
                ],
                failures,
                arithmetic,
                carrier,
                False,
                poles,
                checks,
                reductions,
                served,
                [getattr(result, "lane_rescue", ()) for result in per_point],
                shell,
            ),
            kinematics,
        )

    def evaluate_correlated(
        self, momenta: Momenta, *, color_correlation: str = "born", **kwargs: Any
    ) -> VirtualEvaluation:
        return self.evaluate_correlated_many(
            momenta, {"selected": CorrelatedRequest(color_correlation)}, **kwargs
        )["selected"]

    def evaluate_correlated_many(
        self,
        momenta: Momenta,
        requests: Mapping[str, CorrelatedRequest],
        *,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None = None,
        precision: int | None = None,
        arithmetic: str | None = None,
        on_failure: Literal["best-effort", "return", "raise"] = "best-effort",
        _correlated: bool = True,
        reductions: Mapping[str, VirtualReduction] | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        **options: Any,
    ) -> dict[str, VirtualEvaluation]:
        """Every request on one batch; requests with equal spin sources share
        their seed columns (one dressing per point and source assignment; one
        native batch per source assignment, ``_correlated_batches``)."""

        # The entry's parameter snapshot (``_snapshot``), if passed down.
        given = options.pop("_parameters", None)
        selection, checks = v2_options(on_failure=on_failure, **options)
        arithmetic, carrier = self._precision(arithmetic, precision)
        points, scales = _inputs(momenta, mu_r2, self.external_count)
        # One immutable parameter snapshot for the call (the entry's, passed
        # down, else taken here): the improvement, the screen and the
        # evaluation all take it.
        parameters = self._snapshot(given)
        points, kinematics = self._improve(
            points,
            scales,
            carrier,
            kinematics_improvement,
            kinematics_improvement_binary64,
            parameters,
        )
        shell = None
        groups, sources = self._spin_groups(requests, len(points))
        settings = {
            "parameters": parameters,
            "precision": carrier,
            "poles": selection.value,
            "stability": checks.to_checks() if checks.enabled else None,
        }
        reduction = None if reductions is None else reductions[arithmetic]
        out: dict[str, VirtualEvaluation] = {}
        for outputs, spins, python, labels in self._correlated_batches(
            requests, groups, sources, len(points), settings
        ):
            if shell is None:
                # (The masses every column set's executor binds alike: the
                # first batch's.)
                shell = self._shell(
                    momenta,
                    points,
                    scales,
                    carrier,
                    None if reductions is None else reductions[arithmetic],
                    parameters,
                    ("correlated", outputs),
                )
            per_point, failures, served = self._run(
                ("correlated", outputs),
                python,
                points,
                scales,
                spins,
                settings,
                reduction,
                best_effort=on_failure == "best-effort",
                kinematics=(kinematics_improvement, kinematics_improvement_binary64),
            )
            self._failed(failures, on_failure)
            for label, output in labels:
                out[label] = with_kinematics(
                    self._evaluation(
                        [
                            None if results is None else results[output]
                            for results in per_point
                        ],
                        failures,
                        arithmetic,
                        carrier,
                        _correlated,
                        selection,
                        checks,
                        reductions,
                        served,
                        [getattr(results, "lane_rescue", ()) for results in per_point],
                        shell,
                    ),
                    kinematics,
                )
        return {label: out[label] for label in requests}

    def _correlated_batches(
        self,
        requests: Mapping[str, CorrelatedRequest],
        groups: Mapping[tuple[Any, ...], list[str]],
        sources: Mapping[tuple[Any, ...], tuple[dict[int, Any], ...]],
        point_count: int,
        settings: Mapping[str, Any],
    ) -> Iterator[tuple[tuple[Any, ...], list[Any], Any, list[tuple[str, Any]]]]:
        """The batches of ``evaluate_correlated_many``, one per spin source
        assignment (``_spin_groups``): its outputs (the colour histories),
        per-point spin sources, Python runner, and each label's output."""

        del point_count
        for key, labels in groups.items():
            histories = tuple(
                dict.fromkeys(requests[label].color_correlation for label in labels)
            )
            runner: Any = self._runner() if self._executor != "native" else None

            def python(
                point: Any,
                scale: Any,
                spin: Any,
                runner: Any = runner,
                histories: Any = histories,
            ) -> Any:
                return runner.evaluate(
                    point, scale, correlations=histories, spin=spin, **settings
                )

            yield (
                histories,
                [spin or None for spin in sources[key]],
                python,
                [(label, requests[label].color_correlation) for label in labels],
            )

    def _spin_groups(
        self, requests: Mapping[str, CorrelatedRequest], point_count: int
    ) -> tuple[
        dict[tuple[Any, ...], list[str]],
        dict[tuple[Any, ...], tuple[dict[int, Any], ...]],
    ]:
        """The labels of ``evaluate_correlated_many``'s requests per spin
        source assignment (its key: the per-point sources) and each
        assignment's per-point sources (the request's vectors, else those
        set by ``set_spin_correlation_vectors``), the requests checked."""

        known = {item.id for item in self.available_color_correlations()}
        with self._lock:
            inherited = dict(self._spin_vectors)
        classes = self._observables.spin_classes
        allowed = tuple(sorted({leg for group in classes for leg in group}))
        groups: dict[tuple[Any, ...], list[str]] = {}
        sources: dict[tuple[Any, ...], tuple[dict[int, Any], ...]] = {}
        for label, request in requests.items():
            if not isinstance(request, CorrelatedRequest):
                raise TypeError("correlated requests require CorrelatedRequest records")
            if request.color_correlation not in known:
                raise CompatibilityError(
                    "undeclared virtual colour correlation "
                    f"{request.color_correlation!r}"
                )
            vectors = _copy_spin_vectors(
                inherited if request.spin_vectors is None else request.spin_vectors,
                classes,
                point_count=point_count,
            )
            prepared = _prepare_spin_vectors(
                vectors, allowed_legs=allowed, point_count=point_count
            )
            key = tuple(
                tuple(sorted((leg, wave) for leg, wave in point.items()))
                for point in prepared
            )
            groups.setdefault(key, []).append(label)
            sources[key] = prepared
        return groups, sources

    def evaluate_resolved(
        self,
        momenta: Momenta,
        *,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None = None,
        precision: int | None = None,
        arithmetic: str | None = None,
        on_failure: Literal["best-effort", "return", "raise"] = "best-effort",
        helicities: Sequence[str] | None = None,
        color_flows: Sequence[str] | None = None,
        reductions: Mapping[str, VirtualReduction] | None = None,
        color_resolution: str | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        **options: Any,
    ) -> ResolvedVirtualEvaluation:
        """Per Born helicity row and Born basis element (design §8.5); at
        leading colour ``helicities`` and ``color_flows`` (the tree engine's
        IDs and ordinals, as in ``evaluate``) keep the selected rows and the
        basis elements of the selected flows, each entry as without them.
        ``color_resolution`` is a loop-induced process's colour axis
        (``V2InducedObservablesRuntime``)."""

        # The entry's parameter snapshot (``_snapshot``), if passed down.
        given = options.pop("_parameters", None)
        selection, checks = v2_options(on_failure=on_failure, **options)
        with_poles = computes_poles(selection)
        split = splits_poles(selection)
        observables = self._observables
        arithmetic, carrier = self._precision(arithmetic, precision)
        points, scales = _inputs(momenta, mu_r2, self.external_count)
        # One immutable parameter snapshot for the call (the entry's, passed
        # down, else taken here): the improvement, the screen and the
        # evaluation all take it.
        parameters = self._snapshot(given)
        points, kinematics = self._improve(
            points,
            scales,
            carrier,
            kinematics_improvement,
            kinematics_improvement_binary64,
            parameters,
        )
        rows = observables.rows
        if self._member is not None:
            # The member's rows in its own catalogue order.
            rows = tuple(sorted(self._member.row(row) for row in rows))
        resolution, components = self._resolution(color_resolution)
        helicity_ids = tuple(f"h{i}" for i in range(len(rows)))
        kept = basis = None
        if helicities or color_flows:
            self._require_selection(helicities, color_flows, resolved=True)
            selected, basis = self.selection_catalogue().resolve(
                helicities, color_flows
            )
            if selected is not None:
                chosen = [k for k, row in enumerate(rows) if row in selected]
                rows = tuple(rows[k] for k in chosen)
                helicity_ids = tuple(helicity_ids[k] for k in chosen)
            # The column set reads the representative's rows (a mapped
            # process's are its own, ``_stored_rows``).
            kept = self._stored_rows(selected)
            if basis is not None:
                components = tuple(b for b in components if b in basis)
        settings = {
            "parameters": parameters,
            "precision": carrier,
            "poles": selection.value,
            "stability": checks.to_checks() if checks.enabled else None,
        }
        runner: Any = self._runner() if self._executor != "native" else None

        def python(point: Any, scale: Any, _spin: Any) -> Any:
            return runner.evaluate_resolved(
                point, scale, resolution=resolution, **settings
            ).entries

        key = self._resolved_key(resolution, kept, basis)
        shell = self._shell(
            momenta,
            points,
            scales,
            carrier,
            None if reductions is None else reductions[arithmetic],
            parameters,
            key,
        )
        entries, failures, served = self._run(
            key,
            python,
            points,
            scales,
            [None] * len(points),
            settings,
            None if reductions is None else reductions[arithmetic],
            best_effort=on_failure == "best-effort",
            kinematics=(kinematics_improvement, kinematics_improvement_binary64),
        )
        self._failed(failures, on_failure)
        born_orders = self._default_born_orders()

        def born_value(entry: Any, order: Any) -> VirtualScalar:
            value = entry.born.get(order, 0) if entry is not None else 0
            return self._scalar(value, arithmetic, False)

        born_values: list[Any] = []
        values: list[Any] = []
        diagnostics: list[VirtualLaneDiagnostic] = []
        estimates: list[Any] = []
        parts: list[VirtualPoleParts | None] = []
        for index, result in enumerate(entries):
            if result is None:
                born_values.append(None)
                values.append(None)
                estimates.append(None)
                parts.append(None)
                diagnostics.append(
                    self._diagnostic(
                        arithmetic,
                        carrier,
                        checks.enabled,
                        index,
                        failures.get(index, ["failed"]),
                        reductions,
                        served,
                        shell=shell,
                    )
                )
                continue
            born_values.append(
                tuple(
                    tuple(
                        tuple(
                            born_value(result.get((row, b)), order) for b in components
                        )
                        for row in rows
                    )
                    for order in born_orders
                )
            )
            values.append(
                tuple(
                    tuple(
                        tuple(
                            self._laurent(
                                result[(row, b)].components["virtual"][sector.order],
                                arithmetic,
                                False,
                                with_poles,
                            )
                            for b in components
                        )
                        for row in rows
                    )
                    for sector in self._sectors
                )
            )
            diagnostics.append(
                self._diagnostic(
                    arithmetic,
                    carrier,
                    checks.enabled,
                    index,
                    reductions=reductions,
                    served=served,
                    lane_rescue=getattr(result, "lane_rescue", ()),
                    added=_rescaled_added(checks),
                    shell=shell,
                )
            )
            estimates.append(
                tuple(
                    tuple(
                        self._estimate(
                            result[(row, b)], with_poles, index, checks, served
                        )
                        for b in components
                    )
                    for row in rows
                )
                if checks.enabled
                else None
            )
            if split:

                def entry(
                    origin: str, name: str, sector: Any, result: Any = result
                ) -> Any:
                    return tuple(
                        tuple(
                            self._laurent(
                                result[(row, b)].pole_origins[origin][name][sector],
                                arithmetic,
                                False,
                            )
                            for b in components
                        )
                        for row in rows
                    )

                parts.append(
                    VirtualPoleParts(
                        *(
                            {
                                name: tuple(
                                    entry(origin, name, sector.order)
                                    for sector in self._sectors
                                )
                                for name in POLE_COMPONENTS
                            }
                            for origin in POLE_ORIGINS
                        )
                    )
                )
        born_ids, ids = self._colour_ids(components)
        resolved = ResolvedVirtualEvaluation(
            born_values=tuple(born_values),
            values=tuple(values),
            born_orders=born_orders,
            sectors=self._sectors,
            diagnostics=tuple(diagnostics),
            r2=R2Selection(R2Strategy.MODEL, R2Strategy.MODEL, "model-supplied R2"),
            helicity_ids=helicity_ids,
            born_color_ids=born_ids,
            virtual_color_ids=ids,
            color_accuracy=observables.slice.request.accuracy,
            poles=selection,
            stability=tuple(estimates) if checks.enabled else None,
            pole_parts=tuple(parts) if split else None,
            contribution=self.contribution_kind,
        )
        return with_kinematics(resolved, kinematics)


class V2InducedObservablesRuntime(V2ObservablesRuntime):
    """``V2ObservablesRuntime`` over a loop-induced process
    (``loops.v2.induced_observables.InducedObservables``, m-lit LIT-OBS):
    the same calls and result types, every output a quadratic form on the
    point's one amplitude vector (no extra dressing or reduction; RULED Q9).

    Results are ``contribution="loop-induced"`` (zeroed Born fields, RULED
    Q36). The colour histories are the declared ones (the stored matrices),
    ``"born"`` the colour metric: |A|^2. ``evaluate(helicities=...)``
    selects helicity rows at full colour (RULED Q39: |A(h)|^2/avg with the
    total's average, so a complete selection sums to it; no parity or Bose
    row mapping, RULED Q37); a loop-induced process has no colour flows
    (full colour only, RULED Q8). ``evaluate_resolved`` is per helicity row
    with one colour-contracted component (``"full"``), or with
    ``color_resolution="amplitude-basis"`` per amplitude-basis anchor
    (``amplitude-<t>``: Re(conj(a_t) (G a)_t)/avg, a basis-dependent split
    summing to the row's value); a helicity selection of either call
    dresses the selected rows only (``_resolved_key``). The native executor
    runs every call, one batch (and one per rotation) per call:
    ``evaluate_correlated_many`` forms every request, whatever its spin
    sources, on the same amplitude vectors; the call's effective reduction
    backend goes to the executor (``induced_observables.InducedColumns``)."""

    contribution_kind = "loop-induced"

    def __init__(self, observables: Any, **options: Any) -> None:
        if options.get("executor", "native") != "native":
            raise ValueError("loop-induced observables run the native executor")
        super().__init__(observables, **options)

    def _default_born_orders(self) -> tuple[tuple[tuple[str, int], ...], ...]:
        return ()

    def _column_options(self, backend: str | None) -> dict[str, Any]:
        """The effective backend of the call or of its per-point fallback
        (``InducedColumns.evaluate`` passes it to the executor, which refuses
        one it does not run)."""

        return {"reduction": backend}

    def _correlated_batches(
        self,
        requests: Mapping[str, CorrelatedRequest],
        groups: Mapping[tuple[Any, ...], list[str]],
        sources: Mapping[tuple[Any, ...], tuple[dict[int, Any], ...]],
        point_count: int,
        settings: Mapping[str, Any],
    ) -> Iterator[tuple[tuple[Any, ...], list[Any], Any, list[tuple[str, Any]]]]:
        """Every request of ``evaluate_correlated_many`` on one native batch
        (and one per rotation): each (spin source assignment, colour history)
        output is a quadratic form on the points' amplitude vectors, so
        requests with different spin sources cost no extra dressing or
        reduction (RULED Q9). The outputs are keyed (assignment, history)
        (``InducedObservables.native_columns``)."""

        del settings
        assignments = tuple(groups)
        labels = [
            (label, (g, requests[label].color_correlation))
            for g, key in enumerate(assignments)
            for label in groups[key]
        ]
        spins = [
            tuple(sources[key][index] or None for key in assignments)
            for index in range(point_count)
        ]

        def python(point: Any, scale: Any, spin: Any) -> Any:
            raise AssertionError("loop-induced observables run the native executor")

        outputs = tuple(dict.fromkeys(output for _, output in labels))
        yield outputs, spins, python, labels

    def selection_catalogue(self) -> Any:
        """The helicity rows a selection names (no colour flows): a mapped
        process's own rows, in its resolved order (``evaluate_resolved``),
        which its columns read as the representative rows they relabel
        (``InducedObservables.native_columns``)."""

        from pyamplicol.loops.v2 import selection

        member = self._member
        if member is None:
            return super().selection_catalogue()
        with self._lock:
            if self._catalogue is None:
                rows = sorted(member.row(row) for row in self._observables.rows)
                self._catalogue = selection.Catalogue(tuple(rows), ())
            return self._catalogue

    def _stored_rows(self, rows: frozenset[Any] | None) -> frozenset[Any] | None:
        """A loop-induced process's columns read a mapped process's own rows
        (``InducedObservables.native_columns`` relabels them)."""

        return rows

    def _require_selection(
        self,
        helicities: Sequence[str] | None,
        color_flows: Sequence[str] | None,
        *,
        resolved: bool = False,
    ) -> None:
        del helicities, resolved
        if color_flows:
            raise CompatibilityError(
                "a loop-induced process is evaluated at full colour only and "
                "has no colour flows to select; select helicity rows "
                "(helicities=...) or resolve the amplitude-basis anchors "
                "(evaluate_resolved(color_resolution='amplitude-basis'))"
            )

    def _resolution(self, color_resolution: str | None) -> tuple[Any, tuple[Any, ...]]:
        from pyamplicol.loops.v2 import induced_observables as io

        choice = io.CONTRACTED if color_resolution is None else color_resolution
        if choice not in io.COLOUR_RESOLUTIONS:
            raise CompatibilityError(
                f"unknown loop-induced colour resolution {color_resolution!r}; "
                f"choose one of {list(io.COLOUR_RESOLUTIONS)}"
            )
        if choice == io.CONTRACTED:
            return choice, (None,)
        return choice, tuple(range(len(self._observables.slice.amplitude)))

    def _resolved_key(
        self,
        resolution: Any,
        kept: frozenset[Any] | None,
        basis: frozenset[int] | None = None,
    ) -> tuple[Any, ...]:
        """A resolved helicity selection's columns read, so dress, the
        selected rows only (the executor's row mask, as
        ``evaluate(helicities=...)`` and the native SDKs' resolved
        selection): an unselected row's lanes neither run nor fail a point."""

        if kept is None:
            return ("resolved", resolution)
        return ("resolved", (resolution, frozenset(kept)))

    def _native_columns(self, key: tuple[Any, ...]) -> Any:
        """``V2ObservablesRuntime._native_columns``; a resolved helicity
        selection's columns (``_resolved_key``) are one of the runtime's
        evaluation-time selections (``selection.SelectionCache``)."""

        kind, value = key
        if kind != "resolved" or isinstance(value, str):
            return super()._native_columns(key)
        from pyamplicol.loops.v2 import selection as lc

        options = {"member": self._member, **self._native_options}
        with self._lock:
            if self._selections is None:
                self._selections = lc.SelectionCache()
            return self._selections.get(
                key,
                lambda: self._observables.native_columns(kind, value, **options),
            )

    def _colour_ids(
        self, components: Sequence[Any]
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """No Born colour axis (RULED Q36); the contracted component
        ``"full"`` or the amplitude-basis anchors ``amplitude-<t>``."""

        from pyamplicol.loops.v2 import induced_observables as io

        if tuple(components) == (None,):
            return (), ("full",)
        return (), tuple(io.ANCHOR_ID.format(t) for t in components)
