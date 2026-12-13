# SPDX-License-Identifier: 0BSD
"""Immutable Born-loop results; no implicit order sum or finite-only coercion."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from itertools import pairwise
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, TypeAlias, cast

from pyamplicol.config import PoleSelection, R2Strategy
from pyamplicol.config.models import (
    reduction_request,
    reduction_target,
    reduction_unchecked,
)
from pyamplicol.correlators import CorrelatedValue
from pyamplicol.loops.orders import VirtualOrderSector, canonical_order
from pyamplicol.loops.strategy import R2Selection
from pyamplicol.loops.v2.poles import ORIGINS
from pyamplicol.loops.v2.stability import (
    RESCUE_ROTATION,
    Rotation,
    StabilityChecks,
    checked_floor_weight,
    default_rescue,
    relative_text,
)
from pyamplicol.loops.v2.stability import default_rotation as _default_rotation
from pyamplicol.models.base import CouplingOrders

from .result_warnings import LaneWarnings
from .result_warnings import NumericalAccuracyWarning as NumericalAccuracyWarning
from .result_warnings import ResultWarning as ResultWarning
from .results import _exact_decimal_sum

VirtualScalar: TypeAlias = float | complex | Decimal | CorrelatedValue
EPSILON_POWERS = (0, -1, -2)
# The contributions a virtual result holds: the Born-virtual interference and
# |A_loop|^2 of a loop-induced process (m-lit Q36).
CONTRIBUTIONS = ("virtual", "loop-induced")


class LaurentCoefficients(NamedTuple):
    """Physical coefficients in the declared C_epsilon convention.

    The poles are ``None`` in a finite-only evaluation (``poles="none"``),
    which never computed them. Under ``poles="uv"`` they are the bare loop's
    UV poles, under ``"ir"`` the renormalised virtual's IR poles
    (:class:`PoleSelection`); the finite part is the renormalised virtual's
    under every selection.
    """

    finite: VirtualScalar
    single_pole: VirtualScalar
    double_pole: VirtualScalar


# Axes are explicit even for unavailable lanes, which retain their None entry.
OrderCoefficients: TypeAlias = tuple[tuple[VirtualScalar, ...] | None, ...]
VirtualValues: TypeAlias = tuple[tuple[LaurentCoefficients, ...] | None, ...]
ResolvedCoefficients: TypeAlias = tuple[
    tuple[tuple[tuple[VirtualScalar, ...], ...], ...] | None, ...
]
ResolvedVirtualValues: TypeAlias = tuple[
    tuple[tuple[tuple[LaurentCoefficients, ...], ...], ...] | None, ...
]
_FrozenAxis: TypeAlias = VirtualScalar | tuple["_FrozenAxis", ...]


@dataclass(frozen=True, slots=True)
class VirtualFailureDiagnostic:
    """One failed native numerical channel with original physical identity."""

    point_id: int
    helicity: int | None
    order_index: int | None
    family_index: int | None
    stage: str
    detail: str
    external_leg: int | None = None
    color_component_index: int | None = None
    history_index: int | None = None
    direction: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "point_id",
            "helicity",
            "order_index",
            "family_index",
            "external_leg",
            "color_component_index",
            "history_index",
            "direction",
        ):
            value = getattr(self, name)
            if value is None and name != "point_id":
                continue
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.direction not in (None, 0, 1):
            raise ValueError("directed failure direction must be 0 or 1")
        if not isinstance(self.stage, str) or not self.stage:
            raise ValueError("failure stage must be a nonempty string")
        if not isinstance(self.detail, str):
            raise TypeError("failure detail must be a string")


@dataclass(frozen=True, slots=True)
class VirtualArithmeticSpec:
    """Explicit carrier; decimal precision applies only to arbitrary arithmetic,
    None there taking the default arbitrary-precision digits (500,
    ``loops.v2.reduction.default_arbitrary_digits``)."""

    arithmetic: Literal["double", "double-double", "arbitrary"]
    precision: int | None = None

    def __post_init__(self) -> None:
        if self.arithmetic not in {"double", "double-double", "arbitrary"}:
            raise ValueError("unknown virtual arithmetic")
        if self.arithmetic == "arbitrary":
            if self.precision is None:
                object.__setattr__(self, "precision", _default_digits())
            if type(self.precision) is not int or self.precision <= 0:
                raise ValueError(
                    "arbitrary arithmetic requires positive decimal precision"
                )
        elif self.precision is not None:
            raise ValueError("precision applies only to arbitrary arithmetic")


def parse_rotation(specification: str) -> Rotation:
    """One rotation check from text.

    ``"<x|y|z>:<cos>:<sin>"`` is exact (rational cos and sin with
    cos^2 + sin^2 = 1, e.g. ``"z:3/5:4/5"``); ``"<ax>,<ay>,<az>:<radians>"``
    rotates about an axis by an angle, rounded to an exact rotation
    (``Rotation.from_axis_angle``); ``"euler:<alpha>,<beta>,<gamma>"``
    (radians) is gammaloop's Euler rotation Rz(gamma) Ry(beta) Rx(alpha),
    rounded once to an exact rotation (``Rotation.from_euler``).
    """

    if not isinstance(specification, str):
        raise TypeError("a rotation specification is text")
    # The native SDKs' parser builds the rotation (``stability.
    # native_rotation``, the same exact matrix); the text below is the
    # oracle and forms every refusal.
    from pyamplicol.loops.v2.stability import native_rotation

    native = native_rotation(specification)
    if native is not None:
        return native
    parts = specification.split(":")
    if len(parts) == 3 and parts[0] in ("x", "y", "z"):
        return Rotation.about(parts[0], parts[1], parts[2])
    if len(parts) == 2 and parts[0] == "euler":
        angles = tuple(float(value) for value in parts[1].split(","))
        if len(angles) != 3:
            raise ValueError(f"rotation {specification!r} needs three Euler angles")
        return Rotation.from_euler(*angles)
    if len(parts) == 2:
        axis = tuple(float(value) for value in parts[0].split(","))
        return Rotation.from_axis_angle(axis, float(parts[1]))
    raise ValueError(
        f"rotation {specification!r} is neither '<x|y|z>:<cos>:<sin>', "
        "'<ax>,<ay>,<az>:<radians>' nor 'euler:<alpha>,<beta>,<gamma>'"
    )


@dataclass(frozen=True, slots=True)
class VirtualStabilityChecks:
    """Stability checks of one evaluation (requirements addendum C).

    ``rotations`` re-evaluates every point with its momenta rotated by each
    rotation (exact ``Rotation`` records, specification text for
    :func:`parse_rotation`, or a count of default rotations); the
    reduction-direction check reduces every loop numerator a second time in a
    reversed frame, reusing its coefficients and the cached master integrals;
    with ``rescaled`` that re-reduction runs at rescaled inputs, so the master
    integrals are evaluated again and their own rounding is measured too
    (requires ``reduction_direction``). They combine. Without a check no
    estimate is returned. Escalating the arithmetic is the caller's decision.
    ``VirtualStabilityChecks(1, True, rescaled=True)`` is the recommended
    configuration (``loops.v2.stability.RECOMMENDED_CHECKS``).

    ``floor_weight`` weighs the first-order term of a loop-induced
    estimate's rounding floor, w x 2^14 u (N S' + S N') (N the amplitude's
    size, S the size of what cancelled, per side): w = 1 is the calibrated
    coverage (every point the previous floor covered within ten times E,
    fewer than 1 in 10^4 above E), w = 0 leaves the checks and the
    second-order term (16 u)^2 S S'. None (the default) takes the process's
    default by the highest-point loop it reduces
    (``loops.v2.stability.default_floor_weight``): 2^14 floor units (w = 1)
    up to pentagons, 2^8 for hexagons, 4 for heptagons and above, a typical
    one-digit overestimate on strongly cancelling processes such as
    g g > z z g g g. It changes no value and no other estimate; each
    estimate reports the weight it used.

    ``cross_backend`` evaluates every point a
    second time on the other reduction backend (NinjaRS for a call reduced
    by TIRust, TIRust for one reduced by NinjaRS) and adds the deviation of
    its reduction lanes to the estimate (``checks`` names it
    ``cross-backend``). It is a runtime option of the call, never declared
    in an artifact; a native extension or carrier without the other backend
    refuses it typed (``ReductionUnavailable``) before any point. A point the
    other backend fails or refuses keeps the estimate of the other checks
    and names the check with the reason in ``not_run`` of its estimate (a
    refusal says nothing about the value), so it combines with at least one
    other check. It costs one more evaluation of every point.
    """

    # Normalised to exact ``Rotation`` records by ``__post_init__``.
    rotations: tuple[Rotation | str, ...] | int = ()
    reduction_direction: bool = False
    rescaled: bool = False
    cross_backend: bool = False
    floor_weight: float | None = None

    def __post_init__(self) -> None:
        if self.floor_weight is not None:
            object.__setattr__(
                self, "floor_weight", checked_floor_weight(self.floor_weight)
            )
        given = self.rotations
        if isinstance(given, bool):
            raise TypeError("rotations take a count or rotation records")
        rotations: tuple[Rotation, ...]
        if isinstance(given, int):
            if given < 0:
                raise ValueError("the rotation count is nonnegative")
            rotations = tuple(_default_rotation(k) for k in range(given))
        else:
            rotations = tuple(
                parse_rotation(item) if isinstance(item, str) else item
                for item in given
            )
        if type(self.reduction_direction) is not bool:
            raise TypeError("reduction_direction must be a boolean")
        if type(self.rescaled) is not bool:
            raise TypeError("rescaled must be a boolean")
        if type(self.cross_backend) is not bool:
            raise TypeError("cross_backend must be a boolean")
        object.__setattr__(
            self,
            "rotations",
            StabilityChecks(
                rotations,
                self.reduction_direction,
                self.rescaled,
                self.cross_backend,
            ).rotations,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.rotations) or self.reduction_direction

    def to_checks(self) -> StabilityChecks:
        return StabilityChecks(
            cast(tuple[Rotation, ...], self.rotations),
            self.reduction_direction,
            self.rescaled,
            self.cross_backend,
            self.floor_weight,
        )


def _nonnegative(value: object, name: str) -> None:
    if not isinstance(value, float) or math.isnan(value) or value < 0:
        raise ValueError(f"{name} must be a nonnegative float")


def _absolute_axis(
    value: object, name: str, with_poles: bool
) -> tuple[LaurentCoefficients, ...]:
    """Per-sector absolute Laurent floats (``VirtualStabilityEstimate``'s
    ``absolute`` and ``magnitude``): poles ``None`` exactly when absent."""

    out = []
    for sector in tuple(cast(Sequence[object], value)):
        laurent = tuple(cast(Sequence[object], sector))
        if len(laurent) != 3:
            raise ValueError(f"{name} holds Laurent triples per sector")
        _nonnegative(laurent[0], name)
        for pole in laurent[1:]:
            if not with_poles:
                if pole is not None:
                    raise ValueError(f"{name} has no pole entries without poles")
                continue
            _nonnegative(pole, name)
        out.append(LaurentCoefficients(*cast(tuple[float, float, float], laurent)))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class VirtualStabilityEstimate:
    """Estimated accuracy of one point's virtual.

    ``relative`` bounds each sector's error relative to that sector's largest
    Laurent coefficient; ``finite``, ``single_pole`` and ``double_pole``
    bound each coefficient's error relative to the coefficient itself (the
    poles are ``None`` in finite-only evaluations; ``inf`` marks an error
    estimate on an exact zero). ``checks`` names every check that ran with
    its own relative budget (``rotation-<k>``, ``reduction-direction``,
    ``reduction-rescaled``, or ``spin-transverse``: a loop-induced spin
    vector's non-transverse part, which the value does not read).

    The absolute estimate E and the scale S it is measured against (v2 loop
    runtimes fill them; ``None`` otherwise): ``absolute[s]`` holds E per
    sector and Laurent coefficient (:class:`LaurentCoefficients` of floats,
    poles ``None`` when not computed), ``magnitude[s]`` the scale S of the
    same entries (the absolute sum of the contributions before they cancel;
    for a loop-induced result the pre-cancellation scale of its amplitudes),
    and ``scale`` the largest E / S over them: the
    accuracy against the size of what cancelled (the ``"scale"`` metric of
    a :class:`VirtualRescueLevel`). In arbitrary precision every ratio here
    is formed from exponent-safe sizes and rounded last (below binary64's
    range: 0.0, above it: inf); ``absolute`` and ``magnitude`` themselves are
    binary64 floats, 0.0 where E or S lies below binary64's range (beyond
    about 300 digits). A value with ``|value| <= E`` is zero
    within the estimate (zeros are numerical, never declared by a physics
    rule). For a loop-induced result
    (``contribution="loop-induced"``) the pole estimates ``single_pole`` and
    ``double_pole`` are measured against S as well (max over sectors of E /
    S): its poles vanish, so their own size is no scale.

    ``not_run`` names each requested check that did not run at this point,
    with its reason (``cross-backend``: the other reduction backend failed
    or refused the point, ``VirtualStabilityChecks.cross_backend``); the
    estimate is then the other checks'.

    ``floor_weight`` is the weight of the loop-induced floor's first-order
    term this estimate was formed with (``VirtualStabilityChecks.
    floor_weight``; None for an estimate without that floor).
    """

    relative: float
    finite: float
    single_pole: float | None
    double_pole: float | None
    checks: tuple[tuple[str, float], ...]
    scale: float | None = None
    absolute: tuple[LaurentCoefficients, ...] | None = None
    magnitude: tuple[LaurentCoefficients, ...] | None = None
    not_run: tuple[tuple[str, str], ...] = ()
    floor_weight: float | None = None

    def __post_init__(self) -> None:
        if self.floor_weight is not None:
            object.__setattr__(
                self, "floor_weight", checked_floor_weight(self.floor_weight)
            )
        for name in ("relative", "finite", "single_pole", "double_pole", "scale"):
            value = getattr(self, name)
            if value is None and name in ("single_pole", "double_pole", "scale"):
                continue
            _nonnegative(value, name)
        if (self.single_pole is None) != (self.double_pole is None):
            raise ValueError("both pole estimates are present or absent")
        checks = tuple((str(name), float(value)) for name, value in self.checks)
        if not checks or len({name for name, _ in checks}) != len(checks):
            raise ValueError("an estimate names its distinct checks")
        object.__setattr__(self, "checks", checks)
        skipped = tuple((str(name), str(reason)) for name, reason in self.not_run)
        names = [name for name, _ in skipped]
        if len(set(names)) != len(names) or set(names) & {n for n, _ in checks}:
            raise ValueError("a check that did not run is named once, not as run")
        if any(not reason for _, reason in skipped):
            raise ValueError("a check that did not run states its reason")
        object.__setattr__(self, "not_run", skipped)
        given = [item is None for item in (self.scale, self.absolute, self.magnitude)]
        if any(given) != all(given):
            raise ValueError("scale, absolute and magnitude are given together")
        if self.absolute is not None:
            with_poles = self.single_pole is not None
            absolute = _absolute_axis(self.absolute, "absolute", with_poles)
            magnitude = _absolute_axis(self.magnitude, "magnitude", with_poles)
            if len(absolute) != len(magnitude) or not absolute:
                raise ValueError("absolute and magnitude follow the sectors")
            object.__setattr__(self, "absolute", absolute)
            object.__setattr__(self, "magnitude", magnitude)


REDUCTION_CHECKS = ("none", "reversed", "rescaled")
RESCUE_METRICS = ("relative", "finite", "scale")


BEST_EFFORT_SOURCES = (
    "stability-checks",
    "stability-and-recommended-checks",
    "recommended-checks",
    "none",
)


@dataclass(frozen=True, slots=True)
class VirtualBestEffort:
    """The best-effort value of one point (``on_failure="best-effort"``):
    every configured alternative (the call's backend with its acceptance
    checks, ``"auto"``'s per-point fallback, the rescue levels up to the
    last) refused or failed the point, and its value is the one the same
    reduction returns WITHOUT the backends' own acceptance and refusal
    checks (``reduction_unchecked=True``: TIRust's method choice and last
    resort as computed, NinjaRS with zero stability thresholds), bitwise.
    Such a lane has status ``"best-effort"``: never a success, its accuracy
    not established.

    ``refusal`` holds the reasons of the refusals the value overrides (one
    message per distinct reason class, with the count of the others).
    ``uncertainty`` is the relative accuracy estimate of the value (the
    ``"relative"`` metric of the stability estimate: each squared-order
    sector against its own magnitude, an output that vanishes against the
    largest returned output), run on the best-effort points alone, from
    ``source``: ``"stability-and-recommended-checks"``, the call's own
    checks together with the recommended checks (the guard's rotation and
    the rescaled reduction-direction check,
    ``VirtualStabilityChecks(1, True, rescaled=True)``'s kind), at least the
    larger of the two estimates (the public result still carries the
    estimate of the call's own checks); ``"stability-checks"``, the call's
    own checks when they already include the recommended ones;
    ``"recommended-checks"``, the recommended checks alone when the call
    requested none (the public result then carries no estimate, as the call
    asked). Why the recommended checks always count: one rotation alone
    under-states the error of an unchecked TIRust value of a Born-interfered
    process (u u~ > t t~ g g: 220 of 722 best-effort points within a
    one-rotation estimate; 219 of 219 within the recommended one).
    ``"none"``: no
    estimate could be formed (the re-test failed or was not a number), and
    ``uncertainty`` is None. ``backend_deviation`` and
    ``gram_conditioning`` are the backend's own lane-level measures where
    its refused lanes state one (data from the native reduction, never read
    from the reason text; not the result's accuracy): the largest deviation
    of a TIRust method-choice lane between its two frames relative to that
    lane's term scale, and TIRust's smallest conditioning estimate of a
    refused lane (the Gram, Cayley or coordinate-system measure its
    stability threshold refused; zero for an exactly singular pivot); None
    when no refused lane states one (e.g. NinjaRS's thresholds)."""

    refusal: str
    uncertainty: float | None
    source: Literal[
        "stability-checks",
        "stability-and-recommended-checks",
        "recommended-checks",
        "none",
    ]
    backend_deviation: float | None = None
    gram_conditioning: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.refusal, str) or not self.refusal:
            raise ValueError("a best-effort value states the refusal it overrides")
        if self.source not in BEST_EFFORT_SOURCES:
            raise ValueError(f"unknown best-effort uncertainty source {self.source!r}")
        if (self.uncertainty is None) != (self.source == "none"):
            raise ValueError(
                "a best-effort uncertainty is given exactly when its source is "
                "not 'none'"
            )
        for name in ("uncertainty", "backend_deviation", "gram_conditioning"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} is a relative estimate (a float)")
            if math.isnan(value) or value < 0:
                raise ValueError(f"{name} is a nonnegative number")
            object.__setattr__(self, name, float(value))


def best_effort_detail(record: VirtualBestEffort) -> str:
    """The lane detail of a best-effort value (``VirtualBestEffort``): what
    the value is and its uncertainty, or that none could be given."""

    where = {
        "stability-checks": "call's checks",
        "stability-and-recommended-checks": "call's and recommended checks",
        "recommended-checks": "recommended checks",
    }
    head = "refused; value of the unchecked reduction (best effort)"
    if record.uncertainty is None:
        tail = "no uncertainty could be estimated"
    else:
        tail = (
            f"relative uncertainty {relative_text(record.uncertainty)} "
            f"({where[record.source]})"
        )
    if record.backend_deviation is not None:
        tail += f"; backend deviation {relative_text(record.backend_deviation)}"
    if record.gram_conditioning is not None:
        tail += f"; Gram conditioning {record.gram_conditioning:.2e}"
    return f"{head}; {tail}; refusal in failures / --json"


@dataclass(frozen=True, slots=True)
class VirtualReduction:
    """The reduction backend of one evaluation: the ``requested`` one
    (``"auto"``, ``"ninjars"`` or ``"tirust"``), the ``effective`` one, and
    the ``reason`` of the choice.
    ``"auto"`` takes the per-type default (loop-induced: TIRust;
    Born-interfered: NinjaRS; TIRust on a TIR-only artifact) and falls back
    to NinjaRS for the whole call, with the reason, where TIRust cannot serve
    it; an explicitly requested backend that cannot serve it is refused
    instead. The choice is made once per call and carrier (no silent
    switch).

    ``fallback`` is the call's per-point fallback: NinjaRS
    when ``"auto"`` took TIRust and NinjaRS serves the call too, None
    otherwise (an explicit backend has none). A point TIRust refuses or
    fails is evaluated again on it, and that point's lane records a
    ``VirtualReduction`` of its own: ``effective`` the fallback, its
    ``reason`` the fallback's (with TIRust's failure), ``fallback`` None.
    ``target`` is the call's (or the rescue level's) target accuracy, the
    relative accuracy of each point's result that TIRust's acceptance
    follows (None: the default target, ``loops.v2.reduction.
    default_target``). ``unchecked`` is the call's unchecked setting
    (default False): True when the backend (and its per-point
    fallback) reduced without its own acceptance and refusal checks (TIRust:
    gates and method choice as method selection, no acceptance pass, plain
    PV at gate 0 as its last resort, so the target drives nothing; NinjaRS:
    zero stability thresholds).

    ``guard_estimate`` is set on the record of a point the per-point
    fallback served in double-double or arbitrary precision (the extended
    carriers only):
    the relative estimate (each squared-order sector against its largest
    Laurent coefficient, the metric of ``target``) of the fallback value's
    reduction-direction check (every loop numerator reduced a second time in
    the reversed frame, cached masters;
    ``VirtualStabilityChecks(reduction_direction=True)`` alone), run at the
    call's own carrier on every such point. A point whose estimate exceeds
    the guard's limit, the call's target never below 1e-5 (max(target,
    1e-5)), or is NaN is a typed failure whose reason (and this record's)
    names the fallback, TIRust's failure, the carrier, the estimate and the
    limit; a point within it keeps the fallback's value. None on every other
    record (the call's own, a point TIRust served, a point the fallback
    failed, a binary64 fallback point, which is served unguarded). The
    point's public stability estimate stays the call's checks' own.

    ``best_effort`` is set on the record of a point served by the
    best-effort evaluation (``on_failure="best-effort"``,
    :class:`VirtualBestEffort`): ``effective`` is the backend whose
    unchecked reduction gave the value, ``unchecked`` True and the lane's
    status ``"best-effort"``; None on every other record."""

    requested: Literal["auto", "ninjars", "tirust"]
    effective: Literal["ninjars", "tirust"]
    reason: str
    fallback: Literal["ninjars", "tirust"] | None = None
    target: float | None = None
    unchecked: bool = False
    guard_estimate: float | None = None
    best_effort: VirtualBestEffort | None = None

    def __post_init__(self) -> None:
        # The choices are ``config.ReductionBackend``'s (one definition, one
        # validator); "auto" is a request, never the effective backend.
        reduction_request(self.requested)
        if reduction_request(self.effective) == "auto":
            raise ValueError("the effective reduction is a backend, never 'auto'")
        if self.requested not in ("auto", self.effective):
            raise ValueError("an explicit reduction request is served as requested")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("a reduction choice states its reason")
        if self.fallback is not None:
            if reduction_request(self.fallback) in ("auto", self.effective):
                raise ValueError("a per-point fallback is the other backend")
            if self.requested != "auto":
                raise ValueError("only an 'auto' request has a per-point fallback")
        if self.target is not None:
            object.__setattr__(self, "target", reduction_target(self.target))
        reduction_unchecked(self.unchecked)
        if self.guard_estimate is not None:
            if isinstance(self.guard_estimate, bool) or not isinstance(
                self.guard_estimate, (int, float)
            ):
                raise TypeError("guard_estimate is a relative estimate (a float)")
            if self.guard_estimate < 0:
                raise ValueError("guard_estimate is nonnegative")
            if self.fallback is not None:
                raise ValueError(
                    "guard_estimate is a per-point fallback record's, not a call's"
                )
            object.__setattr__(self, "guard_estimate", float(self.guard_estimate))
        if self.best_effort is not None:
            if not isinstance(self.best_effort, VirtualBestEffort):
                raise TypeError("best_effort is a VirtualBestEffort record")
            if self.fallback is not None or not self.unchecked:
                raise ValueError(
                    "a best-effort record is a per-point record of an unchecked "
                    "reduction"
                )


def _carrier_bits(arithmetic: str, precision: int | None) -> int:
    """The precision bits a carrier delivers (``VirtualLaneDiagnostic``)."""

    if arithmetic == "double":
        return 53
    if arithmetic == "double-double":
        return 106
    return math.ceil(cast(int, precision) * math.log2(10))


def _default_digits() -> int:
    """The default arbitrary-precision digits (the native policy's one
    definition, ``loops.v2.reduction.default_arbitrary_digits``; read when a
    record is built, not at import)."""

    from pyamplicol.loops.v2.reduction import default_arbitrary_digits

    return default_arbitrary_digits()


def _default_target() -> float:
    """A level's default target: the call's default target accuracy (m-lit F3
    (a), the native policy's one definition, ``loops.v2.reduction.
    default_target``; read when a level is built, not at import)."""

    from pyamplicol.loops.v2.reduction import default_target

    return default_target()


@dataclass(frozen=True, slots=True)
class VirtualRescueLevel:
    """One level of a :class:`VirtualRescuePolicy`: a carrier, the stability
    checks every point of the level runs, and the accuracy it must reach.

    ``arithmetic`` and ``precision`` (decimal digits, arbitrary arithmetic
    only) as in :class:`VirtualArithmeticSpec`. ``rotations`` re-evaluates
    every point rotated (a count of default rotations, exact ``Rotation``
    records or rotation text, :func:`parse_rotation`, e.g. gammaloop's
    ``"euler:0.1,0.2,0.3"``); ``reduction_check`` re-reduces every loop
    numerator in the ``"reversed"`` frame (cached masters) or the
    ``"rescaled"`` one (masters evaluated again), or ``"none"``
    (:class:`VirtualStabilityChecks`). A point is accepted at the level when
    it evaluates and its estimate's ``metric`` (``"relative"``:
    ``VirtualStabilityEstimate.relative``, each sector against its largest
    Laurent coefficient; ``"finite"``: the finite part against itself;
    ``"scale"``: ``VirtualStabilityEstimate.scale``, E <= target x S against
    the scale S of what cancelled, an opt-in acceptance rule for values that
    may vanish, such as loop-induced zeros) is at most
    ``target``. A level without any check accepts no point by its
    estimate; it may only be the last level, which keeps every point it
    evaluates.

    ``reduction`` is the level's reduction backend: ``"auto"`` (the default) takes the
    call's request when the call names a backend (``evaluate(...,
    reduction=)``, else ``Runtime.load(..., reduction=)``, else the
    artifact's default), else the per-type default with its fallbacks (on
    TIRust: the per-point NinjaRS fallback at the level's carrier,
    ``VirtualReduction.fallback``); ``"ninjars"`` or ``"tirust"`` names the
    level's own backend, without a fallback (its next level is the
    fallback). Each level resolves its backend once, for its carrier,
    before any point is evaluated: an explicit backend (the level's, or the
    call's inherited by ``"auto"``) that cannot serve the level's carrier is
    refused typed (``ReductionUnavailable``), never switched; the requested
    and effective backends and the reason are in every attempt of
    :class:`VirtualRescueRecord`. TIRust's method-choice acceptance at the
    level follows the level's ``target`` (calibrated, the call's target
    accuracy's mapping).

    A level is gammaloop's ``StabilityLevelSetting`` with a backend:
    ``arithmetic`` / ``precision`` is its ``precision`` (Double, Quad =
    double-double, Arb), ``rotations`` / ``reduction_check`` how stability
    is assessed (gammaloop: the rotation of ``StabilitySettings.
    rotation_axis``), ``target`` with ``metric`` its
    ``required_precision_for_re`` / ``_im`` (one relative target here),
    and ``reduction`` the backend gammaloop has no counterpart for.
    ``floor_weight`` is the level's weight of the loop-induced floor's
    first-order term (``VirtualStabilityChecks.floor_weight``).
    """

    arithmetic: Literal["double", "double-double", "arbitrary"]
    precision: int | None = None
    rotations: tuple[Rotation | str, ...] | int = (RESCUE_ROTATION,)
    reduction_check: Literal["none", "reversed", "rescaled"] = "rescaled"
    target: float = field(default_factory=_default_target)
    metric: Literal["relative", "finite", "scale"] = "relative"
    reduction: Literal["auto", "ninjars", "tirust"] = "auto"
    floor_weight: float | None = None

    def __post_init__(self) -> None:
        if self.floor_weight is not None:
            object.__setattr__(
                self, "floor_weight", checked_floor_weight(self.floor_weight)
            )
        spec = VirtualArithmeticSpec(self.arithmetic, self.precision)
        # Arbitrary precision without digits: the default (500).
        object.__setattr__(self, "precision", spec.precision)
        # The one validator of every reduction request (lit-api).
        object.__setattr__(self, "reduction", reduction_request(self.reduction))
        if self.reduction_check not in REDUCTION_CHECKS:
            raise ValueError(f"reduction_check must be one of {REDUCTION_CHECKS}")
        if self.metric not in RESCUE_METRICS:
            raise ValueError(f"metric must be one of {RESCUE_METRICS}")
        target = self.target
        if isinstance(target, bool) or not isinstance(target, (int, float)):
            raise TypeError("a rescue target is a number")
        if not math.isfinite(target) or target <= 0:
            raise ValueError("a rescue target is finite and positive")
        checks = VirtualStabilityChecks(
            self.rotations,
            self.reduction_check != "none",
            rescaled=self.reduction_check == "rescaled",
            floor_weight=self.floor_weight,
        )
        object.__setattr__(self, "rotations", checks.rotations)
        object.__setattr__(self, "target", float(target))

    @property
    def checks(self) -> VirtualStabilityChecks:
        """The stability checks of the level's evaluation."""

        return VirtualStabilityChecks(
            self.rotations,
            self.reduction_check != "none",
            rescaled=self.reduction_check == "rescaled",
            floor_weight=self.floor_weight,
        )

    @property
    def precision_bits(self) -> int:
        return _carrier_bits(self.arithmetic, self.precision)

    def backend_request(self, call: str) -> str:
        """The level's reduction request in a call that requests ``call``
        (``reduction``: its own, or with ``"auto"`` the call's)."""

        return reduction_request(call) if self.reduction == "auto" else self.reduction


def _default_levels() -> tuple[VirtualRescueLevel, ...]:
    return tuple(
        VirtualRescueLevel(cast(Any, arithmetic), digits)
        for arithmetic, digits in default_rescue()
    )


@dataclass(frozen=True, slots=True)
class VirtualRescuePolicy:
    """The built-in stability rescue of a virtual ``evaluate`` (Python API
    only; off unless passed): an ordered stack of :class:`VirtualRescueLevel`
    in non-decreasing precision bits, modelled on gammaloop's stability
    levels (``runtime.stability.levels``), each naming how stability is
    assessed, its working precision and its reduction backend: two levels at
    the same precision differ in their backend (a same-precision level on the
    other backend), and a
    repeated (precision bits, reduction) pair is refused.

    Level 0 evaluates the whole batch. A point that fails (also in one of its
    rotated evaluations) or misses the level's target is evaluated again at
    the next level from its original exact inputs (no value is promoted,
    except the refused lanes' binary64 coefficients, lifted exactly into the
    lane rescue's higher-carrier reduction inside a level); an
    accepted point is never evaluated again. At the last level a point that
    evaluates keeps its value, with the target marked as not met; a point
    that fails at every level is a failed lane (raised under
    ``on_failure="raise"``). ``VirtualEvaluation.rescue`` records per point
    the level reached and every attempt.

    The default ``VirtualRescuePolicy()`` runs binary64, then double-double,
    then arbitrary precision at 57 digits and at the default
    arbitrary-precision digits (500, ``loops.v2.reduction.
    default_arbitrary_digits``), each with the default target accuracy
    (1e-5, ``loops.v2.reduction.default_target``) on the relative estimate,
    one rotation ``"euler:0.1,0.2,0.3"`` and the rescaled reduction
    check (``loops.v2.stability.default_rescue``), every level ``"auto"``.
    For a loop-induced call whose ``"auto"`` takes TIRust with the NinjaRS
    fallback (``loops.v2.rescue.default_stack``) it is the loop-induced
    default stack: TIRust binary64 at the target, then NinjaRS binary64, then
    the double-double, 57- and 500-digit levels (``"auto"``: TIRust with the
    per-point NinjaRS fallback at their carrier). A call naming a backend
    runs the default ladder on that backend at every level.
    """

    levels: tuple[VirtualRescueLevel, ...] = field(default_factory=_default_levels)

    def __post_init__(self) -> None:
        if isinstance(self.levels, VirtualRescueLevel):
            raise TypeError("levels is a sequence of VirtualRescueLevel records")
        levels = tuple(self.levels)
        if not levels:
            raise ValueError("a rescue policy has at least one level")
        if any(not isinstance(level, VirtualRescueLevel) for level in levels):
            raise TypeError("rescue levels are VirtualRescueLevel records")
        bits = [level.precision_bits for level in levels]
        if any(later < earlier for earlier, later in pairwise(bits)):
            raise ValueError(
                f"rescue levels need non-decreasing precision bits (got {bits})"
            )
        pairs = [(level.precision_bits, level.reduction) for level in levels]
        if len(set(pairs)) != len(pairs):
            raise ValueError(
                "two rescue levels at the same precision differ in their reduction "
                f"backend: repeated (precision bits, reduction) pair in {pairs}"
            )
        if any(not level.checks.enabled for level in levels[:-1]):
            raise ValueError(
                "only the last rescue level may run without a stability check"
            )
        object.__setattr__(self, "levels", levels)

    def without_floor_weight(self) -> VirtualRescuePolicy:
        """This policy with no level naming a floor weight: what it is
        apart from its weights (``rescue.default_stack`` chooses the ladder
        on it)."""

        return VirtualRescuePolicy(
            tuple(replace(level, floor_weight=None) for level in self.levels)
        )

    def with_floor_weight(self, weight: float | None) -> VirtualRescuePolicy:
        """This policy with the floor weight ``weight`` on every level that
        sets none (``VirtualRescueLevel.floor_weight``; None: unchanged)."""

        if weight is None:
            return self
        return VirtualRescuePolicy(
            tuple(
                level
                if level.floor_weight is not None
                else replace(level, floor_weight=weight)
                for level in self.levels
            )
        )


@dataclass(frozen=True, slots=True)
class VirtualKinematics:
    """The kinematics improvement of one point in one carrier
    (``pyamplicol.kinematics``): the requested setting
    (``"z-shift"``, ``"rescaling"``, ``"projection"`` or ``"off"``), what
    became of the point (``status``: ``"improved"`` by the variant
    ``produced``; ``"exact"``, already exactly physical and passed
    unchanged; ``"not-improved"``, evaluated as given; ``"off"``), every step
    of the chain with its code (``attempts``: MadLoop's codes, ``1`` the
    input test IS_PHYSICAL, 100-999 ORIG, 1000-9999 PSMC, 999 IS_CLOSE;
    10001 the projection's singular system), the produced point's exactness
    record (its largest shell and conservation defects relative to the
    point's scale, against the carrier's rounding bounds), the projection's
    steps, PSMC's scale factor, the largest move, and the typed warning:
    ``"kinematics-not-improved"`` (evaluated as given) or
    ``"kinematics-inexact"`` (the produced point misses exactness; it is
    used). The warnings are records, not failures: the value is returned as
    computed and they trigger no rescue escalation."""

    requested: str
    status: Literal["improved", "exact", "not-improved", "off"]
    produced: str | None = None
    fallback: bool = True
    attempts: tuple[tuple[str, int], ...] = ()
    shell: float | None = None
    conservation: float | None = None
    shell_bound: float | None = None
    conservation_bound: float | None = None
    exact: bool | None = None
    iterations: int | None = None
    scale: float | None = None
    moved: float = 0.0
    warning: str | None = None
    warning_text: str | None = None

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> VirtualKinematics:
        """From the native record (``kinematics_improvement::Record::to_json``)."""

        exactness = record.get("exactness") or {}
        return cls(
            requested=record["requested"],
            status=record["status"],
            produced=record.get("produced"),
            fallback=bool(record.get("fallback", True)),
            attempts=tuple(
                (attempt["step"], int(attempt["code"]))
                for attempt in record.get("attempts", ())
            ),
            shell=exactness.get("shell"),
            conservation=exactness.get("conservation"),
            shell_bound=exactness.get("shell_bound"),
            conservation_bound=exactness.get("conservation_bound"),
            exact=exactness.get("exact"),
            iterations=record.get("iterations"),
            scale=record.get("scale"),
            moved=float(record.get("moved", 0.0)),
            warning=record.get("warning"),
            warning_text=record.get("warning_text"),
        )


@dataclass(frozen=True, slots=True)
class VirtualRescueAttempt:
    """One level's evaluation of one point: its carrier, the value of the
    level's metric (``None`` when the point failed or the level runs no
    check) or the failure, and the level's reduction backend (requested,
    effective and the reason, ``VirtualRescueLevel.reduction``; ``None``
    from a runtime that records none)."""

    arithmetic: Literal["double", "double-double", "arbitrary"]
    precision_bits: int
    estimate: float | None
    failure: str | None = None
    reduction: VirtualReduction | None = None
    # The level's kinematics improvement of the point (m-lit lit-psimprove;
    # every level improves the original exact inputs in its own carrier).
    kinematics: VirtualKinematics | None = None

    def __post_init__(self) -> None:
        if self.reduction is not None and not isinstance(
            self.reduction, VirtualReduction
        ):
            raise TypeError("an attempt's reduction is a VirtualReduction record")
        if self.failure is not None:
            if not isinstance(self.failure, str) or self.estimate is not None:
                raise ValueError("a failed attempt names its failure, no estimate")
        elif self.estimate is not None and (
            not isinstance(self.estimate, float)
            or math.isnan(self.estimate)
            or self.estimate < 0
        ):
            raise ValueError("an attempt's estimate is a nonnegative float")


@dataclass(frozen=True, slots=True)
class VirtualRescueRecord:
    """The rescue of one point: the level whose evaluation it returns (its
    carrier and target), whether that evaluation's estimate met the target,
    and every attempt from level 0 on. ``met`` is the estimate's verdict
    (the stability estimate's calibrated miss rates apply), not a
    certificate."""

    level: int
    arithmetic: Literal["double", "double-double", "arbitrary"]
    precision_bits: int
    target: float
    met: bool
    attempts: tuple[VirtualRescueAttempt, ...]

    def __post_init__(self) -> None:
        attempts = tuple(self.attempts)
        if type(self.level) is not int or self.level < 0:
            raise ValueError("a rescue level is a nonnegative integer")
        if len(attempts) != self.level + 1 or any(
            not isinstance(item, VirtualRescueAttempt) for item in attempts
        ):
            raise ValueError("a rescue record holds one attempt per level reached")
        last = attempts[-1]
        if (last.arithmetic, last.precision_bits) != (
            self.arithmetic,
            self.precision_bits,
        ):
            raise ValueError("a rescue record's carrier is its last attempt's")
        if type(self.met) is not bool:
            raise TypeError("met must be a boolean")
        if self.met and (last.estimate is None or last.estimate > self.target):
            raise ValueError("a met target needs an estimate within it")
        object.__setattr__(self, "attempts", attempts)

    @property
    def failed(self) -> bool:
        """Whether the point failed at every level."""

        return self.attempts[-1].failure is not None

    @property
    def reduction(self) -> VirtualReduction | None:
        """The reduction backend of the level whose evaluation the point
        returns (its last attempt's; every level's is in ``attempts``)."""

        return self.attempts[-1].reduction

    @property
    def best_effort(self) -> bool:
        """Whether the point returns a best-effort value (every level
        refused it; its last attempt's reduction record says so)."""

        reduction = self.attempts[-1].reduction
        return reduction is not None and reduction.best_effort is not None


@dataclass(frozen=True, slots=True)
class VirtualColorContraction:
    """Selected bare-loop dual-weight operation in one arithmetic attempt.

    Born-square and counterterm contractions remain direct. A failed attempt
    need not reach the selected stage; this is not an execution-time counter.
    """

    requested: Literal["auto", "direct", "symmetric-group-fft"]
    algorithm: Literal["direct", "symmetric-group-fft"]
    reason: str
    regular_kernels: int = 0
    direct_residual_entries: int = 0

    def __post_init__(self) -> None:
        if self.requested not in {"auto", "direct", "symmetric-group-fft"}:
            raise ValueError("unknown requested colour contraction")
        if self.algorithm not in {"direct", "symmetric-group-fft"}:
            raise ValueError("unknown effective colour contraction")
        if any(
            type(n) is not int or n < 0
            for n in (self.regular_kernels, self.direct_residual_entries)
        ):
            raise ValueError("colour operation counts must be nonnegative integers")
        if self.algorithm == "symmetric-group-fft" and self.regular_kernels == 0:
            raise ValueError("FFT colour operation requires actual regular kernels")


@dataclass(frozen=True, slots=True)
class VirtualVerificationAttempt:
    arithmetic: VirtualArithmeticSpec
    precision_bits: int
    numerical_success: bool
    compared_precision_bits: int | None = None
    agreement: bool | None = None
    conversion_agreement: bool | None = None
    failures: tuple[VirtualFailureDiagnostic, ...] = ()
    color_contraction: VirtualColorContraction | None = None


@dataclass(frozen=True, slots=True)
class VirtualVerificationDiagnostic:
    """Empirical numerical agreement, not independent physics certification."""

    point_id: int
    status: Literal["success", "rescued", "failed", "accuracy-not-established"]
    accuracy_established: bool
    agreeing_bits: tuple[int, int] | None
    attempts: tuple[VirtualVerificationAttempt, ...]
    detail: str


def rescue_text(rescue: VirtualLaneRescue, added: bool) -> str:
    """A lane diagnostic's text of its lane rescue (the "detail" column):
    "lane rescue: N lanes in <carrier>, ..." (and the moments); when the
    rescaled reduction-direction check was ADDED to the call's checks
    (``added``: ``reduction.rescued_checks`` of them is not None) also that
    the point's estimate includes it, the reason it may list a check the
    call did not ask for (review B2, m-a)."""

    def count(n: int, noun: str) -> str:
        return f"{n} {noun}" if n == 1 else f"{n} {noun}s"

    parts = [f"{count(n, 'lane')} in {c}" for c, n in rescue.lanes]
    parts += [f"{count(n, 'term-scale moment')} in {c}" for c, n in rescue.moments]
    return (
        "lane rescue: "
        + ", ".join(parts)
        + (
            " (its estimate includes the rescaled reduction-direction check)"
            if added
            else ""
        )
    )


# The prefix of the precision of a lane the reduction backend rescued within
# its own reduction (NinjaRS's cancellation rescue) in the merged per-carrier
# counts of a point (``plan_export.point_rescued``), and the key of the
# largest relative error estimate of those re-reductions (merged by maximum,
# ``plan_export.merged_rescue``); ``VirtualReductionRescue.of`` reads both,
# ``VirtualLaneRescue.of`` neither.
LOCAL = "reduction:"
LOCAL_ESTIMATE = "reduction-estimate"
# The prefix of the reason a point's lane was served without accuracy
# evidence (``PointResult::uncertified``: a lane below the resolution of its
# own terms, a lane outside NinjaRS's rescue domain without refined
# kinematics) in the same merged counts: the point's accuracy is not
# established (``uncertified_reasons``); neither rescue record reads it.
UNCERTIFIED = "uncertified:"


def uncertified_detail(reasons: Sequence[str]) -> str:
    """The detail clause of a point served with lanes without accuracy
    evidence (``uncertified_reasons``); empty without one. Every route that
    builds a lane diagnostic from the native records appends it."""

    return "; accuracy not established: " + "; ".join(reasons) if reasons else ""


def uncertified_reasons(counts: Iterable[tuple[str, object]] | None) -> tuple[str, ...]:
    """The reasons, sorted, why lanes of a point were served without
    accuracy evidence (its merged counts, ``plan_export.point_rescued``)."""

    return tuple(
        sorted(
            str(key)[len(UNCERTIFIED) :]
            for key, _count in counts or ()
            if str(key).startswith(UNCERTIFIED)
        )
    )


# The prefix of a term-scale moment's carrier in the merged per-carrier
# counts of a point (``plan_export.point_rescued``; ``VirtualLaneRescue.of``).
MOMENTS = "moments:"


@dataclass(frozen=True, slots=True)
class VirtualLaneRescue:
    """The lane rescue of one point (docs/user/one-loop-stability.md,
    "Lane rescue"): reduction lanes (one family's
    integrals in one Laurent column) that the backend refused in the
    evaluation's carrier and whose REDUCTION alone was redone in a higher
    carrier, from the same coefficients lifted exactly, the result rounded
    back into the evaluation's sum. ``lanes`` gives per carrier
    (``"double-double"``, ``"arbitrary"``) the lanes it served, counted
    over the point's evaluations (the reference and its rotated
    evaluations). ``moments`` gives the same for the term scale's moments
    of a loop-induced checked call (the unit-numerator reductions behind its
    estimate's scale, counted apart from the lanes; review m3). The point's
    stability estimate covers the mixed total: a rescued lane is not
    certified by itself."""

    lanes: tuple[tuple[str, int], ...]
    moments: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        def counts(value: object, name: str) -> tuple[tuple[str, int], ...]:
            found = tuple(
                (str(carrier), int(count))
                for carrier, count in cast(Iterable[tuple[str, int]], value)
            )
            if any(
                carrier not in {"double-double", "arbitrary"} or count < 1
                for carrier, count in found
            ):
                raise ValueError(
                    f"a lane rescue's {name} name double-double or arbitrary with "
                    "at least one each"
                )
            return found

        lanes = counts(self.lanes, "lanes")
        moments = counts(self.moments, "moments")
        if not lanes and not moments:
            raise ValueError("a lane rescue serves at least one lane or moment")
        object.__setattr__(self, "lanes", lanes)
        object.__setattr__(self, "moments", moments)

    @classmethod
    def of(cls, counts: Iterable[tuple[str, int]]) -> VirtualLaneRescue:
        """The record of a point's merged per-carrier counts
        (``plan_export.point_rescued``: a moment's carrier prefixed
        ``"moments:"``)."""

        kept = [(c, n) for c, n in counts if not _reduction_entry(c)]
        lanes = [(c, n) for c, n in kept if not c.startswith(MOMENTS)]
        moments = [(c[len(MOMENTS) :], n) for c, n in kept if c.startswith(MOMENTS)]
        return cls(tuple(lanes), tuple(moments))

    @property
    def count(self) -> int:
        """The rescued lanes over every carrier (moments not counted)."""

        return sum(count for _carrier, count in self.lanes)

    @property
    def carrier(self) -> str:
        """The highest carrier that served a lane or a moment."""

        return (
            "arbitrary"
            if any(c == "arbitrary" for c, _ in (*self.lanes, *self.moments))
            else ("double-double")
        )


def _reduction_entry(key: str) -> bool:
    """Whether a merged count's key is the reduction's own rescue's
    (``LOCAL``, ``LOCAL_ESTIMATE``), not pyAmpliCol's lane rescue's."""

    return key.startswith((LOCAL, UNCERTIFIED)) or key == LOCAL_ESTIMATE


def served_by_lane_rescue(counts: Iterable[tuple[str, object]] | None) -> bool:
    """Whether a point's merged counts (``plan_export.point_rescued``)
    include a lane or moment pyAmpliCol's lane rescue served (the reduction
    backend's own rescue does not count: its lanes were never refused)."""

    return any(not _reduction_entry(str(key)) for key, _count in counts or ())


@dataclass(frozen=True, slots=True)
class VirtualReductionRescue:
    """The reduction backend's own rescue of one point (docs/development/
    one-loop-internals.md, "NinjaRS's cancellation rescue"): reduction lanes whose
    binary64 reduction cancelled beyond the call's lane target and that
    NinjaRS re-reduced in a higher precision within its own reduction, in
    the checked mode, and served. ``lanes`` gives per precision
    (``"double-double"``) the lanes it served, counted over the point's
    evaluations (the reference and its rotated evaluations); ``estimate`` the
    largest relative error estimate of those re-reductions (NinjaRS's own,
    each at most the lane target), None when not recorded. These lanes were
    never refused: pyAmpliCol's lane rescue (``VirtualLaneRescue``) is
    another record."""

    lanes: tuple[tuple[str, int], ...]
    estimate: float | None = None

    def __post_init__(self) -> None:
        found = tuple(
            (str(precision), int(count))
            for precision, count in cast(Iterable[tuple[str, int]], self.lanes)
        )
        if not found or any(
            precision not in {"double-double", "arbitrary"} or count < 1
            for precision, count in found
        ):
            raise ValueError(
                "a reduction rescue names double-double or arbitrary with at "
                "least one lane each"
            )
        object.__setattr__(self, "lanes", found)
        if self.estimate is not None:
            _nonnegative(self.estimate, "estimate")

    @classmethod
    def of(
        cls, counts: Iterable[tuple[str, object]] | None
    ) -> VirtualReductionRescue | None:
        """The record of a point's merged counts (``LOCAL`` entries and
        the ``LOCAL_ESTIMATE``), None without a lane."""

        entries = tuple(counts or ())
        lanes = tuple(
            (str(key)[len(LOCAL) :], int(cast(int, count)))
            for key, count in entries
            if str(key).startswith(LOCAL)
        )
        if not lanes:
            return None
        estimates = [
            float(cast(float, count)) for key, count in entries if key == LOCAL_ESTIMATE
        ]
        return cls(lanes, max(estimates) if estimates else None)

    @property
    def count(self) -> int:
        """The re-reduced lanes over every precision."""

        return sum(count for _precision, count in self.lanes)

    @property
    def precision(self) -> str:
        """The highest precision of a re-reduction."""

        return (
            "arbitrary"
            if any(p == "arbitrary" for p, _ in self.lanes)
            else "double-double"
        )


def reduction_rescue_text(rescue: VirtualReductionRescue) -> str:
    """A lane diagnostic's text of the reduction's own rescue (the
    "detail" column): "reduction's own rescue: N lanes in <precision>"."""

    parts = [
        f"{count} lane{'' if count == 1 else 's'} in {precision}"
        for precision, count in rescue.lanes
    ]
    return "reduction's own rescue: " + ", ".join(parts)


@dataclass(frozen=True, slots=True)
class VirtualLaneDiagnostic:
    """Accuracy is explicit; a finite output is not an accuracy certificate.

    ``"best-effort"`` (``on_failure="best-effort"``) is a lane every
    configured alternative refused or failed whose value is the unchecked
    reduction's: it carries that value (``has_value``) but is never
    ``valid``; its ``reduction.best_effort`` record
    (:class:`VirtualBestEffort`) holds the overridden refusal and the
    uncertainty, and ``failures`` the refusals."""

    status: Literal[
        "success",
        "rescued",
        "best-effort",
        "unsupported",
        "failed",
        "accuracy-not-established",
    ]
    arithmetic: Literal["double", "double-double", "arbitrary"]
    precision_bits: int
    accuracy_established: bool
    detail: str = ""
    verification: VirtualVerificationDiagnostic | None = None
    failures: tuple[VirtualFailureDiagnostic, ...] = ()
    # The initial attempt; rescued evaluations retain their actual later
    # operations in verification.attempts.
    primary_color_contraction: VirtualColorContraction | None = None
    # The reduction backend of the evaluation (m-lit Q17 / Q18).
    reduction: VirtualReduction | None = None
    # A loop-induced point's amplitude-level finiteness ratio (m-lit PLAN
    # §2.a.7, L3): the largest ||a_{-k}||_G over loop orders, helicity rows
    # and pole coefficients against the row's pre-cancellation term scale,
    # of the order of the carrier's unit roundoff for a complete amplitude.
    # Present exactly when the call computes the poles and requests stability
    # checks; None otherwise (also with poles="none") and for Born-interfered
    # results. Its scale is the point's term floor, which needs every
    # family's tensor moments at the point (one unit-numerator reduction per
    # family monomial and point on NinjaRS); the checks form it anyway, a call
    # without them pays nothing for it.
    finiteness: float | None = None
    # The kinematics improvement of the point in this carrier (m-lit
    # lit-psimprove; ``VirtualKinematics``): absent for a binary64
    # evaluation without the binary64 switch (no improvement, values bitwise
    # as before), else the record (``"off"`` under the setting "off").
    kinematics: VirtualKinematics | None = None
    # The lane rescue of the point (``VirtualLaneRescue``): the reduction
    # lanes the backend refused in this carrier and a higher carrier served;
    # None when no lane was rescued.
    lane_rescue: VirtualLaneRescue | None = None
    # The reduction backend's own rescue of the point
    # (``VirtualReductionRescue``: NinjaRS's cancellation rescue in the
    # checked mode); None when it re-reduced no lane.
    reduction_rescue: VirtualReductionRescue | None = None
    # Why lanes of the point were served without accuracy evidence
    # (``uncertified_reasons``: a lane below the resolution of its own terms,
    # no symmetry proof; a lane outside NinjaRS's rescue domain without
    # refined kinematics): the value is returned, its accuracy is not
    # established (``accuracy_established`` False, the reasons in ``detail``)
    # whatever the point's stability estimate says. Empty otherwise.
    uncertified: tuple[str, ...] = ()
    # The shell-consistency screen's measure of the point (``pyamplicol.
    # kinematics``, "the shell screen"; checked mode only): per external leg,
    # in the caller's leg order, the relative shell defect of the evaluated
    # momenta (after the kinematics improvement) against the squared mass
    # the call's executor binds, |p^2 - m^2| / m^2 (massless |p^2| /
    # (E^2 + |p|^2)); a leg beyond the screen's allowance marks the point
    # (its value served, an ``uncertified`` reason; never a failure). None
    # in the unchecked mode and from a runtime that records none.
    mass_shell: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.status not in {
            "success",
            "rescued",
            "best-effort",
            "unsupported",
            "failed",
            "accuracy-not-established",
        }:
            raise ValueError("unknown virtual lane status")
        if self.arithmetic not in {"double", "double-double", "arbitrary"}:
            raise ValueError("unknown virtual arithmetic")
        if (
            isinstance(self.precision_bits, bool)
            or not isinstance(self.precision_bits, int)
            or self.precision_bits < 2
        ):
            raise ValueError("precision_bits must be an integer of at least two")
        if not isinstance(self.accuracy_established, bool):
            raise TypeError("accuracy_established must be a boolean")
        fixed_bits = {"double": 53, "double-double": 106}.get(self.arithmetic)
        if fixed_bits is not None and self.precision_bits != fixed_bits:
            raise ValueError(f"{self.arithmetic} delivers {fixed_bits} precision bits")
        if not self.valid and self.accuracy_established:
            raise ValueError("a failed or unsupported lane cannot establish accuracy")
        failures = tuple(self.failures)
        if any(not isinstance(item, VirtualFailureDiagnostic) for item in failures):
            raise TypeError("lane failures require VirtualFailureDiagnostic records")
        if self.valid and failures:
            raise ValueError("valid lanes cannot retain unrecovered failures")
        object.__setattr__(self, "failures", failures)
        if self.reduction is not None and not isinstance(
            self.reduction, VirtualReduction
        ):
            raise TypeError("a lane's reduction is a VirtualReduction record")
        if (self.status == "best-effort") != (self.best_effort is not None):
            raise ValueError(
                "a best-effort lane carries its reduction's best-effort record, "
                "and only such a lane"
            )
        if self.finiteness is not None:
            _nonnegative(self.finiteness, "finiteness")
            if not self.has_value:
                raise ValueError("failed lanes carry no finiteness ratio")
        if self.reduction_rescue is not None and not isinstance(
            self.reduction_rescue, VirtualReductionRescue
        ):
            raise TypeError(
                "a lane's reduction rescue is a VirtualReductionRescue record"
            )
        object.__setattr__(self, "uncertified", tuple(str(r) for r in self.uncertified))
        if self.mass_shell is not None:
            shell = tuple(float(value) for value in self.mass_shell)
            if any(value < 0.0 for value in shell):
                raise ValueError("mass-shell defects are nonnegative")
            object.__setattr__(self, "mass_shell", shell)
        if self.uncertified and self.accuracy_established:
            raise ValueError(
                "a lane served without accuracy evidence cannot establish accuracy"
            )

    @property
    def valid(self) -> bool:
        return self.status in {"success", "rescued"}

    @property
    def has_value(self) -> bool:
        """Whether the lane carries a value: a valid lane, or a best-effort
        one (never valid)."""

        return self.valid or self.status == "best-effort"

    @property
    def best_effort(self) -> VirtualBestEffort | None:
        """The best-effort record of a ``"best-effort"`` lane (its
        reduction's), else None."""

        return None if self.reduction is None else self.reduction.best_effort


def _scalar(value: object, correlated: bool, arithmetic: str) -> VirtualScalar:
    if type(value) is float and arithmetic == "double":
        # The common binary64 coefficient (``float(value)`` is ``value``).
        if not math.isfinite(value):
            raise ValueError("failed lanes must omit values, not return nonfinite data")
        return value
    if isinstance(value, bool):
        raise TypeError("virtual values must be numerical coefficients")
    if arithmetic != "double" and not isinstance(value, (Decimal, CorrelatedValue)):
        raise TypeError(
            "high-precision results require precision-preserving containers"
        )
    if isinstance(value, Decimal):
        finite = value.is_finite()
    elif isinstance(value, CorrelatedValue):
        if not correlated:
            raise TypeError("ordinary interference must be real")
        if not isinstance(value.real, Decimal) or not isinstance(value.imag, Decimal):
            raise TypeError("complex high-precision values require Decimal components")
        finite = value.real.is_finite() and value.imag.is_finite()
    elif isinstance(value, complex):
        if not correlated:
            raise TypeError("ordinary interference must be real")
        finite = math.isfinite(value.real) and math.isfinite(value.imag)
    elif isinstance(value, (float, int)):
        value = float(value)
        finite = math.isfinite(value)
    else:
        raise TypeError("unsupported virtual coefficient container")
    if not finite:
        raise ValueError("failed lanes must omit values, not return nonfinite data")
    return value


def pole_selection(value: object) -> PoleSelection:
    """The :class:`PoleSelection` of a public ``poles`` argument (the enum or
    its value text: ``"all"``, ``"none"``, ``"uv"`` or ``"ir"``)."""

    if isinstance(value, PoleSelection):
        return value
    choices = ", ".join(repr(item.value) for item in PoleSelection)
    if not isinstance(value, str):
        raise TypeError(f"poles takes a PoleSelection ({choices}); got {value!r}")
    try:
        return PoleSelection(value)
    except ValueError:
        message = f"unknown pole selection {value!r}; one of {choices}"
        raise ValueError(message) from None


def computes_poles(selection: PoleSelection) -> bool:
    """Whether an evaluation under ``selection`` returns pole coefficients."""

    return selection is not PoleSelection.NONE


def splits_poles(selection: PoleSelection) -> bool:
    """Whether an evaluation under ``selection`` splits every pole by origin
    (``"uv"`` and ``"ir"``; :class:`VirtualPoleParts`)."""

    return selection in (PoleSelection.UV, PoleSelection.IR)


# The origins of a split pole and the components whose parts a split
# evaluation reports (:class:`VirtualPoleParts`).
POLE_ORIGINS = ORIGINS
POLE_COMPONENTS = ("virtual", "bare", "uv", "r2", "uv_local", "uv_external_fields")


@dataclass(frozen=True, slots=True)
class VirtualPoleParts:
    """The ultraviolet and infrared parts of one point's poles by component
    (evaluations with ``poles="uv"`` or ``"ir"``; design §12.4).

    ``uv[component]`` and ``ir[component]`` hold the component's
    :class:`LaurentCoefficients` on the evaluation's axes (per virtual
    sector; for resolved output per sector, helicity and virtual colour
    component): its finite part (the same under every pole selection) and
    that origin's single and double poles. Every pole is split as P/eps =
    P_UV/eps_UV + P_IR/eps_IR, so the two origins of each component add up
    to its poles under ``poles="all"`` (to rounding); the double pole is
    infrared. Both origins cost the same, so both are returned whichever of
    ``"uv"`` and ``"ir"`` was selected. The values of ``poles="uv"`` are
    ``uv["bare"]``'s poles (the unrenormalised amplitude), those of
    ``"ir"`` are ``ir["virtual"]``'s; the counterterms' UV poles are
    ``uv["uv"]`` (``uv_local`` plus ``uv_external_fields``) and ``uv["r2"]``.
    Components:

    * ``virtual``: the renormalised virtual, ``bare + uv + r2``. Its
      ultraviolet part is the bare loop's UV poles plus the counterterms'
      (zero up to rounding where renormalisation is complete); its infrared
      poles are those of ``poles="all"``, Catani's operator.
    * ``bare``: the bare loop. Its ultraviolet part is each reduction lane's
      UV residue (scaleless integrals included, B0(0;0,0) = 1/eps_UV -
      1/eps_IR), the infrared part the rest.
    * ``r2``: the rational terms (ultraviolet by origin; finite in
      ``loop_sm``).
    * ``uv_local``: the model's ultraviolet counterterms of couplings and
      masses (ultraviolet by origin).
    * ``uv_external_fields``: the on-shell external-field factors. A model
      writes them with one eps (a massless leg's Z_UV (1/eps_UV - 1/eps_IR)
      vanishes, a massive quark's mixes 1/eps_UV and 2/eps_IR) and does not
      state the origin, so their ultraviolet part is fixed by the
      ultraviolet finiteness of the renormalised virtual, ``-(bare +
      uv_local + r2)``: the bare-plus-counterterm UV cancellation holds by
      construction, and the field UV part is what to compare with a
      textbook field renormalisation (design §12.4).
    * A model that does state the origin, with pole regulators (MadLoop's
      electroweak UFOs: ``epsUV`` and ``epsIR`` at UFO/SLHA TECHNICAL 1 and
      2): the UV parts of ``r2``, ``uv_local`` and ``uv_external_fields``
      are their values with the IR regulator at 0 (MadLoop's ``epsIR = 0``
      reading) and their IR parts the rest, so the bare-plus-counterterm UV
      cancellation is a check, not a construction.
    * ``uv``: ``uv_local + uv_external_fields``.
    """

    uv: Mapping[str, tuple[Any, ...]]
    ir: Mapping[str, tuple[Any, ...]]

    def origin(self, origin: str) -> Mapping[str, tuple[Any, ...]]:
        if origin not in POLE_ORIGINS:
            raise ValueError(f"pole origin must be one of {POLE_ORIGINS}")
        return cast(Mapping[str, tuple[Any, ...]], getattr(self, origin))

    def mapped(self, transform: Callable[[tuple[Any, ...]], Any]) -> VirtualPoleParts:
        """The parts with every component's value replaced by
        ``transform(value)`` (e.g. one sector, or a sum over axes)."""

        return VirtualPoleParts(
            *(
                {name: transform(value) for name, value in self.origin(o).items()}
                for o in POLE_ORIGINS
            )
        )


def _pole_parts(
    parts: object,
    selection: PoleSelection,
    diagnostics: tuple[VirtualLaneDiagnostic, ...],
    dimensions: tuple[int, ...],
    correlated: bool,
) -> tuple[VirtualPoleParts | None, ...] | None:
    """Validated, frozen per-lane pole parts: present exactly for a split
    selection, ``None`` for failed lanes."""

    if not splits_poles(selection):
        if parts is not None:
            raise ValueError("pole parts exist exactly under poles 'uv' and 'ir'")
        return None
    if parts is None:
        raise ValueError("a uv or ir evaluation carries its pole parts")
    lanes = tuple(cast(Sequence[object], parts))
    if len(lanes) != len(diagnostics):
        raise ValueError("pole parts and diagnostics differ in lane count")
    out: list[VirtualPoleParts | None] = []
    for lane, diagnostic in zip(lanes, diagnostics, strict=True):
        if not diagnostic.has_value:
            if lane is not None:
                raise ValueError("failed lanes carry no pole parts")
            out.append(None)
            continue
        if not isinstance(lane, VirtualPoleParts):
            raise TypeError("pole parts are VirtualPoleParts records")
        frozen = {}
        for origin in POLE_ORIGINS:
            components = lane.origin(origin)
            if set(components) != set(POLE_COMPONENTS):
                raise ValueError(f"pole parts name the components {POLE_COMPONENTS}")
            frozen[origin] = MappingProxyType(
                {
                    name: cast(
                        tuple[Any, ...],
                        _freeze_axes(
                            components[name],
                            dimensions,
                            correlated,
                            diagnostic.arithmetic,
                            True,
                        ),
                    )
                    for name in POLE_COMPONENTS
                }
            )
        out.append(VirtualPoleParts(frozen["uv"], frozen["ir"]))
    return tuple(out)


def _pole_part(
    parts: tuple[VirtualPoleParts | None, ...] | None, origin: str, component: str
) -> tuple[Any, ...]:
    if parts is None:
        raise ValueError(
            "only evaluations with poles 'uv' or 'ir' split the poles by origin"
        )
    if component not in POLE_COMPONENTS:
        raise ValueError(f"pole component must be one of {POLE_COMPONENTS}")
    return tuple(
        None if lane is None else lane.origin(origin)[component] for lane in parts
    )


def _one_sector(
    parts: tuple[VirtualPoleParts | None, ...] | None, index: int
) -> tuple[VirtualPoleParts | None, ...] | None:
    """Per-lane pole parts restricted to the sector ``index`` (``for_order``)."""

    if parts is None:
        return None
    return tuple(
        None if lane is None else lane.mapped(lambda value: (value[index],))
        for lane in parts
    )


def _freeze_axes(
    values: object,
    dimensions: tuple[int, ...],
    correlated: bool,
    arithmetic: str,
    laurent: bool = False,
    with_poles: bool = True,
) -> _FrozenAxis:
    if not dimensions:
        return _scalar(values, correlated, arithmetic)
    if not isinstance(values, (tuple, list)) or len(values) != dimensions[0]:
        raise ValueError("virtual values do not match their declared dimensions")
    if laurent and dimensions == (3,) and not with_poles:
        # Finite-only evaluations never computed the poles: explicitly absent.
        if values[1] is not None or values[2] is not None:
            raise ValueError("finite-only results carry no pole coefficients")
        absent = cast(VirtualScalar, None)
        return LaurentCoefficients(
            _scalar(values[0], correlated, arithmetic), absent, absent
        )
    inner = dimensions[1:]
    if inner:
        frozen = tuple(
            _freeze_axes(value, inner, correlated, arithmetic, laurent, with_poles)
            for value in values
        )
    else:
        frozen = tuple(_scalar(value, correlated, arithmetic) for value in values)
    # The terminal dimension was checked above and every child has passed the
    # scalar validator; only this validated terminal tuple becomes Laurent data.
    return (
        LaurentCoefficients(
            *cast(tuple[VirtualScalar, VirtualScalar, VirtualScalar], frozen)
        )
        if laurent and dimensions == (3,)
        else frozen
    )


def _frozen_floats(
    values: object,
    dimensions: tuple[int, ...],
    laurent: bool,
    with_poles: bool,
) -> _FrozenAxis | None:
    """``_freeze_axes`` of binary64 values whose scalars are all finite
    floats (the common binary64 lane: the same tuples and Laurent
    coefficients), or None for anything else (the general path decides)."""

    if not dimensions:
        if type(values) is float and math.isfinite(values):
            return values
        return None
    if not isinstance(values, (tuple, list)) or len(values) != dimensions[0]:
        return None
    if laurent and dimensions == (3,):
        finite, single, double = values
        if type(finite) is not float or not math.isfinite(finite):
            return None
        if not with_poles:
            if single is not None or double is not None:
                return None
            return LaurentCoefficients(finite, None, None)  # type: ignore[arg-type]
        if (
            type(single) is not float
            or type(double) is not float
            or not (math.isfinite(single) and math.isfinite(double))
        ):
            return None
        return LaurentCoefficients(finite, single, double)
    inner = dimensions[1:]
    out = []
    for value in values:
        frozen = _frozen_floats(value, inner, laurent, with_poles)
        if frozen is None:
            return None
        out.append(frozen)
    return tuple(out)


def _sum(values: tuple[VirtualScalar, ...]) -> VirtualScalar:
    """Only output aggregation; numerical evaluation remains in native batches."""
    if not values:
        return 0.0
    kind = type(values[0])
    if any(type(value) is not kind for value in values):
        raise TypeError("cannot sum mixed arithmetic containers within one lane")
    if kind is Decimal:
        return _exact_decimal_sum(cast(tuple[Decimal, ...], values))
    if kind is CorrelatedValue:
        correlated = cast(tuple[CorrelatedValue, ...], values)
        return CorrelatedValue(
            _exact_decimal_sum(tuple(value.real for value in correlated)),
            _exact_decimal_sum(tuple(value.imag for value in correlated)),
        )
    if kind is complex:
        complex_values = cast(tuple[complex, ...], values)
        return complex(
            math.fsum(value.real for value in complex_values),
            math.fsum(value.imag for value in complex_values),
        )
    return math.fsum(cast(tuple[float, ...], values))


def _orders(
    born_orders: Sequence[CouplingOrders],
    sectors: Sequence[VirtualOrderSector],
    contribution: str = "virtual",
) -> tuple[tuple[CouplingOrders, ...], tuple[VirtualOrderSector, ...]]:
    born_orders = tuple(canonical_order(order) for order in born_orders)
    sectors = tuple(sectors)
    if contribution not in CONTRIBUTIONS:
        raise ValueError(f"unknown contribution {contribution!r}")
    if contribution == "loop-induced":
        # |A_loop|^2 (m-lit Q36): no Born, loop x loop sectors.
        if born_orders:
            raise ValueError("a loop-induced result has an empty Born catalogue")
        if not sectors:
            raise ValueError("virtual results require an interference catalogue")
    elif not born_orders or not sectors:
        raise ValueError("virtual results require Born and interference catalogues")
    if len(set(born_orders)) != len(born_orders):
        raise ValueError("duplicate Born squared orders")
    for sector in sectors:
        if not isinstance(sector, VirtualOrderSector) or not sector.pairs:
            raise ValueError("virtual sectors require contributing Born/loop pairs")
        if canonical_order(sector.order) != sector.order:
            raise ValueError("virtual sector orders must be canonical")
        if any(pair.squared != sector.order for pair in sector.pairs):
            raise ValueError("Born/loop pair does not match its squared sector")
    if len({sector.order for sector in sectors}) != len(sectors):
        raise ValueError("duplicate virtual squared orders")
    return born_orders, tuple(
        VirtualOrderSector(sector.order, tuple(sector.pairs)) for sector in sectors
    )


def _scalar_kinds(value: object) -> set[type[object]]:
    if isinstance(value, tuple):
        kinds: set[type[object]] = set()
        for item in value:
            if item is None:
                continue
            if isinstance(item, tuple):
                kinds |= _scalar_kinds(item)
            else:
                kinds.add(type(item))
        return kinds
    return {type(value)}


def _common(
    result: VirtualEvaluation | ResolvedVirtualEvaluation,
    born_dimensions: tuple[int, ...],
    virtual_dimensions: tuple[int, ...],
) -> None:
    if result.color_accuracy not in {"lc", "nlc", "full"}:
        raise ValueError("unknown colour accuracy")
    if not isinstance(result.correlated, bool):
        raise TypeError("correlated must be a boolean")
    object.__setattr__(result, "poles", pole_selection(result.poles))
    contribution = result.contribution
    born_orders, sectors = _orders(result.born_orders, result.sectors, contribution)
    if contribution == "loop-induced" and splits_poles(result.poles):
        # The UV and IR parts of |A_loop|^2 are not additive (m-lit PLAN
        # §2.a.7): a loop-induced result has every pole or none.
        raise ValueError(
            "a loop-induced result has the pole selection 'all' or 'none' "
            f"(got {result.poles.value!r})"
        )
    diagnostics = tuple(result.diagnostics)
    if not all(isinstance(item, VirtualLaneDiagnostic) for item in diagnostics):
        raise TypeError("virtual results require per-lane diagnostics")
    if len(result.born_values) != len(diagnostics) or len(result.values) != len(
        diagnostics
    ):
        raise ValueError(
            "virtual results and diagnostics must have the same lane count"
        )
    if not isinstance(result.r2, R2Selection) or result.r2.effective not in {
        R2Strategy.MODEL,
        R2Strategy.DIRECT,
    }:
        raise ValueError("virtual results require a resolved R2 strategy")
    frozen_born: list[_FrozenAxis | None] = []
    frozen_values: list[_FrozenAxis | None] = []
    for born, virtual, diagnostic in zip(
        result.born_values, result.values, diagnostics, strict=True
    ):
        if not diagnostic.has_value:
            if born is not None or virtual is not None:
                raise ValueError("failed lanes must not expose stale numerical values")
            frozen_born.append(None)
            frozen_values.append(None)
            continue
        with_poles = computes_poles(result.poles)
        if diagnostic.arithmetic == "double":
            # Binary64 lanes of finite floats only: validated and frozen at
            # once (``_freeze_axes``' result); anything else takes the
            # general path below, which refuses it as before.
            born_floats = _frozen_floats(born, born_dimensions, False, with_poles)
            virtual_floats = _frozen_floats(
                virtual, virtual_dimensions, True, with_poles
            )
            if (
                born_floats is not None
                and virtual_floats is not None
                # Each checked container holds a float: one scalar kind.
                and math.prod(virtual_dimensions) > 0
                and (contribution == "loop-induced" or math.prod(born_dimensions) > 0)
            ):
                frozen_born.append(born_floats)
                frozen_values.append(virtual_floats)
                continue
        frozen_born.append(
            _freeze_axes(
                born, born_dimensions, result.correlated, diagnostic.arithmetic
            )
        )
        frozen_values.append(
            _freeze_axes(
                virtual,
                virtual_dimensions,
                result.correlated,
                diagnostic.arithmetic,
                True,
                with_poles,
            )
        )
        # (A loop-induced result's Born axes have zero length: no container.)
        checked = (
            (frozen_values[-1],)
            if contribution == "loop-induced"
            else (frozen_born[-1], frozen_values[-1])
        )
        if any(len(_scalar_kinds(value)) != 1 for value in checked):
            raise TypeError("a lane must use consistent Born and virtual containers")
    for name, value in (
        ("born_orders", born_orders),
        ("sectors", sectors),
        ("diagnostics", diagnostics),
        ("born_values", tuple(frozen_born)),
        ("values", tuple(frozen_values)),
    ):
        object.__setattr__(result, name, value)


def _stability(
    estimates: object,
    diagnostics: tuple[VirtualLaneDiagnostic, ...],
    with_poles: bool,
    rescue: tuple[VirtualRescueRecord, ...] | None = None,
) -> tuple[VirtualStabilityEstimate | None, ...] | None:
    """Per-lane estimates, or None when the evaluation ran no check (a
    rescued lane returned by a check-free last level has none either)."""
    if estimates is None:
        return None
    estimates = tuple(cast(Sequence[object], estimates))
    if len(estimates) != len(diagnostics):
        raise ValueError("stability estimates and diagnostics differ in lane count")
    unchecked = (
        [False] * len(diagnostics)
        if rescue is None
        else [record.attempts[-1].estimate is None for record in rescue]
    )
    for estimate, diagnostic, free in zip(
        estimates, diagnostics, unchecked, strict=True
    ):
        if estimate is None:
            if diagnostic.has_value and not free:
                raise ValueError("a checked successful lane has an estimate")
            continue
        if not isinstance(estimate, VirtualStabilityEstimate):
            raise TypeError("stability estimates are VirtualStabilityEstimate records")
        if not diagnostic.has_value:
            raise ValueError("failed lanes carry no stability estimate")
        if (estimate.single_pole is not None) != with_poles:
            raise ValueError("pole estimates exist exactly when poles were computed")
    return cast(tuple[VirtualStabilityEstimate | None, ...], estimates)


def _rescue(
    records: object, diagnostics: tuple[VirtualLaneDiagnostic, ...]
) -> tuple[VirtualRescueRecord, ...] | None:
    """Per-lane rescue records (one per lane), or None without a policy."""

    if records is None:
        return None
    records = tuple(cast(Sequence[object], records))
    if len(records) != len(diagnostics):
        raise ValueError("rescue records and diagnostics differ in lane count")
    for record, diagnostic in zip(records, diagnostics, strict=True):
        if not isinstance(record, VirtualRescueRecord):
            raise TypeError("rescue records are VirtualRescueRecord records")
        if record.failed == diagnostic.has_value:
            raise ValueError("a rescue record fails exactly with its lane")
        if (record.arithmetic, record.precision_bits) != (
            diagnostic.arithmetic,
            diagnostic.precision_bits,
        ):
            raise ValueError("a lane's carrier is its rescue level's")
        if record.reduction != diagnostic.reduction:
            raise ValueError("a lane's reduction backend is its rescue level's")
    return cast(tuple[VirtualRescueRecord, ...], records)


@dataclass(frozen=True, slots=True)
class VirtualEvaluation(LaneWarnings):
    """Born [point, order] and interference [point, order, epsilon].

    Ordinary interference is real and directed correlations may be complex.
    Failed lanes have ``None`` values, available only under the runtime's explicit
    diagnostic-return policy. Each returned coefficient includes physical
    couplings and normalization, without division by the Born amplitude.

    ``poles`` is the :class:`PoleSelection` of the evaluation; under
    ``"none"`` (finite only) the pole coefficients were never computed and
    are ``None``; under ``"uv"`` and ``"ir"`` they are the ultraviolet or
    infrared parts of the poles, and ``pole_parts`` holds per lane both
    origins' parts by component (:class:`VirtualPoleParts`; ``None`` for
    failed lanes and under ``"all"`` and ``"none"``). ``stability`` holds one
    :class:`VirtualStabilityEstimate` per lane (``None`` for failed lanes)
    when stability checks ran, and is ``None`` when none were requested.
    ``rescue`` holds one :class:`VirtualRescueRecord` per lane when the call
    ran a :class:`VirtualRescuePolicy` (``None`` otherwise); each lane's
    values, diagnostic, estimate and pole parts are then those of the level
    that returned it, and ``rescue_counts`` summarises the levels.

    ``contribution`` is ``"virtual"`` (the Born-virtual interference) or
    ``"loop-induced"`` (|A_loop|^2 of a process without a Born amplitude):
    its Born fields are zeroed (``born_orders`` empty, every
    per-point Born entry of zero length), its sectors pair loop orders (the
    pair's ``born`` slot holds the conjugated loop order) and its computed
    poles vanish up to rounding (a finiteness cross-check).
    """

    born_values: OrderCoefficients
    values: VirtualValues
    born_orders: tuple[CouplingOrders, ...]
    sectors: tuple[VirtualOrderSector, ...]
    diagnostics: tuple[VirtualLaneDiagnostic, ...]
    r2: R2Selection
    correlated: bool = False
    color_accuracy: Literal["lc", "nlc", "full"] = "full"
    poles: PoleSelection = PoleSelection.ALL
    stability: tuple[VirtualStabilityEstimate | None, ...] | None = None
    pole_parts: tuple[VirtualPoleParts | None, ...] | None = None
    rescue: tuple[VirtualRescueRecord, ...] | None = None
    contribution: Literal["virtual", "loop-induced"] = "virtual"

    def __post_init__(self) -> None:
        _common(self, (len(self.born_orders),), (len(self.sectors), 3))
        object.__setattr__(self, "rescue", _rescue(self.rescue, self.diagnostics))
        object.__setattr__(
            self,
            "stability",
            _stability(
                self.stability,
                self.diagnostics,
                computes_poles(self.poles),
                self.rescue,
            ),
        )
        object.__setattr__(
            self,
            "pole_parts",
            _pole_parts(
                self.pole_parts,
                self.poles,
                self.diagnostics,
                (len(self.sectors), 3),
                self.correlated,
            ),
        )

    @property
    def epsilon_powers(self) -> tuple[int, int, int]:
        return EPSILON_POWERS

    @property
    def shape(self) -> tuple[int, int, int]:
        return len(self.values), len(self.sectors), 3

    @property
    def born_shape(self) -> tuple[int, int]:
        return len(self.born_values), len(self.born_orders)

    @property
    def valid(self) -> tuple[bool, ...]:
        return tuple(item.valid for item in self.diagnostics)

    @property
    def rescue_counts(self) -> dict[int | str, int] | None:
        """Lanes per rescue level whose estimate met the level's target
        (levels 0 to the highest reached), plus ``"not met"`` (lanes kept
        at the last level with the target missed), ``"best-effort"`` (lanes
        every level refused, kept at the last level with their best-effort
        value, ``on_failure="best-effort"``) and ``"failed"`` (lanes that
        failed at every level); ``None`` without a rescue policy."""

        if self.rescue is None:
            return None
        top = max((record.level for record in self.rescue), default=0)
        counts: dict[int | str, int] = dict.fromkeys(range(top + 1), 0)
        counts["not met"] = counts["best-effort"] = counts["failed"] = 0
        for record in self.rescue:
            key: int | str = (
                "failed"
                if record.failed
                else "best-effort"
                if record.best_effort
                else record.level
                if record.met
                else "not met"
            )
            counts[key] += 1
        return counts

    def coefficient(self, epsilon_power: int) -> OrderCoefficients:
        if (
            isinstance(epsilon_power, bool)
            or not isinstance(epsilon_power, int)
            or epsilon_power not in EPSILON_POWERS
        ):
            raise ValueError("epsilon power must be 0, -1, or -2")
        if epsilon_power and not computes_poles(self.poles):
            raise ValueError("this finite-only evaluation computed no poles")
        index = EPSILON_POWERS.index(epsilon_power)
        return tuple(
            None if point is None else tuple(sector[index] for sector in point)
            for point in self.values
        )

    @property
    def finite(self) -> OrderCoefficients:
        return self.coefficient(0)

    @property
    def single_pole(self) -> OrderCoefficients:
        return self.coefficient(-1)

    @property
    def double_pole(self) -> OrderCoefficients:
        return self.coefficient(-2)

    def pole_part(self, origin: str, component: str = "virtual") -> VirtualValues:
        """One origin's (``"uv"`` or ``"ir"``) Laurent coefficients of one
        component (``POLE_COMPONENTS``) per lane and sector, from an
        evaluation with ``poles="uv"`` or ``"ir"`` (``None`` for failed
        lanes). ``pole_part("uv", "bare")`` holds the poles of the
        ``"uv"`` values, ``pole_part("uv", "uv")`` the counterterms' UV
        poles, ``pole_part("ir")`` the poles of the ``"ir"`` values."""

        return cast(VirtualValues, _pole_part(self.pole_parts, origin, component))

    def for_order(self, order: CouplingOrders) -> VirtualEvaluation:
        wanted = canonical_order(order)
        for index, sector in enumerate(self.sectors):
            if sector.order == wanted:
                return replace(
                    self,
                    sectors=(sector,),
                    values=tuple(
                        None if point is None else (point[index],)
                        for point in self.values
                    ),
                    pole_parts=_one_sector(self.pole_parts, index),
                )
        raise ValueError(
            f"squared coupling order {wanted!r} is absent from the catalogue"
        )

    def sum_orders(self) -> tuple[LaurentCoefficients | None, ...]:
        """Explicitly sum only the virtual order axis; keep all coefficients."""
        return tuple(
            None
            if point is None
            else LaurentCoefficients(
                *(
                    _sum(tuple(sector[epsilon] for sector in point))
                    if epsilon == 0 or computes_poles(self.poles)
                    else cast(VirtualScalar, None)
                    for epsilon in range(3)
                )
            )
            for point in self.values
        )


@dataclass(frozen=True, slots=True)
class VirtualOrderEvaluation:
    """A virtual result split by squared coupling order
    (:meth:`pyamplicol.Runtime.evaluate_orders` on a virtual runtime): a view
    of ONE :class:`VirtualEvaluation` (``evaluation``), nothing evaluated
    again. Per squared-order sector (``orders``, ``sectors``: each with its
    contributing (Born, loop) order pairs; loop x loop pairs for a
    loop-induced result) the Laurent coefficients of every point
    (:meth:`for_order`), and for a Born-interfered result the Born per Born
    order (:meth:`born_for_order`). Orders are never summed silently:
    :meth:`sum_orders` and :meth:`sum_born_orders` are the explicit sums
    (``None`` for a failed point; a pole of a finite-only evaluation stays
    ``None``)."""

    evaluation: VirtualEvaluation

    def __post_init__(self) -> None:
        if not isinstance(self.evaluation, VirtualEvaluation):
            raise TypeError("a virtual order view wraps one VirtualEvaluation")

    @property
    def contribution(self) -> str:
        return self.evaluation.contribution

    @property
    def orders(self) -> tuple[CouplingOrders, ...]:
        return tuple(sector.order for sector in self.evaluation.sectors)

    @property
    def sectors(self) -> tuple[VirtualOrderSector, ...]:
        return self.evaluation.sectors

    @property
    def born_orders(self) -> tuple[CouplingOrders, ...]:
        return self.evaluation.born_orders

    @property
    def values(self) -> VirtualValues:
        return self.evaluation.values

    @property
    def born_values(self) -> OrderCoefficients:
        return self.evaluation.born_values

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.evaluation.shape

    def for_order(
        self, order: CouplingOrders
    ) -> tuple[LaurentCoefficients | None, ...]:
        """Per point the Laurent coefficients of one squared-order sector."""

        index = _order_index(self.orders, order)
        return tuple(None if point is None else point[index] for point in self.values)

    def born_for_order(self, order: CouplingOrders) -> tuple[VirtualScalar | None, ...]:
        """Per point the Born of one squared Born order."""

        index = _order_index(self.born_orders, order)
        return tuple(
            None if point is None else point[index] for point in self.born_values
        )

    def sum_orders(self) -> tuple[LaurentCoefficients | None, ...]:
        """Explicitly sum the virtual's squared-order axis per point and
        Laurent coefficient (``math.fsum``, exactly for decimals)."""

        def summed(point: tuple[LaurentCoefficients, ...]) -> LaurentCoefficients:
            # A pole of a finite-only evaluation is explicitly absent.
            absent = cast(VirtualScalar, None)
            return LaurentCoefficients(
                *(
                    absent
                    if any(sector[k] is None for sector in point)
                    else _sum(tuple(sector[k] for sector in point))
                    for k in range(3)
                )
            )

        return tuple(None if point is None else summed(point) for point in self.values)

    def sum_born_orders(self) -> tuple[VirtualScalar | None, ...]:
        """Explicitly sum the Born's squared-order axis per point (zero for a
        loop-induced result, which has no Born)."""

        return tuple(
            None if point is None else _sum(tuple(point)) for point in self.born_values
        )


def _order_index(orders: Sequence[CouplingOrders], order: CouplingOrders) -> int:
    wanted = canonical_order(order)
    try:
        return tuple(orders).index(wanted)
    except ValueError as error:
        raise ValueError(
            f"squared coupling order {wanted!r} is absent from the catalogue"
        ) from error


@dataclass(frozen=True, slots=True)
class ResolvedVirtualEvaluation(LaneWarnings):
    """Interference [point, order, helicity, virtual colour component, epsilon].

    Born colour components have their own independent axis. LC components are
    signed interference contributions, never sampling probabilities.

    ``poles`` and ``pole_parts`` follow :class:`VirtualEvaluation` (a
    finite-only evaluation has explicitly absent poles; under ``"uv"`` and
    ``"ir"`` each lane's :class:`VirtualPoleParts` hold every component per
    sector, helicity and virtual colour component). When stability checks
    ran, ``stability``
    holds per lane one :class:`VirtualStabilityEstimate` per resolved entry,
    indexed ``[helicity][virtual colour component]``, each relative to its own
    entry (``None`` for failed lanes); it is ``None`` when no check was
    requested. An entry that vanishes structurally (a helicity row whose Born
    amplitude is zero) holds rounding noise, so its relative estimate is
    large (e.g. 1e4): compare such entries on the point's scale.

    ``contribution`` follows :class:`VirtualEvaluation`: a loop-induced
    result (``"loop-induced"``) has no Born colour axis (``born_color_ids``
    empty, every Born entry of zero length) and its ``virtual_color_ids``
    resolve the colour-contracted |A_loop|^2.
    """

    born_values: ResolvedCoefficients
    values: ResolvedVirtualValues
    born_orders: tuple[CouplingOrders, ...]
    sectors: tuple[VirtualOrderSector, ...]
    diagnostics: tuple[VirtualLaneDiagnostic, ...]
    r2: R2Selection
    helicity_ids: tuple[str, ...]
    born_color_ids: tuple[str, ...]
    virtual_color_ids: tuple[str, ...]
    color_accuracy: Literal["lc", "nlc", "full"]
    correlated: bool = False
    poles: PoleSelection = PoleSelection.ALL
    stability: (
        tuple[tuple[tuple[VirtualStabilityEstimate, ...], ...] | None, ...] | None
    ) = None
    pole_parts: tuple[VirtualPoleParts | None, ...] | None = None
    contribution: Literal["virtual", "loop-induced"] = "virtual"

    def __post_init__(self) -> None:
        if self.color_accuracy not in {"lc", "nlc", "full"}:
            raise ValueError("unknown colour accuracy")
        for name in ("helicity_ids", "born_color_ids", "virtual_color_ids"):
            ids = tuple(getattr(self, name))
            # A loop-induced result has no Born colour axis (m-lit Q36).
            empty = name == "born_color_ids" and self.contribution == "loop-induced"
            if (
                bool(ids) == empty
                or len(set(ids)) != len(ids)
                or not all(isinstance(i, str) and i for i in ids)
            ):
                raise ValueError(
                    "a loop-induced result has no Born colour IDs"
                    if empty
                    else "resolved axis IDs must be nonempty and unique"
                )
            object.__setattr__(self, name, ids)
        _common(
            self,
            (len(self.born_orders), len(self.helicity_ids), len(self.born_color_ids)),
            (len(self.sectors), len(self.helicity_ids), len(self.virtual_color_ids), 3),
        )
        object.__setattr__(self, "stability", self._resolved_stability())
        object.__setattr__(
            self,
            "pole_parts",
            _pole_parts(
                self.pole_parts,
                self.poles,
                self.diagnostics,
                (
                    len(self.sectors),
                    len(self.helicity_ids),
                    len(self.virtual_color_ids),
                    3,
                ),
                self.correlated,
            ),
        )

    def _resolved_stability(
        self,
    ) -> tuple[tuple[tuple[VirtualStabilityEstimate, ...], ...] | None, ...] | None:
        """Per-lane [helicity][colour] estimates, or None without checks."""
        if self.stability is None:
            return None
        lanes = tuple(cast(Sequence[object], self.stability))
        if len(lanes) != len(self.diagnostics):
            raise ValueError("stability estimates and diagnostics differ in lane count")
        out: list[tuple[tuple[VirtualStabilityEstimate, ...], ...] | None] = []
        for lane, diagnostic in zip(lanes, self.diagnostics, strict=True):
            if lane is None:
                if diagnostic.has_value:
                    raise ValueError("a checked successful lane has estimates")
                out.append(None)
                continue
            if not diagnostic.has_value:
                raise ValueError("failed lanes carry no stability estimate")
            rows = tuple(tuple(row) for row in cast(Sequence[Sequence[object]], lane))
            if len(rows) != len(self.helicity_ids) or any(
                len(row) != len(self.virtual_color_ids) for row in rows
            ):
                raise ValueError("resolved estimates follow the helicity/colour axes")
            for row in rows:
                for estimate in row:
                    _stability((estimate,), (diagnostic,), computes_poles(self.poles))
            out.append(cast(tuple[tuple[VirtualStabilityEstimate, ...], ...], rows))
        return tuple(out)

    @property
    def epsilon_powers(self) -> tuple[int, int, int]:
        return EPSILON_POWERS

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        return (
            len(self.values),
            len(self.sectors),
            len(self.helicity_ids),
            len(self.virtual_color_ids),
            3,
        )

    @property
    def born_shape(self) -> tuple[int, int, int, int]:
        return (
            len(self.born_values),
            len(self.born_orders),
            len(self.helicity_ids),
            len(self.born_color_ids),
        )

    @property
    def valid(self) -> tuple[bool, ...]:
        return tuple(item.valid for item in self.diagnostics)

    def coefficient(self, epsilon_power: int) -> ResolvedCoefficients:
        if (
            isinstance(epsilon_power, bool)
            or not isinstance(epsilon_power, int)
            or epsilon_power not in EPSILON_POWERS
        ):
            raise ValueError("epsilon power must be 0, -1, or -2")
        if epsilon_power and not computes_poles(self.poles):
            raise ValueError("this finite-only evaluation computed no poles")
        index = EPSILON_POWERS.index(epsilon_power)
        return tuple(
            None
            if point is None
            else tuple(
                tuple(
                    tuple(colour[index] for colour in helicity) for helicity in sector
                )
                for sector in point
            )
            for point in self.values
        )

    @property
    def finite(self) -> ResolvedCoefficients:
        return self.coefficient(0)

    @property
    def single_pole(self) -> ResolvedCoefficients:
        return self.coefficient(-1)

    @property
    def double_pole(self) -> ResolvedCoefficients:
        return self.coefficient(-2)

    def pole_part(
        self, origin: str, component: str = "virtual"
    ) -> ResolvedVirtualValues:
        """One origin's Laurent coefficients of one component per lane,
        sector, helicity and virtual colour component (``poles="uv"`` or
        ``"ir"``; :meth:`VirtualEvaluation.pole_part`)."""

        return cast(
            ResolvedVirtualValues, _pole_part(self.pole_parts, origin, component)
        )

    def for_order(self, order: CouplingOrders) -> ResolvedVirtualEvaluation:
        wanted = canonical_order(order)
        for index, sector in enumerate(self.sectors):
            if sector.order == wanted:
                return replace(
                    self,
                    sectors=(sector,),
                    values=tuple(
                        None if point is None else (point[index],)
                        for point in self.values
                    ),
                    pole_parts=_one_sector(self.pole_parts, index),
                )
        raise ValueError(
            f"squared coupling order {wanted!r} is absent from the catalogue"
        )

    def total(self) -> VirtualEvaluation:
        """Sum helicities and colour components, preserving orders and epsilon.

        The sum carries no stability estimate: per-entry estimates do not
        bound a sum whose entries cancel (the inclusive evaluation returns
        its own estimate).
        """
        born = tuple(
            None
            if point is None
            else tuple(
                _sum(tuple(value for helicity in sector for value in helicity))
                for sector in point
            )
            for point in self.born_values
        )
        with_poles = computes_poles(self.poles)

        def summed(
            point: tuple[tuple[tuple[LaurentCoefficients, ...], ...], ...],
        ) -> tuple[LaurentCoefficients, ...]:
            return tuple(
                LaurentCoefficients(
                    *(
                        _sum(
                            tuple(
                                colour[epsilon]
                                for helicity in sector
                                for colour in helicity
                            )
                        )
                        if epsilon == 0 or with_poles
                        else cast(VirtualScalar, None)
                        for epsilon in range(3)
                    )
                )
                for sector in point
            )

        values = tuple(
            None if point is None else summed(point) for point in self.values
        )
        return VirtualEvaluation(
            born,
            values,
            self.born_orders,
            self.sectors,
            self.diagnostics,
            self.r2,
            self.correlated,
            color_accuracy=self.color_accuracy,
            poles=self.poles,
            pole_parts=None
            if self.pole_parts is None
            else tuple(
                None if parts is None else parts.mapped(summed)
                for parts in self.pole_parts
            ),
            contribution=self.contribution,
        )
