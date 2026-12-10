# SPDX-License-Identifier: 0BSD
from __future__ import annotations

import math
import os
import re
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import DecimalException
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypeAlias, TypeVar

if TYPE_CHECKING:
    from pyamplicol.api.virtual_results import VirtualStabilityChecks
    from pyamplicol.generation.phase_space_cuts import PhaseSpaceCuts
    from pyamplicol.models.loop_declaration import (
        LoopModelDeclaration,
        LoopSchemeDeclaration,
    )
    from pyamplicol.models.loop_preparation import LoopPreparation

from .._internal.versions import LEGACY_LOOP_ENGINE_REMOVED
from .errors import ConfigurationError

# The removed engine switch, refused by name wherever it is set (TOML,
# mapping, overrides, the CLI: ``config.resolver.REMOVED_FIELDS``, and
# ``LoopConfig(engine=...)``).
LOOP_ENGINE_REMOVED = (
    "configuration field 'loop.engine' was removed: "
    f"{LEGACY_LOOP_ENGINE_REMOVED}; delete the setting"
)
# The precision-rescue policy left with the legacy engine (refused by name in
# EvaluationStabilityConfig, which keeps only its defaults).
EVALUATION_STABILITY_REMOVED = (
    "evaluation.stability (the precision-rescue policy: higher carriers, "
    "tolerances, verify_successful) was removed with the legacy one-loop "
    "engine; v2 loop runtimes return stability estimates "
    "(evaluation.stability_checks) and leave precision escalation to the "
    "caller; delete the setting"
)


class Action(StrEnum):
    GENERATE = "generate"
    EVALUATE = "evaluate"
    BENCHMARK = "benchmark"
    INSPECT = "inspect"
    MODEL_INSPECT = "model-inspect"
    MODEL_COMPILE = "model-compile"
    MODEL_PROCESSES = "model-processes"
    GROUP_PROCESSES = "group-processes"
    CHECK = "check"


class CheckPrecision(StrEnum):
    """The carriers of ``pyamplicol check``: binary64 first, double-double
    where binary64 fails, is refused or is out of scope, and arbitrary
    precision for a row double-double leaves undecided (``auto``;
    ``CheckConfig.arbitrary_digits``), or one carrier alone."""

    AUTO = "auto"
    DOUBLE = "double"
    DOUBLE_DOUBLE = "double-double"


class CouplingOrderPolicy(StrEnum):
    MINIMAL = "minimal"
    EXPLICIT = "explicit"


class ProcessGroupAnalysis(StrEnum):
    NONE = "none"
    NUMERICAL = "numerical"


class LoopInducedPolicy(StrEnum):
    """How a one-loop request serves processes without a Born amplitude
    within their coupling-order limits (loop-induced, |A_loop|^2): ``auto``
    (the default) serves a request none of whose concrete processes has a
    Born loop-induced and skips the Born-less
    members of a mixed multiparticle request with a typed record; ``skip``
    serves nothing loop-induced (a purely loop-induced request is refused);
    ``only`` serves only the members without a Born (the others are skipped
    with a typed record); ``include`` serves both kinds as separate
    contributions in one artifact, never summed (each concrete process
    its own: Born members Born-interfered, the others loop-induced)."""

    AUTO = "auto"
    SKIP = "skip"
    ONLY = "only"
    INCLUDE = "include"


class ColorAccuracy(StrEnum):
    # Trees: the inherited (non-strict) colour approximation, the colour matrix
    # truncated in N_c while amplitude coefficients, including the 1/3 of
    # U(1)-subtraction pieces, stay at N_c = 3
    # (``docs/reference/correlation-conventions.md``, "Color accuracy"). One
    # loop: the loop engine's formal-N_c projection
    # (U(1)-subtraction pieces graded, each squared coupling-order sector
    # truncated at its own leading degree; ``loops.v2.colour``, "Projection").
    LC = "lc"
    NLC = "nlc"
    FULL = "full"
    # Trees only: the formal 1/N_c expansion of the squared amplitude, every
    # U(1)-subtraction piece graded (degree -1); LC keeps the reference degree
    # P = n_g + n_qqbar of the process, NLC the degrees P, P-1 and P-2
    # (``color.nc_expansion``). One-loop requests refuse them.
    STRICT_LC = "strict-lc"
    STRICT_NLC = "strict-nlc"

    @property
    def strict(self) -> bool:
        return self in (ColorAccuracy.STRICT_LC, ColorAccuracy.STRICT_NLC)


class ColorContraction(StrEnum):
    AUTO = "auto"
    DIRECT = "direct"
    SYMMETRIC_GROUP_FFT = "symmetric-group-fft"


class ColorFFTBasis(StrEnum):
    TRACE = "trace"
    ADJOINT = "adjoint"


class LCFlowLayout(StrEnum):
    TOPOLOGY_REPLAY = "topology-replay"
    ALL_FLOW_UNION = "all-flow-union"


class GenerationMode(StrEnum):
    ERROR = "error"
    APPEND = "append"
    REPLACE = "replace"


class RelationDiscoveryMode(StrEnum):
    OFF = "off"
    DIAGNOSTIC = "diagnostic"
    CERTIFIED_REUSE = "certified-reuse"


class EvaluatorBackend(StrEnum):
    JIT = "jit"
    ASM = "asm"
    CPP = "cpp"


class EvaluatorExecutionMode(StrEnum):
    AUTO = "auto"
    COMPILED = "compiled"
    EAGER = "eager"
    RECURRENCE = "recurrence"
    ON_THE_FLY = "on-the-fly"
    LOOP_RECURRENCE = "loop_recurrence"


class R2Strategy(StrEnum):
    AUTO = "auto"
    MODEL = "model"
    DIRECT = "direct"


class ReductionBackend(StrEnum):
    """The reduction backend of a v2 one-loop evaluation: ``auto`` (the
    default) takes the per-type default, TIRust (tensor-integral reduction)
    for a loop-induced process and
    NinjaRS (integrand reduction) for a Born-interfered one, and falls back
    to NinjaRS with a recorded reason where TIRust cannot serve the call; on
    TIRust a point it refuses or fails is evaluated again on NinjaRS (the
    per-point fallback, recorded per point); ``ninjars`` and ``tirust``
    request one backend, refused when it cannot serve the call, without a
    fallback. ``loop.reduction`` is the generation default recorded in
    the artifact (artifacts are backend-independent), ``evaluation.
    reduction`` the runtime override; the requested and effective backends
    and the reason are in every result's lane diagnostics."""

    AUTO = "auto"
    NINJARS = "ninjars"
    TIRUST = "tirust"


def reduction_request(value: object) -> Literal["auto", "ninjars", "tirust"]:
    """The value of a reduction-backend request (``ReductionBackend`` or its
    value): the one validator of every surface that takes one (``Runtime.
    load`` / ``evaluate(reduction=)``, the slice request, the artifact
    runtime and its result records); the configuration keys validate the
    same enum (``loop.reduction``, ``evaluation.reduction``)."""

    try:
        if not isinstance(value, str):
            raise TypeError
        found = ReductionBackend(value)
    except (TypeError, ValueError):
        choices = ", ".join(repr(item.value) for item in ReductionBackend)
        raise ValueError(
            f"unknown reduction backend {value!r}; one of {choices}"
        ) from None
    return found.value


def reduction_target(value: object) -> float:
    """The value of a target accuracy (``evaluation.reduction_target``, the
    CLI's ``--reduction-target``, ``Runtime.load`` / ``evaluate(...,
    reduction_target=)``): the relative accuracy of each
    point's result. The validator of every Python surface: a Python number
    (a bool or another type is refused), checked by the native policy's one
    rule (``reduction_policy::target``: finite and positive, the SDKs'
    validator, reached through ``tir_acceptance``, which validates before it
    maps), with its one refusal text (``reduction_policy::TARGET_REFUSAL``).
    Validating a set target loads the native extension (the one that
    evaluates it); an unset one does not."""

    from pyamplicol.loops.native import load_loop_native

    native = load_loop_native()
    if not isinstance(value, bool) and isinstance(value, (int, float)):
        try:
            target = float(value)
        except OverflowError:
            target = math.inf
        native.tir_acceptance(target)
        return target
    from pyamplicol.loops.v2.reduction import policy

    raise ValueError(policy()["target"]["refusal"])


# The failure policies of a virtual evaluation (``evaluate(..., on_failure=)``,
# ``evaluation.on_failure``, the CLI's ``--on-failure``, the native SDKs'
# ``set_on_failure``; m-lit ux-besteffort, USER-NOTES 2026-11-11 items 8-9):
# "best-effort" (the default since 1.0.3) never raises for a point: a point
# no configured alternative accepts is returned with its best available value
# where one exists (lane status "best-effort": the unchecked reduction's
# value, the refusal and its uncertainty), else as a failed lane, and the
# result's ``warnings`` metadata says so (nothing is printed or logged);
# "return" returns such points as failed lanes without computing a
# best-effort value (the cheapest mode); "raise" raises at the first point
# without an accepted value (the default before 1.0.3). ``None`` in a
# config or a call means the default.
ON_FAILURE = ("best-effort", "return", "raise")
DEFAULT_ON_FAILURE = "best-effort"


def reduction_unchecked(value: object) -> bool:
    """The value of the unchecked reduction setting (``evaluation.
    reduction_unchecked``, the CLI's ``--reduction-unchecked``,
    ``Runtime.load`` / ``evaluate(..., reduction_unchecked=)``): True
    reduces without the reduction backends' own acceptance and refusal
    checks, False (the default) with them. The
    validator of every Python surface: a Python bool (any other type, 0 and
    1 included, is refused) with the native policy's one refusal text
    (``reduction_policy::UNCHECKED_REFUSAL``; the SDKs' C ABI takes 1 or 0,
    ``reduction_policy::unchecked``). Validating a bool loads nothing."""

    if isinstance(value, bool):
        return value
    from pyamplicol.loops.v2.reduction import policy

    raise ValueError(policy()["unchecked"]["refusal"])


def lane_rescue(value: object) -> bool:
    """The value of the lane rescue setting (``evaluation.lane_rescue``, the
    CLI's ``--lane-rescue`` / ``--no-lane-rescue``, ``Runtime.load`` /
    ``evaluate(..., lane_rescue=)``): True (the default)
    reduces a reduction lane the backend refuses again in a higher carrier,
    in the checked and the unchecked mode; False leaves a refused lane to
    fail its point (a pure binary64 evaluation, e.g. for timing). A Python
    bool; any other type is refused."""

    if isinstance(value, bool):
        return value
    raise ValueError("lane_rescue takes True or False")


class PoleSelection(StrEnum):
    """Which Laurent poles a one-loop evaluation computes (design §12.4).

    * ``all`` (the default): the poles of the renormalised virtual, with one
      regulator (eps_UV = eps_IR);
    * ``none``: the finite part only; the poles are absent and never
      computed;
    * ``uv``: the UV poles of the bare (unrenormalised) one-loop amplitude
      interfered with the Born (the reduction's UV poles; the double pole is
      zero); the counterterms' UV poles are accessible separately
      (``VirtualEvaluation.pole_parts``), so that bare + counterterm UV poles
      can be checked to cancel;
    * ``ir``: the IR poles of the renormalised virtual (Catani's operator).

    Every pole is split by origin, P/eps = P_UV/eps_UV + P_IR/eps_IR; the
    double pole is infrared (for a model with pole regulators, epsUV and
    epsIR, the counterterms' UV parts are their values at epsIR = 0). The
    finite part is the renormalised virtual's, the same under every
    selection.
    """

    ALL = "all"
    NONE = "none"
    UV = "uv"
    IR = "ir"


_PORTABLE_CPP_EXTRA_FLAGS = frozenset({"-fno-math-errno"})
_PROCESS_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")


class OutputFormat(StrEnum):
    HUMAN = "human"
    JSON = "json"


class ColorMode(StrEnum):
    AUTO = "auto"
    ALWAYS = "always"
    NEVER = "never"


class ProgressMode(StrEnum):
    AUTO = "auto"
    TTY = "tty"
    LOG = "log"
    OFF = "off"


class LogLevel(StrEnum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


AutoInt: TypeAlias = Literal["auto"] | int
AutoBool: TypeAlias = Literal["auto"] | bool

ACTIONS: tuple[Action, ...] = tuple(Action)

_T = TypeVar("_T")
_EnumT = TypeVar("_EnumT", bound=StrEnum)


def _setting(
    kind: str,
    *,
    nullable: bool = False,
    choices: Sequence[object] = (),
    dynamic_kind: str | None = None,
    omit_default: bool = False,
) -> dict[str, object]:
    # omit_default: left out of serialized configs at its default, so adding the
    # field keeps existing config TOML (and artifact) bytes
    return {
        "config": {
            "kind": kind,
            "nullable": nullable,
            "choices": tuple(choices),
            "dynamic_kind": dynamic_kind,
            "omit_default": omit_default,
        }
    }


def _section() -> dict[str, object]:
    return {"config_section": True}


def _path(value: os.PathLike[str] | str | None, name: str) -> Path | None:
    if value is None:
        return None
    try:
        return Path(os.fspath(value)).expanduser().resolve(strict=False)
    except TypeError as exc:
        raise ConfigurationError(f"{name} must be a path or null") from exc


def _tuple_of_strings(value: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise ConfigurationError(f"{name} must be a list of strings")
    result = tuple(value)
    if not all(isinstance(item, str) and item for item in result):
        raise ConfigurationError(f"{name} must contain non-empty strings")
    return result


def _tuple_of_ints(value: Sequence[int], name: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)):
        raise ConfigurationError(f"{name} must be a list of integers")
    result = tuple(value)
    if any(isinstance(item, bool) or not isinstance(item, int) for item in result):
        raise ConfigurationError(f"{name} must contain integers")
    return result


def _string_tuple_mapping(
    value: Mapping[str, Sequence[str]], name: str
) -> Mapping[str, tuple[str, ...]]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{name} must be a table")
    result: dict[str, tuple[str, ...]] = {}
    for key, entries in value.items():
        if not isinstance(key, str) or not key:
            raise ConfigurationError(f"{name} keys must be non-empty strings")
        result[key] = _tuple_of_strings(entries, f"{name}.{key}")
    return MappingProxyType(result)


def _integer_mapping(value: Mapping[str, int], name: str) -> Mapping[str, int]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{name} must be a table")
    result: dict[str, int] = {}
    for key, entry in value.items():
        if not isinstance(key, str) or not key:
            raise ConfigurationError(f"{name} keys must be non-empty strings")
        if isinstance(entry, bool) or not isinstance(entry, int) or entry < 0:
            raise ConfigurationError(f"{name}.{key} must be a non-negative integer")
        result[key] = entry
    return MappingProxyType(result)


def _signed_integer_mapping(value: Mapping[str, int], name: str) -> Mapping[str, int]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{name} must be a table")
    result: dict[str, int] = {}
    for key, entry in value.items():
        if not isinstance(key, str) or not key:
            raise ConfigurationError(f"{name} keys must be non-empty strings")
        if isinstance(entry, bool) or not isinstance(entry, int):
            raise ConfigurationError(f"{name}.{key} must be an integer")
        result[key] = entry
    return MappingProxyType(result)


def _choice(value: _T, choices: Sequence[_T], name: str) -> _T:
    if value not in choices:
        allowed = ", ".join(repr(item) for item in choices)
        raise ConfigurationError(f"{name} must be one of {allowed}; got {value!r}")
    return value


def _enum(value: object, enum_type: type[_EnumT], name: str) -> _EnumT:
    try:
        if not isinstance(value, str):
            raise TypeError
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        allowed = ", ".join(repr(item.value) for item in enum_type)
        raise ConfigurationError(
            f"{name} must be one of {allowed}; got {value!r}"
        ) from exc


def _integer(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        kind = "a positive integer" if minimum == 1 else f"an integer >= {minimum}"
        raise ConfigurationError(f"{name} must be {kind}")
    return value


def _optional_integer(value: int | None, name: str, *, minimum: int = 0) -> int | None:
    if value is None:
        return None
    return _integer(value, name, minimum=minimum)


class DefaultInt(int):
    """A count left at its default (the field's value when neither the
    command line nor a run card gives it): it behaves as the int, and
    ``is_default`` tells a loop profile to choose the count from its time
    budget instead (``loop_profile``)."""

    __slots__ = ()


class DefaultFloat(float):
    """A duration left at its default (``DefaultInt``)."""

    __slots__ = ()


class DefaultStr(str):
    """A setting left at its default (``DefaultInt``): ``benchmark.
    ground_truth``, which a loop profile on an expensive process may leave
    out of its runtime timing unless it was given."""

    __slots__ = ()


def is_default(value: object) -> bool:
    """Whether a ``BenchmarkConfig`` count, duration or setting was left at
    its default rather than given."""

    return isinstance(value, (DefaultInt, DefaultFloat, DefaultStr))


_DURATION = re.compile(
    r"(?:(\d+(?:\.\d*)?)h)?(?:(\d+(?:\.\d*)?)m)?(?:(\d+(?:\.\d*)?)s?)?"
)


def parse_duration(value: object) -> float:
    """A duration in seconds from a number of seconds or a text "90",
    "90s", "10m", "1h30m", "2.5m" (hours, minutes and seconds, each
    optional, in that order); positive and finite."""

    if isinstance(value, bool):
        raise ConfigurationError("a duration must be seconds or a text such as 10m")
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        text = str(value).strip().lower().replace(" ", "")
        found = _DURATION.fullmatch(text) if text else None
        if found is None or not any(found.groups()):
            raise ConfigurationError(
                f"benchmark.completion_time: {value!r} is not a duration (seconds, "
                "or a text such as 90s, 10m, 1h30m)"
            )
        hours, minutes, secs = (float(part) if part else 0.0 for part in found.groups())
        seconds = 3600.0 * hours + 60.0 * minutes + secs
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ConfigurationError(
            "benchmark.completion_time must be a positive duration"
        )
    return seconds


def _ground_truth(value: object) -> str:
    """``benchmark.ground_truth`` in its canonical spelling: "double-double"
    (also "dd"), "arbitrary" (also "arb": the default digits, resolved by
    ``loop_profile.ground_truth``), "arbitrary:DIGITS" (also "arb:DIGITS"),
    DIGITS a positive decimal digit count, or "none" (no reference: the
    estimates only)."""

    text = value.strip().lower() if isinstance(value, str) else ""
    head, colon, digits = text.partition(":")
    head = {"dd": "double-double", "arb": "arbitrary"}.get(head, head)
    if head in ("double-double", "arbitrary", "none") and not colon:
        return head
    if head == "arbitrary" and digits.isdigit() and int(digits) >= 1:
        return f"{head}:{int(digits)}"
    raise ConfigurationError(
        "benchmark.ground_truth must be double-double (dd), arbitrary (arb), "
        "arbitrary:DIGITS (arb:DIGITS, positive decimal digits) or none; got "
        f"{value!r}"
    )


# The precisions a loop profile's stability run measures by default
# (``benchmark.measured_precisions``, ``--measured-precisions``): this one
# line sets the default.
DEFAULT_MEASURED_PRECISIONS: tuple[str, ...] = ("binary64",)


def _measured_precision(value: object) -> str:
    """A ``benchmark.measured_precisions`` entry in its canonical spelling:
    "binary64" (also "double", "b64"), or a reference precision as
    ``_ground_truth`` spells it ("double-double", "arbitrary",
    "arbitrary:DIGITS"; "none" is no precision)."""

    text = value.strip().lower() if isinstance(value, str) else ""
    if text in ("binary64", "double", "b64"):
        return "binary64"
    try:
        canonical = _ground_truth(text)
    except ConfigurationError:
        canonical = "none"
    if canonical == "none":
        raise ConfigurationError(
            "benchmark.measured_precisions entries must be binary64 (double, "
            "b64), double-double (dd), arbitrary (arb) or arbitrary:DIGITS "
            f"(arb:DIGITS); got {value!r}"
        )
    return canonical


def _measured_precisions(value: object) -> tuple[str, ...]:
    """``benchmark.measured_precisions`` canonical, in the order given: at
    least one entry, no duplicate."""

    if isinstance(value, str):
        value = [value]
    if isinstance(value, (list, tuple)):
        # An entry may hold several, comma-separated (``--measured-precisions
        # b64,dd``).
        value = [
            part
            for entry in value
            for part in (entry.split(",") if isinstance(entry, str) else [entry])
            if not isinstance(part, str) or part.strip()
        ]
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigurationError(
            "benchmark.measured_precisions must be a non-empty list of precisions"
        )
    canonical = tuple(_measured_precision(entry) for entry in value)
    for position, entry in enumerate(canonical):
        if entry in canonical[:position]:
            raise ConfigurationError(
                f"benchmark.measured_precisions lists {entry} twice"
            )
    return canonical


def _finite_float(
    value: float, name: str, *, minimum: float, exclusive: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be a number")
    result = float(value)
    invalid = result <= minimum if exclusive else result < minimum
    if not math.isfinite(result) or invalid:
        operator = ">" if exclusive else ">="
        raise ConfigurationError(f"{name} must be finite and {operator} {minimum}")
    return result


def _auto_integer(value: AutoInt, name: str) -> AutoInt:
    if value == "auto":
        return value
    return _integer(value, name)


def _auto_bool(value: AutoBool, name: str) -> AutoBool:
    if value == "auto" or isinstance(value, bool):
        return value
    raise ConfigurationError(f"{name} must be 'auto', true, or false")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    source: str = field(default="built-in-sm", metadata=_setting("str"))
    restriction: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )
    simplify: bool = field(default=True, metadata=_setting("bool"))
    cache: bool = field(default=True, metadata=_setting("bool"))
    cache_dir: Path | None = field(
        default=None, metadata=_setting("path", nullable=True)
    )
    # The persistent cache of one-loop request-model preparations
    # (``loops.preparation_cache``), in the model cache's
    # ``loop-preparations`` subdirectory; off with ``cache`` off too, or
    # with $PYAMPLICOL_LOOP_PREPARATION_CACHE false.
    loop_preparation_cache: bool = field(default=True, metadata=_setting("bool"))

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source:
            raise ConfigurationError("model.source must be a non-empty string")
        if self.restriction is not None and not isinstance(self.restriction, str):
            raise ConfigurationError("model.restriction must be a string or null")
        if not isinstance(self.simplify, bool):
            raise ConfigurationError("model.simplify must be a boolean")
        if not isinstance(self.cache, bool):
            raise ConfigurationError("model.cache must be a boolean")
        if not isinstance(self.loop_preparation_cache, bool):
            raise ConfigurationError("model.loop_preparation_cache must be a boolean")
        object.__setattr__(self, "cache_dir", _path(self.cache_dir, "model.cache_dir"))


@dataclass(frozen=True, slots=True)
class ProcessEntry:
    expression: str
    name: str | None = None

    def __post_init__(self) -> None:
        errors: list[str] = []
        if not isinstance(self.expression, str) or not self.expression.strip():
            errors.append("process entry expression must be a non-empty string")
        elif "\n" in self.expression or "\r" in self.expression:
            errors.append("process entry expression must contain exactly one line")
        if self.name is not None and (
            not isinstance(self.name, str) or not _PROCESS_NAME.fullmatch(self.name)
        ):
            errors.append(
                "process entry name must start with a letter and contain only "
                "letters, digits, '.', '_', or '-'"
            )
        if errors:
            raise ConfigurationError(errors)


@dataclass(frozen=True, slots=True)
class ProcessConfig:
    entries: tuple[ProcessEntry, ...] = field(
        default=(), metadata=_setting("process_entries")
    )
    multiparticles: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict,
        metadata=_setting("map_list_str", dynamic_kind="list_str"),
    )
    flavor_scheme: int = field(default=5, metadata=_setting("int"))
    max_quark_lines: int | None = field(
        default=None, metadata=_setting("int", nullable=True)
    )
    coupling_order_policy: CouplingOrderPolicy = field(
        default=CouplingOrderPolicy.MINIMAL,
        metadata=_setting("str", choices=tuple(CouplingOrderPolicy)),
    )
    max_coupling_orders: Mapping[str, int] = field(
        default_factory=dict,
        metadata=_setting("map_int", dynamic_kind="int"),
    )
    loop_coupling_orders: tuple[str, ...] | None = field(
        default=None, metadata=_setting("list_str", nullable=True)
    )
    loop_induced: LoopInducedPolicy = field(
        default=LoopInducedPolicy.AUTO,
        metadata=_setting("str", choices=tuple(LoopInducedPolicy)),
    )
    # The squared-coupling-order sectors a one-loop request serves (MG5_aMC's
    # squared-order constraints, ``QCD^2<=4``; ``processes.mg5_syntax``):
    # empty serves every sector; otherwise a sector is reported and summed
    # only when its powers pass every constraint. Stored canonical and sorted.
    squared_coupling_orders: tuple[str, ...] = field(
        default=(), metadata=_setting("list_str")
    )
    max_color_sectors: int | None = field(
        default=None, metadata=_setting("int", nullable=True)
    )
    reference_color_order: tuple[int, ...] = field(
        default=(), metadata=_setting("list_int")
    )
    selected_color_sector_ids: tuple[int, ...] = field(
        default=(), metadata=_setting("list_int")
    )
    selected_source_helicities: Mapping[str, int] = field(
        default_factory=dict,
        metadata=_setting("map_int", dynamic_kind="int"),
    )
    flavor_blind: bool = field(default=False, metadata=_setting("bool"))
    flavor_blind_strict: bool = field(default=False, metadata=_setting("bool"))
    flavor_unions: bool = field(default=False, metadata=_setting("bool"))
    flavor_union_crossing: bool = field(
        default=False, metadata=_setting("bool", omit_default=True)
    )
    consider_charge_conjugation: bool = field(default=True, metadata=_setting("bool"))
    only_unit_multiplier: bool = field(default=False, metadata=_setting("bool"))
    analyze_process_groups: ProcessGroupAnalysis = field(
        default=ProcessGroupAnalysis.NONE,
        metadata=_setting("str", choices=tuple(ProcessGroupAnalysis)),
    )

    def __post_init__(self) -> None:
        if isinstance(self.entries, (str, bytes)):
            raise ConfigurationError(
                "process.entries must be a list of process entries"
            )
        entries = tuple(self.entries)
        if not all(isinstance(entry, ProcessEntry) for entry in entries):
            raise ConfigurationError(
                "process.entries must contain ProcessEntry objects"
            )
        names = tuple(entry.name for entry in entries if entry.name is not None)
        duplicate_names = sorted(name for name in set(names) if names.count(name) > 1)
        if duplicate_names:
            raise ConfigurationError(
                "process entry names must be unique; duplicates: "
                + ", ".join(repr(name) for name in duplicate_names)
            )
        object.__setattr__(self, "entries", entries)
        object.__setattr__(
            self,
            "multiparticles",
            _string_tuple_mapping(self.multiparticles, "process.multiparticles"),
        )
        object.__setattr__(
            self,
            "flavor_scheme",
            _integer(self.flavor_scheme, "process.flavor_scheme", minimum=0),
        )
        object.__setattr__(
            self,
            "max_quark_lines",
            _optional_integer(
                self.max_quark_lines, "process.max_quark_lines", minimum=0
            ),
        )
        object.__setattr__(
            self,
            "coupling_order_policy",
            _enum(
                self.coupling_order_policy,
                CouplingOrderPolicy,
                "process.coupling_order_policy",
            ),
        )
        object.__setattr__(
            self,
            "max_coupling_orders",
            _integer_mapping(self.max_coupling_orders, "process.max_coupling_orders"),
        )
        if self.loop_coupling_orders is not None:
            corrections = _tuple_of_strings(
                self.loop_coupling_orders, "process.loop_coupling_orders"
            )
            if not corrections or any(not name.strip() for name in corrections):
                raise ConfigurationError(
                    "process.loop_coupling_orders must be a nonempty list of "
                    "correction names; omit it for tree generation"
                )
            object.__setattr__(
                self, "loop_coupling_orders", tuple(sorted(set(corrections)))
            )
        object.__setattr__(
            self,
            "loop_induced",
            _enum(self.loop_induced, LoopInducedPolicy, "process.loop_induced"),
        )
        from pyamplicol.processes.mg5_syntax import canonical_squared_orders

        try:
            squared = canonical_squared_orders(
                _tuple_of_strings(
                    self.squared_coupling_orders, "process.squared_coupling_orders"
                )
            )
        except ValueError as exc:
            if isinstance(exc, ConfigurationError):
                raise
            raise ConfigurationError(f"process.squared_coupling_orders: {exc}") from exc
        object.__setattr__(self, "squared_coupling_orders", squared)
        object.__setattr__(
            self,
            "max_color_sectors",
            _optional_integer(
                self.max_color_sectors, "process.max_color_sectors", minimum=0
            ),
        )
        object.__setattr__(
            self,
            "reference_color_order",
            _tuple_of_ints(self.reference_color_order, "process.reference_color_order"),
        )
        object.__setattr__(
            self,
            "selected_color_sector_ids",
            _tuple_of_ints(
                self.selected_color_sector_ids,
                "process.selected_color_sector_ids",
            ),
        )
        object.__setattr__(
            self,
            "selected_source_helicities",
            _signed_integer_mapping(
                self.selected_source_helicities,
                "process.selected_source_helicities",
            ),
        )
        for name in (
            "flavor_blind",
            "flavor_blind_strict",
            "flavor_unions",
            "flavor_union_crossing",
            "consider_charge_conjugation",
            "only_unit_multiplier",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ConfigurationError(f"process.{name} must be a boolean")
        if self.flavor_unions and not self.flavor_blind_strict:
            raise ConfigurationError(
                "process.flavor_unions requires process.flavor_blind_strict"
            )
        if self.flavor_union_crossing and not self.flavor_unions:
            raise ConfigurationError(
                "process.flavor_union_crossing requires process.flavor_unions"
            )
        if self.flavor_union_crossing and (
            self.selected_source_helicities
            or self.selected_color_sector_ids
            or self.max_color_sectors is not None
        ):
            raise ConfigurationError(
                "process.flavor_union_crossing does not support selected source "
                "helicities, selected colour sectors or max_color_sectors"
            )
        object.__setattr__(
            self,
            "analyze_process_groups",
            _enum(
                self.analyze_process_groups,
                ProcessGroupAnalysis,
                "process.analyze_process_groups",
            ),
        )


# The ``ColorConfig`` objects whose accuracy ``RunConfig`` filled in from
# the request kind's default (``color.accuracy`` unset), by identity.
_DEFAULTED_COLOR: weakref.WeakValueDictionary[int, ColorConfig] = (
    weakref.WeakValueDictionary()
)


def color_accuracy_defaulted(color: ColorConfig) -> bool:
    """Whether ``color.accuracy`` is the request kind's default that a
    ``RunConfig`` resolved, rather than an accuracy the caller set."""

    return _DEFAULTED_COLOR.get(id(color)) is color


def _rebuilt_color(color: ColorConfig, **changes: object) -> ColorConfig:
    """``replace(color, **changes)`` for a rebuild by the configuration code
    itself that leaves the accuracy alone: a defaulted accuracy stays
    defaulted (``color_accuracy_defaulted``)."""

    rebuilt = replace(color, **changes)  # type: ignore[arg-type]
    if color_accuracy_defaulted(color) and rebuilt.accuracy is color.accuracy:
        _DEFAULTED_COLOR[id(rebuilt)] = rebuilt
    return rebuilt


@dataclass(frozen=True, slots=True, weakref_slot=True)
class ColorConfig:
    # None: the request kind's default, resolved by ``RunConfig`` (leading
    # colour for tree requests, full colour for one-loop requests: MadLoop's
    # accuracy, user ruling 2026-10-28 Q1). A ``RunConfig`` always holds a
    # resolved accuracy.
    accuracy: ColorAccuracy | None = field(
        default=None,
        metadata=_setting("str", nullable=True, choices=tuple(ColorAccuracy)),
    )
    contraction: ColorContraction = field(
        default=ColorContraction.AUTO,
        metadata=_setting("str", choices=tuple(ColorContraction)),
    )
    lc_flow_layout: LCFlowLayout = field(
        default=LCFlowLayout.TOPOLOGY_REPLAY,
        metadata=_setting("str", choices=tuple(LCFlowLayout)),
    )
    fft_basis: ColorFFTBasis = field(
        default=ColorFFTBasis.ADJOINT,
        metadata=_setting("str", choices=tuple(ColorFFTBasis)),
    )
    # Report the squared tree split by power of N_c (one contracted colour
    # component per N_c degree of the formal expansion). Always on for
    # ``strict-lc``/``strict-nlc``; ``true`` with ``full`` gives every degree
    # (the graded full colour). The inherited tree ``lc``/``nlc`` have no
    # degrees. Tree requests only.
    graded: bool = field(default=False, metadata=_setting("bool"))
    # Tuning (both choices exact): the automatic tree basis prefers the
    # adjoint (DDM) basis up to this many adjoint labels and the trace basis
    # above, where the dense DDM metric grows as (n-2)!.
    adjoint_dense_max_gluons: int = field(default=12, metadata=_setting("int"))
    # Tuning (results unchanged): the auxiliary all-colour lane for
    # runtime helicity selection is built up to this many colour sectors
    # (above, topology replay runs once per sector); null always builds it.
    fused_selector_max_sectors: int | None = field(
        default=128, metadata=_setting("int", nullable=True)
    )

    @property
    def nc_graded(self) -> bool:
        """Whether the artifact reports its value per N_c degree."""

        return bool(self.graded) or (
            self.accuracy is not None and ColorAccuracy(self.accuracy).strict
        )

    def __post_init__(self) -> None:
        if self.accuracy is not None:
            object.__setattr__(
                self,
                "accuracy",
                _enum(self.accuracy, ColorAccuracy, "color.accuracy"),
            )
        object.__setattr__(
            self,
            "contraction",
            _enum(
                self.contraction,
                ColorContraction,
                "color.contraction",
            ),
        )
        object.__setattr__(
            self,
            "fft_basis",
            _enum(self.fft_basis, ColorFFTBasis, "color.fft_basis"),
        )
        object.__setattr__(
            self,
            "lc_flow_layout",
            _enum(self.lc_flow_layout, LCFlowLayout, "color.lc_flow_layout"),
        )
        if not isinstance(self.graded, bool):
            raise ConfigurationError("color.graded must be a boolean")
        object.__setattr__(
            self,
            "adjoint_dense_max_gluons",
            _integer(
                self.adjoint_dense_max_gluons,
                "color.adjoint_dense_max_gluons",
                minimum=0,
            ),
        )
        object.__setattr__(
            self,
            "fused_selector_max_sectors",
            _optional_integer(
                self.fused_selector_max_sectors,
                "color.fused_selector_max_sectors",
                minimum=0,
            ),
        )
        if self.accuracy is None:
            # Validated once ``RunConfig`` resolves the request kind's default.
            return
        if self.graded and self.accuracy in (ColorAccuracy.LC, ColorAccuracy.NLC):
            raise ConfigurationError(
                "color.graded requires color.accuracy='strict-lc', 'strict-nlc' "
                f"or 'full': the tree {str(self.accuracy)!r} is the inherited "
                "colour approximation, not an expansion in N_c (graded output "
                "is implemented for tree requests)"
            )
        if self.nc_graded and self.contraction is ColorContraction.SYMMETRIC_GROUP_FFT:
            raise ConfigurationError(
                "strict and graded colour use the direct colour contraction; "
                "color.contraction='symmetric-group-fft' is not supported"
            )
        if (
            self.lc_flow_layout is LCFlowLayout.ALL_FLOW_UNION
            and self.accuracy is not ColorAccuracy.LC
        ):
            raise ConfigurationError(
                "color.lc_flow_layout='all-flow-union' requires color.accuracy='lc'"
            )
        if (
            self.contraction is ColorContraction.SYMMETRIC_GROUP_FFT
            and self.accuracy is ColorAccuracy.LC
        ):
            raise ConfigurationError(
                "color.contraction='symmetric-group-fft' requires "
                "color.accuracy='nlc' or 'full'"
            )


@dataclass(frozen=True, slots=True)
class GenerationValidationConfig:
    enabled: bool = field(default=True, metadata=_setting("bool"))
    samples: int = field(default=2, metadata=_setting("int"))
    seed: int = field(default=12345, metadata=_setting("int"))
    relative_tolerance: float = field(default=1e-12, metadata=_setting("float"))
    absolute_tolerance: float = field(default=1e-300, metadata=_setting("float"))
    post_build_validation: bool = field(default=False, metadata=_setting("bool"))
    # Post-build validation of compiled artifacts checks every resolved
    # (sample, helicity, colour) component up to this count and one
    # helicity and/or flow slice above it; null checks every component.
    max_resolved_components: int | None = field(
        default=1_000_000, metadata=_setting("int", nullable=True)
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "max_resolved_components",
            _optional_integer(
                self.max_resolved_components,
                "generation.validation.max_resolved_components",
                minimum=1,
            ),
        )
        for name in (
            "enabled",
            "post_build_validation",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ConfigurationError(
                    f"generation.validation.{name} must be a boolean"
                )
        object.__setattr__(
            self,
            "samples",
            _integer(self.samples, "generation.validation.samples"),
        )
        object.__setattr__(
            self,
            "seed",
            _integer(self.seed, "generation.validation.seed", minimum=0),
        )
        object.__setattr__(
            self,
            "relative_tolerance",
            _finite_float(
                self.relative_tolerance,
                "generation.validation.relative_tolerance",
                minimum=0.0,
            ),
        )
        object.__setattr__(
            self,
            "absolute_tolerance",
            _finite_float(
                self.absolute_tolerance,
                "generation.validation.absolute_tolerance",
                minimum=0.0,
            ),
        )


@dataclass(frozen=True, slots=True)
class GenerationRelationDiscoveryConfig:
    """Opt-in, replayable current-relation discovery policy (off by default)."""

    mode: RelationDiscoveryMode = field(
        default=RelationDiscoveryMode.OFF,
        metadata=_setting("str", choices=tuple(RelationDiscoveryMode)),
    )
    precision_digits: int = field(default=96, metadata=_setting("int"))
    probe_count: int = field(default=4, metadata=_setting("int"))
    verification_probe_count: int = field(default=4, metadata=_setting("int"))
    relative_tolerance: float = field(default=1.0e-70, metadata=_setting("float"))
    absolute_tolerance: float = field(default=1.0e-80, metadata=_setting("float"))
    seed: int = field(default=0x5059414D, metadata=_setting("int"))

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "mode",
            _enum(
                self.mode,
                RelationDiscoveryMode,
                "generation.relation_discovery.mode",
            ),
        )
        object.__setattr__(
            self,
            "precision_digits",
            _integer(
                self.precision_digits,
                "generation.relation_discovery.precision_digits",
                minimum=80,
            ),
        )
        object.__setattr__(
            self,
            "probe_count",
            _integer(
                self.probe_count,
                "generation.relation_discovery.probe_count",
                minimum=2,
            ),
        )
        object.__setattr__(
            self,
            "verification_probe_count",
            _integer(
                self.verification_probe_count,
                "generation.relation_discovery.verification_probe_count",
                minimum=2,
            ),
        )
        object.__setattr__(
            self,
            "relative_tolerance",
            _finite_float(
                self.relative_tolerance,
                "generation.relation_discovery.relative_tolerance",
                minimum=0.0,
            ),
        )
        object.__setattr__(
            self,
            "absolute_tolerance",
            _finite_float(
                self.absolute_tolerance,
                "generation.relation_discovery.absolute_tolerance",
                minimum=0.0,
            ),
        )
        if any(
            value == 0.0 and math.copysign(1.0, value) < 0.0
            for value in (self.relative_tolerance, self.absolute_tolerance)
        ):
            raise ConfigurationError(
                "generation.relation_discovery tolerances cannot use negative zero"
            )
        if self.relative_tolerance == 0.0 and self.absolute_tolerance == 0.0:
            raise ConfigurationError(
                "generation.relation_discovery tolerances cannot both be zero"
            )
        object.__setattr__(
            self,
            "seed",
            _integer(
                self.seed,
                "generation.relation_discovery.seed",
                minimum=0,
            ),
        )


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    output: Path | None = field(default=None, metadata=_setting("path", nullable=True))
    mode: GenerationMode = field(
        default=GenerationMode.ERROR,
        metadata=_setting("str", choices=tuple(GenerationMode)),
    )
    workers: AutoInt = field(default="auto", metadata=_setting("auto_int"))
    emit_api_bundle: bool = field(default=True, metadata=_setting("bool"))
    # NLC/full recurrence: keep only the helicity-selector companion (no main
    # contracted-colour schedule); such processes evaluate one helicity per point.
    selector_only_full_colour: bool = field(default=False, metadata=_setting("bool"))
    # Full-colour flavour-union templates also get a pattern-resolved companion
    # (implied for union templates under selector_only_full_colour).
    pattern_resolved_companion: bool = field(default=False, metadata=_setting("bool"))
    # store per-process payloads and schedules in one payloads.pacbin
    pack_payloads: bool = field(default=False, metadata=_setting("bool"))
    # Particles (model names; a particle vetoes its antiparticle too) removed
    # from every tree vertex of one-loop generation
    # (Born, blocks, loop vertices and propagators, counterterm program);
    # counterterm terms whose loop content holds one are dropped.
    particle_veto: tuple[str, ...] = field(default=(), metadata=_setting("list_str"))
    # [U2]: lower the Levi-Civita counterterm cells that particle_veto keeps
    # from cancelling but that cancel without it (an anomalous veto, e.g. one
    # breaking a quark doublet); refused by default. Recorded in the artifact.
    allow_anomalous_veto: bool = field(default=False, metadata=_setting("bool"))
    # m-lit Q12 (DECISIONS 2026-11-08 22:34 (3)): run the generation-time
    # finiteness, Ward and Goldstone probes of loop-induced processes
    # (binary64, double-double where a binary64 probe fails or is refused);
    # off by default: the artifact and its values do not depend on them.
    loop_induced_probes: bool = field(default=False, metadata=_setting("bool"))
    # m-lit Q12: store a loop-induced process whose generation-time
    # finiteness or Ward probe failed (refused by default); the failure is
    # recorded in the artifact. Acts only when loop_induced_probes is on.
    allow_failed_probes: bool = field(default=False, metadata=_setting("bool"))
    # m-lit Q10 (LIT-R2): the stated failure probability of the exact
    # helicity-zero filter of loop-induced processes (that it drops a row
    # that is not an integrand zero); 0 drops nothing and skips the filter.
    helicity_filter_failure_probability: float = field(
        default=1e-12, metadata=_setting("float")
    )
    # M-LIT lit-fold (USER 2026-11-08 ~22:39, F1): fold the loop chains of a
    # loop-induced process whose numerators the exact test certifies
    # proportional (one dressing per group; a group that cancels exactly is
    # an exact zero), at helicity_filter_failure_probability (0 folds
    # nothing); on by default; off writes the unfolded plans.
    loop_induced_folding: bool = field(default=True, metadata=_setting("bool"))
    validation: GenerationValidationConfig = field(
        default_factory=GenerationValidationConfig, metadata=_section()
    )
    relation_discovery: GenerationRelationDiscoveryConfig = field(
        default_factory=GenerationRelationDiscoveryConfig,
        metadata=_section(),
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "output", _path(self.output, "generation.output"))
        object.__setattr__(
            self, "mode", _enum(self.mode, GenerationMode, "generation.mode")
        )
        object.__setattr__(
            self, "workers", _auto_integer(self.workers, "generation.workers")
        )
        if not isinstance(self.emit_api_bundle, bool):
            raise ConfigurationError("generation.emit_api_bundle must be a boolean")
        if not isinstance(self.selector_only_full_colour, bool):
            raise ConfigurationError(
                "generation.selector_only_full_colour must be a boolean"
            )
        if not isinstance(self.pattern_resolved_companion, bool):
            raise ConfigurationError(
                "generation.pattern_resolved_companion must be a boolean"
            )
        if not isinstance(self.pack_payloads, bool):
            raise ConfigurationError("generation.pack_payloads must be a boolean")
        object.__setattr__(
            self,
            "particle_veto",
            _tuple_of_strings(self.particle_veto, "generation.particle_veto"),
        )
        if not isinstance(self.allow_anomalous_veto, bool):
            raise ConfigurationError(
                "generation.allow_anomalous_veto must be a boolean"
            )
        if not isinstance(self.loop_induced_probes, bool):
            # The card's message too (``resolver``): one message per route.
            raise ConfigurationError(
                "generation.loop_induced_probes must be true or false"
            )
        if not isinstance(self.allow_failed_probes, bool):
            raise ConfigurationError("generation.allow_failed_probes must be a boolean")
        if not isinstance(self.loop_induced_folding, bool):
            raise ConfigurationError(
                "generation.loop_induced_folding must be true or false"
            )
        failure = _finite_float(
            self.helicity_filter_failure_probability,
            "generation.helicity_filter_failure_probability",
            minimum=0.0,
        )
        if failure >= 1:
            raise ConfigurationError(
                "generation.helicity_filter_failure_probability must be below 1"
            )
        object.__setattr__(self, "helicity_filter_failure_probability", failure)
        if self.allow_anomalous_veto and not self.particle_veto:
            raise ConfigurationError(
                "generation.allow_anomalous_veto requires generation.particle_veto"
            )
        if not isinstance(self.validation, GenerationValidationConfig):
            raise ConfigurationError(
                "generation.validation must be a GenerationValidationConfig"
            )
        if not isinstance(
            self.relation_discovery,
            GenerationRelationDiscoveryConfig,
        ):
            raise ConfigurationError(
                "generation.relation_discovery must be a "
                "GenerationRelationDiscoveryConfig"
            )


@dataclass(frozen=True, slots=True)
class EvaluatorOptimizationConfig:
    horner_iterations: int = field(default=10, metadata=_setting("int"))
    cpe_iterations: int | None = field(
        default=None, metadata=_setting("int", nullable=True)
    )
    cores: AutoInt = field(default="auto", metadata=_setting("auto_int"))
    max_horner_variables: int = field(default=1000, metadata=_setting("int"))
    max_common_pair_cache_entries: int = field(
        default=5_000_000, metadata=_setting("int")
    )
    max_common_pair_distance: int = field(default=1000, metadata=_setting("int"))
    collect_factors: AutoBool = field(default="auto", metadata=_setting("auto_bool"))

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "horner_iterations",
            _integer(
                self.horner_iterations,
                "evaluator.optimization.horner_iterations",
                minimum=0,
            ),
        )
        object.__setattr__(
            self,
            "cpe_iterations",
            _optional_integer(
                self.cpe_iterations,
                "evaluator.optimization.cpe_iterations",
                minimum=0,
            ),
        )
        object.__setattr__(
            self,
            "cores",
            _auto_integer(self.cores, "evaluator.optimization.cores"),
        )
        for name in (
            "max_horner_variables",
            "max_common_pair_cache_entries",
            "max_common_pair_distance",
        ):
            object.__setattr__(
                self,
                name,
                _integer(
                    getattr(self, name),
                    f"evaluator.optimization.{name}",
                    minimum=0,
                ),
            )
        object.__setattr__(
            self,
            "collect_factors",
            _auto_bool(self.collect_factors, "evaluator.optimization.collect_factors"),
        )


@dataclass(frozen=True, slots=True)
class JITConfig:
    optimization_level: Literal[0, 1, 2, 3] = field(
        default=2, metadata=_setting("int", choices=(0, 1, 2, 3))
    )
    compress: AutoBool = field(default="auto", metadata=_setting("auto_bool"))

    def __post_init__(self) -> None:
        if isinstance(self.optimization_level, bool) or not isinstance(
            self.optimization_level, int
        ):
            raise ConfigurationError(
                "evaluator.jit.optimization_level must be an integer"
            )
        _choice(
            self.optimization_level,
            (0, 1, 2, 3),
            "evaluator.jit.optimization_level",
        )
        object.__setattr__(
            self,
            "compress",
            _auto_bool(self.compress, "evaluator.jit.compress"),
        )


@dataclass(frozen=True, slots=True)
class CppConfig:
    optimization: str = field(default="O3", metadata=_setting("str"))
    compiler: str | None = field(default=None, metadata=_setting("str", nullable=True))
    native_arch: bool = field(default=False, metadata=_setting("bool"))
    extra_flags: tuple[str, ...] = field(default=(), metadata=_setting("list_str"))

    def __post_init__(self) -> None:
        if not isinstance(self.optimization, str) or not self.optimization:
            raise ConfigurationError(
                "evaluator.cpp.optimization must be a non-empty string"
            )
        if self.compiler is not None and not isinstance(self.compiler, str):
            raise ConfigurationError("evaluator.cpp.compiler must be a string or null")
        if not isinstance(self.native_arch, bool):
            raise ConfigurationError("evaluator.cpp.native_arch must be a boolean")
        extra_flags = _tuple_of_strings(self.extra_flags, "evaluator.cpp.extra_flags")
        unsupported = tuple(
            flag for flag in extra_flags if flag not in _PORTABLE_CPP_EXTRA_FLAGS
        )
        if unsupported:
            rendered = ", ".join(repr(flag) for flag in unsupported)
            allowed = ", ".join(sorted(_PORTABLE_CPP_EXTRA_FLAGS))
            raise ConfigurationError(
                "evaluator.cpp.extra_flags contains unsupported compiler arguments "
                f"({rendered}); arbitrary flags may introduce unrecorded target CPU "
                f"requirements. Allowed portable flags: {allowed}"
            )
        object.__setattr__(self, "extra_flags", extra_flags)


@dataclass(frozen=True, slots=True)
class EagerEvaluatorConfig:
    point_tile_size: int = field(default=1024, metadata=_setting("int"))
    # Soft batching target, not a cap on the workspace needed by one point.
    workspace_mib: int = field(default=256, metadata=_setting("int"))

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "point_tile_size",
            _integer(
                self.point_tile_size,
                "evaluator.eager.point_tile_size",
                minimum=1,
            ),
        )
        object.__setattr__(
            self,
            "workspace_mib",
            _integer(
                self.workspace_mib,
                "evaluator.eager.workspace_mib",
                minimum=1,
            ),
        )


@dataclass(frozen=True, slots=True)
class RecurrenceEvaluatorConfig:
    point_tile_size: int = field(default=1024, metadata=_setting("int"))
    # Soft batching target, not a cap on the workspace needed by one point.
    workspace_mib: int = field(default=256, metadata=_setting("int"))

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "point_tile_size",
            _integer(
                self.point_tile_size,
                "evaluator.recurrence.point_tile_size",
                minimum=1,
            ),
        )
        object.__setattr__(
            self,
            "workspace_mib",
            _integer(
                self.workspace_mib,
                "evaluator.recurrence.workspace_mib",
                minimum=1,
            ),
        )


@dataclass(frozen=True, slots=True)
class EvaluatorConfig:
    backend: EvaluatorBackend = field(
        default=EvaluatorBackend.JIT,
        metadata=_setting("str", choices=tuple(EvaluatorBackend)),
    )
    execution_mode: EvaluatorExecutionMode = field(
        default=EvaluatorExecutionMode.AUTO,
        metadata=_setting("str", choices=tuple(EvaluatorExecutionMode)),
    )
    batch_size: int = field(default=128, metadata=_setting("int"))
    output_chunk_size: int | None = field(
        default=512, metadata=_setting("int", nullable=True)
    )
    optimization: EvaluatorOptimizationConfig = field(
        default_factory=EvaluatorOptimizationConfig, metadata=_section()
    )
    jit: JITConfig = field(default_factory=JITConfig, metadata=_section())
    cpp: CppConfig = field(default_factory=CppConfig, metadata=_section())
    eager: EagerEvaluatorConfig = field(
        default_factory=EagerEvaluatorConfig, metadata=_section()
    )
    recurrence: RecurrenceEvaluatorConfig = field(
        default_factory=RecurrenceEvaluatorConfig, metadata=_section()
    )

    @property
    def resolved_jit_compress(self) -> bool:
        """Use compressed code for compiled O2, preserving explicit choices."""

        if self.jit.compress != "auto":
            return self.jit.compress
        return (
            self.backend is EvaluatorBackend.JIT
            and self.execution_mode is EvaluatorExecutionMode.COMPILED
            and self.jit.optimization_level == 2
        )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "backend",
            _enum(self.backend, EvaluatorBackend, "evaluator.backend"),
        )
        object.__setattr__(
            self,
            "execution_mode",
            _enum(
                self.execution_mode,
                EvaluatorExecutionMode,
                "evaluator.execution_mode",
            ),
        )
        object.__setattr__(
            self, "batch_size", _integer(self.batch_size, "evaluator.batch_size")
        )
        object.__setattr__(
            self,
            "output_chunk_size",
            _optional_integer(
                self.output_chunk_size, "evaluator.output_chunk_size", minimum=1
            ),
        )
        if not isinstance(self.optimization, EvaluatorOptimizationConfig):
            raise ConfigurationError(
                "evaluator.optimization must be an EvaluatorOptimizationConfig"
            )
        if not isinstance(self.jit, JITConfig):
            raise ConfigurationError("evaluator.jit must be a JITConfig")
        if not isinstance(self.cpp, CppConfig):
            raise ConfigurationError("evaluator.cpp must be a CppConfig")
        if not isinstance(self.eager, EagerEvaluatorConfig):
            raise ConfigurationError("evaluator.eager must be an EagerEvaluatorConfig")
        if not isinstance(self.recurrence, RecurrenceEvaluatorConfig):
            raise ConfigurationError(
                "evaluator.recurrence must be a RecurrenceEvaluatorConfig"
            )


@dataclass(frozen=True, slots=True)
class EvaluationStabilityConfig:
    """The removed precision-rescue policy: only its defaults are accepted.

    The rescue (``higher`` carriers, tolerances, ``verify_successful``) was
    served only by the removed legacy one-loop engine; v2 loop runtimes return
    stability estimates (``evaluation.stability_checks``) and leave precision
    escalation to the caller. The section stays so that stored configurations
    with its defaults still resolve; any other value is refused with the reason.
    """

    higher: tuple[str, ...] = field(default=(), metadata=_setting("list_str"))
    relative_tolerance: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )
    absolute_tolerance: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )
    verify_successful: bool = field(default=False, metadata=_setting("bool"))

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "higher",
            _tuple_of_strings(self.higher, "evaluation.stability.higher"),
        )
        if (
            self.higher
            or self.relative_tolerance is not None
            or self.absolute_tolerance is not None
            or self.verify_successful is not False
        ):
            raise ConfigurationError(EVALUATION_STABILITY_REMOVED)


@dataclass(frozen=True, slots=True)
class EvaluationStabilityChecksConfig:
    """Stability checks of v2 virtual evaluations (requirements addendum C)."""

    rotations: tuple[str, ...] = field(default=(), metadata=_setting("list_str"))
    rotation_count: int = field(default=0, metadata=_setting("int"))
    reduction_direction: bool = field(default=False, metadata=_setting("bool"))
    # The reduction-direction check at rescaled inputs (master integrals
    # evaluated again); requires reduction_direction.
    rescaled: bool = field(default=False, metadata=_setting("bool"))
    # The weight of a loop-induced estimate's first-order floor term
    # (``VirtualStabilityChecks.floor_weight``; None: the process's default,
    # by its highest-point loop).
    floor_weight: float | None = field(
        default=None, metadata=_setting("float", nullable=True)
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "rotations",
            _tuple_of_strings(self.rotations, "evaluation.stability_checks.rotations"),
        )
        if self.floor_weight is not None:
            from pyamplicol.loops.v2.stability import checked_floor_weight

            try:
                weight = checked_floor_weight(self.floor_weight)
            except (TypeError, ValueError):
                raise ConfigurationError(
                    "evaluation.stability_checks.floor_weight must be a finite "
                    "non-negative number"
                ) from None
            object.__setattr__(self, "floor_weight", weight)
        _integer(
            self.rotation_count, "evaluation.stability_checks.rotation_count", minimum=0
        )
        for name in ("reduction_direction", "rescaled"):
            if type(getattr(self, name)) is not bool:
                raise ConfigurationError(
                    f"evaluation.stability_checks.{name} must be a boolean"
                )
        self.to_checks()

    def to_checks(self) -> VirtualStabilityChecks | None:
        """The requested checks, or None when neither a check nor a floor
        weight is requested: a floor weight alone gives checks that run
        nothing but carry the weight to every estimate the evaluation forms
        (the best-effort pass's recommended checks, a rescue's levels)."""
        from pyamplicol.api.virtual_results import VirtualStabilityChecks

        if self.rotations and self.rotation_count:
            raise ConfigurationError(
                "evaluation.stability_checks takes rotations or rotation_count"
            )
        try:
            checks = VirtualStabilityChecks(
                self.rotations or self.rotation_count,
                self.reduction_direction,
                self.rescaled,
                floor_weight=self.floor_weight,
            )
        except (TypeError, ValueError, ZeroDivisionError) as error:
            raise ConfigurationError(f"evaluation.stability_checks: {error}") from error
        return checks if checks.enabled or self.floor_weight is not None else None


@dataclass(frozen=True, slots=True)
class EvaluationPhaseSpaceConfig:
    """The flat phase-space points ``evaluate`` and ``profile`` draw when no
    ``evaluation.momenta`` file is given (``cli.flat_points``): ``points``
    of them from ``seed`` (point i from seed + i), flat (RAMBO on diet) in the
    centre-of-mass frame of a 2 -> n scattering at ``sqrt_s`` (None: the
    generation's convention on the bound masses,
    ``generation.validation.default_sqrt_s``) or in the rest frame of a
    decaying particle (1 -> n, at its mass), with the external masses the
    loaded runtime binds, within ``cuts`` (also ``check``'s)."""

    points: int = field(default=2, metadata=_setting("int"))
    seed: int = field(default=1, metadata=_setting("int"))
    sqrt_s: float | None = field(
        default=None, metadata=_setting("float", nullable=True)
    )
    # Cuts by rejection (``generation.phase_space_cuts``; None: no cut) on the
    # massless partons, photons and charged leptons of the final state: the
    # least transverse momentum and the least distance Delta R of every pair
    # (0 as None, but ``check ARTIFACT`` takes a None from the artifact). A
    # point is the first of its attempts that passes, at most
    # ``cut_attempts`` of them (None: ``phase_space_cuts.DEFAULT_ATTEMPTS``).
    pt_min: float | None = field(
        default=None, metadata=_setting("float", nullable=True)
    )
    delta_r_min: float | None = field(
        default=None, metadata=_setting("float", nullable=True)
    )
    cut_attempts: int | None = field(
        default=None, metadata=_setting("int", nullable=True)
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "points", _integer(self.points, "evaluation.phase_space.points")
        )
        object.__setattr__(
            self,
            "cut_attempts",
            _optional_integer(
                self.cut_attempts, "evaluation.phase_space.cut_attempts", minimum=1
            ),
        )
        for name in ("pt_min", "delta_r_min"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    _finite_float(value, f"evaluation.phase_space.{name}", minimum=0.0),
                )
        object.__setattr__(
            self,
            "seed",
            _integer(self.seed, "evaluation.phase_space.seed", minimum=0),
        )
        if self.sqrt_s is not None:
            object.__setattr__(
                self,
                "sqrt_s",
                _finite_float(
                    self.sqrt_s,
                    "evaluation.phase_space.sqrt_s",
                    minimum=0.0,
                    exclusive=True,
                ),
            )

    @property
    def cuts(self) -> PhaseSpaceCuts:
        from ..generation.phase_space_cuts import PhaseSpaceCuts

        return PhaseSpaceCuts(self.pt_min, self.delta_r_min, self.cut_attempts)


# The largest decimal digit count of a carrier (the native u32).
_MAX_DIGITS = 2**32 - 1


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    artifact: Path | None = field(
        default=None, metadata=_setting("path", nullable=True)
    )
    process: str | None = field(default=None, metadata=_setting("str", nullable=True))
    # Decimal digits; None (unset) is the carrier's default: binary64's 16,
    # or with ``arithmetic = "arbitrary"`` on a virtual artifact the default
    # arbitrary-precision digits (500, ``loops.v2.reduction.
    # default_arbitrary_digits``). A number given is never overridden.
    precision: int | None = field(default=None, metadata=_setting("int", nullable=True))
    arithmetic: Literal["double", "double-double", "arbitrary"] | None = field(
        default=None,
        metadata=_setting(
            "str", nullable=True, choices=("double", "double-double", "arbitrary")
        ),
    )
    mu_r2: str | None = field(default=None, metadata=_setting("str", nullable=True))
    mu_r2_file: Path | None = field(
        default=None, metadata=_setting("path", nullable=True)
    )
    resolved: bool = field(default=False, metadata=_setting("bool"))
    orders: bool = field(default=False, metadata=_setting("bool"))
    correlated_requests: Path | None = field(
        default=None, metadata=_setting("path", nullable=True)
    )
    on_failure: Literal["best-effort", "return", "raise"] | None = field(
        default=None, metadata=_setting("str", nullable=True, choices=ON_FAILURE)
    )
    stability: EvaluationStabilityConfig = field(
        default_factory=EvaluationStabilityConfig, metadata=_section()
    )
    poles: PoleSelection = field(
        default=PoleSelection.ALL,
        metadata=_setting("str", choices=tuple(PoleSelection)),
    )
    # The runtime override of the artifact's reduction backend (None: the
    # artifact's generation default; ``ReductionBackend``).
    reduction: ReductionBackend | None = field(
        default=None,
        metadata=_setting("str", nullable=True, choices=tuple(ReductionBackend)),
    )
    # The target accuracy of TIRust's reductions (``reduction_target``; None:
    # the default, 1e-5 relative per point).
    reduction_target: float | None = field(
        default=None, metadata=_setting("float", nullable=True)
    )
    # The unchecked reduction setting (``reduction_unchecked``; m-lit
    # lit-unchecked): true drops the reduction backends' own acceptance and
    # refusal checks; false, the default, keeps them.
    reduction_unchecked: bool = field(default=False, metadata=_setting("bool"))
    # The lane rescue (``lane_rescue``; USER 2026-11-18): true (the default)
    # reduces a refused reduction lane again in a higher carrier (checked and
    # unchecked mode alike); false leaves it to fail its point.
    lane_rescue: bool = field(default=True, metadata=_setting("bool"))
    # The native threads of the runtime's load and of its evaluations
    # (``Runtime.load(threads=)``, the CLI's ``--threads``, the SDKs'
    # ``rusticol_virtual_set_threads``; USER 2026-11-19): every native pool
    # of the runtime at that many threads, clamped to the cores the process
    # may use (the native ``effective_threads``). None (the default): rayon's rule,
    # ``RAYON_NUM_THREADS`` else every core, as before the option.
    threads: int | None = field(default=None, metadata=_setting("int", nullable=True))
    # The kinematics improvement of the input points (m-lit lit-psimprove;
    # ``pyamplicol.kinematics``): "z-shift" (MadLoop's ImprovePSPoint 2 with
    # its fallback to 1, finished by the projection where MadLoop leaves the
    # point inexact), "rescaling" (ImprovePSPoint 1), "projection" (the
    # frame-independent minimal-norm projection) or "off"; None: the native
    # default (MadLoop's, "z-shift"). It applies above binary64; binary64
    # evaluations only with ``kinematics_improvement_binary64`` (None: the
    # native default, off).
    kinematics_improvement: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )
    kinematics_improvement_binary64: bool | None = field(
        default=None, metadata=_setting("bool", nullable=True)
    )
    stability_checks: EvaluationStabilityChecksConfig = field(
        default_factory=EvaluationStabilityChecksConfig, metadata=_section()
    )
    helicity_ids: tuple[str, ...] = field(default=(), metadata=_setting("list_str"))
    color_flow_ids: tuple[str, ...] = field(default=(), metadata=_setting("list_str"))
    model_parameters: Path | None = field(
        default=None, metadata=_setting("path", nullable=True)
    )
    momenta: Path | None = field(default=None, metadata=_setting("path", nullable=True))
    # The flat points drawn without ``momenta`` (``EvaluationPhaseSpaceConfig``).
    phase_space: EvaluationPhaseSpaceConfig = field(
        default_factory=EvaluationPhaseSpaceConfig, metadata=_section()
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "artifact", _path(self.artifact, "evaluation.artifact")
        )
        if self.process is not None and not isinstance(self.process, str):
            raise ConfigurationError("evaluation.process must be a string or null")
        object.__setattr__(
            self,
            "precision",
            _optional_integer(self.precision, "evaluation.precision", minimum=1),
        )
        if self.precision is not None and self.precision > _MAX_DIGITS:
            # The native carriers' digit count is an unsigned 32-bit integer
            # (the SDKs' and the runtime-options reader's limit, one text).
            raise ConfigurationError(
                f"evaluation.precision must be at most {_MAX_DIGITS}; "
                f"got {self.precision}"
            )
        if self.arithmetic is not None and (
            not isinstance(self.arithmetic, str)
            or self.arithmetic not in {"double", "double-double", "arbitrary"}
        ):
            raise ConfigurationError("evaluation.arithmetic has an unknown carrier")
        if self.mu_r2 is not None and (
            not isinstance(self.mu_r2, str) or not self.mu_r2.strip()
        ):
            raise ConfigurationError("evaluation.mu_r2 must be nonempty exact text")
        object.__setattr__(
            self, "mu_r2_file", _path(self.mu_r2_file, "evaluation.mu_r2_file")
        )
        if self.mu_r2 is not None and self.mu_r2_file is not None:
            raise ConfigurationError(
                "evaluation.mu_r2 and evaluation.mu_r2_file are mutually exclusive"
            )
        if not isinstance(self.resolved, bool):
            raise ConfigurationError("evaluation.resolved must be a boolean")
        if not isinstance(self.orders, bool):
            raise ConfigurationError("evaluation.orders must be a boolean")
        if self.orders and self.resolved:
            raise ConfigurationError(
                "evaluation.orders and evaluation.resolved are mutually exclusive"
            )
        object.__setattr__(
            self,
            "correlated_requests",
            _path(self.correlated_requests, "evaluation.correlated_requests"),
        )
        if self.on_failure is not None and self.on_failure not in ON_FAILURE:
            raise ConfigurationError(
                "evaluation.on_failure must be 'best-effort', 'return' or 'raise'"
            )
        if not isinstance(self.stability, EvaluationStabilityConfig):
            raise ConfigurationError(
                "evaluation.stability must be an EvaluationStabilityConfig"
            )
        object.__setattr__(
            self, "poles", _enum(self.poles, PoleSelection, "evaluation.poles")
        )
        if self.reduction is not None:
            object.__setattr__(
                self,
                "reduction",
                _enum(self.reduction, ReductionBackend, "evaluation.reduction"),
            )
        if self.reduction_target is not None:
            try:
                target = reduction_target(self.reduction_target)
            except ValueError as exc:
                raise ConfigurationError(f"evaluation.reduction_target: {exc}") from exc
            object.__setattr__(self, "reduction_target", target)
        try:
            reduction_unchecked(self.reduction_unchecked)
        except ValueError as exc:
            raise ConfigurationError(f"evaluation.reduction_unchecked: {exc}") from exc
        try:
            lane_rescue(self.lane_rescue)
        except ValueError as exc:
            raise ConfigurationError(f"evaluation.lane_rescue: {exc}") from exc
        object.__setattr__(
            self,
            "threads",
            _optional_integer(self.threads, "evaluation.threads", minimum=1),
        )
        if self.kinematics_improvement is not None:
            from pyamplicol import kinematics

            try:
                kinematics.setting_value(self.kinematics_improvement)
            except ValueError as exc:
                raise ConfigurationError(
                    f"evaluation.kinematics_improvement: {exc}"
                ) from exc
        if self.kinematics_improvement_binary64 is not None and not isinstance(
            self.kinematics_improvement_binary64, bool
        ):
            from pyamplicol import kinematics

            raise ConfigurationError(
                "evaluation.kinematics_improvement_binary64: "
                + kinematics.policy()["binary64_refusal"]
            )
        if not isinstance(self.stability_checks, EvaluationStabilityChecksConfig):
            raise ConfigurationError(
                "evaluation.stability_checks must be an EvaluationStabilityChecksConfig"
            )
        object.__setattr__(
            self,
            "helicity_ids",
            _tuple_of_strings(self.helicity_ids, "evaluation.helicity_ids"),
        )
        object.__setattr__(
            self,
            "color_flow_ids",
            _tuple_of_strings(self.color_flow_ids, "evaluation.color_flow_ids"),
        )
        if self.correlated_requests is not None and (
            self.resolved or self.color_flow_ids
        ):
            raise ConfigurationError(
                "evaluation.correlated_requests cannot combine with resolved "
                "or color_flow_ids"
            )
        object.__setattr__(
            self,
            "model_parameters",
            _path(self.model_parameters, "evaluation.model_parameters"),
        )
        object.__setattr__(self, "momenta", _path(self.momenta, "evaluation.momenta"))


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    # The counts a loop profile may choose from its time budget when they
    # are left at their defaults (``DefaultInt``, ``is_default``).
    target_runtime: float = field(
        default=DefaultFloat(10.0), metadata=_setting("float")
    )
    batch_size: int = field(default=DefaultInt(128), metadata=_setting("int"))
    precision: int = field(default=16, metadata=_setting("int"))
    warmup_runs: int = field(default=DefaultInt(2), metadata=_setting("int"))
    minimum_samples: int = field(default=DefaultInt(5), metadata=_setting("int"))
    helicity_ids: tuple[str, ...] = field(default=(), metadata=_setting("list_str"))
    color_flow_ids: tuple[str, ...] = field(default=(), metadata=_setting("list_str"))
    # Loop artifacts (``pyamplicol profile --runtime / --stability``): what
    # the profile measures (neither set: the runtime only) and the number of
    # flat points of the stability statistics (drawn as
    # ``evaluation.phase_space`` sets: its seed and energy).
    runtime: bool = field(default=False, metadata=_setting("bool"))
    stability: bool = field(default=False, metadata=_setting("bool"))
    stability_points: int = field(default=DefaultInt(1000), metadata=_setting("int"))
    # The worker processes of the stability run (``--n_core``): capped by
    # the usable cores; 1 runs it in-process. The result does not depend on
    # it. The runtime timing always runs on one core (one process, every
    # native pool at one thread).
    n_core: int = field(default=DefaultInt(10), metadata=_setting("int"))
    # The reference ("ground truth") of a loop profile (``--ground-truth``):
    # "double-double" or "arbitrary[:DIGITS]" (decimal digits; without them
    # the default arbitrary-precision digits, 500), "dd" and "arb"
    # accepted; read by both tables (``loop_profile.ground_truth``).
    ground_truth: str = field(
        default=DefaultStr("double-double"), metadata=_setting("str")
    )
    # The precisions whose stability the stability run measures
    # (``--measured-precisions``), each its own pair of tables in this
    # order: binary64 (the default, ``DEFAULT_MEASURED_PRECISIONS``) and
    # the reference precisions up to the ground truth's (the ground truth's
    # own: its estimates only); "dd", "arb[:DIGITS]", "double", "b64"
    # accepted.
    measured_precisions: tuple[str, ...] = field(
        default=DEFAULT_MEASURED_PRECISIONS, metadata=_setting("list_str")
    )
    # The runtime timing of a loop profile in the checked mode (``--checked``):
    # the backends' own acceptance checks, a refused point served best-effort
    # and the default backend as "auto". False (the default): one fully
    # optimistic pass per point, the backend's unchecked reduction alone.
    checked: bool = field(default=False, metadata=_setting("bool"))
    # The wall time the whole loop profile aims at (``--completion-time``;
    # seconds, or a text such as "10m"); it overrules every count. None:
    # the counts given, else the default budgets (``loop_profile``).
    completion_time: float | None = field(
        default=None, metadata=_setting("duration", nullable=True)
    )
    # Where the stability run writes every sample's record (one JSON file;
    # ``--samples-output``); the profile's --json then names it instead of
    # holding them. None: the records are in --json only.
    samples_output: Path | None = field(
        default=None, metadata=_setting("path", nullable=True)
    )
    # The native threads of the runtime timing's evaluation calls
    # (``--runtime-threads``): its process's pools at that many threads, the
    # calls still one at a time. 1 (default): the time per point of one
    # core, a Monte Carlo worker's. The stability workers stay at one
    # thread each (``n_core`` is their count).
    runtime_threads: int = field(default=1, metadata=_setting("int"))
    # Whether a loop profile times every reduction backend
    # (``--all-backends``): None (the default) times every one unless the
    # process's default backend alone exceeds the runtime budget at its
    # minimal counts (then the default only, ``loop_profile``); True every
    # one whatever the budget; False the default only.
    all_backends: bool | None = field(
        default=None, metadata=_setting("bool", nullable=True)
    )

    def __post_init__(self) -> None:
        for name in ("runtime", "stability", "checked"):
            if type(getattr(self, name)) is not bool:
                raise ConfigurationError(f"benchmark.{name} must be a boolean")
        if (
            isinstance(self.runtime_threads, bool)
            or not isinstance(self.runtime_threads, int)
            or self.runtime_threads < 1
        ):
            raise ConfigurationError(
                "benchmark.runtime_threads must be a positive thread count "
                "(1: one core, the default)"
            )
        truth = _ground_truth(self.ground_truth)
        object.__setattr__(
            self,
            "ground_truth",
            DefaultStr(truth) if isinstance(self.ground_truth, DefaultStr) else truth,
        )
        object.__setattr__(
            self,
            "measured_precisions",
            _measured_precisions(self.measured_precisions),
        )
        if self.all_backends is not None and type(self.all_backends) is not bool:
            raise ConfigurationError("benchmark.all_backends must be a boolean")
        if self.completion_time is not None:
            object.__setattr__(
                self, "completion_time", parse_duration(self.completion_time)
            )
        object.__setattr__(
            self,
            "stability_points",
            _integer(self.stability_points, "benchmark.stability_points"),
        )
        object.__setattr__(self, "n_core", _integer(self.n_core, "benchmark.n_core"))
        object.__setattr__(
            self,
            "target_runtime",
            (DefaultFloat if is_default(self.target_runtime) else float)(
                _finite_float(
                    self.target_runtime,
                    "benchmark.target_runtime",
                    minimum=0.0,
                    exclusive=True,
                )
            ),
        )
        object.__setattr__(
            self, "batch_size", _integer(self.batch_size, "benchmark.batch_size")
        )
        object.__setattr__(
            self, "precision", _integer(self.precision, "benchmark.precision")
        )
        object.__setattr__(
            self,
            "warmup_runs",
            _integer(self.warmup_runs, "benchmark.warmup_runs", minimum=0),
        )
        object.__setattr__(
            self,
            "minimum_samples",
            _integer(self.minimum_samples, "benchmark.minimum_samples"),
        )
        object.__setattr__(
            self,
            "helicity_ids",
            _tuple_of_strings(self.helicity_ids, "benchmark.helicity_ids"),
        )
        object.__setattr__(
            self,
            "color_flow_ids",
            _tuple_of_strings(self.color_flow_ids, "benchmark.color_flow_ids"),
        )


@dataclass(frozen=True, slots=True)
class CheckConfig:
    """``pyamplicol check`` (the ``check`` action): the seeded phase-space
    points per process (``points``, ``seed``: None takes
    ``generation.validation.seed``), the carriers (``precision``) and the
    model source the request is regenerated from (``model``: None takes
    ``model.source``, or for an artifact the source its
    ``config/effective.toml`` records; resolved as ``model.source``) and the
    centre-of-mass energy of a scattering's points (``sqrt_s``, in the
    model's mass unit: None keeps the generation's validation convention,
    ``generation.validation._build_particles``) and the digit count of the
    auto ladder's arbitrary-precision rung (``arbitrary_digits``: None
    derives it per row from the double-double shortfall, ``loops.v2.checks.
    rung_digits``; it needs ``precision`` auto) and the tolerance K of every
    check row (``tolerance``: a row passes iff R < K S, ``loops.v2.checks.
    threshold``; None takes the run's requested relative accuracy
    ``evaluation.reduction_target``, whose default is the native policy's
    target; the generation-time probes read it too)."""

    points: int = field(default=3, metadata=_setting("int"))
    seed: int | None = field(default=None, metadata=_setting("int", nullable=True))
    precision: CheckPrecision = field(
        default=CheckPrecision.AUTO,
        metadata=_setting("str", choices=tuple(CheckPrecision)),
    )
    model: str | None = field(default=None, metadata=_setting("str", nullable=True))
    sqrt_s: float | None = field(
        default=None, metadata=_setting("float", nullable=True)
    )
    arbitrary_digits: int | None = field(
        default=None, metadata=_setting("int", nullable=True)
    )
    tolerance: float | None = field(
        default=None, metadata=_setting("float", nullable=True)
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "points", _integer(self.points, "check.points"))
        if self.tolerance is not None:
            object.__setattr__(
                self,
                "tolerance",
                _finite_float(
                    self.tolerance, "check.tolerance", minimum=0.0, exclusive=True
                ),
            )
        object.__setattr__(
            self,
            "arbitrary_digits",
            _optional_integer(
                self.arbitrary_digits, "check.arbitrary_digits", minimum=1
            ),
        )
        if self.sqrt_s is not None:
            object.__setattr__(
                self,
                "sqrt_s",
                _finite_float(self.sqrt_s, "check.sqrt_s", minimum=0.0, exclusive=True),
            )
        object.__setattr__(
            self, "seed", _optional_integer(self.seed, "check.seed", minimum=0)
        )
        object.__setattr__(
            self,
            "precision",
            _enum(self.precision, CheckPrecision, "check.precision"),
        )
        if self.arbitrary_digits is not None and self.precision is not (
            CheckPrecision.AUTO
        ):
            raise ConfigurationError(
                "check.arbitrary_digits sets the arbitrary-precision rung of the "
                "auto ladder; check.precision must be auto"
            )
        if self.model is not None and (
            not isinstance(self.model, str) or not self.model
        ):
            raise ConfigurationError("check.model must be a non-empty string or null")


@dataclass(frozen=True, slots=True)
class OutputConfig:
    format: OutputFormat = field(
        default=OutputFormat.HUMAN,
        metadata=_setting("str", choices=tuple(OutputFormat)),
    )
    color: ColorMode = field(
        default=ColorMode.AUTO,
        metadata=_setting("str", choices=tuple(ColorMode)),
    )
    progress: ProgressMode = field(
        default=ProgressMode.AUTO,
        metadata=_setting("str", choices=tuple(ProgressMode)),
    )
    # The CLI's logger records (warnings and errors by default; its notices
    # show as short lines, ``reporting.logging.notice``).
    log_level: LogLevel = field(
        default=LogLevel.WARNING,
        metadata=_setting("str", choices=tuple(LogLevel)),
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "format", _enum(self.format, OutputFormat, "output.format")
        )
        object.__setattr__(self, "color", _enum(self.color, ColorMode, "output.color"))
        object.__setattr__(
            self, "progress", _enum(self.progress, ProgressMode, "output.progress")
        )
        object.__setattr__(
            self, "log_level", _enum(self.log_level, LogLevel, "output.log_level")
        )


@dataclass(frozen=True, slots=True)
class SymbolicaConfig:
    suggest_license: bool = field(default=True, metadata=_setting("bool"))

    def __post_init__(self) -> None:
        if not isinstance(self.suggest_license, bool):
            raise ConfigurationError("symbolica.suggest_license must be a boolean")


@dataclass(frozen=True, slots=True)
class LoopSchemeConfig:
    dimensional_regularization: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )
    external_states: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )
    gamma5: str | None = field(default=None, metadata=_setting("str", nullable=True))
    renormalization: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )
    mass_scheme: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )
    finite_restoration: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )
    model_convention: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ConfigurationError(
                    f"loop.model.scheme.{name} must be a nonempty string or null"
                )

    @property
    def supplied(self) -> bool:
        return any(
            getattr(self, name) is not None for name in self.__dataclass_fields__
        )

    def to_declaration(self) -> LoopSchemeDeclaration:
        from pyamplicol.models.loop_declaration import LoopSchemeDeclaration

        values = {name: getattr(self, name) for name in self.__dataclass_fields__}
        missing = [name for name, value in values.items() if value is None]
        if missing:
            raise ConfigurationError(
                "loop.model.scheme requires explicit " + ", ".join(missing)
            )
        return LoopSchemeDeclaration.from_dict(values)


@dataclass(frozen=True, slots=True)
class LoopModelConfig:
    """A complete explicit override of the model's NLO declaration, if supplied."""

    loop_coupling_orders: tuple[str, ...] | None = field(
        default=None, metadata=_setting("list_str", nullable=True)
    )
    uv_complete: bool | None = field(
        default=None, metadata=_setting("bool", nullable=True)
    )
    model_r2_complete: bool | None = field(
        default=None, metadata=_setting("bool", nullable=True)
    )
    scheme: LoopSchemeConfig = field(
        default_factory=LoopSchemeConfig, metadata=_section()
    )

    def __post_init__(self) -> None:
        if not isinstance(self.scheme, LoopSchemeConfig):
            raise ConfigurationError("loop.model.scheme must be a LoopSchemeConfig")
        if self.loop_coupling_orders is not None:
            values = self.loop_coupling_orders
            if (
                isinstance(values, (str, bytes))
                or not isinstance(values, Sequence)
                or not values
                or any(
                    not isinstance(value, str) or not value.strip() for value in values
                )
            ):
                raise ConfigurationError(
                    "loop.model.loop_coupling_orders must be a nonempty string sequence"
                )
            object.__setattr__(self, "loop_coupling_orders", tuple(sorted(set(values))))
        for name in ("uv_complete", "model_r2_complete"):
            if getattr(self, name) is not None and not isinstance(
                getattr(self, name), bool
            ):
                raise ConfigurationError(f"loop.model.{name} must be a boolean or null")
        self.to_declaration()

    @property
    def mass_scheme_only(self) -> bool:
        """Whether only ``[loop.model.scheme] mass_scheme`` is set: it then
        selects the mass scheme of the model's own (source or shipped)
        declaration, MadLoop's ``set complex_mass_scheme True``
        (``generation.loop_service``), instead of a whole override."""

        return (
            self.loop_coupling_orders is None
            and self.uv_complete is None
            and self.model_r2_complete is None
            and self.scheme.mass_scheme is not None
            and all(
                getattr(self.scheme, name) is None
                for name in self.scheme.__dataclass_fields__
                if name != "mass_scheme"
            )
        )

    def to_declaration(self) -> LoopModelDeclaration | None:
        from pyamplicol.models.loop_declaration import LoopModelDeclaration

        if (
            self.loop_coupling_orders is None
            and self.uv_complete is None
            and self.model_r2_complete is None
            and not self.scheme.supplied
        ) or self.mass_scheme_only:
            return None
        if (
            self.loop_coupling_orders is None
            or self.uv_complete is None
            or self.model_r2_complete is None
        ):
            raise ConfigurationError(
                "loop.model requires explicit loop_coupling_orders, uv_complete "
                "and model_r2_complete; partial declarations are not merged "
                "with source metadata"
            )
        return LoopModelDeclaration(
            scheme=self.scheme.to_declaration(),
            loop_coupling_orders=self.loop_coupling_orders,
            uv_complete=self.uv_complete,
            model_r2_complete=self.model_r2_complete,
        )


@dataclass(frozen=True, slots=True)
class LoopPreparationConfig:
    """An explicit whole override; None on LoopConfig means source inheritance."""

    compatibility: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )
    covariant_multiplets: Mapping[str, tuple[int, ...]] = field(
        default_factory=dict,
        metadata=_setting("map_list_int", dynamic_kind="list_int"),
    )
    fixed_parameters: Mapping[str, str | tuple[str, str]] = field(
        default_factory=dict,
        metadata=_setting("map_exact_scalar", dynamic_kind="exact_scalar"),
    )

    def __post_init__(self) -> None:
        try:
            prepared = self.to_preparation()
        except (TypeError, ValueError, DecimalException) as error:
            raise ConfigurationError(f"loop.preparation: {error}") from error
        object.__setattr__(
            self,
            "covariant_multiplets",
            MappingProxyType(
                {
                    str(pdg): partners
                    for pdg, partners in prepared.covariant_multiplets.items()
                }
            ),
        )
        object.__setattr__(self, "fixed_parameters", prepared.fixed_parameters)

    def to_preparation(self) -> LoopPreparation:
        from pyamplicol.models.loop_preparation import LoopPreparation

        return LoopPreparation(
            self.compatibility,
            {key: value for key, value in self.covariant_multiplets.items()},
            self.fixed_parameters,
        )


@dataclass(frozen=True, slots=True)
class LoopConfig:
    r2_strategy: R2Strategy = field(
        default=R2Strategy.AUTO, metadata=_setting("str", choices=tuple(R2Strategy))
    )
    # The generation default of the reduction backend (``ReductionBackend``),
    # recorded in the artifact when not ``auto``; evaluations override it
    # (``evaluation.reduction``).
    reduction: ReductionBackend = field(
        default=ReductionBackend.AUTO,
        metadata=_setting("str", choices=tuple(ReductionBackend)),
    )
    model: LoopModelConfig = field(default_factory=LoopModelConfig, metadata=_section())
    preparation: LoopPreparationConfig | None = field(default=None, metadata=_section())
    # External states' widths (``loops.external_widths``): "model" (the
    # default) keeps the model's widths, "zero" fixes the width parameter of
    # every external particle of the request to zero (stable external
    # states) unless ``preparation.fixed_parameters`` names it.
    external_widths: str = field(
        default="model", metadata=_setting("str", choices=("model", "zero"))
    )
    # The v2 engine's alpha_s parameter of the QCD IR-pole prediction (an
    # adjustable external model parameter); None: the unique SLHA SMINPUTS 3
    # one, else no QCD pole prediction.
    alpha_s_parameter: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )
    # The on-shell external photons that couple with alpha(0) in requests
    # with the electromagnetic correction (MG5_aMC's ``!a!`` tags; the v2
    # ``SliceRequest.external_photons``): "final" (final-state photons,
    # isolated photons), "all", "none", or a list of 1-based leg labels
    # (initial legs allowed).
    external_photons: str | tuple[int, ...] = field(
        default="final",
        metadata=_setting("choice_or_list_int", choices=("final", "all", "none")),
    )
    # The tagged photons' conversion counterterm and adjustable 1/alpha(0)
    # parameter (``SliceRequest.alpha0_conversion`` / ``alpha0_inverse``):
    # MG5_aMC's eCoup_DGmua0_UV_EW and the unique adjustable SLHA SMINPUTS 1
    # parameter by default.
    alpha0_conversion_parameter: str = field(
        default="eCoup_DGmua0_UV_EW", metadata=_setting("str")
    )
    alpha0_inverse_parameter: str | None = field(
        default=None, metadata=_setting("str", nullable=True)
    )

    def __new__(cls, *args: object, **kwargs: object) -> LoopConfig:
        # The removed engine switch is refused with its reason, as in TOML,
        # overrides and the CLI (``config.resolver``).
        if "engine" in kwargs:
            raise ConfigurationError(LOOP_ENGINE_REMOVED)
        return object.__new__(cls)

    def __post_init__(self) -> None:
        if not isinstance(self.model, LoopModelConfig):
            raise ConfigurationError("loop.model must be a LoopModelConfig")
        if self.preparation is not None and not isinstance(
            self.preparation, LoopPreparationConfig
        ):
            raise ConfigurationError(
                "loop.preparation must be a LoopPreparationConfig or null"
            )
        object.__setattr__(
            self, "r2_strategy", _enum(self.r2_strategy, R2Strategy, "loop.r2_strategy")
        )
        _choice(self.external_widths, ("model", "zero"), "loop.external_widths")
        object.__setattr__(
            self,
            "reduction",
            _enum(self.reduction, ReductionBackend, "loop.reduction"),
        )
        from pyamplicol.loops.v2.ew_policy import photon_tag_option

        try:
            tags = photon_tag_option(self.external_photons)
        except ValueError as exc:
            raise ConfigurationError(f"loop.{exc}") from exc
        object.__setattr__(self, "external_photons", tags)


@dataclass(frozen=True, slots=True)
class RunConfig:
    action: Action = field(metadata=_setting("str", choices=ACTIONS))
    schema_version: int = field(default=1, metadata=_setting("int", choices=(1,)))
    model: ModelConfig = field(default_factory=ModelConfig, metadata=_section())
    process: ProcessConfig = field(default_factory=ProcessConfig, metadata=_section())
    loop: LoopConfig = field(default_factory=LoopConfig, metadata=_section())
    color: ColorConfig = field(default_factory=ColorConfig, metadata=_section())
    generation: GenerationConfig = field(
        default_factory=GenerationConfig, metadata=_section()
    )
    evaluator: EvaluatorConfig = field(
        default_factory=EvaluatorConfig, metadata=_section()
    )
    evaluation: EvaluationConfig = field(
        default_factory=EvaluationConfig, metadata=_section()
    )
    benchmark: BenchmarkConfig = field(
        default_factory=BenchmarkConfig, metadata=_section()
    )
    check: CheckConfig = field(default_factory=CheckConfig, metadata=_section())
    output: OutputConfig = field(default_factory=OutputConfig, metadata=_section())
    symbolica: SymbolicaConfig = field(
        default_factory=SymbolicaConfig, metadata=_section()
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "action", _enum(self.action, Action, "action"))
        if isinstance(self.schema_version, bool) or not isinstance(
            self.schema_version, int
        ):
            raise ConfigurationError("schema_version must be an integer")
        _choice(self.schema_version, (1,), "schema_version")
        expected = (
            ("model", ModelConfig),
            ("process", ProcessConfig),
            ("loop", LoopConfig),
            ("color", ColorConfig),
            ("generation", GenerationConfig),
            ("evaluator", EvaluatorConfig),
            ("evaluation", EvaluationConfig),
            ("benchmark", BenchmarkConfig),
            ("check", CheckConfig),
            ("output", OutputConfig),
            ("symbolica", SymbolicaConfig),
        )
        for name, expected_type in expected:
            if not isinstance(getattr(self, name), expected_type):
                raise ConfigurationError(f"{name} must be a {expected_type.__name__}")
        mode = self.evaluator.execution_mode
        virtual = self.process.loop_coupling_orders is not None
        if self.color.accuracy is None:
            # The request kind's colour default (user ruling 2026-10-28 Q1):
            # one-loop requests full colour, as MadLoop; tree requests LC.
            color = replace(
                self.color,
                accuracy=ColorAccuracy.FULL if virtual else ColorAccuracy.LC,
            )
            # Remembered (not a setting) so that a request kind changed later
            # by the process expression can tell this default from an
            # explicit accuracy.
            _DEFAULTED_COLOR[id(color)] = color
            object.__setattr__(self, "color", color)
        if virtual and mode not in {
            EvaluatorExecutionMode.AUTO,
            EvaluatorExecutionMode.LOOP_RECURRENCE,
        }:
            raise ConfigurationError(
                "process.loop_coupling_orders requires evaluator.execution_mode="
                "'auto' or 'loop_recurrence'"
            )
        if not virtual and mode is EvaluatorExecutionMode.LOOP_RECURRENCE:
            raise ConfigurationError(
                "evaluator.execution_mode='loop_recurrence' requires "
                "process.loop_coupling_orders"
            )
        if self.generation.particle_veto and not virtual:
            raise ConfigurationError(
                "generation.particle_veto requires one-loop generation "
                "(process.loop_coupling_orders)"
            )
        if not virtual and self.loop.reduction is not ReductionBackend.AUTO:
            raise ConfigurationError(
                f"loop.reduction = {str(self.loop.reduction)!r} requires one-loop "
                "generation (process.loop_coupling_orders); an evaluation "
                "overrides an artifact's backend with evaluation.reduction"
            )
        if not virtual and self.process.squared_coupling_orders:
            raise ConfigurationError(
                "process.squared_coupling_orders selects the squared-order "
                "sectors of a one-loop request and requires "
                "process.loop_coupling_orders"
            )
        if not virtual and self.process.loop_induced in (
            LoopInducedPolicy.ONLY,
            LoopInducedPolicy.INCLUDE,
        ):
            raise ConfigurationError(
                f"process.loop_induced = {str(self.process.loop_induced)!r} "
                "requires one-loop generation (process.loop_coupling_orders)"
            )
        if self.color.nc_graded:
            self._validate_nc_expansion(virtual=virtual)
        if self.process.flavor_unions and (
            self.color.accuracy not in (ColorAccuracy.LC, ColorAccuracy.FULL)
            or self.resolved_execution_mode is not EvaluatorExecutionMode.RECURRENCE
        ):
            raise ConfigurationError(
                "process.flavor_unions requires color.accuracy='lc' or 'full' and "
                "evaluator.execution_mode='recurrence'"
            )
        if (
            self.process.flavor_unions
            and self.color.accuracy is ColorAccuracy.LC
            and self.color.lc_flow_layout is not LCFlowLayout.TOPOLOGY_REPLAY
        ):
            raise ConfigurationError(
                "process.flavor_unions requires color.lc_flow_layout='topology-replay'"
            )
        if (
            self.generation.selector_only_full_colour
            and self.color.accuracy in (ColorAccuracy.NLC, ColorAccuracy.FULL)
            and (
                self.resolved_execution_mode is not EvaluatorExecutionMode.RECURRENCE
                or self.generation.relation_discovery.mode
                is not RelationDiscoveryMode.OFF
            )
        ):
            raise ConfigurationError(
                "generation.selector_only_full_colour requires "
                "evaluator.execution_mode='recurrence' and "
                "generation.relation_discovery.mode='off'"
            )
        if self.process.flavor_union_crossing and not (
            self.color.accuracy is ColorAccuracy.LC
            or (
                self.color.accuracy is ColorAccuracy.FULL
                and (
                    self.generation.selector_only_full_colour
                    or self.generation.pattern_resolved_companion
                )
            )
        ):
            # Crossed full-colour members run only on the pattern-resolved companion.
            raise ConfigurationError(
                "process.flavor_union_crossing requires color.accuracy='lc', or "
                "color.accuracy='full' with generation.selector_only_full_colour or "
                "generation.pattern_resolved_companion"
            )
        if (
            self.color.contraction is ColorContraction.SYMMETRIC_GROUP_FFT
            and self.resolved_execution_mode
            not in {
                EvaluatorExecutionMode.RECURRENCE,
                EvaluatorExecutionMode.ON_THE_FLY,
                EvaluatorExecutionMode.LOOP_RECURRENCE,
            }
        ):
            raise ConfigurationError(
                "color.contraction='symmetric-group-fft' requires "
                "evaluator.execution_mode='recurrence', 'on-the-fly' or "
                "'loop_recurrence'"
            )

    def _validate_nc_expansion(self, *, virtual: bool) -> None:
        """Strict and graded tree colour: the formal N_c expansion of the
        complete full-colour basis, implemented in the compiled lane."""

        if virtual:
            raise ConfigurationError(
                "strict and graded colour (color.accuracy='strict-lc' or "
                "'strict-nlc', color.graded) are implemented for tree requests; "
                "one-loop requests take color.accuracy='lc', 'nlc' (the loop "
                "engine's formal-N_c projection) or 'full'"
            )
        mode = self.evaluator.execution_mode
        if mode not in {
            EvaluatorExecutionMode.AUTO,
            EvaluatorExecutionMode.COMPILED,
        }:
            raise ConfigurationError(
                "strict and graded tree colour (color.accuracy='strict-lc' or "
                "'strict-nlc', color.graded) are implemented for "
                "evaluator.execution_mode='compiled' (the default for them); "
                f"got {str(mode)!r}"
            )
        restricted = [
            name
            for name in (
                "max_color_sectors",
                "reference_color_order",
                "selected_color_sector_ids",
            )
            if getattr(self.process, name)
        ]
        if restricted:
            raise ConfigurationError(
                "strict and graded tree colour expand the complete colour basis; "
                "remove " + ", ".join(f"process.{name}" for name in restricted)
            )

    @property
    def resolved_execution_mode(self) -> EvaluatorExecutionMode:
        if self.evaluator.execution_mode is not EvaluatorExecutionMode.AUTO:
            return self.evaluator.execution_mode
        if self.process.loop_coupling_orders is not None:
            return EvaluatorExecutionMode.LOOP_RECURRENCE
        if self.color.nc_graded:
            # Strict and graded tree colour are implemented in the compiled
            # lane (``_validate_nc_expansion``).
            return EvaluatorExecutionMode.COMPILED
        return EvaluatorExecutionMode.RECURRENCE

    @property
    def resolved_color(self) -> ColorConfig:
        """Keep automatic FFT selection only in its supported execution lanes.

        Eligible automatic requests stay automatic until the process-specific
        colour plan can certify FFT support. An explicit direct request ignores
        the FFT basis, including its adaptive default.
        """

        color = self.color
        if color.contraction is ColorContraction.DIRECT or (
            color.contraction is ColorContraction.AUTO
            and (
                color.accuracy is ColorAccuracy.LC
                or self.resolved_execution_mode
                not in {
                    EvaluatorExecutionMode.RECURRENCE,
                    EvaluatorExecutionMode.ON_THE_FLY,
                    EvaluatorExecutionMode.LOOP_RECURRENCE,
                }
            )
        ):
            return _rebuilt_color(
                color,
                contraction=ColorContraction.DIRECT,
                fft_basis=ColorFFTBasis.TRACE,
            )
        return color


__all__ = [
    "ACTIONS",
    "Action",
    "AutoBool",
    "AutoInt",
    "BenchmarkConfig",
    "CheckConfig",
    "CheckPrecision",
    "ColorAccuracy",
    "ColorConfig",
    "ColorContraction",
    "ColorFFTBasis",
    "ColorMode",
    "CouplingOrderPolicy",
    "CppConfig",
    "EagerEvaluatorConfig",
    "EvaluationConfig",
    "EvaluatorBackend",
    "EvaluatorConfig",
    "EvaluatorExecutionMode",
    "EvaluatorOptimizationConfig",
    "GenerationConfig",
    "GenerationMode",
    "GenerationRelationDiscoveryConfig",
    "GenerationValidationConfig",
    "JITConfig",
    "LCFlowLayout",
    "LogLevel",
    "LoopConfig",
    "LoopModelConfig",
    "LoopSchemeConfig",
    "ModelConfig",
    "OutputConfig",
    "OutputFormat",
    "PoleSelection",
    "ProcessConfig",
    "ProcessEntry",
    "ProcessGroupAnalysis",
    "ProgressMode",
    "R2Strategy",
    "RecurrenceEvaluatorConfig",
    "ReductionBackend",
    "RelationDiscoveryMode",
    "RunConfig",
    "SymbolicaConfig",
]
