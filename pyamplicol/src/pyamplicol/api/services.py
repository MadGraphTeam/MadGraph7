# SPDX-License-Identifier: 0BSD
from __future__ import annotations

import contextlib
import importlib
import inspect
import math
import os
import time
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

import pyamplicol as _pyamplicol
from pyamplicol import _collector
from pyamplicol._internal.physics.reservation import reserving
from pyamplicol._internal.process_limits import translates_resource_exhaustion
from pyamplicol.config import (
    Action,
    BenchmarkConfig,
    ConfigResolution,
    ConfigurationError,
    GenerationConfig,
    PoleSelection,
    R2Strategy,
    ReductionBackend,
    RunConfig,
)
from pyamplicol.config.models import ON_FAILURE, reduction_request
from pyamplicol.config.models import lane_rescue as lane_rescue_value
from pyamplicol.config.models import reduction_target as reduction_target_value
from pyamplicol.config.models import reduction_unchecked as reduction_unchecked_value
from pyamplicol.reporting import ProgressSink

from .errors import (
    ArtifactError,
    CompatibilityError,
    DependencyError,
    EvaluationError,
    GenerationError,
    ModelError,
)
from .protocols import (
    BenchmarkBackend,
    BenchmarkFactory,
    GeneratorBackend,
    GeneratorFactory,
    ModelParameters,
    Momenta,
    RuntimeBackend,
    RuntimeLoader,
    ScalarInput,
)
from .requests import ModelSource, ProcessRequest, ProcessSet
from .results import (
    BenchmarkResult,
    ColorFlow,
    GenerationPlan,
    GenerationResult,
    HelicityConfiguration,
    ProcessPhysics,
    ResolvedEvaluation,
    TreeGradedEvaluation,
    TreeOrderEvaluation,
    WarmUpResult,
    _sum_entries,
)
from .virtual_results import (
    CONTRIBUTIONS as VIRTUAL_CONTRIBUTIONS,
)
from .virtual_results import (
    ResolvedVirtualEvaluation,
    VirtualEvaluation,
    VirtualOrderEvaluation,
    VirtualRescuePolicy,
    VirtualStabilityChecks,
    pole_selection,
)

_generator_factory: GeneratorFactory | None = None
_runtime_loader: RuntimeLoader | None = None
_benchmark_factory: BenchmarkFactory | None = None

if TYPE_CHECKING:
    from pyamplicol.benchmarking import VirtualProfileResult
    from pyamplicol.config.runtime_options import RuntimeOptionsSource
    from pyamplicol.generation.phase_space_cuts import PhaseSpaceCuts
    from pyamplicol.loops.v2.checks import CheckReport
    from pyamplicol.runtime.correlations import CorrelatorCatalogue, CorrelatorEvaluator


def install_backend_factories(
    *,
    generator: GeneratorFactory | None = None,
    runtime: RuntimeLoader | None = None,
    benchmark: BenchmarkFactory | None = None,
) -> None:
    """Install backend adapters without importing domain dependencies eagerly."""

    global _generator_factory, _runtime_loader, _benchmark_factory
    if generator is not None:
        _generator_factory = generator
    if runtime is not None:
        _runtime_loader = runtime
    if benchmark is not None:
        _benchmark_factory = benchmark


def _discover(attribute: str, modules: Sequence[str]) -> Any:
    failures: list[str] = []
    failed_import: ImportError | None = None
    for module_name in modules:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            failures.append(f"{module_name}: {exc}")
            failed_import = exc
            continue
        factory = getattr(module, attribute, None)
        if factory is not None:
            return factory
        failures.append(f"{module_name}: missing {attribute}")
    detail = "; ".join(failures)
    # Chained to the last failed import: its cause (a library that could not
    # be mapped, say) stays visible to callers and to the error translation.
    raise DependencyError(
        f"no pyAmpliCol backend provides {attribute}; backend discovery tried {detail}"
    ) from failed_import


def _get_generator_factory() -> GeneratorFactory:
    if _generator_factory is not None:
        return _generator_factory
    return cast(
        GeneratorFactory,
        _discover(
            "create_generator_backend",
            ("pyamplicol.generation", "pyamplicol.generation.service"),
        ),
    )


def _generation_resource_resolution(
    config: GenerationConfig | RunConfig | ConfigResolution | None,
) -> ConfigResolution:
    from pyamplicol import licensing

    if isinstance(config, ConfigResolution):
        effective = config.effective
    else:
        effective = (
            RunConfig(action=Action.GENERATE)
            if config is None
            else RunConfig(action=Action.GENERATE, generation=config)
            if isinstance(config, GenerationConfig)
            else config
        )
    state = licensing.detect_symbolica_license(
        suggest=effective.symbolica.suggest_license,
        json_mode=str(effective.output.format) == "json",
    )
    return licensing.resolve_symbolica_resource_config(
        config,
        state,
    )


def _kinematics_options(
    setting: str | None, binary64: bool | None
) -> dict[str, object]:
    """The kinematics improvement options of a load or a call, validated
    (``pyamplicol.kinematics``: the native policy's values and refusals),
    forwarded only when set."""

    from pyamplicol import kinematics

    options: dict[str, object] = {}
    if setting is not None:
        options["kinematics_improvement"] = kinematics.setting_value(setting)
    if binary64 is not None:
        options["kinematics_improvement_binary64"] = kinematics.binary64_value(binary64)
    return options


def _get_runtime_loader() -> RuntimeLoader:
    if _runtime_loader is not None:
        return _runtime_loader
    return cast(
        RuntimeLoader,
        _discover(
            "load_runtime_backend",
            ("pyamplicol.artifact", "pyamplicol.runtime"),
        ),
    )


def _get_benchmark_factory() -> BenchmarkFactory:
    if _benchmark_factory is not None:
        return _benchmark_factory
    return cast(
        BenchmarkFactory,
        _discover(
            "create_benchmark_backend",
            ("pyamplicol.benchmarking", "pyamplicol.benchmark"),
        ),
    )


def _with_model_source(
    config: GenerationConfig | RunConfig | ConfigResolution | None,
    model: ModelSource | _pyamplicol.CompiledModel | None,
) -> GenerationConfig | RunConfig | ConfigResolution | None:
    """``config`` whose ``[model]`` section names ``model``, the source a
    generation call was given: the artifact records the model it was
    generated from (``check``, ``append`` and a regeneration read that
    record), not the configuration's default. A configuration that already
    names that source, a compiled model object and a configuration without a
    ``[model]`` section are returned as they are."""

    if not isinstance(model, ModelSource):
        return config

    def named(run: RunConfig) -> RunConfig:
        try:
            if ModelSource.from_config(run.model) == model:
                return run
        except (ModelError, ValueError, OSError):
            pass
        if model.kind == "built-in-sm":
            source, restriction = "built-in-sm", None
        elif model.kind == "built-in-sm-heft":
            source, restriction = "built-in-sm-heft", model.restriction
        else:
            source = os.fspath(cast(Path, model.path))
            restriction = model.restriction
        return replace(
            run,
            model=replace(
                run.model,
                source=source,
                restriction=None if restriction is None else os.fspath(restriction),
                simplify=model.simplify,
            ),
        )

    if isinstance(config, ConfigResolution):
        return replace(
            config, requested=named(config.requested), effective=named(config.effective)
        )
    if isinstance(config, RunConfig):
        return named(config)
    return config


def _process_set(
    processes: ProcessSet | ProcessRequest | str | Iterable[ProcessRequest | str],
    *,
    reserved: Mapping[str, str] | None = None,
    blocked: Iterable[str] = (),
    identity: Callable[[str], str] | None = None,
) -> ProcessSet:
    """The request set of a call; automatic names are unique among its
    expressions and against ``reserved`` (``name -> process identity`` of
    the processes already in an artifact appended to, ``identity`` giving an
    expression's) and ``blocked`` (the artifact's process aliases)."""

    from dataclasses import replace

    from pyamplicol.api.requests import (
        _with_unique_default_names,
        parse_process_requests,
    )

    blocked = tuple(blocked)
    if isinstance(processes, ProcessRequest):
        processes = ProcessSet((processes,))
    if isinstance(processes, ProcessSet):
        if not reserved and not blocked:
            return processes
        # The automatic names of the set against the appended artifact's; an
        # alias follows its renamed target.
        requests = _with_unique_default_names(
            processes.requests,
            tuple(request.automatic_name for request in processes.requests),
            reserved,
            (*blocked, *(alias.name for alias in processes.aliases)),
            identity,
        )
        renamed = {
            old.name: new.name
            for old, new in zip(processes.requests, requests, strict=True)
            if old.name != new.name
        }
        if not renamed:
            return processes
        return ProcessSet(
            requests,
            tuple(
                replace(alias, process_name=renamed[alias.process_name])
                if alias.process_name in renamed
                else alias
                for alias in processes.aliases
            ),
        )
    if isinstance(processes, str):
        processes = (processes,)
    return ProcessSet(
        parse_process_requests(
            processes, reserved=reserved, blocked=blocked, identity=identity
        )
    )


def _process_identity(pdgs: Sequence[object], initial_count: int) -> str:
    """A process by its particles: the incoming and the outgoing PDG codes,
    in order (the arrow is part of it)."""

    codes = [str(int(cast(int, pdg))) for pdg in pdgs]
    return " ".join(codes[:initial_count]) + " > " + " ".join(codes[initial_count:])


def _appended_process_names(destination: Path) -> dict[str, str]:
    """``public id -> process identity`` (``_process_identity``) of the
    artifact an append extends: its stored processes and the process-group
    members it serves through them (empty when there is none or it cannot
    be read: the writer then reports it)."""

    from pyamplicol.artifacts.manifest import load_manifest
    from pyamplicol.artifacts.process_groups import read_process_groups

    try:
        manifest = load_manifest(destination)
        groups = read_process_groups(destination)
    except Exception:  # the writer reports an unreadable artifact
        return {}
    names = {
        str(record["id"]): _process_identity(
            cast(Sequence[object], record.get("external_pdgs", ())),
            len(str(record.get("expression", "")).partition(">")[0].split()),
        )
        for record in manifest.processes
    }
    for representative, group in (groups.groups if groups else {}).items():
        for member in group.members:
            if not member.generated and member.process_id != representative:
                names.setdefault(
                    member.process_id,
                    _process_identity(member.pdgs, member.initial_count),
                )
    return names


def _appended_process_identity(destination: Path) -> Callable[[str], str]:
    """The identity of the process an expression names, by the particles
    of the appended artifact's own model (any accepted spelling: letter
    case, the model's names), as ``_appended_process_names`` gives the
    artifact's; an expression it cannot resolve (a multiparticle label) is
    its own text, which no identity equals."""

    from pyamplicol.models.loading import load_compiled_model
    from pyamplicol.processes.model import ModelParticleCatalog

    try:
        model = load_compiled_model(destination / "model" / "compiled-model.json")
        catalog = ModelParticleCatalog(
            model.ir.name, model.ir.particles, model.ir.parameters
        )
    except Exception:  # the writer reports an unreadable artifact
        catalog = None

    def identity(expression: str) -> str:
        initial, arrow, final = expression.partition(">")
        if catalog is None or not arrow or ">" in final:
            return expression
        try:
            pdgs = [
                catalog.resolve(token).pdg_code
                for token in (*initial.split(), *final.split())
            ]
        except Exception:  # not one concrete process
            return expression
        return _process_identity(pdgs, len(initial.split()))

    return identity


def _appended_alias_names(destination: Path) -> tuple[str, ...]:
    """The process alias IDs of the artifact an append extends (public
    process IDs no appended process may take)."""

    from pyamplicol.artifacts.manifest import load_manifest

    try:
        manifest = load_manifest(destination)
    except Exception:  # the writer reports an unreadable artifact
        return ()
    names: list[str] = []
    for record in manifest.processes:
        aliases = record.get("aliases", ())
        if isinstance(aliases, Iterable) and not isinstance(aliases, str | bytes):
            names.extend(
                str(alias["id"]) for alias in aliases if isinstance(alias, Mapping)
            )
    return tuple(names)


def _validate_progress(progress: ProgressSink | None) -> None:
    if progress is not None and not isinstance(progress, ProgressSink):
        raise TypeError("progress must implement ProgressSink.emit(event)")


def _checks_record(checks: object) -> dict[str, object] | None:
    """Stability checks as plain data (``Runtime.inspect()["runtime_options"]``,
    the SDKs' ``options_json`` form): each rotation by its exact matrix,
    rows of rational texts."""

    if not isinstance(checks, VirtualStabilityChecks):
        return None
    return {
        "rotations": [
            [[str(entry) for entry in row] for row in rotation.matrix]
            for rotation in cast(tuple[Any, ...], checks.rotations)
        ],
        "reduction_direction": checks.reduction_direction,
        "rescaled": checks.rescaled,
        "cross_backend": checks.cross_backend,
    }


def _validate_threads(value: object) -> int:
    """A thread count (``Runtime.load(threads=)``): a positive integer."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("threads must be a positive integer")
    return value


def _validate_precision(precision: int) -> int:
    if isinstance(precision, bool) or not isinstance(precision, int):
        raise TypeError("precision must be a positive integer number of decimal digits")
    if precision < 1:
        raise ValueError(
            "precision must be a positive integer number of decimal digits"
        )
    return precision


def _selector_ids(
    values: Sequence[str | HelicityConfiguration | ColorFlow] | None,
    *,
    expected_type: type[HelicityConfiguration] | type[ColorFlow],
    name: str,
) -> tuple[str, ...] | None:
    if values is None:
        return None
    identifiers: list[str] = []
    for value in values:
        if isinstance(value, str) and value:
            identifiers.append(value)
        elif isinstance(value, expected_type):
            identifiers.append(value.id)
        else:
            raise TypeError(f"{name} selectors must be IDs or {expected_type.__name__}")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{name} selectors must be unique")
    return tuple(identifiers) or None


def _point_selector_ids(
    values: Sequence[str | HelicityConfiguration | ColorFlow] | None,
    *,
    expected_type: type[HelicityConfiguration] | type[ColorFlow],
    name: str,
) -> tuple[str, ...] | None:
    if values is None:
        return None
    identifiers: list[str] = []
    for value in values:
        if isinstance(value, str) and value:
            identifiers.append(value)
        elif isinstance(value, expected_type):
            identifiers.append(value.id)
        else:
            raise TypeError(f"{name} selectors must be IDs or {expected_type.__name__}")
    return tuple(identifiers) or None


def _accepts_keyword_arguments(operation: object, *names: str) -> bool:
    keywords = _keyword_parameters(operation)
    if keywords is None:
        return False
    declared, accepts_arbitrary = keywords
    return accepts_arbitrary or all(name in declared for name in names)


# The keyword parameters of a function's signature, per function and
# binding (``inspect.signature`` costs ~0.1 ms, once per evaluate call before).
_KEYWORDS: weakref.WeakKeyDictionary[Any, dict[bool, Any]] = weakref.WeakKeyDictionary()


def _keyword_parameters(operation: object) -> tuple[frozenset[str], bool] | None:
    """(declared parameter names, whether it takes ``**kwargs``) of a
    callable's signature, None when it is not callable or has none; cached
    for functions and bound methods (by function and binding)."""

    if not callable(operation):
        return None
    function = getattr(operation, "__func__", None)
    bound = function is not None and inspect.ismethod(operation)
    key = function if bound else operation
    cache = None
    if inspect.isfunction(key):
        cache = _KEYWORDS.setdefault(key, {})
        if bound in cache:
            return cast(tuple[frozenset[str], bool] | None, cache[bound])
    try:
        parameters = inspect.signature(operation).parameters.values()
    except (TypeError, ValueError):
        found = None
    else:
        found = (
            frozenset(parameter.name for parameter in parameters),
            any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in parameters
            ),
        )
    if cache is not None:
        cache[bound] = found
    return found


class Generator:
    """Plan and generate process artifacts with typed configuration.

    A :class:`~pyamplicol.config.ConfigResolution` preserves both requested and
    effective settings, including license/resource clamps, in the output.
    """

    def __init__(
        self,
        config: GenerationConfig | RunConfig | ConfigResolution | None = None,
        progress: ProgressSink | None = None,
    ) -> None:
        if config is not None and not isinstance(
            config, (GenerationConfig, RunConfig, ConfigResolution)
        ):
            raise TypeError(
                "Generator config must be GenerationConfig, RunConfig, "
                "ConfigResolution, or null"
            )
        _validate_progress(progress)
        self._config = config
        self._progress = progress
        self._backend: GeneratorBackend | None = None

    def _implementation(self) -> GeneratorBackend:
        if self._backend is None:
            self._backend = _get_generator_factory()(self._config, self._progress)
        return self._backend

    @contextlib.contextmanager
    def _call_settings(self) -> Iterator[Callable[[], None]]:
        """The settings one call adds to this generator's configuration (an
        expression's MG5_aMC settings, the model given to ``generate``) hold
        for that call only: the caller calls the yielded function once they
        are applied; if they changed the configuration, the configuration
        and its backend are afterwards the ones the generator had before.
        A call that adds none keeps what it resolved (its resources and
        backend), as before."""

        kept = (self._config, self._backend)
        applied: list[object] = []
        try:
            yield lambda: applied.append(self._config)
        finally:
            if (applied[0] if applied else self._config) is not kept[0]:
                self._config, self._backend = kept

    def _translate(
        self,
        processes: ProcessSet | ProcessRequest | str | Iterable[ProcessRequest | str],
    ) -> ProcessSet | ProcessRequest | str | Iterable[ProcessRequest | str]:
        """MG5_aMC syntax in process strings: the plain expressions, with
        their settings merged into this generator's configuration
        (``mg5_syntax.translate_api_request``; a conflict with a setting the
        configuration states is a typed error)."""

        from pyamplicol.processes.mg5_syntax import translate_api_request

        translated, config = translate_api_request(processes, self._config)
        if config is not self._config:
            self._config = config
            self._backend = None
        return cast(
            "ProcessSet | ProcessRequest | str | Iterable[ProcessRequest | str]",
            translated,
        )

    def _resolve_generation_resources(self) -> None:
        resource_config = _generation_resource_resolution(self._config)
        if resource_config != self._config:
            self._config = resource_config
            self._backend = None

    def plan(
        self,
        processes: ProcessSet | ProcessRequest | str | Iterable[ProcessRequest | str],
        *,
        model: ModelSource | _pyamplicol.CompiledModel | None = None,
    ) -> GenerationPlan:
        """Resolve concrete processes and coverage without writing an artifact.
        A process string may use MG5_aMC syntax (``"u u~ > d d~ [QCD]"``,
        ``processes.mg5_syntax``): its settings merge into the generator's
        configuration. The known, benign dependency log events of the model
        preparation it runs are captured as in :meth:`generate`
        (``_internal.symbolica_log``), so that nothing but the caller's
        output reaches standard output (``generate --dry-run --json``), and
        reported once each on the ``pyamplicol.generation`` logger (standard
        error at the CLI's default level)."""

        import logging

        from pyamplicol._internal.symbolica_log import capture

        with self._call_settings() as applied:
            processes = self._translate(processes)
            applied()
            process_set = _process_set(processes)
            self._resolve_generation_resources()
            with capture("plan") as captured:
                result = self._implementation().plan(process_set, model=model)
        if captured.where == "plan":
            # This call owned the capture (an enclosing one reports its own).
            for warning in captured.warnings():
                logging.getLogger("pyamplicol.generation").warning(
                    "dry run: %s x %d (known, benign; %s): %s",
                    warning.source,  # type: ignore[attr-defined]
                    warning.count,  # type: ignore[attr-defined]
                    warning.kind,  # type: ignore[attr-defined]
                    warning.message,  # type: ignore[attr-defined]
                )
        if not isinstance(result, GenerationPlan):
            raise GenerationError(
                "generator backend returned an invalid GenerationPlan"
            )
        return result

    @translates_resource_exhaustion
    def generate(
        self,
        processes: ProcessSet | ProcessRequest | str | Iterable[ProcessRequest | str],
        output: os.PathLike[str] | str,
        *,
        model: ModelSource | _pyamplicol.CompiledModel | None = None,
        mode: Literal["error", "append", "replace"] = "error",
        correlators: _pyamplicol.CorrelatorConfig | None = None,
    ) -> GenerationResult:
        """Generate an artifact in ``error``, ``append``, or ``replace`` mode.
        A process string may use MG5_aMC syntax, as in :meth:`plan`. The
        known, benign dependency log events of the generation are returned
        in the result's ``warnings`` instead of being printed
        (``_internal.symbolica_log``)."""

        from dataclasses import replace

        from pyamplicol._internal.symbolica_log import capture
        from pyamplicol.generation.statistics import (
            measure_generation,
            record_generation_statistics,
        )

        with capture("generate") as captured, measure_generation() as measured:
            result = self._generate(
                processes, output, model=model, mode=mode, correlators=correlators
            )
        statistics = measured.statistics
        if statistics is not None:
            # The wall time and peak memory of the whole call, in the
            # artifact's generation metadata (``artifact_id`` unchanged).
            record_generation_statistics(result.output, statistics)
        return replace(
            result,
            warnings=result.warnings + captured.warnings(),
            statistics=statistics,
        )

    def _generate(
        self,
        processes: ProcessSet | ProcessRequest | str | Iterable[ProcessRequest | str],
        output: os.PathLike[str] | str,
        *,
        model: ModelSource | _pyamplicol.CompiledModel | None = None,
        mode: Literal["error", "append", "replace"] = "error",
        correlators: _pyamplicol.CorrelatorConfig | None = None,
    ) -> GenerationResult:
        if mode not in ("error", "append", "replace"):
            raise ValueError("generation mode must be 'error', 'append', or 'replace'")
        started = time.perf_counter()
        with self._call_settings() as applied:
            processes = self._translate(processes)
            recorded = _with_model_source(self._config, model)
            if recorded is not self._config:
                self._config, self._backend = recorded, None
            applied()
            return self._generate_translated(
                processes,
                output,
                model=model,
                mode=mode,
                correlators=correlators,
                started=started,
            )

    def _generate_translated(
        self,
        processes: ProcessSet | ProcessRequest | str | Iterable[ProcessRequest | str],
        output: os.PathLike[str] | str,
        *,
        model: ModelSource | _pyamplicol.CompiledModel | None,
        mode: Literal["error", "append", "replace"],
        correlators: _pyamplicol.CorrelatorConfig | None,
        started: float,
    ) -> GenerationResult:
        from pyamplicol.generation.progress import record_phase

        destination = Path(os.fspath(output)).expanduser().resolve(strict=False)
        appending = mode == "append" and destination.is_dir()
        process_set = _process_set(
            processes,
            reserved=_appended_process_names(destination) if appending else None,
            blocked=_appended_alias_names(destination) if appending else (),
            identity=_appended_process_identity(destination) if appending else None,
        )
        if destination.exists() and not destination.is_dir():
            raise GenerationError(
                f"artifact destination is not a directory: {destination}"
            )
        if mode == "error" and destination.exists():
            raise FileExistsError(f"artifact already exists: {destination}")
        if mode == "append" and not destination.is_dir():
            raise FileNotFoundError(f"cannot append to missing artifact: {destination}")
        self._resolve_generation_resources()
        if correlators is not None:
            run = (
                self._config.effective
                if isinstance(self._config, ConfigResolution)
                else self._config
            )
            if (
                isinstance(run, RunConfig)
                and run.process.loop_coupling_orders is not None
            ):
                operation = self._implementation().generate
                record_phase("setup", time.perf_counter() - started)
                if not _accepts_keyword_arguments(operation, "correlators"):
                    raise GenerationError(
                        "generator backend does not support virtual "
                        "correlator declarations"
                    )
                result = cast(Any, operation)(
                    process_set,
                    destination,
                    model=model,
                    mode=mode,
                    correlators=correlators,
                )
                if not isinstance(result, GenerationResult):
                    raise GenerationError(
                        "generator backend returned an invalid GenerationResult"
                    )
                return result
            from pyamplicol.generation.correlated import generate_correlated

            record_phase("setup", time.perf_counter() - started)
            return generate_correlated(
                process_set,
                destination,
                model=model,
                mode=mode,
                config=self._config,
                progress=self._progress,
                declarations=correlators,
            )
        backend = self._implementation()
        # Reading the request and building the backend (its first use
        # imports the generation engine).
        record_phase("setup", time.perf_counter() - started)
        result = backend.generate(process_set, destination, model=model, mode=mode)
        if not isinstance(result, GenerationResult):
            raise GenerationError(
                "generator backend returned an invalid GenerationResult"
            )
        return result


class Runtime:
    """Typed Python facade for one process in a generated Rusticol artifact."""

    # The call options of the runtime options (``Runtime.load(options=)``);
    # none by default.
    _call_defaults: Mapping[str, object] = MappingProxyType({})
    # The load-time rescue policy (``Runtime.load(stability=)``), if any.
    _load_policy: VirtualRescuePolicy | None = None

    def __init__(self, backend: RuntimeBackend) -> None:
        # Python 3.11 runtime Protocol checks invoke properties. Match the
        # static lookup used by newer Python versions, preserving lazy physics.
        # Like the Protocol check, require presence: a member may hold None.
        missing = object()
        if not all(
            inspect.getattr_static(backend, name, missing) is not missing
            for name in (
                "physics",
                "evaluate",
                "evaluate_resolved",
                "set_model_parameters",
                "clear",
                "mute_warnings",
                "unmute_warnings",
            )
        ):
            raise TypeError("Runtime backend does not implement RuntimeBackend")
        self._backend = backend
        # The call options a runtime-options TOML gave at load
        # (``Runtime.load(options=)``: poles, on_failure, stability_checks),
        # used by every call that names none.
        self._call_defaults = MappingProxyType({})

    @classmethod
    @translates_resource_exhaustion
    def load(
        cls,
        artifact: os.PathLike[str] | str,
        *,
        process: str | None = None,
        model_parameters: ModelParameters | None = None,
        mute_warnings: bool = False,
        arithmetic: str | None = None,
        precision: int | None = None,
        r2_strategy: R2Strategy | str | None = None,
        stability: VirtualRescuePolicy | None = None,
        reduction: ReductionBackend | str | None = None,
        reduction_target: float | None = None,
        reduction_unchecked: bool | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        lane_rescue: bool | None = None,
        threads: int | None = None,
        options: RuntimeOptionsSource | None = None,
    ) -> Runtime:
        """Load one process by stable ID, alias ID, or exact expression.

        ``model_parameters`` is applied atomically before the runtime is
        returned. Omit ``process`` only for a single-process artifact or to use
        the artifact's declared default.

        Virtual runtimes accept initial ``arithmetic``, ``precision`` and
        ``r2_strategy`` defaults, selected before exact model parameters are
        evaluated. Omitted evaluation options retain these defaults; tree
        runtimes select precision at evaluation time instead. ``stability`` (a
        ``VirtualRescuePolicy``, Python API only) is the default built-in
        stability rescue of a virtual runtime's ``evaluate``: it applies to
        every call that names neither its own policy nor an arithmetic,
        precision or stability checks, and is refused together with a
        load-time arithmetic or precision (the levels own the carriers).
        ``reduction`` (``"auto"``, ``"ninjars"`` or ``"tirust"``; v2 virtual
        runtimes) overrides the artifact's generation default of the
        reduction backend for every call that names none;
        ``reduction_target`` (a finite positive number; default 1e-5) is the
        target accuracy of every call that sets none: the relative accuracy
        of each point's result that TIRust's method-choice acceptance
        follows; ``reduction_unchecked`` (a bool; default False) is the
        unchecked setting of every call that sets none: True reduces without
        the reduction backends' own acceptance and refusal checks (TIRust's
        gates and method choice as method selection without the acceptance
        pass, plain PV at gate 0 as its last resort; NinjaRS with zero
        stability thresholds); ``lane_rescue`` (a bool;
        default True) is the lane rescue of every call that sets none: True
        reduces a reduction lane the backend refuses again in a higher
        carrier (docs/user/one-loop-stability.md, "Lane rescue"), False
        leaves it to fail its point; ``threads`` (a positive
        integer; v2 virtual runtimes) is the number of native threads of the
        load and of every evaluation (default: rayon's rule,
        ``RAYON_NUM_THREADS`` else every core).

        ``options`` is a runtime-options TOML (a path, a TOML text or a parsed
        mapping; its ``[evaluation]`` table, a full run card accepted:
        docs/user/configuration.md, "Runtime options"): its load-time
        settings apply where the matching keyword is not given, its
        ``poles``, ``on_failure`` and ``[evaluation.stability_checks]`` to
        every call that names none (the checks to a call that names no
        ``stability`` policy either; refused with a load-time ``stability``).
        Precedence: keyword > options > default.
        """

        calls: dict[str, object] = {}
        if options is not None:
            from pyamplicol.config.runtime_options import (
                CALL_OPTIONS,
                read_runtime_options,
            )

            given = read_runtime_options(options)
            # A keyword given wins over the TOML's value (``given``: Any).
            if arithmetic is None:
                arithmetic = given.get("arithmetic")
            if precision is None:
                precision = given.get("precision")
            if reduction is None:
                reduction = given.get("reduction")
            if reduction_target is None:
                reduction_target = given.get("reduction_target")
            if reduction_unchecked is None:
                reduction_unchecked = given.get("reduction_unchecked")
            if lane_rescue is None:
                lane_rescue = given.get("lane_rescue")
            if kinematics_improvement is None:
                kinematics_improvement = given.get("kinematics_improvement")
            if kinematics_improvement_binary64 is None:
                kinematics_improvement_binary64 = given.get(
                    "kinematics_improvement_binary64"
                )
            if threads is None:
                threads = given.get("threads")
            calls = {name: given[name] for name in CALL_OPTIONS if name in given}
            card = cast(VirtualStabilityChecks | None, calls.get("stability_checks"))
            if stability is not None and card is not None and card.enabled:
                # (A floor weight alone is no check: the policy's levels that
                # set none take it per call, ``rescue.resolve``.)
                raise ConfigurationError(
                    "the runtime options' stability_checks and a load-time "
                    "stability policy are exclusive"
                )
        path = Path(os.fspath(artifact)).expanduser().resolve(strict=False)
        parameters = dict(model_parameters) if model_parameters is not None else None
        loads: dict[str, object] = {}
        if arithmetic is not None:
            loads["arithmetic"] = arithmetic
        if precision is not None:
            loads["precision"] = _validate_precision(precision)
        if r2_strategy is not None:
            loads["r2_strategy"] = r2_strategy
        if stability is not None:
            if not isinstance(stability, VirtualRescuePolicy):
                raise TypeError("stability requires a VirtualRescuePolicy")
            loads["stability"] = stability
        if reduction is not None:
            loads["reduction"] = reduction_request(reduction)
        if reduction_target is not None:
            loads["reduction_target"] = reduction_target_value(reduction_target)
        if reduction_unchecked is not None:
            loads["reduction_unchecked"] = reduction_unchecked_value(
                reduction_unchecked
            )
        if lane_rescue is not None:
            loads["lane_rescue"] = lane_rescue_value(lane_rescue)
        if threads is not None:
            loads["threads"] = _validate_threads(threads)
        loads.update(
            _kinematics_options(kinematics_improvement, kinematics_improvement_binary64)
        )
        loader = _get_runtime_loader()
        if loads and not _accepts_keyword_arguments(loader, *loads):
            raise CompatibilityError(
                "runtime loader does not support load-time "
                + ", ".join(loads)
                + "; install a loader supporting these options"
            )
        backend = cast(Callable[..., RuntimeBackend], loader)(
            path,
            process=process,
            model_parameters=parameters,
            mute_warnings=mute_warnings,
            **loads,
        )
        runtime = backend if isinstance(backend, cls) else cls(backend)
        if calls and not runtime._virtual:
            # As the tree C API's rusticol_runtime_set_options: a virtual
            # runtime's option named is refused, at load.
            raise CompatibilityError(
                ", ".join(calls) + " are options of virtual runtimes; a tree "
                "runtime takes kinematics_improvement and "
                "kinematics_improvement_binary64"
            )
        # The call options that differ from a call's own default.
        runtime._call_defaults = MappingProxyType(
            {
                name: value
                for name, value in calls.items()
                if not (name == "poles" and value == "all")
                and not (name == "stability_checks" and value is None)
            }
        )
        # The load-time rescue policy (``_v2_options``: empty per-call checks
        # keep selecting a plain call under it).
        runtime._load_policy = stability
        return runtime

    @property
    def physics(self) -> ProcessPhysics:
        """Return the complete public process metadata.

        On-the-fly runtimes materialize their compact helicity and color-flow
        axes on first access and retain that compatibility view for the life of
        the runtime. Use :meth:`inspect` for compact high-multiplicity runtime
        metadata and cache-state observation.
        """

        result = self._backend.physics
        if not isinstance(result, ProcessPhysics):
            raise EvaluationError("runtime backend returned invalid process physics")
        return result

    @property
    def artifact_id(self) -> str:
        """Identity of the artifact manifest authenticated by the native loader."""

        try:
            value = getattr(self._backend, "artifact_id", None)
        except ArtifactError as error:
            raise EvaluationError(
                "runtime backend does not expose an authenticated artifact identity"
            ) from error
        if (
            not isinstance(value, str)
            or len(value) != 64
            or value != value.lower()
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise EvaluationError(
                "runtime backend does not expose an authenticated artifact identity"
            )
        return value

    @property
    def execution_mode(
        self,
    ) -> Literal["compiled", "eager", "recurrence", "on-the-fly", "loop_recurrence"]:
        """Native execution lane authenticated while loading the artifact."""

        value = getattr(self._backend, "execution_mode", None)
        if value not in {
            "compiled",
            "eager",
            "recurrence",
            "on-the-fly",
            "loop_recurrence",
        }:
            raise EvaluationError(
                "runtime backend does not expose a valid execution mode"
            )
        return cast(
            Literal["compiled", "eager", "recurrence", "on-the-fly", "loop_recurrence"],
            value,
        )

    @property
    def contribution_kind(self) -> Literal["tree", "virtual", "loop-induced"]:
        """Observable kind declared by the loaded backend.

        Existing injected tree backends may omit this additive capability.
        The loop execution lane always requires virtual result semantics:
        "virtual" (the Born-virtual interference) or "loop-induced"
        (|A_loop|^2 of a process without a Born), both returning
        ``VirtualEvaluation`` results.
        """
        mode = getattr(self._backend, "execution_mode", None)
        kind = getattr(
            self._backend,
            "contribution_kind",
            "virtual" if mode == "loop_recurrence" else "tree",
        )
        if kind not in {"tree", *VIRTUAL_CONTRIBUTIONS} or (
            mode is not None
            and (mode == "loop_recurrence") != (kind in VIRTUAL_CONTRIBUTIONS)
        ):
            raise EvaluationError(
                "runtime backend has inconsistent contribution metadata"
            )
        return cast(Literal["tree", "virtual", "loop-induced"], kind)

    def _call_precision(self, precision: int | None, arithmetic: str | None) -> int:
        """The decimal digits of one call: ``precision`` when given (never
        overridden), else the runtime's default; on a virtual runtime an
        explicit ``arithmetic="arbitrary"`` without digits that the load did
        not set (its load-time arithmetic is not arbitrary precision) takes
        the default arbitrary-precision digits (500, ``loops.v2.reduction.
        default_arbitrary_digits``, USER 2026-11-18), as ``Runtime.load(...,
        arithmetic="arbitrary")`` does. A tree runtime keeps its default."""

        if precision is not None:
            return _validate_precision(precision)
        if (
            self._virtual
            and arithmetic == "arbitrary"
            and getattr(self._backend, "default_arithmetic", None) != "arbitrary"
        ):
            from pyamplicol.loops.v2.reduction import default_arbitrary_digits

            return default_arbitrary_digits()
        return _validate_precision(getattr(self._backend, "default_precision", 16))

    @property
    def _virtual(self) -> bool:
        """Virtual result semantics (a Born-interfered virtual or a
        loop-induced process: ``VirtualEvaluation`` results, loop options)."""

        return self.contribution_kind in VIRTUAL_CONTRIBUTIONS

    def inspect(self) -> Mapping[str, object]:
        """Return compact authenticated runtime metadata and live cache state.

        This optional facade capability does not form part of the minimum
        :class:`RuntimeBackend` protocol. The built-in backend implements it
        without opening dense process physics.
        """

        operation = getattr(self._backend, "inspect", None)
        if not callable(operation):
            raise CompatibilityError(
                "runtime backend does not expose compact runtime inspection"
            )
        result = operation()
        if not isinstance(result, Mapping):
            raise EvaluationError("runtime backend returned invalid runtime inspection")
        found = dict(result)
        if isinstance(found.get("runtime_options"), Mapping):
            # The call options of the runtime options (``Runtime.load(
            # options=)``): what a call that names none uses.
            calls = self._call_defaults
            found["runtime_options"] = {
                **found["runtime_options"],
                "poles": str(
                    getattr(calls.get("poles"), "value", None)
                    or calls.get("poles")
                    or "all"
                ),
                "on_failure": calls.get("on_failure") or "best-effort",
                "stability_checks": _checks_record(calls.get("stability_checks")),
            }
        return found

    def export_recurrence(
        self,
        *,
        color_flows: Sequence[str | ColorFlow] | None = None,
        reference_momenta: Momenta | None = None,
        crossed_member: str | None = None,
    ) -> dict[str, object]:
        """Export this process's prepared LC recurrence without evaluating it.

        The versioned, JSON-serializable value describes the batched f64 path
        at the model parameters currently set on this runtime. Omit
        ``color_flows`` to include every provider colour flow. Kernel payloads
        are included, so the result can be consumed without the artifact.
        Supplying ``reference_momenta`` also evaluates the batched f64 path and
        attaches its per-helicity values and caller-order momenta to every
        program. The default export does not execute any phase-space points.
        ``crossed_member`` names a crossed flavour-union member of this loaded
        template (such members cannot be loaded): its programs are the template's
        with the member's identity, crossing, helicity labels, flows, pattern
        signs and factor; colour flows and reference momenta are the member's.
        """

        if self._virtual:
            raise CompatibilityError(
                f"a one-loop ({self.contribution_kind}) runtime has no leading-colour "
                "recurrence export: recurrence export supports tree-level LC "
                "recurrence artifacts (execution mode 'recurrence') with JIT or "
                "built-in intrinsic executors"
            )
        operation = getattr(self._backend, "export_recurrence", None)
        if not callable(operation):
            raise CompatibilityError(
                "runtime backend does not support recurrence export"
            )
        selected = _selector_ids(
            color_flows, expected_type=ColorFlow, name="color-flow"
        )
        result = (
            operation(color_flows=selected)
            if crossed_member is None
            else operation(color_flows=selected, crossed_member=crossed_member)
        )
        if not isinstance(result, Mapping):
            raise EvaluationError("runtime backend returned invalid recurrence export")
        export = dict(result)
        if reference_momenta is not None:
            from .recurrence_export import attach_reference_points

            export = attach_reference_points(
                export, self, reference_momenta, crossed_member=crossed_member
            )
        return export

    def save(self, path: os.PathLike[str] | str) -> None:
        """Save the retained on-the-fly recursion after completed evaluations.

        This saves structural warm-up work, not momenta, evaluated matrix
        elements, or model-parameter values. Load the same process normally,
        then use :meth:`load_cache` to restore it. Only the currently retained
        selector family is saved; other selectors keep their usual cold path.
        """

        operation = getattr(self._backend, "save", None)
        if not callable(operation):
            raise CompatibilityError(
                "runtime backend does not support saving on-the-fly caches"
            )
        operation(Path(os.fspath(path)).expanduser().resolve(strict=False))

    def load_cache(self, path: os.PathLike[str] | str) -> None:
        """Restore a saved on-the-fly recursion into the same loaded process.

        The current model parameters remain unchanged. A failed restore leaves
        the existing cache intact. Restoring does not specialize the process:
        new momenta, batch sizes and selector families remain supported.
        """

        operation = getattr(self._backend, "load_cache", None)
        if not callable(operation):
            raise CompatibilityError(
                "runtime backend does not support restoring on-the-fly caches"
            )
        operation(Path(os.fspath(path)).expanduser().resolve(strict=False))

    @_collector.paused
    def evaluate(
        self,
        momenta: Momenta,
        *,
        helicities: Sequence[str | HelicityConfiguration] | None = None,
        color_flows: Sequence[str | ColorFlow] | None = None,
        helicity_by_point: Sequence[str | HelicityConfiguration] | None = None,
        color_flow_by_point: Sequence[str | ColorFlow] | None = None,
        precision: int | None = None,
        arithmetic: Literal["double", "double-double", "arbitrary"] | None = None,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None = None,
        r2_strategy: R2Strategy | str | None = None,
        stability: VirtualRescuePolicy | None = None,
        on_failure: Literal["best-effort", "return", "raise"] | None = None,
        poles: PoleSelection | str | None = None,
        stability_checks: VirtualStabilityChecks | None = None,
        reduction: ReductionBackend | str | None = None,
        reduction_target: float | None = None,
        reduction_unchecked: bool | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        lane_rescue: bool | None = None,
    ) -> tuple[complex | Decimal, ...] | VirtualEvaluation:
        """Return tree values or a typed Born-loop interference result.

        Virtual results retain their squared-order and Laurent axes; no finite
        coefficient or coupling-order sum is selected implicitly.

        Selectors accept stable string IDs or the typed objects exposed by
        :attr:`physics`. Omitted precision uses the runtime's load-time default,
        or 16 when the backend has no precision default. Tree precision 16 uses
        the native f64 path; larger values use the retained high-precision
        evaluator state. Explicit ``arithmetic`` selects double, DoubleFloat or
        arbitrary precision. Virtual runtimes retain their loaded arithmetic
        and R2 defaults when omitted, and accept scalar or per-point positive
        ``mu_r2``; exact inputs are forwarded unchanged, except that an
        evaluation in a carrier above binary64 (a virtual in double-double or
        arbitrary precision, at any digit count; a tree at a precision other
        than 16, and the tree correlated paths in their carrier, by default
        ``"arbitrary"`` also at 16 digits) first improves each point to exact
        conservation and on-shell externals in its carrier
        (``kinematics_improvement``, default MadLoop's ``"z-shift"``;
        ``kinematics_improvement_binary64`` for binary64 evaluations, default
        off; docs/user/one-loop-stability.md, "Kinematics improvement")
        and records it (virtuals per lane, trees in the
        warnings channel, ``take_warnings``). ``stability`` (a
        ``VirtualRescuePolicy``) runs the built-in stability rescue of a v2
        virtual runtime for this call, replacing a load-time default policy;
        with neither policy there are no hidden precision retries
        (docs/user/one-loop-stability.md, "Rescue policy").
        ``on_failure`` (virtual runtimes) acts on the points no configured
        alternative accepts: ``"best-effort"`` (the default) returns each with
        the unchecked reduction's value, its refusal and an uncertainty,
        status ``"best-effort"``; ``"return"`` keeps them as ``None`` at their
        original point positions, with typed diagnostics; ``"raise"`` raises
        ``EvaluationError`` at the first one (a tree runtime accepts only
        ``"raise"``). Invalid inputs and unsupported capabilities still
        raise.

        Virtual runtimes of the v2 engine also accept ``poles`` (a
        :class:`PoleSelection`: ``"all"``, the default; ``"none"``, which
        computes the finite part only, the poles are then ``None``; ``"uv"``
        or ``"ir"``, the ultraviolet or infrared parts of the poles, with both
        origins' parts by component in ``VirtualEvaluation.pole_parts``), and
        ``stability_checks`` (rotations and/or the reduction-direction check),
        which add a stability estimate per point; without checks no estimate
        is returned. ``reduction`` (``"auto"``, ``"ninjars"`` or ``"tirust"``)
        overrides the runtime's reduction backend for the call: ``"auto"``
        takes TIRust for a loop-induced and NinjaRS for a Born-interfered
        process, falling back to NinjaRS with the reason recorded where TIRust
        cannot serve the call; on TIRust a point it refuses or fails is
        evaluated again on NinjaRS (the per-point fallback); an
        explicit backend has no fallback, and one that cannot serve the call
        is refused. ``reduction_target`` (default: the runtime's, else 1e-5)
        is the call's target accuracy, the relative accuracy of each point's
        result that TIRust's method-choice acceptance follows.
        ``reduction_unchecked`` (default: the runtime's, else False) is the
        call's unchecked setting: True drops the reduction backends' own
        acceptance and refusal checks (TIRust: its gates and method choice
        as method selection, no acceptance pass, plain PV at gate 0 for what
        they refuse; NinjaRS: zero stability thresholds), so only points
        without a finite value fail; ``"auto"`` keeps its backend choice and
        its per-point fallback, which then acts only on those; the stability
        checks stay their own settings. The requested and effective backends,
        the reason, the fallback, the target and the unchecked setting are
        in every lane diagnostic (``VirtualLaneDiagnostic.reduction``; a point
        the fallback served records its own). ``lane_rescue`` (default: the
        runtime's, else True) is the call's lane rescue: a reduction lane the
        backend refuses is reduced again in a higher carrier, in the checked
        and the unchecked mode (``VirtualLaneDiagnostic.lane_rescue`` records
        it); False leaves it to fail its point.
        """

        helicity_ids = _selector_ids(
            helicities,
            expected_type=HelicityConfiguration,
            name="helicity",
        )
        color_ids = _selector_ids(
            color_flows,
            expected_type=ColorFlow,
            name="color-flow",
        )
        point_helicity_ids = _point_selector_ids(
            helicity_by_point,
            expected_type=HelicityConfiguration,
            name="per-point helicity",
        )
        point_color_ids = _point_selector_ids(
            color_flow_by_point,
            expected_type=ColorFlow,
            name="per-point color-flow",
        )
        if helicity_ids is not None and point_helicity_ids is not None:
            raise ValueError("helicities and helicity_by_point are mutually exclusive")
        if color_ids is not None and point_color_ids is not None:
            raise ValueError(
                "color_flows and color_flow_by_point are mutually exclusive"
            )
        precision = self._call_precision(precision, arithmetic)
        contribution = self.contribution_kind
        options = self._evaluation_options(
            arithmetic, mu_r2, r2_strategy, stability, on_failure
        )
        options.update(
            self._v2_options(
                poles,
                stability_checks,
                reduction,
                reduction_target,
                reduction_unchecked,
                lane_rescue,
                rescue=stability is not None,
                rescuable=True,
            )
        )
        options.update(
            self._kinematics_options(
                kinematics_improvement, kinematics_improvement_binary64
            )
        )
        self._require_evaluation_options(self._backend.evaluate, options)
        if point_helicity_ids is None and point_color_ids is None:
            values = self._backend.evaluate(
                momenta,
                helicities=helicity_ids,
                color_flows=color_ids,
                precision=precision,
                **options,
            )
        else:
            operation = self._backend.evaluate
            if not _accepts_keyword_arguments(
                operation,
                "helicity_by_point",
                "color_flow_by_point",
            ):
                raise EvaluationError(
                    "runtime backend does not support per-point helicity/color-flow "
                    "selectors; use batch-global selectors or install a "
                    "selector-capable backend"
                )
            values = cast(Any, operation)(
                momenta,
                helicities=helicity_ids,
                color_flows=color_ids,
                helicity_by_point=point_helicity_ids,
                color_flow_by_point=point_color_ids,
                precision=precision,
                **options,
            )
        if contribution != "tree":
            # The result's kind is the runtime's ("virtual" or
            # "loop-induced", m-lit Q36).
            if (
                not isinstance(values, VirtualEvaluation)
                or values.correlated
                or values.contribution != contribution
            ):
                raise EvaluationError(
                    "virtual runtime backend returned an invalid ordinary "
                    "VirtualEvaluation"
                )
            return values
        if isinstance(values, VirtualEvaluation):
            raise EvaluationError("tree runtime backend returned a virtual result")
        return tuple(
            value if isinstance(value, Decimal) else complex(value) for value in values
        )

    def _evaluation_options(
        self,
        arithmetic: str | None,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None,
        r2_strategy: R2Strategy | str | None,
        stability: VirtualRescuePolicy | None = None,
        on_failure: Literal["best-effort", "return", "raise"] | None = None,
    ) -> dict[str, object]:
        """Forward explicit options without changing old backend call signatures."""
        options: dict[str, object] = {}
        if on_failure is None:
            on_failure = cast(Any, self._call_defaults.get("on_failure"))
        if on_failure is not None:
            # None: the virtual runtime's default ("best-effort", m-lit
            # ux-besteffort); a tree runtime has no per-point failure policy.
            if on_failure not in ON_FAILURE:
                raise ValueError(
                    "on_failure must be 'best-effort', 'return' or 'raise'"
                )
            if not self._virtual:
                if on_failure != "raise":
                    raise CompatibilityError(
                        "partial-value return requires a virtual runtime"
                    )
            else:
                options["on_failure"] = on_failure
        if arithmetic is not None:
            if arithmetic not in {"double", "double-double", "arbitrary"}:
                raise ValueError("unknown evaluation arithmetic")
            options["arithmetic"] = arithmetic
        if mu_r2 is not None:
            options["mu_r2"] = mu_r2
        if r2_strategy is not None:
            options["r2_strategy"] = R2Strategy(r2_strategy).value
        if stability is not None:
            if not isinstance(stability, VirtualRescuePolicy):
                raise TypeError("stability requires a VirtualRescuePolicy")
            options["stability"] = stability
        if not self._virtual and (
            mu_r2 is not None or r2_strategy is not None or stability is not None
        ):
            raise CompatibilityError(
                "mu_r2, r2_strategy and stability require a virtual runtime"
            )
        return options

    def _v2_options(
        self,
        poles: PoleSelection | str | None,
        checks: VirtualStabilityChecks | None,
        reduction: ReductionBackend | str | None = None,
        reduction_target: float | None = None,
        reduction_unchecked: bool | None = None,
        lane_rescue: bool | None = None,
        *,
        rescue: bool = False,
        rescuable: bool = False,
    ) -> dict[str, object]:
        """Pole-selection, stability-check, reduction-backend, target
        accuracy, unchecked-reduction and lane-rescue options, forwarded only
        when set. A pole selection or stability checks the call does not
        name are the runtime options' (``Runtime.load(options=)``), the
        checks only for a call naming no stability policy (``rescue``). The
        floor weight is one setting with one precedence, resolved here and
        in ``rescue.resolve`` per call: a rescue level's own weight, else the
        call's checks', else the runtime options', else the process's default
        (``stability.default_floor_weight``); a layer that names no weight
        keeps the one below it."""
        options: dict[str, object] = {}
        if poles is None:
            poles = cast(Any, self._call_defaults.get("poles"))
        if checks is not None and not isinstance(checks, VirtualStabilityChecks):
            raise TypeError("stability_checks requires VirtualStabilityChecks")
        card = cast(Any, self._call_defaults.get("stability_checks"))
        weight = None if card is None else card.floor_weight
        if checks is None and not rescue:
            checks = card
        elif checks is None and weight is not None:
            # A rescue call: the policy owns the checks, the runtime options
            # still give its levels their weight (``rescue.rescue_policy``).
            checks = VirtualStabilityChecks(floor_weight=weight)
        elif checks is not None and checks.floor_weight is None and weight is not None:
            if checks.enabled:
                checks = replace(checks, floor_weight=weight)
            elif not rescue:
                # Empty checks (no check, no weight) keep their meaning, a
                # plain call that runs no rescue policy (as before the
                # weight existed): the runtime options' weight goes along
                # separately, for the estimates the call still forms (its
                # best-effort pass), after the policy is decided.
                if rescuable and self._load_policy is not None:
                    options["inherited_floor_weight"] = weight
                else:
                    checks = replace(checks, floor_weight=weight)
        if poles is not None:
            options["poles"] = pole_selection(poles)
        if checks is not None:
            if not isinstance(checks, VirtualStabilityChecks):
                raise TypeError("stability_checks requires VirtualStabilityChecks")
            options["stability_checks"] = checks
        if reduction is not None:
            options["reduction"] = reduction_request(reduction)
        if reduction_target is not None:
            options["reduction_target"] = reduction_target_value(reduction_target)
        if reduction_unchecked is not None:
            options["reduction_unchecked"] = reduction_unchecked_value(
                reduction_unchecked
            )
        if lane_rescue is not None:
            options["lane_rescue"] = lane_rescue_value(lane_rescue)
        if options and not self._virtual:
            raise CompatibilityError(
                "poles, stability_checks, reduction_target, reduction_unchecked, "
                "lane_rescue and reduction are virtual options"
            )
        return options

    @staticmethod
    def _kinematics_options(
        setting: str | None, binary64: bool | None
    ) -> dict[str, object]:
        """The kinematics improvement options (``pyamplicol.kinematics``),
        forwarded only when set (tree and virtual runtimes)."""

        return _kinematics_options(setting, binary64)

    @staticmethod
    def _require_evaluation_options(
        operation: object, options: Mapping[str, object]
    ) -> None:
        if options and not _accepts_keyword_arguments(operation, *options):
            raise CompatibilityError(
                "runtime backend does not support the requested evaluation options: "
                + ", ".join(options)
            )

    def warm_up(
        self,
        momenta: Momenta,
        *,
        precision: int = 16,
        helicities: Sequence[str | HelicityConfiguration] | None = None,
        color_flows: Sequence[str | ColorFlow] | None = None,
        progress: ProgressSink | None = None,
        n_cores: int | None = None,
    ) -> WarmUpResult:
        """Warm one on-the-fly selector family using exactly one f64 point.

        This is an explicit structural warm-up, not a throughput evaluation:
        batches and high-precision execution are intentionally rejected. LC
        accepts the same helicity and color-flow selectors as :meth:`evaluate`;
        contracted NLC/full execution accepts only helicity selectors.
        ``n_cores`` overrides the process's query-construction worker count for
        this call only; omitted, it uses the generation-time setting. Changing
        the count neither discards a warm family nor changes evaluation threads.
        """

        if n_cores is not None:
            if isinstance(n_cores, bool) or not isinstance(n_cores, int):
                raise TypeError("n_cores must be a positive integer or None")
            if n_cores < 1:
                raise ValueError("n_cores must be a positive integer or None")
        try:
            point_count = len(momenta)
        except TypeError as exc:
            raise TypeError("warm_up momenta must be a sized sequence") from exc
        if point_count != 1:
            raise ValueError(
                "warm_up requires exactly one phase-space point; "
                f"received {point_count}"
            )
        precision = _validate_precision(precision)
        if precision != 16:
            raise CompatibilityError(
                "on-the-fly warm_up supports only precision=16 (native f64); "
                f"received precision={precision}"
            )
        _validate_progress(progress)
        if self.execution_mode != "on-the-fly":
            raise CompatibilityError(
                "warm_up is available only for on-the-fly runtimes"
            )
        operation = getattr(self._backend, "warm_up", None)
        if not callable(operation):
            raise CompatibilityError(
                "installed on-the-fly runtime does not expose explicit warm-up; "
                "reinstall pyAmpliCol from the current source revision"
            )
        result = operation(
            momenta,
            helicities=_selector_ids(
                helicities,
                expected_type=HelicityConfiguration,
                name="helicity",
            ),
            color_flows=_selector_ids(
                color_flows,
                expected_type=ColorFlow,
                name="color-flow",
            ),
            precision=precision,
            progress=progress,
            n_cores=n_cores,
        )
        if not isinstance(result, WarmUpResult):
            raise EvaluationError("runtime backend returned an invalid WarmUpResult")
        return result

    @_collector.paused
    def evaluate_with_prec(
        self,
        momenta: Momenta,
        precision: int,
        *,
        helicities: Sequence[str | HelicityConfiguration] | None = None,
        color_flows: Sequence[str | ColorFlow] | None = None,
        arithmetic: Literal["double", "double-double", "arbitrary"] | None = None,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None = None,
        r2_strategy: R2Strategy | str | None = None,
        stability: VirtualRescuePolicy | None = None,
        on_failure: Literal["best-effort", "return", "raise"] | None = None,
        poles: PoleSelection | str | None = None,
        stability_checks: VirtualStabilityChecks | None = None,
        reduction: ReductionBackend | str | None = None,
        reduction_target: float | None = None,
        reduction_unchecked: bool | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        lane_rescue: bool | None = None,
    ) -> tuple[complex | Decimal, ...] | VirtualEvaluation:
        return self.evaluate(
            momenta,
            helicities=helicities,
            color_flows=color_flows,
            precision=precision,
            arithmetic=arithmetic,
            mu_r2=mu_r2,
            r2_strategy=r2_strategy,
            stability=stability,
            on_failure=on_failure,
            poles=poles,
            stability_checks=stability_checks,
            reduction=reduction,
            reduction_target=reduction_target,
            reduction_unchecked=reduction_unchecked,
            kinematics_improvement=kinematics_improvement,
            kinematics_improvement_binary64=kinematics_improvement_binary64,
            lane_rescue=lane_rescue,
        )

    @_collector.paused
    def evaluate_resolved(
        self,
        momenta: Momenta,
        *,
        helicities: Sequence[str | HelicityConfiguration] | None = None,
        color_flows: Sequence[str | ColorFlow] | None = None,
        precision: int | None = None,
        arithmetic: Literal["double", "double-double", "arbitrary"] | None = None,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None = None,
        r2_strategy: R2Strategy | str | None = None,
        stability: VirtualRescuePolicy | None = None,
        on_failure: Literal["best-effort", "return", "raise"] | None = None,
        poles: PoleSelection | str | None = None,
        stability_checks: VirtualStabilityChecks | None = None,
        reduction: ReductionBackend | str | None = None,
        reduction_target: float | None = None,
        reduction_unchecked: bool | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        lane_rescue: bool | None = None,
        color_resolution: Literal["contracted", "amplitude-basis"] | None = None,
    ) -> ResolvedEvaluation | ResolvedVirtualEvaluation:
        """Return physical values resolved by helicity and color component.

        LC output has shape ``(point, helicity, color_flow)``. NLC/full output
        has shape ``(point, helicity, 1)`` because color is already contracted.
        For tree results, summing the non-point axes reproduces :meth:`evaluate`.
        Virtual results additionally retain squared-order and Laurent axes;
        their ``total()`` sums only the helicity and colour axes.
        ``on_failure="return"`` preserves failed point entries and diagnostics
        through that sum, as in :meth:`evaluate`.
        Omitted precision uses the runtime's load-time default, or 16 when the
        backend has no precision default, as in :meth:`evaluate`.
        ``poles`` and ``stability_checks`` follow :meth:`evaluate` (v2 virtual
        runtimes; the estimates and the pole parts are per resolved entry).
        ``color_resolution`` is the colour axis of a loop-induced process:
        ``"contracted"`` (the default, one component per helicity) or
        ``"amplitude-basis"`` (one basis-dependent anchored part per
        amplitude-basis element, ``amplitude-<t>``, summing to the
        helicity's value); other runtimes refuse it.
        """

        precision = self._call_precision(precision, arithmetic)
        contribution = self.contribution_kind
        options = self._evaluation_options(
            arithmetic, mu_r2, r2_strategy, stability, on_failure
        )
        options.update(
            self._v2_options(
                poles,
                stability_checks,
                reduction,
                reduction_target,
                reduction_unchecked,
                lane_rescue,
                rescue=stability is not None,
            )
        )
        options.update(
            self._kinematics_options(
                kinematics_improvement, kinematics_improvement_binary64
            )
        )
        if color_resolution is not None:
            options["color_resolution"] = color_resolution
        self._require_evaluation_options(self._backend.evaluate_resolved, options)
        result = self._backend.evaluate_resolved(
            momenta,
            helicities=_selector_ids(
                helicities,
                expected_type=HelicityConfiguration,
                name="helicity",
            ),
            color_flows=_selector_ids(
                color_flows,
                expected_type=ColorFlow,
                name="color-flow",
            ),
            precision=precision,
            **options,
        )
        if contribution != "tree":
            if not isinstance(result, ResolvedVirtualEvaluation) or result.correlated:
                raise EvaluationError(
                    "virtual runtime backend returned an invalid ordinary "
                    "ResolvedVirtualEvaluation"
                )
            return result
        if not isinstance(result, ResolvedEvaluation):
            raise EvaluationError(
                "runtime backend returned an invalid ResolvedEvaluation"
            )
        return result

    @_collector.paused
    def evaluate_resolved_with_prec(
        self,
        momenta: Momenta,
        precision: int,
        *,
        helicities: Sequence[str | HelicityConfiguration] | None = None,
        color_flows: Sequence[str | ColorFlow] | None = None,
        arithmetic: Literal["double", "double-double", "arbitrary"] | None = None,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None = None,
        r2_strategy: R2Strategy | str | None = None,
        stability: VirtualRescuePolicy | None = None,
        on_failure: Literal["best-effort", "return", "raise"] | None = None,
        poles: PoleSelection | str | None = None,
        stability_checks: VirtualStabilityChecks | None = None,
        reduction: ReductionBackend | str | None = None,
        reduction_target: float | None = None,
        reduction_unchecked: bool | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        lane_rescue: bool | None = None,
        color_resolution: Literal["contracted", "amplitude-basis"] | None = None,
    ) -> ResolvedEvaluation | ResolvedVirtualEvaluation:
        return self.evaluate_resolved(
            momenta,
            helicities=helicities,
            color_flows=color_flows,
            precision=precision,
            arithmetic=arithmetic,
            mu_r2=mu_r2,
            r2_strategy=r2_strategy,
            stability=stability,
            on_failure=on_failure,
            poles=poles,
            stability_checks=stability_checks,
            reduction=reduction,
            reduction_target=reduction_target,
            reduction_unchecked=reduction_unchecked,
            kinematics_improvement=kinematics_improvement,
            kinematics_improvement_binary64=kinematics_improvement_binary64,
            color_resolution=color_resolution,
            lane_rescue=lane_rescue,
        )

    @_collector.paused
    def evaluate_orders(
        self,
        momenta: Momenta,
        *,
        helicities: Sequence[str | HelicityConfiguration] | None = None,
        color_flows: Sequence[str | ColorFlow] | None = None,
        precision: int | None = None,
        **virtual_options: Any,
    ) -> TreeOrderEvaluation | VirtualOrderEvaluation:
        """Return values split by squared coupling order.

        Tree runtimes: every squared coupling order of the generated
        amplitude, including vanishing interference, is a separate
        ``values[point][order]`` column alongside ``total``, which is exactly
        :meth:`evaluate`'s value for the same global selectors and precision;
        per-point selectors are not supported. Orders follow the Born order
        axis of virtual results (:attr:`VirtualEvaluation.born_orders`).

        Virtual runtimes (Born-interfered and loop-induced): ONE
        :meth:`evaluate` call with the same arguments (``virtual_options``:
        ``mu_r2``, ``poles``, ``stability_checks``, ``reduction``, ...), returned
        as its :class:`VirtualOrderEvaluation` view: per squared-order sector
        its Laurent coefficients, the Born per Born order, and the explicit
        sums ``sum_orders()`` / ``sum_born_orders()``; nothing is evaluated
        twice and no order is summed silently.

        Both: ``kinematics_improvement`` / ``kinematics_improvement_binary64``
        as in :meth:`evaluate` (the tree runtime's points above binary64,
        or in binary64 under the switch, are improved first).
        """

        if self.contribution_kind != "tree":
            # A virtual runtime's evaluate always returns a VirtualEvaluation
            # (contribution_kind); the view re-checks it on construction.
            return VirtualOrderEvaluation(
                cast(
                    VirtualEvaluation,
                    self.evaluate(
                        momenta,
                        helicities=helicities,
                        color_flows=color_flows,
                        precision=precision,
                        **virtual_options,
                    ),
                )
            )
        kinematics_options = self._kinematics_options(
            virtual_options.pop("kinematics_improvement", None),
            virtual_options.pop("kinematics_improvement_binary64", None),
        )
        if virtual_options:
            raise CompatibilityError(
                "tree evaluate_orders takes no virtual options: "
                + ", ".join(sorted(virtual_options))
            )
        operation = getattr(self._backend, "evaluate_orders", None)
        if not callable(operation):
            raise CompatibilityError(
                "runtime backend does not support squared coupling-order partials"
            )
        precision = self._call_precision(precision, None)
        result = operation(
            momenta,
            helicities=_selector_ids(
                helicities,
                expected_type=HelicityConfiguration,
                name="helicity",
            ),
            color_flows=_selector_ids(
                color_flows,
                expected_type=ColorFlow,
                name="color-flow",
            ),
            precision=precision,
            **kinematics_options,
        )
        if not isinstance(result, TreeOrderEvaluation):
            raise EvaluationError(
                "runtime backend returned an invalid TreeOrderEvaluation"
            )
        return result

    @_collector.paused
    def evaluate_graded(
        self,
        momenta: Momenta,
        *,
        helicities: Sequence[str | HelicityConfiguration] | None = None,
        precision: int | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
    ) -> TreeGradedEvaluation:
        """Return tree values split by power of N_c: ``values[point][degree]``.

        Available for artifacts graded by power of N_c: tree artifacts of
        ``color.accuracy = "strict-lc"`` or ``"strict-nlc"`` (the formal 1/N_c
        expansion truncated at the leading degree P, or at P, P-1 and P-2),
        or of full colour with ``color.graded`` (every degree). Each degree's
        term is evaluated at N_c = 3 and summed over the selected helicities;
        the degrees of a point sum to :meth:`evaluate` up to rounding. The
        same split per helicity is the contracted colour axis of
        :meth:`evaluate_resolved`. Precision and the kinematics improvement
        follow :meth:`evaluate`.
        """

        if self.contribution_kind != "tree":
            raise CompatibilityError("graded output is implemented for tree artifacts")
        physics = self.physics
        components = tuple(physics.contracted_color_components)
        if not components or any(item.nc_degree is None for item in components):
            raise CompatibilityError(
                "graded output needs an artifact generated with "
                "color.accuracy='strict-lc' or 'strict-nlc', or with "
                "color.graded and full colour"
            )
        resolved = self.evaluate_resolved(
            momenta,
            helicities=helicities,
            precision=precision,
            kinematics_improvement=kinematics_improvement,
            kinematics_improvement_binary64=kinematics_improvement_binary64,
        )
        if not isinstance(resolved, ResolvedEvaluation):
            raise EvaluationError("tree runtime returned an invalid resolved result")
        slot = {
            identifier: index for index, identifier in enumerate(resolved.color_ids)
        }
        try:
            slots = tuple(slot[item.id] for item in components)
        except KeyError as error:
            raise EvaluationError(
                "resolved evaluation does not report every N_c degree"
            ) from error
        values = tuple(
            tuple(
                _sum_entries(tuple(helicity[index] for helicity in point))
                for index in slots
            )
            for point in resolved.values
        )
        degrees = tuple(int(cast(int, item.nc_degree)) for item in components)
        return TreeGradedEvaluation(
            values=values,
            total=tuple(_sum_entries(point) for point in values),
            degrees=degrees,
            color_ids=tuple(resolved.color_ids[index] for index in slots),
            color_accuracy=cast(
                Literal["full", "strict-lc", "strict-nlc"], physics.color_accuracy
            ),
            reference_degree=degrees[0],
        )

    def _diagnostic_project_onshell(
        self,
        momenta: Momenta,
        *,
        precision: int,
    ) -> tuple[object, Mapping[str, object]]:
        """Forward the private report-only kinematic projection capability."""

        precision = _validate_precision(precision)
        operation = getattr(self._backend, "_diagnostic_project_onshell", None)
        if not callable(operation):
            raise EvaluationError(
                "runtime backend does not support diagnostic on-shell projection"
            )
        result = operation(momenta, precision=precision)
        if (
            not isinstance(result, tuple)
            or len(result) != 2
            or not isinstance(result[1], Mapping)
        ):
            raise EvaluationError(
                "runtime backend returned an invalid diagnostic on-shell projection"
            )
        return result[0], dict(result[1])

    def set_model_parameters(self, mapping: ModelParameters) -> None:
        """Validate and atomically apply a batch of runtime model parameters."""

        self._backend.set_model_parameters(dict(mapping))

    def _correlator_catalogue(self) -> CorrelatorCatalogue:
        if self._virtual:
            raise CompatibilityError(
                "public virtual correlation dispatch is not integrated yet"
            )
        catalogue: CorrelatorCatalogue | None = getattr(
            self, "_correlated_catalogue", None
        )
        if catalogue is None:
            from pyamplicol.runtime.correlations import load_correlator_catalogue

            catalogue = load_correlator_catalogue(self._backend)
            self._correlated_catalogue = catalogue
        return catalogue

    def available_color_correlations(self) -> tuple[_pyamplicol.ColorCorrelator, ...]:
        """List this process's resolved operators, including ``"born"``.

        Reads the declared catalogue without loading an amplitude executor.
        Each returned record contains its runtime ID and ordered bra/ket steps.
        """
        if self._virtual:
            records = self._virtual_correlation_operation(
                "available_color_correlations"
            )()
            if not isinstance(records, tuple) or any(
                not isinstance(item, _pyamplicol.ColorCorrelator) for item in records
            ):
                raise EvaluationError(
                    "virtual backend returned an invalid correlation catalogue"
                )
            return records
        return self._correlator_catalogue().declarations.color_requests

    def _virtual_correlation_operation(self, name: str) -> Callable[..., Any]:
        operation = getattr(self._backend, name, None)
        if not callable(operation):
            raise CompatibilityError(
                "virtual backend has no saved directed correlation operation"
            )
        return cast(Callable[..., Any], operation)

    def _correlator_evaluator(self) -> CorrelatorEvaluator:
        evaluator: CorrelatorEvaluator | None = getattr(
            self, "_correlated_evaluator", None
        )
        if evaluator is None:
            from pyamplicol.runtime.correlations import CorrelatorEvaluator

            evaluator = CorrelatorEvaluator(
                self._backend, catalogue=self._correlator_catalogue()
            )
            self._correlated_evaluator = evaluator
        return evaluator

    def set_spin_correlation_vectors(
        self, vectors: Mapping[int, object] | None
    ) -> None:
        """Replace declared spin-1 sources by literal complex four-vectors.

        Keys are public one-based leg labels. A value is either ``(E,x,y,z)``
        or one such vector per phase-space point. The set of keys must match a
        spin class declared at generation. ``None`` or ``{}`` restores ordinary
        helicity states. Vectors are neither normalized nor projected.
        Real components accept Decimal; a ``(real, imaginary)`` Decimal pair
        represents a complex component without a binary64 conversion.
        This affects the correlated evaluation methods, not :meth:`evaluate`.
        """
        if self._virtual:
            self._virtual_correlation_operation("set_spin_correlation_vectors")(vectors)
            return
        self._correlator_evaluator().set_spin_correlation_vectors(vectors)

    @_collector.paused
    def evaluate_correlated(
        self,
        momenta: Momenta,
        *,
        color_correlation: str = "born",
        helicities: Sequence[str | HelicityConfiguration] | None = None,
        precision: int | None = None,
        arithmetic: str | None = None,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None = None,
        r2_strategy: R2Strategy | str | None = None,
        stability: VirtualRescuePolicy | None = None,
        on_failure: Literal["best-effort", "return", "raise"] | None = None,
        poles: PoleSelection | str | None = None,
        stability_checks: VirtualStabilityChecks | None = None,
        reduction: ReductionBackend | str | None = None,
        reduction_target: float | None = None,
        reduction_unchecked: bool | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        lane_rescue: bool | None = None,
    ) -> tuple[_pyamplicol.CorrelatedValue, ...] | VirtualEvaluation:
        """Evaluate a generation-time colour ID with the current spin vectors.

        Tree results contain one complex decimal value per point. Virtual
        results are correlated :class:`VirtualEvaluation` values retaining
        every squared order and all three Laurent coefficients; ``mu_r2`` is
        required. Virtual arithmetic inherits the loaded runtime default.
        ``"born"`` selects the Born metric at the declared colour accuracy.
        All ordinary normalization factors remain in place; a replaced spin
        leg is counted once in the helicity sum.

        ``arithmetic="double-double"`` selects genuine DoubleFloat arithmetic
        (at most 31 output digits); tree defaults use arbitrary precision.
        Decimal spin inputs (including complex-component pairs) retain their
        digits until conversion into the requested arithmetic.
        ``on_failure`` follows :meth:`evaluate`, preserving complex successful
        values and unavailable whole-point entries. ``poles`` and
        ``stability_checks`` follow :meth:`evaluate` (v2 virtual runtimes).
        """
        options = self._evaluation_options(
            arithmetic, mu_r2, r2_strategy, stability, on_failure
        )
        options.update(
            self._v2_options(
                poles,
                stability_checks,
                reduction,
                reduction_target,
                reduction_unchecked,
                lane_rescue,
                rescue=stability is not None,
            )
        )
        options.update(
            self._kinematics_options(
                kinematics_improvement, kinematics_improvement_binary64
            )
        )
        if self._virtual:
            operation = self._virtual_correlation_operation("evaluate_correlated")
            self._require_evaluation_options(operation, options)
            value = operation(
                momenta,
                color_correlation=color_correlation,
                helicities=_selector_ids(
                    helicities, expected_type=HelicityConfiguration, name="helicity"
                ),
                precision=self._call_precision(precision, arithmetic),
                **options,
            )
            if not isinstance(value, VirtualEvaluation) or not value.correlated:
                raise EvaluationError(
                    "virtual correlation backend returned an invalid result"
                )
            return value
        digits = _validate_precision(16 if precision is None else precision)
        carrier = "arbitrary" if arithmetic is None else arithmetic
        return self._correlator_evaluator().evaluate(
            self._tree_improved(momenta, digits, carrier, options),
            color_correlation=color_correlation,
            helicities=_selector_ids(
                helicities, expected_type=HelicityConfiguration, name="helicity"
            ),
            precision=digits,
            arithmetic=carrier,
        )

    def _tree_improved(
        self,
        momenta: Momenta,
        precision: int,
        arithmetic: str,
        options: Mapping[str, object],
    ) -> Momenta:
        """A tree correlated call's points under the kinematics improvement
        (m-lit lit-psimprove; its carrier ``arithmetic``, default
        ``"arbitrary"`` at any precision: DECISIONS 2026-11-10 02:29 (G3),
        the carrier kind)."""

        improve = getattr(self._backend, "_improved", None)
        if improve is None:
            return momenta
        improved: Momenta = improve(
            momenta,
            precision,
            options.get("kinematics_improvement"),
            options.get("kinematics_improvement_binary64"),
            arithmetic,
        )
        return improved

    @_collector.paused
    def evaluate_correlated_graded(
        self,
        momenta: Momenta,
        *,
        color_correlation: str = "born",
        helicities: Sequence[str | HelicityConfiguration] | None = None,
        precision: int | None = None,
        arithmetic: str | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
    ) -> _pyamplicol.GradedCorrelatedEvaluation:
        """:meth:`evaluate_correlated` split by power of N_c (tree artifacts
        graded by N_c: ``color.accuracy = "strict-lc"`` or ``"strict-nlc"``,
        or full colour with ``color.graded``). ``values[point][degree]`` is
        the N_c^degree term at N_c = 3; the degrees sum to ``total``. The
        kinematics improvement follows :meth:`evaluate_correlated`."""

        if self.contribution_kind != "tree":
            raise CompatibilityError("graded correlations are implemented for trees")
        digits = _validate_precision(16 if precision is None else precision)
        carrier = "arbitrary" if arithmetic is None else arithmetic
        options = self._kinematics_options(
            kinematics_improvement, kinematics_improvement_binary64
        )
        return self._correlator_evaluator().evaluate_graded(
            self._tree_improved(momenta, digits, carrier, options),
            color_correlation=color_correlation,
            helicities=_selector_ids(
                helicities, expected_type=HelicityConfiguration, name="helicity"
            ),
            precision=digits,
            arithmetic=carrier,
        )

    @_collector.paused
    def evaluate_correlated_many(
        self,
        momenta: Momenta,
        requests: Mapping[str, _pyamplicol.CorrelatedRequest],
        *,
        helicities: Sequence[str | HelicityConfiguration] | None = None,
        precision: int | None = None,
        arithmetic: str | None = None,
        mu_r2: ScalarInput | Sequence[ScalarInput] | None = None,
        r2_strategy: R2Strategy | str | None = None,
        stability: VirtualRescuePolicy | None = None,
        on_failure: Literal["best-effort", "return", "raise"] | None = None,
        poles: PoleSelection | str | None = None,
        stability_checks: VirtualStabilityChecks | None = None,
        reduction: ReductionBackend | str | None = None,
        reduction_target: float | None = None,
        reduction_unchecked: bool | None = None,
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
        lane_rescue: bool | None = None,
    ) -> (
        dict[str, tuple[_pyamplicol.CorrelatedValue, ...]]
        | dict[str, VirtualEvaluation]
    ):
        """Evaluate labelled colour/spin combinations over a point batch.

        Equal spin assignments share amplitudes across colour IDs. Different
        assignments may reuse stages with identical exact inputs. Numerical
        reuse is local to this call; requests never change the spin setter.
        ``None`` vectors inherit its initial state and ``{}`` selects physical
        helicities. Each result tuple follows the input point order.
        Virtual requests select declared full-colour histories from one native
        batch per distinct source assignment; values retain complex coupling-order
        and Laurent axes. Saved joint massless-gluon spin classes compose with
        those histories. Resolved-history output remains unavailable.
        Arithmetic and Decimal spin inputs follow :meth:`evaluate_correlated`.
        With ``on_failure="return"``, distinct source assignments can have
        different failure masks; every labelled result retains input positions.
        ``poles`` and ``stability_checks`` follow :meth:`evaluate` (v2 virtual
        runtimes).
        """
        options = self._evaluation_options(
            arithmetic, mu_r2, r2_strategy, stability, on_failure
        )
        options.update(
            self._v2_options(
                poles,
                stability_checks,
                reduction,
                reduction_target,
                reduction_unchecked,
                lane_rescue,
                rescue=stability is not None,
            )
        )
        options.update(
            self._kinematics_options(
                kinematics_improvement, kinematics_improvement_binary64
            )
        )
        if self._virtual:
            operation = self._virtual_correlation_operation("evaluate_correlated_many")
            self._require_evaluation_options(operation, options)
            values = operation(
                momenta,
                requests,
                helicities=_selector_ids(
                    helicities, expected_type=HelicityConfiguration, name="helicity"
                ),
                precision=self._call_precision(precision, arithmetic),
                **options,
            )
            if (
                not isinstance(values, dict)
                or list(values) != list(requests)
                or any(
                    not isinstance(value, VirtualEvaluation) or not value.correlated
                    for value in values.values()
                )
            ):
                raise EvaluationError(
                    "virtual correlation backend returned invalid grouped results"
                )
            return cast(dict[str, VirtualEvaluation], values)
        digits = _validate_precision(16 if precision is None else precision)
        carrier = "arbitrary" if arithmetic is None else arithmetic
        return self._correlator_evaluator().evaluate_many(
            self._tree_improved(momenta, digits, carrier, options),
            requests,
            helicities=_selector_ids(
                helicities, expected_type=HelicityConfiguration, name="helicity"
            ),
            precision=digits,
            arithmetic=carrier,
        )

    def clear(self) -> None:
        """Drop warmed execution state while keeping this artifact loaded.

        An already materialized :attr:`physics` compatibility view remains
        cached until the runtime itself is released.
        """

        self._backend.clear()
        correlated = getattr(self, "_correlated_evaluator", None)
        if correlated is not None:
            correlated.clear()

    @property
    def representative_process_key(self) -> str:
        """Stable artifact process implementing the selected public ordering."""

        value = getattr(self._backend, "representative_process_key", None)
        return value if isinstance(value, str) and value else self.physics.process_id

    @property
    def external_permutation(self) -> tuple[int, ...]:
        """Representative-index to public-index external-leg permutation."""

        value = getattr(self._backend, "external_permutation", None)
        count_value = getattr(self._backend, "external_count", None)
        count: int | None
        if count_value is None:
            count = None
        elif (
            isinstance(count_value, bool)
            or not isinstance(count_value, int)
            or count_value < 1
        ):
            raise CompatibilityError("runtime external process count is invalid")
        else:
            count = count_value
        if value is None:
            if count is None:
                # Preserve the original minimum RuntimeBackend contract. The
                # built-in backend always supplies authenticated compact
                # metadata, while older injected backends may expose only
                # ProcessPhysics.
                return tuple(range(len(self.physics.external_particles)))
            return tuple(range(count))
        try:
            permutation = tuple(value)
        except TypeError as exc:
            raise CompatibilityError(
                "runtime external permutation must be an iterable of integers"
            ) from exc
        if any(
            isinstance(index, bool) or not isinstance(index, int)
            for index in permutation
        ):
            raise CompatibilityError(
                "runtime external permutation must contain integers"
            )
        expected_count = (
            len(self.physics.external_particles) if count is None else count
        )
        if len(permutation) != expected_count or sorted(permutation) != list(
            range(expected_count)
        ):
            raise CompatibilityError("runtime external permutation is invalid")
        return permutation

    @property
    def flavour_union_assignments(self) -> tuple[Mapping[str, object], ...]:
        """Flavour assignments of a pattern-resolved union template.

        Assignment 0 is the template (all pairing patterns); the others are its
        union members with ``process_id``, ``pdgs`` (own leg order),
        ``permutation`` (template slot -> member leg), ``factor``,
        ``conjugated``, ``patterns``, ``pattern_signs``, ``crossing`` (interned
        id, 0 when uncrossed), ``momentum_signs`` (sigma) and ``helicity_signs``
        (rho) per template slot. Empty for other processes.
        """

        value = getattr(self._backend, "flavour_union_assignments", ())
        return tuple(value)

    @property
    def flavour_union_pattern_pairs(
        self,
    ) -> tuple[tuple[tuple[int, int], ...], ...] | None:
        """Per pairing pattern of a union template, its ``(fundamental,
        antifundamental)`` slot pairs in template slot order; ``None`` for other
        processes and for artifacts without the table."""

        return getattr(self._backend, "flavour_union_pattern_pairs", None)

    def relabel_assignment(self, assignment: int, permutation: Sequence[int]) -> int:
        """Id of ``assignment`` relabelled by a template slot symmetry.

        ``permutation`` maps template slots to template slots of the same side
        and particle. The returned assignment evaluated at momenta ``q`` equals
        ``assignment`` at ``q'[r] = q[permutation[r]]`` (totals; helicity and flow
        axes are relabelled). Ids are interned and stay valid for this runtime.
        """

        relabel = getattr(self._backend, "relabel_assignment", None)
        if not callable(relabel):
            raise CompatibilityError(
                "this runtime cannot relabel flavour-union assignments"
            )
        return int(relabel(assignment, permutation))

    def evaluate_assignments(
        self,
        momenta: Momenta,
        assignments: Sequence[Sequence[int]],
        *,
        helicity_by_point: Sequence[str | HelicityConfiguration] | None = None,
        color_flow_by_point: Sequence[str | ColorFlow] | None = None,
        output: Literal["total", "helicity", "helicity-flow"] = "total",
        kinematics_improvement: str | None = None,
        kinematics_improvement_binary64: bool | None = None,
    ) -> tuple[tuple[object, ...], ...]:
        """Evaluate flavour assignments of a union template on each point.

        ``momenta`` are in the TEMPLATE's leg order; ``assignments[p]`` lists
        the assignment ids (see :attr:`flavour_union_assignments`) wanted at
        point ``p``. Returns per point one entry per requested id: a total,
        per-helicity values, or ``[helicity][color flow]`` values. A crossed
        assignment takes ``q[r] = momentum_signs[r] * p_member[permutation[r]]``
        (energies negative exactly there; one crossing per point). A single
        requested assignment equals the template evaluated at those momenta
        and, for an uncrossed member, loading that member (bitwise); several
        share one template evaluation per point. Helicity and flow axes are the
        loaded runtime's (member helicities via ``helicity_signs``); a row of an
        assignment conjugated relative to the loaded process holds the
        charge-conjugate physical flow. The kinematics improvement options are
        those of :meth:`evaluate` and refuse crossed assignments.
        """

        evaluate = getattr(self._backend, "evaluate_assignments", None)
        if not callable(evaluate):
            raise CompatibilityError(
                "this runtime does not support flavour-union assignments"
            )
        return cast(
            tuple[tuple[object, ...], ...],
            evaluate(
                momenta,
                assignments,
                helicity_by_point=_point_selector_ids(
                    helicity_by_point,
                    expected_type=HelicityConfiguration,
                    name="helicity_by_point",
                ),
                color_flow_by_point=_point_selector_ids(
                    color_flow_by_point,
                    expected_type=ColorFlow,
                    name="color_flow_by_point",
                ),
                output=output,
                kinematics_improvement=kinematics_improvement,
                kinematics_improvement_binary64=kinematics_improvement_binary64,
            ),
        )

    @property
    def process_group_factor(self) -> Fraction:
        """Exact factor relating the selected process to its representative.

        A process selected through the artifact's process-group map evaluates
        ``factor * ME_representative`` at the permuted momenta; every other
        selection reports one.
        """

        value = getattr(self._backend, "process_group_factor", None)
        if value is None:
            return Fraction(1)
        if not isinstance(value, Fraction) or value <= 0:
            raise CompatibilityError("runtime process-group factor is invalid")
        return value

    @property
    def charge_conjugated(self) -> bool:
        """Whether the selection is the charge conjugate of its representative.

        Its LC color-flow words are then the reversed representative words.
        """

        return getattr(self._backend, "charge_conjugated", False) is True

    def set_model_parameter(self, name: str, value: complex | float | int) -> None:
        self.set_model_parameters({name: value})

    def take_warnings(self) -> tuple[str, ...]:
        """Consume a tree runtime's pending warnings: the native runtime's
        not yet emitted ones and the kinematics improvement's record of the
        most recent improved call (a summary line, e.g.
        ``"kinematics-improvement: arbitrary at precision 32 (z-shift):
        z-shift 4"``, and every typed warning, which is also issued as a
        Python warning), the lines the C ABI's
        ``rusticol_runtime_take_warnings_json`` returns. Nothing while the
        warnings are muted; ``()`` for a virtual runtime (its records are in
        its results)."""

        operation = getattr(self._backend, "take_warnings", None)
        if self._virtual or not callable(operation):
            return ()
        return tuple(operation())

    def mute_warnings(self) -> None:
        self._backend.mute_warnings()

    def unmute_warnings(self) -> None:
        self._backend.unmute_warnings()


class BenchmarkRunner:
    """Profile summed process evaluation with a typed benchmark configuration."""

    def __init__(
        self,
        config: BenchmarkConfig | RunConfig | None = None,
        progress: ProgressSink | None = None,
        *,
        _chunk_guard: Callable[[float | None, str], None] | None = None,
    ) -> None:
        if config is not None and not isinstance(config, (BenchmarkConfig, RunConfig)):
            raise TypeError(
                "BenchmarkRunner config must be BenchmarkConfig, RunConfig, or null"
            )
        _validate_progress(progress)
        if _chunk_guard is not None and not callable(_chunk_guard):
            raise TypeError("BenchmarkRunner chunk guard must be callable")
        self._config = config
        self._progress = progress
        self._chunk_guard = _chunk_guard
        self._backend: BenchmarkBackend | None = None

    def _implementation(self) -> BenchmarkBackend:
        if self._backend is None:
            self._backend = _get_benchmark_factory()(self._config, self._progress)
            if self._chunk_guard is not None:
                setter = getattr(self._backend, "set_chunk_guard", None)
                if not callable(setter):
                    raise EvaluationError(
                        "benchmark backend does not support a profiling chunk guard"
                    )
                setter(self._chunk_guard)
        return self._backend

    def run(
        self,
        target: Runtime | os.PathLike[str] | str,
        *,
        points: Momenta | None = None,
    ) -> BenchmarkResult | VirtualProfileResult:
        """Profile an artifact path or an already loaded :class:`Runtime`.

        A loop (v2 virtual) artifact or runtime returns its
        ``benchmarking.VirtualProfileResult``: the per-point time and the
        per-stage split of the timed calls (trees, dressing, scatter,
        reduction, rest) from the native executor's own stage report."""

        from pyamplicol.benchmarking import (
            is_virtual_target,
            profile_virtual,
            require_artifact_parameters,
        )

        # Model parameters are not applied by a profile: refused, never
        # silently ignored (the CLI's check, here for every caller).
        require_artifact_parameters(self._config)
        if is_virtual_target(target):
            return profile_virtual(
                target,
                self._config if self._config is not None else None,
                points=points,
            )
        backend_target: RuntimeBackend | os.PathLike[str] | str
        if isinstance(target, Runtime):
            backend_target = target._backend
        else:
            backend_target = Path(os.fspath(target)).expanduser().resolve(strict=False)
        result = self._implementation().run(backend_target, points=points)
        if not isinstance(result, BenchmarkResult):
            raise EvaluationError(
                "benchmark backend returned an invalid BenchmarkResult"
            )
        return result


def generate(
    processes: ProcessSet | ProcessRequest | str | Iterable[ProcessRequest | str],
    output: os.PathLike[str] | str,
    *,
    model: ModelSource | _pyamplicol.CompiledModel | None = None,
    mode: Literal["error", "append", "replace"] = "error",
    config: GenerationConfig | RunConfig | ConfigResolution | None = None,
    progress: ProgressSink | None = None,
    correlators: _pyamplicol.CorrelatorConfig | None = None,
) -> GenerationResult:
    """Generate a process artifact using a one-shot convenience function."""

    return Generator(config=config, progress=progress).generate(
        processes, output, model=model, mode=mode, correlators=correlators
    )


load = Runtime.load


@reserving
def check(
    target: os.PathLike[str] | str | RunConfig | ConfigResolution,
    *,
    points: int | None = None,
    seed: int | None = None,
    precision: Literal["auto", "double", "double-double"] | None = None,
    model: ModelSource | os.PathLike[str] | str | None = None,
    source: str | None = None,
    progress: ProgressSink | None = None,
    sqrt_s: float | None = None,
    arbitrary_digits: int | None = None,
    tolerance: float | None = None,
    cuts: PhaseSpaceCuts | None = None,
    kinematics_improvement: str | None = None,
    kinematics_improvement_binary64: bool | None = None,
    reduction_target: float | None = None,
) -> CheckReport:
    """:func:`_check`, the known, benign dependency log events it triggers
    returned in the report's ``warnings`` instead of being printed
    (``_internal.symbolica_log``)."""

    from dataclasses import replace

    from pyamplicol._internal.symbolica_log import capture

    with capture("check") as captured:
        report = _check(
            target,
            points=points,
            seed=seed,
            precision=precision,
            model=model,
            source=source,
            progress=progress,
            sqrt_s=sqrt_s,
            arbitrary_digits=arbitrary_digits,
            tolerance=tolerance,
            cuts=cuts,
            kinematics_improvement=kinematics_improvement,
            kinematics_improvement_binary64=kinematics_improvement_binary64,
            reduction_target=reduction_target,
        )
    found = captured.warnings()
    return replace(report, warnings=report.warnings + found) if found else report


def _check(
    target: os.PathLike[str] | str | RunConfig | ConfigResolution,
    *,
    points: int | None = None,
    seed: int | None = None,
    precision: Literal["auto", "double", "double-double"] | None = None,
    model: ModelSource | os.PathLike[str] | str | None = None,
    source: str | None = None,
    progress: ProgressSink | None = None,
    sqrt_s: float | None = None,
    arbitrary_digits: int | None = None,
    tolerance: float | None = None,
    cuts: PhaseSpaceCuts | None = None,
    kinematics_improvement: str | None = None,
    kinematics_improvement_binary64: bool | None = None,
    reduction_target: float | None = None,
) -> CheckReport:
    """The pole and Ward checks of a one-loop request (``pyamplicol check``):
    ``target`` is a run card (its generation request), a resolved run
    configuration, or a generated artifact directory: every process its
    manifest stores (id and expression), regenerated with the configuration
    its ``config/effective.toml`` records, from the model the artifact
    stores (the prepared model's manifest record, content hash included, must
    match, else ``ArtifactError``). Every process is regenerated in memory
    through the generation service (nothing is written) on the full tree
    kernels, widths zeroed outside the complex-mass scheme, and checked at
    ``points`` seeded phase-space points (``seed``; defaults: the
    configuration's ``check`` section, the seed falling back to
    ``generation.validation.seed``): Born-interfered poles against Catani's
    operator and Ward identities, loop-induced finiteness and Ward probes,
    Goldstone-equivalence probes where they apply (``loops.v2.checks``).
    Every row passes iff its residue R < K S, S the row's own scale
    (``loops.v2.checks.threshold``; a tolerance, not a certificate), K =
    ``tolerance`` (None takes ``check.tolerance``; both None: the run's
    requested relative accuracy, ``reduction_target`` or
    ``evaluation.reduction_target``, else the native policy's default
    target); a row whose R or S cannot be computed is inconclusive (exit
    code 4, never a pass). ``precision`` "auto" runs binary64 first,
    double-double only for a row binary64 does not pass, and arbitrary
    precision only for a row double-double does not pass, at
    ``arbitrary_digits`` digits (None takes ``check.arbitrary_digits``;
    both None: twice double-double's; it needs "auto"); the verdict is the
    first passing carrier's, else the last one's. ``model`` replaces the
    configuration's model source (a ``ModelSource``, or a source as
    ``model.source`` takes it, with the configuration's restriction; None
    takes the configuration's ``check.model``, if set): e.g. an artifact
    generated from a UFO directory, whose ``effective.toml`` keeps only the
    directory's name. ``sqrt_s`` sets the centre-of-mass energy of a
    scattering's points (None takes ``check.sqrt_s``; both None: the
    generation's validation convention, sqrt(s) = max(1000, final threshold
    + 100) for massless beams). ``cuts`` (``generation.phase_space_cuts.
    PhaseSpaceCuts``) rejects the points outside them: each of its values
    replaces its own one of ``evaluation.phase_space`` (an artifact's: the
    recorded ones), None keeps that one and 0 switches that cut off.
    ``kinematics_improvement``, ``kinematics_improvement_binary64`` and
    ``reduction_target`` are ``Runtime.evaluate``'s (None takes
    ``evaluation``'s; the target drives TIRust's acceptance and NinjaRS's
    cancellation rescue, not the check's own pass criteria).
    ``source`` is the run card a configuration ``target`` was read from
    (the report names it). Returns a ``CheckReport`` whose ``exit_code`` is 0 iff every
    process passed (1: a failure; 4: an inconclusive process, none failed;
    3: nothing checked)."""

    import time

    from pyamplicol.artifacts.manifest import load_manifest
    from pyamplicol.config import CheckPrecision
    from pyamplicol.config.resolver import resolve_config
    from pyamplicol.loops.v2.assemble import Precision
    from pyamplicol.loops.v2.checks import CheckReport

    started = time.perf_counter()
    kind = "card" if source else "config"
    label = source or "configuration"
    stored = None
    resolution: RunConfig | ConfigResolution
    if isinstance(target, (RunConfig, ConfigResolution)):
        resolution = target
    else:
        path = Path(os.fspath(target)).expanduser().resolve(strict=False)
        label = str(path)
        if path.is_dir():
            kind = "artifact"
            stored = load_manifest(path)
            card = path / "config" / "effective.toml"
            if not card.is_file():
                raise ArtifactError(
                    f"{path} records no generation configuration "
                    "(config/effective.toml): check regenerates the artifact's "
                    "processes with it"
                )
            resolution = resolve_config(card, action=Action.CHECK)
        else:
            kind = "card"
            resolution = resolve_config(path, action=Action.CHECK)
    run = (
        resolution.effective if isinstance(resolution, ConfigResolution) else resolution
    )
    if stored is not None:
        # The artifact's own processes, not its configuration's entries (an
        # API-generated artifact stores what its call generated).
        requests = tuple(
            ProcessRequest.parse(str(process["expression"]), name=str(process["id"]))
            for process in stored.processes
        )
    else:
        if not run.process.entries:
            raise GenerationError("check requires the process entries of a request")
        from pyamplicol.api.requests import parse_process_requests

        requests = parse_process_requests(
            (entry.expression, entry.name) for entry in run.process.entries
        )
    count = run.check.points if points is None else int(points)
    if count < 1:
        raise ValueError("check needs at least one point")
    first = (
        seed
        if seed is not None
        else run.check.seed
        if run.check.seed is not None
        else run.generation.validation.seed
    )
    carrier = CheckPrecision(str(precision or run.check.precision))
    explicit = (
        None
        if carrier is CheckPrecision.AUTO
        else Precision.double()
        if carrier is CheckPrecision.DOUBLE
        else Precision.double_double()
    )
    digits = (
        run.check.arbitrary_digits if arbitrary_digits is None else arbitrary_digits
    )
    if digits is not None:
        if isinstance(digits, bool) or not isinstance(digits, int) or digits < 1:
            raise ValueError("check.arbitrary_digits must be a positive integer")
        if explicit is not None:
            raise ValueError(
                "check.arbitrary_digits sets the arbitrary-precision rung of the "
                f"auto ladder; precision {str(carrier)!r} runs its carrier alone"
            )
    if tolerance is None:
        tolerance = run.check.tolerance
    elif isinstance(tolerance, bool) or not (
        isinstance(tolerance, (int, float)) and 0 < tolerance < math.inf
    ):
        raise ValueError("check tolerance must be a finite positive number")
    energy = run.check.sqrt_s if sqrt_s is None else float(sqrt_s)
    recorded = run.evaluation.phase_space.cuts
    cuts = recorded if cuts is None else cuts.over(recorded)
    if model is None:
        model = run.check.model
    if model is None:
        try:
            model_source = ModelSource.from_config(run.model)
        except ModelError as error:
            if stored is None:
                raise
            raise ArtifactError(
                f"{label}: the model source its config/effective.toml records "
                f"({run.model.source!r}) cannot be resolved ({error}); give the "
                "stored model's source (model= / --model)"
            ) from error
    elif isinstance(model, ModelSource):
        model_source = model
    else:
        from dataclasses import replace

        model_source = ModelSource.from_config(
            replace(run.model, source=os.fspath(model))
        )
    from pyamplicol.loops.v2.induced import probe_carriers

    generator = Generator(config=resolution, progress=progress)
    generator._resolve_generation_resources()
    backend = generator._implementation()
    operation = getattr(backend, "check", None)
    if operation is None:
        raise GenerationError("generator backend does not support check")
    from pyamplicol.loops.v2.checks import CheckInterrupted, reporting

    interrupted = False
    with _CheckProgress(progress, requests, count, str(carrier)) as tracker:
        try:
            with reporting(tracker.status):
                checked = operation(
                    _process_set(requests),
                    model=model_source,
                    points=count,
                    seed=first,
                    precision=explicit,
                    stored=stored,
                    sqrt_s=energy,
                    arbitrary_digits=digits,
                    tolerance=tolerance,
                    cuts=cuts,
                    kinematics_improvement=kinematics_improvement,
                    kinematics_improvement_binary64=kinematics_improvement_binary64,
                    reduction_target=reduction_target,
                )
        except CheckInterrupted as error:
            checked = list(error.partial)
            interrupted = True
            tracker.interrupted = True
    return CheckReport(
        label,
        kind,
        count,
        first,
        str(carrier),
        tuple(c.arithmetic for c in probe_carriers(explicit))
        + (("arbitrary",) if explicit is None else ()),
        tuple(checked),
        "in memory through the generation service (nothing written): the "
        "request on the full tree kernels, widths zeroed outside the "
        "complex-mass scheme",
        round(time.perf_counter() - started, 3),
        interrupted=interrupted,
        tolerance=_check_tolerance(tolerance, reduction_target, run),
    )


def _check_tolerance(tolerance: Any, reduction_target: Any, run: Any) -> float:
    """The K a check judged with (``loops.v2.checks.tolerance``): the given
    tolerance, else the requested relative accuracy, else the default
    target."""

    if tolerance is not None:
        return float(tolerance)
    target = (
        reduction_target
        if reduction_target is not None
        else run.evaluation.reduction_target
    )
    if target is not None:
        return float(target)
    from pyamplicol.loops.v2.reduction import default_target

    return default_target()


class _CheckProgress:
    """``check``'s progress: an introductory notice (what is checked, which
    checks, how many points), then one task per test the check starts
    (``loops.v2.checks.status``), each finished when the next starts (in
    log mode one line per started and per finished test)."""

    def __init__(
        self, sink: ProgressSink | None, requests: Any, points: int, carrier: str
    ) -> None:
        self.sink = sink
        self.requests = requests
        self.points = points
        self.carrier = carrier
        self.current: tuple[str, float] | None = None
        self.count = 0
        self.interrupted = False
        self._adopted: object | None = None

    def __enter__(self) -> _CheckProgress:
        import time

        from pyamplicol.reporting import get_logger
        from pyamplicol.reporting.logging import notice
        from pyamplicol.reporting.progress import ProgressStart

        names = ", ".join(str(request.expression) for request in self.requests)
        notice(
            get_logger("cli"),
            "check",
            "%s: %d point(s), poles (Catani or finiteness), Ward, Goldstone; "
            "carriers %s",
            names,
            self.points,
            self.carrier,
        )
        self.begin = time.perf_counter()
        if self.sink is not None:
            self.sink.emit(
                ProgressStart(
                    "check",
                    f"Checking {len(self.requests)} process(es) at "
                    f"{self.points} point(s)",
                    details={"step": "regenerating the request in memory"},
                )
            )
        return self

    def status(self, text: str) -> None:
        import time

        from pyamplicol.reporting.progress import ProgressStart

        self._finish(True)
        if self.sink is None:
            return
        self.count += 1
        task = f"check-test-{self.count}"
        self.current = (task, time.perf_counter())
        self.sink.emit(ProgressStart(task, text, parent_task_id="check"))
        # The generation steps a test runs (a slice regenerated in memory)
        # report under it.
        from pyamplicol.generation.progress import adopt_task, release_task

        if self._adopted is not None:
            release_task(self._adopted)
        self._adopted = adopt_task(task, self.sink)

    def _finish(self, success: bool) -> None:
        import time

        from pyamplicol.reporting.progress import ProgressEnd

        if self.current is None or self.sink is None:
            return
        task, begin = self.current
        self.current = None
        elapsed = time.perf_counter() - begin
        self.sink.emit(
            ProgressEnd(
                task,
                success=success,
                message=None if success else "interrupted",
                elapsed_seconds=elapsed,
                # A test of a second or more leaves its line (and cost).
                details={"keep": elapsed >= 1.0},
            )
        )

    def __exit__(self, kind: Any, value: Any, traceback: Any) -> None:
        import time

        from pyamplicol.reporting.progress import ProgressEnd

        failed = kind is not None or self.interrupted
        self._finish(not failed)
        if self._adopted is not None:
            from pyamplicol.generation.progress import release_task

            release_task(self._adopted)
            self._adopted = None
        if self.sink is not None:
            self.sink.emit(
                ProgressEnd(
                    "check",
                    success=not failed,
                    message="interrupted" if self.interrupted else None,
                    elapsed_seconds=time.perf_counter() - self.begin,
                )
            )


def benchmark(
    target: Runtime | os.PathLike[str] | str,
    *,
    points: Momenta | None = None,
    config: BenchmarkConfig | RunConfig | None = None,
    progress: ProgressSink | None = None,
) -> BenchmarkResult | VirtualProfileResult:
    """Profile a generated artifact using a one-shot convenience function."""

    return BenchmarkRunner(config=config, progress=progress).run(target, points=points)


def reserve_symbols() -> None:
    """Reserve pyAmpliCol's aligned Symbolica symbol blocks in this process
    now (the scalar predicates and the first block of each canonical symbol
    pool), as its first generation, check, model compile or stored-state
    load otherwise does. Once per process: about 2.4 s and 340 MB, which any
    loop generation, check or UFO compile spends anyway; later calls return
    at once. Call it first in a process that also loads stored Symbolica
    states or expressions with Symbolica directly: one loaded before the
    reservation can hold those names at other ids, and the reservation then
    raises ``SymbolTableError``. A binary64 runtime, tree generation and
    planning never need it."""

    from pyamplicol._internal.physics.reservation import reserve

    reserve()


__all__ = [
    "BenchmarkRunner",
    "Generator",
    "Runtime",
    "benchmark",
    "check",
    "generate",
    "install_backend_factories",
    "load",
    "reserve_symbols",
]
