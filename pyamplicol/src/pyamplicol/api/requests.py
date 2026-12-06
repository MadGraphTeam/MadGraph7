# SPDX-License-Identifier: 0BSD
from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias

import pyamplicol as _pyamplicol
from pyamplicol._internal.physics.reservation import reserving
from pyamplicol.config import EvaluatorConfig

from .errors import ModelError

if TYPE_CHECKING:
    from pyamplicol.models.loading import CompiledModel

ModelSourceKind: TypeAlias = Literal[
    "built-in-sm",
    "built-in-sm-heft",
    "ufo",
    "json",
    "compiled",
    "prepared",
]
_PROCESS_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")


@dataclass(frozen=True, slots=True)
class ModelSource:
    """A built-in, packaged HEFT, UFO, JSON, or precompiled model input.

    Use :meth:`from_config` for a resolved run card or :meth:`from_path` for an
    external model. Calling :meth:`compile` produces the canonical serialized
    model consumed by process generation.
    """

    kind: ModelSourceKind
    path: Path | None = None
    restriction: Path | str | None = None
    simplify: bool = True

    def __post_init__(self) -> None:
        if self.kind not in (
            "built-in-sm",
            "built-in-sm-heft",
            "ufo",
            "json",
            "compiled",
            "prepared",
        ):
            raise ModelError(f"unsupported model source kind {self.kind!r}")
        if not isinstance(self.simplify, bool):
            raise ModelError("model simplify must be a boolean")
        if self.path is not None:
            try:
                resolved_path = (
                    Path(os.fspath(self.path)).expanduser().resolve(strict=False)
                )
            except TypeError as exc:
                raise ModelError("model path must be path-like or null") from exc
            object.__setattr__(self, "path", resolved_path)
        if self.restriction is not None:
            if isinstance(self.restriction, str):
                if not self.restriction or any(
                    character.isspace() for character in self.restriction
                ):
                    raise ModelError(
                        "model restriction names must be non-empty and contain no "
                        "whitespace"
                    )
            else:
                try:
                    resolved_restriction = (
                        Path(os.fspath(self.restriction))
                        .expanduser()
                        .resolve(strict=False)
                    )
                except TypeError as exc:
                    raise ModelError(
                        "model restriction must be a name, path-like, or null"
                    ) from exc
                object.__setattr__(self, "restriction", resolved_restriction)
        if self.kind in {"built-in-sm", "built-in-sm-heft"}:
            if self.path is not None:
                raise ModelError("built-in models have no public source path")
        elif self.kind in ("ufo", "json") and (
            self.path is None or not self.path.is_absolute()
        ):
            raise ModelError("external model paths must be absolute")
        elif self.path is not None and not self.path.is_absolute():
            raise ModelError("compiled model paths must be absolute")
        if isinstance(self.restriction, Path) and not self.restriction.is_absolute():
            raise ModelError("model restriction paths must be absolute")
        if self.kind == "built-in-sm-heft" and self.restriction is not None:
            from pyamplicol._internal.sm_heft import (
                DEFAULT_SM_HEFT_RESTRICTION,
                sm_heft_restriction,
            )

            try:
                restriction = sm_heft_restriction(self.restriction)
            except ValueError as exc:
                raise ModelError(str(exc)) from exc
            # The default card is the plain selector, so its identity and
            # artifacts are those of ``built_in_sm_heft()``.
            object.__setattr__(
                self,
                "restriction",
                None if restriction == DEFAULT_SM_HEFT_RESTRICTION else restriction,
            )

    @classmethod
    def built_in_sm(cls) -> ModelSource:
        return cls(kind="built-in-sm")

    @classmethod
    def built_in_sm_heft(cls, restriction: str | None = None) -> ModelSource:
        """Select the packaged Standard Model with scalar HEFT interactions.

        ``restriction`` names one of the packaged SM JSON model's
        ``restrict_<name>.json`` cards (for example ``"no_b_mass"``); ``None``
        or ``"default"`` selects ``restrict_default.json``.
        """

        return cls(kind="built-in-sm-heft", restriction=restriction)

    @classmethod
    def from_config(cls, config: object) -> ModelSource:
        """Create a source from the typed ``[model]`` run-card section.

        Restriction selectors such as ``default``, ``none``, or a loader-defined
        name remain names. Explicit restriction files are resolved relative to
        the selected UFO/JSON model by :meth:`from_path`.
        """

        from pyamplicol.config import ModelConfig

        if not isinstance(config, ModelConfig):
            raise TypeError("model source config must be a ModelConfig")
        if config.source == "built-in-sm":
            if config.restriction not in (None, "default"):
                raise ModelError(
                    "model restrictions can only be applied to external models"
                )
            if not config.simplify:
                raise ModelError(
                    "simplification cannot be disabled for the built-in Standard Model"
                )
            return cls.built_in_sm()
        from pyamplicol._internal.sm_heft import is_sm_heft_alias

        if is_sm_heft_alias(config.source):
            if not config.simplify:
                raise ModelError(
                    "simplification cannot be disabled for built-in-sm-heft"
                )
            return cls.built_in_sm_heft(restriction=config.restriction)
        return cls.from_path(
            config.source,
            restriction=config.restriction,
            simplify=config.simplify,
        )

    @classmethod
    def from_path(
        cls,
        path: os.PathLike[str] | str,
        restriction: os.PathLike[str] | str | None = None,
        simplify: bool = True,
    ) -> ModelSource:
        """Resolve an external source kind without importing Symbolica."""

        from pyamplicol._internal.packaged_models import resolve_model_path

        # A bare name of a shipped UFO model ("loop_sm") selects it when no
        # such path exists.
        source = resolve_model_path(os.fspath(path))
        if not source.exists():
            raise ModelError(f"model source does not exist: {source}")
        if source.is_dir():
            kind: ModelSourceKind = "ufo"
        elif source.is_file() and source.name.lower().endswith(".pyamplicol-model"):
            kind = "prepared"
        elif source.is_file() and source.suffix.lower() == ".json":
            lowered_name = source.name.lower()
            kind = (
                "compiled"
                if lowered_name.endswith(
                    (".pyamplicol-model.json", ".compiled-model.json")
                )
                else "json"
            )
        elif source.is_file():
            kind = "compiled"
        else:
            raise ModelError(f"model source is not a file or directory: {source}")

        restriction_value: Path | str | None = None
        if restriction is not None:
            raw_restriction = os.fspath(restriction)
            if not isinstance(raw_restriction, str):
                raise ModelError(
                    "model restriction must resolve to a text path or name"
                )
            restriction_path = Path(raw_restriction).expanduser()
            if not restriction_path.is_absolute():
                base = source if source.is_dir() else source.parent
                restriction_path = base / restriction_path
            restriction_path = restriction_path.resolve(strict=False)
            if restriction_path.is_file():
                restriction_value = restriction_path
            elif not isinstance(restriction, str) or _restriction_looks_like_path(
                raw_restriction
            ):
                raise ModelError(
                    f"model restriction file does not exist: {restriction_path}"
                )
            else:
                restriction_value = raw_restriction
        return cls(
            kind=kind,
            path=source,
            restriction=restriction_value,
            simplify=simplify,
        )

    @reserving
    def compile(
        self,
        *,
        cache_dir: os.PathLike[str] | str | None = None,
        use_cache: bool = True,
        require_supported: bool = True,
        prepared_output: os.PathLike[str] | str | None = None,
        evaluator: EvaluatorConfig | None = None,
    ) -> _pyamplicol.CompiledModel:
        """Compile or load this source and return its compiled-model handle.

        By default this only creates the canonical, portable model IR in memory.
        Supplying both ``prepared_output`` and ``evaluator`` additionally writes
        one self-contained ``.pyamplicol-model`` bundle containing exactly the
        requested evaluator backend pack. The returned handle is loaded from that
        bundle and can be passed directly to eager, recurrence, or on-the-fly
        generation.
        """

        if (prepared_output is None) != (evaluator is None):
            raise ModelError(
                "prepared model compilation requires both prepared_output and "
                "an EvaluatorConfig"
            )
        if evaluator is not None and not isinstance(evaluator, EvaluatorConfig):
            raise ModelError("evaluator must be an EvaluatorConfig or null")

        resolved_cache: Path | None = None
        if cache_dir is not None:
            try:
                resolved_cache = (
                    Path(os.fspath(cache_dir)).expanduser().resolve(strict=False)
                )
            except TypeError as exc:
                raise ModelError(
                    "model cache directory must be path-like or null"
                ) from exc
        resolved_prepared_output: Path | None = None
        if prepared_output is not None:
            try:
                resolved_prepared_output = (
                    Path(os.fspath(prepared_output)).expanduser().resolve(strict=False)
                )
            except TypeError as exc:
                raise ModelError(
                    "prepared model output must be path-like or null"
                ) from exc
            if not resolved_prepared_output.name.lower().endswith(".pyamplicol-model"):
                raise ModelError(
                    "prepared model output must end with '.pyamplicol-model'"
                )
        try:
            payload = _compile_model_source_payload(
                self,
                cache_dir=resolved_cache,
                use_cache=use_cache,
                require_supported=require_supported,
            )
            if resolved_prepared_output is not None:
                assert evaluator is not None
                from pyamplicol.models.prepared_compile import prepare_model_bundle

                prepared = prepare_model_bundle(
                    payload,
                    resolved_prepared_output,
                    evaluator=evaluator,
                )
                from pyamplicol.models.loading import load_compiled_model

                payload = load_compiled_model(prepared.output)
            from .models import _compiled_model_from_payload

            return _compiled_model_from_payload(payload)
        except ModelError:
            raise  # typed already (e.g. models.source_refusals)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise ModelError(str(exc)) from exc


def _compile_model_source_payload(
    source: ModelSource,
    *,
    cache_dir: Path | None,
    use_cache: bool,
    require_supported: bool,
) -> CompiledModel:
    """Compile one normalized source through the shared private boundary."""

    if source.kind == "built-in-sm-heft":
        from pyamplicol._internal.sm_heft import compile_sm_heft_source

        return compile_sm_heft_source(
            # The default selector's call is the one before restrictions.
            **(
                {}
                if source.restriction is None
                else {"restriction": source.restriction}
            ),
            cache_dir=cache_dir,
            use_cache=use_cache,
            require_supported=require_supported,
        )
    if source.kind == "built-in-sm":
        source_input: str | Path = source.kind
    elif source.path is not None:
        source_input = source.path
    else:
        raise ModelError("an in-memory compiled model source cannot be reloaded")
    from pyamplicol.models.loading import compile_model_source

    return compile_model_source(
        source_input,
        restriction=(
            "default" if source.restriction is None else os.fspath(source.restriction)
        ),
        simplify=source.simplify,
        cache_dir=cache_dir,
        use_cache=use_cache,
        require_supported=require_supported,
    )


def _restriction_looks_like_path(value: str) -> bool:
    path = Path(value)
    return (
        path.is_absolute()
        or path.parent != Path(".")
        or path.name.startswith("restrict_")
        or path.suffix.lower() in {".dat", ".json"}
    )


def _validate_delimiters(expression: str) -> None:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for character in expression:
        if character in "([{":
            stack.append(character)
        elif character in pairs and (not stack or stack.pop() != pairs[character]):
            raise ValueError("process expression has unbalanced delimiters")
    if stack:
        raise ValueError("process expression has unbalanced delimiters")


def _readable_process_name(expression: str) -> str:
    readable = expression.replace("~", "bar")
    readable = readable.replace(">", "_to_")
    readable = re.sub(r"[^A-Za-z0-9]+", "_", readable).strip("_").lower()
    if not readable or not readable[0].isalpha():
        readable = f"process_{readable}" if readable else "process"
    return readable


def _digest_process_name(expression: str) -> str:
    """The readable name with a digest of the normalized expression: distinct
    expressions give distinct names."""

    readable = _readable_process_name(expression)
    digest = hashlib.sha256(expression.encode("utf-8")).hexdigest()[:10]
    return f"{readable[:61]}_{digest}"


def _default_process_name(expression: str) -> str:
    readable = _readable_process_name(expression)
    if len(readable) <= 72:
        return readable
    return _digest_process_name(expression)


def _with_unique_default_names(
    requests: Sequence[ProcessRequest],
    automatic: Sequence[bool],
    reserved: Mapping[str, str] | None = None,
    blocked: Iterable[str] = (),
    identity: Callable[[str], str] | None = None,
) -> tuple[ProcessRequest, ...]:
    """Disambiguate automatic names that collide within one request list.

    The readable default name drops charge signs, case and punctuation, so
    distinct expressions (``u mu- > u mu-`` and ``u mu+ > u mu+``) can share
    it. Only the automatically named requests whose name is shared by another
    expression, by an explicitly named request, or by a ``reserved`` name
    (``name -> expression``: the processes of an artifact appended to) of
    another expression, or by a ``blocked`` name (a process alias, of the call
    or of the artifact appended to) take the digest form (``<readable>_<sha256
    of the expression>``); every other name is the default name, unchanged.
    Repeating the same expression stays a duplicate. ``identity`` (an
    append's: the process an expression names, by the appended artifact's
    model, the form of ``reserved``'s values) decides which expressions are
    the same; without it, the expressions' text.
    """

    def same(expression: str) -> str:
        return expression if identity is None else identity(expression)

    explicit = {
        request.name
        for request, auto in zip(requests, automatic, strict=True)
        if not auto
    }
    taken = dict(reserved or {})
    aliases = set(blocked)
    expressions_by_name: dict[str, set[str]] = {}
    for request, auto in zip(requests, automatic, strict=True):
        if auto:
            expressions_by_name.setdefault(request.name, set()).add(
                same(request.expression)
            )
    result: list[ProcessRequest] = []
    for request, auto in zip(requests, automatic, strict=True):
        if auto and (
            request.name in explicit
            or request.name in aliases
            or len(expressions_by_name[request.name]) > 1
            or taken.get(request.name, same(request.expression))
            != same(request.expression)
        ):
            request = ProcessRequest(
                expression=request.expression,
                name=_digest_process_name(request.expression),
                automatic_name=True,
            )
        result.append(request)
    return tuple(result)


def parse_process_requests(
    entries: Iterable[ProcessRequest | str | tuple[str, str | None]],
    *,
    reserved: Mapping[str, str] | None = None,
    blocked: Iterable[str] = (),
    identity: Callable[[str], str] | None = None,
) -> tuple[ProcessRequest, ...]:
    """Parse a list of process requests with injective automatic names.

    An entry is a ``ProcessRequest`` (named automatically when it records so,
    ``automatic_name``), an expression (named automatically) or an
    ``(expression, name)`` pair (``name=None``: named automatically).
    Automatic names that would collide between distinct expressions are
    disambiguated (``_with_unique_default_names``).
    """

    requests: list[ProcessRequest] = []
    automatic: list[bool] = []
    for entry in entries:
        if isinstance(entry, ProcessRequest):
            requests.append(entry)
            automatic.append(entry.automatic_name)
            continue
        if isinstance(entry, tuple):
            expression, name = entry
        else:
            expression, name = entry, None
        requests.append(ProcessRequest.parse(expression, name=name))
        automatic.append(name is None)
    return _with_unique_default_names(requests, automatic, reserved, blocked, identity)


@dataclass(frozen=True, slots=True)
class ProcessRequest:
    """One concrete or multiparticle process expression and its artifact name.

    ``automatic_name`` records that the name was derived from the expression
    (``parse`` without a name): such a name takes the digest form when it
    collides with another expression's name in one call or in the artifact an
    append extends (``_with_unique_default_names``); a name given by the user
    is kept and a collision is an error. It takes no part in equality."""

    expression: str
    name: str
    automatic_name: bool = field(default=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.expression, str) or not self.expression:
            raise ValueError("process expression must be a non-empty string")
        if not isinstance(self.name, str) or not _PROCESS_NAME.fullmatch(self.name):
            raise ValueError(
                "process name must start with a letter and contain only "
                "letters, digits, '.', '_', or '-'"
            )

    @classmethod
    def parse(cls, expression: str, *, name: str | None = None) -> ProcessRequest:
        """Normalize an expression and derive a stable readable name if omitted."""

        if not isinstance(expression, str):
            raise TypeError("process expression must be a string")
        if "\n" in expression or "\r" in expression:
            raise ValueError("one ProcessRequest may contain only one line")
        normalized = " ".join(expression.split())
        if not normalized:
            raise ValueError("process expression must not be empty")
        _validate_delimiters(normalized)
        from pyamplicol.processes.refusals import refuse_madloop_syntax

        # MG5_aMC syntax ([virt=QCD], QED=2, $, /, decay chains, @N) is a
        # listed refusal (tree and loop alike). A 1 -> n decay ('t > b w+') is
        # a process, at tree level and at one loop.
        refuse_madloop_syntax(normalized)
        if ">" not in normalized:
            raise ValueError("process expression must contain '>'")
        for segment in normalized.split(","):
            if ">" not in segment:
                continue
            if segment.count(">") != 1:
                raise ValueError("each process clause must contain exactly one arrow")
            sides = segment.split(">")
            if any(not side.strip() for side in sides):
                raise ValueError("each process arrow must have particles on both sides")
        selected_name = _default_process_name(normalized) if name is None else name
        return cls(
            expression=normalized, name=selected_name, automatic_name=name is None
        )


@dataclass(frozen=True, slots=True)
class ProcessAlias:
    """A public process alias backed by a generated concrete process.

    ``particle_permutation`` maps each stored representative external index to
    its public alias index. Incoming and outgoing legs may each be reordered,
    but a leg may not cross the process arrow. Runtime selectors and metadata
    are remapped to the alias automatically.
    """

    name: str
    process_name: str
    particle_permutation: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not _PROCESS_NAME.fullmatch(self.name):
            raise ValueError(f"invalid process alias name {self.name!r}")
        if not _PROCESS_NAME.fullmatch(self.process_name):
            raise ValueError(f"invalid aliased process name {self.process_name!r}")
        permutation = tuple(self.particle_permutation)
        if any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0
            for item in permutation
        ):
            raise ValueError("particle_permutation must contain non-negative integers")
        if permutation and sorted(permutation) != list(range(len(permutation))):
            raise ValueError("particle_permutation must be a complete permutation")
        object.__setattr__(self, "particle_permutation", permutation)


@dataclass(frozen=True, slots=True)
class ProcessSet:
    """A named collection of generation requests and optional crossing aliases."""

    requests: tuple[ProcessRequest, ...]
    aliases: tuple[ProcessAlias, ...] = ()

    def __post_init__(self) -> None:
        requests = tuple(self.requests)
        aliases = tuple(self.aliases)
        if not requests:
            raise ValueError("a ProcessSet must contain at least one request")
        if not all(isinstance(request, ProcessRequest) for request in requests):
            raise TypeError("ProcessSet.requests must contain ProcessRequest objects")
        if not all(isinstance(alias, ProcessAlias) for alias in aliases):
            raise TypeError("ProcessSet.aliases must contain ProcessAlias objects")
        # Automatic names of distinct expressions are made unique however the
        # requests were built (``ProcessRequest.automatic_name``); an alias
        # that targets a renamed request by its unique original name follows it.
        original_names = tuple(request.name for request in requests)
        requests = _with_unique_default_names(
            requests,
            tuple(request.automatic_name for request in requests),
            blocked=(alias.name for alias in aliases),
        )
        request_names = tuple(request.name for request in requests)
        renamed = {
            old: new
            for old, new in zip(original_names, request_names, strict=True)
            if old != new
            and original_names.count(old) == 1
            and old not in request_names
        }
        if renamed:
            aliases = tuple(
                ProcessAlias(
                    alias.name,
                    renamed.get(alias.process_name, alias.process_name),
                    alias.particle_permutation,
                )
                for alias in aliases
            )
        if len(set(request_names)) != len(request_names):
            repeated = sorted(
                {name for name in request_names if request_names.count(name) > 1}
            )
            raise ValueError(
                "ProcessSet request names must be unique; repeated: "
                + ", ".join(repr(name) for name in repeated)
            )
        alias_names = tuple(alias.name for alias in aliases)
        if len(set(alias_names)) != len(alias_names):
            raise ValueError("ProcessSet alias names must be unique")
        if set(alias_names).intersection(request_names):
            raise ValueError("process alias names may not shadow request names")
        unknown_targets = {
            alias.process_name
            for alias in aliases
            if alias.process_name not in request_names
        }
        if unknown_targets:
            raise ValueError(
                "process aliases refer to unknown requests: "
                + ", ".join(sorted(unknown_targets))
            )
        object.__setattr__(self, "requests", requests)
        object.__setattr__(self, "aliases", aliases)

    @classmethod
    def from_expressions(
        cls,
        expressions: Iterable[str],
        *,
        names: Sequence[str] = (),
        aliases: Iterable[ProcessAlias] = (),
    ) -> ProcessSet:
        """Build a process set from expressions using optional aligned names."""

        expression_tuple = tuple(expressions)
        name_tuple = tuple(names)
        if name_tuple and len(name_tuple) != len(expression_tuple):
            raise ValueError("process names must be empty or aligned with expressions")
        requests = parse_process_requests(
            (expression, name_tuple[index] if name_tuple else None)
            for index, expression in enumerate(expression_tuple)
        )
        return cls(requests=requests, aliases=tuple(aliases))


__all__ = [
    "ModelSource",
    "ModelSourceKind",
    "ProcessAlias",
    "ProcessRequest",
    "ProcessSet",
]
