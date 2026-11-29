# SPDX-License-Identifier: 0BSD
"""The aligned symbol blocks, reserved once per process before any load.

Symbolica orders terms by the packed little-endian bytes of symbol ids, so a
canonical symbol ``k`` sorts by ``k``'s own bytes only when its id is
``base + k`` with ``base`` divisible by 2^16 (``canonical_order``): the ids
must be contiguous, increasing ids are not enough (one id of other code
inside a block shifts the low bytes of every later symbol and reorders
them). Four pools need that: the scalar predicates (``pyamplicol_scalar_v1``),
the loop canonical symbols (``pyamplicol_v2_canonical``), the canonical
symbols (``pyamplicol_canonical``) and the canonical tensor heads
(``pyamplicol_canonical_tensor``).

The invariant: the allocator owns what it publishes. ``reserve`` claims the
predicates and block 0 of every pool (``claim``), once per process (about
2.4 s and 340 MB, already spent today by any loop generation, check or UFO
compile). A block is published only when every one of its names was first
registered by the allocator in that claim: none of them is in Symbolica's
symbol table before the claim, after it they hold consecutive ids from a
multiple of 2^16 above the table's size before the claim, and every symbol
returned carries exactly the attributes and tags the allocator asked for
(what Symbolica lets one read). Every product path that creates a Symbolica
symbol or loads a stored state or expression reserves first: the registry's
creations (``symbols._symbol``), the allocators, the load helpers here
(``load_state``, ``load_expression``) and the entries of the subsystems that
create symbols directly. A binary64 runtime, tree generation and planning on
the built-in model never create a symbol in Python's Symbolica and never
reserve.

One critical section, one state. Every claim (the reservation, a growth)
and every load's accounting holds the allocator's claim, ``_STATE["claim"]``:
taken by one atomic test-and-set (``dict.setdefault``) as the first act,
before any check, and released last. Only its holder writes ``published``,
``failed`` and the pools' sizes and caps, and ``published`` and ``failed``
are never both set. Another thread waits for the claim; a call on the
claiming thread itself (a signal handler, a Symbolica callback), at any
instant of the claim, finds the claim held by its own thread and is refused
with ``SymbolTableError`` at once, so the outer call never meets a half-done
claim of its own. A child forked while a claim was held, in any thread, finds
that claim held by its parent and refuses with ``SymbolTableForkError``. No
at-fork hook is installed.

Beyond block 0 the allocators grow a pool lazily (``growing``), each block
claimed the same way and published only whole. A load holds the claim
around its accounting, so it is charged only with the names it registered:
one that registers a name the allocator would create past a pool's
published range (``is_reserved_name``: ``c70000``, never ``c070000``) caps
that pool (Symbolica cannot remove a symbol), and its next growth is refused
with ``SymbolTableError`` naming the load. A failed growth caps its pool the
same way. Nothing else is affected.

Every failure is a ``SymbolTableError`` naming the cause, never a wrong
value. One limit: Symbolica does not let one read a symbol's attached
functions (a normalisation, evaluation or other callback), so a thread of
the host that registers names in pyAmpliCol's private namespaces while
pyAmpliCol is claiming them is not supported.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from os import PathLike
from threading import Condition, get_ident
from typing import Any, TypeVar

BLOCK = 1 << 16
PREDICATE_NAMESPACE = "pyamplicol_scalar_v1"
LOOP_CANONICAL_NAMESPACE = "pyamplicol_v2_canonical"
CANONICAL_NAMESPACE = "pyamplicol_canonical"
CANONICAL_TENSOR_NAMESPACE = "pyamplicol_canonical_tensor"
PREDICATE_NAMES = (
    "truth",
    "equal",
    "less",
    "less_equal",
    "real_part",
    "imaginary_part",
)
# The pools that grow past block 0 (the tensor heads and the predicates are
# one block each).
GROWING_POOLS = (LOOP_CANONICAL_NAMESPACE, CANONICAL_NAMESPACE)
# No name the allocator writes has more digits (a pool of 10^18 symbols).
_INDEX_DIGITS = 18
_R = TypeVar("_R")

# ``claim`` (present only while held): the (process id, thread, what)
# holding the allocator's claim; taken by ``dict.setdefault`` (one atomic
# step) and removed by its holder.
# ``published``: block 0 of every pool and the predicates exist, owned and
# verified. ``failed``: why the reservation failed in this process, as
# (error type, message): raised again, as a fresh error, on every use.
# ``capped``: per growing pool, why it cannot grow. ``sizes``: the published
# size of each growing pool. ``partial``: per block (its first name) whose
# claim was interrupted after it began registering, the table's size before
# that claim and its padding: the next claim of that block resumes it
# (``claim``); removed when the block is published (``settle``). Only the
# claim's holder writes these.
_STATE: dict[str, Any] = {
    "partial": {},
    "published": False,
    "failed": None,
    "capped": {},
    "sizes": {},
}
# One condition per process id, for the threads waiting for the claim: a
# child process never waits on its parent's.
_WAITING: dict[int, Condition] = {}
# Test hooks at the steps of a claim (``_hook``): point -> callable(what).
_HOOKS: dict[str, Callable[[str], None]] = {}


def _hook(point: str, what: str) -> None:
    action = _HOOKS.get(point)
    if action is not None:
        action(what)


def published() -> bool:
    """Whether this process's reserved blocks exist, owned and verified."""

    return bool(_STATE["published"])


def _holder() -> tuple[int, int, str] | None:
    holder: tuple[int, int, str] | None = _STATE.get("claim")
    return holder


def reserving_here() -> bool:
    """Whether this thread of this process holds the allocator's claim."""

    holder = _holder()
    return holder is not None and holder[:2] == (os.getpid(), get_ident())


def is_reserved_name(name: str) -> tuple[str, int] | None:
    """The (pool, index) of ``name`` when it is exactly a name the allocator
    creates (a scalar predicate, ``<pool>::c<k>`` with ``k`` written as
    Python writes it, a tensor head below 2^16), else None: ``c070000``,
    ``c+5``, a run of zeros, padding and every other name are ordinary."""

    namespace, separator, local = name.partition("::")
    if not separator:
        return None
    if namespace == PREDICATE_NAMESPACE:
        if local in PREDICATE_NAMES:
            return namespace, PREDICATE_NAMES.index(local)
        return None
    if namespace not in (
        LOOP_CANONICAL_NAMESPACE,
        CANONICAL_NAMESPACE,
        CANONICAL_TENSOR_NAMESPACE,
    ):
        return None
    digits = local[1:]
    if (
        local[:1] != "c"
        or not digits.isascii()
        or not digits.isdigit()
        or len(digits) > _INDEX_DIGITS
        or (len(digits) > 1 and digits[0] == "0")
    ):
        return None
    index = int(digits)
    if namespace == CANONICAL_TENSOR_NAMESPACE and index >= BLOCK:
        return None
    return namespace, index


def _symbol_table_error(message: str) -> Exception:
    from pyamplicol.api.errors import SymbolTableError

    return SymbolTableError(message)


def _forked_error(holder: tuple[int, int, str]) -> Exception:
    from pyamplicol.api.errors import SymbolTableForkError

    return SymbolTableForkError(
        "this process was forked while another thread of its parent was "
        f"{holder[2]}: its Symbolica symbol table may hold part of that work. "
        "Fork before the first pyAmpliCol generation, check, compile or load "
        "(or after it has returned), or use the spawn start method"
    )


# The error of a call that re-enters the claim on its own thread (a private
# ``SymbolTableError``; ``_reentry_type``).
_REENTRY: list[type[Exception]] = []


def _reentry_type() -> type[Exception]:
    if not _REENTRY:
        from pyamplicol.api.errors import SymbolTableError

        class SymbolTableReentry(SymbolTableError):
            """A pyAmpliCol call on the thread that holds the claim."""

        _REENTRY.append(SymbolTableReentry)
    return _REENTRY[0]


def _reentry_error(what: str, holder: tuple[int, int, str]) -> Exception:
    return _reentry_type()(
        f"{what} was called on the thread that is {holder[2]} (from a signal "
        "handler or a callback of Symbolica): that claim is in progress and "
        "cannot be waited for on its own thread. Call it again after the "
        "interrupted pyAmpliCol call returns"
    )


def refuse_reentry(what: str) -> None:
    """Raise when this thread holds the claim (a call that interrupted it),
    or when the claim was inherited from a parent process."""

    holder = _holder()
    if holder is None:
        return
    if holder[0] != os.getpid():
        raise _forked_error(holder)
    if holder[1] == get_ident():
        raise _reentry_error(what, holder)


# Kept for the callers of r6.
_refuse_reentry = refuse_reentry


@contextmanager
def _claimed(what: str) -> Iterator[None]:
    """Hold the allocator's claim: this call's own token is made first; the
    atomic test-and-set that takes the claim is the first statement inside
    the ``try`` whose ``finally`` releases it, and that ``finally`` removes
    the claim only when the stored token is this call's own, so an exception
    that leaves the call at any instant (a ``KeyboardInterrupt``, one raised
    by a signal handler) never leaves a claim without its call. The claim is
    waited for when another thread of this process holds it, refused at
    once when this thread holds it (re-entry) or when it was inherited from
    the parent process (fork)."""

    _hook("enter", what)
    pid, thread = os.getpid(), get_ident()
    token = (pid, thread, what, object())
    waiting = _WAITING.setdefault(pid, Condition())
    try:
        while True:
            holder = _STATE.setdefault("claim", token)
            if holder is token:
                break
            if holder[0] != pid:
                raise _forked_error(holder)
            if holder[1] == thread:
                raise _reentry_error(what, holder)
            with waiting:
                waiting.wait(0.05)
        _hook("claimed", what)
        yield
    finally:
        if _STATE.get("claim") is token:
            _STATE.pop("claim", None)
            with waiting:
                waiting.notify_all()
            _hook("released", what)


def _fresh_failure() -> Exception:
    kind, message = _STATE["failed"]
    return kind(message)


def reserve() -> None:
    """Claim, verify and publish the scalar predicates and block 0 of every
    canonical pool, once per process (module docstring); a no-op once they
    are published, refused on the thread that holds the claim."""

    refuse_reentry("pyAmpliCol's reservation of its aligned symbol blocks")
    if _STATE["published"]:
        return
    with _claimed("reserving the aligned blocks"):
        if _STATE["published"]:
            return
        if _STATE["failed"] is not None:
            raise _fresh_failure() from None
        try:
            from .. import symbol_audit

            symbol_audit.at_reservation()
            _create_blocks()
        except BaseException as error:
            if _interruption(error):
                # From outside (a KeyboardInterrupt, an exception raised by a
                # signal handler): nothing is marked failed; the next call
                # resumes the interrupted claim (``claim``).
                raise
            failure = _failure(error)
            _STATE["failed"] = (type(failure), str(failure))
            if failure is error:
                raise
            raise failure from error
        _STATE["published"] = True
        _hook("published", "reserving the aligned blocks")


def _interruption(error: BaseException) -> bool:
    """Whether ``error`` left the claim from outside rather than as one of
    its refusals: not an ``Exception`` (``KeyboardInterrupt``,
    ``SystemExit``), a re-entering call's refusal, or raised inside a Python
    signal handler that interrupted the claim (one of its frames runs the
    code of an installed handler)."""

    import signal

    if not isinstance(error, Exception) or isinstance(error, _reentry_type()):
        return True
    handlers = set()
    for number in signal.valid_signals():
        try:
            handler = signal.getsignal(number)
        except (OSError, ValueError):
            continue
        code = getattr(handler, "__code__", None)
        if code is not None:
            handlers.add(code)
    trace = error.__traceback__
    while trace is not None:
        if trace.tb_frame.f_code in handlers:
            return True
        trace = trace.tb_next
    return False


def _failure(error: BaseException) -> Exception:
    from pyamplicol.api.errors import SymbolTableError

    if isinstance(error, SymbolTableError):
        return error
    return SymbolTableError(
        "pyAmpliCol could not reserve its aligned Symbolica symbol blocks in "
        f"this process ({type(error).__name__}: {error}). Either a stored "
        "Symbolica state or expression naming pyAmpliCol's canonical symbols "
        "or scalar predicates was loaded with Symbolica directly before "
        "pyAmpliCol reserved them, or another thread created Symbolica symbols "
        "during the reservation. Load stored states through pyAmpliCol, or "
        "call pyamplicol.reserve_symbols() first, before any other Symbolica "
        "work, in a fresh process"
    )


def _create_blocks() -> None:
    """The blocks not published yet, in their order (a call resuming an
    interrupted reservation skips those already published)."""

    from pyamplicol.loops.scalar_frontend import _PREDICATES, _create_predicates
    from pyamplicol.loops.v2.assemble import _grow_canonical_symbols

    from . import canonical_order

    if not _PREDICATES:
        _create_predicates()
    _grow_canonical_symbols(BLOCK)
    if not canonical_order._POOL:
        canonical_order._new_blocks()
    elif not canonical_order._TENSOR_POOL:
        canonical_order._new_tensor_block()


def _lookup(names: Sequence[str]) -> list[Any]:
    """The symbols ``names``, which exist (registered by an interrupted
    claim this call resumes), without creating any."""

    from symbolica import S

    from . import symbols as registry

    with registry._construction_lock():
        return [S(name) for name in names]


def settle(first: str) -> None:
    """The block whose first name is ``first`` is published (its allocator,
    holding the claim): nothing of it is left to resume."""

    _STATE["partial"].pop(first, None)


def _register(
    names: Sequence[str], attributes: Mapping[str, Any] | None = None
) -> list[Any]:
    """Create ``names`` with Symbolica directly, under the registry's
    construction lock: the allocator's own creations, which never pass
    through a trigger. Plain symbols enter the registry's cache."""

    from symbolica import S

    from . import symbols as registry

    options = dict(attributes or {})
    with registry._construction_lock():
        heads = [S(name, **options) for name in names]
        if not options:
            for name, head in zip(names, heads, strict=True):
                registry._SYMBOL_CACHE.setdefault((name, False), head)
    return heads


def _expected(head: Any, options: Mapping[str, Any]) -> str | None:
    """Why ``head`` does not carry exactly the attributes and tags in
    ``options`` (what Symbolica exposes: ``get_attributes``, ``get_tags``,
    the user data), else None."""

    flags = {
        name
        for name in (
            "is_symmetric",
            "is_antisymmetric",
            "is_cyclesymmetric",
            "is_linear",
            "is_flat",
            "is_scalar",
            "is_real",
            "is_integer",
            "is_positive",
        )
        if options.get(name)
    }
    found = {
        str(attribute).rsplit(".", 1)[-1].lower() for attribute in head.get_attributes()
    }
    wanted = {name[3:] for name in flags}
    if found != wanted:
        return f"attributes {sorted(found)} instead of {sorted(wanted)}"
    tags = list(options.get("tags") or [])
    if list(head.get_tags()) != tags:
        return f"tags {head.get_tags()} instead of {tags}"
    try:
        data = head.get_symbol_data()
    except Exception:
        data = None
    if data not in (None, {}, [], ""):
        return "user data"
    return None


def claim(
    names: Sequence[str],
    *,
    padding: str,
    attributes: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    padding_attributes: Mapping[str, Any] | None = None,
    size: int = BLOCK,
) -> list[Any]:
    """Create ``names`` as one owned block (module docstring): refused,
    before anything is created, when one of them is already in Symbolica's
    symbol table; then padding (``<padding><k>``) to the next multiple of
    ``size`` ids and the names, which must hold the consecutive ids from
    there, above the table's size before the claim, each with exactly the
    attributes and tags asked for. The caller holds the allocator's claim
    (``reserve`` or ``growing``). ``attributes``: one mapping for every name,
    or one per name."""

    from symbolica import Expression

    what = f"{names[0]} ... {names[-1]}"
    table = Expression.get_all_symbol_names()
    record = _STATE["partial"].get(names[0])
    if record is not None:
        # An earlier claim of this block was interrupted: resume it when
        # everything defined since it began is its own (its padding, then a
        # first part of its names), else refuse.
        before, gap = record
        planned = [f"{padding}{k}" for k in range(gap)] + list(names)
        made = list(table[before:])
        if len(made) > len(planned) or made != planned[: len(made)]:
            raise _symbol_table_error(
                f"the interrupted claim of {what} cannot resume: other symbols "
                "were created in Symbolica's symbol table after it began. Run "
                "this work in a fresh process"
            )
        done = len(made)
    else:
        before = len(table)
        defined = set(table)
        for name in names:
            if name in defined:
                raise _symbol_table_error(
                    f"{name} existed in Symbolica's symbol table before pyAmpliCol "
                    "claimed its aligned block (a stored state or expression loaded "
                    "with Symbolica directly, or a symbol created by other code): "
                    "pyAmpliCol does not take a reserved name it did not create, "
                    "whatever its id or attributes. Load stored states through "
                    "pyAmpliCol, or call pyamplicol.reserve_symbols() first, before "
                    "any other Symbolica work, in a fresh process"
                )
        gap = -before % size
        done = 0
        _STATE["partial"][names[0]] = (before, gap)
    _hook("precheck", what)
    if done < gap:
        _register([f"{padding}{k}" for k in range(done, gap)], padding_attributes)
    _hook("padding", what)
    kept = max(0, done - gap)
    if attributes is None or isinstance(attributes, Mapping):
        options = [dict(attributes or {})] * len(names)
        heads = _lookup(names[:kept]) + _register(names[kept:], attributes)
    else:
        options = [dict(item) for item in attributes]
        heads = _lookup(names[:kept]) + [
            _register([name], item)[0]
            for name, item in zip(names[kept:], options[kept:], strict=True)
        ]
    _hook("registered", what)
    table = Expression.get_all_symbol_names()
    start = before + gap
    if start % size or list(table[start : start + len(names)]) != list(names):
        raise _symbol_table_error(
            f"{what} do not hold the consecutive Symbolica ids from {start} (a "
            f"multiple of {size} above the {before} symbols defined before the "
            "claim): another thread created Symbolica symbols during the claim, "
            "so the block cannot order its symbols by their offsets"
        )
    for name, head, item in zip(names, heads, options, strict=True):
        mismatch = _expected(head, item)
        if mismatch is not None:
            raise _symbol_table_error(
                f"{name} carries {mismatch} after pyAmpliCol registered it: "
                "other code registered it during the claim, so it is not "
                "pyAmpliCol's symbol"
            )
    _hook("verified", what)
    return heads


def check_aligned_ids(block: list[Any], size: int = BLOCK) -> None:
    """Raise ``SymbolTableError`` unless the symbols of a block hold
    consecutive ids from a multiple of ``size``.

    Symbolica lists the defined symbols in id order
    (``Expression.get_all_symbol_names``); a listing in another order fails
    this check, it never passes it wrongly."""

    from symbolica import Expression

    names = Expression.get_all_symbol_names()
    wanted = [symbol.get_name() for symbol in block]
    try:
        start = names.index(wanted[0])
    except ValueError:
        start = -1
    if start < 0 or start % size or names[start : start + len(wanted)] != wanted:
        raise _symbol_table_error(
            f"{wanted[0]} ... {wanted[-1]} do not hold consecutive Symbolica ids "
            f"from a multiple of {size}: the symbol ids are misaligned, so "
            "compiled records would depend on the process history"
        )


@contextmanager
def growing(pool: str) -> Iterator[None]:
    """The section in which an allocator claims the next block of ``pool``,
    holding the allocator's claim: refused with ``SymbolTableError`` when
    the pool is capped; any failure inside caps it (the names it created
    cannot be removed) and comes out as ``SymbolTableError``."""

    reserve()
    what = f"growing the {pool} pool"
    refuse_reentry(f"the growth of the {pool} canonical symbols")
    with _claimed(what):
        reason = _STATE["capped"].get(pool)
        if reason is not None:
            raise _symbol_table_error(
                f"pyAmpliCol cannot create more {pool} canonical symbols in this "
                f"process: {reason}. Run this work in a fresh process"
            )
        try:
            yield
        except BaseException as error:
            from pyamplicol.api.errors import SymbolTableError

            if _interruption(error):
                # From outside: the pool is not capped; the next growth
                # resumes the interrupted claim (``claim``).
                raise
            message = (
                str(error)
                if isinstance(error, SymbolTableError)
                else f"{type(error).__name__}: {error}"
            )
            _STATE["capped"].setdefault(
                pool, f"growing it failed ({message}), at ids no block can hold"
            )
            if isinstance(error, SymbolTableError) or not isinstance(error, Exception):
                raise
            raise _symbol_table_error(
                f"pyAmpliCol could not grow its {pool} canonical symbols: {message}"
            ) from error
        _hook("published", what)


def publish_size(pool: str, size: int) -> None:
    """Record ``pool``'s published size (its allocator, holding the claim,
    after a verified block)."""

    _STATE["sizes"][pool] = size


def _after_load(before: int, what: str) -> None:
    """Cap every growing pool for which the load registered a name the
    allocator would create past the pool's published range. The load's new
    names follow the ``before`` names already defined (Symbolica appends new
    symbols in id order), and no claim runs meanwhile (the caller holds the
    allocator's claim)."""

    from symbolica import Expression

    for name in Expression.get_all_symbol_names()[before:]:
        reserved = is_reserved_name(name)
        if reserved is None or reserved[0] not in GROWING_POOLS:
            continue
        pool, index = reserved
        if index >= _STATE["sizes"].get(pool, 0):
            _STATE["capped"].setdefault(
                pool,
                f"loading {what} registered {name}, at an id no aligned block can "
                "hold (Symbolica cannot remove a symbol)",
            )


def _guarded_load(what: str, load: Callable[[], _R]) -> _R:
    from symbolica import Expression

    reserve()
    refuse_reentry(f"loading {what}")
    with _claimed(f"loading {what}"):
        before = len(Expression.get_all_symbol_names())
        try:
            return load()
        finally:
            _after_load(before, what)


def load_state(state: bytes) -> Any:
    """``symbolica.Evaluator.load(state)`` after the reservation; the only
    way the product loads a stored evaluator state."""

    from symbolica import Evaluator

    return _guarded_load("a stored evaluator state", lambda: Evaluator.load(state))


def load_expression(source: str | PathLike[str] | bytes) -> Any:
    """``symbolica.Expression.load(source)`` (a file or saved bytes) after
    the reservation; the only way the product loads a stored expression."""

    from symbolica import Expression

    argument = source if isinstance(source, bytes) else os.fspath(source)
    return _guarded_load("a stored expression", lambda: Expression.load(argument))


def reserving(function: Callable[..., _R]) -> Callable[..., _R]:
    """``function``, the entry of a subsystem that creates Symbolica symbols
    directly (not through the registry), reserving first."""

    from functools import wraps

    @wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> _R:
        reserve()
        return function(*args, **kwargs)

    return wrapper


__all__ = [
    "BLOCK",
    "PREDICATE_NAMES",
    "check_aligned_ids",
    "claim",
    "growing",
    "is_reserved_name",
    "load_expression",
    "load_state",
    "publish_size",
    "published",
    "refuse_reentry",
    "reserve",
    "reserving",
]
