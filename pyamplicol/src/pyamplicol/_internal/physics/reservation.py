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
and every load's accounting runs holding this process's claim lock
(``_locked``), released whenever the claim acquired it, a
``KeyboardInterrupt`` at any instruction included. Beside the lock, and
written only while it is held: the owner of the claim in progress,
``_STATE["owner"]`` (process id, thread, what), for the re-entry and fork
refusals, and ``published``, ``failed`` and the pools' sizes and caps;
``published`` and ``failed`` are never both set.

Where a claim runs. On one helper thread per process (``_Helper``, a
bounded-start daemon, ``_internal.threads``): the calling thread hands the
claim over, with a copy of its context, and waits in slices. A signal
handler running on the waiting thread runs at once; a ``KeyboardInterrupt``
ends the wait at once while the claim completes on the helper, and a
pyAmpliCol call made by a handler queues behind it and is served. No
signal handler, disposition or flag is touched. A synchronous Symbolica
callback that calls pyAmpliCol during a claim runs on the helper, finds the
claim owned by its own thread and is refused with ``SymbolTableError``. On
the calling thread itself (inline) when no helper may run: Symbolica in
restricted mode (no licence and no package key in effect: Symbolica admits
one thread, and a second one aborts the process; decided once per process
by ``symbolica.is_licensed()`` asked from this module), a helper that could
not start, or an interpreter that is finalising. Inline, a signal handler
calling pyAmpliCol during the claim is refused like a callback, and an
interruption in the middle of a claim's registrations leaves a partial
block: that claim fails, and every later one refuses, typed, saying the
reservation was interrupted and the process must be restarted. A child
forked while a claim was in progress, in any thread, finds that claim owned
by its parent and refuses with ``SymbolTableForkError``; a thread waiting
for a claim in a forked child (a handler that forked) does too. No at-fork
hook is installed.

Beyond block 0 the allocators grow a pool lazily (``grow``), each block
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

import contextvars
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from os import PathLike
from queue import SimpleQueue
from threading import Lock, RLock, Thread, get_ident
from typing import Any, Generic, TypeVar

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

# ``owner``: the (process id, thread, what) of the claim in progress, else
# None; written by the claim right after it takes the claim lock, cleared
# first when it ends, before the lock is released.
# ``published``: block 0 of every pool and the predicates exist, owned and
# verified. ``failed``: why the reservation failed in this process, as
# (error type, message): raised again, as a fresh error, on every use.
# ``capped``: per growing pool, why it cannot grow. ``sizes``: the published
# size of each growing pool. All five are written only under the claim lock.
_STATE: dict[str, Any] = {
    "owner": None,
    "published": False,
    "failed": None,
    "capped": {},
    "sizes": {},
}
# Per process id (a child never uses its parent's): the claim lock, the
# helper, and whether a helper may run.
_LOCKS: dict[int, Any] = {}
_HELPERS: dict[int, _Helper] = {}
_LICENSED: dict[int, bool] = {}
# How long a waiter waits before it checks again (seconds).
_SLICE = 0.05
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
    holder: tuple[int, int, str] | None = _STATE["owner"]
    return holder


def reserving_here() -> bool:
    """Whether this thread of this process runs the claim in progress."""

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
        f"{what} was called on the thread that is {holder[2]} (from a "
        "callback of Symbolica, or a signal handler when Symbolica runs in "
        "restricted mode): that claim is in progress and cannot be waited "
        "for on its own thread. Call it again after the interrupted "
        "pyAmpliCol call returns"
    )


def refuse_reentry(what: str) -> None:
    """Raise when this thread runs the claim in progress (a call that
    interrupted it), or when the claim was inherited from a parent
    process."""

    holder = _holder()
    if holder is None:
        return
    if holder[0] != os.getpid():
        raise _forked_error(holder)
    if holder[1] == get_ident():
        raise _reentry_error(what, holder)


# Kept for the callers of r6.
_refuse_reentry = refuse_reentry


def _locked(what: str, body: Callable[[], _R]) -> _R:
    """Run ``body`` on this thread holding this process's claim lock, with
    ``owner`` set (module docstring). The lock is acquired inside the
    ``try`` and the ``finally`` releases it whenever this call acquired it:
    there, ``owner`` is cleared first when it is this call's own (a test and
    a store, no call: nothing runs between them), and the first call is the
    release, which the lock (an ``RLock``) refuses unless this thread
    acquired it. A ``with`` statement is not enough: CPython 3.14 enters it
    through an ordinary call, after which a signal handler can raise before
    the block's protection begins. The lock is waited for in slices, so a
    claim inherited from a parent process (a signal handler that forked) is
    refused instead of waited for ever. Re-entry on the owning thread is
    refused before this (``refuse_reentry``); a signal handler that calls
    pyAmpliCol between the acquisition and ``owner`` runs its own claim
    whole (the lock is re-entrant)."""

    pid = os.getpid()
    lock = _LOCKS.setdefault(pid, RLock())
    token = (pid, get_ident(), what)
    try:
        while not lock.acquire(timeout=_SLICE):
            holder = _holder()
            if holder is not None and holder[0] != pid:
                raise _forked_error(holder)
            if os.getpid() != pid:
                raise _forked_error((pid, 0, what))
        holder = _holder()
        if holder is not None and holder[0] != pid:
            raise _forked_error(holder)
        _STATE["owner"] = token
        _hook("claimed", what)
        result = body()
    finally:
        owned = _STATE["owner"] is token
        if owned:
            _STATE["owner"] = None
        try:
            if owned:
                _hook("releasing", what)
        finally:
            # Not contextlib.suppress: entering a ``with`` is itself a call
            # after which a handler could raise before the release.
            try:  # noqa: SIM105
                lock.release()
            except RuntimeError:
                pass  # this call did not acquire the lock
    _hook("released", what)
    return result


class _Job(Generic[_R]):
    """One claim handed to the helper: run in the caller's copied context;
    its result or exception. ``done``: a lock created held, released once by
    the helper when the claim has ended (not an ``Event``: its ``set`` takes
    a lock that a waiter interrupted inside ``Event.wait`` could leave held,
    and the helper would wait for it for ever; a release never waits)."""

    def __init__(self, what: str, body: Callable[[], _R]) -> None:
        self.what = what
        self.body: Callable[[], _R] | None = body
        self.context = contextvars.copy_context()
        self.done = Lock()
        self.done.acquire()
        self.result: _R | None = None
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            assert self.body is not None
            self.result = self.context.run(_locked, self.what, self.body)
        except BaseException as error:
            self.error = error
        finally:
            self.body = None
            self.done.release()


class _Helper:
    """The thread that runs this process's claims (module docstring); its
    queue is a ``SimpleQueue``, whose ``put`` a signal handler may call."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.jobs: SimpleQueue[_Job[Any]] = SimpleQueue()
        self.thread: Thread | None = None

    def serve(self) -> None:
        while True:
            job = self.jobs.get()
            job.run()
            del job

    def run(self, what: str, body: Callable[[], _R]) -> _R:
        """Hand the claim over and wait for it in slices; a
        ``KeyboardInterrupt`` (or any exception of a signal handler) ends
        the wait, never the claim."""

        job = _Job(what, body)
        thread = self.thread
        assert thread is not None
        self.jobs.put(job)
        while not job.done.acquire(timeout=_SLICE):
            if os.getpid() != self.pid:
                raise _forked_error((self.pid, 0, what))
            if not thread.is_alive():
                raise _symbol_table_error(
                    f"pyAmpliCol's symbol-table helper thread stopped before {what} "
                    "ended (the interpreter is shutting down)"
                )
        error, job.error = job.error, None
        if error is not None:
            raise error
        return job.result  # type: ignore[return-value]


def _helper() -> _Helper | None:
    """This process's helper, started on first use; None when claims run
    inline (module docstring): restricted mode, a helper that could not
    start or is still starting, an interpreter that is finalising, or a
    call on the helper itself."""

    pid = os.getpid()
    if sys.is_finalizing():
        return None
    licensed = _LICENSED.get(pid)
    if licensed is None:
        # Asked from this module, a frame of the package: true when a
        # licence or pyAmpliCol's library key unlocks Symbolica here.
        try:
            from symbolica import is_licensed

            licensed = bool(is_licensed())
        except Exception:
            licensed = False
        licensed = _LICENSED.setdefault(pid, licensed)
    if not licensed:
        return None
    helper = _HELPERS.get(pid)
    if helper is None:
        candidate = _Helper(pid)
        helper = _HELPERS.setdefault(pid, candidate)
        if helper is candidate:
            from ..threads import start_auxiliary

            candidate.thread = start_auxiliary(
                candidate.serve, name="pyamplicol-symbol-claims"
            )
    thread = helper.thread
    if thread is None or thread.ident == get_ident():
        return None
    return helper


def _claim(what: str, body: Callable[[], _R]) -> _R:
    """Run ``body`` as one claim (module docstring), on the helper or
    inline; refused at once on the thread that runs the claim in progress,
    or when the claim was inherited from a parent process."""

    _hook("enter", what)
    refuse_reentry(what)
    helper = _helper()
    result = _locked(what, body) if helper is None else helper.run(what, body)
    _hook("returned", what)
    return result


def _fresh_failure() -> Exception:
    kind, message = _STATE["failed"]
    return kind(message)


def _table_size() -> int:
    from symbolica import Expression

    return len(Expression.get_all_symbol_names())


def reserve() -> None:
    """Claim, verify and publish the scalar predicates and block 0 of every
    canonical pool, once per process (module docstring); a no-op once they
    are published, refused on the thread that runs a claim."""

    refuse_reentry("pyAmpliCol's reservation of its aligned symbol blocks")
    if _STATE["published"]:
        return
    _claim("reserving the aligned blocks", _reserve_claimed)


def _reserve_claimed() -> None:
    if _STATE["published"]:
        return
    if _STATE["failed"] is not None:
        raise _fresh_failure() from None
    before = _table_size()
    try:
        from .. import symbol_audit

        symbol_audit.at_reservation()
        _create_blocks()
    except BaseException as error:
        if not isinstance(error, Exception) and _table_size() == before:
            # Interrupted before it registered anything: nothing to refuse.
            raise
        failure = _failure(error)
        _STATE["failed"] = (type(failure), str(failure))
        if failure is error or not isinstance(error, Exception):
            raise
        raise failure from error
    _STATE["published"] = True
    _hook("published", "reserving the aligned blocks")


def _failure(error: BaseException) -> Exception:
    from pyamplicol.api.errors import SymbolTableError

    if isinstance(error, SymbolTableError) and not isinstance(error, _reentry_type()):
        return error
    if not isinstance(error, Exception):
        return SymbolTableError(
            "pyAmpliCol's reservation of its aligned Symbolica symbol blocks "
            f"was interrupted ({type(error).__name__}) after it had registered "
            "part of them: those symbols cannot be removed, so no aligned block "
            "can be completed in this process. Restart the process"
        )
    return SymbolTableError(
        "pyAmpliCol could not reserve its aligned Symbolica symbol blocks in "
        f"this process ({type(error).__name__}: {error}). Either a stored "
        "Symbolica state or expression naming pyAmpliCol's canonical symbols "
        "or scalar predicates was loaded with Symbolica directly before "
        "pyAmpliCol reserved them, or another thread created Symbolica symbols "
        "during the reservation. Load stored states through pyAmpliCol, or call "
        "pyamplicol.reserve_symbols() first, before any other Symbolica work, "
        "in a fresh process"
    )


def _create_blocks() -> None:
    from pyamplicol.loops.scalar_frontend import _create_predicates
    from pyamplicol.loops.v2.assemble import _grow_canonical_symbols

    from .canonical_order import _new_blocks

    _create_predicates()
    _grow_canonical_symbols(BLOCK)
    _new_blocks()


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
    (``reserve`` or ``grow``). ``attributes``: one mapping for every name,
    or one per name."""

    from symbolica import Expression

    what = f"{names[0]} ... {names[-1]}"
    table = Expression.get_all_symbol_names()
    before = len(table)
    defined = set(table)
    _hook("precheck", what)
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
    if gap:
        _register([f"{padding}{k}" for k in range(gap)], padding_attributes)
    _hook("padding", what)
    if attributes is None or isinstance(attributes, Mapping):
        options = [dict(attributes or {})] * len(names)
        heads = _register(names, attributes)
    else:
        options = [dict(item) for item in attributes]
        heads = [
            _register([name], item)[0]
            for name, item in zip(names, options, strict=True)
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


def grow(pool: str, blocks: Callable[[], None]) -> None:
    """Run ``blocks``, an allocator's claim of the next blocks of ``pool``,
    as one claim (``_claim``): refused with ``SymbolTableError`` when the
    pool is capped; any failure inside caps it (the names it created cannot
    be removed) and comes out as ``SymbolTableError``, except an
    interruption before anything was registered."""

    reserve()
    what = f"growing the {pool} pool"
    refuse_reentry(f"the growth of the {pool} canonical symbols")

    def claimed() -> None:
        reason = _STATE["capped"].get(pool)
        if reason is not None:
            raise _symbol_table_error(
                f"pyAmpliCol cannot create more {pool} canonical symbols in this "
                f"process: {reason}. Run this work in a fresh process"
            )
        before = _table_size()
        try:
            blocks()
        except BaseException as error:
            if not isinstance(error, Exception) and _table_size() == before:
                raise
            from pyamplicol.api.errors import SymbolTableError

            message = (
                str(error)
                if isinstance(error, SymbolTableError)
                else f"{type(error).__name__}: {error}"
            )
            _STATE["capped"].setdefault(
                pool,
                f"growing it failed ({message}), at ids no block can hold"
                if isinstance(error, Exception)
                else f"growing it was interrupted ({type(error).__name__}) after "
                "it had registered part of a block, at ids no block can hold",
            )
            if isinstance(error, SymbolTableError) or not isinstance(error, Exception):
                raise
            raise _symbol_table_error(
                f"pyAmpliCol could not grow its {pool} canonical symbols: {message}"
            ) from error
        _hook("published", what)

    _claim(what, claimed)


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
    reserve()
    refuse_reentry(f"loading {what}")

    def claimed() -> _R:
        before = _table_size()
        try:
            return load()
        finally:
            _after_load(before, what)

    return _claim(f"loading {what}", claimed)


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
    "grow",
    "is_reserved_name",
    "load_expression",
    "load_state",
    "publish_size",
    "published",
    "refuse_reentry",
    "reserve",
    "reserving",
]
