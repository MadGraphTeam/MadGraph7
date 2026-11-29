# SPDX-License-Identifier: 0BSD
"""The aligned symbol blocks, reserved once per process before any load.

Symbolica orders terms by the packed little-endian bytes of symbol ids, so a
canonical symbol ``k`` sorts by ``k``'s own bytes only when its id is
``base + k`` with ``base`` divisible by 2^16 (``canonical_order``). Four
pools need that: the scalar predicates (``pyamplicol_scalar_v1``), the loop
canonical symbols (``pyamplicol_v2_canonical``), the canonical symbols
(``pyamplicol_canonical``) and the canonical tensor heads
(``pyamplicol_canonical_tensor``).

The invariant: the allocator owns what it publishes. ``reserve`` claims the
predicates and block 0 of every pool (``claim``), once per process (about
2.4 s and 340 MB, already spent today by any loop generation, check or UFO
compile). A block is published only when every one of its names was first
registered by the allocator in that claim: none of them is in Symbolica's
symbol table before the claim (whatever its id or attributes: one that is
is refused, named), and after it they hold consecutive ids from a multiple
of 2^16 that all lie above the table's size before the claim (Symbolica
numbers a new symbol by the table's size). Every product path that creates
a Symbolica symbol or loads a stored state or expression reserves first:
the registry's creations (``symbols._symbol``), the allocators, the load
helpers here (``load_state``, ``load_expression``) and the entries of the
subsystems that create symbols directly. After publication a reserved name
below the published range exists, owned and aligned, before any load can
name it, whatever the payload carries; the binary64 runtime, tree
generation and planning on the built-in model never create a symbol in
Python's Symbolica and never reserve.

One account, under one lock per process, covers growth, loads and forks.
Beyond block 0 the allocators grow a pool lazily (``growing``), each block
claimed the same way and published only whole. A load holds the same lock
around its accounting, so it is charged only with the names it registered:
one that registers a name the allocator would create past a pool's
published range (``is_reserved_name``: ``c70000``, never ``c070000``) caps
that pool (Symbolica cannot remove a symbol), and its next growth is
refused with ``SymbolTableError`` naming the load. A failed growth caps its
pool the same way. Nothing else is affected.

Every failure is a ``SymbolTableError`` naming the cause, never a wrong
value: a reserved name that existed before its claim (a stored state loaded
with Symbolica directly first, or a user's own symbol), a symbol created by
other code during a claim (no Python lock excludes a user's direct Symbolica
calls), a capped pool. A failed reservation is raised again on every later
use. A call that reaches pyAmpliCol on the thread that is claiming a block
(a signal handler, a Symbolica callback) gets ``SymbolTableError`` at once
(the claim is in progress) and must not wait for it; the allocator's own
creations never re-enter (``_register``). A child forked while another
thread was claiming a block, block 0 or a later one, gets
``SymbolTableForkError`` on its first reserving call. The lock is per
process id (``_lock``): no at-fork hook is needed and none is installed.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from os import PathLike
from threading import RLock, get_ident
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
_R = TypeVar("_R")

# The lock of this process (``_lock``): a child process never waits on a lock
# a thread of its parent held when it forked.
_LOCKS: dict[int, RLock] = {}
# ``published``: block 0 of every pool and the predicates exist, owned and
# verified. ``busy``: the (process id, thread, what) claiming a block now.
# ``failed``: why the reservation failed in this process (raised again on
# every use). ``capped``: per growing pool, why it cannot grow. ``sizes``:
# the published size of each growing pool.
_STATE: dict[str, Any] = {
    "published": False,
    "busy": None,
    "failed": None,
    "capped": {},
    "sizes": {},
}


def _lock() -> RLock:
    # ``dict.setdefault`` is atomic: the first caller in a process makes the
    # lock of that process.
    return _LOCKS.setdefault(os.getpid(), RLock())


def published() -> bool:
    """Whether this process's reserved blocks exist, owned and verified."""

    return bool(_STATE["published"])


def reserving_here() -> bool:
    """Whether this thread of this process is claiming a block now."""

    busy = _STATE["busy"]
    return busy is not None and busy[:2] == (os.getpid(), get_ident())


def is_reserved_name(name: str) -> tuple[str, int] | None:
    """The (pool, index) of ``name`` when it is exactly a name the allocator
    creates (a scalar predicate, ``<pool>::c<k>`` with ``k`` written as
    Python writes it, a tensor head below 2^16), else None: ``c070000``,
    ``c+5``, padding and every other name are ordinary."""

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
    if local[:1] != "c" or not digits.isascii() or not digits.isdigit():
        return None
    index = int(digits)
    if str(index) != digits:
        return None
    if namespace == CANONICAL_TENSOR_NAMESPACE and index >= BLOCK:
        return None
    return namespace, index


def _symbol_table_error(message: str) -> Exception:
    from pyamplicol.api.errors import SymbolTableError

    return SymbolTableError(message)


def _refuse_forked() -> None:
    busy = _STATE["busy"]
    if busy is not None and busy[0] != os.getpid():
        from pyamplicol.api.errors import SymbolTableForkError

        raise SymbolTableForkError(
            "this process was forked while another thread of its parent was "
            f"{busy[2]}: its Symbolica symbol table holds part of that block. "
            "Fork before the first pyAmpliCol generation, check, compile or "
            "load (or after it has returned), or use the spawn start method"
        )


# The error of a call that re-enters a claim on its own thread (a private
# ``SymbolTableError``; ``_reentry_type``).
_REENTRY: list[type[Exception]] = []


def _reentry_type() -> type[Exception]:
    if not _REENTRY:
        from pyamplicol.api.errors import SymbolTableError

        class SymbolTableReentry(SymbolTableError):
            """A pyAmpliCol call on the thread that is claiming a block."""

        _REENTRY.append(SymbolTableReentry)
    return _REENTRY[0]


def _refuse_reentry(what: str) -> None:
    if reserving_here():
        raise _reentry_type()(
            f"{what} was called on the thread that is {_STATE['busy'][2]} "
            "(from a signal handler or a callback of Symbolica): the claim is "
            "in progress and cannot be waited for on its own thread. Call it "
            "again after the interrupted pyAmpliCol call returns"
        )


def reserve() -> None:
    """Claim, verify and publish the scalar predicates and block 0 of every
    canonical pool, once per process (module docstring); a no-op once they
    are published."""

    _refuse_forked()
    if _STATE["published"]:
        return
    _refuse_reentry("pyAmpliCol's reservation of its aligned symbol blocks")
    failed = _STATE["failed"]
    if failed is not None:
        raise failed
    with _lock():
        _refuse_forked()
        if _STATE["published"]:
            return
        failed = _STATE["failed"]
        if failed is not None:
            raise failed
        _STATE["busy"] = (os.getpid(), get_ident(), "reserving the aligned blocks")
        try:
            from .. import symbol_audit

            symbol_audit.at_reservation()
            _create_blocks()
        except BaseException as error:
            _STATE["failed"] = _failure(error)
            if _STATE["failed"] is error or not isinstance(error, Exception):
                raise
            raise _STATE["failed"] from error
        else:
            _STATE["published"] = True
        finally:
            _STATE["busy"] = None


def _failure(error: BaseException) -> Exception:
    from pyamplicol.api.errors import SymbolTableError

    if isinstance(error, SymbolTableError) and not isinstance(error, _reentry_type()):
        return error
    return SymbolTableError(
        "pyAmpliCol could not reserve its aligned Symbolica symbol blocks in "
        f"this process ({type(error).__name__}: {error}). Either a stored "
        "Symbolica state or expression naming pyAmpliCol's canonical symbols "
        "or scalar predicates was loaded with Symbolica directly before "
        "pyAmpliCol reserved them, or another thread created Symbolica symbols "
        "during the reservation, or the reservation was interrupted. Load "
        "stored states through pyAmpliCol, or call pyamplicol.reserve_symbols() "
        "first, before any other Symbolica work, in a fresh process"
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
    construction lock: the allocator's own creations, which never re-enter
    a trigger (``reserve``). Plain symbols enter the registry's cache."""

    from symbolica import S

    from . import symbols as registry

    options = dict(attributes or {})
    with registry._construction_lock():
        heads = [S(name, **options) for name in names]
        if not options:
            for name, head in zip(names, heads, strict=True):
                registry._SYMBOL_CACHE.setdefault((name, False), head)
    return heads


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
    there, above the table's size before the claim. The caller holds the
    reservation's lock and is ``reserve`` or ``growing``. ``attributes``:
    one mapping for every name, or one per name."""

    from symbolica import Expression

    table = Expression.get_all_symbol_names()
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
    if gap:
        _register([f"{padding}{k}" for k in range(gap)], padding_attributes)
    if attributes is None or isinstance(attributes, Mapping):
        heads = _register(names, attributes)
    else:
        heads = [
            _register([name], options)[0]
            for name, options in zip(names, attributes, strict=True)
        ]
    table = Expression.get_all_symbol_names()
    start = before + gap
    if start % size or list(table[start : start + len(names)]) != list(names):
        raise _symbol_table_error(
            f"{names[0]} ... {names[-1]} do not hold the consecutive Symbolica "
            f"ids from {start} (a multiple of {size} above the {before} symbols "
            "defined before the claim): another thread created Symbolica symbols "
            "during the claim, so the block cannot order its symbols by their "
            "offsets"
        )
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
    under the reservation's lock: refused with ``SymbolTableError`` when the
    pool is capped; any failure inside caps it (the names it created cannot
    be removed) and comes out as ``SymbolTableError``."""

    reserve()
    _refuse_reentry(f"the growth of the {pool} canonical symbols")
    with _lock():
        _refuse_forked()
        reason = _STATE["capped"].get(pool)
        if reason is not None:
            raise _symbol_table_error(
                f"pyAmpliCol cannot create more {pool} canonical symbols in this "
                f"process: {reason}. Run this work in a fresh process"
            )
        _STATE["busy"] = (os.getpid(), get_ident(), f"growing the {pool} pool")
        try:
            yield
        except BaseException as error:
            from pyamplicol.api.errors import SymbolTableError

            message = (
                str(error)
                if isinstance(error, SymbolTableError)
                else f"{type(error).__name__}: {error}"
            )
            _STATE["capped"].setdefault(
                pool, f"growing it failed ({message}), at ids no block can hold"
            )
            if isinstance(error, SymbolTableError) or not isinstance(
                error, Exception
            ):
                raise
            raise _symbol_table_error(
                f"pyAmpliCol could not grow its {pool} canonical symbols: {message}"
            ) from error
        finally:
            _STATE["busy"] = None


def publish_size(pool: str, size: int) -> None:
    """Record ``pool``'s published size (its allocator, after a verified
    block)."""

    _STATE["sizes"][pool] = size


def _after_load(before: int, what: str) -> None:
    """Cap every growing pool for which the load registered a name the
    allocator would create past the pool's published range. The load's new
    names follow the ``before`` names already defined (Symbolica appends new
    symbols in id order), and no claim runs meanwhile (the caller holds the
    lock)."""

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
    _refuse_reentry(f"loading {what}")
    with _lock():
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
    "reserve",
    "reserving",
]
