# SPDX-License-Identifier: 0BSD
"""The aligned symbol blocks, reserved once per process before any load.

Symbolica orders terms by the packed little-endian bytes of symbol ids, so a
canonical symbol ``k`` sorts by ``k``'s own bytes only when its id is
``base + k`` with ``base`` divisible by 2^16 (``canonical_order``). Four
pools need that: the scalar predicates (``pyamplicol_scalar_v1``), the loop
canonical symbols (``pyamplicol_v2_canonical``), the canonical symbols
(``pyamplicol_canonical``) and the canonical tensor heads
(``pyamplicol_canonical_tensor``).

The invariant: only the block allocator first registers a reserved name.
``reserve`` creates the predicates and block 0 of every pool, verifies each
block (``check_aligned_ids``: ids ``base + k``, ``base`` a multiple of 2^16)
and publishes them, once per process (about 2.4 s and 340 MB, already spent
today by any loop generation, check or UFO compile). Every product path that
creates a Symbolica symbol or loads a stored state or expression calls it
first: the registry's creations (``symbols._symbol``), the allocators, the
load helpers here (``load_state``, ``load_expression``) and the entries of
the subsystems that create symbols directly. After publication a reserved
name below the published range exists, aligned, before any load can name
it, whatever the payload carries (its coefficient rings, its dependencies);
the binary64 runtime, tree generation and planning never create a symbol in
Python's Symbolica and never reserve.

Beyond block 0 the allocators grow a pool lazily, under the same lock, and
verify every new block. A load that registers a name past a pool's published
range (``c70000``) has put it at an id no block can claim (Symbolica cannot
remove a symbol): that pool is capped, and its next growth is refused with
``SymbolTableError`` naming the load. Nothing else is affected.

What a Python lock cannot exclude, a user's own Symbolica calls in another
thread during the one-time reservation, or a stored state the user loaded
with Symbolica directly before it, makes the verification fail: one typed
``SymbolTableError`` naming the cause, raised again on every later use (the
process cannot repair it). A child forked while another thread was reserving
gets ``SymbolTableForkError`` on first use. The lock is per process id
(``_lock``), so no at-fork hook is needed and none is installed.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from os import PathLike
from threading import RLock, get_ident
from typing import Any, TypeVar

BLOCK = 1 << 16
PREDICATE_NAMESPACE = "pyamplicol_scalar_v1"
LOOP_CANONICAL_NAMESPACE = "pyamplicol_v2_canonical"
CANONICAL_NAMESPACE = "pyamplicol_canonical"
CANONICAL_TENSOR_NAMESPACE = "pyamplicol_canonical_tensor"
# The pools that grow past block 0 (the tensor heads and the predicates are
# one block each).
GROWING_POOLS = (LOOP_CANONICAL_NAMESPACE, CANONICAL_NAMESPACE)
# A reserved name: a pool's canonical symbol ``c<k>`` (an attribute part is
# optional), or a scalar predicate. Padding names are not reserved.
_RESERVED_NAME = re.compile(
    rf"({LOOP_CANONICAL_NAMESPACE}|{CANONICAL_TENSOR_NAMESPACE}|{CANONICAL_NAMESPACE})"
    r"::(?:\{[^{}]*\}::)?c([0-9]+)"
)
_R = TypeVar("_R")

# The lock of this process (``_lock``): a child process never waits on a lock
# a thread of its parent held when it forked.
_LOCKS: dict[int, RLock] = {}
# ``published``: the reserved blocks exist, verified. ``reserving``: the
# (process id, thread) reserving now. ``failed``: why the reservation failed
# in this process (raised again on every use). ``capped``: per growing pool,
# why it cannot grow (a load registered a name past its range). ``sizes``:
# the published size of each growing pool.
_STATE: dict[str, Any] = {
    "published": False,
    "reserving": None,
    "failed": None,
    "capped": {},
    "sizes": {},
}


def _lock() -> RLock:
    # ``dict.setdefault`` is atomic: the first caller in a process makes the
    # lock of that process.
    return _LOCKS.setdefault(os.getpid(), RLock())


def published() -> bool:
    """Whether this process's reserved blocks exist, verified."""

    return bool(_STATE["published"])


def reserving_here() -> bool:
    """Whether this thread of this process is reserving the blocks now."""

    return _STATE["reserving"] == (os.getpid(), get_ident())


def reserve() -> None:
    """Create, verify and publish the scalar predicates and block 0 of every
    canonical pool, once per process (module docstring); a no-op once they
    are published, and for the thread that is reserving them."""

    if _STATE["published"] or reserving_here():
        return
    _refuse_unusable()
    with _lock():
        if _STATE["published"]:
            return
        _refuse_unusable()
        _STATE["reserving"] = (os.getpid(), get_ident())
        try:
            from .. import symbol_audit

            symbol_audit.at_reservation()
            _create_blocks()
        except Exception as error:
            _STATE["failed"] = _failure(error)
            _STATE["reserving"] = None
            raise _STATE["failed"] from error
        except BaseException:
            # Interrupted: a later call tries again, and its verification
            # refuses a partly created block.
            _STATE["reserving"] = None
            raise
        _STATE["published"] = True
        _STATE["reserving"] = None


def _refuse_unusable() -> None:
    from pyamplicol.api.errors import SymbolTableForkError

    failed = _STATE["failed"]
    if failed is not None:
        raise failed
    reserving = _STATE["reserving"]
    if reserving is not None and reserving[0] != os.getpid():
        raise SymbolTableForkError(
            "this process was forked while another thread of its parent was "
            "reserving pyAmpliCol's aligned Symbolica symbol blocks: its symbol "
            "table holds part of them. Fork before the first pyAmpliCol "
            "generation, check, compile or load (or after one has returned), or "
            "use the spawn start method"
        )


def _failure(error: BaseException) -> Exception:
    from pyamplicol.api.errors import SymbolTableError

    if isinstance(error, SymbolTableError):
        return error
    return SymbolTableError(
        "pyAmpliCol could not reserve its aligned Symbolica symbol blocks in "
        f"this process ({error}). Either a stored Symbolica state or expression "
        "naming pyAmpliCol's canonical symbols or scalar predicates was loaded "
        "with Symbolica directly before pyAmpliCol reserved them, or another "
        "thread created Symbolica symbols during the reservation. Load stored "
        "states through pyAmpliCol, or call pyamplicol.reserve_symbols() first, "
        "before any other Symbolica work, in a fresh process"
    )


def _create_blocks() -> None:
    from pyamplicol.loops.scalar_frontend import _create_predicates
    from pyamplicol.loops.v2.assemble import _grow_canonical_symbols

    from .canonical_order import _new_blocks

    _create_predicates()
    _grow_canonical_symbols(BLOCK)
    _new_blocks()


def check_aligned_ids(block: list[Any], size: int = BLOCK) -> None:
    """Raise unless the symbols of a fresh block hold consecutive ids from a
    multiple of ``size``: none of them existed before at another id (a load
    that created it first) and no other symbol was created among them.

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
        raise RuntimeError(
            f"{wanted[0]} ... {wanted[-1]} do not hold consecutive Symbolica ids "
            f"from a multiple of {size}: the symbol ids are misaligned, so "
            "compiled records would depend on the process history"
        )


@contextmanager
def growing(pool: str) -> Iterator[None]:
    """The section in which an allocator grows ``pool`` past its published
    range, under the reservation lock: refused with ``SymbolTableError``
    when a load capped the pool."""

    from pyamplicol.api.errors import SymbolTableError

    reserve()
    with _lock():
        reason = _STATE["capped"].get(pool)
        if reason is not None:
            raise SymbolTableError(
                f"pyAmpliCol cannot create more {pool} canonical symbols in this "
                f"process: {reason}, at an id no aligned block can hold (Symbolica "
                "cannot remove a symbol). Run this work in a fresh process that "
                "does not load that payload first"
            )
        yield


def publish_size(pool: str, size: int) -> None:
    """Record ``pool``'s published size (its allocator, after a verified
    block)."""

    _STATE["sizes"][pool] = size


def _after_load(before: int, what: str) -> None:
    """Cap every growing pool for which the load registered a name past its
    published range (``growing``). The load's new names follow the ``before``
    names already defined (Symbolica appends new symbols in id order)."""

    from symbolica import Expression

    names = Expression.get_all_symbol_names()
    for name in names[before:]:
        match = _RESERVED_NAME.fullmatch(name)
        if match is None or match.group(1) not in GROWING_POOLS:
            continue
        pool, index = match.group(1), int(match.group(2))
        if index >= _STATE["sizes"].get(pool, 0):
            _STATE["capped"].setdefault(pool, f"loading {what} registered {name}")


def _guarded_load(what: str, load: Callable[[], _R]) -> _R:
    from symbolica import Expression

    reserve()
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
    "check_aligned_ids",
    "growing",
    "load_expression",
    "load_state",
    "publish_size",
    "published",
    "reserve",
    "reserving",
]
