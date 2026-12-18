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
bounded-start daemon, ``_internal.threads``), started when this module is
imported and Symbolica is unlocked for the package: the calling thread hands
the claim over, with a copy of its context, and waits in slices. No signal
handler, disposition or flag is touched: Ctrl-C, or any exception a signal
handler raises, ends the wait at once while the claim completes on the
helper. The claim's path is closed: on the helper, from the moment it takes
a request to the moment it hands the result back, pyAmpliCol imports nothing
(everything a claim runs is defined here and bound at import), starts no
thread and takes no lock but the claim's own, so a waiting caller holds
nothing the claim needs, whatever it was interrupted in (an import, the
threading module's registry). Symbolica's own state lock is taken in C and
cannot be held by an interrupted caller, except inside a Python callback that
Symbolica itself invokes: a pyAmpliCol call from such a callback is not
supported, and one during a claim runs on the helper, finds the claim owned
by its own thread and is refused with ``SymbolTableError``. Calling
pyAmpliCol from inside a Python signal handler is not a supported use either.

On the calling thread itself (inline) only when no helper may run. In
licensed mode: a helper start attempted in this process that failed, an
interpreter that is finalising, or a call on the helper itself. The start
(``_start_helper``) is one function, keyed by process id and idempotent: the
import calls it, a forked child's at-fork hook calls it (before any user
code), and so does any allocator entry that finds no start for its process
id (a child forked before that hook was registered, or whose hook was
interrupted), before its claim begins and holding nothing of the allocator,
never on a claim's path. Its "starting" mark names its owner and is removed
in a ``finally`` when the start does not complete, so no abandoned mark
exists. ``SymbolTableNotReady`` (typed, transient, before anything is
registered) is raised only while something that will end is under way: a
forked child's fork handlers before pyAmpliCol's own hook has run (an at-fork
handler registered before pyAmpliCol was imported, which runs first; known
from pyAmpliCol's own ``before`` and last ``after_in_child`` handlers), or a
start in progress on another live call. A start made by an entry cannot
recreate the waits ruled out above: the entry waits for no claim and holds
nothing a claim or the new thread needs (``_Helper.serve`` imports nothing).
In restricted mode always: an interruption in the middle of a claim's
registrations leaves a partial block, that claim fails, and every later one
refuses, typed, saying the reservation was interrupted and the
process must be restarted. A child forked while a claim was in progress, in
any thread, finds that claim owned by its parent and refuses with
``SymbolTableForkError``; a thread waiting for a claim in a forked child (a
handler that forked) does too.

The mode is fixed when this module is imported (``symbolica.is_licensed()``
asked from this module): a licence set later takes effect after a restart,
or when set before the import. Restricted mode is Symbolica's: without a
licence, one live process uses Symbolica at a time, on one thread, and any
other consumer of its permit is aborted by Symbolica. pyAmpliCol refuses,
typed, before anything touches Symbolica, what it can detect
(``refuse_other_thread``, at every allocator entry, its published fast path
included): a second thread of the process that first used Symbolica through
pyAmpliCol, and a forked child of it; the refusal says so when a licence was
activated after the import. Anything else (another live process, a host
thread that used Symbolica directly first) it cannot see: in restricted mode
pyAmpliCol must be the first and only user of Symbolica, in one live
process, on one thread. Multiple interpreters in one process are not
supported.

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
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import partial, wraps
from os import PathLike
from queue import SimpleQueue
from threading import Lock, RLock, Thread, get_ident
from typing import Any, Generic, TypeVar

from pyamplicol.config.errors import SymbolTableError, SymbolTableForkError

from .. import symbol_audit
from ..threads import start_auxiliary

try:
    from symbolica import Evaluator, Expression, S, is_licensed
except ImportError:  # configuration and source-only tooling without native deps
    Evaluator = Expression = S = is_licensed = None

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
# Block offsets whose relative order changes under every misalignment of a
# block by 1 to 2^16 - 1 ids (both byte boundaries and the block's end).
_ALIGNMENT_PROBE = (0, 1, 255, 256, 257, 511, 65280, 65535)
_R = TypeVar("_R")

# The published pools, appended whole by their claims (the allocator modules
# name the same objects: ``scalar_frontend._PREDICATES``,
# ``assemble._CANONICAL_SYMBOLS``, ``canonical_order._POOL`` and
# ``_TENSOR_POOL``). Everything a claim runs is defined in this module and
# bound when it is imported, so a claim imports nothing (module docstring).
PREDICATES: dict[str, Any] = {}
LOOP_POOL: list[Any] = []
CANONICAL_POOL: list[Any] = []
TENSOR_POOL: list[Any] = []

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
# helper, whether Symbolica is unlocked for the package (else restricted:
# one thread), and in restricted mode the thread that uses Symbolica.
_LOCKS: dict[int, Any] = {}
_HELPERS: dict[int, _Helper] = {}
_LICENSED: dict[int, bool] = {}
_SYMBOLICA_THREADS: dict[int, int] = {}
# The mode decided when this module was imported (``_licensed``); a forked
# child inherits it, and its at-fork hook never asks Symbolica.
_MODE: list[bool] = []
# Non-empty from this module's ``before`` at-fork handler in the forking
# process until, in the child, this module's last ``after_in_child`` handler
# (in the parent, ``after_in_parent``). All three are C callables (a
# ``functools.partial`` of ``set.add``, ``set.clear``): no Python code, so no
# signal handler, runs inside them, and the child's mark is cleared even when
# an earlier handler, this module's own hook included, was interrupted.
_FORKING: set[int] = set()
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
    return SymbolTableError(message)


def _forked_error(holder: tuple[int, int, str]) -> Exception:
    return SymbolTableForkError(
        "this process was forked while another thread of its parent was "
        f"{holder[2]}: its Symbolica symbol table may hold part of that work. "
        "Fork before the first pyAmpliCol generation, check, compile or load "
        "(or after it has returned), or use the spawn start method"
    )


class SymbolTableReentry(SymbolTableError):
    """A pyAmpliCol call on the thread that holds the claim (private)."""


def _reentry_type() -> type[Exception]:
    return SymbolTableReentry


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


def _licensed(pid: int) -> bool:
    """Whether Symbolica is unlocked for the package in process ``pid``
    (decided once per process): ``symbolica.is_licensed()`` asked from this
    module, a frame of the package, is true under a licence or pyAmpliCol's
    library key. Otherwise Symbolica runs in restricted mode, which allows
    one thread per process (a second one aborts the process)."""

    licensed = _LICENSED.get(pid)
    if licensed is None:
        if _MODE:
            licensed = _MODE[0]
        else:
            try:
                licensed = is_licensed is not None and bool(is_licensed())
            except Exception:
                licensed = False
        licensed = _LICENSED.setdefault(pid, licensed)
    return licensed


class SymbolTableNotReady(SymbolTableError):
    """A pyAmpliCol call made while this process's helper start cannot be
    attempted or is in progress: in a forked child before its fork-time
    initialisation has run, or during another call's start (transient:
    nothing was done)."""


def _not_ready(what: str, *, starting: bool = False) -> Exception:
    if starting:
        return SymbolTableNotReady(
            f"{what} was called while another call of this process was starting "
            "pyAmpliCol's symbol-table helper thread (its initialisation): "
            "nothing was done. Call it again once that call has returned"
        )
    return SymbolTableNotReady(
        f"{what} was called in a forked child before pyAmpliCol's fork-time "
        "initialisation had run (from an at-fork handler registered before "
        "pyAmpliCol was imported, which runs first): nothing was done. Call it "
        "again once the fork handlers have run, from the child's ordinary code"
    )


def _activated_since_import() -> bool:
    """Whether Symbolica now answers that it is licensed, although this
    process fixed restricted mode when pyAmpliCol was imported (a licence
    set later). ``is_licensed`` never takes the restricted thread permit."""

    try:
        return is_licensed is not None and bool(is_licensed())
    except Exception:
        return False


def refuse_other_thread(what: str) -> None:
    """Every allocator entry calls this first, its published fast path
    included, before anything touches Symbolica.

    Licensed mode: no claim runs inline before this process's helper start
    has been attempted, and the entry brings that start about itself when
    no start was made for this process id (``_ensure_helper``), before any
    claim. It is refused, typed and transiently (``SymbolTableNotReady``:
    nothing is registered, nothing is marked failed) only in a forked child
    whose fork handlers have not reached pyAmpliCol's own, or while another
    call's start is in progress.

    Restricted mode (decided when pyAmpliCol was imported): record the first
    thread that uses Symbolica through pyAmpliCol, and refuse, typed, every
    other thread and a forked child of that process (Symbolica would abort
    the process). A licence activated after the import is not taken up in
    this process: the refusal then says so (restart, or set the key before
    the import)."""

    pid = os.getpid()
    if _licensed(pid):
        _ensure_helper(what)
        return
    activated = (
        " A Symbolica licence was activated in this process after pyAmpliCol was "
        "imported; pyAmpliCol fixes its mode when it is imported, so restart the "
        "process, or set the key before importing pyAmpliCol, to use pyAmpliCol "
        "from more than one thread or in a forked child"
    )
    for parent in _SYMBOLICA_THREADS:
        if parent != pid:
            later = _activated_since_import()
            raise SymbolTableError(
                f"{what} was called in a forked child, but pyAmpliCol runs "
                "Symbolica in restricted mode in this process (no Symbolica "
                "licence, and pyAmpliCol's library key not in effect, when "
                "pyAmpliCol was imported): Symbolica's restricted mode gives its "
                "single permit to the parent process, which used Symbolica "
                "through pyAmpliCol, and a forked child cannot use Symbolica "
                "without a licence (Symbolica would abort the process)."
                + (activated if later else " Use a Symbolica licence")
            )
    thread = get_ident()
    first = _SYMBOLICA_THREADS.setdefault(pid, thread)
    if first != thread:
        later = _activated_since_import()
        raise SymbolTableError(
            f"{what} was called on a second thread, but pyAmpliCol runs "
            "Symbolica in restricted mode in this process (no Symbolica licence, "
            "and pyAmpliCol's library key not in effect, when pyAmpliCol was "
            "imported), which allows one thread per process: pyAmpliCol already "
            "uses Symbolica on another thread, and Symbolica would abort the "
            "process."
            + (
                activated
                if later
                else " Use a Symbolica licence, or call pyAmpliCol from one thread only"
            )
        )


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
        # The call that starts it (process id, thread): while ``thread`` is
        # None and ``start_failed`` false, the entry is that call's
        # "starting" mark (``_start_helper``).
        self.starter = (pid, get_ident())
        self.jobs: SimpleQueue[_Job[Any] | None] = SimpleQueue()
        self.thread: Thread | None = None
        # The start was attempted and gave no thread (or, in a child forked
        # during a claim, deliberately none): claims may then run inline.
        self.start_failed = False

    def serve(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                return  # its start was interrupted: never published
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


def _start_helper() -> None:
    """Attempt this process's helper start, once per process id (module
    docstring): called when this module is imported, by the at-fork hook of
    a forked child, and by an allocator entry that finds no start for its
    process id (``_ensure_helper``), never on a claim's path (a thread's
    start takes the threading module's registry lock, which a caller
    waiting for a claim may hold). A no-op when an entry exists for this
    process id, and in restricted mode. Its target, ``_Helper.serve``,
    imports nothing.

    The entry is created, as this call's "starting" mark, inside the
    ``try`` whose ``finally`` removes it unless the start completed (a
    thread, or a recorded failure): an interruption at any instruction (a
    real Ctrl-C in an at-fork hook) leaves no mark, and the next entry
    starts again. The removal is a test and a deletion without a call, so no
    signal handler runs inside it; a thread started before the interruption
    is then told to end (it was never published). A child forked while a
    claim was in progress keeps its parent's owner and records a failed
    start without a thread: every reserving call refuses with
    ``SymbolTableForkError`` (``refuse_reentry``)."""

    pid = os.getpid()
    if S is None:
        return
    licensed = _licensed(pid)
    if not _MODE:
        _MODE.append(licensed)
    if not licensed:
        return
    helper = _Helper(pid)
    try:
        if _HELPERS.setdefault(pid, helper) is helper:
            holder = _STATE["owner"]
            if holder is not None and holder[0] != pid:
                helper.start_failed = True
            else:
                thread = start_auxiliary(helper.serve, name="pyamplicol-symbol-claims")
                helper.thread = thread
                helper.start_failed = thread is None
    finally:
        abandoned = helper.thread is None and not helper.start_failed
        if abandoned and pid in _HELPERS and _HELPERS[pid] is helper:
            del _HELPERS[pid]
        if abandoned:
            helper.jobs.put(None)


def _after_fork_in_child() -> None:
    """The at-fork hook (``os.register_at_fork(after_in_child=...)``,
    registered when this module is imported): in a forked child, on the
    forking thread, before any user code, and after the threading module's
    own hook (registered when it was imported, earlier) has reinitialised
    its locks. In licensed mode the child attempts its own helper start
    here (``_start_helper``: the per-process state is keyed by process id;
    the mode is the parent's, Symbolica is not asked). When this hook was
    not registered yet at the fork, or did not complete, the child's first
    allocator entry starts it (``_ensure_helper``). In restricted mode a
    child gets none (``refuse_other_thread``)."""

    if _MODE and _MODE[0]:
        _start_helper()


def _ensure_helper(what: str) -> _Helper | None:
    """Licensed mode, at every allocator entry before its claim: this
    process's helper entry, its start attempted by this call when no start
    was made for this process id (``_start_helper``, holding nothing of the
    allocator). Refused, typed and transiently (``SymbolTableNotReady``),
    only in a forked child whose fork handlers have not reached
    pyAmpliCol's (``_FORKING``: set in the forking process during
    ``os.fork`` only, where an entry already exists for its process id),
    and while another call's start is in progress (that call removes or
    completes its mark when it ends). None when the interpreter is
    finalising (claims then run inline)."""

    if sys.is_finalizing():
        return None
    pid = os.getpid()
    helper = _HELPERS.get(pid)
    while helper is None:
        if _FORKING:
            raise _not_ready(what)
        _start_helper()
        helper = _HELPERS.get(pid)
    if helper.thread is None and not helper.start_failed:
        raise _not_ready(what, starting=True)
    return helper


def _helper(what: str) -> _Helper | None:
    """This process's helper; None when claims run inline (module
    docstring). In licensed mode only: a helper start attempted in this
    process that failed (a child forked during a claim records one, and is
    refused anyway), an interpreter that is finalising, or a call on the
    helper itself; otherwise the entry's ``_ensure_helper`` (already made
    by ``refuse_other_thread``, idempotent). In restricted mode: always
    None."""

    if sys.is_finalizing() or not _licensed(os.getpid()):
        return None
    helper = _ensure_helper(what)
    thread = None if helper is None else helper.thread
    if thread is None or thread.ident == get_ident():
        return None
    return helper


def _claim(what: str, body: Callable[[], _R]) -> _R:
    """Run ``body`` as one claim (module docstring), on the helper or
    inline; refused at once on the thread that runs the claim in progress,
    or when the claim was inherited from a parent process."""

    _hook("enter", what)
    refuse_reentry(what)
    helper = _helper(what)
    result = _locked(what, body) if helper is None else helper.run(what, body)
    _hook("returned", what)
    return result


def _fresh_failure() -> Exception:
    kind, message = _STATE["failed"]
    return kind(message)


def _table_size() -> int:
    return len(Expression.get_all_symbol_names())


def reserve() -> None:
    """Claim, verify and publish the scalar predicates and block 0 of every
    canonical pool, once per process (module docstring); a no-op once they
    are published, refused on the thread that runs a claim (and, in
    restricted mode, on a second thread)."""

    what = "pyAmpliCol's reservation of its aligned symbol blocks"
    refuse_other_thread(what)
    refuse_reentry(what)
    if _STATE["published"]:
        return
    # The audit instrument's record of the symbols defined so far, on the
    # calling thread (it takes the instrument's lock).
    symbol_audit.at_reservation()
    _claim("reserving the aligned blocks", _reserve_claimed)


def _reserve_claimed() -> None:
    if _STATE["published"]:
        return
    if _STATE["failed"] is not None:
        raise _fresh_failure() from None
    before = _table_size()
    try:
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
    _create_predicates()
    _grow_loop_pool(BLOCK)
    _grow_canonical_pool(BLOCK)


def _producer_predicate(mode: str) -> Callable[[Any], complex]:
    """Only mark evaluator calls; native execution rebinds fixed typed callbacks.

    The binary64 implementation also defines correct ordinary producer semantics.
    Constant calls remain in the saved exact evaluator until carrier mapping.
    """

    def predicate(args: Any) -> complex:
        if len(args) == 1 and mode in {"real_part", "imaginary_part"}:
            return complex(args[0].real if mode == "real_part" else args[0].imag)
        count = 1 if mode in {"truth", "real_part", "imaginary_part"} else 2
        if len(args) != count or any(
            not math.isfinite(x.real) or not math.isfinite(x.imag) for x in args
        ):
            return complex(float("nan"))
        if mode in {"less", "less_equal"} and any(x.imag != 0 for x in args):
            return complex(float("nan"))
        if mode == "truth":
            result = args[0] != 0
        elif mode == "equal":
            result = args[0] == args[1]
        elif mode == "less":
            result = args[0].real < args[1].real
        else:
            result = args[0].real <= args[1].real
        return complex(result)

    return predicate


def _create_predicates() -> None:
    """Claim the predicate block (``reserve`` only, under its claim): the six
    predicates, each first registered here with its producer evaluation, at
    the consecutive ids from a multiple of 2^16."""

    heads = claim(
        [f"{PREDICATE_NAMESPACE}::{name}" for name in PREDICATE_NAMES],
        padding=f"{PREDICATE_NAMESPACE}::pad",
        attributes=[
            {"eval": {"complex": _producer_predicate(name)}} for name in PREDICATE_NAMES
        ],
        padding_attributes={"tags": []},
    )
    PREDICATES.update(zip(PREDICATE_NAMES, heads, strict=True))


def _check_probe_order(block: list[Any], consequence: str) -> None:
    """Raise unless a fresh block holds consecutive ids from a multiple of
    2^16 (``check_aligned_ids``) and a sum of its probe symbols normalises in
    the order of their offsets' bytes (low byte first): the order of an
    aligned block in every process history."""

    check_aligned_ids(block)
    probe = sum((block[k] for k in _ALIGNMENT_PROBE), Expression.num(0))
    expected = sorted(_ALIGNMENT_PROBE, key=lambda k: (k % 256, k // 256))
    if [str(term) for term in probe] != [str(block[k]) for k in expected]:
        raise SymbolTableError(
            "canonical Symbolica symbols are not ordered by their block offset "
            f"(got {probe}): the symbol ids are misaligned or Symbolica's term "
            f"order changed, so {consequence} would depend on the process history"
        )


def check_loop_block(block: list[Any]) -> None:
    """``_check_probe_order`` for a block of loop canonical symbols."""

    _check_probe_order(block, "tree stages")


def check_canonical_block(block: list[Any]) -> None:
    """``_check_probe_order`` for a block of canonical symbols or heads."""

    _check_probe_order(block, "compiled records")


def _grow_loop_pool(count: int) -> None:
    """Claim, check and publish (append whole) blocks of the loop canonical
    pool until it holds ``count`` symbols (under the claim: ``reserve`` for
    block 0, ``grow`` past it)."""

    while len(LOOP_POOL) < count:
        start = len(LOOP_POOL)
        block = claim(
            [f"{LOOP_CANONICAL_NAMESPACE}::c{start + k}" for k in range(BLOCK)],
            padding=f"{LOOP_CANONICAL_NAMESPACE}::pad{start}_",
        )
        check_loop_block(block)
        LOOP_POOL.extend(block)
        publish_size(LOOP_CANONICAL_NAMESPACE, len(LOOP_POOL))


_TENSOR_TAG = "{spenso::tensor}"


def canonical_token(k: int, *, tensor: bool) -> str:
    """The canonical string of canonical symbol ``k`` (checked on every
    block)."""

    if tensor:
        return f"{CANONICAL_TENSOR_NAMESPACE}::{_TENSOR_TAG}::c{k}"
    return f"{CANONICAL_NAMESPACE}::{{}}::c{k}"


def _canonical_block(namespace: str, start: int, tags: list[str]) -> list[Any]:
    created = claim(
        [f"{namespace}::c{start + k}" for k in range(BLOCK)],
        padding=f"{namespace}::pad{start}_",
        attributes={"tags": tags},
        padding_attributes={"tags": []},
    )
    check_canonical_block(created)
    for k in (0, BLOCK - 1):
        token = canonical_token(start + k, tensor=bool(tags))
        if created[k].to_canonical_string() != token:
            raise SymbolTableError(
                f"canonical symbol {created[k].to_canonical_string()} is not "
                f"written {token}"
            )
    return created


def _grow_canonical_pool(count: int) -> None:
    """Blocks of canonical symbols until the pool holds ``count``; the first
    time, the block of canonical tensor heads right after it (one padding
    for both; about 0.7 s once per process). Under the claim."""

    while len(CANONICAL_POOL) < count:
        CANONICAL_POOL.extend(
            _canonical_block(CANONICAL_NAMESPACE, len(CANONICAL_POOL), [])
        )
        publish_size(CANONICAL_NAMESPACE, len(CANONICAL_POOL))
        if not TENSOR_POOL:
            TENSOR_POOL.extend(
                _canonical_block(CANONICAL_TENSOR_NAMESPACE, 0, ["spenso::tensor"])
            )


_GROWTHS: dict[str, Callable[[int], None]] = {
    LOOP_CANONICAL_NAMESPACE: _grow_loop_pool,
    CANONICAL_NAMESPACE: _grow_canonical_pool,
}


def _register(
    names: Sequence[str], attributes: Mapping[str, Any] | None = None
) -> list[Any]:
    """Create ``names`` with Symbolica directly: the allocator's own
    creations, which never pass through a trigger. No lock beside the
    claim's (the registry's construction lock is held by product code on
    other threads, and by a caller that waits for this claim); ``S`` holds
    the interpreter lock for its whole call, so no other Python thread
    creates a symbol during one."""

    options = dict(attributes or {})
    return [S(name, **options) for name in names]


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


def grow(pool: str, count: int) -> None:
    """Grow ``pool`` (one of ``GROWING_POOLS``) to at least ``count``
    symbols, as one claim (``_claim``): refused with ``SymbolTableError``
    when the pool is capped; any failure inside caps it (the names it
    created cannot be removed) and comes out as ``SymbolTableError``, except
    an interruption before anything was registered."""

    what = f"growing the {pool} pool"
    refuse_other_thread(f"the growth of the {pool} canonical symbols")
    reserve()
    refuse_reentry(f"the growth of the {pool} canonical symbols")
    blocks = _GROWTHS[pool]

    def claimed() -> None:
        reason = _STATE["capped"].get(pool)
        if reason is not None:
            raise _symbol_table_error(
                f"pyAmpliCol cannot create more {pool} canonical symbols in this "
                f"process: {reason}. Run this work in a fresh process"
            )
        before = _table_size()
        try:
            blocks(count)
        except BaseException as error:
            if not isinstance(error, Exception) and _table_size() == before:
                raise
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
    refuse_other_thread(f"loading {what}")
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

    return _guarded_load("a stored evaluator state", lambda: Evaluator.load(state))


def load_expression(source: str | PathLike[str] | bytes) -> Any:
    """``symbolica.Expression.load(source)`` (a file or saved bytes) after
    the reservation; the only way the product loads a stored expression."""

    argument = source if isinstance(source, bytes) else os.fspath(source)
    return _guarded_load("a stored expression", lambda: Expression.load(argument))


def reserving(function: Callable[..., _R]) -> Callable[..., _R]:
    """``function``, the entry of a subsystem that creates Symbolica symbols
    directly (not through the registry), reserving first."""

    @wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> _R:
        reserve()
        return function(*args, **kwargs)

    return wrapper


__all__ = [
    "BLOCK",
    "CANONICAL_POOL",
    "LOOP_POOL",
    "PREDICATES",
    "PREDICATE_NAMES",
    "TENSOR_POOL",
    "canonical_token",
    "check_aligned_ids",
    "check_canonical_block",
    "check_loop_block",
    "claim",
    "grow",
    "is_reserved_name",
    "load_expression",
    "load_state",
    "publish_size",
    "published",
    "refuse_other_thread",
    "refuse_reentry",
    "reserve",
    "reserving",
]

_start_helper()
if hasattr(os, "register_at_fork"):
    # The hook first, then the fork mark's handlers in one call: a fork
    # between the two leaves the child no mark, and its hook (or its first
    # entry) starts its helper; the mark's ``after_in_child`` runs after the
    # hook, whether or not the hook completed.
    os.register_at_fork(after_in_child=_after_fork_in_child)
    os.register_at_fork(
        before=partial(_FORKING.add, 0),
        after_in_parent=_FORKING.clear,
        after_in_child=_FORKING.clear,
    )
