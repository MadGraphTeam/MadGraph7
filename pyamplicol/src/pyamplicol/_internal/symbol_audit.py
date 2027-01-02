# SPDX-License-Identifier: 0BSD
"""A debug instrument for test runs, off by default: every Python-side
creation of a Symbolica symbol by pyAmpliCol code before the aligned blocks
are reserved (``physics.reservation``), outside the reservation itself, is
recorded with its stack.

``$PYAMPLICOL_SYMBOL_AUDIT`` names a directory: importing ``pyamplicol``
then wraps the symbol factory of the registry (``physics.symbols``) and
Symbolica's ``S`` and ``E``, and every process appends its records to
``audit-<pid>.jsonl`` there. A record names the entry (the outermost
pyAmpliCol frame of the innermost run of them, called from code outside the
package), the creating call site, the thread, and its category,
``before-reservation``. When the call created a symbol (``created``,
measured on the first calls of each site), the path creates symbols without
reserving first: a missed trigger (every product path that creates a symbol
must call ``reservation.reserve`` first).

Calls with no pyAmpliCol frame (a user's own Symbolica) are not recorded.

Creations the wrappers cannot see (native code, other packages, Symbolica
community modules) are caught at the reservation itself
(``at_reservation``): every symbol defined when the reservation starts that
was not defined when ``pyamplicol`` was imported is recorded, category
``table-before-reservation``, with the reserving stack. In a run of the
product alone, none of them may be pyAmpliCol's (the test code's own
symbols may be).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

ENVIRONMENT = "PYAMPLICOL_SYMBOL_AUDIT"
_PACKAGE = str(Path(__file__).resolve().parents[1]) + os.sep
_SELF = str(Path(__file__).resolve())
# The standard library's directories (``os`` lives there) and Symbolica's.
_LIBRARIES: tuple[str, ...] = (str(Path(os.__file__).resolve().parent) + os.sep,)
# Calls measured per site before it counts as not creating.
_MEASURED_CALLS = 5
# One lock per process id: a forked child never waits on its parent's.
_STATE_LOCKS: dict[int, threading.Lock] = {}
_DIRECTORY: Path | None = None
# The symbols defined when the instrument was installed (``pyamplicol``
# imported).
_BASE: set[str] | None = None
_WRITTEN: set[tuple[object, ...]] = set()
_MEASURED: dict[tuple[object, ...], int] = {}


def _state_lock() -> threading.Lock:
    return _STATE_LOCKS.setdefault(os.getpid(), threading.Lock())


def enabled() -> bool:
    return _DIRECTORY is not None


def _symbol_count() -> int:
    from symbolica import Expression

    return len(Expression.get_all_symbol_names())


def _site(skip: int) -> tuple[Any, Any] | None:
    """The calling pyAmpliCol frame and the entry: the outermost pyAmpliCol
    frame below the innermost frame of user code (a frame neither of the
    package nor of a library: the standard library, generated code such as
    a dataclass's ``__init__``, installed packages, Symbolica), or the
    outermost pyAmpliCol frame when no user code calls it (the command
    line). None when the caller is not pyAmpliCol code."""

    frame = sys._getframe(skip)
    if not _inside(frame):
        return None
    innermost = entry = frame
    while frame is not None:
        if _inside(frame):
            entry = frame
        elif not _library(frame):
            break
        frame = frame.f_back
    return innermost, entry


def _inside(frame: Any) -> bool:
    name = frame.f_code.co_filename
    return name.startswith(_PACKAGE) and name != _SELF


def _library(frame: Any) -> bool:
    name = frame.f_code.co_filename
    return (
        name.startswith("<")
        or name == _SELF
        or name.startswith(_LIBRARIES)
        or f"{os.sep}site-packages{os.sep}" in name
    )


def _describe(frame: Any) -> str:
    code = frame.f_code
    return f"{os.path.relpath(code.co_filename, _PACKAGE)}:{code.co_qualname}"


def _begin(kind: str) -> tuple[Any, ...] | None:
    from .physics import reservation

    if reservation.published() or reservation.reserving_here():
        return None
    site = _site(3)
    if site is None:
        return None
    innermost, entry = site
    thread = threading.current_thread().name
    category = "before-reservation"
    key = (
        category,
        kind,
        _describe(entry),
        innermost.f_code.co_filename,
        innermost.f_lineno,
    )
    record = {
        "category": category,
        "kind": kind,
        "entry": _describe(entry),
        "site": f"{_describe(innermost)}:{innermost.f_lineno}",
        "thread": thread,
        "pid": os.getpid(),
    }
    with _state_lock():
        if key in _WRITTEN or _MEASURED.get(key, 0) >= _MEASURED_CALLS:
            return None
        _MEASURED[key] = _MEASURED.get(key, 0) + 1
    return key, record, innermost, _symbol_count()


def _end(token: tuple[Any, ...]) -> None:
    key, record, innermost, before = token
    created = _symbol_count() > before
    if created or _MEASURED.get(key, 0) >= _MEASURED_CALLS:
        _write(key, record, innermost, created=created)


def _write(
    key: tuple[object, ...], record: dict[str, Any], frame: Any, *, created: bool | None
) -> None:
    with _state_lock():
        if key in _WRITTEN or _DIRECTORY is None:
            return
        _WRITTEN.add(key)
    record = {
        **record,
        "created": created,
        "stack": traceback.format_stack(frame, limit=40),
    }
    path = _DIRECTORY / f"audit-{os.getpid()}.jsonl"
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def audited(kind: str, function: Callable[..., Any]) -> Callable[..., Any]:
    """``function`` with its calls recorded (``_begin``/``_end``)."""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        token = _begin(kind) if _DIRECTORY is not None else None
        result = function(*args, **kwargs)
        if token is not None:
            _end(token)
        return result

    wrapper.__wrapped__ = function  # type: ignore[attr-defined]
    return wrapper


def at_reservation() -> None:
    """Record the symbols created since the instrument was installed, when
    the reservation starts (``physics.reservation.reserve``)."""

    if _DIRECTORY is None or _BASE is None:
        return
    from symbolica import Expression

    extra = [name for name in Expression.get_all_symbol_names() if name not in _BASE]
    if not extra:
        return
    frame = sys._getframe(1)
    site = _site(1)
    entry = _describe(site[1]) if site is not None else "?"
    record = {
        "category": "table-before-reservation",
        "kind": "table",
        "entry": entry,
        "site": f"{_describe(frame)}:{frame.f_lineno}",
        "thread": threading.current_thread().name,
        "pid": os.getpid(),
        "count": len(extra),
        "names": extra[:200],
        # A test run's current test (pytest sets it), for the triage.
        "test": os.environ.get("PYTEST_CURRENT_TEST"),
    }
    _write(("table", os.getpid()), record, frame, created=True)


def install() -> None:
    """Turn the instrument on when ``$PYAMPLICOL_SYMBOL_AUDIT`` is set
    (before the package's modules import Symbolica's ``S`` and ``E``)."""

    global _DIRECTORY
    directory = os.environ.get(ENVIRONMENT)
    if not directory or _DIRECTORY is not None:
        return
    _DIRECTORY = Path(directory)
    _DIRECTORY.mkdir(parents=True, exist_ok=True)
    import symbolica

    global _BASE
    _BASE = set(symbolica.Expression.get_all_symbol_names())

    global _LIBRARIES
    _LIBRARIES = (*_LIBRARIES, str(Path(symbolica.__file__).resolve().parent) + os.sep)

    for name in ("S", "E"):
        original = getattr(symbolica, name)
        if not hasattr(original, "__wrapped__"):
            setattr(symbolica, name, audited(name, original))
    from .physics import symbols

    symbols._construct_symbol = audited("registry", symbols._construct_symbol)
