#!/usr/bin/env python3
# SPDX-License-Identifier: 0BSD
"""Run a command under a conservative aggregate process-tree memory limit.

The implementation deliberately uses only the Python standard library. Linux
RSS data comes from ``/proc``; macOS uses the platform ``ps`` command and
``proc_pid_rusage`` physical-footprint data. The child starts in a new process
session so the watchdog can terminate both its process group and descendants
that create another process group; its environment announces the limit
(``LIMIT_ENVIRONMENT_VARIABLE``).

On macOS, ``proc_pid_rusage`` refuses the footprint of a process of another
effective user (for example a set-uid helper such as ``ps``). Such a living
descendant is counted by its resident size from the process snapshot while it
is small and brief: the sample fails (and three failed samples in a row stop
the command) once the refusing processes together hold more resident memory
than the smaller of a share of the limit (``--refused-footprint-rss-share``)
and a fixed ceiling (``--refused-footprint-rss-max-mib``), or once one of them
has refused for longer than ``--refused-footprint-seconds``. A zombie holds no
memory and is not counted as refusing. The guarded command's own process must
stay readable, or the sample fails. When ``ps`` is unavailable, the watchdog's
libproc snapshot keeps such a process in the tree with an unknown resident
size; a sample under the limit whose tree holds a process of unknown size
whose footprint is refused too fails.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import datetime as dt
import errno
import hashlib
import json
import math
import os
import platform
import shlex
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

GIB = 1024**3
MIB = 1024**2
DEFAULT_LIMIT_GIB = 30.0
DEFAULT_POLL_INTERVAL = 0.25
DEFAULT_TERMINATE_GRACE = 5.0
# Processes that refuse the footprint query are counted by their resident
# size only while together they hold at most the smaller of this share of the
# limit and this many bytes (512 MiB at the usual 30 GiB limit), and each for
# at most this many seconds. Resident size leaves out compressed and swapped
# memory, so it may stand in only for small, short-lived helpers. The time
# stays above the 10 s after which pyAmpliCol's resource reporter kills its
# ``ps``.
DEFAULT_REFUSED_FOOTPRINT_RSS_SHARE = 0.25
DEFAULT_REFUSED_FOOTPRINT_RSS_MAX_BYTES = 512 * MIB
DEFAULT_REFUSED_FOOTPRINT_SECONDS = 30.0
MEMORY_LIMIT_EXIT_CODE = 137
WATCHDOG_ERROR_EXIT_CODE = 125
RSS_LIMIT_REASON = "process-tree-rss-limit"
MEMORY_PROBE_REASON = "process-tree-memory-probe-unavailable"
DARWIN_PHYSICAL_FOOTPRINT_LIMIT_REASON = (
    "darwin-process-tree-physical-footprint-limit"
)
DARWIN_PHYSICAL_FOOTPRINT_PROBE_REASON = (
    "darwin-process-tree-physical-footprint-probe-unavailable"
)
# Processes refuse the footprint query and their resident size may not stand
# in for it (too large, refusing too long, or of unknown size).
DARWIN_REFUSED_FOOTPRINT_UNBOUNDED_REASON = (
    "darwin-process-tree-refused-footprint-unbounded"
)
# PROC_PIDT_SHORTBSDINFO and the zombie process state (SZOMB) of XNU.
_PROC_PIDT_SHORTBSDINFO = 13
_SZOMB = 5
WATCHDOG_REPORT_KIND = "pyamplicol-memory-watchdog-execution-report"
WATCHDOG_REPORT_SCHEMA = 3
WATCHDOG_SCOPE = "complete-orchestrator-process-tree-v1"
# The guarded command's environment announces the enforced limit in bytes, so
# the command can fit its own concurrency into it (the loop tests' bounded
# child processes, tests/unit/loop_nc_scan.run_bounded).
LIMIT_ENVIRONMENT_VARIABLE = "PYAMPLICOL_MEMORY_WATCHDOG_LIMIT_BYTES"
_RUSAGE_INFO_V0 = 0
_RUSAGE_INFO_V0_BYTES = 96
_RUSAGE_INFO_PHYS_FOOTPRINT_OFFSET = 72


class ProbeError(RuntimeError):
    """Raised when resident-memory information cannot be collected."""


class FootprintAccessDenied(ProbeError):
    """Living processes refused the physical-footprint query.

    ``footprints`` holds every footprint that could be read, ``refused`` maps
    each refusing pid to its errno and ``names`` to its process name when it
    could be had.
    """

    def __init__(
        self,
        footprints: dict[int, int],
        refused: dict[int, int],
        names: dict[int, str],
    ) -> None:
        pid = min(refused)
        super().__init__(
            f"proc_pid_rusage({pid}) failed: {os.strerror(refused[pid])}"
        )
        self.footprints = footprints
        self.refused = refused
        self.names = names


class FootprintUnbounded(ProbeError):
    """Refused footprints that the resident size may not stand in for.

    ``pids`` lists the processes concerned.
    """

    def __init__(self, message: str, pids: Iterable[int]) -> None:
        super().__init__(message)
        self.pids = tuple(sorted(set(pids)))


@dataclass(frozen=True, slots=True)
class ProcessInfo:
    """One process record from a platform RSS probe."""

    pid: int
    ppid: int
    pgid: int
    rss_bytes: int
    cpu_seconds: float | None = None
    # True when the process is known but its resident size could not be read
    # (``rss_bytes`` is then 0); only the Darwin libproc snapshot sets it.
    rss_unknown: bool = False


@dataclass(frozen=True, slots=True)
class MemorySample:
    """Aggregate memory and members belonging to the guarded command."""

    rss_bytes: int
    members: tuple[ProcessInfo, ...]
    physical_footprint_bytes: int | None = None
    # Members whose footprint was refused and is counted by resident size:
    # (pid, process name when known).
    footprint_refused: tuple[tuple[int, str | None], ...] = ()


Snapshotter = Callable[[], dict[int, ProcessInfo]]
PhysicalFootprintProbe = Callable[[Iterable[int]], dict[int, int]]
PidExistsProbe = Callable[[int], bool]


def _pid_exists(pid: int) -> bool:
    """Return whether ``pid`` still exists without requiring signal authority."""

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def _sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def _result_identity(path: Path) -> dict[str, object]:
    lexical = Path(os.path.abspath(path.expanduser()))
    resolved = lexical.resolve(strict=True)
    if not resolved.is_file():
        raise OSError(f"bound result is not a regular file: {path}")
    before = resolved.stat()
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = resolved.stat()
    if (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    ) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise OSError(f"bound result changed while it was hashed: {path}")
    return {
        "path": str(path),
        "resolved_path": str(resolved),
        "size_bytes": after.st_size,
        "sha256": digest.hexdigest(),
    }


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    destination = Path(os.path.abspath(path.expanduser()))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise OSError(f"watchdog report already exists: {destination}")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(_canonical_json_bytes(payload) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _positive_finite(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return parsed


def _nonnegative_finite(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative finite number")
    return parsed


def _nonnegative_finite_mib(value: str) -> float:
    parsed = _nonnegative_finite(value)
    if not math.isfinite(parsed * MIB):
        raise argparse.ArgumentTypeError("is too large")
    return parsed


def _share(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1")
    return parsed


def _parse_proc_stat(text: str) -> tuple[int, int]:
    """Return ``(ppid, pgid)`` from Linux ``/proc/PID/stat`` text."""

    closing_parenthesis = text.rfind(")")
    if closing_parenthesis < 0:
        raise ValueError("missing process-name terminator")
    fields = text[closing_parenthesis + 1 :].split()
    # fields starts at the kernel's field 3 (state).
    if len(fields) < 3:
        raise ValueError("incomplete /proc stat record")
    return int(fields[1]), int(fields[2])


def _parse_proc_status_rss(text: str) -> int:
    """Return RSS bytes from Linux ``/proc/PID/status`` text."""

    for line in text.splitlines():
        if not line.startswith("VmRSS:"):
            continue
        fields = line.split()
        if len(fields) != 3 or fields[2].lower() != "kb":
            raise ValueError(f"invalid VmRSS record: {line!r}")
        return int(fields[1]) * 1024
    return 0


def _parse_ps_output(text: str) -> dict[int, ProcessInfo]:
    """Parse ``ps -axo pid=,ppid=,pgid=,rss=`` output."""

    records: dict[int, ProcessInfo] = {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(f"invalid ps row {line_number}: {line!r}")
        pid, ppid, pgid, rss_kib = map(int, fields)
        if min(pid, ppid, pgid, rss_kib) < 0:
            raise ValueError(f"negative ps value on row {line_number}")
        records[pid] = ProcessInfo(pid, ppid, pgid, rss_kib * 1024)
    return records


def _linux_proc_snapshot(proc_root: Path = Path("/proc")) -> dict[int, ProcessInfo]:
    """Collect a Linux process snapshot directly from procfs."""

    records: dict[int, ProcessInfo] = {}
    try:
        entries = tuple(proc_root.iterdir())
    except OSError as error:
        raise ProbeError(f"cannot enumerate {proc_root}: {error}") from error
    for entry in entries:
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            status_text = (entry / "status").read_text(
                encoding="utf-8", errors="replace"
            )
            ppid, pgid = _parse_proc_stat(stat_text)
            rss_bytes = _parse_proc_status_rss(status_text)
        except (OSError, ValueError):
            # Processes can disappear or become inaccessible between directory
            # enumeration and reading their records.
            continue
        records[pid] = ProcessInfo(pid, ppid, pgid, rss_bytes)
    if not records:
        raise ProbeError(f"{proc_root} yielded no readable process records")
    return records


def _ps_snapshot() -> dict[int, ProcessInfo]:
    """Collect a portable BSD/POSIX ``ps`` process snapshot."""

    environment = os.environ.copy()
    environment["LC_ALL"] = "C"
    try:
        completed = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,pgid=,rss="],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ProbeError(f"cannot execute ps: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise ProbeError(f"ps process probe failed: {detail}")
    try:
        records = _parse_ps_output(completed.stdout)
    except ValueError as error:
        raise ProbeError(str(error)) from error
    if not records:
        raise ProbeError("ps process probe yielded no records")
    return records


def _parse_darwin_bsdinfo(text: bytes) -> tuple[int, int, int]:
    """Return ``(pid, ppid, pgid)`` from Darwin ``proc_bsdinfo`` bytes."""

    # These stable fields precede variable-size names in libproc.h.  pbi_pgid
    # follows pbi_nfiles after the two fixed 16/32-byte name buffers.
    if len(text) < 104:
        raise ValueError("incomplete Darwin proc_bsdinfo record")
    pid = struct.unpack_from("=I", text, 12)[0]
    ppid = struct.unpack_from("=I", text, 16)[0]
    pgid = struct.unpack_from("=I", text, 100)[0]
    return pid, ppid, pgid


def _parse_darwin_short_bsdinfo(text: bytes) -> tuple[int, int, int]:
    """Return ``(pid, ppid, pgid)`` from Darwin ``proc_bsdshortinfo`` bytes."""

    if len(text) < 12:
        raise ValueError("incomplete Darwin proc_bsdshortinfo record")
    pid, ppid, pgid = struct.unpack_from("=III", text, 0)
    return pid, ppid, pgid


def _parse_darwin_taskinfo_rss(text: bytes) -> int:
    """Return resident bytes from Darwin ``proc_taskinfo`` bytes."""

    if len(text) < 16:
        raise ValueError("incomplete Darwin proc_taskinfo record")
    return struct.unpack_from("=Q", text, 8)[0]


def _parse_darwin_taskinfo_cpu_seconds(
    text: bytes,
    *,
    timebase_numer: int,
    timebase_denom: int,
) -> float:
    """Return cumulative user and system CPU seconds from ``proc_taskinfo``."""

    if len(text) < 32:
        raise ValueError("incomplete Darwin proc_taskinfo CPU record")
    if timebase_numer <= 0 or timebase_denom <= 0:
        raise ValueError("invalid Darwin Mach timebase")
    user_ticks = struct.unpack_from("=Q", text, 16)[0]
    system_ticks = struct.unpack_from("=Q", text, 24)[0]
    return (user_ticks + system_ticks) * timebase_numer / timebase_denom / 1e9


class _MachTimebaseInfo(ctypes.Structure):
    _fields_ = (("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32))


def _darwin_mach_timebase(library: object | None = None) -> tuple[int, int]:
    """Return the Mach absolute-time nanosecond conversion ratio."""

    if library is None:
        try:
            library = ctypes.CDLL(None)
        except OSError as error:
            raise ProbeError(f"cannot load Darwin Mach runtime: {error}") from error
    try:
        mach_timebase_info = library.mach_timebase_info  # type: ignore[attr-defined]
    except AttributeError as error:
        raise ProbeError(f"cannot load mach_timebase_info: {error}") from error
    mach_timebase_info.argtypes = (ctypes.POINTER(_MachTimebaseInfo),)
    mach_timebase_info.restype = ctypes.c_int
    timebase = _MachTimebaseInfo()
    result = mach_timebase_info(ctypes.byref(timebase))
    if result != 0 or timebase.numer <= 0 or timebase.denom <= 0:
        raise ProbeError(
            "Darwin mach_timebase_info failed "
            f"(result={result}, numer={timebase.numer}, denom={timebase.denom})"
        )
    return int(timebase.numer), int(timebase.denom)


def _parse_darwin_rusage_phys_footprint(text: bytes) -> int:
    """Return ``ri_phys_footprint`` from Darwin ``rusage_info_v0`` bytes."""

    minimum_size = _RUSAGE_INFO_PHYS_FOOTPRINT_OFFSET + 8
    if len(text) < minimum_size:
        raise ValueError("incomplete Darwin rusage_info_v0 record")
    return struct.unpack_from(
        "=Q", text, _RUSAGE_INFO_PHYS_FOOTPRINT_OFFSET
    )[0]


class DarwinPhysicalFootprintProbe:
    """Read per-process physical footprints through Darwin ``libproc``."""

    def __init__(
        self,
        library: object | None = None,
        *,
        pid_exists: PidExistsProbe = _pid_exists,
    ) -> None:
        if library is None:
            library_name = (
                ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib"
            )
            try:
                library = ctypes.CDLL(library_name, use_errno=True)
            except OSError as error:
                raise ProbeError(
                    f"cannot load Darwin proc_pid_rusage: {error}"
                ) from error
        try:
            proc_pid_rusage = library.proc_pid_rusage  # type: ignore[attr-defined]
        except AttributeError as error:
            raise ProbeError(
                f"cannot load Darwin proc_pid_rusage: {error}"
            ) from error
        proc_pid_rusage.argtypes = (
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        )
        proc_pid_rusage.restype = ctypes.c_int
        self._proc_pid_rusage = proc_pid_rusage
        self._pid_exists = pid_exists
        # Only used to name a refusing process in a log line.
        # ``proc_pidpath`` (PROC_PIDPATHINFO) is not limited to the caller's
        # own user in XNU; ``proc_name`` (PROC_PIDTBSDINFO) is, so it is only
        # the fallback.
        self._proc_pidpath = getattr(library, "proc_pidpath", None)
        self._proc_name = getattr(library, "proc_name", None)
        for function in (self._proc_pidpath, self._proc_name):
            if function is not None:
                function.argtypes = (
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                )
                function.restype = ctypes.c_int
        # Only used to tell a zombie, which holds no memory, from a living
        # process: PROC_PIDT_SHORTBSDINFO has no same-user check in XNU and,
        # with a non-zero argument, also finds zombies.
        self._proc_pidinfo = getattr(library, "proc_pidinfo", None)
        if self._proc_pidinfo is not None:
            self._proc_pidinfo.argtypes = (
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.c_int,
            )
            self._proc_pidinfo.restype = ctypes.c_int
        # Pids that refused in the last call (up to where it stopped), with
        # their name looked up once at the first refusal: a refusing process
        # is named once, and a known refuser is queried once per call instead
        # of three times.
        self._refused_names: dict[int, str | None] = {}

    def _is_zombie_or_gone(self, pid: int) -> bool:
        """Whether ``pid`` is a zombie or gone; False when it cannot be told."""

        if self._proc_pidinfo is None:
            return False
        try:
            buffer = ctypes.create_string_buffer(64)
            size = self._proc_pidinfo(pid, _PROC_PIDT_SHORTBSDINFO, 1, buffer, 64)
            if not isinstance(size, int):
                return False
            if size < 16:
                # Not found even as a zombie: gone, if ``kill`` agrees.
                return not self._pid_exists(pid)
            return struct.unpack_from("=I", buffer.raw, 12)[0] == _SZOMB
        except Exception:
            return False

    def _process_name(self, pid: int) -> str | None:
        """Best-effort executable path or process name; never raises."""

        # PROC_PIDPATHINFO_MAXSIZE: libproc refuses a smaller path buffer
        # than MAXPATHLEN and a larger one than this.
        for function, size in ((self._proc_pidpath, 4096), (self._proc_name, 256)):
            if function is None:
                continue
            try:
                buffer = ctypes.create_string_buffer(size)
                length = function(pid, buffer, size)
                if not isinstance(length, int) or length <= 0:
                    continue
                name = buffer.raw[: min(length, size)].decode(
                    "utf-8", errors="replace"
                )
            except Exception:
                continue
            if name.isprintable():
                return name
        return None

    def __call__(self, pids: Iterable[int]) -> dict[int, int]:
        """Return the readable footprints; omit processes that exited.

        Raises ``FootprintAccessDenied`` after the loop when living processes
        refused the query, and ``ProbeError`` on any other failure.
        """

        footprints: dict[int, int] = {}
        refused: dict[int, int] = {}
        names: dict[int, str] = {}
        known_names = self._refused_names
        refused_names: dict[int, str | None] = {}
        try:
            self._query(pids, footprints, refused, names, known_names, refused_names)
        finally:
            # Only this call's refusers stay, also when it stopped early.
            self._refused_names = refused_names
        if refused:
            raise FootprintAccessDenied(footprints, refused, names)
        return footprints

    def _query(
        self,
        pids: Iterable[int],
        footprints: dict[int, int],
        refused: dict[int, int],
        names: dict[int, str],
        known_names: Mapping[int, str | None],
        refused_names: dict[int, str | None],
    ) -> None:
        for pid in sorted(set(pids)):
            error_number = 0
            buffer = ctypes.create_string_buffer(_RUSAGE_INFO_V0_BYTES)
            attempts = 1 if pid in known_names else 3
            for attempt in range(attempts):
                ctypes.set_errno(0)
                result = self._proc_pid_rusage(
                    pid,
                    _RUSAGE_INFO_V0,
                    buffer,
                )
                if result == 0:
                    footprints[pid] = _parse_darwin_rusage_phys_footprint(
                        buffer.raw
                    )
                    break
                error_number = ctypes.get_errno()
                if error_number in {errno.ENOENT, errno.ESRCH}:
                    # The process exited between the process-tree and
                    # footprint snapshots. Its prior RSS remains in this
                    # sample.
                    break
                if (
                    error_number not in {errno.EACCES, errno.EPERM}
                    or attempt == attempts - 1
                ):
                    break
                # Retry in place in case the refusal is transient (a process
                # crossing exec or exit). A process of another effective user,
                # such as a set-uid helper, keeps refusing; see below.
            else:  # pragma: no cover - the bounded loop always breaks
                result = -1
            if result == 0 or error_number in {errno.ENOENT, errno.ESRCH}:
                continue
            if error_number in {errno.EACCES, errno.EPERM}:
                # ``proc_pid_rusage`` and ``kill(pid, 0)`` both still find a
                # zombie, which holds no memory: treat it as exited.
                if self._pid_exists(pid) and not self._is_zombie_or_gone(pid):
                    # A living process refuses: macOS denies another effective
                    # user's process to an unprivileged caller. The caller
                    # decides whether its resident size may stand in.
                    refused[pid] = error_number
                    name = (
                        known_names[pid]
                        if pid in known_names
                        else self._process_name(pid)
                    )
                    refused_names[pid] = name
                    if name:
                        names[pid] = name
                # Otherwise it exited; the sampler keeps its last RSS.
                continue
            detail = (
                os.strerror(error_number) if error_number else "unknown error"
            )
            raise ProbeError(
                f"proc_pid_rusage({pid}) failed: {detail}"
            )


def _darwin_libproc_snapshot(
    library: object | None = None, *, keep_unreadable: bool = False
) -> dict[int, ProcessInfo]:
    """Collect a Darwin snapshot through libproc.

    The watchdog uses it when ``ps`` is unavailable; the performance-report
    supervisor uses it as its only macOS snapshot.

    A process of another effective user refuses PROC_PIDTBSDINFO and
    PROC_PIDTASKINFO to an unprivileged caller, but not PROC_PIDT_SHORTBSDINFO
    (XNU's ``proc_pidinfo`` checks the user for neither it nor
    PROC_PIDPATHINFO). By default such a process is left out. With
    ``keep_unreadable`` it keeps its record, with its parent and group, so it
    and its descendants stay in the guarded tree; its resident size is unknown
    (``rss_unknown``) and the watchdog must bound it otherwise.
    """

    if library is None:
        library_name = (
            ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib"
        )
        try:
            library = ctypes.CDLL(library_name)
        except OSError as error:
            raise ProbeError(f"cannot load Darwin libproc: {error}") from error

    library.proc_listallpids.argtypes = (ctypes.c_void_p, ctypes.c_int)
    library.proc_listallpids.restype = ctypes.c_int
    library.proc_pidinfo.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_int,
    )
    library.proc_pidinfo.restype = ctypes.c_int

    try:
        timebase = _darwin_mach_timebase()
    except ProbeError:
        # CPU time is optional telemetry. Process inventory and RSS remain
        # authoritative when the host cannot expose the Mach timebase.
        timebase = None

    estimated_count = library.proc_listallpids(None, 0)
    if estimated_count <= 0:
        raise ProbeError("Darwin libproc process enumeration failed")
    capacity = estimated_count + 1024
    pid_buffer = (ctypes.c_int * capacity)()
    listed_count = library.proc_listallpids(pid_buffer, ctypes.sizeof(pid_buffer))
    if listed_count <= 0:
        raise ProbeError("Darwin libproc process enumeration yielded no records")

    # PROC_PIDTBSDINFO, PROC_PIDTASKINFO and PROC_PIDT_SHORTBSDINFO are stable
    # public libproc flavours.
    proc_pidtbsdinfo = 3
    proc_pidtaskinfo = 4
    proc_pidt_shortbsdinfo = 13
    bsd_buffer = ctypes.create_string_buffer(256)
    task_buffer = ctypes.create_string_buffer(256)
    records: dict[int, ProcessInfo] = {}
    for raw_pid in pid_buffer[: min(listed_count, capacity)]:
        pid = int(raw_pid)
        if pid <= 0:
            continue
        try:
            bsd_size = library.proc_pidinfo(
                pid,
                proc_pidtbsdinfo,
                0,
                bsd_buffer,
                len(bsd_buffer),
            )
            if bsd_size >= 104:
                identity = _parse_darwin_bsdinfo(bsd_buffer.raw[:bsd_size])
            elif not keep_unreadable:
                continue
            else:
                short_size = library.proc_pidinfo(
                    pid,
                    proc_pidt_shortbsdinfo,
                    0,
                    bsd_buffer,
                    len(bsd_buffer),
                )
                if short_size < 12:
                    # The process exited.
                    continue
                identity = _parse_darwin_short_bsdinfo(
                    bsd_buffer.raw[:short_size]
                )
        except ValueError:
            continue
        record_pid, ppid, pgid = identity
        if record_pid != pid:
            continue
        task_size = library.proc_pidinfo(
            pid,
            proc_pidtaskinfo,
            0,
            task_buffer,
            len(task_buffer),
        )
        if task_size < 16:
            # Refused (another effective user) or exited since.
            if keep_unreadable:
                records[pid] = ProcessInfo(pid, ppid, pgid, 0, rss_unknown=True)
            continue
        rss_bytes = _parse_darwin_taskinfo_rss(task_buffer.raw[:task_size])
        cpu_seconds = None
        if timebase is not None:
            with suppress(ValueError):
                cpu_seconds = _parse_darwin_taskinfo_cpu_seconds(
                    task_buffer.raw[:task_size],
                    timebase_numer=timebase[0],
                    timebase_denom=timebase[1],
                )
        records[pid] = ProcessInfo(pid, ppid, pgid, rss_bytes, cpu_seconds)
    if not records:
        raise ProbeError("Darwin libproc process probe yielded no records")
    return records


def process_snapshot(system: str | None = None) -> dict[int, ProcessInfo]:
    """Collect one process snapshot on supported macOS and Linux hosts."""

    host = system or platform.system()
    if host == "Linux":
        try:
            return _linux_proc_snapshot()
        except ProbeError:
            return _ps_snapshot()
    if host == "Darwin":
        try:
            return _ps_snapshot()
        except ProbeError:
            return _darwin_libproc_snapshot(keep_unreadable=True)
    raise ProbeError(f"unsupported host for RSS monitoring: {host or '<unknown>'}")


class ProcessTreeSampler:
    """Track one process tree while retaining descendants that re-parent."""

    def __init__(self, root_pid: int, root_pgid: int) -> None:
        self.root_pid = root_pid
        self.root_pgid = root_pgid
        self._known_pids = {root_pid}

    def sample(
        self,
        records: dict[int, ProcessInfo],
        physical_footprint_probe: PhysicalFootprintProbe | None = None,
    ) -> MemorySample:
        children: dict[int, list[int]] = defaultdict(list)
        for record in records.values():
            children[record.ppid].append(record.pid)

        selected = {pid for pid in self._known_pids if pid in records} | {
            record.pid for record in records.values() if record.pgid == self.root_pgid
        }
        if self.root_pid in records:
            selected.add(self.root_pid)

        pending = list(selected)
        while pending:
            parent = pending.pop()
            for child in children.get(parent, ()):
                if child not in selected:
                    selected.add(child)
                    pending.append(child)

        self._known_pids = selected
        members = tuple(records[pid] for pid in sorted(selected))
        physical_footprint: int | None = None
        footprint_refused: tuple[tuple[int, str | None], ...] = ()
        if physical_footprint_probe is not None:
            try:
                footprints = physical_footprint_probe(
                    member.pid for member in members
                )
            except FootprintAccessDenied as denied:
                root_errno = denied.refused.get(self.root_pid)
                if root_errno is not None:
                    # The guarded command's own footprint must be readable.
                    raise ProbeError(
                        f"proc_pid_rusage({self.root_pid}) failed:"
                        f" {os.strerror(root_errno)} (guarded command)"
                    ) from denied
                footprints = denied.footprints
                footprint_refused = tuple(
                    (pid, denied.names.get(pid)) for pid in sorted(denied.refused)
                )
            # A member that exited between the snapshots, or that refused the
            # query, is counted by its RSS from the snapshot.
            physical_footprint = sum(
                footprints.get(member.pid, member.rss_bytes)
                for member in members
            )
        # A member of unknown resident size (libproc snapshot) counts 0 here,
        # so the sample is a lower bound; ``run_guarded`` fails it under the
        # limit when that member's footprint is refused too.
        return MemorySample(
            rss_bytes=sum(record.rss_bytes for record in members),
            members=members,
            physical_footprint_bytes=physical_footprint,
            footprint_refused=footprint_refused,
        )


def guarded_environment(
    limit_bytes: int, environment: Mapping[str, str] | None = None
) -> dict[str, str]:
    """``environment`` (default: this process's) with the limit announced in
    ``LIMIT_ENVIRONMENT_VARIABLE``: the tighter of an enclosing watchdog's
    announcement and ``limit_bytes``."""

    child = dict(os.environ if environment is None else environment)
    try:
        enclosing = int(child.get(LIMIT_ENVIRONMENT_VARIABLE, "").strip())
    except ValueError:
        enclosing = 0
    announced = min(enclosing, limit_bytes) if enclosing > 0 else limit_bytes
    child[LIMIT_ENVIRONMENT_VARIABLE] = str(announced)
    return child


def _format_bytes(value: int) -> str:
    return f"{value / GIB:.3f} GiB"


def _refused_footprint_problem(
    sample: MemorySample,
    refused_since: dict[int, float],
    now: float,
    *,
    rss_cap_bytes: int,
    max_seconds: float,
) -> FootprintUnbounded | None:
    """Why the resident size may not stand in for the refused footprints.

    ``refused_since`` maps each pid refusing in consecutive samples to the
    time it first refused; it is updated here.
    """

    refused = dict(sample.footprint_refused)
    for pid in tuple(refused_since):
        if pid not in refused:
            del refused_since[pid]
    for pid in refused:
        refused_since.setdefault(pid, now)
    if not refused:
        return None
    unknown = [
        member.pid
        for member in sample.members
        if member.rss_unknown and member.pid in refused
    ]
    if unknown:
        return FootprintUnbounded(
            "neither resident size nor physical footprint is readable for"
            f" pid {','.join(map(str, unknown))} in the guarded tree",
            unknown,
        )
    labels = ",".join(f"{pid}({name or '?'})" for pid, name in refused.items())
    refused_rss = sum(
        member.rss_bytes for member in sample.members if member.pid in refused
    )
    if refused_rss > rss_cap_bytes:
        return FootprintUnbounded(
            f"processes refusing the physical footprint pid(process)={labels}"
            f" hold {_format_bytes(refused_rss)} resident, more than"
            f" {_format_bytes(rss_cap_bytes)}; their footprint cannot be bounded",
            refused,
        )
    oldest = min(refused, key=lambda pid: refused_since[pid])
    if now - refused_since[oldest] > max_seconds:
        return FootprintUnbounded(
            "physical footprint refused for more than"
            f" {max_seconds:g} s by pid(process)={oldest}({refused[oldest] or '?'});"
            " its footprint cannot be bounded",
            (oldest,),
        )
    return None


def _guard_observation(sample: MemorySample) -> tuple[int, str]:
    """Return the conservative enforced byte count and stable reason code."""

    physical = sample.physical_footprint_bytes
    if physical is not None and physical >= sample.rss_bytes:
        return physical, DARWIN_PHYSICAL_FOOTPRINT_LIMIT_REASON
    return sample.rss_bytes, RSS_LIMIT_REASON


def _normalized_exit_code(returncode: int) -> int:
    if returncode >= 0:
        return returncode
    return 128 + min(-returncode, 127)


def _signal_members(
    members: Iterable[ProcessInfo], root_pgid: int, selected_signal: int
) -> None:
    try:
        os.killpg(root_pgid, selected_signal)
    except ProcessLookupError:
        pass
    except PermissionError:
        pass
    for member in members:
        if member.pgid == root_pgid:
            continue
        try:
            os.kill(member.pid, selected_signal)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass


def _terminate_tree(
    process: subprocess.Popen[bytes],
    sampler: ProcessTreeSampler,
    snapshotter: Snapshotter,
    *,
    grace_period: float,
    poll_interval: float,
) -> None:
    try:
        sample = sampler.sample(snapshotter())
    except ProbeError:
        sample = MemorySample(0, ())
    _signal_members(sample.members, sampler.root_pgid, signal.SIGTERM)

    deadline = time.monotonic() + grace_period
    while time.monotonic() < deadline:
        try:
            sample = sampler.sample(snapshotter())
        except ProbeError:
            sample = MemorySample(0, ())
        if process.poll() is not None and not sample.members:
            return
        time.sleep(min(poll_interval, max(deadline - time.monotonic(), 0.01)))

    try:
        sample = sampler.sample(snapshotter())
    except ProbeError:
        sample = MemorySample(0, ())
    _signal_members(sample.members, sampler.root_pgid, signal.SIGKILL)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=max(grace_period, 1.0))


def _emit_final_report(
    *,
    report_path: Path | None,
    bound_result_path: Path | None,
    command: Sequence[str],
    working_directory: str,
    started_at_utc: str,
    started_monotonic: float,
    child_pid: int | None,
    child_exit_code: int | None,
    watchdog_exit_code: int,
    outcome: str,
    reason: str | None,
    limit_bytes: int,
    poll_interval: float,
    terminate_grace: float,
    metric: str,
    probe_sample_count: int,
    probe_failure_count: int,
    maximum_consecutive_probe_failures: int,
    peak_rss_bytes: int,
    peak_physical_footprint_bytes: int | None,
    peak_guard_bytes: int,
    peak_processes: int,
    stderr: TextIO,
    footprint_rss_fallback_samples: int = 0,
    footprint_rss_fallback_pids: Iterable[int] = (),
    footprint_unbounded_pids: Iterable[int] = (),
) -> int:
    """Write one terminal content-addressed report and return the final status.

    ``footprint_rss_fallback_samples`` counts the samples in which a process
    refusing the physical-footprint query was counted by its resident size,
    and ``footprint_rss_fallback_pids`` lists those processes.
    ``footprint_unbounded_pids`` lists the refusing processes that failed a
    sample because their resident size could not stand in.
    """

    if report_path is None:
        return watchdog_exit_code

    binding_error: str | None = None
    bound_result: dict[str, object] | None = None
    if bound_result_path is not None:
        try:
            bound_result = _result_identity(bound_result_path)
        except OSError as error:
            binding_error = str(error)
            if watchdog_exit_code == 0:
                watchdog_exit_code = WATCHDOG_ERROR_EXIT_CODE
                outcome = "result-binding-failed"
                reason = "bound-result-unavailable"

    enforcement_completed = (
        watchdog_exit_code == 0
        and child_exit_code == 0
        and outcome == "command-finished"
    )
    payload: dict[str, object] = {
        "kind": WATCHDOG_REPORT_KIND,
        "schema_version": WATCHDOG_REPORT_SCHEMA,
        "complete": True,
        "passes": (
            watchdog_exit_code == 0
            and child_exit_code == 0
            and enforcement_completed
            and (bound_result_path is None or bound_result is not None)
        ),
        "watchdog": _result_identity(Path(__file__).resolve()),
        "working_directory": working_directory,
        "execution": {
            "command": list(command),
            "command_sha256": _sha256(list(command)),
            "started_at_utc": started_at_utc,
            "finished_at_utc": _utc_now(),
            "elapsed_wall_seconds": max(time.monotonic() - started_monotonic, 0.0),
            "child_pid": child_pid,
            "child_exit_code": child_exit_code,
            "watchdog_exit_code": watchdog_exit_code,
            "outcome": outcome,
            "reason": reason,
        },
        "enforcement": {
            "scope": WATCHDOG_SCOPE,
            "limit_bytes": limit_bytes,
            "poll_interval_seconds": poll_interval,
            "terminate_grace_seconds": terminate_grace,
            "metric": metric,
            "probe_sample_count": probe_sample_count,
            "probe_failure_count": probe_failure_count,
            "maximum_consecutive_probe_failures": (
                maximum_consecutive_probe_failures
            ),
            "completed_under_retry_policy": enforcement_completed,
            "peak_rss_bytes": peak_rss_bytes,
            "peak_physical_footprint_bytes": peak_physical_footprint_bytes,
            "peak_guard_bytes": peak_guard_bytes,
            "peak_processes": peak_processes,
            "footprint_rss_fallback_samples": footprint_rss_fallback_samples,
            "footprint_rss_fallback_pids": sorted(set(footprint_rss_fallback_pids)),
            "footprint_unbounded_pids": sorted(set(footprint_unbounded_pids)),
        },
        "result_binding": {
            "requested": bound_result_path is not None,
            "requested_path": (
                None if bound_result_path is None else str(bound_result_path)
            ),
            "identity": bound_result,
            "error": binding_error,
        },
    }
    payload["content_sha256"] = _sha256(payload)
    try:
        _write_json_atomic(report_path, payload)
    except OSError as error:
        print(
            f"memory-watchdog: cannot write final report: {error}",
            file=stderr,
            flush=True,
        )
        return WATCHDOG_ERROR_EXIT_CODE
    return watchdog_exit_code


def run_guarded(
    command: Sequence[str],
    *,
    limit_bytes: int,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    terminate_grace: float = DEFAULT_TERMINATE_GRACE,
    snapshotter: Snapshotter = process_snapshot,
    physical_footprint_probe: PhysicalFootprintProbe | None = None,
    stderr: TextIO = sys.stderr,
    report_path: Path | None = None,
    bound_result_path: Path | None = None,
    refused_footprint_rss_share: float = DEFAULT_REFUSED_FOOTPRINT_RSS_SHARE,
    refused_footprint_seconds: float = DEFAULT_REFUSED_FOOTPRINT_SECONDS,
    refused_footprint_rss_max_bytes: float = DEFAULT_REFUSED_FOOTPRINT_RSS_MAX_BYTES,
) -> int:
    """Run ``command`` and return its shell-compatible exit status."""

    if not command:
        raise ValueError("command must not be empty")
    if limit_bytes <= 0:
        raise ValueError("limit_bytes must be positive")
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")
    if terminate_grace < 0:
        raise ValueError("terminate_grace must be non-negative")
    if not 0 <= refused_footprint_rss_share <= 1:
        raise ValueError("refused_footprint_rss_share must lie in [0, 1]")
    for name, value in (
        ("refused_footprint_seconds", refused_footprint_seconds),
        ("refused_footprint_rss_max_bytes", refused_footprint_rss_max_bytes),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a non-negative finite number")
    refused_rss_cap = min(
        int(limit_bytes * refused_footprint_rss_share),
        int(refused_footprint_rss_max_bytes),
    )

    started_at_utc = _utc_now()
    started_monotonic = time.monotonic()
    working_directory = str(Path.cwd())
    metric = (
        "max(process-tree-rss,darwin-process-tree-physical-footprint)"
        if physical_footprint_probe is not None
        else "process-tree-rss"
    )
    child_pid: int | None = None
    peak_rss = 0
    peak_physical_footprint: int | None = (
        0 if physical_footprint_probe is not None else None
    )
    peak_guard = 0
    peak_processes = 0
    probe_sample_count = 0
    probe_failure_count = 0
    maximum_consecutive_probe_failures = 0
    footprint_rss_fallback_samples = 0
    footprint_rss_fallback_pids: set[int] = set()
    footprint_unbounded_pids: set[int] = set()
    refused_since: dict[int, float] = {}
    report_emitted = False

    def fallback_detail() -> str:
        if not footprint_rss_fallback_samples:
            return ""
        return f" footprint_rss_fallback_samples={footprint_rss_fallback_samples}"

    def finish(
        exit_code: int,
        *,
        child_exit_code: int | None,
        outcome: str,
        reason: str | None = None,
    ) -> int:
        nonlocal report_emitted
        report_emitted = True
        return _emit_final_report(
            report_path=report_path,
            bound_result_path=bound_result_path,
            command=command,
            working_directory=working_directory,
            started_at_utc=started_at_utc,
            started_monotonic=started_monotonic,
            child_pid=child_pid,
            child_exit_code=child_exit_code,
            watchdog_exit_code=exit_code,
            outcome=outcome,
            reason=reason,
            limit_bytes=limit_bytes,
            poll_interval=poll_interval,
            terminate_grace=terminate_grace,
            metric=metric,
            probe_sample_count=probe_sample_count,
            probe_failure_count=probe_failure_count,
            maximum_consecutive_probe_failures=(
                maximum_consecutive_probe_failures
            ),
            peak_rss_bytes=peak_rss,
            peak_physical_footprint_bytes=peak_physical_footprint,
            peak_guard_bytes=peak_guard,
            peak_processes=peak_processes,
            stderr=stderr,
            footprint_rss_fallback_samples=footprint_rss_fallback_samples,
            footprint_rss_fallback_pids=footprint_rss_fallback_pids,
            footprint_unbounded_pids=footprint_unbounded_pids,
        )

    try:
        process = subprocess.Popen(
            tuple(command),
            start_new_session=True,
            env=guarded_environment(limit_bytes),
        )
    except FileNotFoundError:
        print(f"memory-watchdog: command not found: {command[0]}", file=stderr)
        return finish(
            127,
            child_exit_code=None,
            outcome="command-not-found",
            reason="command-not-found",
        )
    except OSError as error:
        print(f"memory-watchdog: cannot start command: {error}", file=stderr)
        return finish(
            126,
            child_exit_code=None,
            outcome="command-start-failed",
            reason="command-start-failed",
        )

    child_pid = process.pid
    sampler = ProcessTreeSampler(process.pid, process.pid)
    print(
        "memory-watchdog: guarding"
        f" pid={process.pid} limit={_format_bytes(limit_bytes)}"
        f" metric={metric}"
        f" command={shlex.join(command)}",
        file=stderr,
        flush=True,
    )

    received_signal: int | None = None
    previous_handlers: dict[int, signal.Handlers] = {}

    def remember_signal(signum: int, _frame: object) -> None:
        nonlocal received_signal
        received_signal = signum

    if threading.current_thread() is threading.main_thread():
        for selected_signal in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous_handlers[selected_signal] = signal.getsignal(selected_signal)
            signal.signal(selected_signal, remember_signal)

    consecutive_probe_failures = 0
    pending_probe_reason: str | None = None
    try:
        while True:
            if received_signal is not None:
                _terminate_tree(
                    process,
                    sampler,
                    snapshotter,
                    grace_period=terminate_grace,
                    poll_interval=poll_interval,
                )
                return finish(
                    128 + received_signal,
                    child_exit_code=(
                        None
                        if process.poll() is None
                        else _normalized_exit_code(process.returncode)
                    ),
                    outcome="watchdog-signalled",
                    reason=f"signal-{received_signal}",
                )

            if pending_probe_reason is not None:
                returncode = process.poll()
                if returncode is not None:
                    print(
                        "memory-watchdog: command exited while memory"
                        " enforcement was unavailable"
                        f" reason={pending_probe_reason}"
                        f" child_exit={_normalized_exit_code(returncode)}"
                        + fallback_detail(),
                        file=stderr,
                        flush=True,
                    )
                    return finish(
                        WATCHDOG_ERROR_EXIT_CODE,
                        child_exit_code=_normalized_exit_code(returncode),
                        outcome="memory-enforcement-unavailable",
                        reason=pending_probe_reason,
                    )

            probe_reason = MEMORY_PROBE_REASON
            try:
                records = snapshotter()
                if physical_footprint_probe is not None:
                    probe_reason = DARWIN_PHYSICAL_FOOTPRINT_PROBE_REASON
                sample = sampler.sample(
                    records,
                    physical_footprint_probe=physical_footprint_probe,
                )
                # Over the limit, the run stops on this sample anyway.
                if _guard_observation(sample)[0] <= limit_bytes:
                    problem = _refused_footprint_problem(
                        sample,
                        refused_since,
                        time.monotonic(),
                        rss_cap_bytes=refused_rss_cap,
                        max_seconds=refused_footprint_seconds,
                    )
                    if problem is not None:
                        raise problem
            except ProbeError as error:
                if isinstance(error, FootprintUnbounded):
                    probe_reason = DARWIN_REFUSED_FOOTPRINT_UNBOUNDED_REASON
                    footprint_unbounded_pids.update(error.pids)
                consecutive_probe_failures += 1
                probe_failure_count += 1
                maximum_consecutive_probe_failures = max(
                    maximum_consecutive_probe_failures,
                    consecutive_probe_failures,
                )
                pending_probe_reason = probe_reason
                print(
                    "memory-watchdog: memory probe failed"
                    f" ({consecutive_probe_failures}/3)"
                    f" reason={probe_reason}: {error}",
                    file=stderr,
                    flush=True,
                )
                returncode = process.poll()
                if returncode is not None:
                    print(
                        "memory-watchdog: command exited while memory"
                        " enforcement was unavailable"
                        f" reason={probe_reason}"
                        f" child_exit={_normalized_exit_code(returncode)}"
                        + fallback_detail(),
                        file=stderr,
                        flush=True,
                    )
                    return finish(
                        WATCHDOG_ERROR_EXIT_CODE,
                        child_exit_code=_normalized_exit_code(returncode),
                        outcome="memory-enforcement-unavailable",
                        reason=probe_reason,
                    )
                if consecutive_probe_failures >= 3:
                    _terminate_tree(
                        process,
                        sampler,
                        snapshotter,
                        grace_period=terminate_grace,
                        poll_interval=poll_interval,
                    )
                    print(
                        "memory-watchdog: terminating after repeated memory"
                        f" probe failures reason={probe_reason}"
                        + fallback_detail(),
                        file=stderr,
                        flush=True,
                    )
                    return finish(
                        WATCHDOG_ERROR_EXIT_CODE,
                        child_exit_code=(
                            None
                            if process.poll() is None
                            else _normalized_exit_code(process.returncode)
                        ),
                        outcome="memory-probe-failed",
                        reason=probe_reason,
                    )
            else:
                probe_sample_count += 1
                if pending_probe_reason is not None:
                    returncode = process.poll()
                    if returncode is not None:
                        print(
                            "memory-watchdog: command exited while memory"
                            " enforcement was unavailable"
                            f" reason={pending_probe_reason}"
                            f" child_exit={_normalized_exit_code(returncode)}"
                            + fallback_detail(),
                            file=stderr,
                            flush=True,
                        )
                        return finish(
                            WATCHDOG_ERROR_EXIT_CODE,
                            child_exit_code=_normalized_exit_code(returncode),
                            outcome="memory-enforcement-unavailable",
                            reason=pending_probe_reason,
                        )
                consecutive_probe_failures = 0
                pending_probe_reason = None
                unknown_size = {
                    member.pid for member in sample.members if member.rss_unknown
                }
                # A refuser of unknown resident size reaches this branch only
                # on a sample already over the limit (under it,
                # _refused_footprint_problem fails the sample). It counts 0,
                # so that sample is a lower bound; it is named, but it is not
                # a process counted by its resident size.
                unread = [
                    (pid, name)
                    for pid, name in sample.footprint_refused
                    if pid in unknown_size
                ]
                if unread:
                    print(
                        "memory-watchdog: physical footprint refused and"
                        " resident size unknown for pid(process)="
                        + ",".join(f"{pid}({name or '?'})" for pid, name in unread)
                        + "; counted as 0, so this sample is a lower bound",
                        file=stderr,
                        flush=True,
                    )
                by_rss = [
                    (pid, name)
                    for pid, name in sample.footprint_refused
                    if pid not in unknown_size
                ]
                if by_rss:
                    footprint_rss_fallback_samples += 1
                    new = [
                        (pid, name)
                        for pid, name in by_rss
                        if pid not in footprint_rss_fallback_pids
                    ]
                    if new:
                        footprint_rss_fallback_pids.update(pid for pid, _ in new)
                        refused = ",".join(
                            f"{pid}({name or '?'})" for pid, name in new
                        )
                        print(
                            "memory-watchdog: physical footprint refused for"
                            f" pid(process)={refused}; counting their resident"
                            " size (each pid named once per run)",
                            file=stderr,
                            flush=True,
                        )
                peak_rss = max(peak_rss, sample.rss_bytes)
                if sample.physical_footprint_bytes is not None:
                    peak_physical_footprint = max(
                        peak_physical_footprint or 0,
                        sample.physical_footprint_bytes,
                    )
                guard_bytes, limit_reason = _guard_observation(sample)
                peak_guard = max(peak_guard, guard_bytes)
                peak_processes = max(peak_processes, len(sample.members))
                if guard_bytes > limit_bytes:
                    physical_detail = (
                        _format_bytes(sample.physical_footprint_bytes)
                        if sample.physical_footprint_bytes is not None
                        else "unavailable"
                    )
                    print(
                        "memory-watchdog: memory limit exceeded"
                        f" reason={limit_reason}"
                        f" observed={_format_bytes(guard_bytes)}"
                        f" limit={_format_bytes(limit_bytes)}"
                        f" rss={_format_bytes(sample.rss_bytes)}"
                        f" physical_footprint={physical_detail}"
                        f" processes={len(sample.members)};"
                        " terminating tree" + fallback_detail(),
                        file=stderr,
                        flush=True,
                    )
                    _terminate_tree(
                        process,
                        sampler,
                        snapshotter,
                        grace_period=terminate_grace,
                        poll_interval=poll_interval,
                    )
                    return finish(
                        MEMORY_LIMIT_EXIT_CODE,
                        child_exit_code=(
                            None
                            if process.poll() is None
                            else _normalized_exit_code(process.returncode)
                        ),
                        outcome="memory-limit-exceeded",
                        reason=limit_reason,
                    )

            returncode = process.poll()
            if returncode is not None:
                if consecutive_probe_failures:
                    assert pending_probe_reason is not None
                    print(
                        "memory-watchdog: command exited while memory"
                        " enforcement was unavailable"
                        f" reason={pending_probe_reason}"
                        f" child_exit={_normalized_exit_code(returncode)}"
                        + fallback_detail(),
                        file=stderr,
                        flush=True,
                    )
                    return finish(
                        WATCHDOG_ERROR_EXIT_CODE,
                        child_exit_code=_normalized_exit_code(returncode),
                        outcome="memory-enforcement-unavailable",
                        reason=pending_probe_reason,
                    )
                normalized = _normalized_exit_code(returncode)
                footprint_detail = (
                    _format_bytes(peak_physical_footprint)
                    if peak_physical_footprint is not None
                    else "unavailable"
                )
                print(
                    "memory-watchdog: command finished"
                    f" exit={normalized} peak_rss={_format_bytes(peak_rss)}"
                    f" peak_physical_footprint={footprint_detail}"
                    f" peak_guard={_format_bytes(peak_guard)}"
                    f" peak_processes={peak_processes}" + fallback_detail(),
                    file=stderr,
                    flush=True,
                )
                return finish(
                    normalized,
                    child_exit_code=normalized,
                    outcome="command-finished",
                    reason=None,
                )
            time.sleep(poll_interval)
    finally:
        for selected_signal, previous in previous_handlers.items():
            signal.signal(selected_signal, previous)
        if process.poll() is None:
            _terminate_tree(
                process,
                sampler,
                snapshotter,
                grace_period=terminate_grace,
                poll_interval=poll_interval,
            )
        if not report_emitted:
            finish(
                WATCHDOG_ERROR_EXIT_CODE,
                child_exit_code=(
                    None
                    if process.poll() is None
                    else _normalized_exit_code(process.returncode)
                ),
                outcome="watchdog-exception",
                reason="watchdog-exception",
            )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "run a command and terminate its process tree when conservative "
            "aggregate memory exceeds a limit"
        )
    )
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument(
        "--limit-gib",
        type=_positive_finite,
        help=f"memory limit in GiB (default: {DEFAULT_LIMIT_GIB:g})",
    )
    limits.add_argument(
        "--limit-mib",
        type=_positive_finite,
        help="memory limit in MiB; useful for focused watchdog tests",
    )
    parser.add_argument(
        "--poll-interval",
        type=_positive_finite,
        default=DEFAULT_POLL_INTERVAL,
        help=f"seconds between probes (default: {DEFAULT_POLL_INTERVAL:g})",
    )
    parser.add_argument(
        "--terminate-grace",
        type=_nonnegative_finite,
        default=DEFAULT_TERMINATE_GRACE,
        help=(
            "seconds between TERM and KILL when stopping a tree "
            f"(default: {DEFAULT_TERMINATE_GRACE:g})"
        ),
    )
    parser.add_argument(
        "--refused-footprint-rss-share",
        type=_share,
        default=DEFAULT_REFUSED_FOOTPRINT_RSS_SHARE,
        help=(
            "largest share of the limit that processes refusing the macOS"
            " footprint query may hold in resident memory before a sample"
            f" fails (default: {DEFAULT_REFUSED_FOOTPRINT_RSS_SHARE:g})"
        ),
    )
    parser.add_argument(
        "--refused-footprint-rss-max-mib",
        type=_nonnegative_finite_mib,
        default=DEFAULT_REFUSED_FOOTPRINT_RSS_MAX_BYTES / MIB,
        help=(
            "ceiling in MiB on the resident memory that processes refusing"
            " the macOS footprint query may hold, whatever the share"
            f" (default: {DEFAULT_REFUSED_FOOTPRINT_RSS_MAX_BYTES / MIB:g})"
        ),
    )
    parser.add_argument(
        "--refused-footprint-seconds",
        type=_nonnegative_finite,
        default=DEFAULT_REFUSED_FOOTPRINT_SECONDS,
        help=(
            "longest time one process may refuse the macOS footprint query"
            " before samples fail"
            f" (default: {DEFAULT_REFUSED_FOOTPRINT_SECONDS:g})"
        ),
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        help=(
            "write one terminal content-addressed execution report on success "
            "or failure"
        ),
    )
    parser.add_argument(
        "--bind-result-json",
        type=Path,
        help=(
            "content-address this command result in --report-json; the guarded "
            "command must create it"
        ),
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="command to run, conventionally preceded by --",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    command = list(arguments.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        parser.error("a command is required after --")
    if arguments.bind_result_json is not None and arguments.report_json is None:
        parser.error("--bind-result-json requires --report-json")
    if (
        arguments.report_json is not None
        and arguments.bind_result_json is not None
        and Path(os.path.abspath(arguments.report_json.expanduser()))
        == Path(os.path.abspath(arguments.bind_result_json.expanduser()))
    ):
        parser.error("--report-json and --bind-result-json must be different files")

    if arguments.limit_mib is not None:
        limit_bytes = int(arguments.limit_mib * MIB)
    else:
        limit_gib = arguments.limit_gib or DEFAULT_LIMIT_GIB
        limit_bytes = int(limit_gib * GIB)
    physical_footprint_probe: PhysicalFootprintProbe | None = None
    if platform.system() == "Darwin":
        try:
            physical_footprint_probe = DarwinPhysicalFootprintProbe()
        except ProbeError as error:
            started_at_utc = _utc_now()
            started_monotonic = time.monotonic()
            print(
                "memory-watchdog: Darwin physical-footprint probe unavailable"
                f" reason={DARWIN_PHYSICAL_FOOTPRINT_PROBE_REASON}: {error}",
                file=sys.stderr,
                flush=True,
            )
            return _emit_final_report(
                report_path=arguments.report_json,
                bound_result_path=arguments.bind_result_json,
                command=command,
                working_directory=str(Path.cwd()),
                started_at_utc=started_at_utc,
                started_monotonic=started_monotonic,
                child_pid=None,
                child_exit_code=None,
                watchdog_exit_code=WATCHDOG_ERROR_EXIT_CODE,
                outcome="memory-probe-initialization-failed",
                reason=DARWIN_PHYSICAL_FOOTPRINT_PROBE_REASON,
                limit_bytes=limit_bytes,
                poll_interval=arguments.poll_interval,
                terminate_grace=arguments.terminate_grace,
                metric=(
                    "max(process-tree-rss,"
                    "darwin-process-tree-physical-footprint)"
                ),
                probe_sample_count=0,
                probe_failure_count=1,
                maximum_consecutive_probe_failures=1,
                peak_rss_bytes=0,
                peak_physical_footprint_bytes=0,
                peak_guard_bytes=0,
                peak_processes=0,
                stderr=sys.stderr,
            )
    return run_guarded(
        command,
        limit_bytes=limit_bytes,
        poll_interval=arguments.poll_interval,
        terminate_grace=arguments.terminate_grace,
        physical_footprint_probe=physical_footprint_probe,
        report_path=arguments.report_json,
        bound_result_path=arguments.bind_result_json,
        refused_footprint_rss_share=arguments.refused_footprint_rss_share,
        refused_footprint_seconds=arguments.refused_footprint_seconds,
        refused_footprint_rss_max_bytes=int(
            arguments.refused_footprint_rss_max_mib * MIB
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
