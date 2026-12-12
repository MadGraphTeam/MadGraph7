# SPDX-License-Identifier: 0BSD
from __future__ import annotations

import contextlib
import ctypes
import errno
import hashlib
import io
import json
import math
import os
import signal
import struct
import subprocess
import sys
import time
import tomllib
import types
from collections.abc import Sequence
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WATCHDOG = ROOT / "tools/ci/memory_watchdog.py"
if WATCHDOG.is_file():
    from tools.ci import memory_watchdog as watchdog
else:  # CI-only tools are intentionally absent from unpacked source distributions.
    watchdog = None  # type: ignore[assignment]

pytestmark = pytest.mark.skipif(
    watchdog is None,
    reason="the CI-only memory watchdog is intentionally absent from the sdist",
)


def test_argument_validation_and_default_limit() -> None:
    parser = watchdog._parser()
    parsed = parser.parse_args(("--", sys.executable, "-c", "pass"))

    assert parsed.limit_gib is None
    assert parsed.limit_mib is None
    assert parsed.report_json is None
    assert parsed.bind_result_json is None
    assert watchdog.DEFAULT_LIMIT_GIB == 30.0
    with pytest.raises(SystemExit) as missing:
        watchdog.main(())
    assert missing.value.code == 2
    with pytest.raises(SystemExit) as invalid:
        watchdog.main(("--limit-gib", "0", "--", "true"))
    assert invalid.value.code == 2
    with pytest.raises(SystemExit) as unreported_binding:
        watchdog.main(("--bind-result-json", "result.json", "--", "true"))
    assert unreported_binding.value.code == 2
    with pytest.raises(SystemExit) as aliased_outputs:
        watchdog.main(
            (
                "--report-json",
                "evidence.json",
                "--bind-result-json",
                "evidence.json",
                "--",
                "true",
            )
        )
    assert aliased_outputs.value.code == 2


def test_final_report_is_content_addressed_and_binds_result(tmp_path: Path) -> None:
    result_path = tmp_path / "campaign.json"
    result_path.write_text('{"complete":true}\n', encoding="ascii")
    report_path = tmp_path / "watchdog.json"

    returncode = watchdog._emit_final_report(
        report_path=report_path,
        bound_result_path=result_path,
        command=("python", "paired.py", "--result-json", str(result_path)),
        working_directory=str(tmp_path),
        started_at_utc="2026-07-31T00:00:00+00:00",
        started_monotonic=time.monotonic() - 1.0,
        child_pid=123,
        child_exit_code=0,
        watchdog_exit_code=0,
        outcome="command-finished",
        reason=None,
        limit_bytes=30 * watchdog.GIB,
        poll_interval=0.25,
        terminate_grace=5.0,
        metric="process-tree-rss",
        probe_sample_count=4,
        probe_failure_count=2,
        maximum_consecutive_probe_failures=1,
        peak_rss_bytes=1024,
        peak_physical_footprint_bytes=None,
        peak_guard_bytes=1024,
        peak_processes=2,
        stderr=io.StringIO(),
    )

    payload = json.loads(report_path.read_text(encoding="ascii"))
    unsigned = dict(payload)
    digest = unsigned.pop("content_sha256")
    assert returncode == 0
    assert digest == watchdog._sha256(unsigned)
    assert payload["passes"] is True
    assert payload["enforcement"]["completed_under_retry_policy"] is True
    assert payload["enforcement"]["probe_failure_count"] == 2
    assert payload["enforcement"]["maximum_consecutive_probe_failures"] == 1
    identity = payload["result_binding"]["identity"]
    assert identity["resolved_path"] == str(result_path.resolve())
    assert identity["sha256"] == hashlib.sha256(result_path.read_bytes()).hexdigest()


def test_requested_report_is_emitted_when_command_cannot_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_path = tmp_path / "watchdog-failure.json"

    def missing(*_args: object, **_kwargs: object) -> object:
        raise FileNotFoundError

    monkeypatch.setattr(watchdog.subprocess, "Popen", missing)
    returncode = watchdog.run_guarded(
        ("missing-command",),
        limit_bytes=watchdog.MIB,
        report_path=report_path,
        stderr=io.StringIO(),
    )

    payload = json.loads(report_path.read_text(encoding="ascii"))
    assert returncode == 127
    assert payload["complete"] is True
    assert payload["passes"] is False
    assert payload["execution"]["outcome"] == "command-not-found"
    assert payload["execution"]["watchdog_exit_code"] == 127


def test_success_without_requested_bound_result_fails_closed(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "watchdog.json"
    missing_result = tmp_path / "missing-campaign.json"

    returncode = watchdog._emit_final_report(
        report_path=report_path,
        bound_result_path=missing_result,
        command=("python", "paired.py"),
        working_directory=str(tmp_path),
        started_at_utc="2026-07-31T00:00:00+00:00",
        started_monotonic=time.monotonic() - 1.0,
        child_pid=123,
        child_exit_code=0,
        watchdog_exit_code=0,
        outcome="command-finished",
        reason=None,
        limit_bytes=30 * watchdog.GIB,
        poll_interval=0.25,
        terminate_grace=5.0,
        metric="process-tree-rss",
        probe_sample_count=4,
        probe_failure_count=0,
        maximum_consecutive_probe_failures=0,
        peak_rss_bytes=1024,
        peak_physical_footprint_bytes=None,
        peak_guard_bytes=1024,
        peak_processes=2,
        stderr=io.StringIO(),
    )

    payload = json.loads(report_path.read_text(encoding="ascii"))
    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert payload["passes"] is False
    assert payload["execution"]["outcome"] == "result-binding-failed"
    assert payload["result_binding"]["identity"] is None
    assert payload["result_binding"]["error"]


def test_linux_proc_parsers_handle_parentheses_and_rss() -> None:
    stat = "412 (worker (phase 2)) S 99 401 401 0 -1 0"
    status = "Name:\tworker\nVmPeak:\t9000 kB\nVmRSS:\t1234 kB\n"

    assert watchdog._parse_proc_stat(stat) == (99, 401)
    assert watchdog._parse_proc_status_rss(status) == 1234 * 1024
    assert watchdog._parse_proc_status_rss("Name:\tworker\n") == 0


def test_ps_parser_and_tree_sampler_include_group_and_escaped_descendants() -> None:
    records = watchdog._parse_ps_output(
        """
        100 1 100 1024
        101 100 100 2048
        102 101 102 4096
        103 1 100 512
        900 1 900 9999
        """
    )
    sampler = watchdog.ProcessTreeSampler(root_pid=100, root_pgid=100)

    footprints = {
        100: 8 * watchdog.MIB,
        101: 7 * watchdog.MIB,
        103: 6 * watchdog.MIB,
    }
    sample = sampler.sample(
        records,
        physical_footprint_probe=lambda pids: {
            pid: footprints[pid] for pid in pids if pid in footprints
        },
    )

    assert tuple(member.pid for member in sample.members) == (100, 101, 102, 103)
    assert sample.rss_bytes == (1024 + 2048 + 4096 + 512) * 1024
    assert sample.physical_footprint_bytes == (
        8 * watchdog.MIB
        + 7 * watchdog.MIB
        + 4096 * 1024  # Conservative RSS fallback for the raced-out PID.
        + 6 * watchdog.MIB
    )
    assert watchdog._guard_observation(sample) == (
        sample.physical_footprint_bytes,
        watchdog.DARWIN_PHYSICAL_FOOTPRINT_LIMIT_REASON,
    )


def test_raced_out_footprint_member_falls_back_to_its_last_rss() -> None:
    records = {
        100: watchdog.ProcessInfo(100, 1, 100, 3 * watchdog.MIB),
        101: watchdog.ProcessInfo(101, 100, 100, 5 * watchdog.MIB),
    }
    sampler = watchdog.ProcessTreeSampler(root_pid=100, root_pgid=100)

    sample = sampler.sample(
        records,
        physical_footprint_probe=lambda _pids: {100: 7 * watchdog.MIB},
    )

    assert sample.rss_bytes == 8 * watchdog.MIB
    assert sample.physical_footprint_bytes == 12 * watchdog.MIB


def test_guard_observation_falls_back_to_rss_without_darwin_metric() -> None:
    sample = watchdog.MemorySample(
        rss_bytes=11 * watchdog.MIB,
        members=(),
    )
    lower_footprint = watchdog.MemorySample(
        rss_bytes=11 * watchdog.MIB,
        members=(),
        physical_footprint_bytes=9 * watchdog.MIB,
    )

    assert watchdog._guard_observation(sample) == (
        11 * watchdog.MIB,
        watchdog.RSS_LIMIT_REASON,
    )
    assert watchdog._guard_observation(lower_footprint) == (
        11 * watchdog.MIB,
        watchdog.RSS_LIMIT_REASON,
    )


def test_footprint_over_rss_terminates_with_stable_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProcess:
        pid = 43210

        def __init__(self) -> None:
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float) -> int:
            del timeout
            self.returncode = self.returncode or -9
            return self.returncode

    process = FakeProcess()
    monkeypatch.setattr(
        watchdog.subprocess,
        "Popen",
        lambda *_args, **_kwargs: process,
    )

    def record_signal(_pgid: int, selected_signal: int) -> None:
        process.returncode = -selected_signal

    monkeypatch.setattr(watchdog.os, "killpg", record_signal)
    monkeypatch.setattr(watchdog.os, "kill", lambda *_args: None)

    def snapshotter() -> dict[int, watchdog.ProcessInfo]:
        return {
            process.pid: watchdog.ProcessInfo(
                process.pid,
                1,
                process.pid,
                8 * watchdog.MIB,
            )
        }

    stderr = io.StringIO()

    returncode = watchdog.run_guarded(
        ("synthetic-child",),
        limit_bytes=16 * watchdog.MIB,
        poll_interval=0.001,
        terminate_grace=0,
        snapshotter=snapshotter,
        physical_footprint_probe=lambda pids: {
            pid: 20 * watchdog.MIB for pid in pids
        },
        stderr=stderr,
    )

    assert returncode == watchdog.MEMORY_LIMIT_EXIT_CODE
    assert (
        f"reason={watchdog.DARWIN_PHYSICAL_FOOTPRINT_LIMIT_REASON}" in stderr.getvalue()
    )
    assert "rss=0.008 GiB" in stderr.getvalue()
    assert "physical_footprint=0.020 GiB" in stderr.getvalue()


def test_short_child_cannot_succeed_during_required_footprint_probe_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FinishedProcess:
        pid = 43211
        returncode = 0

        def poll(self) -> int:
            return self.returncode

        def wait(self, timeout: float) -> int:
            del timeout
            return self.returncode

    process = FinishedProcess()
    monkeypatch.setattr(
        watchdog.subprocess,
        "Popen",
        lambda *_args, **_kwargs: process,
    )

    def snapshotter() -> dict[int, watchdog.ProcessInfo]:
        return {
            process.pid: watchdog.ProcessInfo(
                process.pid,
                1,
                process.pid,
                8 * watchdog.MIB,
            )
        }

    def unavailable_footprint(_pids: object) -> dict[int, int]:
        raise watchdog.ProbeError("synthetic footprint probe failure")

    stderr = io.StringIO()
    returncode = watchdog.run_guarded(
        ("short-child",),
        limit_bytes=16 * watchdog.MIB,
        poll_interval=0.001,
        snapshotter=snapshotter,
        physical_footprint_probe=unavailable_footprint,
        stderr=stderr,
    )

    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert (
        "command exited while memory enforcement was unavailable"
        in stderr.getvalue()
    )
    assert (
        f"reason={watchdog.DARWIN_PHYSICAL_FOOTPRINT_PROBE_REASON}"
        in stderr.getvalue()
    )
    assert "child_exit=0" in stderr.getvalue()


def test_child_exit_before_retry_cannot_be_cleared_by_zombie_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ExitingProcess:
        pid = 43213

        def __init__(self) -> None:
            self.returncode: int | None = None
            self.poll_count = 0

        def poll(self) -> int | None:
            self.poll_count += 1
            return self.returncode

        def wait(self, timeout: float) -> int:
            del timeout
            assert self.returncode is not None
            return self.returncode

    process = ExitingProcess()
    monkeypatch.setattr(
        watchdog.subprocess,
        "Popen",
        lambda *_args, **_kwargs: process,
    )
    snapshot_count = 0

    def snapshotter() -> dict[int, watchdog.ProcessInfo]:
        nonlocal snapshot_count
        snapshot_count += 1
        return {
            process.pid: watchdog.ProcessInfo(
                process.pid,
                1,
                process.pid,
                8 * watchdog.MIB,
            )
        }

    footprint_count = 0

    def footprint(_pids: object) -> dict[int, int]:
        nonlocal footprint_count
        footprint_count += 1
        if footprint_count == 1:
            raise watchdog.ProbeError("synthetic footprint probe failure")
        return {process.pid: 0}

    def exit_during_retry_sleep(_duration: float) -> None:
        process.returncode = 0

    monkeypatch.setattr(watchdog.time, "sleep", exit_during_retry_sleep)
    stderr = io.StringIO()
    returncode = watchdog.run_guarded(
        ("zombie-child",),
        limit_bytes=16 * watchdog.MIB,
        poll_interval=0.001,
        snapshotter=snapshotter,
        physical_footprint_probe=footprint,
        stderr=stderr,
    )

    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert process.poll_count >= 3
    assert snapshot_count == 1
    assert footprint_count == 1
    assert (
        f"reason={watchdog.DARWIN_PHYSICAL_FOOTPRINT_PROBE_REASON}"
        in stderr.getvalue()
    )
    assert "child_exit=0" in stderr.getvalue()


def test_repeated_required_footprint_probe_failure_is_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RunningProcess:
        pid = 43212

        def __init__(self) -> None:
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float) -> int:
            del timeout
            self.returncode = self.returncode or -9
            return self.returncode

    process = RunningProcess()
    monkeypatch.setattr(
        watchdog.subprocess,
        "Popen",
        lambda *_args, **_kwargs: process,
    )

    def record_signal(_pgid: int, selected_signal: int) -> None:
        process.returncode = -selected_signal

    monkeypatch.setattr(watchdog.os, "killpg", record_signal)
    monkeypatch.setattr(watchdog.os, "kill", lambda *_args: None)
    probe_count = 0

    def snapshotter() -> dict[int, watchdog.ProcessInfo]:
        return {
            process.pid: watchdog.ProcessInfo(
                process.pid,
                1,
                process.pid,
                8 * watchdog.MIB,
            )
        }

    def unavailable_footprint(_pids: object) -> dict[int, int]:
        nonlocal probe_count
        probe_count += 1
        raise watchdog.ProbeError("synthetic footprint probe failure")

    stderr = io.StringIO()
    returncode = watchdog.run_guarded(
        ("long-child",),
        limit_bytes=16 * watchdog.MIB,
        poll_interval=0.001,
        terminate_grace=0,
        snapshotter=snapshotter,
        physical_footprint_probe=unavailable_footprint,
        stderr=stderr,
    )

    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert probe_count >= 3
    assert "terminating after repeated memory probe failures" in stderr.getvalue()
    assert (
        f"reason={watchdog.DARWIN_PHYSICAL_FOOTPRINT_PROBE_REASON}"
        in stderr.getvalue()
    )


def test_main_injects_darwin_footprint_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def probe(_pids: object) -> dict[int, int]:
        return {}

    def fake_run_guarded(
        command: tuple[str, ...] | list[str],
        **kwargs: object,
    ) -> int:
        captured["command"] = tuple(command)
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(watchdog.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        watchdog,
        "DarwinPhysicalFootprintProbe",
        lambda: probe,
    )
    monkeypatch.setattr(watchdog, "run_guarded", fake_run_guarded)

    assert watchdog.main(("--limit-mib", "32", "--", "synthetic-child")) == 0
    assert captured["physical_footprint_probe"] is probe


def test_main_fails_closed_when_darwin_probe_construction_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_probe() -> object:
        raise watchdog.ProbeError("synthetic constructor failure")

    monkeypatch.setattr(watchdog.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(watchdog, "DarwinPhysicalFootprintProbe", fail_probe)

    returncode = watchdog.main(
        ("--limit-mib", "32", "--", "synthetic-child")
    )

    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert (
        f"reason={watchdog.DARWIN_PHYSICAL_FOOTPRINT_PROBE_REASON}"
        in capsys.readouterr().err
    )


def test_main_uses_rss_only_on_non_darwin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_run_guarded(
        command: tuple[str, ...] | list[str],
        **kwargs: object,
    ) -> int:
        captured["command"] = tuple(command)
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(watchdog.platform, "system", lambda: "Linux")
    monkeypatch.setattr(watchdog, "run_guarded", fake_run_guarded)

    assert watchdog.main(("--limit-mib", "32", "--", "synthetic-child")) == 0
    assert captured["physical_footprint_probe"] is None
    assert captured["limit_bytes"] == 32 * watchdog.MIB


def test_darwin_libproc_parsers_extract_identity_rss_and_cpu() -> None:
    bsd = bytearray(136)
    struct.pack_into("=I", bsd, 12, 123)
    struct.pack_into("=I", bsd, 16, 45)
    struct.pack_into("=I", bsd, 100, 67)
    task = bytearray(96)
    struct.pack_into("=Q", task, 8, 987_654_321)
    struct.pack_into("=Q", task, 16, 4_000_000_000)
    struct.pack_into("=Q", task, 24, 2_000_000_000)
    rusage = bytearray(96)
    struct.pack_into("=Q", rusage, 72, 1_234_567_890)

    assert watchdog._parse_darwin_bsdinfo(bytes(bsd)) == (123, 45, 67)
    assert watchdog._parse_darwin_taskinfo_rss(bytes(task)) == 987_654_321
    assert watchdog._parse_darwin_taskinfo_cpu_seconds(
        bytes(task),
        timebase_numer=1,
        timebase_denom=2,
    ) == 3.0
    assert watchdog._parse_darwin_rusage_phys_footprint(bytes(rusage)) == 1_234_567_890
    with pytest.raises(ValueError, match="incomplete Darwin proc_bsdinfo"):
        watchdog._parse_darwin_bsdinfo(b"short")
    with pytest.raises(ValueError, match="incomplete Darwin proc_taskinfo"):
        watchdog._parse_darwin_taskinfo_rss(b"short")
    with pytest.raises(ValueError, match="incomplete Darwin proc_taskinfo CPU"):
        watchdog._parse_darwin_taskinfo_cpu_seconds(
            b"short", timebase_numer=1, timebase_denom=1
        )
    with pytest.raises(ValueError, match="invalid Darwin Mach timebase"):
        watchdog._parse_darwin_taskinfo_cpu_seconds(
            bytes(task), timebase_numer=1, timebase_denom=0
        )
    with pytest.raises(ValueError, match="incomplete Darwin rusage_info_v0"):
        watchdog._parse_darwin_rusage_phys_footprint(b"short")


def test_darwin_mach_timebase_is_validated() -> None:
    class FakeMachTimebaseInfo:
        argtypes: object = None
        restype: object = None

        def __init__(self, *, result: int = 0, numer: int = 125, denom: int = 3):
            self.result = result
            self.numer = numer
            self.denom = denom

        def __call__(self, pointer: object) -> int:
            info = ctypes.cast(
                pointer,
                ctypes.POINTER(watchdog._MachTimebaseInfo),
            ).contents
            info.numer = self.numer
            info.denom = self.denom
            return self.result

    class FakeLibrary:
        def __init__(self, function: FakeMachTimebaseInfo) -> None:
            self.mach_timebase_info = function

    assert watchdog._darwin_mach_timebase(
        FakeLibrary(FakeMachTimebaseInfo())
    ) == (125, 3)
    with pytest.raises(watchdog.ProbeError, match="mach_timebase_info failed"):
        watchdog._darwin_mach_timebase(
            FakeLibrary(FakeMachTimebaseInfo(result=5))
        )
    with pytest.raises(watchdog.ProbeError, match="mach_timebase_info failed"):
        watchdog._darwin_mach_timebase(
            FakeLibrary(FakeMachTimebaseInfo(denom=0))
        )


def test_fake_darwin_libproc_handles_success_race_and_unexpected_error() -> None:
    class FakeProcPidRusage:
        argtypes: object = None
        restype: object = None

        def __call__(
            self,
            pid: int,
            _flavor: int,
            buffer: object,
        ) -> int:
            if pid == 1:
                payload = struct.pack("=Q", 987_654_321)
                ctypes.memmove(
                    ctypes.addressof(buffer) + 72,
                    payload,
                    len(payload),
                )
                return 0
            ctypes.set_errno(errno.ESRCH if pid == 2 else errno.EACCES)
            return -1

    class FakeLibrary:
        proc_pid_rusage = FakeProcPidRusage()

    probe = watchdog.DarwinPhysicalFootprintProbe(
        FakeLibrary(),
        pid_exists=lambda _pid: True,
    )

    assert probe((1, 2)) == {1: 987_654_321}
    # A living process that refuses is reported with the footprints read.
    with pytest.raises(watchdog.FootprintAccessDenied, match="Permission denied") as (
        denied
    ):
        probe((1, 2, 3))
    assert denied.value.footprints == {1: 987_654_321}
    assert denied.value.refused == {3: errno.EACCES}
    assert denied.value.names == {}


def test_darwin_footprint_probe_raises_on_unexpected_errno() -> None:
    library = _FakeLibproc({1: 5}, refused={2}, errors={3: errno.EIO})
    probe = watchdog.DarwinPhysicalFootprintProbe(
        library, pid_exists=lambda _pid: True
    )

    with pytest.raises(watchdog.ProbeError, match="Input/output error") as error:
        probe((1, 2, 3))
    assert not isinstance(error.value, watchdog.FootprintAccessDenied)


def test_darwin_footprint_probe_retries_transient_permission_race() -> None:
    class FakeProcPidRusage:
        argtypes: object = None
        restype: object = None

        def __init__(self) -> None:
            self.calls = 0

        def __call__(
            self,
            _pid: int,
            _flavor: int,
            buffer: object,
        ) -> int:
            self.calls += 1
            if self.calls == 1:
                ctypes.set_errno(errno.EPERM)
                return -1
            payload = struct.pack("=Q", 123_456_789)
            ctypes.memmove(
                ctypes.addressof(buffer) + 72,
                payload,
                len(payload),
            )
            return 0

    class FakeLibrary:
        proc_pid_rusage = FakeProcPidRusage()

    library = FakeLibrary()
    probe = watchdog.DarwinPhysicalFootprintProbe(library)

    assert probe((7,)) == {7: 123_456_789}
    assert library.proc_pid_rusage.calls == 2


def test_darwin_footprint_probe_accepts_exit_after_permission_race() -> None:
    class FakeProcPidRusage:
        argtypes: object = None
        restype: object = None

        def __init__(self) -> None:
            self.calls = 0

        def __call__(
            self,
            _pid: int,
            _flavor: int,
            _buffer: object,
        ) -> int:
            self.calls += 1
            ctypes.set_errno(errno.EPERM if self.calls == 1 else errno.ESRCH)
            return -1

    class FakeLibrary:
        proc_pid_rusage = FakeProcPidRusage()

    library = FakeLibrary()
    probe = watchdog.DarwinPhysicalFootprintProbe(library)

    assert probe((7,)) == {}
    assert library.proc_pid_rusage.calls == 2


def test_darwin_footprint_probe_omits_exited_pid_after_permission_retries() -> None:
    class FakeProcPidRusage:
        argtypes: object = None
        restype: object = None

        def __init__(self) -> None:
            self.calls = 0

        def __call__(
            self,
            _pid: int,
            _flavor: int,
            _buffer: object,
        ) -> int:
            self.calls += 1
            ctypes.set_errno(errno.EPERM)
            return -1

    class FakeLibrary:
        proc_pid_rusage = FakeProcPidRusage()

    library = FakeLibrary()
    probe = watchdog.DarwinPhysicalFootprintProbe(
        library,
        pid_exists=lambda pid: pid != 7,
    )

    assert probe((7,)) == {}
    assert library.proc_pid_rusage.calls == 3


class _FakeProcPidRusage:
    argtypes: object = None
    restype: object = None

    def __init__(
        self,
        footprints: dict[int, int],
        refused: set[int],
        errors: dict[int, int],
    ) -> None:
        self.footprints = footprints
        self.refused = refused
        self.errors = errors
        self.calls: list[int] = []

    def __call__(self, pid: int, _flavor: int, buffer: object) -> int:
        self.calls.append(pid)
        if pid in self.footprints:
            payload = struct.pack("=Q", self.footprints[pid])
            ctypes.memmove(ctypes.addressof(buffer) + 72, payload, len(payload))
            return 0
        if pid in self.refused:
            ctypes.set_errno(errno.EPERM)
        else:
            ctypes.set_errno(self.errors.get(pid, errno.ESRCH))
        return -1


class _FakeProcName:
    """``proc_name`` or ``proc_pidpath``: the text for a pid in ``names``,
    0 for a pid in ``empty`` and an exception otherwise."""

    argtypes: object = None
    restype: object = None

    def __init__(self, names: dict[int, str], empty: set[int] | None = None) -> None:
        self.names = names
        self.empty = empty or set()
        self.sizes: list[int] = []

    def __call__(self, pid: int, buffer: object, size: int) -> int:
        self.sizes.append(size)
        if pid in self.empty:
            return 0
        if pid not in self.names:
            raise OSError("synthetic libproc failure")
        name = self.names[pid].encode()
        ctypes.memmove(ctypes.addressof(buffer), name, len(name))
        return len(name)


class _FakeLibproc:
    """``proc_pid_rusage``: a footprint for ``footprints``, EPERM for
    ``refused``, the given errno for ``errors`` and ESRCH otherwise;
    ``proc_name`` raises for a pid missing from ``names``. ``proc_pidpath``
    exists only when ``paths`` is given."""

    def __init__(
        self,
        footprints: dict[int, int],
        *,
        refused: set[int] | None = None,
        errors: dict[int, int] | None = None,
        names: dict[int, str] | None = None,
        paths: _FakeProcName | None = None,
    ) -> None:
        self.proc_pid_rusage = _FakeProcPidRusage(
            footprints, refused or set(), errors or {}
        )
        self.proc_name = _FakeProcName(names or {})
        if paths is not None:
            self.proc_pidpath = paths


def test_refused_living_helper_is_counted_by_its_rss() -> None:
    records = {
        100: watchdog.ProcessInfo(100, 1, 100, 3 * watchdog.MIB),
        101: watchdog.ProcessInfo(101, 100, 100, 5 * watchdog.MIB),
        102: watchdog.ProcessInfo(102, 100, 100, 2 * watchdog.MIB),
    }
    probe = watchdog.DarwinPhysicalFootprintProbe(
        _FakeLibproc({100: 7 * watchdog.MIB}, refused={101, 102}, names={101: "ps"}),
        pid_exists=lambda _pid: True,
    )

    sample = watchdog.ProcessTreeSampler(100, 100).sample(
        records, physical_footprint_probe=probe
    )

    assert sample.physical_footprint_bytes == (7 + 5 + 2) * watchdog.MIB
    # The name is best effort: a failing proc_name only loses the name.
    assert sample.footprint_refused == ((101, "ps"), (102, None))


def test_refused_helper_is_named_by_its_path_then_its_name() -> None:
    records = {
        100: watchdog.ProcessInfo(100, 1, 100, 3 * watchdog.MIB),
        101: watchdog.ProcessInfo(101, 100, 100, watchdog.MIB),
        102: watchdog.ProcessInfo(102, 100, 100, watchdog.MIB),
        103: watchdog.ProcessInfo(103, 100, 100, watchdog.MIB),
        104: watchdog.ProcessInfo(104, 100, 100, watchdog.MIB),
    }
    # 101: path; 102: no path (0), name; 103: path lookup raises, name;
    # 104: neither.
    paths = _FakeProcName({101: "/bin/ps"}, empty={102})
    library = _FakeLibproc(
        {100: watchdog.MIB},
        refused={101, 102, 103, 104},
        names={101: "ps", 102: "helper", 103: "other"},
        paths=paths,
    )
    probe = watchdog.DarwinPhysicalFootprintProbe(
        library, pid_exists=lambda _pid: True
    )

    sample = watchdog.ProcessTreeSampler(100, 100).sample(
        records, physical_footprint_probe=probe
    )

    assert sample.footprint_refused == (
        (101, "/bin/ps"),
        (102, "helper"),
        (103, "other"),
        (104, None),
    )
    # libproc refuses a path buffer outside [MAXPATHLEN, 4096].
    assert set(paths.sizes) == {4096}
    assert library.proc_name.sizes == [256, 256, 256]


def test_refused_living_root_fails_closed() -> None:
    records = {
        100: watchdog.ProcessInfo(100, 1, 100, 3 * watchdog.MIB),
        101: watchdog.ProcessInfo(101, 100, 100, 5 * watchdog.MIB),
    }
    probe = watchdog.DarwinPhysicalFootprintProbe(
        _FakeLibproc({101: watchdog.MIB}, refused={100}),
        pid_exists=lambda _pid: True,
    )

    with pytest.raises(watchdog.ProbeError, match="guarded command") as error:
        watchdog.ProcessTreeSampler(100, 100).sample(
            records, physical_footprint_probe=probe
        )
    assert not isinstance(error.value, watchdog.FootprintAccessDenied)


class _FakeChild:
    """A guarded command; it exits when a test sets ``returncode`` or when
    it is signalled."""

    pid = 43300

    def __init__(self, exit_code: int | None = None) -> None:
        self.returncode: int | None = exit_code
        self.signals: list[int] = []

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float) -> int:
        del timeout
        self.returncode = self.returncode or -9
        return self.returncode


def _install_child(monkeypatch: pytest.MonkeyPatch, child: _FakeChild) -> None:
    monkeypatch.setattr(watchdog.subprocess, "Popen", lambda *_a, **_k: child)

    def record_signal(_pgid: int, selected_signal: int) -> None:
        child.signals.append(selected_signal)
        child.returncode = -selected_signal

    monkeypatch.setattr(watchdog.os, "killpg", record_signal)
    monkeypatch.setattr(watchdog.os, "kill", lambda *_args: None)


def _tree_with_helper(
    child: _FakeChild, helper_rss: int
) -> dict[int, watchdog.ProcessInfo]:
    return {
        child.pid: watchdog.ProcessInfo(child.pid, 1, child.pid, watchdog.MIB),
        child.pid + 1: watchdog.ProcessInfo(
            child.pid + 1, child.pid, child.pid, helper_rss
        ),
    }


def test_refused_root_still_ends_the_run_after_three_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = _FakeChild()
    _install_child(monkeypatch, child)
    probe = watchdog.DarwinPhysicalFootprintProbe(
        _FakeLibproc({}, refused={child.pid, child.pid + 1}),
        pid_exists=lambda _pid: True,
    )
    stderr = io.StringIO()

    returncode = watchdog.run_guarded(
        ("sudo-child",),
        limit_bytes=16 * watchdog.MIB,
        poll_interval=0.001,
        terminate_grace=0,
        snapshotter=lambda: _tree_with_helper(child, watchdog.MIB),
        physical_footprint_probe=probe,
        stderr=stderr,
    )

    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert child.signals
    assert "memory probe failed (3/3)" in stderr.getvalue()
    assert f"proc_pid_rusage({child.pid}) failed" in stderr.getvalue()
    assert "terminating after repeated memory probe failures" in stderr.getvalue()


def test_refused_helper_in_every_sample_keeps_the_command_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = _FakeChild()
    _install_child(monkeypatch, child)
    snapshots = 0

    def snapshotter() -> dict[int, watchdog.ProcessInfo]:
        nonlocal snapshots
        snapshots += 1
        if snapshots == 6:
            child.returncode = 3
        return _tree_with_helper(child, 2 * watchdog.MIB)

    probe = watchdog.DarwinPhysicalFootprintProbe(
        _FakeLibproc({child.pid: watchdog.MIB}, refused={child.pid + 1}),
        pid_exists=lambda _pid: True,
    )
    stderr = io.StringIO()

    returncode = watchdog.run_guarded(
        ("generation",),
        limit_bytes=16 * watchdog.MIB,
        poll_interval=0.001,
        terminate_grace=0,
        snapshotter=snapshotter,
        physical_footprint_probe=probe,
        stderr=stderr,
    )

    text = stderr.getvalue()
    assert returncode == 3
    assert not child.signals
    assert "memory probe failed" not in text
    assert text.count("physical footprint refused") == 1
    assert f"pid(process)={child.pid + 1}(?)" in text
    assert "command finished exit=3" in text
    assert "footprint_rss_fallback_samples=6" in text


def test_exit_after_a_sample_with_a_refused_helper_keeps_the_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = _FakeChild(exit_code=7)
    _install_child(monkeypatch, child)
    probe = watchdog.DarwinPhysicalFootprintProbe(
        _FakeLibproc({child.pid: watchdog.MIB}, refused={child.pid + 1}),
        pid_exists=lambda _pid: True,
    )
    stderr = io.StringIO()

    returncode = watchdog.run_guarded(
        ("short-generation",),
        limit_bytes=16 * watchdog.MIB,
        poll_interval=0.001,
        snapshotter=lambda: _tree_with_helper(child, watchdog.MIB),
        physical_footprint_probe=probe,
        stderr=stderr,
    )

    assert returncode == 7
    assert "enforcement was unavailable" not in stderr.getvalue()


def test_limit_acts_on_the_rss_of_a_refused_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = _FakeChild()
    _install_child(monkeypatch, child)
    probe = watchdog.DarwinPhysicalFootprintProbe(
        _FakeLibproc({child.pid: 2 * watchdog.MIB}, refused={child.pid + 1}),
        pid_exists=lambda _pid: True,
    )
    stderr = io.StringIO()

    returncode = watchdog.run_guarded(
        ("growing-helper",),
        limit_bytes=16 * watchdog.MIB,
        poll_interval=0.001,
        terminate_grace=0,
        snapshotter=lambda: _tree_with_helper(child, 20 * watchdog.MIB),
        physical_footprint_probe=probe,
        stderr=stderr,
    )

    assert returncode == watchdog.MEMORY_LIMIT_EXIT_CODE
    assert child.signals
    # 2 MiB read for the command + 20 MiB resident for the helper.
    assert "physical_footprint=0.021 GiB" in stderr.getvalue()


def _fallback_run(
    monkeypatch: pytest.MonkeyPatch,
    snapshotter: object,
    library: _FakeLibproc,
    child: _FakeChild,
    **kwargs: object,
) -> tuple[int, str]:
    _install_child(monkeypatch, child)
    probe = watchdog.DarwinPhysicalFootprintProbe(
        library, pid_exists=lambda _pid: True
    )
    stderr = io.StringIO()
    returncode = watchdog.run_guarded(
        ("generation",),
        limit_bytes=16 * watchdog.MIB,
        poll_interval=0.001,
        terminate_grace=0,
        snapshotter=snapshotter,  # type: ignore[arg-type]
        physical_footprint_probe=probe,
        stderr=stderr,
        **kwargs,  # type: ignore[arg-type]
    )
    return returncode, stderr.getvalue()


def _exiting_snapshotter(
    child: _FakeChild, helper_rss: int, exit_after: int = 10
) -> object:
    snapshots = 0

    def snapshotter() -> dict[int, watchdog.ProcessInfo]:
        nonlocal snapshots
        snapshots += 1
        if snapshots == exit_after:
            child.returncode = 0
        return _tree_with_helper(child, helper_rss)

    return snapshotter


def test_large_refused_helper_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 6 MiB resident is more than a quarter of the 16 MiB limit, though the
    # tree (1 + 6 MiB) is under the limit: the footprint cannot be bounded.
    child = _FakeChild()
    report = tmp_path / "report.json"
    returncode, text = _fallback_run(
        monkeypatch,
        _exiting_snapshotter(child, 6 * watchdog.MIB),
        _FakeLibproc({child.pid: watchdog.MIB}, refused={child.pid + 1}),
        child,
        report_path=report,
    )
    payload = json.loads(report.read_text(encoding="ascii"))
    assert payload["execution"]["reason"] == (
        watchdog.DARWIN_REFUSED_FOOTPRINT_UNBOUNDED_REASON
    )
    assert payload["enforcement"]["footprint_unbounded_pids"] == [child.pid + 1]

    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert child.signals
    assert "memory probe failed (3/3)" in text
    assert f"pid(process)={child.pid + 1}(?) hold 0.006 GiB resident" in text
    assert "terminating after repeated memory probe failures" in text


def test_refused_rss_share_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    child = _FakeChild()
    returncode, text = _fallback_run(
        monkeypatch,
        _exiting_snapshotter(child, 6 * watchdog.MIB),
        _FakeLibproc({child.pid: watchdog.MIB}, refused={child.pid + 1}),
        child,
        refused_footprint_rss_share=0.5,
    )

    assert returncode == 0
    assert "memory probe failed" not in text
    assert "footprint_rss_fallback_samples=10" in text


def test_long_refusing_helper_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    child = _FakeChild()
    returncode, text = _fallback_run(
        monkeypatch,
        _exiting_snapshotter(child, watchdog.MIB),
        _FakeLibproc({child.pid: watchdog.MIB}, refused={child.pid + 1}),
        child,
        refused_footprint_seconds=0,
    )

    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert child.signals
    assert f"refused for more than 0 s by pid(process)={child.pid + 1}(?)" in text
    # The first sample still counted the helper by its resident size.
    assert "footprint_rss_fallback_samples=1" in text


def test_brief_refusals_of_new_pids_each_pass_and_are_each_named_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A new short-lived helper (another pid) every two samples, as the
    # resource reporter's ``ps`` does; each pid is named once.
    child = _FakeChild()
    snapshots = 0

    def snapshotter() -> dict[int, watchdog.ProcessInfo]:
        nonlocal snapshots
        snapshots += 1
        if snapshots == 4:
            child.returncode = 0
        helper = child.pid + 1 + (snapshots - 1) // 2
        return {
            child.pid: watchdog.ProcessInfo(child.pid, 1, child.pid, watchdog.MIB),
            helper: watchdog.ProcessInfo(helper, child.pid, child.pid, watchdog.MIB),
        }

    library = _FakeLibproc(
        {child.pid: watchdog.MIB},
        refused={child.pid + 1, child.pid + 2},
        names={child.pid + 1: "ps", child.pid + 2: "ps"},
    )
    returncode, text = _fallback_run(
        monkeypatch, snapshotter, library, child, refused_footprint_seconds=0.5
    )

    assert returncode == 0
    assert "memory probe failed" not in text
    assert text.count("physical footprint refused") == 2
    assert f"pid(process)={child.pid + 1}(ps);" in text
    assert f"pid(process)={child.pid + 2}(ps);" in text
    assert "footprint_rss_fallback_samples=4" in text


def test_refused_pid_is_named_once_and_queried_once_per_later_sample() -> None:
    paths = _FakeProcName({101: "/bin/ps"})
    library = _FakeLibproc({100: watchdog.MIB}, refused={101}, paths=paths)
    probe = watchdog.DarwinPhysicalFootprintProbe(
        library, pid_exists=lambda _pid: True
    )

    for _ in range(3):
        with pytest.raises(watchdog.FootprintAccessDenied) as denied:
            probe((100, 101))
        assert denied.value.names == {101: "/bin/ps"}
    assert len(paths.sizes) == 1
    # Three tries on the first refusal, one on each later sample.
    assert library.proc_pid_rusage.calls.count(101) == 3 + 1 + 1

    # Once readable, the pid leaves the cache: a later refusal (a reused pid)
    # is retried and named again.
    library.proc_pid_rusage.footprints[101] = watchdog.MIB
    assert probe((100, 101)) == {100: watchdog.MIB, 101: watchdog.MIB}
    del library.proc_pid_rusage.footprints[101]
    with pytest.raises(watchdog.FootprintAccessDenied):
        probe((100, 101))
    assert len(paths.sizes) == 2
    assert library.proc_pid_rusage.calls.count(101) == 5 + 1 + 3


def test_report_and_exits_carry_the_rss_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Command finished: the JSON report carries the counter and the pids.
    child = _FakeChild()
    report = tmp_path / "finished.json"
    returncode, text = _fallback_run(
        monkeypatch,
        _exiting_snapshotter(child, watchdog.MIB, exit_after=3),
        _FakeLibproc({child.pid: watchdog.MIB}, refused={child.pid + 1}),
        child,
        report_path=report,
    )
    enforcement = json.loads(report.read_text(encoding="ascii"))["enforcement"]
    assert returncode == 0
    assert enforcement["footprint_rss_fallback_samples"] == 3
    assert enforcement["footprint_rss_fallback_pids"] == [child.pid + 1]

    # Memory limit: the command grows over the limit on the second sample.
    child = _FakeChild()
    snapshots = 0

    def growing() -> dict[int, watchdog.ProcessInfo]:
        nonlocal snapshots
        snapshots += 1
        records = _tree_with_helper(child, watchdog.MIB)
        if snapshots >= 2:
            records[child.pid] = watchdog.ProcessInfo(
                child.pid, 1, child.pid, 20 * watchdog.MIB
            )
        return records

    report = tmp_path / "limit.json"
    returncode, text = _fallback_run(
        monkeypatch,
        growing,
        _FakeLibproc({}, refused={child.pid + 1}),
        child,
        report_path=report,
    )
    enforcement = json.loads(report.read_text(encoding="ascii"))["enforcement"]
    assert returncode == watchdog.MEMORY_LIMIT_EXIT_CODE
    # Both samples, the one over the limit too, counted the helper's RSS.
    assert "terminating tree footprint_rss_fallback_samples=2" in text
    assert enforcement["footprint_rss_fallback_samples"] == 2
    assert enforcement["footprint_rss_fallback_pids"] == [child.pid + 1]

    # Probe failures: the command's own footprint is refused from the second
    # sample on.
    child = _FakeChild()
    library = _FakeLibproc({child.pid: watchdog.MIB}, refused={child.pid + 1})
    snapshots = 0

    def refusing_root() -> dict[int, watchdog.ProcessInfo]:
        nonlocal snapshots
        snapshots += 1
        if snapshots == 2:
            del library.proc_pid_rusage.footprints[child.pid]
            library.proc_pid_rusage.refused.add(child.pid)
        return _tree_with_helper(child, watchdog.MIB)

    report = tmp_path / "probe.json"
    returncode, text = _fallback_run(
        monkeypatch, refusing_root, library, child, report_path=report
    )
    enforcement = json.loads(report.read_text(encoding="ascii"))["enforcement"]
    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert (
        "terminating after repeated memory probe failures reason="
        f"{watchdog.DARWIN_PHYSICAL_FOOTPRINT_PROBE_REASON}"
        " footprint_rss_fallback_samples=1"
    ) in text
    assert enforcement["footprint_rss_fallback_samples"] == 1
    assert enforcement["footprint_rss_fallback_pids"] == [child.pid + 1]


def test_refused_footprint_options_reach_run_guarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_run_guarded(command: object, **kwargs: object) -> int:
        del command
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(watchdog.platform, "system", lambda: "Linux")
    monkeypatch.setattr(watchdog, "run_guarded", fake_run_guarded)

    assert watchdog.main(("--", "synthetic-child")) == 0
    assert captured["refused_footprint_rss_share"] == 0.25
    assert captured["refused_footprint_seconds"] == 30.0
    assert captured["refused_footprint_rss_max_bytes"] == 512 * watchdog.MIB
    assert (
        watchdog.main(
            (
                "--refused-footprint-rss-share",
                "0.5",
                "--refused-footprint-seconds",
                "0",
                "--refused-footprint-rss-max-mib",
                "64",
                "--",
                "synthetic-child",
            )
        )
        == 0
    )
    assert captured["refused_footprint_rss_share"] == 0.5
    assert captured["refused_footprint_seconds"] == 0.0
    assert captured["refused_footprint_rss_max_bytes"] == 64 * watchdog.MIB
    for bad in (
        ("--refused-footprint-rss-share", "1.5"),
        ("--refused-footprint-seconds", "-1"),
        ("--refused-footprint-rss-max-mib", "-1"),
        ("--refused-footprint-seconds", "nan"),
        # Finite, but its byte count is not.
        ("--refused-footprint-rss-max-mib", "1e303"),
    ):
        with pytest.raises(SystemExit) as invalid:
            watchdog.main((*bad, "--", "true"))
        assert invalid.value.code == 2


class _FakeSnapshotLibproc:
    """``proc_listallpids`` and ``proc_pidinfo`` for ``_darwin_libproc_snapshot``.

    ``processes`` maps pid to ``(ppid, pgid, rss)``; a pid in ``other_user``
    refuses PROC_PIDTBSDINFO and PROC_PIDTASKINFO but answers
    PROC_PIDT_SHORTBSDINFO, as XNU does for another effective user's process.
    """

    class _Function:
        argtypes: object = None
        restype: object = None

        def __init__(self, function: object) -> None:
            self.function = function

        def __call__(self, *args: object) -> int:
            return self.function(*args)  # type: ignore[operator]

    def __init__(
        self, processes: dict[int, tuple[int, int, int]], other_user: set[int]
    ) -> None:
        self.processes = processes
        self.other_user = other_user
        self.proc_listallpids = self._Function(self._listallpids)
        self.proc_pidinfo = self._Function(self._pidinfo)

    def _listallpids(self, buffer: object, _size: int) -> int:
        if buffer is not None:
            for index, pid in enumerate(sorted(self.processes)):
                buffer[index] = pid  # type: ignore[index]
        return len(self.processes)

    def _pidinfo(
        self, pid: int, flavor: int, _arg: int, buffer: object, _size: int
    ) -> int:
        ppid, pgid, rss = self.processes[pid]
        if flavor == 13:  # PROC_PIDT_SHORTBSDINFO
            data = bytearray(64)
            struct.pack_into("=III", data, 0, pid, ppid, pgid)
        elif pid in self.other_user:
            return 0
        elif flavor == 3:  # PROC_PIDTBSDINFO
            data = bytearray(136)
            struct.pack_into("=I", data, 12, pid)
            struct.pack_into("=I", data, 16, ppid)
            struct.pack_into("=I", data, 100, pgid)
        else:  # PROC_PIDTASKINFO
            data = bytearray(96)
            struct.pack_into("=Q", data, 8, rss)
        ctypes.memmove(buffer, bytes(data), len(data))
        return len(data)


def test_libproc_snapshot_keeps_another_users_process_in_the_tree() -> None:
    # 101 runs as another user in its own group; 102 is its child.
    library = _FakeSnapshotLibproc(
        {
            1: (0, 1, watchdog.MIB),
            100: (1, 100, 3 * watchdog.MIB),
            101: (100, 101, 9 * watchdog.MIB),
            102: (101, 101, 5 * watchdog.MIB),
        },
        other_user={1, 101},
    )

    # By default (the performance-report supervisor) such a process is left
    # out, as before.
    assert set(watchdog._darwin_libproc_snapshot(library)) == {100, 102}

    records = watchdog._darwin_libproc_snapshot(library, keep_unreadable=True)

    assert records[101] == watchdog.ProcessInfo(101, 100, 101, 0, rss_unknown=True)
    assert records[102].rss_bytes == 5 * watchdog.MIB
    assert records[1].rss_unknown

    # Its footprint refused too, its size is unbounded: the sample fails.
    probe = watchdog.DarwinPhysicalFootprintProbe(
        _FakeLibproc({100: watchdog.MIB, 102: 5 * watchdog.MIB}, refused={101}),
        pid_exists=lambda _pid: True,
    )
    sample = watchdog.ProcessTreeSampler(100, 100).sample(
        records, physical_footprint_probe=probe
    )
    # A lower bound: 101 counts 0 ...
    assert sample.physical_footprint_bytes == 6 * watchdog.MIB
    assert sample.footprint_refused == ((101, None),)
    # ... which may not stand in under the limit.
    problem = watchdog._refused_footprint_problem(
        sample, {}, 0.0, rss_cap_bytes=watchdog.GIB, max_seconds=30.0
    )
    assert isinstance(problem, watchdog.FootprintUnbounded)
    assert "pid 101 in the guarded tree" in str(problem)
    assert problem.pids == (101,)
    # Termination samples without a probe: both stay members to be signalled.
    members = watchdog.ProcessTreeSampler(100, 100).sample(records).members
    assert [member.pid for member in members] == [100, 101, 102]

    # A readable footprint bounds it, and its child stays a member.
    probe = watchdog.DarwinPhysicalFootprintProbe(
        _FakeLibproc(
            {100: watchdog.MIB, 101: 2 * watchdog.MIB, 102: 5 * watchdog.MIB}
        ),
        pid_exists=lambda _pid: True,
    )
    sample = watchdog.ProcessTreeSampler(100, 100).sample(
        records, physical_footprint_probe=probe
    )
    assert [member.pid for member in sample.members] == [100, 101, 102]
    assert sample.physical_footprint_bytes == 8 * watchdog.MIB


def _clocked_run(
    monkeypatch: pytest.MonkeyPatch,
    steps: Sequence[tuple[int | None, bool]],
    **kwargs: object,
) -> tuple[int, str, _FakeChild]:
    """Run with a fake clock that moves 10 s per sample.

    ``steps`` gives, per sample, the helper's pid (None: no helper) and
    whether it refuses the footprint query; the command exits at the last.
    """

    child = _FakeChild()
    clock = [0.0]
    monkeypatch.setattr(
        watchdog,
        "time",
        types.SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _s: None),
    )
    library = _FakeLibproc({child.pid: watchdog.MIB})
    rusage = library.proc_pid_rusage
    index = 0

    def snapshotter() -> dict[int, watchdog.ProcessInfo]:
        nonlocal index
        clock[0] += 10.0
        helper, refuses = steps[min(index, len(steps) - 1)]
        index += 1
        if index == len(steps):
            child.returncode = 0
        records = {
            child.pid: watchdog.ProcessInfo(child.pid, 1, child.pid, watchdog.MIB)
        }
        if helper is not None:
            records[helper] = watchdog.ProcessInfo(
                helper, child.pid, child.pid, watchdog.MIB
            )
            if refuses:
                rusage.footprints.pop(helper, None)
                rusage.refused.add(helper)
            else:
                rusage.refused.discard(helper)
                rusage.footprints[helper] = watchdog.MIB
        return records

    returncode, text = _fallback_run(monkeypatch, snapshotter, library, child, **kwargs)
    return returncode, text, child


@pytest.mark.parametrize(
    "steps",
    (
        # New short-lived helpers, 20 s each, 60 s in all, under a 25 s cap.
        ((43301, True), (43301, True), (43302, True), (43302, True),
         (43303, True), (43303, True)),
        # One helper refuses, leaves the tree, and refuses again.
        ((43301, True), (43301, True), (None, False), (43301, True),
         (43301, True)),
        # One helper refuses, is readable for two samples, and refuses again.
        ((43301, True), (43301, True), (43301, False), (43301, False),
         (43301, True), (43301, True)),
    ),
)
def test_time_cap_counts_each_pid_streak_on_its_own(
    monkeypatch: pytest.MonkeyPatch, steps: tuple[tuple[int | None, bool], ...]
) -> None:
    returncode, text, _child = _clocked_run(
        monkeypatch, steps, refused_footprint_seconds=25
    )

    assert returncode == 0
    assert "memory probe failed" not in text


def test_time_cap_stops_one_pid_refusing_past_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = tmp_path / "report.json"
    returncode, text, _child = _clocked_run(
        monkeypatch,
        ((43301, True),) * 7,
        refused_footprint_seconds=25,
        report_path=report,
    )

    payload = json.loads(report.read_text(encoding="ascii"))
    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert "refused for more than 25 s by pid(process)=43301(?)" in text
    assert payload["execution"]["reason"] == (
        watchdog.DARWIN_REFUSED_FOOTPRINT_UNBOUNDED_REASON
    )
    assert payload["enforcement"]["footprint_unbounded_pids"] == [43301]
    assert payload["enforcement"]["footprint_rss_fallback_pids"] == [43301]


def test_refusing_processes_are_bounded_by_their_summed_rss(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Two helpers of 3 MiB: each is under the 4 MiB cap (a quarter of
    # 16 MiB), together they are over it.
    child = _FakeChild()
    snapshots = 0

    def snapshotter() -> dict[int, watchdog.ProcessInfo]:
        nonlocal snapshots
        snapshots += 1
        if snapshots == 10:
            child.returncode = 0
        records = _tree_with_helper(child, 3 * watchdog.MIB)
        records[child.pid + 2] = watchdog.ProcessInfo(
            child.pid + 2, child.pid, child.pid, 3 * watchdog.MIB
        )
        return records

    report = tmp_path / "report.json"
    returncode, text = _fallback_run(
        monkeypatch,
        snapshotter,
        _FakeLibproc(
            {child.pid: watchdog.MIB}, refused={child.pid + 1, child.pid + 2}
        ),
        child,
        report_path=report,
    )

    payload = json.loads(report.read_text(encoding="ascii"))
    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert "memory probe failed (3/3)" in text
    assert (
        f"reason={watchdog.DARWIN_REFUSED_FOOTPRINT_UNBOUNDED_REASON}" in text
    )
    assert "hold 0.006 GiB resident" in text
    assert payload["execution"]["outcome"] == "memory-probe-failed"
    assert payload["execution"]["reason"] == (
        watchdog.DARWIN_REFUSED_FOOTPRINT_UNBOUNDED_REASON
    )
    assert payload["enforcement"]["footprint_unbounded_pids"] == [
        child.pid + 1,
        child.pid + 2,
    ]
    assert payload["enforcement"]["footprint_rss_fallback_samples"] == 0


@pytest.mark.parametrize(
    ("helper_mib", "kwargs", "passes"),
    (
        # 30 GiB limit: the 512 MiB ceiling, not the 7.5 GiB share, applies.
        (600, {}, False),
        (400, {}, True),
        (600, {"refused_footprint_rss_max_bytes": 1024 * watchdog.MIB}, True),
        # The share still applies when it is the smaller bound.
        (
            600,
            {
                "refused_footprint_rss_max_bytes": 8 * watchdog.GIB,
                "refused_footprint_rss_share": 0.01,
            },
            False,
        ),
    ),
)
def test_refused_rss_cap_is_the_smaller_of_share_and_ceiling(
    monkeypatch: pytest.MonkeyPatch,
    helper_mib: int,
    kwargs: dict[str, object],
    passes: bool,
) -> None:
    child = _FakeChild()
    _install_child(monkeypatch, child)
    probe = watchdog.DarwinPhysicalFootprintProbe(
        _FakeLibproc({child.pid: watchdog.MIB}, refused={child.pid + 1}),
        pid_exists=lambda _pid: True,
    )
    stderr = io.StringIO()

    returncode = watchdog.run_guarded(
        ("generation",),
        limit_bytes=30 * watchdog.GIB,
        poll_interval=0.001,
        terminate_grace=0,
        snapshotter=_exiting_snapshotter(child, helper_mib * watchdog.MIB),  # type: ignore[arg-type]
        physical_footprint_probe=probe,
        stderr=stderr,
        **kwargs,  # type: ignore[arg-type]
    )

    if passes:
        assert returncode == 0
        assert "memory probe failed" not in stderr.getvalue()
    else:
        assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
        assert "their footprint cannot be bounded" in stderr.getvalue()


class _FakeShortInfo:
    """``proc_pidinfo`` answering PROC_PIDT_SHORTBSDINFO with ``status`` per
    pid; 0 (not found) for a pid missing from it."""

    argtypes: object = None
    restype: object = None

    def __init__(self, status: dict[int, int]) -> None:
        self.status = status
        self.calls: list[tuple[int, int, int]] = []

    def __call__(
        self, pid: int, flavor: int, arg: int, buffer: object, _size: int
    ) -> int:
        self.calls.append((pid, flavor, arg))
        if flavor != 13 or pid not in self.status:
            return 0
        data = bytearray(64)
        struct.pack_into("=IIII", data, 0, pid, 1, 1, self.status[pid])
        ctypes.memmove(buffer, bytes(data), len(data))
        return len(data)


def test_refused_zombie_is_not_counted_as_refusing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # proc_pid_rusage and kill(pid, 0) still find another user's zombie;
    # it holds no memory and must not reach the time cap.
    zombie, running, unknown = 101, 102, 103
    library = _FakeLibproc({100: watchdog.MIB}, refused={zombie, running, unknown})
    library.proc_pidinfo = _FakeShortInfo({zombie: 5, running: 2})
    probe = watchdog.DarwinPhysicalFootprintProbe(
        library, pid_exists=lambda _pid: True
    )

    with pytest.raises(watchdog.FootprintAccessDenied) as denied:
        probe((100, zombie, running, unknown))
    # A running process, and one whose state cannot be read while kill()
    # still finds it, keep refusing.
    assert set(denied.value.refused) == {running, unknown}
    assert (zombie, 13, 1) in library.proc_pidinfo.calls

    library.proc_pid_rusage.refused = {zombie}
    assert probe((100, zombie)) == {100: watchdog.MIB}

    child = _FakeChild()
    library = _FakeLibproc({child.pid: watchdog.MIB}, refused={child.pid + 1})
    library.proc_pidinfo = _FakeShortInfo({child.pid + 1: 5})
    clock = [0.0]

    def snapshotter() -> dict[int, watchdog.ProcessInfo]:
        clock[0] += 10.0
        if clock[0] >= 100.0:
            child.returncode = 0
        return _tree_with_helper(child, 0)

    monkeypatch.setattr(
        watchdog,
        "time",
        types.SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _s: None),
    )
    returncode, text = _fallback_run(monkeypatch, snapshotter, library, child)

    assert returncode == 0
    assert "physical footprint refused" not in text
    assert "memory probe failed" not in text


def test_darwin_ps_fallback_keeps_another_users_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The watchdog's own fallback, when ``ps`` fails, asks the libproc
    # snapshot to keep another user's process.
    library = _FakeSnapshotLibproc(
        {
            1: (0, 1, watchdog.MIB),
            100: (1, 100, 3 * watchdog.MIB),
            101: (100, 101, 9 * watchdog.MIB),
            102: (101, 101, 5 * watchdog.MIB),
        },
        other_user={1, 101},
    )

    def no_ps() -> dict[int, watchdog.ProcessInfo]:
        raise watchdog.ProbeError("synthetic ps failure")

    monkeypatch.setattr(watchdog, "_ps_snapshot", no_ps)
    monkeypatch.setattr(watchdog.ctypes, "CDLL", lambda *_args, **_kwargs: library)

    records = watchdog.process_snapshot("Darwin")

    assert records[101].rss_unknown
    assert records[102].ppid == 101


def _unknown_size_child_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, root_footprint: int
) -> tuple[int, str, dict[str, object]]:
    # Another user's child of unknown size (libproc snapshot) refuses its
    # footprint; the command's own footprint is readable.
    child = _FakeChild()
    unknown = child.pid + 1

    def snapshotter() -> dict[int, watchdog.ProcessInfo]:
        return {
            child.pid: watchdog.ProcessInfo(child.pid, 1, child.pid, watchdog.MIB),
            unknown: watchdog.ProcessInfo(
                unknown, child.pid, unknown, 0, rss_unknown=True
            ),
        }

    report = tmp_path / "report.json"
    returncode, text = _fallback_run(
        monkeypatch,
        snapshotter,
        _FakeLibproc({child.pid: root_footprint}, refused={unknown}),
        child,
        report_path=report,
    )
    return returncode, text, json.loads(report.read_text(encoding="ascii"))


def test_unknown_size_refuser_fails_samples_under_the_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    returncode, text, payload = _unknown_size_child_run(
        monkeypatch, tmp_path, 2 * watchdog.MIB
    )

    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert "neither resident size nor physical footprint is readable" in text
    assert payload["execution"]["outcome"] == "memory-probe-failed"
    assert payload["execution"]["reason"] == (
        watchdog.DARWIN_REFUSED_FOOTPRINT_UNBOUNDED_REASON
    )
    assert payload["enforcement"]["footprint_unbounded_pids"] == [43301]


def test_unknown_size_refuser_does_not_hide_a_tree_over_the_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The readable part alone (20 MiB) is over the 16 MiB limit.
    returncode, text, payload = _unknown_size_child_run(
        monkeypatch, tmp_path, 20 * watchdog.MIB
    )

    assert returncode == watchdog.MEMORY_LIMIT_EXIT_CODE
    assert "memory limit exceeded" in text
    assert "memory probe failed" not in text
    assert payload["execution"]["outcome"] == "memory-limit-exceeded"
    # The unknown-size child counted 0: it is named as such, not as a
    # process counted by its resident size.
    assert "resident size unknown for pid(process)=43301" in text
    assert "counting their resident size" not in text
    assert payload["enforcement"]["footprint_rss_fallback_samples"] == 0
    assert payload["enforcement"]["footprint_rss_fallback_pids"] == []


def test_refused_pid_gone_between_kill_and_pidinfo_counts_as_exited() -> None:
    gone = 104
    library = _FakeLibproc({100: watchdog.MIB}, refused={gone})
    library.proc_pidinfo = _FakeShortInfo({})  # not found even as a zombie
    answers = iter((True, False))  # kill() finds it, then no longer does
    probe = watchdog.DarwinPhysicalFootprintProbe(
        library, pid_exists=lambda _pid: next(answers)
    )

    assert probe((100, gone)) == {100: watchdog.MIB}
    assert (gone, 13, 1) in library.proc_pidinfo.calls


def test_name_cache_keeps_only_the_refusers_of_a_call_that_raised() -> None:
    class ScriptedRusage(_FakeProcPidRusage):
        def __init__(self) -> None:
            super().__init__({100: watchdog.MIB}, {101}, {})
            self.script: dict[int, list[int]] = {}

        def __call__(self, pid: int, flavor: int, buffer: object) -> int:
            if self.script.get(pid):
                self.calls.append(pid)
                ctypes.set_errno(self.script[pid].pop(0))
                return -1
            return super().__call__(pid, flavor, buffer)

    library = _FakeLibproc({})
    rusage = ScriptedRusage()
    library.proc_pid_rusage = rusage
    probe = watchdog.DarwinPhysicalFootprintProbe(
        library, pid_exists=lambda _pid: True
    )

    with pytest.raises(watchdog.FootprintAccessDenied):
        probe((100, 101))
    # 101 is readable now, and 103 fails with an unexpected errno.
    rusage.refused.clear()
    rusage.footprints[101] = watchdog.MIB
    rusage.errors[103] = errno.EIO
    with pytest.raises(watchdog.ProbeError, match="Input/output error"):
        probe((100, 101, 103))
    # A transient refusal of 101 is retried, as for any readable pid.
    rusage.calls.clear()
    rusage.script[101] = [errno.EPERM]
    assert probe((100, 101)) == {100: watchdog.MIB, 101: watchdog.MIB}
    assert rusage.calls.count(101) == 2


def test_exit_while_unavailable_line_carries_the_fallback_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = _FakeChild()
    library = _FakeLibproc({child.pid: watchdog.MIB}, refused={child.pid + 1})
    snapshots = 0

    def snapshotter() -> dict[int, watchdog.ProcessInfo]:
        nonlocal snapshots
        snapshots += 1
        if snapshots == 2:
            # The command's own footprint is refused, and the command exits.
            del library.proc_pid_rusage.footprints[child.pid]
            library.proc_pid_rusage.refused.add(child.pid)
            child.returncode = 0
        return _tree_with_helper(child, watchdog.MIB)

    returncode, text = _fallback_run(monkeypatch, snapshotter, library, child)

    assert returncode == watchdog.WATCHDOG_ERROR_EXIT_CODE
    assert (
        "command exited while memory enforcement was unavailable reason="
        f"{watchdog.DARWIN_PHYSICAL_FOOTPRINT_PROBE_REASON} child_exit=0"
        " footprint_rss_fallback_samples=1"
    ) in text


@pytest.mark.parametrize(
    ("name", "value"),
    (
        ("refused_footprint_rss_share", -0.1),
        ("refused_footprint_rss_share", 1.5),
        ("refused_footprint_rss_share", math.nan),
        ("refused_footprint_seconds", -1.0),
        ("refused_footprint_seconds", math.nan),
        ("refused_footprint_seconds", math.inf),
        ("refused_footprint_rss_max_bytes", -1),
        ("refused_footprint_rss_max_bytes", math.nan),
        ("refused_footprint_rss_max_bytes", math.inf),
    ),
)
def test_run_guarded_rejects_invalid_refused_footprint_bounds(
    name: str, value: float
) -> None:
    with pytest.raises(ValueError, match=name):
        watchdog.run_guarded(
            ("true",),
            limit_bytes=watchdog.GIB,
            **{name: value},  # type: ignore[arg-type]
        )


def test_darwin_probe_constructor_rejects_missing_symbol() -> None:
    with pytest.raises(watchdog.ProbeError, match="proc_pid_rusage"):
        watchdog.DarwinPhysicalFootprintProbe(object())


def test_platform_probe_rejects_unsupported_hosts() -> None:
    with pytest.raises(watchdog.ProbeError, match="unsupported host"):
        watchdog.process_snapshot("Plan9")


@pytest.mark.skipif(
    sys.platform not in {"darwin", "linux"},
    reason="the CI memory probe supports macOS and Linux",
)
def test_host_probe_observes_current_process() -> None:
    records = watchdog.process_snapshot()

    assert os.getpid() in records
    assert records[os.getpid()].rss_bytes > 0


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="physical-footprint probing uses Darwin libproc",
)
def test_darwin_physical_footprint_probe_observes_current_process() -> None:
    footprints = watchdog.DarwinPhysicalFootprintProbe()((os.getpid(),))

    assert footprints[os.getpid()] > 0


@pytest.mark.skipif(os.name != "posix", reason="process groups require POSIX")
def test_exit_code_is_propagated() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(WATCHDOG),
            "--limit-mib",
            "256",
            "--poll-interval",
            "0.02",
            "--",
            sys.executable,
            "-c",
            "raise SystemExit(23)",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert completed.returncode == 23
    assert "command finished exit=23" in completed.stderr


def test_guarded_environment_announces_the_tighter_limit() -> None:
    variable = watchdog.LIMIT_ENVIRONMENT_VARIABLE
    base = {"PATH": "/bin"}

    assert watchdog.guarded_environment(5 * watchdog.GIB, base) == {
        "PATH": "/bin",
        variable: str(5 * watchdog.GIB),
    }
    assert base == {"PATH": "/bin"}
    # A nested watchdog announces the tighter of its own and the enclosing one.
    for enclosing, announced in ((3, 3), (9, 5)):
        child = watchdog.guarded_environment(
            5 * watchdog.GIB, {variable: str(enclosing * watchdog.GIB)}
        )
        assert child[variable] == str(announced * watchdog.GIB)
    for unusable in ("", "0", "-1", "lots"):
        child = watchdog.guarded_environment(5 * watchdog.GIB, {variable: unusable})
        assert child[variable] == str(5 * watchdog.GIB)


@pytest.mark.skipif(os.name != "posix", reason="process groups require POSIX")
def test_guarded_command_sees_the_limit() -> None:
    environment = dict(os.environ)
    environment.pop(watchdog.LIMIT_ENVIRONMENT_VARIABLE, None)
    completed = subprocess.run(
        [
            sys.executable,
            str(WATCHDOG),
            "--limit-mib",
            "256",
            "--poll-interval",
            "0.02",
            "--",
            sys.executable,
            "-c",
            f"import os; print(os.environ[{watchdog.LIMIT_ENVIRONMENT_VARIABLE!r}])",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
        env=environment,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == str(256 * watchdog.MIB)


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.mark.skipif(os.name != "posix", reason="process groups require POSIX")
def test_low_limit_terminates_child_process_tree(tmp_path: Path) -> None:
    """A grandchild over the limit: the watchdog signals the whole tree, the
    grandchild's SIGTERM handler runs (its marker) and the tree is gone."""

    marker = tmp_path / "child-terminated"
    pid_path = tmp_path / "child.pid"
    child = tmp_path / "child.py"
    # The SIGTERM can arrive at any bytecode of the child, an import or a
    # codec lookup included (a handler that opened its marker with
    # Path.write_text inside the import of encodings.ascii truncated it and
    # then failed the lookup: an empty marker). So the handler makes system
    # calls only, on a descriptor opened before the payload; the child
    # writes its own pid before it, when nothing can signal it yet. No fixed
    # sleep stands for "until killed" (a starved core took over 30 s to get
    # there): the child lasts the run's timeout, the parent waits on it.
    # Meanwhile the child writes a byte of every page of its payload: an idle
    # payload of zeros went to (z)swap under host memory pressure, below the
    # RSS limit, and the watchdog never fired.
    child.write_text(
        """
import os
import signal
import sys
import time

marker = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
pid = os.open(sys.argv[2], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
os.write(pid, str(os.getpid()).encode("ascii"))
os.close(pid)

def terminate(_signum, _frame):
    os.write(marker, b"terminated")
    os._exit(0)

signal.signal(signal.SIGTERM, terminate)
payload = bytearray(96 * 1024 * 1024)
page = os.sysconf("SC_PAGE_SIZE")
ones = b"\x01" * len(range(0, len(payload), page))
end = time.monotonic() + float(sys.argv[3])
while time.monotonic() < end:
    payload[::page] = ones
    time.sleep(0.01)
""".lstrip(),
        encoding="utf-8",
    )
    parent = tmp_path / "parent.py"
    parent.write_text(
        """
import subprocess
import sys

subprocess.Popen([sys.executable, *sys.argv[1:]]).wait()
""".lstrip(),
        encoding="utf-8",
    )

    # Only a failure waits this long: the watchdog returns as soon as the
    # tree is gone.
    timeout = 600.0
    try:
        completed = subprocess.run(
            [
                sys.executable,
                str(WATCHDOG),
                "--limit-mib",
                "64",
                "--poll-interval",
                "0.02",
                # Generous: a loaded runner may not schedule the child's
                # SIGTERM handler before a short grace's SIGKILL.
                "--terminate-grace",
                "10",
                "--",
                sys.executable,
                str(parent),
                str(child),
                str(marker),
                str(pid_path),
                str(timeout),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    finally:
        # A failed run leaves no sleeping tree behind (the parent's group).
        if pid_path.exists():
            orphan = int(pid_path.read_text(encoding="ascii"))
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(os.getpgid(orphan), signal.SIGKILL)

    assert completed.returncode == watchdog.MEMORY_LIMIT_EXIT_CODE, completed.stderr
    assert "memory limit exceeded" in completed.stderr
    assert f"reason={watchdog.RSS_LIMIT_REASON}" in completed.stderr or (
        f"reason={watchdog.DARWIN_PHYSICAL_FOOTPRINT_LIMIT_REASON}" in completed.stderr
    )
    # The watchdog waited for the tree (its zombies included); its last
    # member's reaping by init may still lag on a loaded host.
    child_pid = int(pid_path.read_text(encoding="ascii"))
    deadline = time.monotonic() + 30
    while _pid_exists(child_pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not _pid_exists(child_pid)
    assert marker.read_text(encoding="ascii") == "terminated"


def test_ci_helper_is_sdist_only_for_packaged_profiling_runtime() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    includes = pyproject["tool"]["maturin"]["include"]
    ci_entries = {
        entry["path"]: entry.get("format")
        for entry in includes
        if isinstance(entry, dict)
        and (
            entry.get("path") == "tools/ci"
            or str(entry.get("path", "")).startswith("tools/ci/")
        )
    }

    assert ci_entries == {
        "tools/ci/__init__.py": ["sdist"],
        "tools/ci/memory_watchdog.py": ["sdist"],
    }
    assert not any(
        isinstance(entry, str)
        and (entry == "tools/ci" or entry.startswith("tools/ci/"))
        for entry in includes
    )


# The CI workflow lives in the MadGraph7 repository that contains pyamplicol/.
_MADGRAPH_WORKFLOW = ROOT.parent / ".github/workflows/pyamplicol.yml"


@pytest.mark.skipif(
    not _MADGRAPH_WORKFLOW.is_file(), reason="outside the MadGraph7 repository"
)
def test_tests_workflow_guards_every_heavy_validation_phase() -> None:
    text = _MADGRAPH_WORKFLOW.read_text(encoding="utf-8")
    workflow = text.split("\n  release-runtime:\n", 1)[1].split("\n  # ----", 1)[0]

    assert text.startswith("name: pyAmpliCol\n")
    # main runs every supported Python; a pull request the oldest one.
    assert (
        "python-version: ${{ fromJSON(github.event_name == 'pull_request'"
        """ && '["3.11"]' || '["3.11", "3.12", "3.13", "3.14"]') }}"""
    ) in text
    assert "ulimit -v" not in workflow
    assert "psutil" not in workflow
    guarded = "tools/ci/memory_watchdog.py --limit-gib 30 --"
    # The installer stages the native runtime within its guarded invocation.
    # Restricted-mode and ordinary integration checks use separate invocations.
    # The light one-loop tests are the ninth guarded invocation; they run
    # without the licence secret (the package's own Symbolica library key).
    assert workflow.count(guarded) == 9
    assert "secrets.SYMBOLICA_LICENSE" not in text
    assert f"env -u SYMBOLICA_LICENSE .venv/bin/python {guarded}" in workflow
    for heavy_command in (
        "dependencies/install_dependencies.py",
        "tests/unit/test_generation_execution_schema.py",
        "tests/integration/test_schema_v3_generation_runtime.py",
        "tests/integration/test_multilanguage_api.py",
        "just rust-check",
        "just rust-test",
    ):
        assert heavy_command in workflow


def _job_condition(text: str, job: str) -> str:
    block = text.split(f"\n  {job}:\n", 1)[1]
    block = block.split("\n\n  ", 1)[0]
    (line,) = [
        line for line in block.splitlines() if line.startswith("    if: ")
    ]
    return line.removeprefix("    if: ")


@pytest.mark.skipif(
    not _MADGRAPH_WORKFLOW.is_file(), reason="outside the MadGraph7 repository"
)
def test_tests_workflow_routes_the_full_suite_to_main() -> None:
    """A pull request runs the light jobs, the heavy ones only when it touches
    pyamplicol, and never the macOS wheels; main and dispatch run everything."""

    text = _MADGRAPH_WORKFLOW.read_text(encoding="utf-8")
    full = "github.event_name == 'push' || github.event_name == 'workflow_dispatch'"
    touched = "needs.changes.outputs.pyamplicol == 'true'"
    for job in ("python-compatibility", "source-contracts", "installer"):
        condition = _job_condition(text, job)
        assert condition.startswith("${{ " + full + " || "), job
        assert touched not in condition, job
    condition = _job_condition(text, "release-runtime")
    assert condition.startswith("${{ " + full + " || "), condition
    assert touched in condition
    assert "github.event_name != 'push'" not in condition
    for job in ("prepared-models", "independent-physics-oracle"):
        condition = _job_condition(text, job)
        assert condition.startswith("${{ " + full + " || inputs.full_matrix"), job
    assert touched in _job_condition(text, "manylinux-wheel")
    for job in ("macos-wheels", "validated-artifacts"):
        assert _job_condition(text, job) == "${{ github.event_name != 'pull_request' }}"
