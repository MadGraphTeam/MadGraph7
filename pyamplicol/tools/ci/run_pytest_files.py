#!/usr/bin/env python3
# SPDX-License-Identifier: 0BSD
"""Run pytest one process per test file (or per test id) and count what ran.

Targets are test files, globs or node ids, run in the given order (globs
sorted). With ``--marker`` or ``--split`` the targets are collected once first:
a file holding no selected test is dropped, a file matching ``--split`` runs
one process per test id. ``--shard K/N`` keeps part K of a split into N
parts balanced by ``--durations`` (seconds per file from an earlier run,
unknown files the median; without it, by unit count). Without
``SYMBOLICA_LICENSE`` the units run one at a time (an unlicensed Symbolica
admits one process per user); with it ``--jobs`` run concurrently.

The run fails when a unit fails, with ``--require-each`` when a unit executes
no test (every selected test skipped: a vacuous unit), with ``--no-skips``
when any selected test skips, and when fewer than ``--min-executed`` tests
ran in total. ``--exclude-file`` reads ``--exclude`` globs from a file
(one per line; ``#`` comments give the reason each file is left out).
``--require-marker EXPR`` fails before running when a test of the targets
is outside the pytest ``-m`` expression (a test no selection would run).
An empty selection fails, except that targets matching no file yet pass
with the ``--allow-missing`` notice (tests that are still to land).
``--record`` writes the counts and the files' wall times (a ``--durations``
input); ``--merge`` sums the records of the shards of one run and applies
``--min-executed`` and ``--no-skips`` to the totals.

One unit at a time, its output streams into this process's output as it is
written (inside a ``::group::``), so a unit killed with the whole tree (a
memory watchdog, a cancelled or timed-out job) still leaves its output; with
concurrent units each unit's log is printed when it fails.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree


@dataclass
class Result:
    unit: str
    code: int
    seconds: float
    rss_gib: float
    tests: int = 0
    failed: int = 0
    skipped: int = 0
    log: Path | None = None
    skip_reasons: list[str] = field(default_factory=list)

    @property
    def executed(self) -> int:
        return self.tests - self.skipped


def exclude_globs(listing: Path) -> list[str]:
    """The globs of an ``--exclude-file``: one per line, ``#`` comments."""

    globs = []
    for line in listing.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            globs.append(line)
    return globs


def _targets(patterns: Sequence[str]) -> list[str]:
    targets: list[str] = []
    for pattern in patterns:
        path = pattern.split("::", 1)[0]
        if glob.has_magic(path):
            matches = sorted(glob.glob(path, recursive=True))
            if "::" in pattern:
                raise SystemExit(f"error: a node id cannot hold a glob: {pattern}")
            targets.extend(matches)
        elif Path(path).exists():
            targets.append(pattern)
        else:
            raise SystemExit(f"error: no such test target: {pattern}")
    return list(dict.fromkeys(targets))


def _collect(
    python: str, targets: list[str], pytest_args: list[str]
) -> tuple[list[str], str]:
    command = [python, "-m", "pytest", "--collect-only", "-q", *pytest_args]
    result = subprocess.run(
        [*command, *targets], capture_output=True, text=True, check=False
    )
    ids = [line for line in result.stdout.splitlines() if "::" in line]
    if result.returncode not in (0, 5):
        sys.stdout.write(result.stdout + result.stderr)
        raise SystemExit(f"error: collection failed (exit {result.returncode})")
    return ids, result.stdout.strip().splitlines()[-1] if result.stdout else ""


def _units(ids: list[str], split: list[str]) -> list[str]:
    units: list[str] = []
    for node in ids:
        path = node.split("::", 1)[0]
        split_here = any(Path(path).match(pattern) for pattern in split)
        unit = node if split_here else path
        if unit not in units:
            units.append(unit)
    return units


def _shard(units: list[str], shard: str, durations: dict[str, float]) -> list[str]:
    index, count = (int(part) for part in shard.split("/"))
    if not 1 <= index <= count:
        raise SystemExit(f"error: --shard {shard}: expected K/N with 1 <= K <= N")
    paths = [unit.split("::", 1)[0] for unit in units]
    known = [durations[path] for path in paths if path in durations]
    default = statistics.median(known) if known else 1.0

    def weight(unit: str) -> float:
        path = unit.split("::", 1)[0]
        # A file split into test ids shares its recorded time among them.
        return durations.get(path, default) / paths.count(path)

    # Longest first, each to the least loaded shard (ties: lowest shard).
    loads = [0.0] * count
    chosen: list[str] = []
    for unit in sorted(units, key=lambda unit: (-weight(unit), unit)):
        target = min(range(count), key=lambda shard: (loads[shard], shard))
        loads[target] += weight(unit)
        if target == index - 1:
            chosen.append(unit)
    order = {unit: position for position, unit in enumerate(units)}
    return sorted(chosen, key=order.__getitem__)


def _follow(log: Path, done: threading.Event) -> None:
    """Copy ``log`` to stdout as it grows, until ``done`` and the end."""

    with log.open("rb") as stream:
        while True:
            chunk = stream.read(1 << 16)
            if chunk:
                sys.stdout.buffer.write(chunk)
                sys.stdout.flush()
            elif done.is_set():
                return
            else:
                done.wait(0.2)


def _run_unit(
    python: str,
    unit: str,
    pytest_args: list[str],
    output: Path,
    number: int,
    *,
    live: bool = False,
) -> Result:
    report = output / f"unit-{number:04d}.xml"
    log = output / f"unit-{number:04d}.log"
    # Each unit has its own pytest base temporary directory, removed after it.
    basetemp = output / f"tmp-{number:04d}"
    command = [python, "-m", "pytest", "-q", f"--junitxml={report}", *pytest_args]
    start = time.monotonic()
    # The child writes to its log file, never to a pipe: a grandchild that
    # keeps the output open cannot block the run.
    with log.open("wb") as stream:
        process = subprocess.Popen(
            [*command, f"--basetemp={basetemp}", unit],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONUNBUFFERED="1") if live else None,
        )
        done = threading.Event()
        follower = None
        if live:
            follower = threading.Thread(target=_follow, args=(log, done), daemon=True)
            follower.start()
        _, status, usage = os.wait4(process.pid, 0)
        done.set()
        if follower is not None:
            follower.join()
    process.returncode = os.waitstatus_to_exitcode(status)
    shutil.rmtree(basetemp, ignore_errors=True)
    result = Result(
        unit,
        process.returncode,
        time.monotonic() - start,
        usage.ru_maxrss / 1024**2,
        log=None if live else log,
    )
    if report.exists():
        for case in ElementTree.parse(report).getroot().iter("testcase"):
            result.tests += 1
            tags = {child.tag: child for child in case}
            if "failure" in tags or "error" in tags:
                result.failed += 1
            skipped = tags.get("skipped")
            if skipped is not None and skipped.get("type") != "pytest.xfail":
                result.skipped += 1
                reason = skipped.get("message", "") or "(no reason given)"
                result.skip_reasons.append(reason.removeprefix("Skipped: "))
    return result


def _summary(results: list[Result], notes: list[str]) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    rows = [
        f"| {r.unit} | {r.code} | {r.executed} | {r.skipped} | {r.failed} "
        f"| {r.seconds:.0f} | {r.rss_gib:.2f} |"
        for r in results
    ]
    with open(path, "a") as stream:
        stream.write("\n".join(notes) + "\n\n")
        stream.write("| unit | exit | executed | skipped | failed | s | GiB |\n")
        stream.write("|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")


_COUNTS = ("units", "executed", "skipped", "failed")


def _write_record(path: Path, **record: object) -> None:
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")


def _merge(args: argparse.Namespace) -> int:
    """Sum shard records: the totals, one line, and the --min-executed check."""

    totals = dict.fromkeys(_COUNTS, 0)
    durations: dict[str, float] = {}
    for name in args.targets:
        record = json.loads(Path(name).read_text())
        for key in _COUNTS:
            totals[key] += record[key]
        for path, seconds in record["durations"].items():
            durations[path] = round(durations.get(path, 0.0) + seconds, 1)
    line = (
        f"{len(args.targets)} records: {totals['units']} units, "
        f"{totals['executed']} tests executed, {totals['skipped']} skipped, "
        f"{totals['failed']} failed"
    )
    print(line)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a") as stream:
            stream.write(line + "\n")
    if args.record:
        _write_record(args.record, **totals, durations=durations)
    if (
        totals["failed"]
        or totals["executed"] < args.min_executed
        or (args.no_skips and totals["skipped"])
    ):
        print(
            f"::error::{totals['executed']} tests executed (at least "
            f"{args.min_executed} required), {totals['failed']} failed, "
            f"{totals['skipped']} skipped"
            + (" (none allowed)" if args.no_skips else "")
        )
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", help="test files, globs or node ids")
    parser.add_argument("--marker", help="pytest -m expression (collects first)")
    parser.add_argument(
        "--split", action="append", default=[], help="glob: one process per test id"
    )
    parser.add_argument("--deselect", action="append", default=[])
    parser.add_argument("--shard", default="1/1", help="K/N")
    parser.add_argument(
        "--exclude", action="append", default=[], help="glob: drop matching files"
    )
    parser.add_argument(
        "--exclude-file",
        action="append",
        default=[],
        type=Path,
        help="a file of --exclude globs, one per line (# starts a comment)",
    )
    parser.add_argument("--durations", type=Path, help="a --record file")
    parser.add_argument("--record", type=Path, help="write counts and wall times")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="the targets are --record files (shards): sum and check them",
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--min-executed", type=int, default=1)
    parser.add_argument(
        "--require-each",
        action="store_true",
        help="fail a unit that executes no test (all selected tests skipped)",
    )
    parser.add_argument(
        "--no-skips",
        action="store_true",
        help="fail a unit in which any selected test skips",
    )
    parser.add_argument(
        "--require-marker",
        metavar="EXPR",
        help="fail when a test of the targets is outside this -m expression",
    )
    parser.add_argument(
        "--allow-missing",
        metavar="NOTICE",
        help="no target matches a file yet: pass with this ::notice::",
    )
    parser.add_argument("--output", type=Path, help="logs and JUnit reports")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--list", action="store_true", help="print the units only")
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:cut])
    pytest_args = argv[cut + 1 :]
    for listing in args.exclude_file:
        args.exclude += exclude_globs(listing)
    for node in args.deselect:
        pytest_args += ["--deselect", node]
    unmarked_args = list(pytest_args)
    if args.marker:
        pytest_args[:0] = ["-m", args.marker]

    if args.merge:
        return _merge(args)

    def kept(unit: str) -> bool:
        path = Path(unit.split("::", 1)[0])
        return not any(path.match(pattern) for pattern in args.exclude)

    targets = [target for target in _targets(args.targets) if kept(target)]
    if targets and args.require_marker:
        outside, _ = _collect(
            args.python,
            targets,
            ["-m", f"not ({args.require_marker})", *unmarked_args],
        )
        if outside:
            for node in outside:
                print(f"::error::{node} is outside -m {args.require_marker!r}")
            return 1
    units = targets
    if targets and (args.marker or args.split):
        ids, line = _collect(args.python, targets, pytest_args)
        units = [unit for unit in _units(ids, args.split) if kept(unit)]
        print(f"collected: {line} -> {len(units)} units from {len(targets)} targets")
    durations = (
        json.loads(args.durations.read_text())["durations"] if args.durations else {}
    )
    units = _shard(units, args.shard, durations)
    if not units:
        if not targets and args.allow_missing is not None:
            print(f"::notice::{args.allow_missing}")
            return 0
        print(f"::error::no test selected by {shlex.join(args.targets)}")
        return 1

    if args.list:
        print("\n".join(units))
        return 0
    licensed = bool(os.environ.get("SYMBOLICA_LICENSE"))
    jobs = max(1, args.jobs) if licensed else 1
    output = args.output or Path(tempfile.mkdtemp(prefix="pytest-files-"))
    output.mkdir(parents=True, exist_ok=True)
    print(
        f"shard {args.shard}: {len(units)} units, {jobs} at a time "
        f"({'licensed' if licensed else 'no SYMBOLICA_LICENSE: one at a time'})",
        flush=True,
    )

    live = jobs == 1

    def run(numbered: tuple[int, str]) -> Result:
        number, unit = numbered
        if live:
            print(f"::group::[{number + 1}/{len(units)}] {unit}", flush=True)
        result = _run_unit(args.python, unit, pytest_args, output, number, live=live)
        if live:
            print("::endgroup::", flush=True)
        print(
            f"[{number + 1}/{len(units)}] exit {result.code} "
            f"{result.seconds:7.1f} s {result.rss_gib:6.2f} GiB "
            f"executed {result.executed} skipped {result.skipped} "
            f"failed {result.failed}  {unit}",
            flush=True,
        )
        return result

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(run, enumerate(units)))

    problems: list[str] = []
    for result in results:
        if result.code != 0:
            problems.append(f"{result.unit} exited {result.code}")
        elif args.require_each and result.executed == 0:
            problems.append(f"{result.unit} executed no test (all skipped)")
        elif args.no_skips and result.skipped:
            problems.append(
                f"{result.unit} skipped {result.skipped} test(s) (none allowed)"
            )
    executed = sum(result.executed for result in results)
    if executed < args.min_executed:
        problems.append(f"{executed} tests executed, fewer than {args.min_executed}")
    for result in results:
        if result.code != 0 and result.log is not None:
            print(f"::group::{result.unit} (exit {result.code})")
            print(result.log.read_text(errors="replace"))
            print("::endgroup::")
    if live and problems:
        print("each unit's output is in its group above")
    notes = [
        f"{len(results)} units, {executed} tests executed, "
        f"{sum(r.skipped for r in results)} skipped, "
        f"{sum(r.failed for r in results)} failed; "
        f"slowest {max(r.seconds for r in results):.0f} s, "
        f"peak {max(r.rss_gib for r in results):.2f} GiB"
    ]
    reasons = Counter(reason for r in results for reason in r.skip_reasons)
    if reasons:
        # A skip passes the run (without --no-skips); its count per reason
        # keeps a new one visible in the log.
        notes.append(f"skipped tests by reason ({sum(reasons.values())}):")
        notes += [f"  {count:5d}  {reason}" for reason, count in reasons.most_common()]
    print("\n".join(notes))
    _summary(results, notes)
    if args.record:
        recorded: dict[str, float] = {}
        for result in results:
            path = result.unit.split("::", 1)[0]
            recorded[path] = round(recorded.get(path, 0.0) + result.seconds, 1)
        _write_record(
            args.record,
            units=len(results),
            executed=executed,
            skipped=sum(r.skipped for r in results),
            failed=sum(r.failed for r in results),
            durations=recorded,
        )
    for problem in problems:
        print(f"::error::{problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
