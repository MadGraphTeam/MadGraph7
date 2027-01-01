#!/usr/bin/env python3
# SPDX-License-Identifier: 0BSD
"""Every collected test ran in some pull-request job, judged on outcomes.

Each test job of ``.github/workflows/tests.yml`` records the tests it ran
with their phase and outcome (``tests/conftest.py``:
``PYAMPLICOL_TEST_OUTCOMES``, one JSON object per line) and uploads the list.
The closing job collects the suite itself, with every optional dependency
installed and the pull-request selection (``-m "not loop_nightly"``;
``deferred_direct_r2`` is deselected by the suite), and fails unless

* every required job list is present (a skipped, disabled or cancelled job
  uploads none) and ran a test, and the collection is not empty;
* every collected test id is in some list with its body entered (a call-phase
  passed, failed, xfailed or xpassed), or is named in the allowed file with
  its reason: ``<id> | not-run | <reason>`` (in no list), or ``<id> | skipped
  | <recorded reason>`` (its body entered in no list, with exactly that reason
  in every list that has it). A skipped test is a test that did not run; so is
  one that ended in its setup (``xfail(run=False)``, a skip, xfail or error
  raised by a fixture);
* every module the closing collection skips is none (it installs every
  optional dependency), and every allowed id is still collected.

A failing test is the failing job's verdict, not this one's: this job only
asks whether each test was run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

EXECUTED = frozenset({"passed", "failed", "xfailed", "xpassed"})
OUTCOMES = EXECUTED | {"error", "skipped"}
PHASES = frozenset({"collect", "setup", "call", "teardown"})
# A test's record in a job list: (phase, outcome, reason).
Record = tuple[str, str, str]
SELECTION = "not loop_nightly"


@dataclass
class Verdict:
    collected: int
    executed: int = 0
    allowed: Counter = field(default_factory=Counter)
    problems: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems


def read_list(path: Path) -> dict[str, set[Record]]:
    """A job list: test id -> its (phase, outcome, reason) records."""

    found: dict[str, set[Record]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if record["outcome"] not in OUTCOMES:
            raise ValueError(f"{path}:{number}: unknown outcome {record['outcome']!r}")
        if record.get("phase") not in PHASES:
            raise ValueError(f"{path}:{number}: unknown phase {record.get('phase')!r}")
        found.setdefault(record["nodeid"], set()).add(
            (record["phase"], record["outcome"], record.get("reason", ""))
        )
    return found


def read_allowed(path: Path) -> dict[str, tuple[str, str]]:
    """The allowed file: test id -> (kind, reason); kind not-run or skipped."""

    allowed: dict[str, tuple[str, str]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split(" | ", 2)]
        if len(parts) != 3 or parts[1] not in ("not-run", "skipped") or not parts[2]:
            raise ValueError(
                f"{path}:{number}: expected '<id> | not-run|skipped | <reason>'"
            )
        if parts[0] in allowed:
            raise ValueError(f"{path}:{number}: {parts[0]} listed twice")
        allowed[parts[0]] = (parts[1], parts[2])
    return allowed


def body_entered(records: Iterable[Record]) -> bool:
    return any(phase == "call" and what in EXECUTED for phase, what, _ in records)


def check(
    collected: Iterable[str],
    lists: Mapping[str, Mapping[str, set[Record]] | None],
    allowed: Mapping[str, tuple[str, str]],
    skipped_modules: Iterable[str] = (),
) -> Verdict:
    """The verdict on ``collected`` (the closing collection's ids) against
    the job ``lists`` (name -> list, None for a required list that is
    missing) and the ``allowed`` entries."""

    collected = list(dict.fromkeys(collected))
    verdict = Verdict(len(collected))
    if not collected:
        verdict.problems.append("the collection is empty")
    for name, found in sorted(lists.items()):
        if found is None:
            verdict.problems.append(
                f"job list {name}: missing (the job did not run or upload)"
            )
        elif not any(map(body_entered, found.values())):
            verdict.problems.append(
                f"job list {name}: no test ran in it (empty, or none of its tests "
                "entered its body)"
            )
    for module in skipped_modules:
        verdict.problems.append(f"the closing collection skips {module}")
    records: dict[str, set[Record]] = {}
    for found in lists.values():
        for nodeid, outcomes in (found or {}).items():
            records.setdefault(nodeid, set()).update(outcomes)
    for nodeid in collected:
        outcomes = records.get(nodeid, set())
        if body_entered(outcomes):
            verdict.executed += 1
            continue
        kind, reason = allowed.get(nodeid, (None, None))
        if outcomes:
            reasons = sorted({why for _, _, why in outcomes})
            if kind == "skipped" and reasons == [reason]:
                verdict.allowed[f"skipped: {reason}"] += 1
            else:
                ended = "; ".join(
                    f"{what} in {phase}: {why}" if why else f"{what} in {phase}"
                    for phase, what, why in sorted(outcomes)
                )
                verdict.problems.append(f"{nodeid}: body never run ({ended})")
        elif kind == "not-run":
            verdict.allowed[f"not run: {reason}"] += 1
        else:
            verdict.problems.append(f"{nodeid}: in no job's list")
    known = set(collected)
    for nodeid in allowed:
        if nodeid not in known:
            verdict.problems.append(f"allowed entry {nodeid}: not collected (stale)")
    return verdict


def collect(python: str, root: Path, paths: list[str]) -> tuple[list[str], list[str]]:
    """The closing collection: (test ids, ids of modules skipped at
    collection), through ``tests/conftest.py``'s records."""

    with tempfile.TemporaryDirectory() as scratch:
        ids, outcomes = (
            Path(scratch) / "collected.txt",
            Path(scratch) / "outcomes.jsonl",
        )
        env = {**os.environ, "PYAMPLICOL_TEST_COLLECTED": str(ids),
               "PYAMPLICOL_TEST_OUTCOMES": str(outcomes)}  # fmt: skip
        run = subprocess.run(
            [python, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
             "-m", SELECTION, *paths],
            cwd=root, env=env, capture_output=True, text=True,
        )  # fmt: skip
        if run.returncode not in (0, 5):
            sys.stderr.write(run.stdout[-4000:] + run.stderr[-4000:])
            raise SystemExit(f"the closing collection failed (exit {run.returncode})")
        collected = ids.read_text().splitlines() if ids.exists() else []
        skipped = sorted(read_list(outcomes)) if outcomes.exists() else []
    return collected, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--lists", type=Path, required=True, help="the downloaded job lists"
    )
    parser.add_argument(
        "--require", type=Path, required=True, help="the required job lists' names"
    )
    parser.add_argument("--allowed", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--collected", type=Path, help="test ids (skips collecting)")
    parser.add_argument("paths", nargs="*", default=["tests"])
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    required = [
        line.strip()
        for line in args.require.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    lists = {}
    for name in required:
        path = args.lists / f"{name}.jsonl"
        lists[name] = read_list(path) if path.is_file() else None
    if args.collected:
        collected, skipped = args.collected.read_text().splitlines(), []
    else:
        collected, skipped = collect(args.python, root, args.paths)
    verdict = check(collected, lists, read_allowed(args.allowed), skipped)
    allowed = sum(verdict.allowed.values())
    print(
        f"collected {verdict.collected}, executed {verdict.executed}, "
        f"allowed {allowed}, problems {len(verdict.problems)}"
    )
    for reason, count in sorted(verdict.allowed.items()):
        print(f"  allowed {count:5d}  {reason}")
    for problem in verdict.problems:
        print(f"::error title=Test not run::{problem}")
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
