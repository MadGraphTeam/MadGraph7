#!/usr/bin/env python3
# SPDX-License-Identifier: 0BSD
"""Fail when a collected test is run by no pull-request job of a workflow.

A test file that carries no selected marker and appears in no list is run by
nobody: CI scans ``tests`` by marker in some steps and runs explicit lists in
others. This check collects ``tests`` once (``pytest --collect-only`` with a
small plugin that records each test's markers and its static ``skip`` /
``skipif`` outcome after the project's own hooks) and replays every pytest
invocation of the workflow's steps on that collection:

* ``tools/ci/run_pytest_files.py TARGETS [--marker M] [--exclude GLOB]
  [--deselect ID] [-- PYTEST ARGS]`` and ``python -m pytest TARGETS [-m M]
  [--deselect ID]``, also inside ``just RECIPE`` (the recipe's lines);
  (``--exclude-file``: the globs of that file);
* a step without ``SYMBOLICA_LICENSE`` in its or its job's ``env`` runs no
  loop-marked test (``tests/conftest.py`` skips them);
* ``deferred_direct_r2`` tests are deselected unless the marker names them.

A test counts as run when some invocation selects it and it is not skipped
statically. A test no invocation runs fails the check unless it is
``loop_nightly`` (the nightly tier), it is deselected by a ``--deselect`` of
the workflow (the workflow states why), its static skip reason matches
``ALLOWED_SKIPS``, or its file is in ``ALLOWED_FILES`` (each with its
reason). The workflow is parsed as text (no YAML dependency): the ``run:``
blocks of the jobs and their ``env:`` keys.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pytest_files import exclude_globs

LOOP_MARKERS = ("loop_fast", "loop_physics", "loop_nightly")
DEFERRED_MARKER = "deferred_direct_r2"

# Static skip reasons that are true on every Linux runner by design: opt-in
# acceptance runs and other platforms. A test skipped for another reason in
# every job that selects it is reported.
ALLOWED_SKIPS = (
    (re.compile(r"PYAMPLICOL_RUN_"), "opt-in acceptance run (environment-gated)"),
    (re.compile(r"Darwin|Mach-O"), "macOS only"),
    (re.compile(r"latexmk is unavailable"), "report PDF build needs latexmk"),
    (re.compile(r"Python 3\.11 hides the warning"), "Python >= 3.12 only"),
    (re.compile(r"30 GiB guarded post-build"), "guarded process-set acceptance run"),
)
# Files no pull-request job can run, with the reason.
ALLOWED_FILES = {
    "tests/integration/test_on_the_fly_artifact_probe.py": (
        "needs a native extension built with the Cargo feature "
        "on-the-fly-test-support, which no job builds"
    ),
}

_PLUGIN = r"""
import json, os
import pytest

def pytest_collection_finish(session):
    from _pytest.skipping import evaluate_skip_marks
    rows = []
    for item in session.items:
        try:
            skip = evaluate_skip_marks(item)
            reason = None if skip is None else (skip.reason or "skipped")
        except Exception as exc:
            reason = f"<skip condition raised {exc!r}>"
        markers = sorted({m.name for m in item.iter_markers()})
        rows.append({"id": item.nodeid, "markers": markers, "skip": reason})
    with open(os.environ["SELECTION_CLOSURE_OUT"], "w") as stream:
        json.dump(rows, stream)
"""


@dataclass
class Selection:
    job: str
    step: str
    targets: list[str]
    marker: str | None = None
    excludes: list[str] = field(default_factory=list)
    deselects: list[str] = field(default_factory=list)
    licensed: bool = False


def _blocks(lines: list[str], start: int, indent: int) -> tuple[list[str], int]:
    """The lines after ``start`` indented deeper than ``indent``."""

    body: list[str] = []
    index = start + 1
    while index < len(lines):
        line = lines[index]
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        body.append(line)
        index += 1
    return body, index


def _run_text(header: str, body: list[str]) -> str:
    """A ``run:`` value as the shell receives it (``>-`` folds lines)."""

    value = header.split("run:", 1)[1].strip()
    if value and value[0] not in "|>":
        return value
    text = [line.strip() for line in body if line.strip()]
    if value.startswith(">"):
        return " ".join(text)
    return "\n".join(text)


def parse_workflow(text: str) -> list[tuple[str, str, str, bool]]:
    """(job, step name, run text, licensed) of every step of every job."""

    lines = text.splitlines()
    steps: list[tuple[str, str, str, bool]] = []
    try:
        jobs_at = next(i for i, line in enumerate(lines) if line.rstrip() == "jobs:")
    except StopIteration:
        return steps
    index = jobs_at + 1
    while index < len(lines):
        line = lines[index]
        match = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if not match:
            index += 1
            continue
        job = match.group(1)
        body, index = _blocks(lines, index, 2)
        job_licensed = False
        step_name = ""
        step_licensed = False
        pending: list[tuple[str, str]] = []
        step_indent = None
        for position, raw in enumerate(body):
            stripped = raw.strip()
            current = len(raw) - len(raw.lstrip())
            if stripped.startswith("- ") and (
                step_indent is None or current == step_indent
            ):
                for name, run in pending:
                    steps.append((job, name, run, job_licensed or step_licensed))
                pending = []
                step_indent = current
                step_name = (
                    stripped[2:].removeprefix("name:").strip()
                    if "name:" in stripped
                    else ""
                )
                step_licensed = False
            if re.match(r"^\s*SYMBOLICA_LICENSE:\s*\$\{\{\s*secrets\.", raw):
                if step_indent is None:
                    job_licensed = True
                else:
                    step_licensed = True
            if (
                re.match(r"^\s*(- )?name:", raw)
                and step_indent is not None
                and current <= step_indent + 2
            ):
                step_name = stripped.removeprefix("- ").removeprefix("name:").strip()
            if re.match(r"^\s*(- )?run:", raw):
                run_body, _ = _blocks(body, position, current)
                pending.append((step_name, _run_text(stripped, run_body)))
        for name, run in pending:
            steps.append((job, name, run, job_licensed or step_licensed))
    return steps


def _just_recipes(text: str) -> dict[str, str]:
    recipes: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        match = re.match(r"^([A-Za-z0-9_-]+)(\s[^:]*)?:", line)
        if match and not line.startswith((" ", "\t")):
            current = match.group(1)
            recipes[current] = []
        elif current and line.startswith((" ", "\t")):
            recipes[current].append(line.strip())
        elif line.strip() and not line.startswith("#"):
            current = None
    return {name: "\n".join(body) for name, body in recipes.items()}


def _commands(run: str) -> list[list[str]]:
    joined = re.sub(r"\\\n", " ", run)
    commands: list[list[str]] = []
    for line in joined.splitlines():
        for part in re.split(r"&&|;", line):
            try:
                words = shlex.split(part, comments=True)
            except ValueError:
                continue
            if words:
                commands.append(words)
    return commands


def selections(workflow: str, justfile: str) -> list[Selection]:
    recipes = _just_recipes(justfile)
    found: list[Selection] = []
    for job, step, run, licensed in parse_workflow(workflow):
        queue = _commands(run)
        while queue:
            words = queue.pop(0)
            if "just" in words:
                at = words.index("just")
                if at + 1 < len(words) and words[at + 1] in recipes:
                    queue.extend(_commands(recipes[words[at + 1]]))
                continue
            selection = _selection(words, job, step, licensed)
            if selection is not None:
                found.append(selection)
    return found


def _selection(
    words: list[str], job: str, step: str, licensed: bool
) -> Selection | None:
    if any(word.endswith("run_pytest_files.py") for word in words):
        at = next(
            i for i, word in enumerate(words) if word.endswith("run_pytest_files.py")
        )
        args = words[at + 1 :]
        if "--merge" in args or "--list" in args:
            return None
        cut = args.index("--") if "--" in args else len(args)
        own, pytest_args = args[:cut], args[cut + 1 :]
        sel = Selection(job, step, [], licensed=licensed)
        takes = {
            "--marker",
            "--exclude",
            "--exclude-file",
            "--deselect",
            "--split",
            "--shard",
            "--durations",
            "--record",
            "--output",
            "--python",
            "--jobs",
            "--min-executed",
            "--require-marker",
            "--allow-missing",
        }
        index = 0
        while index < len(own):
            word = own[index]
            if word in takes:
                value = own[index + 1] if index + 1 < len(own) else ""
                if word == "--marker":
                    sel.marker = value
                elif word == "--exclude":
                    sel.excludes.append(value)
                elif word == "--exclude-file":
                    sel.excludes += exclude_globs(Path(value))
                elif word == "--deselect":
                    sel.deselects.append(value)
                index += 2
                continue
            if not word.startswith("-"):
                sel.targets.append(word)
            index += 1
        sel.deselects += _pytest_deselects(pytest_args)
        return sel
    if "pytest" in words and "-m" in words[: words.index("pytest")]:
        args = words[words.index("pytest") + 1 :]
        if "--collect-only" in args:
            return None
        sel = Selection(job, step, [], licensed=licensed)
        index = 0
        while index < len(args):
            word = args[index]
            if word in (
                "-m",
                "--deselect",
                "-k",
                "-p",
                "--junitxml",
                "--basetemp",
                "-c",
                "--rootdir",
            ):
                value = args[index + 1] if index + 1 < len(args) else ""
                if word == "-m":
                    sel.marker = value
                elif word == "--deselect":
                    sel.deselects.append(value)
                index += 2
                continue
            if not word.startswith("-"):
                sel.targets.append(word)
            index += 1
        return sel if sel.targets else None
    return None


def _pytest_deselects(args: list[str]) -> list[str]:
    return [args[i + 1] for i, word in enumerate(args[:-1]) if word == "--deselect"]


def _matches(node: str, target: str) -> bool:
    path = node.split("::", 1)[0]
    target_path = target.split("::", 1)[0]
    if fnmatch.fnmatch(path, target_path) or path == target_path:
        if "::" not in target:
            return True
        return node == target or node.startswith((target + "[", target + "::"))
    return "::" not in target and path.startswith(target.rstrip("/") + "/")


def _marker_true(expression: str | None, markers: set[str]) -> bool:
    if not expression:
        return True
    from _pytest.mark.expression import Expression

    return Expression.compile(expression).evaluate(lambda name, **_: name in markers)


def check(items: list[dict], found: list[Selection]) -> dict:
    run: dict[str, list[str]] = defaultdict(list)
    deselected: set[str] = set()
    skipped: dict[str, set[str]] = defaultdict(set)
    for item in items:
        node, markers, skip = item["id"], set(item["markers"]), item["skip"]
        path = node.split("::", 1)[0]
        for sel in found:
            if not any(_matches(node, target) for target in sel.targets):
                continue
            if any(PurePath(path).match(pattern) for pattern in sel.excludes):
                continue
            if any(node.startswith(prefix) for prefix in sel.deselects):
                deselected.add(node)
                continue
            if DEFERRED_MARKER in markers and DEFERRED_MARKER not in (sel.marker or ""):
                continue
            if not _marker_true(sel.marker, markers):
                continue
            if skip is not None:
                skipped[skip].add(node)
                continue
            if markers & set(LOOP_MARKERS) and not sel.licensed:
                continue
            run[node].append(f"{sel.job}: {sel.step}")
    unrun: dict[str, list[str]] = defaultdict(list)
    allowed: dict[str, int] = defaultdict(int)
    for item in items:
        node, markers, skip = item["id"], set(item["markers"]), item["skip"]
        if node in run:
            continue
        path = node.split("::", 1)[0]
        if "loop_nightly" in markers:
            allowed["loop_nightly (nightly tier)"] += 1
        elif node in deselected:
            allowed["deselected by the workflow"] += 1
        elif DEFERRED_MARKER in markers:
            allowed[DEFERRED_MARKER] += 1
        elif path in ALLOWED_FILES:
            allowed[f"{path}: {ALLOWED_FILES[path]}"] += 1
        elif skip is not None and any(p.search(skip) for p, _ in ALLOWED_SKIPS):
            reason = next(r for p, r in ALLOWED_SKIPS if p.search(skip))
            allowed[f"static skip: {reason}"] += 1
        else:
            unrun[path].append(node)
    return {
        "collected": len(items),
        "run": len(run),
        "allowed": dict(allowed),
        "unrun": dict(unrun),
        # Tests a job selects but skips statically (skip / skipif marks),
        # per reason, whether or not another job runs them.
        "skipped_in_jobs": {reason: len(nodes) for reason, nodes in skipped.items()},
    }


def collect(python: str, root: Path, pytest_args: list[str]) -> list[dict]:
    with tempfile.TemporaryDirectory(prefix="selection-closure-") as scratch:
        plugin = Path(scratch) / "selection_closure_plugin.py"
        plugin.write_text(_PLUGIN)
        out = Path(scratch) / "items.json"
        env = dict(os.environ, SELECTION_CLOSURE_OUT=str(out))
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [scratch, env.get("PYTHONPATH")])
        )
        result = subprocess.run(
            [
                python,
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "selection_closure_plugin",
                "-p",
                "no:cacheprovider",
                *pytest_args,
                "tests",
            ],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode not in (0, 5) or not out.exists():
            sys.stdout.write(result.stdout[-20000:] + result.stderr[-20000:])
            raise SystemExit(f"error: collection failed (exit {result.returncode})")
        return json.loads(out.read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workflow", type=Path, default=Path(".github/workflows/tests.yml")
    )
    parser.add_argument("--justfile", type=Path, default=Path("justfile"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--items", type=Path, help="a saved collection (JSON) instead of collecting"
    )
    parser.add_argument("--report", type=Path, help="write the result as JSON")
    args = parser.parse_args(argv)
    root = Path.cwd()
    found = selections(
        args.workflow.read_text(),
        args.justfile.read_text() if args.justfile.exists() else "",
    )
    items = (
        json.loads(args.items.read_text())
        if args.items
        else collect(args.python, root, [])
    )
    result = check(items, found)
    result["selections"] = len(found)
    if args.report:
        args.report.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    unrun = result["unrun"]
    total = sum(len(nodes) for nodes in unrun.values())
    allowed = sum(result["allowed"].values())
    print(
        f"{result['collected']} tests collected, {result['run']} run by a "
        f"pull-request job ({len(found)} pytest invocations); "
        f"allowed unrun: {allowed}"
    )
    for reason, count in sorted(result["allowed"].items()):
        print(f"  allowed: {count:6d}  {reason}")
    skipped = result["skipped_in_jobs"]
    print(f"statically skipped where a job selects them: {sum(skipped.values())}")
    for reason, count in sorted(skipped.items(), key=lambda entry: -entry[1]):
        print(f"  skipped: {count:6d}  {reason}")
    if total:
        for path, nodes in sorted(unrun.items()):
            print(
                f"::error file={path}::{len(nodes)} test(s) run by no "
                f"pull-request job, e.g. {nodes[0]}"
            )
        print(
            f"::error::{total} test(s) in {len(unrun)} file(s) are run by no "
            "pull-request job: add the file to a job (or a marker a job "
            "selects), or state why not in this check"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
