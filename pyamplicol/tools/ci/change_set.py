#!/usr/bin/env python3
# SPDX-License-Identifier: 0BSD
"""Whether a Tests run changes only Markdown (``.md``) or PDF (``.pdf``) files.

The first job of ``.github/workflows/tests.yml`` runs this script. It writes
``docs_only=true`` to ``$GITHUB_OUTPUT`` only when the files that differ
between the commit under test (``HEAD``) and the commit it is compared with
are a non-empty set of ``.md`` and/or ``.pdf`` files (case-insensitive suffix);
all test jobs then skip and the workflow passes immediately via ``docs-only``.
The commit compared with:

* ``pull_request``: the first parent of the checked-out merge commit, so the
  change set is what the pull request changes against its base;
* ``push``: the push's ``before`` commit (fetched if the checkout lacks it);
* ``workflow_dispatch``: the input ``unchanged_since``, a full commit id,
  only if that commit has a successful ``pull_request`` or
  ``workflow_dispatch`` run of this workflow whose closing job (it checks
  that every collected test ran) succeeded. A push run, or a run whose heavy
  jobs were themselves skipped, does not count. Without the input: full run.

Fail safe: any error, any doubt or malformed input writes
``docs_only=false`` (every job runs) and the reason as a notice; the script
always exits 0. Inputs arrive through the environment: ``EVENT_NAME``,
``PUSH_BEFORE``, ``UNCHANGED_SINCE``, ``REPOSITORY``, ``WORKFLOW_REF`` and,
for the GitHub API (``gh api``), ``GH_TOKEN``. Standard library only.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

DOCS_SUFFIXES = frozenset({".md", ".pdf"})
ZERO = "0" * 40
COMMIT = re.compile(r"[0-9a-f]{40}")
REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
WORKFLOW_FILE = re.compile(r"[A-Za-z0-9_.-]+\.ya?ml")
# A run of the commit named by unchanged_since counts only if it ran the
# heavy jobs: push runs skip release-runtime, and the closing job runs (and
# can succeed) only on a full pull_request or workflow_dispatch run.
GREEN_EVENTS = frozenset({"pull_request", "workflow_dispatch"})
CLOSING_JOB = "Every collected test ran in a pull-request job"

FetchJson = Callable[[str], object]


class FullRun(Exception):
    """A reason to run every job."""


def docs_only(paths: Sequence[str]) -> bool:
    """True only for a non-empty change set containing exclusively .md/.pdf files."""

    return bool(paths) and all(
        Path(path).suffix.lower() in DOCS_SUFFIXES for path in paths
    )


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ("git", *args), cwd=cwd, capture_output=True, text=True, check=False
    )


def _git_output(cwd: Path, *args: str) -> str:
    result = _git(cwd, *args)
    if result.returncode:
        raise FullRun(f"git {args[0]} failed: {result.stderr.strip()[:300]}")
    return result.stdout


def commit_id(value: str, what: str) -> str:
    if not COMMIT.fullmatch(value):
        raise FullRun(f"{what} is not a full 40-character commit id")
    if value == ZERO:
        raise FullRun(f"{what} is all zeros (there is no earlier commit)")
    return value


def _has_commit(cwd: Path, sha: str) -> bool:
    return _git(cwd, "cat-file", "-e", f"{sha}^{{commit}}").returncode == 0


def ensure_commit(cwd: Path, sha: str) -> None:
    if not _has_commit(cwd, sha):
        _git(cwd, "fetch", "--no-tags", "--depth=1", "origin", sha)
    if not _has_commit(cwd, sha):
        raise FullRun(f"commit {sha} cannot be fetched")


def changed_paths(cwd: Path, base: str) -> list[str]:
    output = _git_output(
        cwd, "diff", "--no-renames", "--name-only", "-z", base, "HEAD", "--"
    )
    return [path for path in output.split("\0") if path]


def pull_request_base(cwd: Path) -> str:
    commits = _git_output(cwd, "rev-list", "--parents", "-n", "1", "HEAD").split()
    if len(commits) != 3:
        raise FullRun("the checked-out commit is not the pull request's merge commit")
    return commits[1]


def workflow_file(workflow_ref: str, repository: str) -> str:
    """``tests.yml`` from ``<owner>/<repo>/.github/workflows/tests.yml@<ref>``."""

    if not REPOSITORY.fullmatch(repository):
        raise FullRun("the repository name is malformed")
    prefix = f"{repository}/.github/workflows/"
    path = workflow_ref.split("@", 1)[0]
    name = path[len(prefix) :] if path.startswith(prefix) else ""
    if not WORKFLOW_FILE.fullmatch(name):
        raise FullRun("the workflow file cannot be read from the workflow reference")
    return name


def green_run(sha: str, repository: str, workflow: str, fetch_json: FetchJson) -> str:
    """The URL of a full, successful run of ``workflow`` on ``sha``."""

    runs = fetch_json(
        f"repos/{repository}/actions/workflows/{workflow}/runs"
        f"?head_sha={sha}&status=success&per_page=100"
    )
    for run in runs.get("workflow_runs", []) if isinstance(runs, dict) else []:
        if not (
            isinstance(run, dict)
            and run.get("head_sha") == sha
            and run.get("status") == "completed"
            and run.get("conclusion") == "success"
            and run.get("event") in GREEN_EVENTS
            and isinstance(run.get("id"), int)
        ):
            continue
        jobs = fetch_json(
            f"repos/{repository}/actions/runs/{run['id']}/jobs?filter=latest&per_page=100"
        )
        for job in jobs.get("jobs", []) if isinstance(jobs, dict) else []:
            if (
                isinstance(job, dict)
                and job.get("name") == CLOSING_JOB
                and job.get("conclusion") == "success"
            ):
                return str(run.get("html_url") or run["id"])
    raise FullRun(
        f"{sha} has no successful pull_request or workflow_dispatch run of "
        f"{workflow} whose job '{CLOSING_JOB}' succeeded"
    )


def decide(env: Mapping[str, str], cwd: Path, fetch_json: FetchJson) -> tuple[str, str]:
    """(the commit compared with, what vouches for it) for a docs-only run;
    raises FullRun otherwise."""

    event = env.get("EVENT_NAME", "")
    if event == "pull_request":
        base = pull_request_base(cwd)
        what = "the pull request's base"
    elif event == "push":
        base = commit_id(env.get("PUSH_BEFORE", ""), "the commit before the push")
        ensure_commit(cwd, base)
        what = "the commit before the push"
    elif event == "workflow_dispatch":
        since = env.get("UNCHANGED_SINCE", "")
        if not since:
            raise FullRun("a manual run without unchanged_since runs every job")
        base = commit_id(since.lower(), "unchanged_since")
        ensure_commit(cwd, base)
        what = "unchanged_since"
    else:
        raise FullRun(f"the event {event!r} always runs every job")

    paths = changed_paths(cwd, base)
    if not docs_only(paths):
        shown = ", ".join(paths[:10]) + (
            f" and {len(paths) - 10} more" if len(paths) > 10 else ""
        )
        raise FullRun(f"{len(paths)} changed path(s) against {base}: {shown or 'none'}")
    if event == "workflow_dispatch":
        run = green_run(
            base,
            env.get("REPOSITORY", ""),
            workflow_file(env.get("WORKFLOW_REF", ""), env.get("REPOSITORY", "")),
            fetch_json,
        )
        what = f"unchanged_since, green in {run}"
    return base, what


def gh_api(path: str) -> object:
    result = subprocess.run(
        ("gh", "api", "-H", "Accept: application/vnd.github+json", path),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if result.returncode:
        raise FullRun(f"the GitHub API call failed: {result.stderr.strip()[:300]}")
    return json.loads(result.stdout)


def _escape(text: str, *, title: bool = False) -> str:
    text = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return text.replace(":", "%3A").replace(",", "%2C") if title else text


def main(
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    fetch_json: FetchJson = gh_api,
) -> int:
    env = os.environ if env is None else env
    try:
        base, what = decide(env, Path.cwd() if cwd is None else cwd, fetch_json)
    except Exception as error:  # Fail safe: any doubt runs every job.
        reason = (
            str(error)
            if isinstance(error, FullRun)
            else f"{type(error).__name__}: {error}"
        )
        outputs = {"docs_only": "false", "base": ""}
        title, message = "Full run", f"{reason}; every job runs"
    else:
        outputs = {"docs_only": "true", "base": base}
        title = "Docs-only change"
        message = (
            f"only Markdown/PDF files differ from {base} ({what}); all test jobs skip"
        )
    print(f"::notice title={_escape(title, title=True)}::{_escape(message)}")
    target = env.get("GITHUB_OUTPUT")
    if target:
        try:
            with open(target, "a", encoding="utf-8") as stream:
                stream.writelines(f"{key}={value}\n" for key, value in outputs.items())
        except OSError as error:  # No output: the jobs read it as a full run.
            print(f"::warning::cannot write the job outputs: {error}")
    else:
        print("\n".join(f"{key}={value}" for key, value in outputs.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
