# SPDX-License-Identifier: 0BSD
"""The README-only decision of the Tests workflow (``tools/ci/change_set.py``)
on scratch git repositories with the GitHub API faked, and the workflow's
README-only wiring."""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"
_spec = importlib.util.spec_from_file_location(
    "change_set", ROOT / "tools" / "ci" / "change_set.py"
)
change_set = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = change_set
_spec.loader.exec_module(change_set)

REPOSITORY = "owner/repo"
WORKFLOW_REF = "owner/repo/.github/workflows/tests.yml@refs/heads/main"
HEAVY_JOBS = (
    "release-runtime",
    "licence",
    "loop-runtime",
    "loop-shard",
    "loop",
    "loop-induced",
    "tir",
    "test-outcomes",
)
# Tests that read the root README.md but cannot run in the readme-only job
# (they need the native module), with the reason. None today.
NEEDS_NATIVE: dict[str, str] = {}


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        ([], False),
        (["README.md"], True),
        (["README.md", "src/pyamplicol/__init__.py"], False),
        (["examples/README.md"], False),
        (["readme.md"], False),
        (["README.md", "docs/README.md"], False),
    ],
)
def test_only_the_root_readme_alone_is_readme_only(paths, expected) -> None:
    assert change_set.readme_only(paths) is expected


# Scratch repositories.


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.org",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.org",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    return subprocess.run(
        ("git", *args), cwd=repo, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(repo: Path, message: str, **files: str | None) -> str:
    for name, text in files.items():
        path = repo / name.replace("__", "/")
        if text is None:
            _git(repo, "rm", "-q", path.relative_to(repo).as_posix())
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        _git(repo, "add", path.relative_to(repo).as_posix())
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _commit(repo, "base", **{"README.md": "one\n", "src__code.py": "x = 1\n"})
    return repo


def _decide(repo: Path, fetch_json=None, **env: str) -> dict[str, str]:
    output = repo.parent / "github-output"
    output.write_text("", encoding="utf-8")
    env = {"GITHUB_OUTPUT": str(output), "REPOSITORY": REPOSITORY, **env}
    env.setdefault("WORKFLOW_REF", WORKFLOW_REF)

    unexpected: list[str] = []

    def no_api(path: str) -> object:
        unexpected.append(path)
        raise AssertionError(f"unexpected API call {path}")

    assert change_set.main(env, repo, fetch_json or no_api) == 0
    assert not unexpected
    lines = output.read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines)


def _pull_request(repo: Path, **files: str | None) -> str:
    """The merge commit of a branch changing ``files`` into main."""

    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "topic")
    _commit(repo, "topic", **files)
    _git(repo, "checkout", "-q", "main")
    _commit(repo, "main moves on", **{"NEWS.md": "news\n"})
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "topic")
    assert base != _git(repo, "rev-parse", "HEAD^1")
    return _git(repo, "rev-parse", "HEAD^1")


def test_pull_request_changing_only_readme_skips(repo: Path) -> None:
    main_tip = _pull_request(repo, **{"README.md": "two\n"})
    assert _decide(repo, EVENT_NAME="pull_request") == {
        "readme_only": "true",
        "base": main_tip,
    }


@pytest.mark.parametrize(
    "files",
    [
        {"README.md": "two\n", "src__code.py": "x = 2\n"},
        {"examples__README.md": "examples\n"},
        {"readme.md": "lower case\n"},
        {"README.md": None, "docs__README.md": "one\n"},  # a rename
    ],
    ids=["readme-and-code", "examples-readme", "lower-case", "rename"],
)
def test_pull_request_changing_anything_else_runs_everything(repo: Path, files) -> None:
    _pull_request(repo, **files)
    assert _decide(repo, EVENT_NAME="pull_request") == {
        "readme_only": "false",
        "base": "",
    }


def test_pull_request_without_its_merge_commit_runs_everything(repo: Path) -> None:
    _commit(repo, "readme", **{"README.md": "two\n"})
    assert _decide(repo, EVENT_NAME="pull_request")["readme_only"] == "false"


def test_push_compares_with_the_commit_before_it(repo: Path) -> None:
    before = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "readme", **{"README.md": "two\n"})
    _commit(repo, "readme again", **{"README.md": "three\n"})
    assert _decide(repo, EVENT_NAME="push", PUSH_BEFORE=before) == {
        "readme_only": "true",
        "base": before,
    }
    _commit(repo, "code", **{"src__code.py": "x = 2\n"})
    assert (
        _decide(repo, EVENT_NAME="push", PUSH_BEFORE=before)["readme_only"] == "false"
    )


@pytest.mark.parametrize(
    "before",
    ["0" * 40, "", "HEAD~1", "f" * 40, "abc", "0" * 39 + "g", "-" + "a" * 39],
)
def test_push_without_a_usable_before_commit_runs_everything(
    repo: Path, before
) -> None:
    _commit(repo, "readme", **{"README.md": "two\n"})
    assert _decide(repo, EVENT_NAME="push", PUSH_BEFORE=before) == {
        "readme_only": "false",
        "base": "",
    }


def _api(runs: list[dict], jobs: dict[int, list[dict]], calls: list[str]):
    def fetch_json(path: str) -> object:
        calls.append(path)
        if "/actions/workflows/" in path:
            return {"workflow_runs": runs}
        run_id = int(path.split("/actions/runs/", 1)[1].split("/", 1)[0])
        return {"jobs": jobs.get(run_id, [])}

    return fetch_json


def _green(sha: str, *, event="pull_request", run_id=7, closing="success") -> tuple:
    run = {
        "id": run_id,
        "head_sha": sha,
        "event": event,
        "status": "completed",
        "conclusion": "success",
        "html_url": f"https://github.com/owner/repo/actions/runs/{run_id}",
    }
    jobs = {run_id: [{"name": change_set.CLOSING_JOB, "conclusion": closing}]}
    return [run], jobs


def test_manual_run_skips_only_with_a_green_full_run_of_unchanged_since(
    repo: Path,
) -> None:
    since = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "readme", **{"README.md": "two\n"})
    calls: list[str] = []
    runs, jobs = _green(since)
    result = _decide(
        repo,
        _api(runs, jobs, calls),
        EVENT_NAME="workflow_dispatch",
        UNCHANGED_SINCE=since,
    )
    assert result == {"readme_only": "true", "base": since}
    assert calls == [
        f"repos/owner/repo/actions/workflows/tests.yml/runs?head_sha={since}"
        "&status=success&per_page=100",
        "repos/owner/repo/actions/runs/7/jobs?filter=latest&per_page=100",
    ]
    # An upper-case commit id names the same commit.
    result = _decide(
        repo,
        _api(runs, jobs, []),
        EVENT_NAME="workflow_dispatch",
        UNCHANGED_SINCE=since.upper(),
    )
    assert result["readme_only"] == "true"


@pytest.mark.parametrize(
    "green",
    [
        {"runs": []},
        {"event": "push"},
        {"event": "schedule"},
        {"closing": "skipped"},
        {"closing": "failure"},
        {"head_sha": "other"},
    ],
    ids=lambda case: "-".join(f"{key}={value}" for key, value in case.items()),
)
def test_manual_run_without_a_full_green_run_runs_everything(repo: Path, green) -> None:
    since = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "readme", **{"README.md": "two\n"})
    runs, jobs = _green(
        since,
        event=green.get("event", "pull_request"),
        closing=green.get("closing", "success"),
    )
    if "runs" in green:
        runs = green["runs"]
    if "head_sha" in green:
        runs[0]["head_sha"] = "a" * 40
    result = _decide(
        repo,
        _api(runs, jobs, []),
        EVENT_NAME="workflow_dispatch",
        UNCHANGED_SINCE=since,
    )
    assert result == {"readme_only": "false", "base": ""}


@pytest.mark.parametrize(
    "since",
    ["", "HEAD", "abc", "x" * 40, "a" * 41, "0" * 40, " " + "a" * 39, "a" * 40 + "\n"],
)
def test_manual_run_with_no_or_a_malformed_input_runs_everything(
    repo: Path, since
) -> None:
    _commit(repo, "readme", **{"README.md": "two\n"})
    assert _decide(repo, EVENT_NAME="workflow_dispatch", UNCHANGED_SINCE=since) == {
        "readme_only": "false",
        "base": "",
    }


def test_manual_run_with_code_changes_runs_everything_without_asking_the_api(
    repo: Path,
) -> None:
    since = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "code", **{"README.md": "two\n", "src__code.py": "x = 2\n"})
    assert _decide(repo, EVENT_NAME="workflow_dispatch", UNCHANGED_SINCE=since) == {
        "readme_only": "false",
        "base": "",
    }


@pytest.mark.parametrize(
    "workflow_ref",
    [
        "",
        "other/repo/.github/workflows/tests.yml@refs/heads/main",
        "owner/repo/x/tests.yml",
    ],
)
def test_manual_run_with_an_unreadable_workflow_reference_runs_everything(
    repo: Path, workflow_ref
) -> None:
    since = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "readme", **{"README.md": "two\n"})
    runs, jobs = _green(since)
    result = _decide(
        repo,
        _api(runs, jobs, []),
        EVENT_NAME="workflow_dispatch",
        UNCHANGED_SINCE=since,
        WORKFLOW_REF=workflow_ref,
    )
    assert result["readme_only"] == "false"


def test_any_error_or_unknown_event_runs_everything(repo: Path, capsys) -> None:
    since = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "readme", **{"README.md": "two\n"})

    def broken(path: str) -> object:
        raise RuntimeError("the API is down")

    result = _decide(
        repo, broken, EVENT_NAME="workflow_dispatch", UNCHANGED_SINCE=since
    )
    assert result["readme_only"] == "false"
    assert "RuntimeError: the API is down" in capsys.readouterr().out
    for event in ("", "schedule", "merge_group"):
        assert _decide(repo, EVENT_NAME=event)["readme_only"] == "false"
    # Not a git repository at all.
    outside = repo.parent / "not-a-repository"
    outside.mkdir()
    assert _decide(outside, EVENT_NAME="pull_request")["readme_only"] == "false"


# The workflow's wiring.


def _jobs() -> dict[str, str]:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    body = workflow.split("\njobs:\n", 1)[1]
    blocks = re.split(r"\n  (?=[a-z][a-z0-9-]*:\n)", "\n" + body)[1:]
    return dict(block.split(":\n", 1) for block in blocks)


def test_heavy_jobs_skip_on_a_readme_only_change_and_light_jobs_run() -> None:
    jobs = _jobs()
    skip = "needs.changes.outputs.readme_only != 'true'"
    assert list(jobs)[:2] == ["changes", "readme-only"]
    assert "python3 tools/ci/change_set.py" in jobs["changes"]
    assert "actions: read" in jobs["changes"]
    assert "        run: python3 tools/ci/change_set.py\n" in jobs["changes"]
    assert "${{" not in jobs["changes"].split("run: python3", 1)[1]
    assert (
        "    if: needs.changes.outputs.readme_only == 'true'\n" in jobs["readme-only"]
    )
    for name in HEAVY_JOBS:
        header = jobs[name].split("\n    steps:\n", 1)[0]
        (needs,) = re.findall(r"^    needs: (.*)$", header, re.MULTILINE)
        (condition,) = re.findall(r"^    if: (.*)$", header, re.MULTILINE)
        assert "changes" in re.findall(r"[a-z-]+", needs), name
        assert skip in condition, name
    for name in ("python-compatibility", "source-contracts"):
        assert "changes" not in jobs[name].split("\n    steps:\n", 1)[0], name
    # The run's verdict on full runs still comes from test-outcomes, whose
    # name the manual-run rule looks for.
    assert f"    name: {change_set.CLOSING_JOB}\n" in jobs["test-outcomes"]


ROOT_README = re.compile(r"\b(?:[A-Z][A-Z0-9_]*_)?ROOT\s*/\s*[\"']README\.md[\"']")


def _root_readme_readers() -> set[str]:
    """Test ids whose body reads ``<...ROOT> / "README.md"``; a read outside a
    test function names the file, which no selection can match."""

    found: set[str] = set()
    for path in sorted((ROOT / "tests").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        total = len(ROOT_README.findall(source))
        if not total:
            continue
        relative = path.relative_to(ROOT).as_posix()
        tree = ast.parse(source)
        functions = [(f"{relative}::", node) for node in tree.body]
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                functions += [
                    (f"{relative}::{node.name}::", item) for item in node.body
                ]
        inside = 0
        for prefix, node in functions:
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and node.name.startswith("test_"):
                hits = len(
                    ROOT_README.findall(ast.get_source_segment(source, node) or "")
                )
                if hits:
                    found.add(prefix + node.name)
                    inside += hits
        if inside < total:
            found.add(relative)
    return found


def test_readme_only_job_runs_every_test_that_reads_the_root_readme() -> None:
    """A README-only change runs only the readme-only job's tests: every test
    that reads the root README.md is there, or in NEEDS_NATIVE with why."""

    selection = set(re.findall(r"tests/\S+::\S+", _jobs()["readme-only"]))
    readers = _root_readme_readers()
    assert (
        "tests/unit/test_examples.py::test_readme_states_current_release_boundary_and_public_surfaces"
        in readers
    )
    assert set(NEEDS_NATIVE) <= readers
    assert selection == readers - set(NEEDS_NATIVE)
