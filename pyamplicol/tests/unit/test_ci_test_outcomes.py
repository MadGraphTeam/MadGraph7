# SPDX-License-Identifier: 0BSD
"""The outcome gate of the pull-request jobs (``tools/ci/check_test_outcomes.py``)
on synthetic job lists, and the records ``tests/conftest.py`` writes."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "check_test_outcomes", ROOT / "tools" / "ci" / "check_test_outcomes.py"
)
gate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gate
_spec.loader.exec_module(gate)

A = "tests/unit/test_a.py::test_one"
B = "tests/unit/test_a.py::test_two"
C = "tests/unit/test_c.py::test_three"
COLLECTED = [A, B, C]


def ran(*ids, outcome="passed", reason=""):
    return {nodeid: {(outcome, reason)} for nodeid in ids}


def merged(*lists):
    out: dict = {}
    for found in lists:
        for nodeid, outcomes in found.items():
            out.setdefault(nodeid, set()).update(outcomes)
    return out


def test_every_test_executed_passes_and_counts():
    verdict = gate.check(COLLECTED, {"shard-1": ran(A, B), "shard-2": ran(C)}, {})
    assert verdict.passed and verdict.executed == 3 and verdict.collected == 3
    for outcome in ("failed", "error", "xfailed", "xpassed"):
        lists = {"shard-1": merged(ran(A, B), ran(C, outcome=outcome))}
        assert gate.check(COLLECTED, lists, {}).passed, outcome


def test_a_fixture_skipped_test_is_credited_to_the_shard_that_ran_it():
    skipped = ran(A, outcome="skipped", reason="needs the C SDK")
    lists = {"shard-1": merged(skipped, ran(B, C)), "release-runtime": ran(A)}
    assert gate.check(COLLECTED, lists, {}).passed
    # Without the job that ran it, the skip is a test that did not run.
    verdict = gate.check(COLLECTED, {"shard-1": merged(skipped, ran(B, C))}, {})
    assert verdict.problems == [f"{A}: skipped (needs the C SDK), never run"]


def test_three_modules_skipped_at_collection_fail():
    modules = [f"tests/unit/test_m{k}.py" for k in range(3)]
    tests = [f"{module}::test_x" for module in modules]
    skipped = {
        module: {("skipped", "could not import 'reportlab'")} for module in modules
    }
    verdict = gate.check(tests, {"shard-1": skipped}, {})
    assert sorted(verdict.problems) == sorted(f"{t}: in no job's list" for t in tests)
    # The closing collection itself skips them: it lacks an optional dependency.
    verdict = gate.check(tests, {"shard-1": ran(*tests)}, {}, modules)
    assert verdict.problems == [f"the closing collection skips {m}" for m in modules]


def test_a_deselecting_k_or_a_disabled_default_step_fails():
    # -k on the default step: B is deselected, so in no list.
    verdict = gate.check(COLLECTED, {"shard-1": ran(A, C)}, {})
    assert verdict.problems == [f"{B}: in no job's list"]
    # `if: false` on the default step: the job's list has the loop tier only.
    verdict = gate.check(COLLECTED, {"shard-1": ran(C)}, {})
    assert verdict.problems == [f"{A}: in no job's list", f"{B}: in no job's list"]


def test_an_empty_collection_fails():
    assert gate.check([], {"shard-1": ran(A)}, {}).problems == [
        "the collection is empty"
    ]


def test_a_missing_job_list_fails():
    verdict = gate.check(COLLECTED, {"shard-1": ran(*COLLECTED), "shard-2": None}, {})
    assert verdict.problems == [
        "job list shard-2: missing (the job did not run or upload)"
    ]


def test_a_new_test_file_in_no_list_fails():
    new = "tests/unit/test_new.py::test_added"
    verdict = gate.check([*COLLECTED, new], {"shard-1": ran(*COLLECTED)}, {})
    assert verdict.problems == [f"{new}: in no job's list"]


def test_allowed_entries_need_their_kind_and_exact_reason():
    lists = {"shard-1": merged(ran(A, B), ran(C, outcome="skipped", reason="no GPU"))}
    allowed = {C: ("skipped", "no GPU")}
    verdict = gate.check(COLLECTED, lists, allowed)
    assert verdict.passed and verdict.allowed == {"skipped: no GPU": 1}
    # An allowed id whose recorded reason differs.
    verdict = gate.check(COLLECTED, lists, {C: ("skipped", "no TPU")})
    assert verdict.problems == [f"{C}: skipped (no GPU), never run"]
    # A skip is not covered by a not-run entry, nor an absent test by a skip.
    assert not gate.check(COLLECTED, lists, {C: ("not-run", "no GPU")}).passed
    absent = {"shard-1": ran(A, B)}
    assert not gate.check(COLLECTED, absent, {C: ("skipped", "no GPU")}).passed
    verdict = gate.check(COLLECTED, absent, {C: ("not-run", "needs 64 GiB")})
    assert verdict.passed and verdict.allowed == {"not run: needs 64 GiB": 1}
    # An allowed id that is no longer collected is stale.
    stale = {**allowed, "tests/unit/test_gone.py::test_x": ("not-run", "gone")}
    verdict = gate.check(COLLECTED, lists, stale)
    assert verdict.problems == [
        "allowed entry tests/unit/test_gone.py::test_x: not collected (stale)"
    ]


def test_the_allowed_file_format_is_checked(tmp_path):
    allowed = tmp_path / "allowed.txt"
    allowed.write_text(
        f"# comment\n{A} | not-run | needs 64 GiB\n{B} | skipped | no GPU\n"
    )
    assert gate.read_allowed(allowed) == {
        A: ("not-run", "needs 64 GiB"),
        B: ("skipped", "no GPU"),
    }
    for line in (
        f"{A} | ignored | why",
        f"{A} | not-run",
        f"{A} | not-run | x\n{A} | not-run | y",
    ):
        allowed.write_text(line + "\n")
        try:
            gate.read_allowed(allowed)
        except ValueError:
            continue
        raise AssertionError(line)


def test_the_conftest_records_every_outcome_and_collection_skips(tmp_path):
    """``tests/conftest.py``'s records, through pytest itself: a pass, a
    failure, a marked skip and a fixture skip with their reasons, an xfail,
    an xpass, a setup error, a module skipped at collection, and a test that
    patches what a recorder could use."""

    repo_conftest = str(ROOT / "tests" / "conftest.py")
    (tmp_path / "conftest.py").write_text(
        "import importlib.util\n"
        "spec = importlib.util.spec_from_file_location(\n"
        f"    'repo_conftest', {repo_conftest!r}\n"
        ")\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "pytest_runtest_logreport = module.pytest_runtest_logreport\n"
        "pytest_collectreport = module.pytest_collectreport\n"
        "pytest_collection_finish = module.pytest_collection_finish\n"
    )
    (tmp_path / "test_kinds.py").write_text(
        "import pytest\n"
        "@pytest.fixture\n"
        "def sdk():\n    pytest.skip('needs the C SDK')\n"
        "@pytest.fixture\n"
        "def broken():\n    raise RuntimeError('setup')\n"
        "def test_pass(): pass\n"
        "def test_fail(): assert False\n"
        "@pytest.mark.skip(reason='by design')\n"
        "def test_marked(): pass\n"
        "def test_fixture(sdk): pass\n"
        "@pytest.mark.xfail(reason='known')\n"
        "def test_xfail(): assert False\n"
        "@pytest.mark.xfail(reason='fixed')\n"
        "def test_xpass(): pass\n"
        "def test_error(broken): pass\n"
        "def test_patches(monkeypatch):\n"
        "    import builtins, json\n"
        "    def refuse(*args, **kwargs):\n"
        "        raise AssertionError('patched')\n"
        "    monkeypatch.setattr(json, 'dumps', refuse)\n"
        "    monkeypatch.setattr(builtins, 'open', refuse)\n"
        "    monkeypatch.delenv('PYAMPLICOL_TEST_OUTCOMES')\n"
    )
    (tmp_path / "test_module_skip.py").write_text(
        "import pytest\n"
        "pytest.importorskip('a_module_that_does_not_exist')\n"
        "def test_never(): pass\n"
    )
    ini = tmp_path / "pytest.ini"
    ini.write_text("[pytest]\n")
    outcomes, collected = tmp_path / "out" / "o.jsonl", tmp_path / "out" / "c.txt"
    env = {
        **os.environ,
        "PYAMPLICOL_TEST_OUTCOMES": str(outcomes),
        "PYAMPLICOL_TEST_COLLECTED": str(collected),
    }
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "-c", str(ini), str(tmp_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    records = {
        r["nodeid"].rsplit("::", 1)[-1]: (r["outcome"], r["reason"])
        for r in map(json.loads, outcomes.read_text().splitlines())
    }
    assert records == {
        "test_pass": ("passed", ""),
        "test_fail": ("failed", ""),
        "test_marked": ("skipped", "by design"),
        "test_fixture": ("skipped", "needs the C SDK"),
        "test_xfail": ("xfailed", "known"),
        "test_xpass": ("xpassed", "fixed"),
        "test_error": ("error", ""),
        # Its patches of json.dumps, open and the environment are active
        # while its report is written.
        "test_patches": ("passed", ""),
        "test_module_skip.py": (
            "skipped",
            "could not import 'a_module_that_does_not_exist': "
            "No module named 'a_module_that_does_not_exist'",
        ),
    }
    names = [line.rsplit("::", 1)[-1] for line in collected.read_text().splitlines()]
    assert names == [
        "test_pass", "test_fail", "test_marked", "test_fixture",
        "test_xfail", "test_xpass", "test_error", "test_patches",
    ]  # fmt: skip
