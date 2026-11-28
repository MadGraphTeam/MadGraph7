# SPDX-License-Identifier: 0BSD
"""``tools/ci/check_selection_closure.py``: replaying a workflow's pytest
invocations on a collection finds the tests no pull-request job runs."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "ci" / "check_selection_closure.py"


def _tool():
    spec = importlib.util.spec_from_file_location("check_selection_closure", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


WORKFLOW = """\
name: Tests
on:
  pull_request:
jobs:
  listed:
    runs-on: ubuntu-24.04
    steps:
      - name: Run a list
        run: >-
          python tools/ci/run_pytest_files.py
          tests/unit/test_a.py
          tests/integration/test_b.py::test_one
      - name: Run the typing gate
        run: just typing
  scanned:
    runs-on: ubuntu-24.04
    env:
      SYMBOLICA_LICENSE: ${{ secrets.SYMBOLICA_LICENSE }}
    steps:
      - name: Scan by marker
        run: >-
          python tools/ci/run_pytest_files.py tests
          --marker "(loop_fast or loop_physics) and not loop_nightly"
          --exclude "tests/unit/test_skipme.py"
          --deselect tests/unit/test_loop.py::test_known_bad
"""

JUSTFILE = """\
typing:
    python -m pytest tests/typing/test_gate.py -q
"""


def _item(node, markers=(), skip=None):
    return {"id": node, "markers": list(markers), "skip": skip}


def test_the_workflow_steps_and_their_licence_are_found():
    tool = _tool()
    found = tool.selections(WORKFLOW, JUSTFILE)
    assert [(s.job, s.targets, s.licensed) for s in found] == [
        (
            "listed",
            ["tests/unit/test_a.py", "tests/integration/test_b.py::test_one"],
            False,
        ),
        ("listed", ["tests/typing/test_gate.py"], False),
        ("scanned", ["tests"], True),
    ]
    assert found[2].marker == "(loop_fast or loop_physics) and not loop_nightly"
    assert found[2].excludes == ["tests/unit/test_skipme.py"]
    assert found[2].deselects == ["tests/unit/test_loop.py::test_known_bad"]


def test_unselected_tests_are_reported_and_the_allowed_ones_explained():
    tool = _tool()
    found = tool.selections(WORKFLOW, JUSTFILE)
    items = [
        _item("tests/unit/test_a.py::test_x"),
        _item("tests/unit/test_a.py::test_loop", ["loop_fast"]),  # unlicensed list
        _item("tests/integration/test_b.py::test_one"),
        _item("tests/integration/test_b.py::test_two"),  # not listed
        _item("tests/typing/test_gate.py::test_gate"),
        _item("tests/unit/test_loop.py::test_fast", ["loop_fast"]),
        _item("tests/unit/test_loop.py::test_known_bad", ["loop_fast"]),
        _item("tests/unit/test_loop.py::test_night", ["loop_nightly"]),
        _item("tests/unit/test_skipme.py::test_fast", ["loop_fast"]),  # excluded
        _item("tests/unit/test_a.py::test_mac", skip="requires Darwin libproc"),
        _item("tests/unit/test_other.py::test_plain"),
    ]
    result = tool.check(items, found)
    assert result["run"] == 5
    assert result["unrun"] == {
        "tests/integration/test_b.py": ["tests/integration/test_b.py::test_two"],
        "tests/unit/test_skipme.py": ["tests/unit/test_skipme.py::test_fast"],
        "tests/unit/test_other.py": ["tests/unit/test_other.py::test_plain"],
    }
    assert result["skipped_in_jobs"] == {"requires Darwin libproc": 1}
    assert result["allowed"] == {
        "deselected by the workflow": 1,
        "loop_nightly (nightly tier)": 1,
        "static skip: macOS only": 1,
    }
