# SPDX-License-Identifier: 0BSD
"""The lowered counterterms' parameter assumptions (``loops.v2.ct_assumptions``,
listed refusal ``counterterm-parameter-branch``).

loop_sm writes the massive-quark pieces of its counterterms as UFO ``cond`` and
``reglog`` of the quark mass (``GWcft_UV_b = cond(MB, 0, ... reglog(MB**2 /
MU_R**2))``). The counterterm lowering takes such a condition on the nonzero
side of an adjustable parameter and records the assumption. Without
restriction simplification (``model.simplify = false``) MB and MC stay
adjustable while the shipped cards set them to zero, so the lowered couplings'
defaults were a log of zero: generation raised a raw ``ValueError`` (``Out of
range float values are not JSON compliant``) and a stored process bound at
MB = 0 failed with "failed lanes must omit values".

* Generation refuses such a card with the parameters named and the remedies
  (``u s > d c g`` and ``u u~ > d d~`` on both cards); with the remedy
  applied (the zero masses fixed) it generates, and one point equals the
  simplified artifact's of the same card (1e-10 relative).
* loop_qcd_qed_sm (no such conditions) generates unsimplified as before.
* A stored process generated with MB adjustable and nonzero refuses a binding
  of MB = 0 in the Python runtime with the same sentence and serves MB = 4.5.
* ``pyamplicol generate --card ... --dry-run --json`` prints JSON only on
  standard output, also on a model's first compile (a cold model cache).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ZERO_WIDTHS = {"WT": "0", "WZ": "0", "WW": "0", "WH": "0"}
TIGHT = 1e-10


def _card(
    root: Path,
    name: str,
    expression: str,
    *,
    model: str = "loop_sm",
    restriction: str = "no_b_mass",
    simplify: bool = False,
    fixed: dict[str, str] | None = None,
    action: str = "generate",
) -> Path:
    import tomli_w

    card = {
        "action": action,
        "model": {"source": model, "restriction": restriction, "simplify": simplify},
        "process": {
            "entries": [{"expression": expression, "name": "p0"}],
            "loop_coupling_orders": ["QCD"],
        },
        "loop": {"preparation": {"fixed_parameters": {**ZERO_WIDTHS, **(fixed or {})}}},
        "color": {"accuracy": "full"},
        "generation": {
            "output": str(root / name),
            "mode": "replace",
            "emit_api_bundle": False,
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{name}.toml"
    path.write_text(tomli_w.dumps(card))
    return path


def _generate(card: Path, expression: str) -> Path:
    import tomllib

    from pyamplicol import Generator
    from pyamplicol.config import resolve_config

    output = Path(tomllib.loads(card.read_text())["generation"]["output"])
    Generator(resolve_config(card)).generate(expression, output, mode="replace")
    return output


def _point(expression: str) -> list[list[float]]:
    from pyamplicol.generation.phase_space import massive_rambo_final_state

    final = len(expression.split(">")[1].split())
    return [
        [500.0, 0.0, 0.0, 500.0],
        [500.0, 0.0, 0.0, -500.0],
        *map(
            list,
            massive_rambo_final_state(
                final, sqrt_s=1000.0, masses=[0.0] * final, seed=3
            ),
        ),
    ]


def _values(artifact: Path, expression: str, parameters=None) -> list[float]:
    from pyamplicol import Runtime

    runtime = Runtime.load(artifact, process=expression, model_parameters=parameters)
    result = runtime.evaluate([_point(expression)], mu_r2=[8315.0])
    laurent = result.values[0][0]
    return [
        float(result.born_values[0][0]),
        float(laurent.finite),
        float(laurent.single_pole),
        float(laurent.double_pole),
    ]


@pytest.mark.loop_fast
def test_the_assumption_trees_and_the_refusal_sentence():
    """A stored assumption tree is decided without Symbolica; the refusal
    names the parameters and gives both remedies as runnable text."""

    from pyamplicol.loops.v2 import ct_assumptions
    from pyamplicol.loops.v2.refusals import LoopRequestUnsupported

    tree = [
        "mul",
        [
            ["pow", ["sym", "MB"], ["num", 2.0, 0.0]],
            ["pow", ["sym", "MU_R"], ["num", -2.0, 0.0]],
        ],
    ]
    record = {"expression": "MB^2*MU_R^-2", "tree": tree, "parameters": ["MB", "MU_R"]}
    assert ct_assumptions.tree_decision(tree, {"MB": 4.7, "MU_R": 91.188}) == "non-zero"
    assert ct_assumptions.tree_decision(tree, {"MB": 0.0, "MU_R": 91.188}) == "zero"
    assert ct_assumptions.tree_decision(tree, {"MB": 4.7, "MU_R": 0.0}) == "singular"
    assert ct_assumptions.violations([record], {"MB": 0.0, "MU_R": 91.188}) == ["MB"]
    assert ct_assumptions.violations([record], {"MB": 4.5, "MU_R": 91.188}) == []
    error = ct_assumptions.refusal(["MB", "MC"], "the card in use", model="loop_sm")
    assert isinstance(error, LoopRequestUnsupported) and isinstance(error, ValueError)
    assert error.key == "counterterm-parameter-branch"
    text = str(error)
    assert "the card in use sets MB = 0 and MC = 0" in text
    assert '[loop.preparation] fixed_parameters = { MB = "0", MC = "0" }' in text
    assert "or give them nonzero values" in text


# (expression, restriction): the parameters the card in use sets to zero.
UNSIMPLIFIED = {
    ("u u~ > d d~", "no_b_mass"): ["MB", "MC"],
    ("u u~ > d d~", "default"): ["MC"],
    ("u s > d c g", "no_b_mass"): ["MB", "MC"],
    ("u s > d c g", "default"): ["MC"],
}


@pytest.mark.loop_physics
@pytest.mark.parametrize(("expression", "restriction"), sorted(UNSIMPLIFIED))
def test_an_unsimplified_card_with_a_zero_mass_is_refused_and_the_remedy_works(
    tmp_path, expression, restriction
):
    """loop_sm without restriction simplification: the card's zero quark
    masses are refused at generation with the parameters named; with them
    fixed to zero the request generates, and its point equals the simplified
    artifact's of the same card."""

    from pyamplicol.loops.v2.refusals import LoopRequestUnsupported

    zeros = UNSIMPLIFIED[(expression, restriction)]
    card = _card(tmp_path, "unfixed", expression, restriction=restriction)
    with pytest.raises(LoopRequestUnsupported) as raised:
        _generate(card, expression)
    error = raised.value
    assert error.key == "counterterm-parameter-branch"
    text = str(error)
    assert "the card in use sets " + " and ".join(f"{n} = 0" for n in zeros) in text
    fixed = ", ".join(f'{name} = "0"' for name in zeros)
    assert f"[loop.preparation] fixed_parameters = {{ {fixed} }}" in text
    assert "Out of range float values" not in text
    remedied = _generate(
        _card(
            tmp_path,
            "remedied",
            expression,
            restriction=restriction,
            fixed=dict.fromkeys(zeros, "0"),
        ),
        expression,
    )
    simplified = _generate(
        _card(
            tmp_path, "simplified", expression, restriction=restriction, simplify=True
        ),
        expression,
    )
    got = _values(remedied, expression)
    expected = _values(simplified, expression)
    assert all(math.isfinite(value) for value in got)
    assert got == pytest.approx(expected, rel=TIGHT, abs=0.0)


@pytest.mark.loop_physics
def test_loop_qcd_qed_sm_generates_unsimplified(tmp_path):
    """loop_qcd_qed_sm writes no such condition: unsimplified generation works
    as before."""

    artifact = _generate(
        _card(
            tmp_path,
            "qcd-qed",
            "u u~ > d d~",
            model="loop_qcd_qed_sm",
            restriction="default",
        ),
        "u u~ > d d~",
    )
    assert all(math.isfinite(value) for value in _values(artifact, "u u~ > d d~"))


@pytest.mark.loop_physics
def test_a_runtime_binding_across_the_branch_is_refused(tmp_path):
    """Generated unsimplified on loop_sm's default card with MC fixed to zero
    (MB adjustable, 4.7 on the card): the stored process refuses MB = 0 in
    the Python runtime with the sentence, at load and as an update, and
    serves MB = 4.5."""

    from pyamplicol import Runtime
    from pyamplicol.loops.v2.refusals import LoopRequestUnsupported

    expression = "u u~ > d d~"
    artifact = _generate(
        _card(tmp_path, "mb", expression, restriction="default", fixed={"MC": "0"}),
        expression,
    )
    served = _values(artifact, expression, {"MB": 4.5})
    assert all(math.isfinite(value) for value in served)
    with pytest.raises(LoopRequestUnsupported) as raised:
        Runtime.load(artifact, process=expression, model_parameters={"MB": 0.0})
    assert raised.value.key == "counterterm-parameter-branch"
    assert "this binding sets MB = 0" in str(raised.value)
    assert '[loop.preparation] fixed_parameters = { MB = "0" }' in str(raised.value)
    runtime = Runtime.load(artifact, process=expression)
    with pytest.raises(LoopRequestUnsupported, match="this binding sets MB = 0"):
        runtime.set_model_parameters({"MB": 0.0})


@pytest.mark.loop_physics
def test_the_dry_run_prints_json_only(tmp_path):
    """``pyamplicol generate --card ... --dry-run --json`` prints the JSON
    document alone on standard output. The dry run never compiles a model
    (it reads the model cache), so the cache is filled first by ``pyamplicol
    model inspect --card``; loop_qcd_qed_sm_Gmu's preparation then logs
    Symbolica's known benign "Created infinity" event on every dry run, which
    reached standard output before the JSON."""

    import os
    import subprocess
    import sys

    card = _card(
        tmp_path,
        "dry",
        "u s > d c g",
        model="loop_qcd_qed_sm_Gmu",
        restriction="default",
        simplify=True,
        action="check",
    )
    environment = dict(os.environ, PYAMPLICOL_CACHE_DIR=str(tmp_path / "cache"))

    def run(*arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "pyamplicol", *arguments],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    # An empty cache: the dry run refuses, naming the command-line cure too.
    refused = run("generate", "--card", str(card), "--dry-run", "--json")
    assert refused.returncode == 2 and refused.stdout == ""
    assert "dry-run does not compile external model sources" in refused.stderr
    assert "pyamplicol model inspect --card <card>" in refused.stderr
    filled = run("model", "inspect", "--card", str(card))
    assert filled.returncode == 0, filled.stderr[-2000:]
    for _attempt in range(2):
        completed = run("generate", "--card", str(card), "--dry-run", "--json")
        assert completed.returncode == 0, completed.stderr[-2000:]
        assert completed.stdout.startswith("{"), completed.stdout[:300]
        plan = json.loads(completed.stdout)
        assert plan["estimated_coverage"]["processes"][0]["born_orders"]
        # The captured event still reaches the user, on standard error.
        assert "Created infinity by raising 0 to the power of -1" in completed.stderr
