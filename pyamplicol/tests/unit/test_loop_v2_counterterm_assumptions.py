# SPDX-License-Identifier: 0BSD
"""The branch guards of the lowered counterterms (``loops.v2.ct_assumptions``,
``rusticol_core::loop_v2::trees::guards``; listed refusal
``counterterm-parameter-branch``).

loop_sm writes the massive-quark pieces of its counterterms as UFO ``cond`` and
``reglog`` of the quark mass (``GWcft_UV_b = cond(MB, 0, ... reglog(MB**2 /
MU_R**2))``). The counterterm lowering takes such a condition on its nonzero
side and records it. Without restriction simplification (``model.simplify =
false``) MB and MC stay adjustable while the shipped cards set them to zero,
so the lowered couplings' defaults were a log of zero: generation raised a
raw ``ValueError`` (``Out of range float values are not JSON compliant``), and
a stored process bound at MB = 0 served the finite part as NaN with the
massive form's poles (the native runtimes, status success) or failed with
"failed lanes must omit values" (the Python runtime).

* Generation refuses such a card naming each guard that vanished and its
  value, with the remedies (``u s > d c g`` and ``u u~ > d d~`` on both
  cards); with the remedy applied (the zero masses fixed) it generates, and
  one point equals the simplified artifact's of the same card (1e-10
  relative); so for loop_qcd_qed_sm, whose counterterms read their
  real-mass logarithms as ``reglog`` of the masses. A request whose
  counterterms read no condition stores no guard and is served as before.
* The oracle (``test_every_entry_point_serves_the_branch_or_refuses``): a
  family of loop_sm variants whose condition is a parameter, a difference of
  two, a difference exact only in rational arithmetic, the scale, a function
  of a parameter and a nested cond; at bindings and points on either side of
  the zero, in binary64 and at 48 digits, the Python runtime and the C API
  either serve the value of the branch-correct control artifact (the cond
  replaced by that branch) or refuse with the key and one text; never the
  other branch's value. The Rust SDK's control reads the same cases
  (``sdk/tests/v4_counterterm_guards.rs``, ``test_the_rust_sdk_has_the_same_
  verdicts``).
* A binding is decided and committed on the merged values under the
  runtime's lock: two concurrent updates cannot each pass a guard their
  union breaks; so is a load-time binding.
* ``pyamplicol generate --card ... --dry-run --json`` prints JSON only on
  standard output; from an empty cache it refuses, naming the CLI cure.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

ZERO_WIDTHS = {"WT": "0", "WZ": "0", "WW": "0", "WH": "0"}
TIGHT = 1e-10
ROOT = Path(__file__).resolve().parents[2]
KEY = "counterterm-parameter-branch"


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
    scheme: str = "",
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
    path.write_text(tomli_w.dumps(card) + scheme)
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
def test_the_guards_and_the_refusal_text():
    """An assumption's guards are its factors' bases; the refusal is the
    native core's text (one definition), whose rule and remedy are the
    listed refusal's, word for word, so the Python refusal of a native text
    reads as it."""

    from symbolica import E

    from pyamplicol.loops.native import load_loop_native
    from pyamplicol.loops.v2 import ct_assumptions
    from pyamplicol.loops.v2.refusals import (
        LOOP_ADMISSION_REFUSALS,
        LoopRequestUnsupported,
    )

    guards = ct_assumptions.bases(E("m::MB^2*m::MU_R^(-2)*(m::aEWM1-m::MB)"))
    assert sorted(map(str, guards)) == sorted(["MB", "MU_R", "-MB+aEWM1"])
    (listed,) = [r for r in LOOP_ADMISSION_REFUSALS if r.key == KEY]
    assert (listed.rule, listed.remedy) == tuple(
        load_loop_native().counterterm_branch_rule()
    )
    error = ct_assumptions.refusal(
        [
            ("MB", "MB", [("MB", "0")], "zero"),
            ("MC", "MC", [("MC", "0")], "zero"),
        ],
        "the card in use",
        model="loop_sm",
    )
    assert isinstance(error, LoopRequestUnsupported) and isinstance(error, ValueError)
    assert error.key == KEY
    text = str(error)
    assert (
        "the card in use makes MB vanish (MB = 0) and makes MC vanish (MC = 0)" in text
    )
    assert '[loop.preparation] fixed_parameters = { MB = "0", MC = "0" }' in text
    assert "or give them nonzero values" in text
    assert str(ct_assumptions.from_native(text)) == text
    # An expression of several parameters: named with its values, and no
    # fixing to zero offered.
    difference = str(
        ct_assumptions.refusal(
            [("-MB+aEWM1", None, [("MB", "5"), ("aEWM1", "5")], "zero")],
            "this binding",
            model="loop_sm",
        )
    )
    assert "this binding makes -MB+aEWM1 vanish (MB = 5, aEWM1 = 5)" in difference
    assert "give the parameters values at which -MB+aEWM1 is nonzero" in difference
    assert "fixed_parameters = {" not in difference.split(". Rule: ")[0]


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
    masses are refused at generation, each guard named with its value; with
    them fixed to zero the request generates, and its point equals the
    simplified artifact's of the same card."""

    from pyamplicol.loops.v2.refusals import LoopRequestUnsupported

    zeros = UNSIMPLIFIED[(expression, restriction)]
    card = _card(tmp_path, "unfixed", expression, restriction=restriction)
    with pytest.raises(LoopRequestUnsupported) as raised:
        _generate(card, expression)
    error = raised.value
    assert error.key == KEY
    text = str(error)
    for name in zeros:
        assert f"makes {name} vanish ({name} = 0)" in text
        assert f'{name} = "0"' in text
    assert "the card in use makes" in text and "fixed_parameters = {" in text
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
def test_loop_qcd_qed_sm_unsimplified_is_refused_and_the_remedy_works(tmp_path):
    """loop_qcd_qed_sm's counterterms read their real-mass logarithms as
    ``reglog`` of the masses (main's real-mass logarithm reading), so its
    unsimplified default card (MB = 0) is refused like loop_sm's, MB named
    (alone, that main failed with the raw "Out of range float values"); with
    MB fixed to zero it generates and equals the simplified card."""

    from pyamplicol.loops.v2.refusals import LoopRequestUnsupported

    expression = "u u~ > d d~"
    card = _card(
        tmp_path, "qcd-qed", expression, model="loop_qcd_qed_sm", restriction="default"
    )
    with pytest.raises(LoopRequestUnsupported) as raised:
        _generate(card, expression)
    assert raised.value.key == KEY
    assert "the card in use makes MB vanish (MB = 0)" in str(raised.value)
    remedied = _generate(
        _card(
            tmp_path,
            "qcd-qed-fixed",
            expression,
            model="loop_qcd_qed_sm",
            restriction="default",
            fixed={"MB": "0"},
        ),
        expression,
    )
    simplified = _generate(
        _card(
            tmp_path,
            "qcd-qed-simplified",
            expression,
            model="loop_qcd_qed_sm",
            restriction="default",
            simplify=True,
        ),
        expression,
    )
    got = _values(remedied, expression)
    assert all(math.isfinite(value) for value in got)
    assert got == pytest.approx(_values(simplified, expression), rel=TIGHT, abs=0.0)


@pytest.mark.loop_physics
def test_a_process_without_guards_is_served_as_before(tmp_path):
    """A request whose counterterms read no resolved condition (u u~ > e+ e-
    with QCD corrections: no gluon propagator, massless quark lines) stores
    no guard, and loads and evaluates through the Python runtime and the C
    API as before."""

    from pyamplicol.loops.v2.artifact import load_native_process
    from tests.unit.test_loop_v2_sdk_extras import _error
    from tests.unit.test_loop_v2_sdk_induced import _evaluate

    expression = "u u~ > e+ e-"
    artifact = _generate(
        _card(tmp_path, "dy", expression, restriction="default", simplify=True),
        expression,
    )
    (stored,) = artifact.glob("processes/*/loop-runtime.pacbin")
    trees = load_native_process(stored).trees
    assert "counterterm_guards" not in trees.program["parameters"]
    assert all(math.isfinite(value) for value in _values(artifact, expression))
    sdk = _c_api()
    handle = ctypes.c_void_p()
    opened = sdk.rusticol_virtual_open(
        str(artifact).encode(), None, None, None, ctypes.byref(handle)
    )
    assert opened == 0, _error(sdk)
    try:
        found = _evaluate(sdk, handle, [_point(expression)], [8315.0])
    finally:
        sdk.rusticol_virtual_free(handle)
    assert found["statuses"] == [4]
    assert all(math.isfinite(value) for value in found["virtual"])


# ------------------------------------------------------------- the oracle

EXPRESSION = "u u~ > d d~"
# The condition of loop_sm's GWcft_UV_b at epsilon^0 that every variant
# replaces (one occurrence).
SOURCE_COND = (
    "cond(MB,0.0,-((G**2)/(2.0*48.0*cmath.pi**2))*4.0*TF*reglog(MB**2/MU_R**2))"
)
VARIANTS = {
    # families: the condition's expression, the branches 7.0 (zero) and 0.1
    "single": "cond(MB,7.0,0.1)",
    "difference": "cond(aEWM1-MB,7.0,0.1)",
    "exact": "cond(ymb+1-ymt,7.0,0.1)",
    "scale": "cond(MU_R-100,7.0,0.1)",
    "function": "cond(cmath.atan(MB-5),7.0,0.1)",
    "nested": "cond(MB-5,7.0,cond(aEWM1-MB,0.2,0.1))",
    # controls: the cond replaced by one branch
    "zero": "7.0",
    "inner": "0.2",
    "regular": "0.1",
    # loop_sm as shipped (no condition edited)
    "shipped": None,
}
TINY = "5.000000000000000000000000000000000001"
# (family, binding, mu_r2, digits or None, the branch-correct control)
CASES = [
    ("single", {"MB": "0"}, "8100", None, "zero"),
    ("single", {"MB": "4.5"}, "8100", None, "regular"),
    ("difference", {"MB": "5", "aEWM1": "5"}, "8100", None, "zero"),
    ("difference", {"MB": "5", "aEWM1": TINY}, "8100", None, "regular"),
    ("difference", {"MB": "5", "aEWM1": TINY}, "8100", 48, "regular"),
    ("difference", {"MB": "5", "aEWM1": "8"}, "8100", None, "regular"),
    (
        "exact",
        {"ymb": "9007199254740992", "ymt": "9007199254740993"},
        "10000",
        None,
        "zero",
    ),
    (
        "exact",
        {"ymb": "9007199254740992", "ymt": "9007199254740993"},
        "10000",
        48,
        "zero",
    ),
    (
        "exact",
        {"ymb": "9007199254740992", "ymt": "9007199254740994"},
        "10000",
        None,
        "regular",
    ),
    (
        "exact",
        {"ymb": "9007199254740992", "ymt": "9007199254740994"},
        "10000",
        48,
        "regular",
    ),
    ("scale", {}, "10000", None, "zero"),
    ("scale", {}, "10000", 48, "zero"),
    ("scale", {}, "8100", None, "regular"),
    ("scale", {}, "8100", 48, "regular"),
    ("function", {"MB": "5"}, "8100", None, "zero"),
    ("function", {"MB": "5.000000000000000000000000000001"}, "8100", None, "regular"),
    ("function", {"MB": "5.000000000000000000000000000001"}, "8100", 48, "regular"),
    ("function", {"MB": "4.5"}, "8100", None, "regular"),
    ("nested", {"MB": "5"}, "8100", None, "zero"),
    ("nested", {"MB": "7", "aEWM1": "7"}, "8100", None, "inner"),
    ("nested", {"MB": "4.5"}, "8100", None, "regular"),
    # A shipped model through the public API: MB = 1e-160 is nonzero, but
    # the program's reglog(MB**2/MU_R**2) squares it to 0 in binary64 (it
    # served a NaN finite part with the ordinary status): undecided at the
    # evaluation's precision there, served at 48 digits.
    ("shipped", {"MB": "1e-160"}, "8100", None, "shipped"),
    ("shipped", {"MB": "1e-160"}, "8100", 48, "shipped"),
    ("shipped", {"MB": "4.5"}, "8100", None, "shipped"),
]


def _variant(source: Path, root: Path, form: str | None) -> Path:
    """A copy of loop_sm whose condition is ``form`` (None: as shipped)."""

    target = root / "loop_sm"
    shutil.copytree(
        source, target, ignore=shutil.ignore_patterns("*.pkl", "__pycache__")
    )
    if form is None:
        return target
    path = target / "CT_parameters.py"
    text = path.read_text()
    assert text.count(SOURCE_COND) == 1
    path.write_text(text.replace(SOURCE_COND, form))
    return target


@pytest.fixture(scope="module")
def family(tmp_path_factory, loop_sm_ufo):
    """Every variant and control generated (u u~ > d d~, default card, MC
    fixed to zero, the variant's parameters adjustable)."""

    from tests.unit.test_loop_v2_artifact import SCHEME

    artifacts = {}
    for name, form in VARIANTS.items():
        root = tmp_path_factory.mktemp(f"variant-{name}")
        model = _variant(Path(loop_sm_ufo), root, form)
        card = _card(
            root,
            "out",
            EXPRESSION,
            model=str(model),
            restriction="default",
            fixed={"MC": "0"},
            scheme="\n" + SCHEME,
        )
        artifacts[name] = _generate(card, EXPRESSION)
    return artifacts


def _python_verdict(artifact: Path, binding, mu_r2: str, digits, how="open"):
    """The Python runtime's verdict: ("binding", text), ("point", text) or
    ("served", [finite, single, double])."""

    from pyamplicol import Runtime
    from pyamplicol.loops.v2.refusals import LoopRequestUnsupported

    try:
        if how == "open":
            runtime = Runtime.load(
                artifact, process=EXPRESSION, model_parameters=binding
            )
        else:
            runtime = Runtime.load(artifact, process=EXPRESSION)
            runtime.set_model_parameters(binding)
    except LoopRequestUnsupported as error:
        assert error.key == KEY
        return "binding", str(error)
    options = {} if digits is None else {"precision": digits}
    result = runtime.evaluate(
        [_point(EXPRESSION)], mu_r2=[mu_r2], on_failure="return", **options
    )
    if not result.valid[0]:
        details = [failure.detail for failure in result.diagnostics[0].failures]
        refusals = [detail for detail in details if detail.startswith(f"{KEY}: ")]
        assert refusals, details
        return "point", refusals[0]
    laurent = result.values[0][0]
    return "served", [
        float(laurent.finite),
        float(laurent.single_pole),
        float(laurent.double_pole),
    ]


def _c_api():
    from tests.unit.test_loop_v2_sdk_extras import _sdk

    sdk = _sdk()
    sdk.rusticol_virtual_update_parameters.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    sdk.rusticol_virtual_set_arithmetic.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
    ]
    return sdk


def _c_verdict(sdk, artifact: Path, binding, mu_r2: str, digits, how="open"):
    """The C API's verdict, as ``_python_verdict``."""

    from tests.unit.test_loop_v2_sdk_extras import _error
    from tests.unit.test_loop_v2_sdk_induced import _evaluate

    values = json.dumps({name: [value, "0"] for name, value in binding.items()})
    handle = ctypes.c_void_p()
    opened = sdk.rusticol_virtual_open(
        str(artifact).encode(),
        None,
        values.encode() if how == "open" else None,
        None,
        ctypes.byref(handle),
    )
    if opened != 0:
        assert opened == 1 and not handle.value
        return "binding", _error(sdk)
    try:
        if how == "update":
            revision = ctypes.c_uint64()
            status = sdk.rusticol_virtual_update_parameters(
                handle, values.encode(), ctypes.byref(revision)
            )
            if status != 0:
                assert status == 1
                return "binding", _error(sdk)
        if digits is not None:
            assert (
                sdk.rusticol_virtual_set_arithmetic(handle, b"arbitrary", digits) == 0
            )
        found = _evaluate(sdk, handle, [_point(EXPRESSION)], [float(mu_r2)])
    finally:
        sdk.rusticol_virtual_free(handle)
    if found["statuses"] == [3]:  # failed: no values, the reasons recorded
        reasons = found["diagnostics"]["failures"]["0"]
        refusals = [r for r in reasons if r.startswith(f"{KEY}: ")]
        assert refusals, reasons
        return "point", refusals[0]
    return "served", list(found["virtual"])


@pytest.mark.loop_physics
def test_every_entry_point_serves_the_branch_or_refuses(family, tmp_path):
    """The oracle of the branch guards: every case of every variant is
    served with the branch-correct control's value or refused with the key,
    never with the other branch's value; the Python runtime and the C API
    give one verdict and one text, at open and as an update. The cases and
    the Python verdicts are written for the Rust SDK's control
    (``PYAMPLICOL_V4_CT_GUARD_CASES``)."""

    sdk = _c_api()
    records = []
    for name, binding, mu_r2, digits, branch in CASES:
        label = f"{name} {binding} mu_r2={mu_r2} digits={digits}"
        verdict, found = _python_verdict(family[name], binding, mu_r2, digits)
        if verdict == "served":
            kind, control = _python_verdict(family[branch], binding, mu_r2, digits)
            assert kind == "served", (label, control)
            assert found == pytest.approx(control, rel=TIGHT, abs=0.0), label
            # Never the other branch's value (the controls differ).
            for other in {"zero", "inner", "regular"} - {branch}:
                kind, wrong = _python_verdict(family[other], binding, mu_r2, digits)
                if kind == "served":
                    assert found != pytest.approx(wrong, rel=1e-6, abs=0.0), label
        else:
            assert found.startswith(f"{KEY}: "), (label, found)
        # The C API: the same verdict and the same text (or values).
        for how in ("open", "update"):
            if how == "update" and verdict != "binding":
                continue
            python = (verdict, found)
            if how == "update":
                python = _python_verdict(family[name], binding, mu_r2, digits, how)
            c = _c_verdict(sdk, family[name], binding, mu_r2, digits, how)
            assert c[0] == python[0], (label, how, c, python)
            if c[0] == "served":
                assert c[1] == pytest.approx(python[1], rel=TIGHT, abs=0.0), label
            else:
                assert c[1] == python[1], (label, how)
        records.append(
            {
                "name": label,
                "artifact": str(family[name]),
                "momenta": [repr(float(c)) for p in _point(EXPRESSION) for c in p],
                "mu_r2": mu_r2,
                "parameters": binding,
                "binding": "open",
                "arithmetic": "double" if digits is None else "arbitrary",
                "digits": digits,
                "verdict": verdict,
                **({"virtual": found} if verdict == "served" else {"text": found}),
            }
        )
    # The reviewer's rows: each side of the zero, both directions of the
    # binary64 rounding.
    verdicts = [r["verdict"] for r in records]
    case = {
        (n, tuple(sorted(b.items())), m, d): i
        for i, (n, b, m, d, _c) in enumerate(CASES)
    }

    def verdict(name, binding, mu_r2, digits):
        return verdicts[case[name, tuple(sorted(binding.items())), mu_r2, digits]]

    exact = {"ymb": "9007199254740992", "ymt": "9007199254740993"}
    assert verdict("exact", exact, "10000", None) != "served"
    assert verdict("exact", exact, "10000", 48) != "served"
    # -1 exactly, but binary64's own arithmetic rounds 1 - ymt to -2^53: the
    # point is refused there and served at 48 digits.
    apart = {"ymb": "9007199254740992", "ymt": "9007199254740994"}
    assert verdict("exact", apart, "10000", None) == "point"
    assert verdict("exact", apart, "10000", 48) == "served"
    # Distinct decimals that round to one binary64 value: nonzero exactly,
    # but the program evaluates its own condition on the carrier's values,
    # so binary64 refuses the point and 48 digits serve it.
    assert verdict("difference", {"MB": "5", "aEWM1": TINY}, "8100", None) == "point"
    assert verdict("difference", {"MB": "5", "aEWM1": TINY}, "8100", 48) == "served"
    assert verdict("scale", {}, "10000", None) == "point"
    assert verdict("scale", {}, "8100", None) == "served"
    assert verdict("function", {"MB": "5"}, "8100", None) != "served"
    # The shipped model at a mass whose square binary64 cannot hold: refused
    # there (it served NaN with the ordinary status), served at 48 digits.
    assert verdict("shipped", {"MB": "1e-160"}, "8100", None) == "point"
    assert verdict("shipped", {"MB": "1e-160"}, "8100", 48) == "served"
    path = Path(
        os.environ.get("PYAMPLICOL_V4_CT_GUARD_CASES_OUT", tmp_path / "cases.json")
    )
    path.write_text(json.dumps(records, indent=1))


@pytest.mark.loop_physics
def test_a_refused_point_fails_alone_in_its_batch(family):
    """A batch of 16 distinct scales on the scale variant, one of them
    mu_r2 = 10000 (MU_R - 100 vanishes): that point fails with the refusal
    as its reason; the other 15 are served with their single-point values,
    bit for bit, in the Python runtime (status "failed") and through the C
    API (status 3, the call succeeding: every distinct scale is decided once
    first, and the batch runs whole without the refused scale's point,
    ``V2Runtime::partitioned``)."""

    from pyamplicol import Runtime
    from tests.unit.test_loop_v2_sdk_induced import _evaluate

    point = _point(EXPRESSION)
    scales = [str(8100 + 37 * k) for k in range(16)]
    scales[5] = "10000"
    runtime = Runtime.load(family["scale"], process=EXPRESSION)
    result = runtime.evaluate([point] * 16, mu_r2=scales, on_failure="return")
    assert [bool(v) for v in result.valid] == [k != 5 for k in range(16)]
    assert result.statuses[5] == "failed"
    detail = result.diagnostics[5].failures[0].detail
    assert detail.startswith(f"{KEY}: ")
    assert "makes -100+MU_R vanish (mu_r2 = 10000)" in detail
    alone = [runtime.evaluate([point], mu_r2=[mu]) for mu in scales]
    for k in range(16):
        if k != 5:
            assert [float(x) for x in result.values[k][0]] == [
                float(x) for x in alone[k].values[0][0]
            ], k
    # The default policy: the refused point stays failed (no value).
    default = runtime.evaluate([point] * 16, mu_r2=scales)
    assert default.statuses[5] == "failed"
    assert all(default.statuses[k] == "success" for k in range(16) if k != 5)
    sdk = _c_api()
    handle = ctypes.c_void_p()
    assert (
        sdk.rusticol_virtual_open(
            str(family["scale"]).encode(), None, None, None, ctypes.byref(handle)
        )
        == 0
    )
    try:
        found = _evaluate(sdk, handle, [point] * 16, [float(mu) for mu in scales])
        single = [_evaluate(sdk, handle, [point], [float(mu)]) for mu in scales]
    finally:
        sdk.rusticol_virtual_free(handle)
    assert found["statuses"] == [3 if k == 5 else 4 for k in range(16)]
    (reason,) = found["diagnostics"]["failures"]["5"]
    assert reason == detail
    width = len(single[0]["virtual"])
    rows = [found["virtual"][i * width : (i + 1) * width] for i in range(15)]
    served = [single[k]["virtual"] for k in range(16) if k != 5]
    assert rows == served  # bit for bit


@pytest.mark.loop_physics
def test_concurrent_updates_are_decided_on_the_merged_binding(family):
    """The difference variant (MB - aEWM1 must not vanish; MB = 4.7, aEWM1 =
    132.507 on the card): two concurrent updates, MB = 7 and aEWM1 = 7, each
    harmless alone, are validated and committed under the runtime's lock on
    the merged binding, so one is served and the other refused (the
    reviewer's schedule, the validation slowed so that both run inside it);
    the same binding at load is refused."""

    import time

    from pyamplicol import Runtime
    from pyamplicol.loops.v2.artifact import V2VirtualRuntime
    from pyamplicol.loops.v2.refusals import LoopRequestUnsupported

    runtime = Runtime.load(family["difference"], process=EXPRESSION)
    original = V2VirtualRuntime._check_counterterm_binding

    def slow(self, binding):
        time.sleep(0.5)
        return original(self, binding)

    outcomes: dict[str, str] = {}

    def update(name: str) -> None:
        try:
            runtime.set_model_parameters({name: "7"})
            outcomes[name] = "set"
        except LoopRequestUnsupported as error:
            outcomes[name] = str(error)

    V2VirtualRuntime._check_counterterm_binding = slow
    try:
        threads = [threading.Thread(target=update, args=(n,)) for n in ("MB", "aEWM1")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
    finally:
        V2VirtualRuntime._check_counterterm_binding = original
    assert sorted(v == "set" for v in outcomes.values()) == [False, True], outcomes
    (refused,) = [v for v in outcomes.values() if v != "set"]
    assert refused.startswith(f"{KEY}: ") and "(MB = 7, aEWM1 = 7)" in refused
    served = runtime.evaluate([_point(EXPRESSION)], mu_r2=["8100"])
    assert all(math.isfinite(float(c)) for c in served.values[0][0])
    with pytest.raises(LoopRequestUnsupported, match=r"\(MB = 7, aEWM1 = 7\)"):
        Runtime.load(
            family["difference"],
            process=EXPRESSION,
            model_parameters={"MB": "7", "aEWM1": "7"},
        )


@pytest.mark.loop_nightly
def test_the_rust_sdk_has_the_same_verdicts(family, tmp_path):
    """The Rust SDK's control (``sdk/tests/v4_counterterm_guards.rs``) on the
    oracle's cases with the Python runtime's verdicts: the same refusal text
    at open, the same point refusal, the same values. It builds the SDK's
    test in release into ``PYAMPLICOL_SDK_CARGO_TARGET_DIR`` (a private
    target directory, as ``test_loop_v2_sdk_parity.test_the_rust_sdk_
    follows_the_python_api``); it is not run without one."""

    from tools.developer.build_loop_native import _CODEGEN_DEFAULTS

    target = os.environ.get("PYAMPLICOL_SDK_CARGO_TARGET_DIR")
    if not target:
        pytest.skip(
            "opt-in: set PYAMPLICOL_SDK_CARGO_TARGET_DIR to a private cargo "
            "target directory to build and run the Rust SDK's control"
        )
    shared = os.environ.get("CARGO_TARGET_DIR")
    if shared and Path(shared).resolve() == Path(target).resolve():
        pytest.fail("PYAMPLICOL_SDK_CARGO_TARGET_DIR is the shared CARGO_TARGET_DIR")
    cases = tmp_path / "cases.json"
    os.environ["PYAMPLICOL_V4_CT_GUARD_CASES_OUT"] = str(cases)
    try:
        test_every_entry_point_serves_the_branch_or_refuses(family, tmp_path)
    finally:
        os.environ.pop("PYAMPLICOL_V4_CT_GUARD_CASES_OUT", None)
    env = {k: v for k, v in os.environ.items() if k != "CARGO_TARGET_DIR"}
    env = {**_CODEGEN_DEFAULTS, **env, "PYAMPLICOL_V4_CT_GUARD_CASES": str(cases)}
    run = subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "--release",
            "--target-dir",
            target,
            "-p",
            "rusticol-loop-sdk",
            "--test",
            "v4_counterterm_guards",
            "--",
            "--ignored",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=7200,
        check=False,
    )
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-4000:]
    assert "test result: ok. 1 passed" in run.stdout, run.stdout[-4000:]


@pytest.mark.loop_physics
def test_a_runtime_binding_across_the_branch_is_refused(tmp_path):
    """Generated unsimplified on loop_sm's default card with MC fixed to zero
    (MB adjustable, 4.7 on the card): the stored process refuses MB = 0 in
    the Python runtime and through the C API with one text, at load and as
    an update, and serves MB = 4.5 (equal through both)."""

    from pyamplicol import Runtime
    from pyamplicol.loops.v2.refusals import LoopRequestUnsupported

    expression = "u u~ > d d~"
    artifact = _generate(
        _card(tmp_path, "mb", expression, restriction="default", fixed={"MC": "0"}),
        expression,
    )
    served = _values(artifact, expression, {"MB": 4.5})
    assert all(math.isfinite(value) for value in served)
    # loop_sm's guards (masses, the scale) are rational functions of the
    # inputs: decided in rational arithmetic, with no Symbolica state (a
    # binary64 evaluation holds none, ``test_loop_v2_sdk_induced``'s
    # unlicensed run).
    from pyamplicol.loops.v2.artifact import load_native_process

    (stored,) = artifact.glob("processes/*/loop-runtime.pacbin")
    record = load_native_process(stored).trees.program["parameters"]
    guards = record["counterterm_guards"]["guards"]
    assert {g["expression"] for g in guards} >= {"MB", "MT"}
    assert all("rational" in guard for guard in guards)
    with pytest.raises(LoopRequestUnsupported) as raised:
        Runtime.load(artifact, process=expression, model_parameters={"MB": 0.0})
    assert raised.value.key == KEY
    text = str(raised.value)
    assert "this binding makes MB vanish (MB = 0)" in text
    assert '[loop.preparation] fixed_parameters = { MB = "0" }' in text
    runtime = Runtime.load(artifact, process=expression)
    with pytest.raises(LoopRequestUnsupported) as again:
        runtime.set_model_parameters({"MB": 0.0})
    assert str(again.value) == text
    sdk = _c_api()
    for how in ("open", "update"):
        assert _c_verdict(sdk, artifact, {"MB": "0"}, "8315", None, how) == (
            "binding",
            text,
        )
    kind, values = _c_verdict(sdk, artifact, {"MB": "4.5"}, "8315", None)
    assert kind == "served"
    assert values == pytest.approx(served[1:], rel=TIGHT, abs=0.0)


@pytest.mark.loop_physics
def test_the_dry_run_prints_json_only(tmp_path):
    """``pyamplicol generate --card ... --dry-run --json`` prints the JSON
    document alone on standard output. The dry run never compiles a model
    (it reads the model cache), so the cache is filled first by ``pyamplicol
    model inspect --card``; loop_qcd_qed_sm_Gmu's preparation then logs
    Symbolica's known benign "Created infinity" event on every dry run, which
    reached standard output before the JSON."""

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
