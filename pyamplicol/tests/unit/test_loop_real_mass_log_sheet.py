# SPDX-License-Identifier: 0BSD
"""Real-mass logarithm sheets of the NLOCT counterterm closed forms.

At real masses the scalar library reads MG5_aMC's sheet-shifted logarithms
(``reglogm``, ``reglogp``, ``grreglog`` and the complex-mass override of
``reglog``) as the principal logarithm (``scalar_frontend.real_mass_logarithm``).
The shipped electroweak loop models' counterterms then stay continuous across
the windows m1^2 + m2^2 < p^2 < (m1 + m2)^2 of their two-point functions,
where the source bodies add 2 pi i to a genuinely complex argument (the
square root of a negative Kallen function), and they are unchanged wherever
no shift fires (every physical card). The oracle is a plain-Python
evaluation of the source expressions of the raw model records, with the
source helper bodies or with the principal logarithm.
"""

from __future__ import annotations

import cmath
import math
import re
from decimal import Decimal

import pytest

from pyamplicol.loops.scalar_frontend import (
    ScalarFunctionLibrary,
    real_mass_logarithm,
)
from pyamplicol.models.loop_import import load_raw_loop_model

pytestmark = pytest.mark.loop_fast

MW, MZ, MB = 80.419, 91.188, 4.7
SHIFTED = ("reglog", "reglogm", "reglogp", "grreglog")


def _raw(path, restriction):
    return load_raw_loop_model(str(path), restriction=restriction)


@pytest.fixture(scope="module")
def models(loop_qcd_qed_sm_ufo, loop_gmu_ufo):
    return {
        (name, restriction): _raw(path, restriction)
        for name, path in (("alpha", loop_qcd_qed_sm_ufo), ("gmu", loop_gmu_ufo))
        for restriction in ("default", "with_b_mass")
    }


# ------------------------------------------------------------ plain Python


def _arguments(fields):
    arguments = fields["arguments"]
    if isinstance(arguments, str):
        return (arguments,)
    if hasattr(arguments, "keys"):
        return tuple(arguments["items"])
    return tuple(arguments)


def _card(raw):
    """The restriction card's values by (block, code), as a parameter map."""

    values, block = {}, None
    for line in raw.metadata["restriction"]["card"].splitlines():
        words = line.split("#")[0].split()
        if not words:
            continue
        if words[0].lower() == "block":
            block = words[1].lower()
        elif words[0].lower() == "decay":
            values[("decay", (int(words[1]),))] = 0.0  # real masses
        elif block is not None:
            values[(block, tuple(int(w) for w in words[:-1]))] = float(words[-1])
    out = {}
    for record in raw.collections["parameters"]:
        fields = record["fields"]
        if fields["nature"] != "external":
            continue
        code = tuple(int(c) for c in re.findall(r"-?\d+", str(fields["lhacode"])))
        key = (str(fields["lhablock"]).lower(), code)
        out[record["name"]] = values.get(key, float(fields["value"]["expression"]))
    return out


class _Plain:
    """The raw model's internal parameters and CT parameters in plain Python
    (``cmath``), with the source helpers or the principal logarithm; counts
    the source shifts that fire."""

    def __init__(self, raw, principal):
        self.fired = 0
        namespace = {"cmath": cmath, "math": math, "complex": complex, "abs": abs}
        records = raw.collections["functions"]
        for name, index in raw.metadata["function_bindings"].items():
            fields = records[index]["fields"]
            arguments, body = _arguments(fields), fields["expr"]
            if name in SHIFTED:
                principal_body = real_mass_logarithm(arguments, body)
                assert principal_body is not None, name
                if principal:
                    body = principal_body
                else:
                    namespace[f"_principal_{name}"] = eval(
                        f"lambda {','.join(arguments)}: {principal_body}", namespace
                    )
            namespace[name] = eval(f"lambda {','.join(arguments)}: {body}", namespace)
            if name in SHIFTED and not principal:
                namespace[name] = self._counting(namespace, name)
        self.namespace = namespace
        self.raw = raw

    def _counting(self, namespace, name):
        source, reference = namespace[name], namespace[f"_principal_{name}"]

        def helper(*arguments):
            value = source(*arguments)
            if value != reference(*arguments):
                self.fired += 1
            return value

        return helper

    def __call__(self, card):
        environment = dict(self.namespace)
        environment.update(card)
        for record in self.raw.collections["parameters"]:
            fields = record["fields"]
            if fields["nature"] == "internal":
                environment[record["name"]] = eval(
                    fields["value"]["expression"], environment
                )
        out = {}
        for record in self.raw.collections["counterterm_parameters"]:
            for power, expression in record["fields"]["value"]["terms"]:
                out[(record["name"], int(power))] = complex(
                    eval(expression, environment)
                )
        return out


def _physical(raw, **masses):
    card = _card(raw)
    card.update(MT=173.3, ymt=173.3, MW=MW, MZ=MZ, MH=125.0)
    if card.get("MB"):
        card.update(MB=MB, ymb=MB)
    card.update(masses)
    for name, yukawa in (("MT", "ymt"), ("MB", "ymb")):
        if card.get(yukawa):
            card[yukawa] = card[name]
    return card


# ------------------------------------------------------------------ tests


def test_sheet_shifted_helpers_are_recognised(models):
    for raw in models.values():
        records = raw.collections["functions"]
        for name, index in raw.metadata["function_bindings"].items():
            fields = records[index]["fields"]
            found = real_mass_logarithm(_arguments(fields), fields["expr"])
            if name in SHIFTED:
                argument = _arguments(fields)[1 if name == "grreglog" else 0]
                assert found == f"(0.0 if {argument}==0.0 else cmath.log({argument}))"
            else:
                assert found is None, name


def test_library_reads_principal_at_real_masses_and_source_in_cms(models):
    from pyamplicol.loops.model_cms import complex_mass_scheme

    raw = models[("gmu", "with_b_mass")]
    real = ScalarFunctionLibrary(raw)
    cms = ScalarFunctionLibrary(complex_mass_scheme(raw).derived)
    for name in ("reglogm", "reglogp", "grreglog"):
        index = 1 if name == "grreglog" else 0
        for library, expected in ((real, True), (cms, False)):
            parameters, body = library._bodies[library.helpers[name][0]]
            principal = library.lower(
                "(0.0 if z==0.0 else cmath.log(z))",
                locals={"z": parameters[index]},
                closed=True,
            )
            assert (body == principal.value) is expected, name


@pytest.mark.parametrize("model", ["alpha", "gmu"])
@pytest.mark.parametrize("restriction", ["default", "with_b_mass"])
def test_no_shift_fires_on_physical_cards(models, model, restriction):
    """Bit-identity outside the windows: on physical cards every counterterm
    is the same with the source and the principal helpers. Where a source
    shift fires there (the G_mu charge counterterm's upper-left ``reglog``
    arguments, LOOP_MODEL_IR.md), it is purely imaginary and the real-scheme
    projection ``recms`` drops it exactly."""

    raw = models[(model, restriction)]
    source, principal = _Plain(raw, False), _Plain(raw, True)
    for masses in ({}, {"MT": 172.5, "ymt": 172.5}, {"MH": 125.09}):
        card = _physical(raw, **masses)
        assert source(card) == principal(card)
    assert (source.fired != 0) is (model == "gmu")


# The windows: (model, restriction, scanned input, its value at a = 0, CT
# parameters the source shift moves there).
WINDOWS = [
    (
        "alpha",
        "with_b_mass",
        "MT",
        math.sqrt(MW**2 + MB**2),
        ("dMB_tMass_UV_EW", "tWcft_UV_EW_L", "tWcft_UV_EW_R"),
    ),
    (
        "alpha",
        "with_b_mass",
        "MT",
        math.sqrt(MW**2 - MB**2),
        ("WMass2_UV_EW", "WWcft_UV_EW", "SWCoup_UV_EW"),
    ),
    (
        "gmu",
        "with_b_mass",
        "MT",
        math.sqrt(MW**2 + MB**2),
        ("dMB_tMass_UV_EW", "tWcft_UV_EW_L", "tWcft_UV_EW_R"),
    ),
    (
        "gmu",
        "with_b_mass",
        "MT",
        math.sqrt(MW**2 - MB**2),
        ("WMass2_UV_EW", "WWcft_UV_EW", "SWCoup_UV_EW"),
    ),
    ("gmu", "default", "MW", MZ / math.sqrt(2), ("eCoup_Gmu_UV_EW",)),
]


@pytest.mark.parametrize("window", WINDOWS, ids=lambda w: f"{w[0]}-{w[2]}-{w[3]:.3f}")
def test_counterterms_continuous_across_window(loop_native, models, window):
    from pyamplicol.loops.scalar_bindings import (
        NativeScalarBindings,
        prepare_scalar_bindings,
    )

    model, restriction, name, edge, moved = window
    raw = models[(model, restriction)]
    outputs = sorted(
        (record["name"], power)
        for record in raw.collections["counterterm_parameters"]
        for power, _ in record["fields"]["value"]["terms"]
    )
    plan = prepare_scalar_bindings(raw, outputs)
    source, principal = _Plain(raw, False), _Plain(raw, True)
    step = 1e-7
    sides = {}
    for side in (-1, 1):
        x = edge + side * step
        card = _physical(raw, **{name: x})
        bound = {
            key: str(Decimal(repr(value)))
            for key, value in card.items()
            if key in plan.external_names
        }
        state = NativeScalarBindings(
            plan, parameters=bound, arithmetic="arbitrary", precision=40
        )
        rows = state.values.to_decimal()
        ours = {
            output: complex(float(row[0]), float(row[1]))
            for output, row in zip(plan.outputs, rows, strict=True)
        }
        sides[side] = (ours, principal(card), source(card))
    (left, left_principal, left_source), (right, right_principal, right_source) = (
        sides[-1],
        sides[1],
    )
    for output in plan.outputs:
        scale = max(abs(left[output]), abs(right[output]), 1e-300)
        # Continuous: the a = 0 crossing moves nothing beyond the step's size.
        assert abs(left[output] - right[output]) <= 1e-4 * scale, output
        # The library's values are the principal plain-Python ones (binary64
        # against 40 digits: the b field counterterms cancel to a few 1e-6 at
        # MT ~ MW; a sheet shift moves a value by O(1)).
        for ours, plain in ((left, left_principal), (right, right_principal)):
            assert abs(ours[output] - plain[output]) <= 1e-4 * max(
                abs(plain[output]), 1e-12
            ), output
    # The source bodies jump there (the defect the reading removes).
    for parameter in moved:
        a, b = left_source[(parameter, 0)], right_source[(parameter, 0)]
        assert abs(a - b) > 1e-4 * max(abs(a), abs(b)), parameter


# ------------------------------------------------------- the reading's scope


def test_reading_recorded_for_the_checked_sources_only(models, loop_sm_ufo):
    """The "principal" reading belongs to the recorded sources (the shipped
    copies and UFOmodeldb's, the fixtures' sources here) and travels in their
    metadata; loop_sm, which has no sheet-shifted helper, has none; an
    explicit loop declaration keeps it."""

    from pyamplicol.loops.scalar_frontend import real_mass_logarithms
    from pyamplicol.loops.shipped_profiles import (
        REAL_MASS_LOGARITHMS_KEY,
        REAL_MASS_PRINCIPAL_SOURCE_DIGESTS,
        source_declarations_digest,
    )
    from pyamplicol.models.loop_declaration import with_loop_model_declaration

    for raw in models.values():
        assert source_declarations_digest(raw) in REAL_MASS_PRINCIPAL_SOURCE_DIGESTS
        assert raw.metadata[REAL_MASS_LOGARITHMS_KEY] == "principal"
        assert real_mass_logarithms(raw) == "principal"
    loop_sm = _raw(loop_sm_ufo, "default")
    assert REAL_MASS_LOGARITHMS_KEY not in loop_sm.metadata
    assert real_mass_logarithms(loop_sm) == "source"
    from pyamplicol.loops.shipped_profiles import shipped_loop_profile

    raw = models[("gmu", "default")]
    declared = with_loop_model_declaration(raw, shipped_loop_profile(raw).declaration)
    assert real_mass_logarithms(declared) == "principal"
    with pytest.raises(ValueError, match=REAL_MASS_LOGARITHMS_KEY):
        real_mass_logarithms(
            _replace(raw, metadata={**raw.metadata, REAL_MASS_LOGARITHMS_KEY: "?"})
        )


def _replace(raw, **changes):
    from dataclasses import replace

    return replace(raw, **changes)


# A user UFO whose closed form needs the shift at real masses: the
# subtracted equal-mass bubble B0(s) - B0(0) below threshold, s = MH^2 and
# m = MZ, written with MG5's reglogp of z^2 (``continued``) or with the
# principal logarithm of z (``direct``), beta = sqrt(4 m^2 / s - 1),
# z = (beta + i) / (beta - i); both equal the Feynman-parameter integral
# 2 - 2 beta atan(1 / beta) (in the continued form's range).
_BUBBLE_PARAMETERS = (
    ("ReviewBeta", "cmath.sqrt(4*MZ**2/MH**2-1)"),
    ("ReviewZ", "(ReviewBeta+complex(0,1))/(ReviewBeta-complex(0,1))"),
)
_BUBBLE = {
    "continued": "2+complex(0,1)*ReviewBeta*reglogp(ReviewZ**2)/2",
    "direct": "2+complex(0,1)*ReviewBeta*cmath.log(ReviewZ)",
}


def _bubble_model(root, style):
    """loop_sm with MG5's reglogp helper and the bubble as a CT parameter."""

    import ast
    import shutil
    from pathlib import Path

    import pyamplicol

    base = Path(pyamplicol.__file__).parent / "assets" / "models" / "ufo"
    library = (base / "loop_qcd_qed_sm" / "function_library.py").read_text()
    record = next(
        node
        for node in ast.parse(library).body
        if isinstance(node, ast.Assign) and node.targets[0].id == "reglogp"
    )
    target = root / style
    shutil.copytree(base / "loop_sm", target)
    with (target / "function_library.py").open("a") as handle:
        handle.write("\n" + ast.get_source_segment(library, record) + "\n")
    with (target / "parameters.py").open("a") as handle:
        for name, expression in _BUBBLE_PARAMETERS:
            handle.write(
                f"\n{name} = Parameter(name={name!r}, nature='internal', "
                f"type='complex', value={expression!r}, texname={name!r})\n"
            )
    with (target / "CT_parameters.py").open("a") as handle:
        handle.write(
            "\nReviewBubble = CTParameter(name='ReviewBubble', type='real', "
            f"value={{0: {_BUBBLE[style]!r}}}, texname='B')\n"
        )
    return _raw(target, "no_widths")


def test_user_closed_form_keeps_the_shift_unless_it_declares(loop_native, tmp_path):
    """A model without the reading is evaluated as written, shift included:
    the continued and the direct bubble equal the Feynman-parameter integral
    at MZ = 90, MH = 147 (s = 2.67 m^2, z^2 in the lower-left quadrant). Only a
    declared "principal" reading changes the continued form, to the principal
    logarithm's value."""

    from pyamplicol.loops.scalar_bindings import (
        NativeScalarBindings,
        prepare_scalar_bindings,
    )
    from pyamplicol.loops.shipped_profiles import REAL_MASS_LOGARITHMS_KEY

    card = {"MZ": "90", "MH": "147"}
    beta = math.sqrt(4 * 90.0**2 / 147.0**2 - 1)
    exact = 2 - 2 * beta * math.atan(1 / beta)
    principal = 2 - beta * (4 * math.atan(1 / beta) - 2 * math.pi) / 2

    def bubble(raw):
        plan = prepare_scalar_bindings(raw, [("ReviewBubble", 0)])
        state = NativeScalarBindings(
            plan,
            parameters={k: v for k, v in card.items() if k in plan.external_names},
            arithmetic="arbitrary",
            precision=40,
        )
        (row,) = state.values.to_decimal()
        return float(row[0])

    models = {style: _bubble_model(tmp_path, style) for style in _BUBBLE}
    for raw in models.values():
        assert REAL_MASS_LOGARITHMS_KEY not in raw.metadata
    continued, direct = bubble(models["continued"]), bubble(models["direct"])
    assert abs(continued - exact) <= 1e-14
    assert abs(direct - exact) <= 1e-14
    declared = {
        style: _replace(
            raw, metadata={**raw.metadata, REAL_MASS_LOGARITHMS_KEY: "principal"}
        )
        for style, raw in models.items()
    }
    assert abs(bubble(declared["continued"]) - principal) <= 1e-14
    assert abs(principal - exact) > 1
    assert abs(bubble(declared["direct"]) - exact) <= 1e-14
