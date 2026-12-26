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
    copies and UFOmodeldb's, the fixtures' sources here) by their sheet
    certificate, decided from their contents and stored nowhere; loop_sm,
    which has no sheet-shifted helper, has none; an explicit loop declaration
    keeps it; an invalid declared value is the typed refusal."""

    from pyamplicol.loops.scalar_frontend import real_mass_logarithms
    from pyamplicol.loops.shipped_profiles import (
        REAL_MASS_LOGARITHMS_KEY,
        REAL_MASS_PRINCIPAL_CERTIFICATES,
        real_mass_sheet_certificate,
        shipped_loop_profile,
    )
    from pyamplicol.loops.v2.refusals import LoopRequestUnsupportedValue
    from pyamplicol.models.loop_declaration import with_loop_model_declaration

    for raw in models.values():
        assert real_mass_sheet_certificate(raw) in REAL_MASS_PRINCIPAL_CERTIFICATES
        assert not [
            key for key in raw.metadata if key.startswith(REAL_MASS_LOGARITHMS_KEY)
        ]
        assert real_mass_logarithms(raw) == "principal"
    loop_sm = _raw(loop_sm_ufo, "default")
    assert real_mass_sheet_certificate(loop_sm) is None
    assert real_mass_logarithms(loop_sm) == "source"
    raw = models[("gmu", "default")]
    declared = with_loop_model_declaration(raw, shipped_loop_profile(raw).declaration)
    assert real_mass_logarithms(declared) == "principal"
    with pytest.raises(LoopRequestUnsupportedValue, match=REAL_MASS_LOGARITHMS_KEY):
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


# ------------------------------------------------ the inferred reading's guard


def _recorded_copy(root, name="loop_qcd_qed_sm"):
    import shutil
    from pathlib import Path

    import pyamplicol

    base = Path(pyamplicol.__file__).parent / "assets" / "models" / "ufo"
    target = root / name
    shutil.copytree(base / name, target)
    return target


def _bubble_value(raw, name, card):
    from pyamplicol.loops.scalar_bindings import (
        NativeScalarBindings,
        prepare_scalar_bindings,
    )

    plan = prepare_scalar_bindings(raw, [(name, 0)])
    state = NativeScalarBindings(
        plan,
        parameters={k: v for k, v in card.items() if k in plan.external_names},
        arithmetic="arbitrary",
        precision=40,
    )
    (row,) = state.values.to_decimal()
    return float(row[0])


# The reviewer's continued bubble in the electroweak model's own symbols.
_CONTINUED_B0 = (
    "2+complex(0,1)*cmath.sqrt(4*MZ**2/MH**2-1)*reglogp(((cmath.sqrt(4*MZ**2/"
    "MH**2-1)+complex(0,1))/(cmath.sqrt(4*MZ**2/MH**2-1)-complex(0,1)))**2)/2"
)


def test_inferred_reading_is_decided_by_the_contents(models, tmp_path):
    """Nothing stored authorises the inferred reading; the model's own
    contents decide it at every read. A sidecar whose reglogm is pointed at
    reglogp's record, a live UFO with a new alias of a shifted helper, a
    sidecar whose RGR2 counterterm is replaced by the continued B0 (every
    other record and all metadata kept) and an unrelated UFO carrying a
    private-looking reading entry are all read as written: the tampered RGR2
    gives the Feynman-parameter bubble 0.649406133310068 at MZ = 90,
    MH = 147, not the principal 2.869459345945523."""

    from pyamplicol.loops.scalar_frontend import real_mass_logarithms
    from pyamplicol.loops.shipped_profiles import (
        REAL_MASS_LOGARITHMS_KEY,
        real_mass_sheet_certificate,
        source_declarations_digest,
    )
    from pyamplicol.models.loop_import import raw_loop_model_from_dict

    raw = models[("alpha", "with_b_mass")]
    stale = {f"{REAL_MASS_LOGARITHMS_KEY}_source": source_declarations_digest(raw)}
    bindings = dict(raw.metadata["function_bindings"])
    bindings["reglogm"] = bindings["reglogp"]
    for extra in ({}, stale):
        metadata = {**raw.metadata, **extra, "function_bindings": bindings}
        repointed = raw_loop_model_from_dict(_replace(raw, metadata=metadata).to_dict())
        assert source_declarations_digest(repointed) == source_declarations_digest(raw)
        assert real_mass_logarithms(repointed) == "source"
        library = ScalarFunctionLibrary(repointed)
        parameters, body = library._bodies[library.helpers["reglogm"][0]]
        principal = library.lower(
            "(0.0 if z==0.0 else cmath.log(z))",
            locals={"z": parameters[0]},
            closed=True,
        )
        assert body != principal.value
    aliased = _recorded_copy(tmp_path)
    with (aliased / "function_library.py").open("a") as handle:
        handle.write("\nreglogx = reglogm\n")
    alias = _raw(aliased, "with_b_mass")
    assert (
        alias.metadata["function_bindings"]["reglogx"]
        == (alias.metadata["function_bindings"]["reglogm"])
    )
    # The alias is metadata: the copy keeps the declarations digest of the
    # shipped model (not the reference copy's ``raw``: the shipped one has
    # the CKM21 fix, loop-qcd-qed-sm-ckm21-goldstone-axial-v1).
    shipped = _raw(_recorded_copy(tmp_path / "shipped"), "with_b_mass")
    assert source_declarations_digest(alias) == source_declarations_digest(shipped)
    assert real_mass_logarithms(shipped) == "principal"
    assert real_mass_logarithms(alias) == "source"

    # The tampered counterterm, with every stored entry kept.
    payload = _replace(raw, metadata={**raw.metadata, **stale}).to_dict()
    for record in payload["collections"]["counterterm_parameters"]:
        if record["name"] == "RGR2":
            record["fields"]["value"] = {
                "kind": "laurent",
                "terms": [[0, _CONTINUED_B0]],
            }
    tampered = raw_loop_model_from_dict(payload)
    assert real_mass_sheet_certificate(tampered) != real_mass_sheet_certificate(raw)
    assert real_mass_logarithms(tampered) == "source"
    value = _bubble_value(tampered, "RGR2", {"MZ": "90", "MH": "147"})
    assert abs(value - 0.649406133310068) <= 1e-14

    # An unrelated UFO carrying the private-looking entry of a recorded digest.
    fake = _bubble_model(tmp_path / "fake", "continued")
    fake_dir = tmp_path / "fake" / "continued"
    with (fake_dir / "__init__.py").open("a") as handle:
        handle.write(
            f"\n{REAL_MASS_LOGARITHMS_KEY}_source = {stale[next(iter(stale))]!r}\n"
        )
    fake = _raw(fake_dir, "no_widths")
    assert real_mass_logarithms(fake) == "source"
    assert (
        abs(
            _bubble_value(fake, "ReviewBubble", {"MZ": "90", "MH": "147"})
            - 0.649406133310068
        )
        <= 1e-14
    )


def test_every_shipped_restriction_keeps_the_reading():
    """The certificate is invariant under exactly what a restriction card
    rewrites: every card of both shipped electroweak models (7 + 11) reads
    "principal" loaded at the card, after ``prepare_loop_restrictions`` with
    simplification off and on, and after the structural source repairs; the
    restriction moves nothing but the value and value_source of external
    parameters (G_mu's parallel_test card defines SMINPUTS 1 twice and is
    refused at the restriction, before any reading)."""

    from pathlib import Path

    import pyamplicol
    from pyamplicol.loops.covariant_model import repair_source_declarations
    from pyamplicol.loops.model_restrictions import prepare_loop_restrictions
    from pyamplicol.loops.scalar_frontend import real_mass_logarithms

    base = Path(pyamplicol.__file__).parent / "assets" / "models" / "ufo"
    cards = []
    for model in ("loop_qcd_qed_sm", "loop_qcd_qed_sm_Gmu"):
        for card in sorted((base / model).glob("restrict_*.dat")):
            name = card.stem[len("restrict_") :]
            cards.append((model, name))
            raw = _raw(base / model, name)
            assert real_mass_logarithms(raw) == "principal", (model, name)
            assert real_mass_logarithms(repair_source_declarations(raw)) == "principal"
            if (model, name) == ("loop_qcd_qed_sm_Gmu", "parallel_test"):
                from pyamplicol.models.source_refusals import (
                    ModelSourceUnsupported,
                )

                with pytest.raises(ModelSourceUnsupported) as refused:
                    prepare_loop_restrictions(raw, simplify=False)
                assert refused.value.key == "restriction-card-entries"
                continue
            for simplify in (False, True):
                derived = prepare_loop_restrictions(raw, simplify=simplify).derived
                assert real_mass_logarithms(derived) == "principal", (model, name)
                assert (
                    real_mass_logarithms(repair_source_declarations(derived))
                    == "principal"
                )
                moved = {
                    (collection, before["fields"].get("nature"), key)
                    for collection in raw.collections
                    for before, after in zip(
                        raw.collections[collection],
                        derived.collections[collection],
                        strict=True,
                    )
                    for key in set(before["fields"]) | set(after["fields"])
                    if before["fields"].get(key) != after["fields"].get(key)
                }
                assert moved <= {
                    ("parameters", "external", "value"),
                    ("parameters", "external", "value_source"),
                }, (model, name, moved)
    assert len(cards) == 18


def test_value_overrides_of_an_internal_expression_read_as_written():
    """The supported ``value_overrides`` route: the internal ``ee`` replaced by
    the continued bubble, spelled ``reglogp(...)`` or ``(reglogp)(...)``
    (one executed expression), is another model in both spellings: read as
    written, the Feynman-parameter value 0.6494061333100679 at MZ = 90,
    MH = 147."""

    from pathlib import Path

    import pyamplicol
    from pyamplicol.loops.scalar_frontend import real_mass_logarithms

    base = Path(pyamplicol.__file__).parent / "assets" / "models" / "ufo"
    shipped = _raw(base / "loop_qcd_qed_sm", "with_b_mass")
    (ee,) = [r["id"] for r in shipped.collections["parameters"] if r["name"] == "ee"]
    for spelling in ("reglogp", "(reglogp)"):
        expression = _CONTINUED_B0.replace("reglogp", spelling)
        raw = load_raw_loop_model(
            str(base / "loop_qcd_qed_sm"),
            restriction="with_b_mass",
            value_overrides={("parameters", ee): expression},
        )
        assert real_mass_logarithms(raw) == "source", spelling
        value = _bubble_value(raw, "ee", {"MZ": "90", "MH": "147"})
        assert abs(value - 0.6494061333100679) <= 1e-14, spelling


def test_rebind_keeps_the_real_mass_sheet(loop_native, tmp_path):
    """A lowered program is handed over only to a model read on the same
    sheet: a source / principal switch on otherwise identical models is
    refused in both directions (the program must be lowered again), and the
    fresh programs give the bubble of each reading: 0.649406133310068 (source,
    the Feynman-parameter value) and 2.869459345945523 (principal) at MZ = 90,
    MH = 147."""

    from pyamplicol.loops.scalar_bindings import (
        NativeScalarBindings,
        prepare_scalar_bindings,
    )
    from pyamplicol.loops.scalar_frontend import lower_scalar_program
    from pyamplicol.loops.shipped_profiles import REAL_MASS_LOGARITHMS_KEY

    source = _bubble_model(tmp_path, "continued")
    principal = _replace(
        source, metadata={**source.metadata, REAL_MASS_LOGARITHMS_KEY: "principal"}
    )

    def bubble(raw, program):
        plan = prepare_scalar_bindings(raw, [("ReviewBubble", 0)], program=program)
        state = NativeScalarBindings(
            plan,
            parameters={
                k: v
                for k, v in {"MZ": "90", "MH": "147"}.items()
                if k in plan.external_names
            },
            arithmetic="arbitrary",
            precision=40,
        )
        (row,) = state.values.to_decimal()
        return float(row[0])

    programs = {"source": lower_scalar_program(source)}
    programs["principal"] = lower_scalar_program(principal)
    for (a, raw_a), (_b, raw_b) in (
        (("source", source), ("principal", principal)),
        (("principal", principal), ("source", source)),
    ):
        with pytest.raises(ValueError, match="real-mass logarithm reading"):
            programs[a].library.rebind(raw_b)
        assert programs[a].library.raw is raw_a
    assert abs(bubble(source, programs["source"]) - 0.649406133310068) <= 1e-14
    assert abs(bubble(principal, programs["principal"]) - 2.869459345945523) <= 1e-14
    # The same sheet hands over (the restriction path).
    restricted = _replace(source, metadata={**source.metadata, "restriction": {}})
    programs["source"].library.rebind(restricted)
    assert programs["source"].library.raw is restricted


# --------------------------------------------------------- the declared key


@pytest.mark.parametrize("declared", [None, "bogus", "Principal"])
def test_declared_key_needs_one_of_the_two_readings(tmp_path, declared):
    """A present pyamplicol_real_mass_logarithms that is neither "principal"
    nor "source" (None included) is the typed refusal
    real-mass-logarithms-declaration: at import of a raw sidecar, and for a
    loop request on a UFO that declares it (the dry run's blocker and the
    generation error, not tree-only-model)."""

    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.api.errors import GenerationError
    from pyamplicol.config import resolve_config
    from pyamplicol.loops.shipped_profiles import REAL_MASS_LOGARITHMS_KEY
    from pyamplicol.loops.v2.refusals import (
        LoopRequestUnsupported,
        LoopRequestUnsupportedValue,
    )
    from pyamplicol.models.loop_import import raw_loop_model_from_dict

    key = "real-mass-logarithms-declaration"
    model = _recorded_copy(tmp_path, "loop_sm")
    raw = _raw(model, "default")
    payload = _replace(
        raw, metadata={**raw.metadata, REAL_MASS_LOGARITHMS_KEY: declared}
    ).to_dict()
    with pytest.raises(LoopRequestUnsupportedValue) as refused:
        raw_loop_model_from_dict(payload)
    assert refused.value.key == key
    assert REAL_MASS_LOGARITHMS_KEY in str(refused.value)

    with (model / "__init__.py").open("a") as handle:
        handle.write(f"\n{REAL_MASS_LOGARITHMS_KEY} = {declared!r}\n")
    output = tmp_path / "out"
    card = tmp_path / "card.toml"
    card.write_text(
        f"""
action = "generate"
[model]
source = "{model}"
cache_dir = "{tmp_path / "model-cache"}"
[process]
entries = [{{expression = "u u~ > e- e+", name = "p"}}]
loop_coupling_orders = ["QCD"]
coupling_order_policy = "minimal"
[loop]
r2_strategy = "model"
[generation]
output = "{output}"
emit_api_bundle = false
[generation.validation]
post_build_validation = false
"""
    )
    from pyamplicol.api.models import _compiled_model_from_payload
    from pyamplicol.models.loading import compile_model_source

    compiled = compile_model_source(
        str(model), restriction="default", cache_dir=tmp_path / "model-cache"
    )
    assert compiled.raw_loop_model is None
    assert compiled.capabilities["loop_model_import"]["refusal"]["key"] == key
    handle = _compiled_model_from_payload(compiled)
    processes = ProcessSet((ProcessRequest.parse("u u~ > e- e+", name="p"),))
    generator = Generator(resolve_config(card))
    plan = generator.plan(processes, model=handle)
    (blocker,) = plan.unsupported_features
    assert blocker.startswith(f"{key}: "), blocker
    assert REAL_MASS_LOGARITHMS_KEY in blocker
    with pytest.raises(GenerationError) as failed:
        generator.generate(processes, output, model=handle)
    assert isinstance(failed.value, LoopRequestUnsupported)
    assert failed.value.key == key
    assert not output.exists()


def test_declared_reading_is_read_through_import(tmp_path):
    """A UFO that declares the reading (a top-level variable of its package,
    like pyamplicol_loop) keeps it through import; "source" opts a recorded
    source out."""

    from pyamplicol.loops.scalar_frontend import real_mass_logarithms
    from pyamplicol.loops.shipped_profiles import REAL_MASS_LOGARITHMS_KEY

    model = _recorded_copy(tmp_path)
    with (model / "__init__.py").open("a") as handle:
        handle.write(f"\n{REAL_MASS_LOGARITHMS_KEY} = 'source'\n")
    raw = _raw(model, "with_b_mass")
    assert raw.metadata[REAL_MASS_LOGARITHMS_KEY] == "source"
    assert real_mass_logarithms(raw) == "source"


@pytest.mark.parametrize(
    "value",
    [
        "\nimport function_library\n{key} = function_library.reglogp\n",
        "\nimport function_library\n{key} = function_library\n",
        "\nimport function_library\nif True:\n    {key} = function_library.reglogp\n",
    ],
    ids=["callable", "module", "conditional-callable"],
)
def test_declared_callable_or_module_is_refused(tmp_path, value):
    """The loader keeps only plain metadata values, so a reading bound to a
    callable or a module would vanish before validation; the public key is
    read from the UFO package itself and refused typed
    (real-mass-logarithms-declaration) through import, the compiled model's
    record, the dry run and generation, on the shipped UFO."""

    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.api.errors import GenerationError
    from pyamplicol.api.models import _compiled_model_from_payload
    from pyamplicol.config import resolve_config
    from pyamplicol.loops.shipped_profiles import REAL_MASS_LOGARITHMS_KEY
    from pyamplicol.loops.v2.refusals import (
        LoopRequestUnsupported,
        LoopRequestUnsupportedValue,
    )
    from pyamplicol.models.loading import compile_model_source

    key = "real-mass-logarithms-declaration"
    model = _recorded_copy(tmp_path)
    with (model / "__init__.py").open("a") as handle:
        handle.write(value.format(key=REAL_MASS_LOGARITHMS_KEY))
    with pytest.raises(LoopRequestUnsupportedValue) as refused:
        _raw(model, "default")
    assert refused.value.key == key
    compiled = compile_model_source(
        str(model), restriction="default", cache_dir=tmp_path / "model-cache"
    )
    assert compiled.raw_loop_model is None
    assert compiled.capabilities["loop_model_import"]["refusal"]["key"] == key
    output = tmp_path / "out"
    card = tmp_path / "card.toml"
    card.write_text(
        f"""
action = "generate"
[model]
source = "{model}"
[process]
entries = [{{expression = "u u~ > e+ e-", name = "p"}}]
loop_coupling_orders = ["QED"]
coupling_order_policy = "minimal"
[loop]
r2_strategy = "model"
[loop.preparation]
fixed_parameters = {{WT = "0", WZ = "0", WW = "0", WH = "0"}}
[generation]
output = "{output}"
emit_api_bundle = false
[generation.validation]
post_build_validation = false
"""
    )
    handle = _compiled_model_from_payload(compiled)
    processes = ProcessSet((ProcessRequest.parse("u u~ > e+ e-", name="p"),))
    generator = Generator(resolve_config(card))
    (blocker,) = generator.plan(processes, model=handle).unsupported_features
    assert blocker.startswith(f"{key}: "), blocker
    with pytest.raises(GenerationError) as failed:
        generator.generate(processes, output, model=handle)
    assert isinstance(failed.value, LoopRequestUnsupported)
    assert failed.value.key == key
    assert not output.exists()


def test_declaration_is_the_package_attribute(tmp_path):
    """The declared reading is the package object's attribute at capture: a
    name assigned and then deleted is no declaration (the shipped reading
    stays), and a callable set on the module object is refused through
    ``capture_raw_loop_model`` like through the directory loader."""

    from ufo_model_loader.raw import imported_ufo_module

    from pyamplicol.loops.scalar_frontend import real_mass_logarithms
    from pyamplicol.loops.shipped_profiles import REAL_MASS_LOGARITHMS_KEY
    from pyamplicol.loops.v2.refusals import LoopRequestUnsupportedValue
    from pyamplicol.models.loop_import import capture_raw_loop_model

    deleted = _recorded_copy(tmp_path / "deleted")
    with (deleted / "__init__.py").open("a") as handle:
        handle.write(
            f"\nimport function_library\n{REAL_MASS_LOGARITHMS_KEY} = "
            f"function_library.reglogp\ndel {REAL_MASS_LOGARITHMS_KEY}\n"
        )
    raw = _raw(deleted, "with_b_mass")
    assert REAL_MASS_LOGARITHMS_KEY not in raw.metadata
    assert real_mass_logarithms(raw) == "principal"

    direct = _recorded_copy(tmp_path / "direct")
    with imported_ufo_module(direct) as module:
        assert real_mass_logarithms(capture_raw_loop_model(module)) == "principal"
        setattr(module, REAL_MASS_LOGARITHMS_KEY, module.function_library.reglogp)
        with pytest.raises(LoopRequestUnsupportedValue) as refused:
            capture_raw_loop_model(module)
    assert refused.value.key == "real-mass-logarithms-declaration"


def test_numeric_representations_of_external_values_keep_the_reading(loop_native):
    """Every numeric representation the loader writes for an external value
    (int, Decimal, Fraction as (p/q), and the str forms of a float and of a
    complex) is the same model: MT = ymt = 82 and MB = ymb = 4.7 given in each
    form read "principal" and give the same counterterms."""

    from decimal import Decimal as D
    from fractions import Fraction as F
    from pathlib import Path

    import pyamplicol
    from pyamplicol.loops.scalar_bindings import (
        NativeScalarBindings,
        prepare_scalar_bindings,
    )
    from pyamplicol.loops.scalar_frontend import real_mass_logarithms

    base = Path(pyamplicol.__file__).parent / "assets" / "models" / "ufo"
    shipped = _raw(base / "loop_qcd_qed_sm", "with_b_mass")
    ids = {
        r["name"]: r["id"]
        for r in shipped.collections["parameters"]
        if r["name"] in ("MT", "ymt", "MB", "ymb")
    }
    forms = {
        "int/Fraction": {"MT": 82, "ymt": 82, "MB": F(47, 10), "ymb": F(47, 10)},
        "Decimal": {"MT": D("82"), "ymt": D("82"), "MB": D("4.7"), "ymb": D("4.7")},
        "Fraction": {"MT": F(82, 1), "ymt": F(82), "MB": F(47, 10), "ymb": F(47, 10)},
        "str": {"MT": "82.0", "ymt": "(82/1)", "MB": "(47/10)", "ymb": "(47/10)"},
        "complex": {
            "MT": "complex(82,0)",
            "ymt": "complex(82.0,0.0)",
            "MB": "(47/10)",
            "ymb": "(47/10)",
        },
    }
    outputs = [("tWcft_UV_EW_R", 0), ("dMB_tMass_UV_EW", 0), ("dMB_tWcft_UV_EW_L", 0)]
    values = {}
    for label, form in forms.items():
        raw = load_raw_loop_model(
            str(base / "loop_qcd_qed_sm"),
            restriction="with_b_mass",
            value_overrides={("parameters", ids[n]): v for n, v in form.items()},
        )
        assert real_mass_logarithms(raw) == "principal", label
        plan = prepare_scalar_bindings(raw, outputs)
        state = NativeScalarBindings(
            plan, parameters={}, arithmetic="arbitrary", precision=40
        )
        values[label] = [
            complex(float(a), float(b)) for a, b in state.values.to_decimal()
        ]
    reference = values["int/Fraction"]
    for label, found in values.items():
        for a, b in zip(found, reference, strict=True):
            assert abs(a - b) <= 1e-30 * max(abs(b), 1e-300), label


def test_certificate_fixtures_are_the_shipped_declarations():
    """The repaired declarations the interpreter-independent test certifies
    on every CPython (``test_declaration_fingerprint.py``) are the shipped
    models' own, and their certificates the recorded ones."""

    import gzip
    import json
    from pathlib import Path

    import pyamplicol
    from pyamplicol._internal.declaration_fingerprint import sheet_certificate
    from pyamplicol.loops.covariant_model import repair_source_declarations
    from pyamplicol.loops.scalar_frontend import external_number
    from pyamplicol.loops.shipped_profiles import (
        REAL_MASS_PRINCIPAL_CERTIFICATES,
        _plain,
        real_mass_sheet_certificate,
    )

    base = Path(pyamplicol.__file__).parent / "assets" / "models" / "ufo"
    fixtures = (
        Path(__file__).resolve().parents[1] / "fixtures" / "loop" / "real_mass_sheet"
    )
    for model in ("loop_qcd_qed_sm", "loop_qcd_qed_sm_Gmu"):
        raw = _raw(base / model, "default")
        repaired = repair_source_declarations(raw)
        fresh = json.loads(
            json.dumps(
                {
                    "collections": _plain(repaired.collections),
                    "bindings": _plain(raw.metadata.get("function_bindings", {})),
                    "scope": _plain(raw.metadata.get("function_binding_scope")),
                },
                default=str,
            )
        )
        with gzip.open(fixtures / f"{model}.declarations.json.gz", "rt") as handle:
            stored = json.load(handle)
        assert stored == fresh, model
        certificate = sheet_certificate(
            stored["collections"],
            stored["bindings"],
            stored["scope"],
            numeric=lambda text: external_number(text) is not None,
        )
        assert certificate == real_mass_sheet_certificate(raw)
        assert certificate in REAL_MASS_PRINCIPAL_CERTIFICATES


# ------------------------------------- the certificate is the executed text

# dMB_tMass_UV_EW[0] at MT = ymt = 82, MB = ymb = 4.7 (inside the (W, b) window
# of the top counterterms): the principal reading of a recorded source, and the
# same model read as written.
_WINDOW = {"MT": "82", "ymt": "82", "MB": "4.7", "ymb": "4.7"}
_PRINCIPAL_DMB = -0.0027799038524706375
_SOURCE_DMB = -0.0016955697648319143


def _dmb(raw):
    return _bubble_value(raw, "dMB_tMass_UV_EW", _WINDOW)


def test_an_equivalent_literal_in_a_live_capture_is_another_model(tmp_path):
    """The reviewer's first counterexample: in a copy of the shipped UFO the
    literal 2.0 of t.counterterm[(1,0,0)][0] (tWcft_UV's finite part) is
    written 2.0000000000000000000000001 (the same binary64, another exact
    number). ``capture_raw_loop_model`` of the imported copy is another
    model, read as written; the untouched copy keeps the principal reading."""

    from ufo_model_loader.raw import imported_ufo_module

    from pyamplicol.loops.scalar_frontend import real_mass_logarithms
    from pyamplicol.loops.shipped_profiles import real_mass_sheet_certificate
    from pyamplicol.models.loop_import import capture_raw_loop_model

    literal = "2.0000000000000000000000001"
    with imported_ufo_module(_recorded_copy(tmp_path / "shipped")) as module:
        assert "(2.0*16.0" in module.particles.t.counterterm[(1, 0, 0)][0]
        shipped = capture_raw_loop_model(module)
    copy = _recorded_copy(tmp_path / "edited")
    source = copy / "CT_parameters.py"
    text = source.read_text()
    line = (
        "0:'cond(MT,0.0,-((G**2)/(2.0*16.0*cmath.pi**2))*CF*"
        "(4.0-3.0*reglog(MT**2/MU_R**2)))'"
    )
    assert text.count(line) == 1
    source.write_text(text.replace(line, line.replace("(2.0*16.0", f"({literal}*16.0")))
    with imported_ufo_module(copy) as module:
        assert f"({literal}*16.0" in module.particles.t.counterterm[(1, 0, 0)][0]
        edited = capture_raw_loop_model(module)
    assert real_mass_logarithms(shipped) == "principal"
    assert real_mass_logarithms(edited) == "source"
    assert real_mass_sheet_certificate(edited) != real_mass_sheet_certificate(shipped)
    assert abs(_dmb(shipped) - _PRINCIPAL_DMB) <= 1e-15
    assert abs(_dmb(edited) - _SOURCE_DMB) <= 1e-15


@pytest.mark.parametrize("edit", ["tf-literal", "parenthesised-reglogm"])
def test_an_equivalent_spelling_in_a_sidecar_is_another_model(tmp_path, edit):
    """The reviewer's other counterexamples, on the raw sidecar of the shipped
    UFO: TF's literal 0.5 written 0.50000000000000000000000001, and the
    executed reglogm body wrapped in redundant parentheses (which also drops
    it from the token-based rewrite set). Both are other models, read as
    written: the counterterm in the window is the source value."""

    from pyamplicol.loops.scalar_frontend import real_mass_logarithms
    from pyamplicol.models.loop_import import raw_loop_model_from_dict

    raw = _raw(_recorded_copy(tmp_path), "with_b_mass")
    assert real_mass_logarithms(raw) == "principal"
    assert abs(_dmb(raw) - _PRINCIPAL_DMB) <= 1e-15
    payload = raw.to_dict()
    if edit == "tf-literal":
        (record,) = (
            r for r in payload["collections"]["parameters"] if r["name"] == "TF"
        )
        assert record["fields"]["value"]["expression"] == "0.5"
        record["fields"]["value"]["expression"] = "0.50000000000000000000000001"
    else:
        index = payload["metadata"]["function_bindings"]["reglogm"]
        fields = payload["collections"]["functions"][index]["fields"]
        fields["expr"] = f"({fields['expr']})"
    edited = raw_loop_model_from_dict(payload)
    assert real_mass_logarithms(edited) == "source"
    assert abs(_dmb(edited) - _SOURCE_DMB) <= 1e-15


# ------------------------- an external value is a number as the lowering reads it

# Fullwidth digits (Unicode category Nd, no Python number).
_FULLWIDTH_12 = "".join(map(chr, (0xFF11, 0xFF12)))
_FULLWIDTH_82 = "".join(map(chr, (0xFF18, 0xFF12)))

# The corpus: number spellings (value by construction: real, imaginary) under
# wrappers the interpreter's parser takes as the same expression, and texts
# that are no number. Python's eval-mode parser refuses a leading space or
# tab (an indent), so those wrappers are no number.
_SPELLINGS = (
    ("82", 82, 0),
    ("82.0", 82, 0),
    ("82.", 82, 0),
    ("8_2.0", 82, 0),
    ("0x52", 82, 0),
    ("0o122", 82, 0),
    ("0b1010010", 82, 0),
    ("8.2e1", 82, 0),
    ("820E-1", 82, 0),
    ("+82", 82, 0),
    ("-82", -82, 0),
    ("--82", 82, 0),
    ("0", 0, 0),
    ("0.0", 0, 0),
    ("-0.0", 0, 0),
    ("0j", 0, 0),
    ("0.0j", 0, 0),
    ("2j", 0, 2),
    ("1_0j", 0, 10),
    ("(82/1)", 82, 0),
    ("(-1/2)", "-1/2", 0),
    ("(0x52/1_0)", "41/5", 0),
    ("164/2", 82, 0),
    ("80+2", 82, 0),
    ("complex(82,0)", 82, 0),
    ("complex(82,0,)", 82, 0),
    ("complex(82.0, 0.0)", 82, 0),
    ("complex(4.5,1)", "9/2", 1),
    ("complex(-(1/2),0)", "-1/2", 0),
    ("complex( 8_2 , 0x0 , )", 82, 0),
    ("4.70", "47/10", 0),
    (".5", "1/2", 0),
    ("1.32506980e+02", "6625349/50000", 0),
    ("0.0000116637", "116637/10000000000", 0),
    ("True", 1, 0),
)
_WRAPPERS = (
    ("{}", True),
    ("({})", True),
    ("(({}))", True),
    ("((({})))", True),
    ("{} ", True),
    (" {}", False),
    ("\t{}", False),
    ("{}\t", True),
    ("{}\r", True),
    ("{}\r\n", True),
    ("{}\n", True),
    ("\n{}", True),
    ("({}\r)", True),
    ("({}\n)", True),
    ("\f{}", True),
    ("{}\f", True),
    ("{} # c", True),
    ("({} # c\n)", True),
    ("{}  ", True),
    ("( {} )", True),
)
_NON_NUMBERS = (
    "",
    " ",
    "MT",
    "mt",
    "x0",
    "cmath.pi",
    "pi",
    "cmath.sqrt(2)",
    "reglog(1)",
    "complex(MT,0)",
    "complex(1,2,3)",
    _FULLWIDTH_12,
    _FULLWIDTH_82 + ".0",
    "082",
    "8__2.0",
    "82_",
    "0x",
    "1e",
    "(82/0)",
    "complex(1,(1/0))",
    "82 +",
    "+",
    "()",
    "[82]",
    "{82}",
    "'82'",
    "82;",
    "82\n83",
    "lambda: 82",
    "(82,)",
    "82 if MT else 0",
    "None",
    "abs",
    "1/MT",
    "MT*0",
)


def _corpus():
    from fractions import Fraction

    for spelling, real, imaginary in _SPELLINGS:
        value = (Fraction(real), Fraction(imaginary))
        for wrapper, parsed in _WRAPPERS:
            yield wrapper.format(spelling), value if parsed else None
    for text in _NON_NUMBERS:
        yield text, None


def test_an_external_value_is_a_number_exactly_as_the_lowering_reads_it():
    """The property, over 735 texts: ``external_number`` (the one reader of
    an external value) is the value the corpus was built with, whatever the
    wrapper the parser takes (parentheses, a trailing call comma, comments,
    spaces after the text, tabs, CR, CRLF, LF, form feeds), and None for a
    text the parser refuses or that needs a name, a non-rational constant or
    is infinite; the scalar front end's own lowering of every text gives the
    same verdict and the same number. Checked on CPython 3.11 to 3.14 with
    identical verdicts on each."""

    from symbolica import E

    from pyamplicol.loops.scalar_frontend import _constant_library, external_number

    library = _constant_library()
    corpus = list(_corpus())
    assert len(corpus) == 735
    for text, expected in corpus:
        found = external_number(text)
        assert found == expected, (text, found, expected)
        if found is not None:
            real, imaginary = found
            number = E(f"{real.numerator}/{real.denominator}") + E(
                f"{imaginary.numerator}/{imaginary.denominator}"
            ) * E("1i")
            assert library.lower(text, closed=True).value == number, text


def test_the_recorded_numbers_of_the_fixtures_are_the_lowering_s():
    """The verdicts the stdlib fingerprint test certifies the declaration
    fixtures with (``external_numbers.json``) are ``external_number``'s, for
    every external value text of the two fixtures."""

    import gzip
    import json
    from fractions import Fraction
    from pathlib import Path

    from pyamplicol.loops.scalar_frontend import external_number

    fixtures = (
        Path(__file__).resolve().parents[1] / "fixtures" / "loop" / "real_mass_sheet"
    )
    recorded = json.loads((fixtures / "external_numbers.json").read_text())["numbers"]
    texts = set()
    for model in ("loop_qcd_qed_sm", "loop_qcd_qed_sm_Gmu"):
        with gzip.open(fixtures / f"{model}.declarations.json.gz", "rt") as handle:
            payload = json.load(handle)
        texts.update(
            record["fields"]["value"]["expression"]
            for record in payload["collections"]["parameters"]
            if record["fields"].get("nature") == "external"
        )
    assert set(recorded) == texts
    for text, (real, imaginary) in recorded.items():
        assert external_number(text) == (Fraction(real), Fraction(imaginary)), text


def _shipped_with(overrides):
    from pathlib import Path

    import pyamplicol

    base = Path(pyamplicol.__file__).parent / "assets" / "models" / "ufo"
    shipped = _raw(base / "loop_qcd_qed_sm", "with_b_mass")
    ids = {r["name"]: r["id"] for r in shipped.collections["parameters"]}
    return load_raw_loop_model(
        str(base / "loop_qcd_qed_sm"),
        restriction="with_b_mass",
        value_overrides={("parameters", ids[n]): v for n, v in overrides.items()},
    )


@pytest.mark.parametrize(
    "spelling",
    ["82", "82.0", "82\r", "82\r\n", "(82.0)", "complex(82,0,)", "8_2.0", "0x52"],
)
def test_the_reviewers_spellings_keep_the_reading_through_value_overrides(spelling):
    """The supported ``value_overrides`` route on the shipped UFO
    (restriction with_b_mass): MT in each of the reviewer's spellings is the
    number 82, keeps the shipped certificate and the principal reading, and
    serves dMB_tMass_UV_EW[0] = -0.0027799038524706375 at MT = ymt = 82,
    MB = ymb = 4.7."""

    from pyamplicol.loops.scalar_frontend import real_mass_logarithms
    from pyamplicol.loops.shipped_profiles import real_mass_sheet_certificate

    raw = _shipped_with({"MT": spelling})
    reference = _shipped_with({"MT": "82"})
    assert real_mass_logarithms(raw) == "principal"
    assert real_mass_sheet_certificate(raw) == real_mass_sheet_certificate(reference)
    assert _dmb(raw) == pytest.approx(_PRINCIPAL_DMB, rel=1e-12, abs=0.0)


def test_an_imaginary_zero_width_is_the_zero_width():
    """WT = "0j" is the number 0, as WT = 0: the same certificate and
    reading, and the same counterterm in the window."""

    from pyamplicol.loops.scalar_frontend import real_mass_logarithms
    from pyamplicol.loops.shipped_profiles import real_mass_sheet_certificate

    imaginary, real = _shipped_with({"WT": "0j"}), _shipped_with({"WT": 0})
    assert real_mass_logarithms(imaginary) == "principal"
    assert real_mass_sheet_certificate(imaginary) == real_mass_sheet_certificate(real)
    assert _dmb(imaginary) == pytest.approx(_dmb(real), rel=1e-12, abs=0.0)
    assert _dmb(imaginary) == pytest.approx(_PRINCIPAL_DMB, rel=1e-12, abs=0.0)


def test_a_text_that_is_no_number_is_another_model():
    """An override the lowering does not read as a number (fullwidth digits,
    a leading zero, a name) is another model, read as written."""

    from pyamplicol.loops.scalar_frontend import real_mass_logarithms

    for spelling in (_FULLWIDTH_82, "082", "MW"):
        assert real_mass_logarithms(_shipped_with({"MT": spelling})) == "source"


@pytest.mark.parametrize("literal", ["82.0", "8_2.0", "(82.0)", "complex(82,0,)"])
def test_a_live_copy_with_another_spelling_of_mt_is_the_shipped_model(
    tmp_path, literal
):
    """Live copies of the shipped UFO that differ only in the spelling of
    the external MT: the shipped certificate and the principal reading, and
    the principal value in the window (a call, complex(82,0,), is a computed
    value the loader gives no exact input, so it is not evaluated at all)."""

    from ufo_model_loader.raw import imported_ufo_module

    from pyamplicol.loops.scalar_frontend import (
        external_number,
        real_mass_logarithms,
    )
    from pyamplicol.loops.shipped_profiles import real_mass_sheet_certificate
    from pyamplicol.models.loop_import import capture_raw_loop_model

    line = "               value = 172,\n               texname = '\\\\text{MT}',"
    copy = _recorded_copy(tmp_path / "copy")
    source = copy / "parameters.py"
    text = source.read_text()
    assert text.count(line) == 1
    source.write_text(text.replace(line, line.replace("172", literal)))
    with imported_ufo_module(copy) as module:
        assert module.parameters.MT.value == 82
        raw = capture_raw_loop_model(module)
    (mt,) = [r for r in raw.collections["parameters"] if r["name"] == "MT"]
    # The loader keeps a literal's text (8_2.0) and writes the value of other
    # spellings ((82.0) as 82.0, complex(82,0,) as complex(82.0,0.0)): a
    # number either way.
    assert external_number(mt["fields"]["value"]["expression"]) == (82, 0)
    with imported_ufo_module(_recorded_copy(tmp_path / "shipped")) as module:
        shipped = capture_raw_loop_model(module)
    assert real_mass_logarithms(raw) == "principal"
    assert real_mass_sheet_certificate(raw) == real_mass_sheet_certificate(shipped)
    if literal.startswith("complex"):
        # A call in the live source is a computed value: the loader certifies
        # no exact input for it, so its evaluation is refused (no value).
        with pytest.raises(ValueError, match="exact input unavailable"):
            _dmb(raw)
    else:
        assert _dmb(raw) == pytest.approx(_PRINCIPAL_DMB, rel=1e-12, abs=0.0)
