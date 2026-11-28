# SPDX-License-Identifier: 0BSD
"""The model domain of one-loop requests: typed refusals of what pyAmpliCol
cannot evaluate correctly, through import, the dry run and generation.

* ``cms-five-flavour-massive-b``: the complex-mass scheme on a recorded copy
  of the five-flavour electroweak models (their sheet certificates), for a
  request that evaluates their electroweak counterterms with a massive b.
  Their author states that these counterterms are not valid there
  (UFOmodeldb issue 2), and a measurement against Recola 2.3.0 agrees
  (u d~ > t b~ at MB = 4.5: the electroweak finite part off by 17 to 56 %,
  linearly in the widths). The QCD corrections alone, and the shipped
  default cards (massless b), stay served. The values and the run-time
  refusal: ``test_loop_cms_massive_b.py``.
* ``cms-model-helper``: the complex-mass scheme on a model binding a helper
  without a complex-mass continuation (``B0F``), whatever its body.
* ``model-helper``: a bound helper whose body is not certified as its exact
  source or cannot be lowered, named in the refusal.
* ``restriction-card-entries``: a restriction card assigning one SLHA entry
  two values (loop_qcd_qed_sm_Gmu's ``restrict_parallel_test.dat``).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.loop_fast

ASSETS = Path(__file__).resolve().parents[2] / "src" / "pyamplicol" / "assets"
UFO = ASSETS / "models" / "ufo"
KEY = "cms-five-flavour-massive-b"
FIVE_FLAVOUR = ("loop_qcd_qed_sm", "loop_qcd_qed_sm_Gmu")


def _copy(root: Path, name: str, target: str | None = None) -> Path:
    path = root / (target or name)
    shutil.copytree(UFO / name, path)
    return path


def _add_helper(model: Path, name: str, arguments: str, expression: str) -> None:
    with (model / "function_library.py").open("a") as handle:
        handle.write(
            f"\n{name} = Function(name = {name!r},\n"
            f"    arguments = {arguments},\n"
            f"    expression = {expression})\n"
        )


def _card(
    tmp_path: Path,
    model: Path | str,
    *,
    cms: bool,
    process: str = "u u~ > e- e+",
    corrections: str = '"QCD"',
    restriction: str | None = None,
    fixed: str = 'WT = "0", WZ = "0", WW = "0", WH = "0"',
    name: str | None = None,
) -> Path:
    mass_scheme = "complex-mass" if cms else "real-on-shell"
    scheme = f'[loop.model.scheme]\nmass_scheme = "{mass_scheme}"\n' if cms else ""
    if not isinstance(model, str) or model not in FIVE_FLAVOUR:
        # A copied UFO is no shipped model: its loop model is declared.
        scheme = f"""[loop.model]
loop_coupling_orders = [{corrections}]
uv_complete = true
model_r2_complete = true
[loop.model.scheme]
dimensional_regularization = "HV"
external_states = "physical-four-dimensional"
gamma5 = "source-UFO-four-dimensional-prescription"
renormalization = "source-UFO mass-dependent decoupling"
mass_scheme = "{mass_scheme}"
finite_restoration = "source-UFO-local-rules"
model_convention = "the source UFO's supplied QCD rules"
"""
    restricted = "" if restriction is None else f'restriction = "{restriction}"\n'
    card = tmp_path / (name or ("cms.toml" if cms else "real.toml"))
    card.write_text(
        f"""
action = "generate"
[model]
source = "{model}"
{restricted}cache_dir = "{tmp_path / "model-cache"}"
[process]
entries = [{{expression = "{process}", name = "p"}}]
loop_coupling_orders = [{corrections}]
coupling_order_policy = "minimal"
[loop]
r2_strategy = "model"
[loop.preparation]
fixed_parameters = {{{fixed}}}
{scheme}[generation]
output = "{tmp_path / "out"}"
emit_api_bundle = false
[generation.validation]
post_build_validation = false
"""
    )
    return card


def _handle(tmp_path: Path, model: Path | str, restriction: str = "default"):
    """The model compiled as the generation compiles it (the dry run does
    not compile an external source; the tree support check is deferred to
    the loop preparation, as for a loop run), as a public handle."""

    from pyamplicol.api.models import _compiled_model_from_payload
    from pyamplicol.models.loading import compile_model_source

    compiled = compile_model_source(
        str(model),
        restriction=restriction,
        cache_dir=tmp_path / "model-cache",
        require_supported=False,
    )
    return _compiled_model_from_payload(compiled)


def _blockers(card: Path, process: str, model=None) -> tuple[str, ...]:
    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.config import resolve_config

    processes = ProcessSet((ProcessRequest.parse(process, name="p"),))
    return (
        Generator(resolve_config(card))
        .plan(processes, model=model)
        .unsupported_features
    )


def _plan_and_generate(card: Path, process: str, key: str, model=None):
    """The dry run's single blocker starts with ``key``; generation raises
    the typed refusal of ``key`` and writes nothing. Returns the blocker."""

    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.api.errors import GenerationError
    from pyamplicol.config import resolve_config

    processes = ProcessSet((ProcessRequest.parse(process, name="p"),))
    generator = Generator(resolve_config(card))
    output = card.parent / "out"
    (blocker,) = generator.plan(processes, model=model).unsupported_features
    assert blocker.startswith(f"{key}: "), blocker
    with pytest.raises(GenerationError) as failed:
        generator.generate(processes, output, model=model)
    assert getattr(failed.value, "key", None) == key, failed.value
    assert not output.exists()
    return blocker


# ------------------------------------------------------- restriction cards


def test_conflicting_card_entries_are_two_values_of_one_address():
    from pyamplicol.models.source_refusals import conflicting_card_entries

    text = """
Block SMINPUTS
    1 0.00000000e+00
    1 1.32506980e+02 # aEWM1
    2 1.18000000e-01 # aS
    2 1.18d-1        # the same value again (Fortran exponent)
Block MASS # comment
    5 4.7
DECAY 25 4.07e-03
DECAY 25 0.0
Block yukawa
    5 4.7
"""
    assert conflicting_card_entries(text) == [
        ("SMINPUTS", ("1",), "0.00000000e+00", "1.32506980e+02"),
        ("DECAY", ("25",), "4.07e-03", "0.0"),
    ]
    assert conflicting_card_entries("Block MASS\n 5 4.7\n 6 173\n") == []


def test_only_the_gmu_parallel_test_card_assigns_an_entry_twice():
    from pyamplicol.models.source_refusals import conflicting_card_entries

    found = {
        (card.parent.name, card.name): conflicting_card_entries(card.read_text())
        for name in ("loop_sm", "loop_qcd_qed_sm", "loop_qcd_qed_sm_Gmu")
        for card in sorted((UFO / name).glob("restrict_*.dat"))
    }
    conflicting = {where: rows for where, rows in found.items() if rows}
    assert conflicting == {
        ("loop_qcd_qed_sm_Gmu", "restrict_parallel_test.dat"): [
            ("SMINPUTS", ("1",), "0.00000000e+00", "1.32506980e+02")
        ]
    }


def test_parallel_test_card_is_refused_typed_at_import_and_in_requests(tmp_path):
    """loop_qcd_qed_sm_Gmu's restrict_parallel_test.dat: the model import
    (the tree loader and the raw route) and a loop request on it are refused
    with ``restriction-card-entries``, naming the entry, before the loader's
    own untyped error."""

    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.config import resolve_config
    from pyamplicol.models.loading import compile_model_source
    from pyamplicol.models.loop_import import load_raw_loop_model
    from pyamplicol.models.source_refusals import ModelSourceUnsupported

    key = "restriction-card-entries"
    with pytest.raises(ModelSourceUnsupported) as refused:
        compile_model_source(
            "loop_qcd_qed_sm_Gmu", restriction="parallel_test", cache_dir=tmp_path
        )
    assert refused.value.key == key
    assert "SMINPUTS 1 = 0.00000000e+00 and 1.32506980e+02" in str(refused.value)
    # The raw route records the card and parses it where the restriction is
    # applied.
    raw = load_raw_loop_model(
        str(UFO / "loop_qcd_qed_sm_Gmu"), restriction="parallel_test"
    )
    from pyamplicol.loops.model_restrictions import prepare_loop_restrictions

    with pytest.raises(ModelSourceUnsupported) as raw_refused:
        prepare_loop_restrictions(raw)
    assert raw_refused.value.key == key

    # A loop request on it: the generation compiles the model first, which
    # raises the typed refusal before any handle or plan exists.
    card = _card(
        tmp_path,
        "loop_qcd_qed_sm_Gmu",
        cms=False,
        process="u u~ > e+ e-",
        corrections='"QED"',
        restriction="parallel_test",
    )
    generator = Generator(resolve_config(card))
    processes = ProcessSet((ProcessRequest.parse("u u~ > e+ e-", name="p"),))
    with pytest.raises(ModelSourceUnsupported) as request_refused:
        generator.generate(processes, tmp_path / "out")
    assert request_refused.value.key == key
    assert not (tmp_path / "out").exists()
    # The dry run, which compiles nothing, reads the card as text: its one
    # blocker is the typed refusal.
    (blocker,) = generator.plan(processes).unsupported_features
    assert blocker.startswith(f"{key}: ") and "SMINPUTS 1" in blocker


# --------------------------------------------------------------- helpers


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("'(lambda w: w)(x)'", "cannot be lowered"),
        ("'[x for _ in (1,)][0]'", "cannot be lowered"),
        ("'cmath.log(' + _piece", "is not certified"),
    ],
    ids=["lambda", "comprehension", "concatenated"],
)
def test_a_helper_without_a_lowerable_certified_body_is_refused_typed(
    tmp_path, expression, reason
):
    """A bound helper whose body cannot be lowered (lambda, comprehension) or
    is not certified as its exact source (built at import from a module-level
    name, like UFOmodeldb's new four-flavour B0F) is ``model-helper``, naming
    the helper: the library, the dry run and generation. The import itself
    keeps the model (its trees are unaffected)."""

    from pyamplicol.loops.scalar_frontend import ScalarFunctionLibrary
    from pyamplicol.loops.v2.refusals import LoopRequestUnsupportedValue
    from pyamplicol.models.loop_import import load_raw_loop_model

    model = _copy(tmp_path, "loop_sm")
    with (model / "function_library.py").open("a") as handle:
        handle.write("\n_piece = 'x)'\n")
    _add_helper(model, "review_helper", "('x',)", expression)
    raw = load_raw_loop_model(str(model), restriction="default")
    with pytest.raises(LoopRequestUnsupportedValue) as refused:
        ScalarFunctionLibrary(raw)
    assert refused.value.key == "model-helper"
    assert "'review_helper'" in str(refused.value) and reason in str(refused.value)
    handle = _handle(tmp_path, model)
    blocker = _plan_and_generate(
        _card(tmp_path, model, cms=False), "u u~ > e- e+", "model-helper", handle
    )
    assert "'review_helper'" in blocker


def test_a_model_binding_b0f_is_refused_in_the_complex_mass_scheme(tmp_path):
    """A model binding B0F (here a lowerable closed-form stand-in, like
    UFOmodeldb 60ee58bb's four-flavour one) is ``cms-model-helper`` in the
    complex-mass scheme, whatever the body: the transform, the dry run and
    generation; its real-mass dry run is not refused."""

    from pyamplicol.loops.model_cms import (
        ComplexMassSchemeUnsupported,
        complex_mass_scheme,
    )
    from pyamplicol.models.loop_import import load_raw_loop_model

    model = _copy(tmp_path, "loop_sm")
    _add_helper(model, "B0F", "('P','A','B')", "'cmath.log(A + B + P)'")
    raw = load_raw_loop_model(str(model), restriction="default")
    with pytest.raises(ComplexMassSchemeUnsupported) as refused:
        complex_mass_scheme(
            raw, fixed_parameters={"WT": "0", "WZ": "0", "WW": "0", "WH": "0"}
        )
    assert refused.value.key == "cms-model-helper"
    assert "B0F" in str(refused.value) and "trajectory" in str(refused.value)

    handle = _handle(tmp_path, model)
    blocker = _plan_and_generate(
        _card(tmp_path, model, cms=True), "u u~ > e- e+", "cms-model-helper", handle
    )
    assert "B0F" in blocker
    real = _card(tmp_path, model, cms=False)
    assert _blockers(real, "u u~ > e- e+", handle) == ()


# ------------------------------------------- five-flavour models, massive b


WIDTHS = {"WT": "0", "WZ": "2.49877", "WW": "2.09291", "WH": "0.00407468"}
PHYSICAL = 'WT = "0", WZ = "2.49877", WW = "2.09291", WH = "0.00407468"'


@pytest.mark.parametrize("model", FIVE_FLAVOUR)
def test_the_transform_records_the_bottom_masses_a_request_judges(model):
    """``five_flavour_bottom`` on the recorded copies: a massive b at the card
    (with_b_mass, MB = 4.5) is recorded; at the default card (MB = 0) only
    where MB stays adjustable at run time; a bottom mass fixed by the
    request to zero is not."""

    from pyamplicol.loops.model_cms import _Card, five_flavour_bottom
    from pyamplicol.models.loop_import import load_raw_loop_model

    massive = load_raw_loop_model(str(UFO / model), restriction="with_b_mass")
    assert five_flavour_bottom(massive, _Card(massive, WIDTHS), {"MB"}) == {"MB": "4.5"}
    assert five_flavour_bottom(massive, _Card(massive, WIDTHS), frozenset()) == {
        "MB": "4.5"
    }
    zero = {**WIDTHS, "MB": "0"}
    assert five_flavour_bottom(massive, _Card(massive, zero), {"MB"}) == {}
    default = load_raw_loop_model(str(UFO / model), restriction="default")
    card = _Card(default, WIDTHS)
    assert five_flavour_bottom(default, card, frozenset()) == {}
    assert five_flavour_bottom(default, card, {"MB"}) == {"MB": "0"}
    assert five_flavour_bottom(default, card, None) == {"MB": "0"}


def test_the_record_keys_on_the_recorded_sources_not_the_name(tmp_path):
    """A copy whose declarations differ from every recorded source (one
    helper expression edited) is not one of the copies the statement
    covers: nothing is recorded, whatever the model's name. loop_sm with a
    massive b is not recorded either."""

    from pyamplicol.loops.model_cms import _Card, five_flavour_bottom
    from pyamplicol.models.loop_import import load_raw_loop_model

    model = _copy(tmp_path, "loop_qcd_qed_sm_Gmu")
    library = model / "function_library.py"
    text = library.read_text()
    edited = text.replace(
        "expression = '(0.0 if z==0.0", "expression = '(0.0 if z==0", 1
    )
    assert edited != text
    library.write_text(edited)
    for path, restriction in ((model, "with_b_mass"), (UFO / "loop_sm", "default")):
        raw = load_raw_loop_model(str(path), restriction=restriction)
        assert five_flavour_bottom(raw, _Card(raw, WIDTHS), None) == {}


def _scheme_model(bottom, defaults=("MB",)):
    """A complex-mass compiled model's view as the request check reads it:
    the scheme record (``five_flavour_bottom`` = ``bottom``) and the
    adjustable external parameters."""

    from pyamplicol.loops.model_cms import BOTTOM_KEY, METADATA_KEY

    record = {"masses": {}, **({BOTTOM_KEY: bottom} if bottom else {})}
    return SimpleNamespace(
        source={"options": {METADATA_KEY: record}},
        raw_loop_model=SimpleNamespace(name="loop_qcd_qed_sm_Gmu_cms"),
        parameter_defaults={name: (0.0, 0.0) for name in defaults},
    )


@pytest.mark.parametrize(
    ("corrections", "refused"),
    [(("QCD",), False), (("QED",), True), (("QCD", "QED"), True)],
    ids=["QCD", "QED", "QCD+QED"],
)
def test_a_request_is_refused_only_with_the_electroweak_counterterms(
    corrections, refused
):
    """``require_complex_mass_bottom``: with MB = 4.5 recorded, a request
    whose corrections include an order other than the strong one (it
    evaluates the model's electroweak counterterms; a mixed request as a
    whole) is ``cms-five-flavour-massive-b``, the QCD corrections alone pass
    unchanged. A request fixing MB to zero passes in either case."""

    from pyamplicol.loops.model_cms import (
        ComplexMassSchemeUnsupported,
        require_complex_mass_bottom,
    )

    compiled = _scheme_model({"MB": "4.5"})
    if refused:
        with pytest.raises(ComplexMassSchemeUnsupported) as error:
            require_complex_mass_bottom(compiled, corrections, WIDTHS, "QCD")
        assert error.value.key == KEY
        message = str(error.value)
        assert "MB = 4.5" in message and "UFOmodeldb issue 2" in message
        assert "QCD corrections alone" in message
        assert "loop_qcd_qed_sm_Gmu_4FS" in message
    else:
        assert require_complex_mass_bottom(compiled, corrections, WIDTHS, "QCD") == (
            WIDTHS
        )
    zero = {**WIDTHS, "MB": "0"}
    assert require_complex_mass_bottom(compiled, corrections, zero, "QCD") == zero
    # An exact pair is read by its real part.
    pair = {**WIDTHS, "MB": ("0", "0")}
    assert require_complex_mass_bottom(compiled, corrections, pair, "QCD") == pair


def test_an_adjustable_massless_b_is_fixed_to_zero_and_refused_at_run_time():
    """A massless b that stays adjustable (the default card compiled without
    simplification) is fixed to zero by the preparation of an electroweak
    request, and its run-time refusal of a nonzero value is typed with the
    same key (``check_model_parameters``); zero is accepted. A QCD request
    leaves it adjustable; no record, no change."""

    from pyamplicol.loops.model_cms import (
        ComplexMassSchemeUnsupported,
        parameter_refusals,
        require_complex_mass_bottom,
    )
    from pyamplicol.loops.v2.assemble import check_model_parameters

    compiled = _scheme_model({"MB": "0"})
    fixed = require_complex_mass_bottom(compiled, ("QED",), WIDTHS, "QCD")
    assert fixed == {**WIDTHS, "MB": "0"}
    assert require_complex_mass_bottom(compiled, ("QCD",), WIDTHS, "QCD") == WIDTHS
    refusals = parameter_refusals(compiled, {"MB"})
    assert refusals == {"MB": KEY}
    assert parameter_refusals(compiled, set()) == {}
    externals = {"MB", "MT"}
    with pytest.raises(ComplexMassSchemeUnsupported) as refused:
        check_model_parameters({"MB": "4.7"}, externals, None, fixed, {"MB"}, refusals)
    assert refused.value.key == KEY and "'MB' = 4.7" in str(refused.value)
    assert check_model_parameters(
        {"MB": "0.0"}, externals, None, fixed, {"MB"}, refusals
    )
    # Without the record the same value is the generic, untyped refusal.
    with pytest.raises(ValueError, match="fixed to 0 at generation") as generic:
        check_model_parameters({"MB": "4.7"}, externals, None, fixed, {"MB"})
    assert getattr(generic.value, "key", None) is None
    # Every other model: nothing recorded, nothing fixed.
    other = _scheme_model({})
    assert require_complex_mass_bottom(other, ("QED",), WIDTHS, "QCD") == WIDTHS
    assert parameter_refusals(other, {"MB"}) == {}


@pytest.mark.parametrize("model", FIVE_FLAVOUR)
def test_massive_b_cms_requests_on_the_shipped_models_public_route(tmp_path, model):
    """The public route on the shipped models (restriction with_b_mass,
    MB = 4.5) in the complex-mass scheme at the physical widths:
    u d~ > t b~ with QED or QCD + QED corrections is refused by the dry run
    and generation; with the QCD corrections alone the dry run has no
    blocker (its value: ``test_loop_cms_massive_b.py``)."""

    handle = _handle(tmp_path, model, "with_b_mass")
    process = "u d~ > t b~"
    for corrections in ('"QED"', '"QCD", "QED"'):
        card = _card(
            tmp_path,
            model,
            cms=True,
            process=process,
            corrections=corrections,
            restriction="with_b_mass",
            fixed=PHYSICAL,
        )
        blocker = _plan_and_generate(card, process, KEY, handle)
        assert "MB = 4.5" in blocker and "QED" in blocker
    qcd = _card(
        tmp_path,
        model,
        cms=True,
        process=process,
        corrections='"QCD"',
        restriction="with_b_mass",
        fixed=PHYSICAL,
        name="qcd.toml",
    )
    assert _blockers(qcd, process, handle) == ()
    # Fixing the bottom mass to zero serves the electroweak request.
    zero = _card(
        tmp_path,
        model,
        cms=True,
        process=process,
        corrections='"QED"',
        restriction="with_b_mass",
        fixed=PHYSICAL + ', MB = "0"',
        name="zero.toml",
    )
    assert _blockers(zero, process, handle) == ()


@pytest.mark.parametrize("model", FIVE_FLAVOUR)
def test_the_shipped_default_cards_stay_served_in_the_complex_mass_scheme(
    tmp_path, model
):
    """The shipped default cards (MB = 0, removed by the restriction) of
    both models in the complex-mass scheme, the e+ e- > mu+ mu- [QED] class
    of the validated references: no blocker, and the scheme record carries
    no bottom entry (the derived model is unchanged)."""

    from pyamplicol.loops.model_cms import BOTTOM_KEY, complex_mass_model
    from pyamplicol.models.loading import compile_model_source

    compiled = compile_model_source(
        model, restriction="default", cache_dir=tmp_path / "model-cache"
    )
    assert "MB" not in compiled.parameter_defaults
    _transformed, scheme = complex_mass_model(
        compiled, fixed_parameters=WIDTHS, cache_dir=tmp_path / "cms-cache"
    )
    assert BOTTOM_KEY not in scheme.metadata()
    card = _card(
        tmp_path,
        model,
        cms=True,
        process="e+ e- > m+ m-",
        corrections='"QED"',
        restriction="default",
        fixed=PHYSICAL,
    )
    assert _blockers(card, "e+ e- > m+ m-") == ()


def test_the_shipped_complex_mass_example_stays_served():
    """The shipped example examples/loop_uux_ddxepem_generate.toml (G_mu
    default card, complex-mass scheme, QCD and QED corrections, MB fixed to
    zero; validated against Recola 2.3.0): its dry run has no blocker."""

    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.config import resolve_config
    from pyamplicol.models.loading import compile_model_source

    examples = Path(__file__).resolve().parents[2] / "examples"
    card = examples / "loop_uux_ddxepem_generate.toml"
    resolved = resolve_config(card)
    run = resolved.effective
    assert run.loop.model.scheme.mass_scheme == "complex-mass"
    # The dry run reads the configured cache; populate it as a generation does.
    compile_model_source(
        "loop_qcd_qed_sm_Gmu", restriction="default", cache_dir=run.model.cache_dir
    )
    processes = ProcessSet(
        (ProcessRequest.parse("u u~ > d d~ e+ e-", name="uux_ddxepem"),)
    )
    assert Generator(resolved).plan(processes).unsupported_features == ()
