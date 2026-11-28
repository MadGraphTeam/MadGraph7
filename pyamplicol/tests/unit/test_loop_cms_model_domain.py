# SPDX-License-Identifier: 0BSD
"""The model domain of one-loop requests: typed refusals of what pyAmpliCol
cannot evaluate correctly, through import, the dry run and generation.

* ``cms-five-flavour-massive-b``: the complex-mass scheme on a recorded copy
  of the five-flavour electroweak models (their sheet certificates) with a
  bottom mass that is not fixed to zero. Their author states that these
  counterterms are not valid there (UFOmodeldb issue 2), and a measurement
  against Recola 2.3.0 agrees (u d~ > t b~ at MB = 4.5: the electroweak
  finite part off by 17 to 56 %, linearly in the widths).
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

import pytest

pytestmark = pytest.mark.loop_fast

ASSETS = Path(__file__).resolve().parents[2] / "src" / "pyamplicol" / "assets"
UFO = ASSETS / "models" / "ufo"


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


def _card(tmp_path: Path, model: Path | str, *, cms: bool, extra: str = "") -> Path:
    scheme = '[loop.model.scheme]\nmass_scheme = "complex-mass"\n' if cms else ""
    card = tmp_path / ("cms.toml" if cms else "real.toml")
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
[loop.preparation]
fixed_parameters = {{WT = "0", WZ = "0", WW = "0", WH = "0"{extra}}}
{scheme}[generation]
output = "{tmp_path / "out"}"
emit_api_bundle = false
[generation.validation]
post_build_validation = false
"""
    )
    return card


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

    card = tmp_path / "card.toml"
    card.write_text(
        f"""
action = "generate"
[model]
source = "loop_qcd_qed_sm_Gmu"
restriction = "parallel_test"
cache_dir = "{tmp_path / "model-cache"}"
[process]
entries = [{{expression = "u u~ > e+ e-", name = "p"}}]
loop_coupling_orders = ["QED"]
coupling_order_policy = "minimal"
[generation]
output = "{tmp_path / "out"}"
"""
    )
    generator = Generator(resolve_config(card))
    processes = ProcessSet((ProcessRequest.parse("u u~ > e+ e-", name="p"),))
    for action in (generator.plan, generator.generate):
        arguments = (
            (processes,) if action == generator.plan else (processes, tmp_path / "out")
        )
        with pytest.raises(ModelSourceUnsupported) as request_refused:
            action(*arguments)
        assert request_refused.value.key == key
    assert not (tmp_path / "out").exists()


# --------------------------------------------------------------- helpers


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("'(lambda w: w)(x)'", "cannot be lowered"),
        ("'[x for _ in (1,)][0]'", "cannot be lowered"),
        ("'cmath.log(' + 'x)'", "is not certified"),
    ],
    ids=["lambda", "comprehension", "concatenated"],
)
def test_a_helper_without_a_lowerable_certified_body_is_refused_typed(
    tmp_path, expression, reason
):
    """A bound helper whose body cannot be lowered (lambda, comprehension) or
    is not certified as its exact source (built by concatenation, like
    UFOmodeldb's new four-flavour B0F) is ``model-helper``, naming the helper:
    the library, the dry run and generation. The import itself keeps the
    model (its trees are unaffected)."""

    from pyamplicol.loops.scalar_frontend import ScalarFunctionLibrary
    from pyamplicol.loops.v2.refusals import LoopRequestUnsupportedValue
    from pyamplicol.models.loading import compile_model_source
    from pyamplicol.models.loop_import import load_raw_loop_model

    model = _copy(tmp_path, "loop_sm")
    _add_helper(model, "review_helper", "('x',)", expression)
    raw = load_raw_loop_model(str(model), restriction="default")
    with pytest.raises(LoopRequestUnsupportedValue) as refused:
        ScalarFunctionLibrary(raw)
    assert refused.value.key == "model-helper"
    assert "'review_helper'" in str(refused.value) and reason in str(refused.value)
    compiled = compile_model_source(
        str(model), restriction="default", cache_dir=tmp_path / "model-cache"
    )
    assert compiled.raw_loop_model is not None
    blocker = _plan_and_generate(
        _card(tmp_path, model, cms=False), "u u~ > e- e+", "model-helper"
    )
    assert "'review_helper'" in blocker


def test_a_model_binding_b0f_is_refused_in_the_complex_mass_scheme(tmp_path):
    """A model binding B0F (here a lowerable closed-form stand-in, like
    UFOmodeldb 60ee58bb's four-flavour one) is ``cms-model-helper`` in the
    complex-mass scheme, whatever the body: the transform, the dry run and
    generation; its real-mass dry run is not refused."""

    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.config import resolve_config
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

    blocker = _plan_and_generate(
        _card(tmp_path, model, cms=True), "u u~ > e- e+", "cms-model-helper"
    )
    assert "B0F" in blocker
    real = Generator(resolve_config(_card(tmp_path, model, cms=False)))
    processes = ProcessSet((ProcessRequest.parse("u u~ > e- e+", name="p"),))
    assert real.plan(processes).unsupported_features == ()


# ------------------------------------------- five-flavour models, massive b


@pytest.fixture(scope="module")
def gmu_raw():
    from pyamplicol.models.loop_import import load_raw_loop_model

    return {
        restriction: load_raw_loop_model(
            str(UFO / "loop_qcd_qed_sm_Gmu"), restriction=restriction
        )
        for restriction in ("default", "with_b_mass")
    }


WIDTHS = {"WT": "0", "WZ": "2.49877", "WW": "2.09291", "WH": "0.00407468"}


@pytest.mark.parametrize("restriction", ["with_b_mass", "default"])
@pytest.mark.parametrize("model", ["loop_qcd_qed_sm", "loop_qcd_qed_sm_Gmu"])
def test_five_flavour_models_with_a_massive_b_are_refused_in_cms(model, restriction):
    """The recorded five-flavour copies with a massive b at the card are
    ``cms-five-flavour-massive-b``; with the bottom mass fixed to zero, or at
    the default card (MB = 0), the check passes. A bottom mass that is zero at
    the card but adjustable at run time is refused."""

    from pyamplicol.loops.model_cms import (
        ComplexMassSchemeUnsupported,
        _Card,
        require_complex_mass_bottom,
    )
    from pyamplicol.models.loop_import import load_raw_loop_model

    raw = load_raw_loop_model(str(UFO / model), restriction=restriction)
    massive = restriction == "with_b_mass"
    card = _Card(raw, WIDTHS)
    if massive:
        with pytest.raises(ComplexMassSchemeUnsupported) as refused:
            require_complex_mass_bottom(raw, card, None)
        assert refused.value.key == "cms-five-flavour-massive-b"
        assert "MB" in str(refused.value) and "UFOmodeldb issue 2" in str(refused.value)
        assert "loop_qcd_qed_sm_Gmu_4FS" in str(refused.value)
        require_complex_mass_bottom(raw, _Card(raw, {**WIDTHS, "MB": "0"}), {"MB"})
    else:
        require_complex_mass_bottom(raw, card, None)
        require_complex_mass_bottom(raw, card, frozenset())
        with pytest.raises(ComplexMassSchemeUnsupported) as adjustable:
            require_complex_mass_bottom(raw, card, {"MB"})
        assert adjustable.value.key == "cms-five-flavour-massive-b"


def test_the_refusal_keys_on_the_recorded_sources_not_the_name(tmp_path):
    """A copy whose declarations differ from every recorded source (one
    counterterm expression edited) is not one of the copies the statement
    covers: the check does not key on the model's name. loop_sm with a
    massive b is not refused by it either."""

    from pyamplicol.loops.model_cms import _Card, require_complex_mass_bottom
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
        require_complex_mass_bottom(raw, _Card(raw, WIDTHS), None)


def test_massive_b_cms_request_on_the_shipped_gmu_model_is_refused(tmp_path):
    """The public route: u d~ > t b~ with EW corrections on the shipped
    loop_qcd_qed_sm_Gmu (restriction with_b_mass) in the complex-mass scheme
    is refused by the dry run and generation."""

    card = tmp_path / "card.toml"
    card.write_text(
        f"""
action = "generate"
[model]
source = "loop_qcd_qed_sm_Gmu"
restriction = "with_b_mass"
cache_dir = "{tmp_path / "model-cache"}"
[process]
entries = [{{expression = "u d~ > t b~", name = "p"}}]
loop_coupling_orders = ["QED"]
coupling_order_policy = "minimal"
[loop.preparation]
fixed_parameters = {{WT = "0", WZ = "2.49877", WW = "2.09291", WH = "0.00407468"}}
[loop.model.scheme]
mass_scheme = "complex-mass"
[generation]
output = "{tmp_path / "out"}"
emit_api_bundle = false
[generation.validation]
post_build_validation = false
"""
    )
    blocker = _plan_and_generate(card, "u d~ > t b~", "cms-five-flavour-massive-b")
    assert "MB" in blocker
