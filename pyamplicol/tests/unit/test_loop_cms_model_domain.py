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

import json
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


def test_the_import_reader_decides_what_is_one_entry_assigned_twice():
    """``restriction-card-entries`` is the import's own card reader's verdict
    (ufo-model-loader's ``ParamCard``): integer addresses (1 and 01 are one
    entry), DECAY tables whose channels are no block entries (two channels
    of equal branching fractions are two entries), an equal repeated value
    accepted."""

    from pyamplicol.models.source_refusals import conflicting_card_entry

    assert conflicting_card_entry("Block SMINPUTS\n 1 1.0\n 01 2.0\n")
    assert conflicting_card_entry("Block SMINPUTS\n 1 1.0\n 01 1.0\n") is None
    decays = "Block MASS\n 5 4.7\nDECAY 25 4.07e-03\n 0.5 2 1 -1\n 0.5 2 1 -3\n"
    assert conflicting_card_entry(decays) is None
    assert conflicting_card_entry("DECAY 25 4.07e-03\nDECAY 25 0.0\n")


def test_only_the_gmu_parallel_test_card_is_one_entry_assigned_twice():
    """Of every shipped restriction card of the three loop models only G_mu's
    parallel_test is refused (SMINPUTS 1 = 0.0 and 132.50698)."""

    from pyamplicol.models.source_refusals import conflicting_card_entry

    found = {
        (card.parent.name, card.name): conflicting_card_entry(card.read_text())
        for name in ("loop_sm", "loop_qcd_qed_sm", "loop_qcd_qed_sm_Gmu")
        for card in sorted((UFO / name).glob("restrict_*.dat"))
    }
    refused = {where for where, verdict in found.items() if verdict is not None}
    assert refused == {("loop_qcd_qed_sm_Gmu", "restrict_parallel_test.dat")}
    assert "sminputs (1,)" in found[refused.pop()]


@pytest.mark.parametrize("mode", ["compiled"])
def test_a_card_with_decay_tables_serves_tree_generation(tmp_path, mode):
    """A restriction card with a DECAY table of two equal-fraction channels
    (the reviewer's 0.5 2 1 -1 and 0.5 2 1 -3) is no conflict: the tree
    model compiles and the compiled tree dry run of e+ e- > mu+ mu- plans (the
    eager, recurrence and on-the-fly modes, and the automatic one that picks
    them, plan on a prepared kernel pack of the model instead)."""

    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.config import resolve_config
    from pyamplicol.models.loading import compile_model_source

    model = _copy(tmp_path, "sm")
    text = (model / "restrict_default.dat").read_text()
    line = "DECAY  25 6.38233934e-03 # WH\n"
    assert line in text
    (model / "restrict_decays.dat").write_text(
        text.replace(line, line + "      0.5   2   1  -1\n      0.5   2   1  -3\n")
    )
    compile_model_source(
        str(model), restriction="decays", cache_dir=tmp_path / "model-cache"
    )
    card = tmp_path / "tree.toml"
    card.write_text(
        f"""
action = "generate"
[model]
source = "{model}"
restriction = "decays"
cache_dir = "{tmp_path / "model-cache"}"
[process]
entries = [{{expression = "e+ e- > mu+ mu-", name = "p"}}]
[evaluator]
execution_mode = "{mode}"
[generation]
output = "{tmp_path / "out"}"
"""
    )
    processes = ProcessSet((ProcessRequest.parse("e+ e- > mu+ mu-", name="p"),))
    plan = Generator(resolve_config(card)).plan(processes)
    assert plan.unsupported_features == ()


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
    assert "sminputs (1,) is already define to 0.0" in str(refused.value)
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
    assert blocker.startswith(f"{key}: ") and "sminputs (1,)" in blocker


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


def _b0f_model(root: Path, use: str) -> Path:
    """loop_sm with a helper declared as B0F: ``use`` = "used" (a function
    named B0F, of value one, multiplying the pole part of the top field
    counterterm tWcft_UV, which g g > t t~ [QCD] evaluates; the tree model
    reads no pole part), "unused" (declared, read by nothing) or "alias"
    (``B0F = complexconjugate``: another function bound under the name)."""

    model = _copy(root, "loop_sm", f"loop_sm_{use}")
    if use == "alias":
        with (model / "function_library.py").open("a") as handle:
            handle.write("\nB0F = complexconjugate\n")
        return model
    _add_helper(model, "B0F", "('P','A','B')", "'1.0 + 0*(P + A + B)'")
    if use == "used":
        source = model / "CT_parameters.py"
        text = source.read_text()
        old = "value = {-1:'cond(MT,0.0,-((G**2)/(2.0*16.0*cmath.pi**2))*3.0*CF)',"
        assert text.count(old) == 1
        source.write_text(
            text.replace(
                old,
                "value = {-1:'cond(MT,0.0,-((G**2)/(2.0*16.0*cmath.pi**2))*3.0*CF"
                "*B0F(1,1,1))',",
            )
        )
    return model


def test_b0f_is_refused_where_it_is_used_in_the_complex_mass_scheme(tmp_path):
    """``cms-model-helper`` on use: a function declared B0F that the request
    evaluates (reached through the top field counterterm by the lowering's
    own dependencies) is refused under the complex-mass scheme, by the dry
    run and generation of g g > t t~ [QCD]; the real on-shell dry run is not
    refused."""

    model = _b0f_model(tmp_path, "used")
    handle = _handle(tmp_path, model)
    process = "g g > t t~"
    blocker = _plan_and_generate(
        _card(tmp_path, model, cms=True, process=process),
        process,
        "cms-model-helper",
        handle,
    )
    assert "B0F" in blocker and "trajectory" in blocker
    real = _card(tmp_path, model, cms=False, process=process)
    assert _blockers(real, process, handle) == ()


@pytest.mark.parametrize("process", ["u d~ > e+ ve", "u u~ > e- e+"])
def test_b0f_is_judged_on_the_selected_process(tmp_path, process):
    """The reviewer's second reproduction: on the same fixture (B0F through
    the top field counterterm alone), the complex-mass QCD dry runs of
    u d~ > e+ ve and u u~ > e- e+ plan: neither process's counterterms
    reach the top field counterterm (its value does not depend on B0F:
    ``test_loop_cms_content_oracle.py``)."""

    model = _b0f_model(tmp_path, "used")
    handle = _handle(tmp_path, model)
    card = _card(tmp_path, model, cms=True, process=process)
    assert _blockers(card, process, handle) == ()


@pytest.mark.parametrize("use", ["unused", "alias"])
def test_b0f_unused_or_only_a_name_is_served(tmp_path, use):
    """A B0F that no evaluated expression reaches, or another function bound
    under the name B0F (``B0F = complexconjugate``), refuses nothing: the
    complex-mass QCD dry run of g g > t t~ plans as on the unmodified
    model."""

    model = _b0f_model(tmp_path, use)
    handle = _handle(tmp_path, model)
    process = "g g > t t~"
    card = _card(tmp_path, model, cms=True, process=process)
    assert _blockers(card, process, handle) == ()


# ------------------------------------------- five-flavour models, massive b


WIDTHS = {"WT": "0", "WZ": "2.49877", "WW": "2.09291", "WH": "0.00407468"}
PHYSICAL = 'WT = "0", WZ = "2.49877", WW = "2.09291", WH = "0.00407468"'


@pytest.mark.parametrize("model", FIVE_FLAVOUR)
def test_the_family_is_recognised_in_sources_and_derived_models(model, tmp_path):
    """The five-flavour family is recognised by its executed declarations
    (``model_domain.family_fingerprint``): the source at every card and the
    complex-mass models derived from it at physical and zero widths; a copy
    that differs only in MB's TeX name is the same model; a copy with a
    changed counterterm coupling is another (read as written); loop_sm is
    not in it."""

    from pyamplicol.loops.model_cms import complex_mass_scheme
    from pyamplicol.loops.model_domain import in_five_flavour_family
    from pyamplicol.models.loop_import import load_raw_loop_model

    for restriction in ("default", "with_b_mass"):
        raw = load_raw_loop_model(str(UFO / model), restriction=restriction)
        assert in_five_flavour_family(raw), restriction
        names = {r["name"] for r in raw.collections["parameters"]}
        for widths in (WIDTHS, {key: "0" for key in WIDTHS}):
            fixed = {k: v for k, v in widths.items() if k in names}
            derived = complex_mass_scheme(raw, fixed_parameters=fixed).derived
            assert in_five_flavour_family(derived), (restriction, widths)
    texname = _copy(tmp_path, model, "texname")
    source = texname / "parameters.py"
    text = source.read_text()
    assert text.count("texname = '\\\\text{MB}'") == 1
    source.write_text(text.replace("texname = '\\\\text{MB}'", "texname = 'm_b'"))
    assert in_five_flavour_family(
        load_raw_loop_model(str(texname), restriction="with_b_mass")
    )
    physics = _copy(tmp_path, model, "physics")
    couplings = physics / "CT_couplings.py"
    text = couplings.read_text()
    old = "value = '2.0*G**3/(48.0*cmath.pi**2)'"
    assert text.count(old) == 1
    couplings.write_text(text.replace(old, "value = '3.0*G**3/(48.0*cmath.pi**2)'"))
    assert not in_five_flavour_family(
        load_raw_loop_model(str(physics), restriction="with_b_mass")
    )
    assert not in_five_flavour_family(
        load_raw_loop_model(str(UFO / "loop_sm"), restriction="default")
    )


COPIES = {
    # (model, copy) -> the fixture of its UFO directory (None: shipped). The
    # issue-1 patched copy is the shipped one without its CKM21 fix
    # (loop-qcd-qed-sm-ckm21-goldstone-axial-v1) and quark-Goldstone
    # counterterm fixes (loop-qcd-qed-sm-goldstone-counterterms-v1).
    ("loop_qcd_qed_sm", "shipped"): None,
    ("loop_qcd_qed_sm", "UFOmodeldb 6ca4b120 + issue-1 patch"): "loop_qcd_qed_sm_ufo",
    ("loop_qcd_qed_sm", "UFOmodeldb 60ee58bb"): "loop_qcd_qed_sm_ufodb_60ee58bb_ufo",
    ("loop_qcd_qed_sm", "UFOmodeldb 6ca4b120"): "loop_qcd_qed_sm_ufodb_unpatched_ufo",
    ("loop_qcd_qed_sm", "MG5_aMC download"): "loop_qcd_qed_sm_ufodb_unpatched_ufo",
    ("loop_qcd_qed_sm_Gmu", "shipped"): None,
    ("loop_qcd_qed_sm_Gmu", "UFOmodeldb 6ca4b120 + issue-1 patch"): "loop_gmu_ufo",
    ("loop_qcd_qed_sm_Gmu", "UFOmodeldb 60ee58bb"): "loop_gmu_ufodb_60ee58bb_ufo",
    ("loop_qcd_qed_sm_Gmu", "UFOmodeldb 6ca4b120"): "loop_gmu_ufodb_unpatched_ufo",
    ("loop_qcd_qed_sm_Gmu", "MG5_aMC download"): "loop_gmu_ufodb_unpatched_ufo",
}
# MG5_aMC's online database differs from UFOmodeldb 6ca4b120 in one R2
# coupling factor (``test_loop_v2_ufodb_models.py``).
MG5_FACTOR = "(2+2*cw**2 +40*cw**4 -4*cw**6)"
UFODB_FACTOR = "(1+2*cw**2 +40*cw**4 -4*cw**6)"


def _genuine_copy(request, tmp_path: Path, model: str, copy: str) -> Path:
    fixture = COPIES[(model, copy)]
    if fixture is None:
        return UFO / model
    path = Path(request.getfixturevalue(fixture))
    if copy != "MG5_aMC download":
        return path
    target = tmp_path / f"{model}-mg5"
    shutil.copytree(path, target, ignore=shutil.ignore_patterns("__pycache__", "*.pkl"))
    couplings = target / "CT_couplings.py"
    text = couplings.read_text(encoding="utf-8")
    assert text.count(UFODB_FACTOR) == 1
    couplings.write_text(text.replace(UFODB_FACTOR, MG5_FACTOR), encoding="utf-8")
    return target


def _with_scheme_record(raw, record):
    """``raw`` with its complex-mass record replaced by ``record`` (None:
    removed), every declaration unchanged."""

    from pyamplicol.models.loop_import import RawLoopModel

    payload = raw.to_dict()
    if record is None:
        payload["metadata"].pop("complex_mass_scheme")
    else:
        payload["metadata"]["complex_mass_scheme"] = record
    return RawLoopModel.from_dict(payload)


@pytest.mark.parametrize("model, copy", sorted(COPIES))
def test_the_ten_genuine_copies_are_recognised_by_their_declarations(
    request, tmp_path, model, copy
):
    """Each of the ten recorded copies is recognised, as its source and as
    every complex-mass model derived from it, by fixed structural rules on
    the declarations (``model_domain.TransformShape``): the fingerprint of
    the derived model at physical and zero widths is the source's, and it
    stays so whatever the derived model's stored transform record says
    (removed, or claiming another restriction one: the reviewer's ``ee``).
    On the stored-record rule a removed record left the pole masses in and
    a claimed one dropped ``ee``'s value: neither was recognised."""

    from pyamplicol.loops.model_cms import complex_mass_scheme
    from pyamplicol.loops.model_domain import (
        FIVE_FLAVOUR_FAMILY,
        family_fingerprint,
        in_five_flavour_family,
    )
    from pyamplicol.models.loop_import import load_raw_loop_model

    path = _genuine_copy(request, tmp_path, model, copy)
    raw = load_raw_loop_model(str(path), restriction="with_b_mass")
    source = family_fingerprint(raw)
    assert source in FIVE_FLAVOUR_FAMILY
    for widths in (WIDTHS, {key: "0" for key in WIDTHS}):
        derived = complex_mass_scheme(raw, fixed_parameters=widths).derived
        record = dict(derived.metadata["complex_mass_scheme"])
        claimed = {**record, "ones": [*record["ones"], "ee"]}
        for variant in (
            derived,
            _with_scheme_record(derived, None),
            _with_scheme_record(derived, claimed),
        ):
            assert family_fingerprint(variant) == source, (copy, widths)
            assert in_five_flavour_family(variant), (copy, widths)


def test_the_affected_set_is_read_from_the_declarations():
    """``affected_parameters``: the counterterm parameters the electroweak
    counterterms of the G_mu model bind and no strong one does, from its
    declarations alone: the b mass and field counterterms of the electroweak
    corrections are in it, the strong ones (the top field counterterm of the
    QCD correction, the strong coupling's) are not; loop_sm, which has no
    electroweak counterterm, has none."""

    from pyamplicol.loops.model_domain import affected_parameters
    from pyamplicol.models.loop_import import load_raw_loop_model

    raw = load_raw_loop_model(
        str(UFO / "loop_qcd_qed_sm_Gmu"), restriction="with_b_mass"
    )
    affected = affected_parameters(raw, "QCD")
    names = {r["name"] for r in raw.collections["counterterm_parameters"]}
    assert affected <= names
    assert {"dMB_bMass_UV_EW", "bWcft_UV_EW_L", "tMass_UV_EW"} <= affected
    assert not {"tWcft_UV", "GWcft_UV_b", "bWcft_UV"} & affected
    sm = load_raw_loop_model(str(UFO / "loop_sm"), restriction="default")
    assert affected_parameters(sm, "QCD") == frozenset()


def test_the_guard_reads_nothing_of_another_model(tmp_path):
    """Eligibility first: on a loop_sm-derived model with an independent b
    Yukawa (a YINPUT block), the full restriction, zero widths and the
    supported numeric override MB = '0x5', the complex-mass transform
    succeeds as on main, and the guard is None without reading MB."""

    from pyamplicol.loops.model_cms import complex_mass_scheme
    from pyamplicol.loops.model_domain import in_five_flavour_family
    from pyamplicol.models.loop_import import load_raw_loop_model

    model = _copy(tmp_path, "loop_sm", "loop_sm_yinput")
    source = model / "parameters.py"
    text = source.read_text()
    start = text.index("ymb = Parameter(")
    block = text[start : text.index(")", start) + 1]
    assert "lhablock = 'YUKAWA'" in block
    source.write_text(text.replace(block, block.replace("'YUKAWA'", "'YINPUT'")))
    raw = load_raw_loop_model(str(model), restriction="full")
    (mb,) = [r["id"] for r in raw.collections["parameters"] if r["name"] == "MB"]
    raw = load_raw_loop_model(
        str(model), restriction="full", value_overrides={("parameters", mb): "0x5"}
    )
    names = {r["name"] for r in raw.collections["parameters"]}
    zero = {k: "0" for k in ("WT", "WZ", "WW", "WH") if k in names}
    complex_mass_scheme(raw, fixed_parameters=zero)
    assert not in_five_flavour_family(raw)


@pytest.mark.parametrize("spelling", ["0x5", "5.0", "(10/2)", "4.5"])
def test_every_spelling_of_a_nonzero_bottom_mass_is_refused(spelling):
    """The guard reads the bottom mass with the scalar front end's lowering
    (``external_number``): every spelling of a nonzero mass is refused, every
    spelling of zero passes."""

    from pyamplicol.loops.model_cms import ComplexMassSchemeUnsupported
    from pyamplicol.loops.model_domain import MassiveBottomGuard

    raw = SimpleNamespace(name="loop_qcd_qed_sm_Gmu_cms")
    guard = MassiveBottomGuard(
        raw, "MB", ["dMB_bMass_UV_EW"], ["QED"], "'u d~ > t b~' "
    )
    with pytest.raises(ComplexMassSchemeUnsupported) as refused:
        guard.require({"MB": spelling}, {})
    assert refused.value.key == KEY and spelling in str(refused.value)
    for zero in ("0", "0.0", "(0/1)", "0x0", "complex(0,0)"):
        guard.require({"MB": zero}, {})
    guard.require({}, {"MB": (0.0, 0.0)})
    with pytest.raises(ComplexMassSchemeUnsupported):
        guard.require({}, {"MB": (4.5, 0.0)})


def _ud_card(tmp_path, model, corrections, *, fixed=PHYSICAL, squared=None, name):
    card = _card(
        tmp_path,
        model,
        cms=True,
        process="u d~ > t b~",
        corrections=corrections,
        restriction="with_b_mass",
        fixed=fixed,
        name=name,
    )
    if squared is not None:
        text = card.read_text().replace(
            'coupling_order_policy = "minimal"',
            'coupling_order_policy = "minimal"\nsquared_coupling_orders = '
            + json.dumps(squared),
        )
        card.write_text(text)
    return card


def test_the_listed_massive_b_refusal_states_the_rule_and_its_remedies():
    """The text every plan prints for the key: decided on the request's own
    counterterm content, at the dry run and generation, not at load."""

    from pyamplicol.loops.v2.refusals import LOOP_ADMISSION_REFUSALS

    (listed,) = [r for r in LOOP_ADMISSION_REFUSALS if r.key == KEY]
    assert "own counterterm content" in listed.feature
    assert "refused at the dry run and at generation" in listed.feature
    assert "nothing is decided at the load of an artifact" in listed.feature
    assert "Born / loop pairs" not in listed.feature
    for remedy in (
        "a massless b (the default restriction card, or the bottom mass fixed to zero)",
        "the QCD corrections alone",
        "the real on-shell scheme",
    ):
        assert remedy in listed.remedy


@pytest.mark.parametrize("model", FIVE_FLAVOUR)
def test_massive_b_requests_on_the_shipped_models_by_their_counterterms(
    tmp_path, model
):
    """The public route on the shipped models (with_b_mass, MB = 4.5) in the
    complex-mass scheme at the physical widths, u d~ > t b~: [QED] and the
    unfiltered [QCD, QED] are refused by the dry run and generation (their
    counterterms bind the affected set); [QCD], [QCD, QED] selecting only
    QCD^2 == 2, QED^2 == 4 (Born QED^2 x loop QCD^2 QED^2: no electroweak
    counterterm enters a tree of it) and [QED] at MB = 0 plan."""

    handle = _handle(tmp_path, model, "with_b_mass")
    process = "u d~ > t b~"
    for corrections in ('"QED"', '"QCD", "QED"'):
        card = _ud_card(tmp_path, model, corrections, name="refused.toml")
        blocker = _plan_and_generate(card, process, KEY, handle)
        assert "MB = 4.5" in blocker and "QED" in blocker
    served = {
        "qcd": _ud_card(tmp_path, model, '"QCD"', name="qcd.toml"),
        "sector": _ud_card(
            tmp_path,
            model,
            '"QCD", "QED"',
            squared=["QCD^2==2", "QED^2==4"],
            name="sector.toml",
        ),
        "zero": _ud_card(
            tmp_path, model, '"QED"', fixed=PHYSICAL + ', MB = "0"', name="zero.toml"
        ),
    }
    for label, card in served.items():
        assert _blockers(card, process, handle) == (), label


@pytest.mark.parametrize("corrections", ['"QED"', '"QCD", "QED"'])
def test_the_reviewers_gluon_row_is_served(tmp_path, corrections):
    """The reviewer's first reproduction: g g > g g with the electroweak
    corrections on the shipped G_mu model (with_b_mass, MB = 4.5) in the
    complex-mass scheme at the physical widths plans: no electroweak
    counterterm enters a tree of it (its electroweak part is exactly zero;
    the value does not move with the affected counterterms:
    ``test_loop_cms_content_oracle.py``)."""

    model = "loop_qcd_qed_sm_Gmu"
    handle = _handle(tmp_path, model, "with_b_mass")
    card = _card(
        tmp_path,
        model,
        cms=True,
        process="g g > g g",
        corrections=corrections,
        restriction="with_b_mass",
        fixed=PHYSICAL,
    )
    assert _blockers(card, "g g > g g", handle) == ()


def test_a_copy_differing_only_in_a_display_name_is_refused(tmp_path):
    """The reviewer's second reproduction: a source that differs from the
    shipped G_mu model only in MB's TeX name, u d~ > t b~ [QED] at MB = 4.5
    in the complex-mass scheme: refused by the dry run and generation (it
    served -0.000180386093897316956 against Recola's
    -0.00021612793415274806)."""

    model = _copy(tmp_path, "loop_qcd_qed_sm_Gmu", "gmu_texname")
    source = model / "parameters.py"
    text = source.read_text()
    source.write_text(text.replace("texname = '\\\\text{MB}'", "texname = 'm_b'"))
    handle = _handle(tmp_path, model, "with_b_mass")
    card = _card(
        tmp_path,
        model,
        cms=True,
        process="u d~ > t b~",
        corrections='"QED"',
        restriction="with_b_mass",
        fixed=PHYSICAL,
    )
    _plan_and_generate(card, "u d~ > t b~", KEY, handle)


@pytest.mark.parametrize("model", FIVE_FLAVOUR)
def test_the_shipped_default_cards_stay_served_in_the_complex_mass_scheme(
    tmp_path, model
):
    """The shipped default cards (MB = 0, removed by the restriction) of
    both models in the complex-mass scheme, the e+ e- > m+ m- [QED] class of
    the validated references: no blocker, and the scheme record of the
    transform is the same as without this guard (it writes nothing for it)."""

    from pyamplicol.loops.model_cms import complex_mass_model
    from pyamplicol.models.loading import compile_model_source

    compiled = compile_model_source(
        model, restriction="default", cache_dir=tmp_path / "model-cache"
    )
    assert "MB" not in compiled.parameter_defaults
    _transformed, scheme = complex_mass_model(
        compiled, fixed_parameters=WIDTHS, cache_dir=tmp_path / "cms-cache"
    )
    assert set(scheme.metadata()) == {
        "masses",
        "widths",
        "real",
        "internal_widths",
        "yukawas",
        "cms_parameter",
        "reglog_convention",
        "propagators",
        "ones",
        "lines",
    }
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


@pytest.mark.parametrize("spelling", ["0x5", "5.0", "(10/2)", "0x0"])
def test_an_eligible_copy_reads_its_overridden_bottom_mass_by_the_lowering(spelling):
    """On a recorded copy (G_mu, full restriction: no card) with the supported
    numeric override MB = '0x5', '5.0' or '(10/2)', the complex-mass
    transform succeeds (its card reader reads the value by the lowering; on
    main it evaluated the card itself and recursed on '0x5' and '(10/2)'),
    the derived model stays in the family, and the guard
    reads the mass with the scalar front end's lowering as nonzero (refused);
    '0x0' is zero."""

    from types import SimpleNamespace

    from pyamplicol.loops.model_cms import complex_mass_scheme
    from pyamplicol.loops.model_domain import MassiveBottomGuard, in_five_flavour_family
    from pyamplicol.models.loop_import import load_raw_loop_model

    path = str(UFO / "loop_qcd_qed_sm_Gmu")
    shipped = load_raw_loop_model(path, restriction="full")
    (mb,) = [r["id"] for r in shipped.collections["parameters"] if r["name"] == "MB"]
    raw = load_raw_loop_model(
        path, restriction="full", value_overrides={("parameters", mb): spelling}
    )
    assert in_five_flavour_family(raw)
    derived = complex_mass_scheme(raw, fixed_parameters=WIDTHS).derived
    assert in_five_flavour_family(derived)
    guard = MassiveBottomGuard(
        SimpleNamespace(name=derived.name), "MB", [], ["QED"], "the request "
    )
    found = guard.value({}, {}, derived)
    assert (found is None) == (spelling == "0x0"), found
