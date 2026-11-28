# SPDX-License-Identifier: 0BSD
"""The complex-mass scheme with a massive b on the recorded five-flavour
electroweak models (``cms-five-flavour-massive-b``): what stays served, with
its value, and the run-time side of the refusal.

* u d~ > t b~ with the QCD corrections alone, on the shipped
  loop_qcd_qed_sm_Gmu (restriction with_b_mass, MB = 4.5) at the physical
  widths, is served and equals Recola 2.3.0 in its complex-mass scheme (the
  three points of ``udx_tbx_ew_mb``; measured to 8e-15). The same slice with
  the electroweak corrections is refused: there the model's electroweak
  counterterms are off Recola by 17 to 56 % in the finite part, linearly in
  the widths (MadLoop on the same model agrees with pyAmpliCol to 7e-12).
* A complex-mass artifact of the default card compiled without
  simplification (MB = 0, still a model parameter) with the electroweak
  corrections is generated with MB fixed to zero by the preparation, and a
  nonzero MB at run time is refused with the same key.

The dry-run and generation refusals and the default cards:
``test_loop_cms_model_domain.py``.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

pytestmark = pytest.mark.loop_physics

KEY = "cms-five-flavour-massive-b"
FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "loop"
    / "required"
    / "udx_tbx_ew_mb.json"
)
WIDTHS = {"WT": "0", "WZ": "2.49877", "WW": "2.09291", "WH": "0.00407468"}
# Recola 2.3.0 in its complex-mass scheme (collier 1.2.8), u d~ > t b~ at the
# three points of udx_tbx_ew_mb, MB = 4.5, MT = 173, the widths above, the
# QCD corrections of the QED^4 Born: (Born, NLO finite, 1/eps, 1/eps^2) per
# point, its finite mapped to pyAmpliCol's C_eps (NLO + pi^2/6 x 1/eps^2).
RECOLA_QCD = (
    (
        7.20306563958750885e-04,
        1.57340044642802668e-03,
        3.68001811282201862e-04,
        -3.60734968615405093e-05,
    ),
    (
        3.41525745386723339e-02,
        6.60049958009335663e-02,
        7.57874293850726265e-03,
        -1.71038673264801316e-03,
    ),
    (
        2.85533667086068166e-04,
        7.05145650872574165e-04,
        8.88562184602222066e-05,
        -1.42997417472975961e-05,
    ),
)
PI2_6 = 1.6449340668482264


def test_the_qcd_corrections_with_a_massive_b_are_served_and_equal_recola(
    tmp_path, loop_native
):
    """Served: the QCD virtual of u d~ > t b~ in the complex-mass scheme on
    the shipped G_mu model with MB = 4.5, as the QCD request and as the
    joint request selecting QCD^2 == 2, QED^2 == 4, equals Recola 2.3.0
    (complex-mass scheme) at the three points, Born and every Laurent
    coefficient, to 1e-12 relative (measured 8e-15; the reviewer 8.44e-15).
    Refused: the same slice with the QED corrections. About two minutes."""

    from pyamplicol.loops.model_cms import (
        ComplexMassSchemeUnsupported,
        complex_mass_model,
    )
    from pyamplicol.loops.v2.assemble import LoopSlice, SliceRequest
    from pyamplicol.models.loading import compile_model_source

    compiled = compile_model_source(
        "loop_qcd_qed_sm_Gmu",
        restriction="with_b_mass",
        cache_dir=tmp_path / "model-cache",
    )
    fixed = {"MB": "4.5", **WIDTHS}
    model, _scheme = complex_mass_model(
        compiled, fixed_parameters=fixed, cache_dir=tmp_path / "cms-cache"
    )
    fixed = {k: v for k, v in fixed.items() if k in model.parameter_defaults}

    with pytest.raises(ComplexMassSchemeUnsupported) as refused:
        LoopSlice.generate(
            model,
            SliceRequest(
                "u d~ > t b~",
                {"QCD": 0, "QED": 2},
                {"QCD": 0, "QED": 4},
                corrections=("QED",),
                fixed_parameters=fixed,
                scale_parameter="MU_R",
            ),
            loop_native,
        )
    assert refused.value.key == KEY and "MB = 4.5" in str(refused.value)

    # Served: the strong correction alone, and the reviewer's sector of the
    # joint request (QCD^2 == 2, QED^2 == 4: Born QED^2 x loop QCD^2 QED^2).
    requests = {
        "QCD": SliceRequest(
            "u d~ > t b~",
            {"QCD": 0, "QED": 2},
            {"QCD": 2, "QED": 2},
            corrections=("QCD",),
            fixed_parameters=fixed,
            scale_parameter="MU_R",
        ),
        "QCD^2==2,QED^2==4": SliceRequest(
            "u d~ > t b~",
            {"QCD": 0, "QED": 2},
            # The loop order the selection keeps (as the public route's
            # ``_selected_loop_orders`` keeps it).
            [{"QCD": 2, "QED": 2}],
            corrections=("QCD", "QED"),
            fixed_parameters=fixed,
            scale_parameter="MU_R",
            squared_orders=("QCD^2==2", "QED^2==4"),
        ),
    }
    for label, request in requests.items():
        served = LoopSlice.generate(model, request, loop_native)
        assert served.massive_b_guard is None, label
        assert served.fixed_parameters["MB"] == "4.5", label
        assert served.parameter_refusals == {}, label
        _assert_recola_qcd(served, model, fixed, label)


def _assert_recola_qcd(served, model, fixed, label):
    from pyamplicol.loops.v2.assemble import Precision
    from pyamplicol.loops.v2.plan_export import NativeExecutor

    reference = json.loads(FIXTURE.read_text())
    parameters = {
        "aS": "0.118",
        "Gf": "0.0000116639",
        "MZ": "91.188",
        "MW": "80.419",
        "MH": "125",
        "MT": "173",
    }
    parameters = {
        k: v
        for k, v in parameters.items()
        if k in model.parameter_defaults and k not in fixed
    }
    # The executor takes mu_R^2, exact decimals.
    scales = [str(Decimal(mu) ** 2) for mu in reference["mu_r"]]
    results = NativeExecutor(served, inputs="native", forward=False).evaluate(
        reference["points"],
        scales,
        parameters=parameters,
        precision=Precision.double_double(),
    )
    assert len(results) == len(RECOLA_QCD)
    for result, (born, nlo, single, double) in zip(results, RECOLA_QCD, strict=True):
        ((_sector, laurent),) = result.components["virtual"].items()
        finite, pole, pole2 = (complex(x).real for x in laurent.coefficients[:3])
        ours_born = sum(complex(b).real for b in result.born.values())
        assert ours_born == pytest.approx(born, rel=1e-12, abs=0.0), label
        assert finite == pytest.approx(nlo + PI2_6 * double, rel=1e-12, abs=0.0), label
        assert pole == pytest.approx(single, rel=1e-12, abs=0.0), label
        assert pole2 == pytest.approx(double, rel=1e-12, abs=0.0), label


def test_a_nonzero_bottom_mass_at_run_time_is_refused_typed(tmp_path):
    """The public route: e+ e- > m+ m- with the QED corrections in the
    complex-mass scheme on loop_qcd_qed_sm_Gmu's default card compiled
    without simplification (MB = 0 at the card, still a model parameter) is
    generated, with MB fixed to zero by the model preparation; a nonzero MB
    at run time (at load, or set later) is ``cms-five-flavour-massive-b``,
    zero is accepted."""

    from pyamplicol import Runtime
    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.config import resolve_config
    from pyamplicol.models.loading import compile_model_source

    output = tmp_path / "out"
    card = tmp_path / "card.toml"
    # Every other light mass the default card zeroes is fixed to zero, as the
    # simplified card has it (an adjustable lepton mass on a loop line is
    # another engine limit, ``fermion-sign``); MB is left adjustable.
    light = {name: "0" for name in ("MD", "MU", "MS", "MC", "Me", "MM", "MTA")}
    fixed = ", ".join(f'{k} = "{v}"' for k, v in {**WIDTHS, **light}.items())
    card.write_text(
        f"""
action = "generate"
[model]
source = "loop_qcd_qed_sm_Gmu"
restriction = "default"
simplify = false
cache_dir = "{tmp_path / "model-cache"}"
[process]
entries = [{{expression = "e+ e- > m+ m-", name = "p"}}]
loop_coupling_orders = ["QED"]
coupling_order_policy = "minimal"
[loop.preparation]
fixed_parameters = {{{fixed}}}
[loop.model.scheme]
mass_scheme = "complex-mass"
[generation]
output = "{output}"
emit_api_bundle = false
[generation.validation]
post_build_validation = false
"""
    )
    # The dry run reads the configured cache; populate it as a generation does.
    compiled = compile_model_source(
        "loop_qcd_qed_sm_Gmu",
        restriction="default",
        simplify=False,
        cache_dir=tmp_path / "model-cache",
    )
    assert compiled.parameter_defaults["MB"] == (0.0, 0.0)
    processes = ProcessSet((ProcessRequest.parse("e+ e- > m+ m-", name="p"),))
    generator = Generator(resolve_config(card))
    assert generator.plan(processes).unsupported_features == ()
    generator.generate(processes, output)

    with pytest.raises(ValueError) as at_load:
        Runtime.load(output, process="p", model_parameters={"MB": "4.7"})
    assert getattr(at_load.value, "key", None) == KEY, at_load.value
    assert "MB = 4.7" in str(at_load.value)
    runtime = Runtime.load(output, process="p", model_parameters={"MB": "0"})
    with pytest.raises(ValueError) as later:
        runtime.set_model_parameters({"MB": "4.7"})
    assert getattr(later.value, "key", None) == KEY, later.value
    runtime.set_model_parameters({"MB": "0.0"})


def _ee_card(tmp_path, name, source, output, *, restriction, fixed, cms=True):
    fixed_text = ", ".join(f'{k} = "{v}"' for k, v in fixed.items())
    restricted = "" if restriction is None else f'restriction = "{restriction}"\n'
    scheme = '[loop.model.scheme]\nmass_scheme = "complex-mass"\n' if cms else ""
    card = tmp_path / name
    card.write_text(
        f"""
action = "generate"
[model]
source = "{source}"
{restricted}cache_dir = "{tmp_path / "model-cache"}"
[process]
entries = [{{expression = "e+ e- > m+ m-", name = "p"}}]
loop_coupling_orders = ["QED"]
coupling_order_policy = "minimal"
[loop.preparation]
fixed_parameters = {{{fixed_text}}}
{scheme}[generation]
output = "{output}"
emit_api_bundle = false
[generation.validation]
post_build_validation = false
"""
    )
    return card


def test_a_saved_complex_mass_model_keeps_the_domain(tmp_path):
    """The reviewer's first reproduction, through the public API: stage 1
    generates e+ e- > m+ m- [QED] on loop_qcd_qed_sm_Gmu (with_b_mass) in the
    complex-mass scheme with MB fixed to zero (served); stage 2 uses stage
    1's untouched model/compiled-model.json as model.source at the model's
    MB = 4.5: the dry run and generation are refused, typed (it generated
    and evaluated, finite 0.002115620020103185). Stage 1's artifact refuses
    MB = 4.7 at load and when set later, typed; MB = 0 is served."""

    from pyamplicol import Runtime
    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.api.errors import GenerationError
    from pyamplicol.config import resolve_config
    from pyamplicol.models.loading import compile_model_source

    compile_model_source(
        "loop_qcd_qed_sm_Gmu",
        restriction="with_b_mass",
        cache_dir=tmp_path / "model-cache",
    )
    processes = ProcessSet((ProcessRequest.parse("e+ e- > m+ m-", name="p"),))
    first = tmp_path / "first"
    stage1 = _ee_card(
        tmp_path,
        "stage1.toml",
        "loop_qcd_qed_sm_Gmu",
        first,
        restriction="with_b_mass",
        fixed={**WIDTHS, "MB": "0"},
    )
    Generator(resolve_config(stage1)).generate(processes, first)
    saved = first / "model" / "compiled-model.json"
    stage2 = _ee_card(
        tmp_path,
        "stage2.toml",
        saved,
        tmp_path / "second",
        restriction=None,
        fixed=WIDTHS,
    )
    generator = Generator(resolve_config(stage2))
    (blocker,) = generator.plan(processes).unsupported_features
    assert blocker.startswith(f"{KEY}: ") and "MB = 4.5" in blocker, blocker
    with pytest.raises(GenerationError) as refused:
        generator.generate(processes, tmp_path / "second")
    assert getattr(refused.value, "key", None) == KEY
    assert not (tmp_path / "second").exists()

    with pytest.raises(ValueError) as at_load:
        Runtime.load(first, process="p", model_parameters={"MB": "4.7"})
    assert getattr(at_load.value, "key", None) == KEY, at_load.value
    runtime = Runtime.load(first, process="p", model_parameters={"MB": "0"})
    with pytest.raises(ValueError) as later:
        runtime.set_model_parameters({"MB": "4.7"})
    assert getattr(later.value, "key", None) == KEY, later.value


def test_an_artifact_written_before_this_check_is_refused_at_load(
    tmp_path, monkeypatch
):
    """An artifact written without this guard (as main wrote them: the guard
    is switched off for its generation here) of e+ e- > m+ m- [QED] on
    loop_qcd_qed_sm_Gmu (with_b_mass, MB = 4.5 adjustable) in the
    complex-mass scheme: the runtime recognises the case from what the
    artifact stores (its model, scheme, admitted pairs, corrections) and
    refuses the load at its MB = 4.5, typed; MB = 0 given at load is served,
    and setting MB = 4.5 later is refused."""

    from pyamplicol import Runtime
    from pyamplicol.api import Generator, ProcessRequest, ProcessSet
    from pyamplicol.config import resolve_config
    from pyamplicol.loops.v2 import assemble
    from pyamplicol.models.loading import compile_model_source

    compile_model_source(
        "loop_qcd_qed_sm_Gmu",
        restriction="with_b_mass",
        cache_dir=tmp_path / "model-cache",
    )
    output = tmp_path / "legacy"
    card = _ee_card(
        tmp_path,
        "legacy.toml",
        "loop_qcd_qed_sm_Gmu",
        output,
        restriction="with_b_mass",
        fixed=WIDTHS,
    )
    processes = ProcessSet((ProcessRequest.parse("e+ e- > m+ m-", name="p"),))
    with monkeypatch.context() as patch:
        patch.setattr(assemble, "request_massive_b_guard", lambda *a, **k: None)
        Generator(resolve_config(card)).generate(processes, output)
    with pytest.raises(ValueError) as at_load:
        Runtime.load(output, process="p")
    assert getattr(at_load.value, "key", None) == KEY, at_load.value
    assert "MB = 4.5" in str(at_load.value)
    runtime = Runtime.load(output, process="p", model_parameters={"MB": "0"})
    with pytest.raises(ValueError) as later:
        runtime.set_model_parameters({"MB": "4.5"})
    assert getattr(later.value, "key", None) == KEY, later.value
