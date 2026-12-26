# SPDX-License-Identifier: 0BSD
"""A lowered counterterm model keeps its source model's specialisation record.

``models.loading.lower_counterterm_vertices`` builds the tree model of a
counterterm program from a compiled model. It adds counterterm vertices,
couplings and parameters but simplifies no restriction, so the source's
specialisation guards, its record flag and its removed couplings are exactly
the lowered model's. Without them, a lowered model written and compiled
again was refused (``require_specialization_record``: "did not record what
restriction simplification specialises"), which failed 21 nightly tests of
``test_loop_v2_ct_recursion.py`` (``LoweredSource.source``).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

RECORD = ("specialization_record", "specialization_guards", "removed_couplings")


def _lowered(compiled, fixed=None):
    from pyamplicol.loops.compiler import prepare_loop_request_model
    from pyamplicol.loops.v2.ct_recursion import lower_model_counterterms

    prepared = prepare_loop_request_model(compiled, fixed_parameters=fixed)
    return lower_model_counterterms(
        compiled,
        prepared.counterterms.rules,
        fixed_parameters=prepared.structure.fixed_parameters,
    ).lowered.compiled


def _guarded_loop_sm(destination: Path) -> Path:
    """loop_sm whose u u~ A vertex gains GC_MTV = (MT - 173) ee ..., which the
    default card's MT = 173 makes vanish: restriction simplification removes
    it and records a specialisation guard."""

    import pyamplicol

    source = Path(pyamplicol.__file__).parent / "assets/models/ufo/loop_sm"
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__"))
    couplings = destination / "couplings.py"
    couplings.write_text(
        couplings.read_text() + "\nGC_MTV = Coupling(name = 'GC_MTV',\n"
        "    value = '(MT - 173.)*(ee*complex(0,1))/(sw*cmath.sqrt(2))',\n"
        "    order = {'QED':1})\n"
    )
    vertices = destination / "vertices.py"
    old = (
        "particles = [ P.u__tilde__, P.u, P.A ],\n"
        "              color = [ 'Identity(1,2)' ],\n"
        "              lorentz = [ L.FFV1 ],\n"
        "              couplings = {(0,0):C.GC_2})"
    )
    text = vertices.read_text()
    assert text.count(old) == 1
    vertices.write_text(
        text.replace(
            old,
            old.replace("[ L.FFV1 ]", "[ L.FFV1, L.FFV2 ]").replace(
                "{(0,0):C.GC_2}", "{(0,0):C.GC_2,(0,1):C.GC_MTV}"
            ),
        )
    )
    return destination


@pytest.mark.loop_physics
@pytest.mark.parametrize(
    "model,restriction,fixed",
    [
        ("loop_sm", "no_b_mass", {"MB": "0"}),
        ("loop_qcd_qed_sm", "default", None),
    ],
)
def test_lowering_keeps_the_specialisation_record(model, restriction, fixed, tmp_path):
    from pyamplicol.models.loading import compile_model_source

    compiled = compile_model_source(
        model, restriction=restriction, cache_dir=tmp_path / "cache"
    )
    assert compiled.specialization_record and compiled.removed_couplings
    lowered = _lowered(compiled, fixed)
    for name in RECORD:
        assert getattr(lowered, name) == getattr(compiled, name), name


@pytest.mark.loop_physics
def test_lowering_keeps_a_specialisation_guard(tmp_path):
    from pyamplicol.models.loading import compile_model_source

    compiled = compile_model_source(
        _guarded_loop_sm(tmp_path / "loop_sm_mtv"),
        cache_dir=tmp_path / "cache",
        require_supported=False,
    )
    (guard,) = compiled.specialization_guards
    assert "GC_MTV" in guard.subject
    lowered = _lowered(compiled)
    for name in RECORD:
        assert getattr(lowered, name) == getattr(compiled, name), name


@pytest.mark.loop_physics
def test_a_written_lowered_model_compiles_again(tmp_path):
    """The round trip of ``test_loop_v2_ct_recursion.LoweredSource.source``:
    the lowered loop_sm written and compiled again into a prepared model
    source, which loads."""

    from pyamplicol import ModelSource
    from pyamplicol.config import EvaluatorConfig
    from pyamplicol.models.loading import compile_model_source, load_compiled_model

    compiled = compile_model_source(
        "loop_sm", restriction="no_b_mass", cache_dir=tmp_path / "cache"
    )
    path = _lowered(compiled, {"MB": "0"}).write(
        tmp_path / "loop-sm-ct.pyamplicol-model.json"
    )
    assert load_compiled_model(path).specialization_record
    bundle = tmp_path / "loop-sm-ct.pyamplicol-model"
    ModelSource.from_path(path).compile(
        cache_dir=tmp_path / "cache-ct",
        prepared_output=bundle,
        evaluator=EvaluatorConfig(),
    )
    assert ModelSource.from_path(bundle).kind == "prepared"
