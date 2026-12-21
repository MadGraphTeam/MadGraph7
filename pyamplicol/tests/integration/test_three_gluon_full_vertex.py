# SPDX-License-Identifier: 0BSD
"""The complete Yang-Mills three-gluon vertex in every tree lowering.

The transverse (Berends-Giele) three-gluon current is exact only for
conserved parent gluon currents. A parent holding a coloured propagator with
a width (the top) or an external gluon with a non-transverse source (a
spin-correlation vector) is not conserved. Every tree lowering now uses the
complete form, in every execution mode and for every model; nothing selects
the transverse form.

References: MadGraph5_aMC 3.7.0 standalone ``sm`` at the built-in SM's
parameters (equal to the UFO sm's ``restrict_default``), at the points of
``_points`` (top width ``WT`` 1.4915 unless stated). For the spin source,
``g g > g g`` with leg 1's wavefunction replaced by the vector, at
``_SPIN_POINT`` (an independent colour-ordered four-gluon contraction gives
the same 16.741036958151188); a transverse vector is unchanged by the form of
the vertex.
"""

from __future__ import annotations

import math

import pytest

from pyamplicol import (
    CorrelatorConfig,
    Generator,
    ModelSource,
    ProcessRequest,
    ProcessSet,
    Runtime,
)
from pyamplicol.config import (
    ColorConfig,
    EvaluatorConfig,
    EvaluatorOptimizationConfig,
    GenerationConfig,
    GenerationValidationConfig,
    JITConfig,
    ModelConfig,
    ProcessConfig,
    RunConfig,
)

pytestmark = pytest.mark.loop_physics

_MODES = ("compiled", "eager", "recurrence", "on-the-fly")
_MASSES = {"t": 173.0, "t~": 173.0, "h": 125.0, "z": 91.188}
_FULL_TEMPLATE = "rusticol.recurrence-intrinsic.color-ordered-three-vector-full.v1"
_TRANSVERSE_TEMPLATE = "rusticol.recurrence-intrinsic.color-ordered-three-vector.v1"

# process: (coupling orders, MadGraph values at _points(process)).
_MADGRAPH = {
    "t t~ > u u~ g h": (
        {"QCD": 3, "QED": 1},
        (1.80352779072477e-08, 3.9070257963026326e-10, 2.529548532700622e-09),
    ),
    "t t~ > t t~ g h": (
        {"QCD": 3, "QED": 1},
        (3.8424693378090806e-07, 1.2764758447436553e-07, 5.446370196832699e-09),
    ),
    "t t~ > u u~ g z": (
        {"QCD": 3, "QED": 1},
        (1.9791161814332013e-08, 4.1968112575495207e-10, 3.008214020572505e-09),
    ),
    "t t~ > u u~ g g": (
        {"QCD": 4, "QED": 0},
        (8.040106967640433e-08, 2.332457778937243e-08, 1.3521995473609983e-08),
    ),
    # Controls: no non-conserved parent reaches a three-gluon vertex.
    "u d~ > c s~ g g": (
        {"QCD": 2, "QED": 2},
        (1.196860067054416e-08, 4.440593938242545e-09, 1.9836349334783771e-10),
    ),
    "g g > t t~ g": (
        {"QCD": 3, "QED": 0},
        (0.000105068833201773, 0.00018273980766868943, 0.005457438616834058),
    ),
}
# t t~ > u u~ g h at run-time top widths (WT x 0, 1/2, 2, 4), one artifact.
_MADGRAPH_WIDTHS = {
    0.0: (1.8035447971874936e-08, 3.9070351815275455e-10, 2.5295594626949567e-09),
    0.74575: (1.803540545521548e-08, 3.907032835216736e-10, 2.529556730186783e-09),
    1.4915: _MADGRAPH["t t~ > u u~ g h"][1],
    2.983: (1.8034767745533017e-08, 3.9069976409210413e-10, 2.5295157433312786e-09),
    5.966: (1.8032727581047564e-08, 3.906885023791751e-10, 2.5293845950580260e-09),
}
_HELICITY = "h:-1,-1,-1,+1,+1,+0"
_MADGRAPH_HELICITY = 9.350163097991282e-11
_SPIN_POINT = (
    (500, 0, 0, 500),
    (500, 0, 0, -500),
    (500, 300, 0, 400),
    (500, -300, 0, -400),
)
_SPIN_REFERENCES = {
    (1, 0, 0, 0): 16.741036958151188,
    (0.7, 0.2, -0.5, 0.4): 73.94564184022965,
    # A transverse vector: unchanged by the form of the vertex.
    (0, 0, 1, 0): 230.1311582041071,
}
_TRANSVERSE_SPIN = (0, 0, 1, 0)


def _points(process):
    from pyamplicol.generation.phase_space import massive_rambo_final_state

    legs = process.replace(">", "").split()
    masses = [_MASSES.get(leg, 0.0) for leg in legs]
    energy = 1500.0 if sum(masses) < 1200 else 2.0 * sum(masses)
    m1, m2 = masses[:2]
    p = math.sqrt((energy**2 - (m1 + m2) ** 2) * (energy**2 - (m1 - m2) ** 2)) / (
        2 * energy
    )
    return [
        [
            [math.hypot(p, m1), 0.0, 0.0, p],
            [math.hypot(p, m2), 0.0, 0.0, -p],
            *(
                list(momentum)
                for momentum in massive_rambo_final_state(
                    len(masses) - 2, sqrt_s=energy, masses=masses[2:], seed=seed
                )
            ),
        ]
        for seed in (5322, 193, 17302)
    ]


def _config(mode, orders=None):
    return RunConfig(
        action="generate",
        model=ModelConfig(cache=True),
        color=ColorConfig(accuracy="full"),
        process=(
            ProcessConfig(coupling_order_policy="explicit", max_coupling_orders=orders)
            if orders
            else ProcessConfig()
        ),
        generation=GenerationConfig(
            workers=1,
            emit_api_bundle=False,
            validation=GenerationValidationConfig(
                enabled=False, post_build_validation=False
            ),
        ),
        evaluator=EvaluatorConfig(
            execution_mode=mode,
            optimization=EvaluatorOptimizationConfig(cores=1),
            jit=JITConfig(optimization_level=0),
        ),
    )


def _values(artifact, points, **options):
    runtime = Runtime.load(artifact)
    return [complex(value).real for value in runtime.evaluate(points, **options)]


@pytest.fixture(autouse=True)
def _native():
    pytest.importorskip("pyamplicol._rusticol")


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("process", tuple(_MADGRAPH))
def test_every_mode_equals_madgraph(tmp_path, mode, process):
    orders, references = _MADGRAPH[process]
    Generator(_config(mode, orders)).generate(
        process, tmp_path / "artifact", model=ModelSource.built_in_sm()
    )
    values = _values(tmp_path / "artifact", _points(process))
    for value, reference in zip(values, references, strict=True):
        assert value == pytest.approx(reference, rel=5e-14, abs=0.0)


@pytest.mark.parametrize("mode", _MODES)
def test_a_selected_helicity_equals_madgraph(tmp_path, mode):
    # The transverse vertex was off here by a relative 6.4e-3, linear in the
    # width; the spin sum by a quadratic O(Gamma^2) term.
    process = "t t~ > u u~ g h"
    Generator(_config(mode, _MADGRAPH[process][0])).generate(
        process, tmp_path / "artifact", model=ModelSource.built_in_sm()
    )
    (value,) = _values(
        tmp_path / "artifact", _points(process)[:1], helicities=[_HELICITY]
    )
    assert value == pytest.approx(_MADGRAPH_HELICITY, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("mode", _MODES)
def test_one_artifact_equals_madgraph_at_every_run_time_width(tmp_path, mode, _models):
    # MadGraph's UFO sm (the built-in model fixes the top width): one
    # artifact, the width set at run time, equal to MadGraph at each width,
    # zero included; with the transverse vertex the error grew as Gamma^2.
    if "ufo-sm" not in _models:
        pytest.skip("MadGraph's UFO sm is unavailable")
    compiled_source, prepared_source, _pack = _models["ufo-sm"]
    process = "t t~ > u u~ g h"
    Generator(_config(mode, _MADGRAPH[process][0])).generate(
        process,
        tmp_path / "artifact",
        model=compiled_source if mode == "compiled" else prepared_source,
    )
    runtime = Runtime.load(tmp_path / "artifact")
    for width, references in _MADGRAPH_WIDTHS.items():
        runtime.set_model_parameters({"WT": width})
        values = [complex(value).real for value in runtime.evaluate(_points(process))]
        for value, reference in zip(values, references, strict=True):
            assert value == pytest.approx(reference, rel=5e-14, abs=0.0), width


@pytest.mark.parametrize("mode", _MODES)
def test_the_initial_tops_may_come_in_either_order(tmp_path, mode):
    base = "t t~ > u u~ g h"
    points = _points(base)
    Generator(_config(mode, _MADGRAPH[base][0])).generate(
        base, tmp_path / "base", model=ModelSource.built_in_sm()
    )
    Generator(_config(mode, _MADGRAPH[base][0])).generate(
        "t~ t > u u~ g h", tmp_path / "swapped", model=ModelSource.built_in_sm()
    )
    swapped = [[point[1], point[0], *point[2:]] for point in points]
    for value, other in zip(
        _values(tmp_path / "base", points),
        _values(tmp_path / "swapped", swapped),
        strict=True,
    ):
        assert other == pytest.approx(value, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("mode", _MODES)
def test_identical_final_quarks_may_be_exchanged(tmp_path, mode):
    # A gluon from the u line splits into two gluons that each carry a top
    # line: both parents of that three-gluon vertex are not conserved.
    process = "u u~ > t t~ t t~"
    Generator(_config(mode, {"QCD": 4, "QED": 0})).generate(
        process, tmp_path / "artifact", model=ModelSource.built_in_sm()
    )
    points = _points(process)
    exchanged = [
        [point[0], point[1], point[4], point[3], point[2], point[5]] for point in points
    ]
    for value, other in zip(
        _values(tmp_path / "artifact", points),
        _values(tmp_path / "artifact", exchanged),
        strict=True,
    ):
        assert other == pytest.approx(value, rel=1e-12, abs=0.0)


def _spin_values(artifact):
    runtime = Runtime.load(artifact)
    values = {}
    for vector in _SPIN_REFERENCES:
        runtime.set_spin_correlation_vectors({1: vector})
        values[vector] = float(
            runtime.evaluate_correlated((_SPIN_POINT,), precision=32)[0].real
        )
    return values


@pytest.fixture(scope="module")
def _models(tmp_path_factory, request):
    """The shipped built-in models, and MadGraph's UFO sm and loop_sm (their
    prepared packs prepared through the public API) when the source is
    available."""

    import platform
    from importlib import resources

    pytest.importorskip("pyamplicol._rusticol")
    architecture = "aarch64" if platform.machine() in ("arm64", "aarch64") else "x86_64"
    shipped = resources.files("pyamplicol.assets") / "prepared_models"
    models = {
        "built-in-sm": (
            ModelSource.built_in_sm(),
            ModelSource.built_in_sm(),
            shipped / f"built-in-sm-jit-o2-{architecture}.pyamplicol-model",
        ),
        "built-in-sm-heft": (
            ModelSource.built_in_sm_heft(),
            ModelSource.built_in_sm_heft(),
            shipped / f"built-in-sm-heft-jit-o2-{architecture}.pyamplicol-model",
        ),
    }
    try:
        madgraph = request.getfixturevalue("madgraph_source")
    except pytest.skip.Exception:
        return models
    root = tmp_path_factory.mktemp("ufo-packs")
    for name in ("sm", "loop_sm"):
        source = ModelSource.from_path(
            madgraph / "models" / name, restriction="default"
        )
        pack = root / f"{name}.pyamplicol-model"
        source.compile(
            use_cache=False, prepared_output=pack, evaluator=_config("eager").evaluator
        )
        models[f"ufo-{name}"] = (source, ModelSource.from_path(pack), pack)
    return models


_MODEL_NAMES = ("built-in-sm", "built-in-sm-heft", "ufo-sm", "ufo-loop_sm")


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("name", _MODEL_NAMES)
def test_the_spin_source_value_is_that_of_the_complete_vertex_in_every_model(
    tmp_path, mode, name, _models
):
    # The spin-source value tells the two forms apart: with the source
    # (1, 0, 0, 0) on leg 1 the transverse vertex gives 22.31, the complete
    # one 16.74; a transverse vector is the same in both. Every model gives
    # the complete form. The four requested modes all reach the spin
    # correlator through one effective path, the compiled correlator, so this
    # test checks that path four times and not four different lowerings (the
    # value tests above check each mode's own lowering). The UFO models'
    # couplings may differ from the built-in ones, so they are compared through
    # the ratio to the transverse vector, which the coupling cancels from.
    if name not in _models:
        pytest.skip(f"{name}: MadGraph's models are unavailable")
    compiled_source, prepared_source, _pack = _models[name]
    model = compiled_source if mode == "compiled" else prepared_source
    configuration = RunConfig(
        action="generate",
        color=ColorConfig(accuracy="full"),
        generation=_config(mode).generation,
        evaluator=_config(mode).evaluator,
    )
    Generator(configuration).generate(
        ProcessSet(requests=(ProcessRequest.parse("g g > g g", name="gg"),)),
        tmp_path / "artifact",
        model=model,
        correlators=CorrelatorConfig(spin_correlations=((1,),)),
    )
    values = _spin_values(tmp_path / "artifact")
    for vector, reference in _SPIN_REFERENCES.items():
        expected_ratio = reference / _SPIN_REFERENCES[_TRANSVERSE_SPIN]
        ratio = values[vector] / values[_TRANSVERSE_SPIN]
        assert ratio == pytest.approx(expected_ratio, rel=1e-12, abs=0.0), vector
        if name.startswith("built-in"):
            assert values[vector] == pytest.approx(reference, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("name", _MODEL_NAMES)
def test_every_prepared_pack_binds_the_complete_vertex(name, _models):
    # The recurrence binds each prepared three-gluon kernel to the native
    # intrinsic it is exactly equal to: the complete form, never the
    # transverse one, in every pack (the shipped built-in ones included).
    from pyamplicol.models.loading import load_compiled_model
    from pyamplicol.models.prepared import _thaw_json

    if name not in _models:
        pytest.skip(f"{name}: MadGraph's models are unavailable")
    *_sources, pack = _models[name]
    kernel_pack = load_compiled_model(pack).prepared_bundle.kernel_pack
    catalog = _thaw_json(kernel_pack.recurrence_direct_template)
    templates = {
        template["payload_binding"].get("runtime_template")
        for template in catalog["templates"]
    }
    assert _FULL_TEMPLATE in templates
    assert _TRANSVERSE_TEMPLATE not in templates


def _dot_products(expression, kinematic):
    """The sums an unexpanded expression multiplies (its dot products and
    momentum differences), each up to sign, among those of kinematic
    symbols. A sum of all four families (currents l, r, momenta p, q) is the
    component itself under a coupling, not one of its factors."""

    from symbolica import AtomType

    found = set()

    def visit(atom, top):
        kind = atom.get_type()
        if kind == AtomType.Add and not top:
            names = {symbol.to_canonical_string() for symbol in atom.get_all_symbols()}
            families = {name.rsplit("::", 1)[-1][0] for name in names & kinematic}
            if names & kinematic and len(families) < 4:
                found.add(
                    min(
                        atom.expand().to_canonical_string(),
                        (-atom).expand().to_canonical_string(),
                    )
                )
        if kind in (AtomType.Add, AtomType.Mul, AtomType.Pow):
            for child in atom:
                visit(child, False)

    visit(expression, True)
    return found


def test_the_three_forms_compute_one_expression(_models, request):
    # The UFO compiler's kernel, the built-in kernel and the recurrence's
    # native intrinsic (its exact witness) compute one expression, from the
    # same three dot products: (l.r)(p - q) + (l.(p + 2q)) r - (r.(2p + q)) l,
    # with p, q the momenta of the parents l, r. Each equals a coupling times
    # it exactly and is built from exactly its sums, so the three cannot
    # drift apart. (The native intrinsic is held to the witness bit for bit
    # by its own tests.)
    from symbolica import E, Replacement, S

    from pyamplicol.models.builtin.expressions import _expr_three_vector_current
    from pyamplicol.models.recurrence_direct_intrinsics import (
        _WITNESSES,
        FULL_YANG_MILLS_THREE_VECTOR_TEMPLATE,
    )

    lj, rj, p, q = ([S(f"{name}{i}") for i in range(4)] for name in "lrpq")
    kinematic = {f"{name}{i}" for name in "lrpq" for i in range(4)}
    kinematic |= {S(name).to_canonical_string() for name in kinematic}

    def dot(a, b):
        return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]

    left_weight = [p[i] + 2 * q[i] for i in range(4)]
    right_weight = [2 * p[i] + q[i] for i in range(4)]
    canonical = [
        dot(lj, rj) * (p[mu] - q[mu])
        + dot(lj, left_weight) * rj[mu]
        - dot(rj, right_weight) * lj[mu]
        for mu in range(4)
    ]
    witness = next(
        item
        for item in _WITNESSES
        if item.runtime_template == FULL_YANG_MILLS_THREE_VECTOR_TEMPLATE
    )
    forms = {
        "built-in": list(
            _expr_three_vector_current(tuple(lj), tuple(p), tuple(rj), tuple(q))
        ),
        "intrinsic witness": [E(text) for text in witness.expressions],
    }
    try:
        madgraph = request.getfixturevalue("madgraph_source")
    except pytest.skip.Exception:
        madgraph = None
    if madgraph is not None:
        from pyamplicol._internal.physics.symbols import symbols
        from pyamplicol.models.loading import compile_model_source

        compiled = compile_model_source(
            madgraph / "models" / "sm", restriction="default", use_cache=False
        )
        (kernel, *_others) = (
            kernel
            for kernel in compiled.ir.oriented_kernels
            if kernel.particles == ("g", "g", "g")
        )
        model_symbols = symbols.model(compiled.name)
        kind = kernel.kind
        renaming = [
            Replacement(getter(kind, side, i), target[i])
            for getter, side, target in (
                (model_symbols.kernel_component, "left", lj),
                (model_symbols.kernel_component, "right", rj),
                (model_symbols.kernel_momentum, "left", p),
                (model_symbols.kernel_momentum, "right", q),
            )
            for i in range(4)
        ]
        forms["UFO compiler"] = [
            E(text).replace_multiple(renaming) for text in kernel.component_expressions
        ]
    for name, components in forms.items():
        # The coupling: minus the coefficient of the (l.r) p_0 term l1 r1 p0.
        scale = -components[0].expand().coefficient(p[0] * lj[1] * rj[1])
        assert (
            not {symbol.to_canonical_string() for symbol in scale.get_all_symbols()}
            & kinematic
        ), name
        for mu, (value, reference) in enumerate(
            zip(components, canonical, strict=True)
        ):
            assert (value - scale * reference).expand().to_canonical_string() == "0", (
                name,
                mu,
            )
            assert _dot_products(value, kinematic) == _dot_products(
                reference, kinematic
            ), (name, mu)
