# SPDX-License-Identifier: 0BSD
"""Ward identities on the native per-point input path (M-QCD MQ-WARD;
REQUIREMENTS_ADDENDUM H; user ruling 2026-10-28 ~16:10, Q4).

One external gluon's polarisation vector is replaced by its momentum,
epsilon_j -> c p_j / p_j^0 with c = 1 and c = i, on the loop side of the
interference (``loops.v2.ward``): the native trees run the substituted leg
in their second, loop-side run (``rusticol-core`` ``loop_v2::trees::
TreeProgram::inputs_loop_side``), and the Python lane forms the same inputs
as the oracle. The criterion is ``ward.ward_row``: the Born and the virtual
of every sector and Laurent coefficient vanish to the carrier's rounding
against the physical evaluation of the same point (double-double: 1e-25 of
the physical scale; binary64: the O1 rule with the evaluation's own
reduction-direction estimate E, itself within 1e-9 of the scale: within
max(1e-12 of the scale, E) and within 10 E; the Born 1e-12 / 1e-24).

* Default tier: g g > g g and u u~ > g g g (every gluon leg, both factors,
  binary64 and double-double) on native inputs; the Ward slice's full
  kernels are physically the production slice's; native inputs = Python
  inputs on the non-gauge control (a literal vector on the loop side, where
  nothing vanishes) in double-double, and the Python-input Ward evaluation
  meets the criterion; the refusals (a wrong count of Ward values, a quark
  leg, a rotation estimate); every slice, a stored production process
  included, is on the full kernels and serves the mode.
* Nightly: the ladder ``tools/loop_v2_ward.py`` campaigns of
  ``tools/loop_benchmark`` processes up to seven legs (g g > g g g, quark
  lines with every gluon leg in turn, massive tops, g g > g g g g,
  u u~ > g g g g g), stream point 0.
* Nightly, ADDENDUM H's seven-gluon check: g g > g g g g g, legs 1, 4 and 7
  (the MQ-WARD campaign: generation 168 s, binary64 72 s and double-double
  721 s on 12 threads, 27 GB).
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import pytest

from pyamplicol.loops.v2 import ward
from pyamplicol.loops.v2.assemble import COMPONENTS, Precision, SliceRequest
from pyamplicol.loops.v2.plan_export import NativeExecutor
from pyamplicol.loops.v2.stability import Rotation, StabilityChecks
from tools.loop_reference import legacy_capture

pytestmark = pytest.mark.loop_physics

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "loop"
PARAMETERS = {"aS": "0.118", "MT": "173"}
CARRIERS = {"double": Precision.double(), "double-double": Precision.double_double()}
# process -> (text, Born orders, loop orders, gluon legs)
DEFAULT = {
    "gg_gg": ("g g > g g", {"QCD": 2, "QED": 0}, {"QCD": 4, "QED": 0}, (1, 2, 3, 4)),
    "uux_ggg": ("u u~ > g g g", {"QCD": 3, "QED": 0}, {"QCD": 5, "QED": 0}, (3, 4, 5)),
}
# A literal complex four-vector (neither transverse nor light-like): the
# non-gauge control, where no part vanishes.
VECTOR = (("0.1", "0.2"), ("0.8", "-0.3"), ("0.4", "1"), ("-0.6", "0.5"))


def _point(name: str) -> tuple[list, str]:
    data = json.loads((FIXTURES / "legacy" / f"{name}.json").read_text())
    return data["points"][0], data["scales_squared"][0]


@pytest.fixture(scope="module")
def slices(loop_sm_compiled_model, loop_native):
    """The Ward slice of a default process, generated once;
    ``kernels="production"`` the ordinary one (both on the full tree
    kernels, the only ones)."""

    from pyamplicol.loops.v2.assemble import LoopSlice
    from pyamplicol.models.loading import load_compiled_model

    compiled = load_compiled_model(loop_sm_compiled_model)
    built: dict = {}

    def build(name: str, kernels: str = "full"):
        key = (name, kernels)
        if key not in built:
            text, born, loop, _legs = DEFAULT[name]
            request = SliceRequest(
                text, born, loop, fixed_parameters=legacy_capture.FIXED_PARAMETERS
            )
            generate = ward.ward_slice if kernels == "full" else LoopSlice.generate
            built[key] = generate(compiled, request, loop_native)
        return built[key]

    return build


def _evaluate(executor, point, scale, wards, carrier, checks=True):
    """The physical evaluation and one per Ward value, in one batch."""

    stability = ward.WARD_CHECKS if checks and carrier == "double" else None
    results = executor.evaluate(
        [point] * (len(wards) + 1),
        [scale] * (len(wards) + 1),
        parameters=PARAMETERS,
        precision=CARRIERS[carrier],
        ward=[None, *wards],
        stability=stability,
    )
    return results[0], results[1:]


# ------------------------------------------------------------ default tier


@pytest.mark.parametrize("name", tuple(DEFAULT))
def test_ward_identity_on_native_inputs(slices, name):
    """Every gluon leg, c = 1 and i, binary64 and double-double, native
    inputs: the Born and the virtual vanish (``ward.ward_row``). Measured at
    the first legacy point: the binary64 virtual at most 1.6e-15 (g g > g g)
    and 6.0e-13 (u u~ > g g g) of the physical scale, within 1.5 and 0.8
    times its estimate; double-double 1.8e-31 and 1.7e-28; the Born ratio
    below 3e-17 (binary64) and 3e-33 (double-double). In double-double the
    generic engine serves some vanishing Ward lanes below the resolution of
    their own terms, uncertified and with no bound (its ladder's records
    give no check budget): such a row is INCONCLUSIVE, never a pass, and
    every other row passes; binary64 decides every row."""

    slice_ = slices(name)
    legs = DEFAULT[name][3]
    assert ward.gauge_legs(slice_) == legs
    point, scale = _point(name)
    executor = NativeExecutor(slice_, inputs="native", forward=False)
    for carrier in CARRIERS:
        # Every gluon leg (``gauge_legs``) and factor in one batch.
        check = ward.ward_check(executor, point, scale, carrier, parameters=PARAMETERS)
        assert check["physical"].loop_born is None
        assert [(row["leg"], row["factor"]) for row in check["rows"]] == [
            (leg, factor) for leg in legs for factor in ward.WARD_FACTORS
        ]
        if carrier == "double":
            assert check["passed"] is True, (carrier, check["rows"])
            continue
        for row in check["rows"]:
            assert row["passed"] is True or (
                row["passed"] is None
                and "without accuracy evidence" in row["inconclusive"]
            ), (carrier, row)
        assert any(row["passed"] is True for row in check["rows"]), check["rows"]


@pytest.mark.parametrize("name", tuple(DEFAULT))
def test_ward_slice_is_the_production_slice_physically(slices, name):
    """The Ward check runs on its own slice; physically (no Ward value) it
    is the production slice, on the same full tree kernels: every
    component, sector and Laurent coefficient and the Born agree to 1e-25
    of the physical scale in double-double, native inputs (measured:
    bitwise on g g > g g and u u~ > g g g; binary64 5.6e-13 of the scale on
    u u~ > g g g, bitwise on g g > g g)."""

    point, scale = _point(name)
    results = {}
    for kernels in ("full", "production"):
        executor = NativeExecutor(slices(name, kernels), inputs="native", forward=False)
        results[kernels], _ = _evaluate(
            executor, point, scale, [], "double-double", checks=False
        )
    full, production = results["full"], results["production"]
    size = ward.ward_scales(production)
    for part in COMPONENTS:
        assert full.components[part].keys() == production.components[part].keys()
        for sector, laurent in production.components[part].items():
            other = full.components[part][sector]
            for k, value in enumerate(laurent.coefficients):
                deviation = abs(complex(value) - complex(other.coefficients[k]))
                assert deviation <= 1e-25 * size[k], (name, part, sector, k)
    assert full.born.keys() == production.born.keys()
    for order, value in production.born.items():
        assert abs(complex(full.born[order]) - complex(value)) <= 1e-25 * abs(
            complex(value)
        )


def test_native_loop_side_inputs_match_python(slices):
    """The native trees' loop-side run against the Python lane's, u u~ > g g g
    (every gluon leg) and g g > g g (an initial leg): with a literal vector on
    the loop side (the non-gauge control) no part vanishes (each above 1e-4
    of the scale) and native = Python inputs to 1e-25 of the scale per part,
    coefficient and sector in double-double (measured: bitwise); the
    Python-input Ward evaluation (c = 1, binary64, the first leg) meets the
    criterion too."""

    for name, legs in (("uux_ggg", (3, 4, 5)), ("gg_gg", (1,))):
        slice_ = slices(name)
        point, scale = _point(name)
        executors = {
            inputs: NativeExecutor(slice_, inputs=inputs, forward=False)
            for inputs in ("native", "python")
        }
        physical, _ = _evaluate(
            executors["native"], point, scale, [], "double-double", checks=False
        )
        size = ward.ward_scales(physical)
        born = abs(sum(complex(v) for v in physical.born.values()))
        controls = [(leg, VECTOR) for leg in legs]
        runs = {
            inputs: _evaluate(
                executor, point, scale, controls, "double-double", checks=False
            )[1]
            for inputs, executor in executors.items()
        }
        for native, python, control in zip(
            runs["native"], runs["python"], controls, strict=True
        ):
            for part in COMPONENTS:
                largest = ward.largest(native, part)
                if part in ("virtual", "r2", "uv_local", "uv_external_fields"):
                    # Every part reads the loop-side vector (smallest
                    # measured: R2, leg 5 of u u~ > g g g, 1.8e-3 of the
                    # scale).
                    ratio = max(x / y for x, y in zip(largest, size, strict=True))
                    assert ratio > 1e-4, (name, control, part)
                for sector, laurent in native.components[part].items():
                    other = python.components[part][sector]
                    for k, value in enumerate(laurent.coefficients):
                        deviation = abs(complex(value) - complex(other.coefficients[k]))
                        assert deviation <= 1e-25 * size[k], (name, control, part, k)
            loop_born = [
                sum(complex(v) for v in run.loop_born.values())
                for run in (native, python)
            ]
            assert abs(loop_born[0]) > 1e-3 * born
            assert abs(loop_born[0] - loop_born[1]) <= 1e-25 * born
        # The Python inputs of a Ward evaluation meet the criterion as well.
        physical, (result,) = _evaluate(
            executors["python"],
            point,
            scale,
            [ward.gauge_ward(legs[0], (1, 0), point)],
            "double",
        )
        row = ward.ward_row(physical, result, "double")
        assert row["passed"] is True, (name, row)


def test_ward_mode_refusals(slices, loop_native):
    """The Ward mode fails closed: a Ward value per point of the wrong
    count, a quark leg (no vector source; both input paths), and a criterion
    read from a rotation check. Every slice, a production one and its stored
    process included, is on the full tree kernels the mode needs."""

    point, scale = _point("uux_ggg")
    one = ward.gauge_ward(3, (1, 0), point)
    assert slices("uux_ggg", "production").blocks.kernel_variant == "full"
    executor = NativeExecutor(slices("uux_ggg"), inputs="native", forward=False)
    with pytest.raises(ValueError, match="one Ward value per point"):
        executor.evaluate([point], [scale], parameters=PARAMETERS, ward=[one, one])
    # A quark leg has no vector source slot in the native trees, and the
    # Python lane refuses a vector on a spinor source.
    with pytest.raises(Exception, match="no vector source slot"):
        executor.evaluate([point], [scale], parameters=PARAMETERS, ward=(1, (1, 0)))
    python = NativeExecutor(slices("uux_ggg"), inputs="python", forward=False)
    with pytest.raises(Exception, match="four-component vector source"):
        python.evaluate([point], [scale], parameters=PARAMETERS, ward=(1, (1, 0)))
    rotation = StabilityChecks(
        rotations=(Rotation.about("z", Fraction(3, 5), Fraction(4, 5)),),
        reduction_direction=True,
    )
    physical, (result,) = (
        executor.evaluate([point], [scale], parameters=PARAMETERS)[0],
        executor.evaluate(
            [point], [scale], parameters=PARAMETERS, ward=one, stability=rotation
        ),
    )
    with pytest.raises(ValueError, match="reduction-direction check alone"):
        ward.ward_row(physical, result, "double")


def test_a_stored_production_process_serves_the_ward_mode(slices, loop_native):
    """Every slice is on the full tree kernels, so the stored process of a
    production slice now serves the Ward mode (it was refused while the
    production slice was on the transverse kernels): u u~ > g g g, gluon leg
    3, c = 1, binary64, at the first legacy point. Its Ward row passes and its
    Ward evaluation equals the Ward slice's to 1e-12 of the physical scale."""

    from pyamplicol.loops.v2.native_process import NativeProcess

    point, scale = _point("uux_ggg")
    one = ward.gauge_ward(3, (1, 0), point)
    production = NativeExecutor(
        slices("uux_ggg", "production"), inputs="native", forward=False
    )
    executors = {
        "stored": NativeProcess.of(production).executor(loop_native),
        "ward slice": NativeExecutor(slices("uux_ggg"), inputs="native", forward=False),
    }
    runs = {}
    for name, executor in executors.items():
        physical, (result,) = _evaluate(executor, point, scale, [one], "double")
        assert ward.ward_row(physical, result, "double")["passed"] is True, name
        runs[name] = (physical, result)
    size = ward.ward_scales(runs["ward slice"][0])
    worst = 0.0
    for part in COMPONENTS:
        stored = runs["stored"][1].components[part]
        reference = runs["ward slice"][1].components[part]
        assert stored.keys() == reference.keys()
        for sector, laurent in reference.items():
            for k, value in enumerate(laurent.coefficients):
                deviation = (
                    abs(complex(value) - complex(stored[sector].coefficients[k]))
                    / size[k]
                )
                worst = max(worst, deviation)
                assert deviation <= 1e-12, (part, sector, k)
    print(f"stored production process, Ward value against the Ward slice: {worst:.3e}")


def test_ward_criterion_applies_the_o1_rule():
    """``ward.ward_row`` on synthetic results (scale 1, one sector, one
    coefficient): binary64 passes with |V| <= max(1e-12, E) and |V| <= 10 E
    and E <= 1e-9 (O1 rules 2 and 3 and scope), and fails on each alone;
    double-double needs |V| <= 1e-25; the Born ratio has its own bound; a
    coefficient without a physical scale is judged on the Born x alpha /
    (2 pi) floor where Catani predicts it zero, and admits only zero
    otherwise."""

    from types import SimpleNamespace

    from pyamplicol.loops.v2.stability import REDUCTION

    sector = ("QCD", 6)

    def laurent(*values):
        return SimpleNamespace(coefficients=tuple(values))

    def point(virtual, born=0.0, estimate=None, scale=(1.0,)):
        components = {name: {sector: laurent(*scale)} for name in COMPONENTS}
        components["virtual"] = {sector: laurent(*virtual)}
        stability = None
        if estimate is not None:
            stability = SimpleNamespace(
                budgets={REDUCTION: {}}, absolute={sector: laurent(*estimate)}
            )
        return SimpleNamespace(
            components=components,
            born={sector: 1.0},
            loop_born={sector: born},
            stability=stability,
        )

    physical = point((1.0,))
    for virtual, estimate, passed in (
        ((5e-13,), (1e-15,), False),  # rule 3: |V| > 10 E
        ((5e-13,), (1e-13,), True),  # rule 2's floor 1e-12
        ((5e-11,), (1e-11,), False),  # rule 2: |V| > E above the floor
        ((9e-12,), (1e-11,), True),
        ((5e-10,), (2e-9,), False),  # outside the binary64 scope
    ):
        row = ward.ward_row(physical, point(virtual, estimate=estimate), "double")
        assert row["passed"] is passed, (virtual, estimate, row)
    assert ward.ward_row(physical, point((1e-20,)), "double")["passed"] is None
    born = point((0.0,), born=2e-12, estimate=(1e-13,))
    assert ward.ward_row(physical, born, "double")["passed"] is False
    for virtual, passed in (((9e-26,), True), ((2e-25,), False)):
        row = ward.ward_row(physical, point(virtual), "double-double")
        assert row["passed"] is passed
    # A coefficient no physical component has (scale 0): with Catani's
    # prediction exactly zero for it (it vanishes physically) it is judged
    # on the floor |Born| x alpha / (2 pi): rounding passes, a residue above
    # 1e-25 of the floor fails; without a prediction it admits only zero.
    unscaled = point((0.0, 0.0), scale=(1.0, 0.0))
    unscaled.ir_poles = {sector: (0.0, 0.0)}
    floor = ward.scale_floor(unscaled)
    assert floor == pytest.approx(ward.SCALE_FLOOR_COUPLING / (2 * math.pi))
    for virtual, passed in (
        ((0.0, 0.0), True),
        ((0.0, 1e-40), True),
        ((0.0, 0.5e-25 * floor), True),
        ((0.0, 2e-25 * floor), False),
    ):
        result = point(virtual, scale=(1.0, 0.0))
        row = ward.ward_row(unscaled, result, "double-double")
        assert row["passed"] is passed, virtual
        assert row["scale_floor"] == [False, True]
    unpredicted = point((0.0, 0.0), scale=(1.0, 0.0))
    for virtual, passed in (((0.0, 0.0), True), ((0.0, 1e-40), False)):
        result = point(virtual, scale=(1.0, 0.0))
        row = ward.ward_row(unpredicted, result, "double-double")
        assert row["passed"] is passed
        assert row["scale_floor"] == [False, False]


def test_ward_criterion_reads_the_uncertified_lanes_bound():
    """``ward.ward_row`` with lanes served without accuracy evidence
    (``PointResult.uncertified_bound``, scale 1, one sector):

    * the external reviewer's case: the fast engine's bubble
      ``N = 2^400 (1 + 2 q0) + i`` serves an exact zero, uncertified, in the
      direct and the reversed frame (estimate 1e-30) while its true finite
      part has |Im| = 1.3435472012813139; its bound (2^300 of the bubble's
      terms, ``v2_reduce::tests::a_vanishing_lane_carries_a_bound_that_
      covers_its_true_value``) makes the row inconclusive, never a pass,
      while the true value fails it;
    * a physical vanishing Ward lane, bound 1e-30 of the scale: passes;
    * a bound straddling the criterion, or infinite (a lane of the generic
      engine's ladder, which exports no bound: the reviewer's k = 1018
      bubble, ``v2_reduce::tests::a_generic_ladder_lane_exports_no_bound``):
      inconclusive;
    * the physical normalization's own uncertified bound gives the scale an
      interval: a row passes only if it passes at every scale in it, fails
      only if it fails at every one (the reviewer's scale 1 +- 2 with a
      2e-12 residue, 1,000 lanes and E = 1e-30: inconclusive);
    * double-double keeps its rule 3 (10 E) with no resolution floor."""

    import math
    from types import SimpleNamespace

    from pyamplicol.loops.v2.stability import REDUCTION

    sector = ("QCD", 6)

    def laurent(*values):
        return SimpleNamespace(coefficients=tuple(values))

    def point(virtual, estimate=(1e-30,), bound=None, scale=(1.0,)):
        components = {name: {sector: laurent(*scale)} for name in COMPONENTS}
        components["virtual"] = {sector: laurent(*virtual)}
        stability = SimpleNamespace(
            budgets={REDUCTION: {}}, absolute={sector: laurent(*estimate)}
        )
        return SimpleNamespace(
            components=components,
            born={sector: 1.0},
            loop_born={sector: 0.0},
            stability=stability,
            uncertified_bound={} if bound is None else {sector: bound},
        )

    physical = point((1.0,))
    wrong = point((0.0,), bound=(2.0**300,))
    row = ward.ward_row(physical, wrong, "double")
    assert row["passed"] is None and "inconclusive" in row, row
    truth = point((1.3435472012813139,))
    assert ward.ward_row(physical, truth, "double")["passed"] is False
    # Without the bound the same two matching zeros would pass: the case.
    assert ward.ward_row(physical, point((0.0,)), "double")["passed"] is True
    vanishing = point((3e-17,), bound=(1e-30,))
    assert ward.ward_row(physical, vanishing, "double")["passed"] is True
    straddling = point((5e-17,), bound=(1e-12,))
    assert ward.ward_row(physical, straddling, "double")["passed"] is None
    unbounded = point((0.0,), bound=(math.inf,))
    assert ward.ward_row(physical, unbounded, "double")["passed"] is None
    # A violation far above the bound fails whatever the uncertified lanes.
    violated = point((1e-3,), bound=(1e-10,))
    assert ward.ward_row(physical, violated, "double")["passed"] is False
    # The physical normalization's interval (its own uncertified lanes'
    # bound): the reviewer's case, scale 1 +- 2, residue 2e-12, 1,000 lanes,
    # E = 1e-30, fails at scale 1 but passes at scale 3: inconclusive.
    uncertain_scale = point((1.0,), bound=(2.0,))
    loose = point((2e-12,))
    loose.families = {k: None for k in range(1000)}
    assert ward.ward_row(physical, loose, "double")["passed"] is False
    row = ward.ward_row(uncertain_scale, loose, "double")
    assert row["passed"] is None and "normalization" in row["inconclusive"], row
    # A normalization uncertainty that changes no verdict decides it.
    tight = point((1.0,), bound=(1e-6,))
    assert ward.ward_row(tight, vanishing, "double")["passed"] is True
    assert ward.ward_row(tight, violated, "double")["passed"] is False
    # Double-double: |V| <= 1e-25 and rule 3 at 10 E, no floor.
    assert (
        ward.ward_row(physical, point((5e-27,), estimate=(1e-28,)), "double-double")[
            "passed"
        ]
        is False
    )
    assert (
        ward.ward_row(physical, point((5e-27,), estimate=(1e-27,)), "double-double")[
            "passed"
        ]
        is True
    )


# ------------------------------------------------------------ nightly ladder

LADDER = (
    "gg_ggg",
    "uux_ddxg",
    "uux_uuxg",
    "uux_gggg",
    "gg_ttxgg",
    "gg_gggg",
    "uux_ggggg",
)


def _campaign(arguments: list[str], record: Path) -> dict:
    from tools.loop_v2_ward import main

    status = main([*arguments, "--json", str(record)])
    data = json.loads(record.read_text())
    assert status == 0 and data["passed"], json.dumps(data["points"], indent=1)
    return data


@pytest.mark.loop_nightly
@pytest.mark.parametrize("key", LADDER)
def test_ward_identity_ladder(key, tmp_path, loop_native, loop_sm_ufo):
    """``tools/loop_v2_ward.py`` on a ``tools/loop_benchmark`` process, stream
    point 0: every gluon leg, c = 1 and i, binary64 and double-double, native
    inputs. Quark lines (identical and distinct flavours, massive tops) with
    each gluon leg in turn; g g > g g g g at six legs; u u~ > g g g g g at
    seven (generation about 6 min)."""

    del loop_native, loop_sm_ufo  # the staged native and the UFO must exist
    _campaign([key, "--points", "0", "--scratch", str(tmp_path)], tmp_path / "w.json")


@pytest.mark.loop_nightly
def test_seven_gluon_ward_identity(tmp_path, loop_native, loop_sm_ufo):
    """ADDENDUM H's seven-gluon Ward check: g g > g g g g g (top-free, NJet's
    scheme), legs 1, 4 and 7, c = 1 and i, binary64 and double-double, native
    inputs (the MQ-WARD campaign configuration; about 20 min on 12 threads
    and 27 GB). Measured: the binary64 virtual at most 2.9e-10 of the
    physical scale (0.5 of its estimate, the estimate 6.6e-10 of the scale),
    double-double 2.8e-26; the Born ratio 9.8e-16 and 5.3e-32."""

    del loop_native, loop_sm_ufo
    data = _campaign(
        [
            "gg_ggggg",
            "--points",
            "0",
            "--legs",
            "1",
            "4",
            "7",
            "--scratch",
            str(tmp_path),
        ],
        tmp_path / "w.json",
    )
    assert data["particle_veto"] == [6]
