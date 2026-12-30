"""The MC@NLO integration of madspace (MCatNLORun of madgraph/mg7/nlo/mcatnlo.py
with MCatNLOIntegrand, through the event generator of madspace) against the
grid setup of MC@NLO runs of MG5aMC (test_data/mcatnlo_cross_section, from
make_mcatnlo_cross_section_reference.py): the cross section, the sum of the
S and H events, and the ABS cross section, the sum of their absolute values,
per subprocess and in total, within PULL combined errors, for Pythia8 and
Herwig7. The cross section is also that of the fixed-order run of madspace
(FKSRun of madgraph/mg7/nlo/fks.py) on the same output and cards, as the MC
counterterms integrate to zero, and the ABS cross section is above it. The
runs against MG5aMC sample xi of an incoming emitter as MadFKS
(xi_sampling "logarithmic" of MCatNLORun), since the ABS cross section
depends on it. With the default, quadratic sampling the cross section is
the same and the ABS cross section not larger. At its first iteration the
integrand of the event generator is the channel integrand at its random
numbers.

Both take the virtual at every point (VirtualFraction 1), since with the
virtual trick the ABS cross section depends on the fraction of the points
with the virtual. The runs take the aMC@NLO outputs of the references, as
test_mcatnlo_integrand.py (MADSPACE_FKS_OUTPUTS), with the run card of each
reference. MADSPACE_FKS_POINTS sets the number of points per channel of an
iteration (four adapt the grids, six add up), POINTS by default. With
MADSPACE_FKS_ACCURACY=reference the runs go on to the accuracy of each
reference instead.
"""

import functools
import glob
import json
import math
import os
import tempfile

import numpy as np
import pytest
from fks_testing import (
    FKS_OUTPUTS,
    assert_weighted_virtual,
    fks_output,
    virtual_coefficients,
)

import madspace as ms

OUTPUT_DIR = os.path.dirname(os.path.realpath(__file__))
POINTS = int(os.environ.get("MADSPACE_FKS_POINTS", "2000"))
TO_ACCURACY = os.environ.get("MADSPACE_FKS_ACCURACY") == "reference"
PULL = 4.0
DATA = sorted(
    glob.glob(os.path.join(OUTPUT_DIR, "test_data", "mcatnlo_cross_section", "*.json"))
)
IDS = [os.path.basename(path)[:-5] for path in DATA]
needs_outputs = pytest.mark.skipif(
    not FKS_OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no aMC@NLO outputs"
)


@functools.cache
def reference(path):
    with open(path) as f:
        return json.load(f)


def run_points(data):
    if TO_ACCURACY:
        return dict(accuracy=data["accuracy"])
    return dict(
        accuracy=0.0,
        grid_points=POINTS,
        grid_iterations=4,
        points=POINTS,
        max_iterations=6,
    )


def hadron_beams(data):
    return int(data["run_card"]["lpp1"]) != 0 or int(data["run_card"]["lpp2"]) != 0


def mcatnlo_run(path, xi_sampling="quadratic"):
    """The finished run of madspace on the output of a reference, with its
    run card, param card and fractions of the virtual, one for both
    samplings of xi without hadron beams."""
    if not hadron_beams(reference(path)):
        xi_sampling = "quadratic"
    return sampled_mcatnlo_run(path, xi_sampling)


@functools.cache
def sampled_mcatnlo_run(path, xi_sampling):
    from madgraph.mg7.nlo.mcatnlo import MCatNLORun

    data = reference(path)
    name = os.path.basename(path)[:-5]
    run = MCatNLORun(
        fks_output(data["output"]),
        run_card=data["run_card"],
        param_card=data["param_card"],
        fks_params=data["fks_params"],
        run_path=os.path.join(
            tempfile.gettempdir(), "madspace_mcatnlo_runs", f"{name}_{xi_sampling}"
        ),
        seed=4711,
        xi_sampling=xi_sampling,
        **run_points(data),
    )
    run.run()
    return run


@functools.cache
def fixed_order_run(output):
    """The fixed-order run of madspace on an output with the cards of its
    first MC@NLO reference."""
    from madgraph.mg7.nlo.fks import FKSRun

    data = next(reference(p) for p in DATA if reference(p)["output"] == output)
    run = FKSRun(
        fks_output(output),
        run_card=data["run_card"],
        param_card=data["param_card"],
        run_path=os.path.join(tempfile.gettempdir(), "madspace_mcatnlo_runs", output),
        seed=4711,
        **run_points(data),
    )
    run.run()
    return run


def pull(ours, theirs, key="sigma", error="error"):
    return (ours[key] - theirs[key]) / math.hypot(ours[error], theirs[error])


@needs_outputs
@pytest.mark.parametrize("path", DATA, ids=IDS)
def test_against_mg5amc(path):
    """The cross section and the ABS cross section of each subprocess and
    their sums, with the sampling of xi of MadFKS."""
    data = reference(path)
    result = mcatnlo_run(path, "logarithmic").result()
    assert result["shower"].lower() == data["shower"]
    for subprocess, theirs in data["subprocesses"].items():
        ours = result["subprocesses"][subprocess]
        ours_abs = dict(abs=ours["abs"]["sigma"], abs_error=ours["abs"]["error"])
        assert abs(pull(ours, theirs)) < PULL, (subprocess, ours, theirs)
        assert abs(pull(ours_abs, theirs, "abs", "abs_error")) < PULL, (
            subprocess,
            ours,
            theirs,
        )
    totals = dict(abs=result["abs"]["sigma"], abs_error=result["abs"]["error"])
    assert abs(pull(result, data)) < PULL, (result, data)
    assert abs(pull(totals, data, "abs", "abs_error")) < PULL, (result, data)
    assert result["abs"]["sigma"] >= abs(result["sigma"])


@needs_outputs
@pytest.mark.parametrize("path", DATA, ids=IDS)
def test_fixed_order(path):
    """The cross section of the MC@NLO reference and of madspace against the
    NLO cross section of the fixed-order run of madspace with the same
    cards, in total and per subprocess."""
    data = reference(path)
    fixed = fixed_order_run(data["output"]).result()
    result = mcatnlo_run(path).result()
    assert abs(pull(data, fixed["nlo"])) < PULL, (data["sigma"], fixed["nlo"])
    assert abs(pull(result, fixed["nlo"])) < PULL, (result, fixed["nlo"])
    for subprocess, entry in fixed["subprocesses"].items():
        ours = result["subprocesses"][subprocess]
        assert abs(pull(ours, entry["nlo"])) < PULL, (subprocess, ours, entry)


# the references with incoming emitters
INITIAL_STATE = [path for path in DATA if hadron_beams(reference(path))]


@needs_outputs
@pytest.mark.parametrize(
    "path", INITIAL_STATE, ids=[os.path.basename(p)[:-5] for p in INITIAL_STATE]
)
def test_quadratic_sampling(path):
    """With the default, quadratic sampling of xi for the real emission of an
    incoming emitter the cross section is that of MG5aMC, and the ABS cross
    section not above that of its logarithmic sampling, whose n-body part is
    spread with another density than the real emission (for p p > e+ e-
    4.7% below it, for p p > t t~ within 1%)."""
    data = reference(path)
    result = mcatnlo_run(path, "quadratic").result()
    assert abs(pull(result, data)) < PULL, (result, data)
    absolute = dict(abs=result["abs"]["sigma"], abs_error=result["abs"]["error"])
    assert pull(absolute, data, "abs", "abs_error") < PULL, (result, data)


# the points of a batch of the first iteration
FIRST_POINTS = 300


@needs_outputs
@pytest.mark.parametrize("name", ["epem_jj_pythia8", "pp_epem_herwig7"])
def test_first_iteration(name):
    """At its first iteration the integrand without a VEGAS grid is
    MCatNLOChannelIntegrand at its random numbers, with the virtual on every
    point and no ratios: its weight the ABS weight, the sum of the absolute
    values of the S and H events, its signed weight their sum."""
    from madgraph.mg7.nlo.mcatnlo import MCatNLORun

    data = reference(
        os.path.join(OUTPUT_DIR, "test_data", "mcatnlo_cross_section", f"{name}.json")
    )
    run = MCatNLORun(
        fks_output(data["output"]),
        run_card=data["run_card"],
        param_card=data["param_card"],
        fks_params=data["fks_params"],
        run_path=os.path.join(tempfile.gettempdir(), "madspace_mcatnlo_first", name),
        seed=4711,
    )
    run.setup()
    try:
        context = run.context
        for integrand in run.integrands:
            for channel in range(integrand.channel_count):
                channel_integrand = integrand.channel_integrand(channel, context)
                generator = ms.MCatNLOIntegrand(
                    channel_integrand, None, f"first.{integrand.name}.{channel}"
                )
                generator.initialize_globals(context)
                values = ms.FunctionRuntime(generator.function(), context)(
                    np.array([FIRST_POINTS], dtype=np.int64)
                )
                out = dict(
                    zip(
                        generator.return_types().keys(), [np.asarray(v) for v in values]
                    )
                )
                expected = ms.FunctionRuntime(channel_integrand.function(), context)(
                    out["random"],
                    out["flow_random"],
                    out["scale_random"],
                    out["event_random"],
                    out["pick_random"],
                    np.ones(FIRST_POINTS),
                    virtual_coefficients(channel_integrand, FIRST_POINTS),
                    np.ones(FIRST_POINTS),
                )
                expected = dict(
                    zip(
                        channel_integrand.return_types().keys(),
                        [np.asarray(v) for v in expected],
                    )
                )
                np.testing.assert_array_equal(out["weight"], expected["abs_weight"])
                np.testing.assert_array_equal(out["signed_weight"], expected["weight"])
                for key in ("virtual_residual", "evaluated"):
                    np.testing.assert_array_equal(out[key], expected[key])
                assert_weighted_virtual(out, expected)
                # the virtual has g_s^2 more than the Born
                evaluated = out["evaluated"] != 0
                g_s_squared = out["virtual_residual"][evaluated] / out["virtual"][
                    evaluated
                ].sum(1)
                assert evaluated.any()
                assert g_s_squared.min() > 0.5 and g_s_squared.max() < 5
                assert np.all(out["weight"] >= np.abs(out["signed_weight"]))
    finally:
        run.close()
