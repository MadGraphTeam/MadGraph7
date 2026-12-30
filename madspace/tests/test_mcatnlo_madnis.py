"""MadNIS for the MC@NLO integrand (MCatNLOIntegrand with a Flow and
madnis_training, MCatNLOIntegrandProbability, MultiMadnisTraining on
MCatNLOIntegrand):

- the outputs of the training against MCatNLOChannelIntegrand at the random
  numbers of the training without the virtual, with the ratios of the
  virtual trick of a grid iteration, and the density of the flow against
  MCatNLOIntegrandProbability, also for MC@NLO-Delta;
- the refusals of the training;
- runs of MCatNLORun with a MadNIS training between the grid and the
  integration iterations against the cross sections and the ABS cross
  sections of MG5aMC per subprocess (the references of
  test_mcatnlo_cross_section.py), and against the same run with VEGAS
  alone.

The events with the flows are in test_mcatnlo_events.py. The runs take the
aMC@NLO outputs of MADSPACE_FKS_OUTPUTS.
"""

import contextlib
import math
import os
import tempfile

import numpy as np
import pytest
from fks_testing import FKS_OUTPUTS, fks_output, virtual_coefficients
from test_mcatnlo_cross_section import OUTPUT_DIR, reference

import madspace as ms

pytestmark = pytest.mark.skipif(
    not FKS_OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no aMC@NLO outputs"
)
POINTS = 600
# the batch size argument of an integrand
BATCH = np.array([POINTS], dtype=np.int64)
PULL = 4.0


def reference_of(name):
    return reference(
        os.path.join(OUTPUT_DIR, "test_data", "mcatnlo_cross_section", f"{name}.json")
    )


def run_of(name, tag, delta=False, **options):
    from madgraph.mg7.nlo.mcatnlo import MCatNLORun

    data = reference_of(name)
    run_card = dict(data["run_card"])
    if delta:
        run_card["mcatnlo_delta"] = "True"
    return data, MCatNLORun(
        fks_output(data["output"]),
        run_card=run_card,
        param_card=data["param_card"],
        fks_params=data["fks_params"],
        run_path=os.path.join(
            tempfile.gettempdir(), "madspace_mcatnlo_madnis", f"{name}_{tag}"
        ),
        seed=4711,
        **options,
    )


@contextlib.contextmanager
def mcatnlo_setup(name, delta=False):
    """The run of a reference, set up, and closed afterwards."""
    _, run = run_of(name, "setup", delta)
    run.setup()
    try:
        yield run
    finally:
        run.close()


def outputs_by_name(generator, values):
    return dict(zip(generator.return_types().keys(), [np.asarray(v) for v in values]))


def pull(ours, theirs, key="sigma", error="error"):
    return (ours[key] - theirs[key]) / math.hypot(ours[error], theirs[error])


@pytest.mark.parametrize(
    "name, delta",
    [("pp_ttx_pythia8", False), ("epem_jjj_pythia8", False), ("pp_epem_pythia8", True)],
)
def test_training_outputs(name, delta):
    """The training gives the sum of the absolute values of the S and H
    events of MCatNLOChannelIntegrand at its random numbers, without the
    virtual and with the ratios of the virtual trick that a grid iteration
    left, the weight of the point (that sum over the density) and the
    density of the flow as MCatNLOIntegrandProbability."""
    with mcatnlo_setup(name, delta) as run:
        context = run.context
        integrand = run.integrands[0]
        assert (integrand.delta_generator is not None) == delta
        channel_integrand = integrand.channel_integrand(0, context)
        dimension = integrand.channel_dimension(0)
        prefix = f"train.{name}"
        # a grid iteration for the VEGAS grid and the fraction and the ratios
        # of the virtual, and a flow from the grid
        bins = 20
        grid = integrand.generator_integrand(
            0, context, prefix, 0.5, 0.005, bins, None, None
        )
        state = ms.NLOIterationState(
            grid.return_types(),
            "",
            grid.fraction_name(),
            grid.coefficients_name(),
            1,
            0.5,
            0.005,
            0.0,
        )
        values = ms.FunctionRuntime(grid.function(), context)(BATCH)
        state.add(values)
        state.end_iteration([context])
        assert np.any(np.array(state.virtual_ratios()) != 0)
        shape = channel_integrand.arg_types()["virtual_coefficients"].shape
        coefficients = np.array(state.virtual_coefficients()).reshape(1, *shape)
        grid_out = outputs_by_name(grid, values)
        grid_name = grid.adaptive_map().grid_name()
        optimizer = ms.VegasGridOptimizer([context], grid_name, 1.5)
        histogram = ms.VegasHistogram(dimension, bins, absolute=True).function()
        optimizer.add_data(
            *ms.FunctionRuntime(histogram, context)(
                grid_out["random"], grid_out["weight"]
            )
        )
        optimizer.optimize()
        flow = ms.Flow(input_dim=dimension, prefix=f"{prefix}.flow")
        flow.initialize_from_vegas(context, grid_name, 1)
        generator = integrand.generator_integrand(
            0, context, prefix, 0.5, 0.005, 20, None, None, flow, madnis_training=True
        )
        out = outputs_by_name(
            generator, ms.FunctionRuntime(generator.function(), context)(BATCH)
        )
        assert list(out) == [
            "full_weight",
            "weight",
            "latent",
            "adaptive_prob",
            "random",
            "flow_random",
            "scale_random",
            "event_random",
            "pick_random",
        ]
        density = np.asarray(
            ms.FunctionRuntime(generator.probability().function(), context)(
                out["latent"]
            )
        )
        np.testing.assert_allclose(density, out["adaptive_prob"], rtol=1e-10)
        # the flow maps the random numbers to the latent space
        assert not np.allclose(out["latent"], out["random"])
        assert np.all((out["latent"] >= 0) & (out["latent"] <= 1))
        expected = outputs_by_name(
            channel_integrand,
            ms.FunctionRuntime(channel_integrand.function(), context)(
                out["latent"],
                out["flow_random"],
                out["scale_random"],
                out["event_random"],
                out["pick_random"],
                np.zeros(POINTS),
                np.tile(coefficients, (POINTS, 1, 1)),
                np.full(POINTS, state.virtual_fraction()),
            ),
        )
        assert np.all(expected["evaluated"] == 0)
        np.testing.assert_allclose(out["weight"], expected["abs_weight"], rtol=1e-12)
        np.testing.assert_allclose(
            out["full_weight"],
            expected["abs_weight"] / out["adaptive_prob"],
            rtol=1e-10,
        )
        assert np.all(out["weight"] >= 0)
        assert np.count_nonzero(out["weight"]) > POINTS // 4
        # without the virtual trick of the grid iteration the weights change
        bare = outputs_by_name(
            channel_integrand,
            ms.FunctionRuntime(channel_integrand.function(), context)(
                out["latent"],
                out["flow_random"],
                out["scale_random"],
                out["event_random"],
                out["pick_random"],
                np.zeros(POINTS),
                virtual_coefficients(channel_integrand, POINTS),
                np.full(POINTS, state.virtual_fraction()),
            ),
        )
        assert not np.allclose(bare["abs_weight"], out["weight"], rtol=1e-6)


def test_training_refusals():
    """The training needs a flow and no events, and the run has no
    DiscreteFlow."""
    with mcatnlo_setup("pp_epem_pythia8") as run:
        context = run.context
        integrand = run.integrands[0]
        channel_integrand = integrand.channel_integrand(0, context)
        dimension = integrand.channel_dimension(0)
        vegas = ms.VegasMapping(dimension, 10, "refuse")
        flow = ms.Flow(input_dim=dimension, prefix="refuse.flow")
        with pytest.raises(ValueError, match="needs a flow"):
            ms.MCatNLOIntegrand(
                channel_integrand, vegas, "refuse", madnis_training=True
            )
        with pytest.raises(ValueError, match="needs a flow"):
            ms.MCatNLOIntegrand(
                channel_integrand, flow, "refuse", events=True, madnis_training=True
            )
        with pytest.raises(NotImplementedError, match="DiscreteFlow"):
            integrand.generator_integrand(
                0,
                context,
                "refuse",
                1.0,
                0.005,
                10,
                None,
                None,
                flow,
                ms.DiscreteFlow(option_counts=[2], condition_dim=dimension),
            )
    with pytest.raises(NotImplementedError, match="DiscreteFlow"):
        run_of("pp_epem_pythia8", "refuse", madnis_batches=10, madnis_discrete=True)


# the runs with VEGAS and with MadNIS on the same points
RUN_POINTS = dict(
    accuracy=0.0,
    grid_points=2000,
    grid_iterations=3,
    points=4000,
    max_iterations=3,
    threads=2,
    xi_sampling="logarithmic",
)


def relative_abs_error(result):
    return result["abs"]["error"] / result["abs"]["sigma"]


@pytest.mark.parametrize(
    "name", ["epem_jj_pythia8", "pp_epem_herwig7", "pp_ttx_pythia8"]
)
def test_against_mg5amc(name):
    """Runs with a MadNIS training between the grid and the integration
    iterations agree with MG5aMC per subprocess and in total, for the cross
    section and the ABS cross section, and with the same run with VEGAS
    alone."""
    data, run = run_of(name, "madnis", madnis_batches=100, **RUN_POINTS)
    result = run.run()
    assert run.flows is not None and len(run.flows) == len(run.channels)
    assert all(discrete is None for _, discrete in run.flows)
    assert run.iterations == RUN_POINTS["max_iterations"]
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
    _, vegas_run = run_of(name, "vegas", **RUN_POINTS)
    vegas = vegas_run.run()
    assert vegas_run.flows is None
    assert abs(pull(result, vegas)) < PULL, (result, vegas)
    vegas_totals = dict(abs=vegas["abs"]["sigma"], abs_error=vegas["abs"]["error"])
    assert abs(pull(totals, vegas_totals, "abs", "abs_error")) < PULL
    # the flows integrate the ABS cross section no worse than twice the
    # error of VEGAS
    assert relative_abs_error(result) < 2 * relative_abs_error(vegas), (
        result["abs"],
        vegas["abs"],
    )
