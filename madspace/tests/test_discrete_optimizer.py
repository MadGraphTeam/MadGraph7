"""The optimizers of the adaptive samplers: DiscreteOptimizer takes the running
average of the old probabilities and of the contributions of the categories,
VegasGridOptimizer and DiscreteOptimizer take the outputs of their
histograms from Python, VegasHistogram sums squared or absolute weights,
and with GeneratorConfig.adaptive_discrete the flavour choice of an integrand
adapts in a survey without changing its cross section (e+ e- -> q q~ g with
a d and a u flavour of different matrix elements, on the setup of
test_event_stream)."""

import os

import numpy as np
import pytest
from test_event_stream import CM_ENERGY, TOPOLOGY, make_config, make_context

import madspace as ms

pytestmark = pytest.mark.cpu_only

# the events of the updates before the first, see DiscreteOptimizer
START_COUNT = 7000


def probabilities(context, name):
    return np.from_dlpack(context.get_global(name)).reshape(-1).copy()


def test_running_average():
    context = ms.Context(ms.cpu_device(), 1)
    sampler = ms.DiscreteSampler([4], "average")
    sampler.initialize_globals(context)
    (name,) = sampler.prob_names()
    optimizer = ms.DiscreteOptimizer([context], [name])
    # without data the probabilities stay
    optimizer.optimize()
    np.testing.assert_array_equal(probabilities(context, name), np.full(4, 0.25))

    old = np.full(4, 0.25)
    count = 0
    for sums, counts in [
        ([100.0, 200.0, 300.0, 0.0], [100, 100, 100, 0]),
        ([50.0, -400.0, 300.0, 20.0], [50, 100, 60, 10]),
    ]:
        optimizer.add_data([np.array([sums]), np.array([counts], dtype=np.int32)])
        optimizer.optimize()
        sums, counts = np.array(sums), np.array(counts)
        contributions = np.where(
            counts > 0, old * np.abs(sums) / np.maximum(counts, 1), 0
        )
        share = (START_COUNT + count) / (START_COUNT + count + counts.sum())
        expected = old * share + contributions / contributions.sum() * (1 - share)
        new = probabilities(context, name)
        np.testing.assert_allclose(new, expected, rtol=1e-14)
        assert new.sum() == pytest.approx(1.0, rel=1e-14)
        # a category without events keeps a share of its probability
        assert (new > 0).all()
        old, count = new, count + counts.sum()


def test_vegas_optimizer_takes_its_histogram():
    context = ms.Context(ms.cpu_device(), 1)
    vegas = ms.VegasMapping(2, 10, "vegas_python")
    vegas.initialize_globals(context)
    optimizer = ms.VegasGridOptimizer([context], vegas.grid_name(), 1.5)
    rng = np.random.default_rng(1)
    r = rng.random((5000, 2))
    weights = np.exp(-20 * r[:, 0])
    histogram = ms.FunctionRuntime(ms.VegasHistogram(2, 10).function(), context)
    optimizer.add_data(*histogram(r, weights))
    optimizer.optimize()
    grid = np.from_dlpack(context.get_global(vegas.grid_name()))[0]
    # the bins narrow where the weights of the first dimension are large
    edges = grid[0]
    assert edges[0] == 0.0 and edges[-1] == 1.0
    assert (np.diff(edges) > 0).all()
    assert edges[1] < 0.1


def test_vegas_histogram_absolute():
    """VegasHistogram sums the squares of the weights per bin and dimension,
    with absolute their absolute values (MINT of MadFKS), the counts alike."""
    context = ms.Context(ms.cpu_device(), 1)
    rng = np.random.default_rng(2)
    r = rng.random((3000, 3))
    weights = rng.standard_cauchy(3000)
    bins = (r * 7).astype(int)
    for absolute, expected in ((False, weights**2), (True, np.abs(weights))):
        generator = ms.VegasHistogram(3, 7, absolute=absolute)
        assert generator.absolute() == absolute
        histogram = ms.FunctionRuntime(generator.function(), context)
        values, counts = (np.from_dlpack(v)[0] for v in histogram(r, weights))
        for d in range(3):
            np.testing.assert_allclose(
                values[d], np.bincount(bins[:, d], expected, 7), rtol=1e-14
            )
            np.testing.assert_array_equal(counts[d], np.bincount(bins[:, d], None, 7))
    assert not ms.VegasHistogram(3, 7).absolute()
    assert not ms.GeneratorConfig().vegas_absolute_weights


def flavor_integrand(alphas_file, context, discrete_flavor):
    """e+ e- -> d d~ g and u u~ g with the matrix elements 1 and 3."""
    pids = [[11, -11, 1, -1, 21], [11, -11, 2, -2, 21]]
    api = context.add_matrix_element(
        ms.PythonFunction(
            lambda momenta, flavor: np.where(flavor == 1, 3.0, 1.0),
            ["momenta", "flavor_index"],
            ["matrix_element"],
            particle_count=5,
        )
    )
    matrix_element = ms.MatrixElement(
        api.index(),
        5,
        [ms.MatrixElement.momenta_in, ms.MatrixElement.flavor_in],
        [ms.MatrixElement.matrix_element_out],
    )
    cuts = ms.Cuts(
        [
            ms.CutItem(ms.Observable(pids[0], ms.Observable.obs_pt, [[i]]), min=20.0)
            for i in (2, 3, 4)
        ]
    )
    mapping = ms.PhaseSpaceMapping(
        TOPOLOGY, CM_ENERGY, permutations=[[0, 1, 2, 3, 4]], leptonic=True, cuts=cuts
    )
    diff_xs = ms.DifferentialCrossSection(
        matrix_element=matrix_element,
        cm_energy=CM_ENERGY,
        running_coupling=None,
        energy_scale=ms.CachedScale(),
    )
    return ms.Integrand(
        mapping,
        [diff_xs],
        discrete_flavor=discrete_flavor,
        pid_options=pids,
        running_coupling=ms.RunningCoupling(ms.AlphaSGrid(alphas_file)),
        energy_scale=ms.EnergyScale(5, 91.188),
        channel_indices=[0],
    )


def test_adaptive_flavor_choice(tmp_path):
    """With adaptive_discrete the survey adapts the flavour probabilities
    towards the shares of the flavours (1/4 and 3/4), without it they stay,
    and the cross section is that of the uniform choice either way."""
    context, alphas_file = make_context(str(tmp_path), 2)
    statuses = []
    for setup in ("uniform", "fixed", "adaptive"):
        sampler = None
        if setup != "uniform":
            sampler = ms.DiscreteSampler([2], f"flavor_{setup}")
            sampler.initialize_globals(context)
        integrand = flavor_integrand(alphas_file, context, sampler)
        config = make_config()
        config.target_count = 2000
        assert not config.adaptive_discrete
        config.adaptive_discrete = setup == "adaptive"
        channel = ms.ChannelEventGenerator(
            contexts=[context],
            integrand=integrand,
            event_file=os.path.join(str(tmp_path), f"events_{setup}.npy"),
            weight_file=os.path.join(str(tmp_path), f"weights_{setup}.npy"),
            config=config,
            subprocess_index=0,
            name=f"flavor_{setup}",
            histograms=None,
        )
        generator = ms.EventGenerator([context], [channel], seed=7, config=config)
        generator.survey()
        generator.generate()
        statuses.append(generator.status())
        if sampler is not None:
            (name,) = sampler.prob_names()
            p = probabilities(context, name)
            if setup == "fixed":
                np.testing.assert_array_equal(p, [0.5, 0.5])
            else:
                assert p.sum() == pytest.approx(1.0, rel=1e-12)
                # moved from (1/2, 1/2) towards (1/4, 3/4)
                assert 0.25 < p[0] < 0.45
    uniform = statuses[0]
    for status in statuses[1:]:
        error = np.hypot(uniform.error, status.error)
        assert abs(uniform.mean - status.mean) < 5 * error


def test_vanishing_category_is_dropped():
    context = ms.Context(ms.cpu_device(), 1)
    sampler = ms.DiscreteSampler([3], "vanishing")
    sampler.initialize_globals(context)
    (name,) = sampler.prob_names()
    optimizer = ms.DiscreteOptimizer([context], [name], [20])
    # the last entry, events failing the cuts, is ignored
    for dropped in (False, True):
        optimizer.add_data(
            [
                np.array([[10.0, 1e-20, 0.0, 0.0]]),
                np.array([[12, 12, 3, 500]], dtype=np.int32),
            ]
        )
        optimizer.optimize()
        p = probabilities(context, name)
        assert p.sum() == pytest.approx(1.0, rel=1e-14)
        assert (p[1] == 0.0) == dropped
        # too few events to tell
        assert p[2] > 0.0


HELICITY_FRACTIONS = np.array([0.05, 0.0, 0.7, 0.25])


def helicity_matrix_element(context, sampled):
    """|M|^2 = 2 f(cos theta), shared between four helicities."""

    def evaluate(momenta, helicity=None):
        p = np.asarray(momenta)
        cos = p[:, 2, 3] / p[:, 2, 0]
        total = 1.0 + cos**2
        if helicity is None:
            return total, np.zeros(len(p), dtype=np.int32)
        helicity = np.asarray(helicity)
        fractions = HELICITY_FRACTIONS[helicity]
        # a dependence on the angle that cancels in the sum
        fractions = fractions + 0.04 * cos * ((helicity == 0) * 1.0 - (helicity == 2))
        return total * fractions, helicity.astype(np.int32)

    api = context.add_matrix_element(
        ms.PythonFunction(
            evaluate,
            ["momenta", "helicity_index"] if sampled else ["momenta"],
            ["matrix_element", "helicity_index"],
            particle_count=5,
        )
    )
    return ms.MatrixElement(
        api.index(),
        5,
        [ms.MatrixElement.momenta_in]
        + ([ms.MatrixElement.helicity_in] if sampled else []),
        [ms.MatrixElement.matrix_element_out, ms.MatrixElement.helicity_index_out],
    )


def helicity_integrand(alphas_file, context, sampler, **options):
    cuts = ms.Cuts(
        [
            ms.CutItem(
                observable=ms.Observable(
                    [11, -11, 1, -1, 21], ms.Observable.obs_pt, [[1, -1, 21]]
                ),
                min=20.0,
            )
        ]
    )
    mapping = ms.PhaseSpaceMapping(
        TOPOLOGY, CM_ENERGY, permutations=[[0, 1, 2, 3, 4]], leptonic=True, cuts=cuts
    )
    diff_xs = ms.DifferentialCrossSection(
        matrix_element=helicity_matrix_element(context, sampler is not None),
        cm_energy=CM_ENERGY,
        running_coupling=None,
        energy_scale=ms.CachedScale(),
    )
    return ms.Integrand(
        mapping,
        [diff_xs],
        running_coupling=ms.RunningCoupling(ms.AlphaSGrid(alphas_file)),
        energy_scale=ms.EnergyScale(5, 91.188),
        channel_indices=[0],
        **({} if sampler is None else {"discrete_helicity": sampler}),
        **options,
    )


def test_helicity_sampling(tmp_path):
    """One helicity per point: the cross section is that of the sum, and the
    probabilities go to the shares of the helicities without adaptive_discrete."""
    context, alphas_file = make_context(str(tmp_path), 2)
    statuses = []
    for setup in ("sum", "sample"):
        sampler = None
        if setup == "sample":
            sampler = ms.DiscreteSampler([4], "helicity")
            sampler.initialize_globals(context)
        config = make_config()
        config.target_count = 5000
        channel = ms.ChannelEventGenerator(
            contexts=[context],
            integrand=helicity_integrand(alphas_file, context, sampler),
            event_file=os.path.join(str(tmp_path), f"events_{setup}.npy"),
            weight_file=os.path.join(str(tmp_path), f"weights_{setup}.npy"),
            config=config,
            subprocess_index=0,
            name=f"helicity_{setup}",
            histograms=None,
        )
        generator = ms.EventGenerator([context], [channel], seed=7, config=config)
        generator.survey()
        generator.generate()
        statuses.append(generator.status())
    p = probabilities(context, sampler.prob_names()[0])
    assert p.sum() == pytest.approx(1.0, rel=1e-12)
    # moved from 1/4, the vanishing helicity is dropped
    assert p[1] == 0.0
    assert p[0] < 0.25 < p[2]
    summed, sampled = statuses
    error = np.hypot(summed.error, sampled.error)
    assert abs(summed.mean - sampled.mean) < 5 * error


def test_helicity_input_needs_a_sampler(tmp_path):
    context, alphas_file = make_context(str(tmp_path), 1)
    sampler = ms.DiscreteSampler([4], "helicity")
    with pytest.raises(ValueError, match="helicity_in"):
        ms.Integrand(
            ms.PhaseSpaceMapping(
                TOPOLOGY, CM_ENERGY, permutations=[[0, 1, 2, 3, 4]], leptonic=True
            ),
            [
                ms.DifferentialCrossSection(
                    matrix_element=helicity_matrix_element(context, False),
                    cm_energy=CM_ENERGY,
                    running_coupling=None,
                    energy_scale=ms.CachedScale(),
                )
            ],
            discrete_helicity=sampler,
        )


@pytest.mark.parametrize("drop_cuts_and_rescale", [False, True])
def test_helicity_training_density(drop_cuts_and_rescale, tmp_path):
    """The MadNIS training output: the density includes the helicity."""
    context, alphas_file = make_context(str(tmp_path), 1)
    sampler = ms.DiscreteSampler([4], "helicity")
    sampler.initialize_globals(context)
    flow = ms.Flow(input_dim=5, condition_dim=0, prefix="flow")
    flow.initialize_globals(context, 1)
    cwnet = ms.ChannelWeightNetwork(channel_count=1, particle_count=5, prefix="cwnet")
    cwnet.initialize_globals(context, 1)
    integrand = helicity_integrand(
        alphas_file,
        context,
        sampler,
        adaptive_map=flow,
        chan_weight_net=cwnet,
        madnis_training=True,
        drop_cuts_and_rescale=drop_cuts_and_rescale,
    )
    function = integrand.function()
    count = 2000
    outputs = ms.FunctionRuntime(function, context).call(
        [np.array([count], dtype=np.int64)]
    )
    # full_weight, weight, latent, adaptive_prob, channel_index, channel_weights,
    # cwnet_input, channel_index_in_group, discrete_helicity_index
    outputs = [np.from_dlpack(output) for output in outputs]
    weight, latent, prob, index, helicity = (outputs[i] for i in (1, 2, 3, 7, 8))
    assert set(helicity) == {0, 1, 2, 3}
    (density,) = ms.FunctionRuntime(
        ms.IntegrandProbability(integrand).function(), context
    ).call([latent, index, helicity])
    density = np.from_dlpack(density)
    np.testing.assert_allclose(outputs[0] * density, weight, rtol=1e-10)
    if drop_cuts_and_rescale:
        density = density * count / len(weight)
    np.testing.assert_allclose(prob, density, rtol=1e-10)


def test_helicity_flow_with_prior(tmp_path):
    """The helicity network starts from its prior, never chooses a helicity
    without one, and keeps the share of the floor."""
    torch = pytest.importorskip("torch")
    context, alphas_file = make_context(str(tmp_path), 1)
    sampler = ms.DiscreteSampler([4], "helicity")
    sampler.initialize_globals(context)
    prior = np.array([0.2, 0.0, 0.5, 0.3])
    name = sampler.prob_names()[0]
    context.get_global(name).torch()[0] = torch.from_numpy(prior)
    flow = ms.Flow(input_dim=5, condition_dim=0, prefix="flow")
    flow.initialize_globals(context, 1)
    cwnet = ms.ChannelWeightNetwork(channel_count=1, particle_count=5, prefix="cwnet")
    cwnet.initialize_globals(context, 1)
    helicity_flow = ms.DiscreteFlow(
        [4], "helicity_flow", condition_dim=5, prior_name=name, prior_floor=0.1
    )
    helicity_flow.initialize_globals(context, 1)
    integrand = helicity_integrand(
        alphas_file,
        context,
        helicity_flow,
        adaptive_map=flow,
        chan_weight_net=cwnet,
        madnis_training=True,
        drop_cuts_and_rescale=False,
    )
    function = integrand.function()
    prob_function = ms.IntegrandProbability(integrand).function()
    count = 5000

    def density(latent, index, helicity):
        (result,) = ms.FunctionRuntime(prob_function, context).call(
            [latent, index, helicity.astype(np.int32)]
        )
        return np.from_dlpack(result)

    for trained in (False, True):
        if trained:
            rng = np.random.default_rng(3)
            # sorted, since their order depends on the C++ standard library
            for parameter in sorted(
                n for n, _ in helicity_flow.forward_function().globals
            ):
                if parameter != name:
                    values = context.get_global(parameter).torch()
                    values += torch.from_numpy(0.3 * rng.normal(size=values.shape))
        outputs = ms.FunctionRuntime(function, context).call(
            [np.array([count], dtype=np.int64)]
        )
        outputs = [np.from_dlpack(output) for output in outputs]
        latent, prob, index, helicity = (outputs[i] for i in (2, 3, 7, 8))
        assert set(helicity) == {0, 2, 3}
        np.testing.assert_allclose(prob, density(latent, index, helicity), rtol=1e-10)
        shares = np.array(
            [density(latent, index, np.full(count, hel)) for hel in range(4)]
        )
        shares /= shares.sum(axis=0)
        if trained:
            assert shares[0].std() > 0.01
            assert (shares >= 0.1 * prior[:, None] * (1 - 1e-12)).all()
        else:
            np.testing.assert_allclose(shares, np.tile(prior, (count, 1)).T, atol=1e-12)


def test_flow_prior_arguments():
    for arguments in (
        {"prior_floor": 0.1},
        {"condition_dim": 2, "logit_bound": 1.0},
        {"prior_name": "prior"},
        {"prior_name": "prior", "condition_dim": 2, "dims_with_prior": [0]},
        {"prior_name": "prior", "condition_dim": 2, "prior_floor": 1.0},
    ):
        with pytest.raises(ValueError, match="DiscreteFlow"):
            ms.DiscreteFlow([4], "flow", **arguments)
