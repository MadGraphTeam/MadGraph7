"""The integral must not depend on when a channel stops (PlannedIntegral).

A channel stops when it has enough unweighted events. A batch that missed the
tail of the weights has a low integral and a low maximum weight, so it stops the
channel more often than a batch that found the tail. The integral of the last
batch, or of all points, is then biased low, by several per cent for channels
that get only a few events.
"""

import json

import madspace as ms
import numpy as np
import pytest
from test_weighting_steps import (
    generate,
    make_config,
    make_context,
    make_integrand,
    python_matrix_element,
)

pytestmark = pytest.mark.cpu_only

CHANNELS = 30
SEEDS = 8
TAIL_FRACTION = 2.5e-4
TAIL_WEIGHT = 1000.0


def flat_me(momenta):
    return np.ones(len(momenta))


def tailed_me(momenta):
    """A few points, which no grid can find, carry 20 % of the integral. The third
    iteration of the survey (4000 points) misses them all with a probability of 37 %.
    """
    in_tail = np.mod(momenta[:, 3, 1] * 1e4, 1.0) < TAIL_FRACTION
    return 1.0 + TAIL_WEIGHT * in_tail


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """The integral of one channel."""
    run_dir = str(tmp_path_factory.mktemp("reference"))
    status, _, _ = generate(run_dir, flat_me, target_count=200000)
    assert status.error / status.mean < 0.003
    return status.mean * (1.0 + TAIL_FRACTION * TAIL_WEIGHT)


@pytest.fixture(scope="module", params=[2, 20])
def low_statistics(request, tmp_path_factory):
    """Identical channels, which only differ in their random numbers. Without points
    from the tail, the survey gives far more events than the target, but with one
    such point fewer than 20."""
    results = []
    for seed in range(SEEDS):
        status, _, channels = generate(
            str(tmp_path_factory.mktemp("low")),
            tailed_me,
            target_count=CHANNELS * request.param,
            pt_mins=(20.0,) * CHANNELS,
            seed=100 + seed,
            threads=4,
            config_kwargs={"cpu_batch_size": 1000, "max_overweight_truncation": 0.01},
        )
        results.append((status, [channel.status() for channel in channels]))
    return results


def test_integral_unbiased_with_few_events(low_statistics, reference):
    means = [status.mean / CHANNELS for status, _ in low_statistics]
    error = np.std(means, ddof=1) / np.sqrt(SEEDS)
    # precise enough to see the bias of the last batch or of all points
    assert error / reference < 0.03
    assert abs(np.mean(means) - reference) < 3.0 * error


def test_unweighting_step_unbiased(tmp_path, reference):
    """The tail is only in the matrix element of the step."""
    results = [
        generate(
            str(tmp_path / str(seed)),
            flat_me,
            ["unweight"],
            step_me=tailed_me,
            target_count=CHANNELS * 20,
            pt_mins=(20.0,) * CHANNELS,
            grouped=tuple(range(CHANNELS)),
            seed=100 + seed,
            threads=4,
            config_kwargs={"cpu_batch_size": 1000, "max_overweight_truncation": 0.01},
        )
        for seed in range(SEEDS)
    ]
    means = [status.mean / CHANNELS for status, _, _ in results]
    error = np.std(means, ddof=1) / np.sqrt(SEEDS)
    assert error / reference < 0.03
    assert abs(np.mean(means) - reference) < 3.0 * error


def test_error_covers_the_spread(low_statistics, reference):
    values = np.array(
        [
            (channel.mean, channel.error)
            for _, channels in low_statistics
            for channel in channels
        ]
    )
    rms = np.sqrt(np.mean((values[:, 0] - reference) ** 2))
    quoted = np.sqrt(np.mean(values[:, 1] ** 2))
    assert rms == pytest.approx(quoted, rel=0.25)


def test_channels_have_their_events(low_statistics):
    for status, channels in low_statistics:
        assert status.done
        assert sum(channel.count_target for channel in channels) == status.count_target
        for channel in channels:
            assert channel.count_unweighted >= channel.count_target


def test_independent_of_threads(tmp_path):
    results = [
        generate(
            str(tmp_path / str(threads)),
            tailed_me,
            target_count=100,
            pt_mins=(20.0, 40.0, 60.0),
            threads=threads,
        )
        for threads in (1, 4)
    ]
    (status_a, events_a, _), (status_b, events_b, _) = results
    assert np.array_equal(events_a, events_b)
    assert (status_a.mean, status_a.error) == (status_b.mean, status_b.error)


def test_gridpack_plans_the_first_batch(tmp_path):
    """A gridpack knows the efficiency and the integral to expect, so that the first
    batch of a run counts in the integral. They must not enter the results."""
    globals_file = str(tmp_path / "globals.tar")

    def generate_from(channel_jsons, seed):
        context = ms.Context(ms.cpu_device(), 2)
        python_matrix_element(context, flat_me, ("matrix_element",))
        context.load_globals(globals_file)
        config = make_config()
        config.target_count = 100
        channels = [
            ms.ChannelEventGenerator.load_json(
                channel_json,
                [context],
                event_file=str(tmp_path / f"loaded_events.{i}.npy"),
                weight_file=str(tmp_path / f"loaded_weights.{i}.npy"),
                config=config,
            )
            for i, channel_json in enumerate(channel_jsons)
        ]
        generator = ms.EventGenerator([context], channels, seed=seed, config=config)
        generator.generate()
        return generator.status()

    context, alphas_file = make_context(str(tmp_path), 2)
    matrix_element = python_matrix_element(context, flat_me, ("matrix_element",))
    channels = [
        ms.ChannelEventGenerator(
            contexts=[context],
            integrand=make_integrand(alphas_file, matrix_element, pt_min),
            event_file=str(tmp_path / f"events.{i}.npy"),
            weight_file=str(tmp_path / f"weights.{i}.npy"),
            config=make_config(),
            subprocess_index=0,
            name=str(i),
            histograms=None,
        )
        for i, pt_min in enumerate((20.0, 60.0))
    ]
    generator = ms.EventGenerator([context], channels, seed=1, config=make_config())
    generator.survey()
    context.save_globals(globals_file)

    planned = [json.loads(channel.to_json()) for channel in channels]
    unplanned = [
        {key: value for key, value in channel.items() if key != "expected"}
        for channel in planned
    ]
    wrong = [
        {**channel, "expected": {"efficiency": 1.0, "abs_integral": 1.0}}
        for channel in planned
    ]
    planned, unplanned, wrong = (
        generate_from([json.dumps(channel) for channel in channel_jsons], seed=2)
        for channel_jsons in (planned, unplanned, wrong)
    )
    assert planned.done and unplanned.done and wrong.done
    # one batch per channel is enough, without a plan the first one is not used
    assert planned.count < unplanned.count
    # the same first batch, whatever the plan expected
    assert (wrong.mean, wrong.count) == (planned.mean, planned.count)
    assert abs(unplanned.mean - planned.mean) < 4.0 * np.hypot(
        unplanned.error, planned.error
    )
