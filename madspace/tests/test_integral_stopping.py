"""The integral must not depend on when a channel stops (PlannedIntegral).

A channel stops when it has enough unweighted events. A batch that missed the
tail of the weights has a low integral and a low maximum weight, so it stops the
channel more often than a batch that found the tail. The integral of the last
batch, or of all points, is then biased low, by several per cent for channels
that get only a few events.
"""

import json
import os

import madspace as ms
import numpy as np
import pytest
from test_event_stream import PIDS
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


def test_steps_unbiased_with_dropped_events(tmp_path, reference):
    """The tail is only in the matrix element of the integrand. It decides whether the
    survey iterates again and drops the events of the last iteration."""
    results = [
        generate(
            str(tmp_path / str(seed)),
            tailed_me,
            ["unweight"],
            step_me=flat_me,
            target_count=CHANNELS * 2,
            pt_mins=(20.0,) * CHANNELS,
            grouped=tuple(range(CHANNELS)),
            seed=100 + seed,
            threads=4,
            config_kwargs={
                "cpu_batch_size": 1000,
                "max_overweight_truncation": 0.01,
                "survey_max_iters": 4,
            },
        )
        for seed in range(SEEDS)
    ]
    exact = reference / (1.0 + TAIL_FRACTION * TAIL_WEIGHT)
    means = [status.mean / CHANNELS for status, _, _ in results]
    error = np.std(means, ddof=1) / np.sqrt(SEEDS)
    assert error / exact < 0.03
    assert abs(np.mean(means) - exact) < 3.0 * error


def rare_me(momenta):
    """Zero, except for one point in 1e4."""
    return 1.0 * (np.mod(momenta[:, 3, 1] * 1e4, 1.0) < 1e-4)


@pytest.mark.parametrize("survey_max_iters", [3, 4])
def test_survey_with_zeros_only(tmp_path, reference, survey_max_iters):
    """About half of the surveys only find zeros. Without optional iterations, the last
    one must not fix a part of the integral to zero either."""
    exact = reference / (1.0 + TAIL_FRACTION * TAIL_WEIGHT) * 1e-4
    results = [
        generate(
            str(tmp_path / str(seed)),
            rare_me,
            target_count=100,
            seed=1000 + seed,
            threads=4,
            config_kwargs={
                "cpu_batch_size": 1000,
                "survey_max_iters": survey_max_iters,
            },
        )
        for seed in range(12)
    ]
    for status, events, _ in results:
        assert len(events) == 100
        assert status.mean > 0.0
        assert np.all(events["weight"] > 0.0)
    pulls = [(status.mean - exact) / status.error for status, _, _ in results]
    assert abs(np.mean(pulls)) < 4.0 / np.sqrt(len(pulls))
    assert np.sqrt(np.mean(np.square(pulls))) < 1.7


def test_pilot_batch_does_not_enter_the_integral(tmp_path, reference):
    """Without a survey, the first batch of a channel only serves to plan the next
    ones. It must not replace their integral if they only find zeros."""

    def few_me(momenta):
        return 1.0 * (np.mod(momenta[:, 3, 1] * 1e4, 1.0) < 5e-4)

    exact = reference / (1.0 + TAIL_FRACTION * TAIL_WEIGHT) * 5e-4
    count = 50
    means = []
    for seed in range(24):
        _, _, channels = generate(
            str(tmp_path / str(seed)),
            [flat_me] + [few_me] * count,
            target_count=100,
            pt_mins=(20.0,) * (count + 1),
            seed=100 + seed,
            threads=4,
            config_kwargs={"cpu_batch_size": 1000},
            survey=False,
        )
        means.append(np.mean([channel.status().mean for channel in channels[1:]]))
    error = np.std(means, ddof=1) / np.sqrt(len(means))
    assert error / exact < 0.06
    assert abs(np.mean(means) - exact) < 3.0 * error


@pytest.mark.parametrize("count", [1, 3])
def test_events_if_only_the_pilot_batch_was_nonzero(tmp_path, count):
    """With one event, the batches with a weight often only find zeros. The run still
    needs an integral and an event."""
    for seed in range(12):
        status, events, _ = generate(
            str(tmp_path / str(seed)),
            rare_me,
            target_count=1,
            pt_mins=(20.0,) * count,
            seed=100 + seed,
            threads=4,
            config_kwargs={"cpu_batch_size": 1000},
            survey=False,
        )
        assert status.done
        assert status.mean > 0.0
        assert len(events) == 1
        assert np.all(events["weight"] > 0.0)


def make_channels(run_dir, matrix_element, count, threads=1, histograms=None, **kwargs):
    os.makedirs(run_dir, exist_ok=True)
    context, alphas_file = make_context(run_dir, threads)
    matrix_element = python_matrix_element(context, matrix_element, ("matrix_element",))
    config = make_config()
    for key, value in kwargs.items():
        setattr(config, key, value)
    channels = [
        ms.ChannelEventGenerator(
            contexts=[context],
            integrand=make_integrand(alphas_file, matrix_element),
            event_file=os.path.join(run_dir, f"events.{i}.npy"),
            weight_file=os.path.join(run_dir, f"weights.{i}.npy"),
            config=config,
            subprocess_index=0,
            name=str(i),
            histograms=histograms,
        )
        for i in range(count)
    ]
    return context, channels, config


def test_non_finite_weight_after_the_integral(tmp_path):
    """The third iteration completes the integral, so that a non-finite weight in the
    fourth one does not enter it. It still has to stop the run."""
    calls = []

    def matrix_element(momenta):
        calls.append(len(momenta))
        values = np.ones(len(momenta))
        if len(calls) == 3:
            # does not reach the precision
            values[0] = 1e6
        elif len(calls) > 3:
            values[5] = np.nan
        return values

    # one job, and so one call, per iteration
    context, channels, config = make_channels(
        str(tmp_path),
        matrix_element,
        1,
        target_count=10,
        survey_max_iters=4,
        cpu_batch_size=10000,
    )
    generator = ms.EventGenerator([context], channels, seed=1, config=config)
    with pytest.raises(RuntimeError, match="non-finite integral in channel '0'"):
        generator.survey()
        generator.generate()
    assert len(calls) == 4


def test_survey_reaches_the_precision(tmp_path):
    counts = []
    for precision in (0.02, 0.005):
        context, channels, config = make_channels(
            str(tmp_path),
            flat_me,
            2,
            threads=4,
            survey_max_iters=30,
            survey_target_precision=precision,
        )
        generator = ms.EventGenerator([context], channels, seed=1, config=config)
        generator.survey()
        for channel in channels:
            status = channel.status()
            assert status.error < precision * status.mean
            assert status.iterations < 15
            # almost as precise as the average over all points
            error = status.rel_std_dev * status.mean / np.sqrt(status.count)
            assert status.error < 1.3 * error
        counts.append(generator.status().count)
    # not more points than needed: 16 times for a precision 4 times as high
    assert counts[1] < 30 * counts[0]


def rare_tail_me(momenta):
    return 1.0 + 200.0 * (np.mod(momenta[:, 3, 1] * 1e4, 1.0) < 1e-3)


def mild_tail_me(momenta):
    return (np.mod(momenta[:, 3, 1] * 1e4, 1.0) + 1e-12) ** -0.45


@pytest.mark.parametrize(
    # with the relative standard deviation of the weights
    "matrix_element, precision, rel_std_dev",
    [(rare_tail_me, 0.02, 8.0), (mild_tail_me, 0.003, 2.4)],
    ids=["rare_tail", "mild_tail"],
)
@pytest.mark.parametrize("target_count", [100, 100000])
def test_optional_iterations_improve_the_integral(
    tmp_path, matrix_element, precision, rel_std_dev, target_count
):
    """With tails, more iterations are needed than the first ones suggest. They have to
    improve the integral, whatever the number of events that may be generated later."""
    for seed in range(8):
        context, channels, config = make_channels(
            str(tmp_path / str(seed)),
            matrix_element,
            1,
            threads=4,
            target_count=target_count,
            survey_max_iters=30,
            survey_target_precision=precision,
        )
        generator = ms.EventGenerator([context], channels, seed=seed, config=config)
        generator.survey()
        status = channels[0].status()
        assert status.iterations < 30
        assert status.error < precision * status.mean
        # not many more points than needed
        assert status.count < 2.0 * (rel_std_dev / precision) ** 2


def test_generation_keeps_the_survey_precision(tmp_path, reference):
    """The survey has more than enough events, and stops long before its last possible
    iteration. The weight left for those must not go to a batch that is too small."""
    exact = reference / (1.0 + TAIL_FRACTION * TAIL_WEIGHT)
    pulls = []
    for seed in range(8):
        context, channels, config = make_channels(
            str(tmp_path / str(seed)),
            flat_me,
            1,
            threads=4,
            target_count=100,
            survey_max_iters=30,
            survey_target_precision=0.01,
        )
        generator = ms.EventGenerator([context], channels, seed=seed, config=config)
        generator.survey()
        survey_count = generator.status().count
        generator.generate()
        status = generator.status()
        assert status.error < 0.01 * status.mean
        assert status.count < 3 * survey_count
        pulls.append((status.mean - exact) / status.error)
    assert abs(np.mean(pulls)) < 4.0 / np.sqrt(len(pulls))


def test_dropped_closing_batches(tmp_path):
    """The survey gives most channels their events, about 1400, but does not complete
    their integrals. The closing batches are queued, but most of them are not started
    yet when the target is changed."""
    context, channels, config = make_channels(str(tmp_path), flat_me, 20)
    config.target_count = 20 * 1350
    generator = ms.EventGenerator([context], channels, seed=1, config=config)
    generator.survey()
    counts = [channel.status().count for channel in channels]
    generator.set_target_count(20 * 10)
    generator.generate()
    assert generator.status().count_target == 20 * 10
    for channel, count in zip(channels, counts):
        assert channel.status().count > count


def signed_me(momenta):
    return np.sin(momenta[:, 3, 1] / 50.0) + 0.1


@pytest.mark.parametrize("survey_only", [True, False])
def test_histograms_add_up_to_the_integral(tmp_path, survey_only):
    pt = ms.Observable(PIDS, ms.Observable.obs_pt, [[2]])
    context, channels, config = make_channels(
        str(tmp_path),
        signed_me,
        2,
        threads=2,
        histograms=ms.ObservableHistograms([ms.HistItem(pt, 0.0, 300.0, 5)]),
        target_count=5000,
    )
    generator = ms.EventGenerator([context], channels, seed=1, config=config)
    generator.survey()
    if not survey_only:
        generator.generate()
    (hist,) = generator.histograms()
    assert sum(hist.bin_values) == pytest.approx(generator.status().mean, rel=1e-9)
    error = np.sqrt(np.sum(np.square(hist.bin_errors)))
    assert error == pytest.approx(generator.status().error, rel=0.2)


def test_error_with_a_growing_maximum(tmp_path):
    """The maximum weight grows until the end, so that far more points are needed than
    the efficiency of the survey suggests. If this is not foreseen, most of them do not
    improve the integral."""
    ratios = []
    for seed in range(4):
        context, channels, config = make_channels(
            str(tmp_path / str(seed)),
            mild_tail_me,
            2,
            threads=4,
            target_count=10000,
            max_overweight_truncation=0.01,
            freeze_max_weight_after=10000,
        )
        generator = ms.EventGenerator([context], channels, seed=seed, config=config)
        generator.survey()
        generator.generate()
        for channel in channels:
            status = channel.status()
            # of the average over all points of the last grid
            error = status.rel_std_dev * status.mean / np.sqrt(status.count_opt)
            ratios.append(status.error / error)
    assert np.mean(ratios) < 1.3
