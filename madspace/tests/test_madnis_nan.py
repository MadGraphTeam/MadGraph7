"""MadNIS training with channels that return nan, and with equal channels."""

import math

import pytest
import test_madnis_channel_dropping
from madspace_testing import new_context
from test_madnis_channel_dropping import CHANNEL_COUNT, build_integrands

import madspace as ms

pytestmark = pytest.mark.cpu_only


def train(tmp_path, nan_channels=(), **options):
    context = new_context()
    integrands, cwnet = build_integrands(context, tmp_path, [[0]] * CHANNEL_COUNT)
    for channel in nan_channels:
        # a flow with nan parameters only generates nan
        function = integrands[channel].function()
        for name, _ in function.globals:
            if name.startswith(f"test.flow{channel}."):
                context.get_global(name).torch().fill_(math.nan)
    config = ms.MadnisConfig()
    config.batches = 12
    config.log_interval = 4
    config.integration_history_length = 4
    config.cpu_generator_batch_size = 100
    config.batch_size_offset = 64
    config.batch_size_per_channel = 64
    config.generator_target_size_factor = 2
    for name, value in options.items():
        setattr(config, name, value)
    opt_context = new_context()
    opt_context.copy_globals_from(context)
    training = ms.MadnisTraining(
        context, opt_context, config, integrands, cwnet, 1234, 0, []
    )
    for batch in range(config.batches):
        training.train_step(batch)
    return training.active_channels()


@pytest.mark.parametrize("nan_channels", [[1], [0, 1, 2]])
def test_nan_is_reported(tmp_path, nan_channels):
    with pytest.raises(
        RuntimeError,
        match=f"variance of channel {nan_channels[0]} was not finite in any of the "
        "last 4 batches",
    ):
        train(tmp_path, nan_channels, channel_dropping_interval=100)


def test_nan_in_all_channels_with_channel_dropping(tmp_path):
    with pytest.raises(RuntimeError, match="variance of channel 0 was not finite"):
        train(tmp_path, [0, 1, 2], channel_dropping_interval=4)


def test_nan_channel_is_dropped_with_a_warning(tmp_path):
    messages = []
    ms.Logger.set_log_handler(lambda level, message: messages.append(message))
    try:
        active = train(tmp_path, [1], channel_dropping_interval=4)
    finally:
        ms.Logger.clear_log_handler()
    assert active == [0, 2]
    assert any("dropped channel 1, because" in message for message in messages)


@pytest.mark.parametrize("uniform_channel_ratio", [0.0, 0.5, 1.0])
def test_single_channel(tmp_path, monkeypatch, uniform_channel_ratio):
    # with a ratio of one, nothing is left for the distribution by variance
    monkeypatch.setattr(test_madnis_channel_dropping, "CHANNEL_COUNT", 1)
    active = train(tmp_path, uniform_channel_ratio=uniform_channel_ratio)
    assert active == [0]
