"""The MadNIS training keeps the means and variances of the last
``integration_history_length`` batches, independent of ``log_interval``."""

import pytest
from madspace_testing import new_context
from test_madnis_channel_dropping import build_integrands

import madspace as ms

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("log_interval, history_length", [(5, 2), (2, 5), (3, 3)])
def test_log_interval_and_history_length(tmp_path, log_interval, history_length):
    context = new_context()
    integrands, cwnet = build_integrands(context, tmp_path, [[0], [0], [0]])
    config = ms.MadnisConfig()
    config.batches = 12
    config.log_interval = log_interval
    config.integration_history_length = history_length
    config.cpu_generator_batch_size = 100
    config.batch_size_offset = 64
    config.batch_size_per_channel = 64
    config.generator_target_size_factor = 2
    opt_context = new_context()
    opt_context.copy_globals_from(context)
    training = ms.MadnisTraining(
        context, opt_context, config, integrands, cwnet, 1234, 0, []
    )
    for batch in range(config.batches):
        training.train_step(batch)
