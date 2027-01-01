"""The multi-channel MadNIS loss does not depend on the units of the integrand."""

import pytest
import torch
from madspace_testing import default_context, new_context, rand
from test_madnis_channel_dropping import build_integrands

import madspace as ms
from madspace.torch import FunctionModule

CHANNEL_COUNT = 5
BATCH_SIZE = 9


@pytest.fixture(scope="module")
def loss_module():
    fb = ms.FunctionBuilder(
        ms.NamedTypes(
            [
                ("vars", ms.batch_float_array(CHANNEL_COUNT)),
                ("abs_means", ms.batch_float_array(CHANNEL_COUNT)),
            ]
        ),
        ms.NamedTypes([("loss", ms.batch_float)]),
    )
    fb.output(0, fb.madnis_multi_channel_variance(fb.input(0), fb.input(1)))
    return FunctionModule(fb.function(), default_context())


@pytest.fixture
def channels():
    torch.manual_seed(3210)
    variances = 0.1 + rand(BATCH_SIZE, CHANNEL_COUNT, dtype=torch.float64)
    abs_means = 0.1 + rand(BATCH_SIZE, CHANNEL_COUNT, dtype=torch.float64)
    return variances, abs_means


def loss_and_gradient(loss_module, variances, abs_means):
    variances = variances.clone().requires_grad_()
    loss = loss_module(variances, abs_means)
    loss.sum().backward()
    return loss.detach(), variances.grad


@pytest.mark.parametrize("scale", [1e-30, 1e-12, 1e-8, 1e-6, 1.0, 1e3, 1e12])
def test_loss_is_independent_of_units(loss_module, channels, scale):
    variances, abs_means = channels
    expected_variances = variances.clone().requires_grad_()
    expected = (expected_variances.sqrt().sum(dim=1) / abs_means.sum(dim=1)) ** 2
    expected.sum().backward()

    loss, gradient = loss_and_gradient(
        loss_module, variances * scale**2, abs_means * scale
    )
    torch.testing.assert_close(loss, expected.detach(), rtol=1e-6, atol=0)
    torch.testing.assert_close(
        gradient * scale**2, expected_variances.grad, rtol=1e-6, atol=0
    )


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_gradient_is_finite_for_zero_variance(loss_module, channels, scale):
    variances, abs_means = channels
    variances[:, 1] = 0.0
    loss, gradient = loss_and_gradient(
        loss_module, variances * scale**2, abs_means * scale
    )
    assert torch.all(torch.isfinite(loss))
    assert torch.all(torch.isfinite(gradient))


def test_loss_is_infinite_if_all_weights_are_zero(loss_module):
    # MadnisTraining recognizes an infinite loss as diverged, but not NaN
    zeros = torch.zeros((BATCH_SIZE, CHANNEL_COUNT), dtype=torch.float64)
    with torch.no_grad():
        loss = loss_module(zeros, zeros)
    assert torch.all(torch.isposinf(loss))


@pytest.mark.cpu_only
def test_training_with_tiny_cross_section(tmp_path, monkeypatch):
    # The cross section of the flat test matrix element falls like 1 / CM_ENERGY^2
    monkeypatch.setattr("test_madnis_channel_dropping.CM_ENERGY", 1e10)
    context = new_context()
    integrands, cwnet = build_integrands(context, tmp_path, [[0], [0], [0]])
    config = ms.MadnisConfig()
    config.batches = 20
    config.log_interval = 1
    config.cpu_generator_batch_size = 100
    config.batch_size_offset = 64
    config.batch_size_per_channel = 64
    config.generator_target_size_factor = 2
    opt_context = new_context()
    opt_context.copy_globals_from(context)
    training = ms.MadnisTraining(
        context, opt_context, config, integrands, cwnet, 1234, 0, []
    )
    # train_step raises an error after more than 10 batches with a loss above 1e6
    for batch in range(config.batches):
        training.train_step(batch)
