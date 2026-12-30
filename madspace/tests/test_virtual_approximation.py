"""Tests of the approximation of the virtual of the NLO integrands, the
instruction virtual_approximation: its features and its value against numpy, and
the logarithms of massless quarks, which it has exactly.

The fit of its coefficients (NLOIterationState) is tested with the generator
integrands in test_fks_generator.py and test_cs_generator.py."""

import itertools

import numpy as np
import pytest
from test_cs_insertion import born_points, default_context, insertion

import madspace as ms

CF = 4.0 / 3.0


def approximation(momenta, born, color, ren_scale, coefficients):
    """The outputs of the instruction, the approximation and its features."""
    names = ("momenta", "born", "color", "ren_scale", "coefficients")
    inputs = [
        np.ascontiguousarray(a, dtype=float)
        for a in (momenta, born, color, ren_scale, coefficients)
    ]
    types = [ms.Type(ms.DataType.float64, ms.batch_size, a.shape[1:]) for a in inputs]
    orders, features = inputs[-1].shape[1:]
    fb = ms.FunctionBuilder(
        ms.NamedTypes(list(zip(names, types))),
        ms.NamedTypes(
            [
                ("approximation", ms.batch_float_array(orders)),
                ("features", ms.batch_float_array(features)),
            ]
        ),
    )
    out = fb.virtual_approximation(*(fb.input(k) for k in range(len(inputs))))
    for k, value in enumerate(out):
        fb.output(k, value)
    out = ms.FunctionRuntime(fb.function(), default_context())(*inputs)
    return [np.asarray(v) for v in out]


def expected_features(momenta, born, color, ren_scale):
    """The features by their definition."""
    metric = np.array([1.0, -1.0, -1.0, -1.0])
    total, links = born.sum(1), color.sum(1)
    pairs = list(itertools.combinations(range(momenta.shape[1]), 2))
    products = {
        (k, l): (momenta[:, k] * momenta[:, l]) @ metric
        for k, l in itertools.combinations_with_replacement(range(momenta.shape[1]), 2)
    }
    logarithms = [np.log(np.abs(2 * products[p]) / ren_scale**2) for p in pairs]
    features = [total]
    for power in (1, 2):
        features.append(
            sum(links[:, k, l] * x**power for (k, l), x in zip(pairs, logarithms))
        )
    # the relative velocities of the pairs
    betas = [
        np.sqrt(1 - products[k, k] * products[l, l] / products[k, l] ** 2)
        for k, l in pairs
    ]
    features.append(
        sum(links[:, k, l] * (1 / b - 1) for (k, l), b in zip(pairs, betas))
    )
    for x in logarithms:
        features += [total * x, total * x**2]
    return np.stack(features, axis=1)


@pytest.mark.parametrize(
    "masses", [(0.0, 0.0, 173.0, 173.0), (0.0, 0.0, 173.0, 80.0, 0.0)]
)
def test_features(masses):
    """The features by their definition and the approximation as their sum with
    the coefficients, for several Born and NLO orders, finite without a Born."""
    points, n = 37, len(masses)
    rng = np.random.default_rng(n)
    momenta = born_points(masses, points, seed=n)
    born = rng.uniform(0.1, 2.0, (points, 2))
    color = rng.normal(size=(points, 2, n, n))
    color = color + color.swapaxes(2, 3)
    ren_scale = rng.uniform(50.0, 500.0, points)
    coefficients = rng.normal(size=(points, 3, 4 + n * (n - 1)))
    ours, features = approximation(momenta, born, color, ren_scale, coefficients)
    expected = expected_features(momenta, born, color, ren_scale)
    scale = np.abs(expected).max(1)[:, None]
    assert (np.abs(features - expected) <= 1e-11 * scale).all()
    np.testing.assert_allclose(
        ours, np.einsum("ioa,ia->io", coefficients, features), rtol=1e-12, atol=1e-10
    )
    zero = np.zeros
    ours, features = approximation(
        zero((2, n, 4)), zero((2, 2)), zero((2, 2, n, n)), zero(2), coefficients[:2]
    )
    assert (ours == 0).all() and (features == 0).all()


def test_massless_quarks():
    """The first three features span the finite part of the insertion operator
    of Catani and Seymour for massless quarks, whose logarithms are those of
    the virtual: the pairs have the same function of their invariant."""
    points = 40
    rng = np.random.default_rng(5)
    momenta = born_points([0.0] * 4, points, seed=5)
    born = rng.uniform(0.5, 2.0, points)
    # color conservation, the pairs of a leg sum up to -C_F B
    share = rng.dirichlet(np.ones(3), points) * -CF * born[:, None]
    color = np.zeros((points, 1, 4, 4))
    for value, pairs in zip(
        share.T, [[(0, 1), (2, 3)], [(0, 2), (1, 3)], [(0, 3), (1, 2)]]
    ):
        for k, l in pairs:
            color[:, 0, k, l] = color[:, 0, l, k] = value
    for k in range(4):
        color[:, 0, k, k] = CF * born
    ren_scale = rng.uniform(100.0, 1000.0, points)
    finite, _ = insertion([1, -1, 2, -2], [0.0] * 4, momenta, color, ren_scale)
    features = expected_features(momenta, born[:, None], color, ren_scale)
    fit = np.linalg.lstsq(features[:, :3], finite[:, 0], rcond=None)[0]
    coefficients = np.zeros((points, 1, features.shape[1]))
    coefficients[:, 0, :3] = fit
    ours, _ = approximation(momenta, born[:, None], color, ren_scale, coefficients)
    np.testing.assert_allclose(ours, finite, rtol=1e-10)
    # the ratio to the Born alone is far off
    ratio = finite[:, 0] / born
    assert ratio.std() > 0.1 * np.abs(ratio).mean()
