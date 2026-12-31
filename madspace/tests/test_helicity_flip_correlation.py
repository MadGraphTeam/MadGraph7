"""The spin-correlated matrix element from the helicity-flip interferences of a library
(UMAMI_OUT_HELICITY_FLIP of MadMatrix) in MatrixElement: against |v.M|^2 of random
amplitudes M^mu with the polarization vectors of HELAS (vxxxxx), and against a library
that has both outputs. The selection of diagrams of MatrixElement as well."""

import numpy as np
import pytest

import madspace as ms

ORDERS = 2
PARTICLES = 5
# an incoming and an outgoing vector boson
LEGS = [1, 3]
HELICITIES = [(-1, 1, 1, -1, 1), (1, 1, -1, 1, 1)]
BATCH = 1000
ME = ms.MatrixElement


def vxxxxx(momentum, helicity, nsv):
    """The space components of the polarization vector of a massless vector boson."""
    energy, x, y, z = momentum
    pt = np.hypot(x, y)
    root = np.sqrt(0.5)
    if pt == 0.0:
        return np.array([-helicity * root, 1j * nsv * np.copysign(root, z), 0.0])
    factor = z / (energy * pt) * root * helicity
    return np.array(
        [
            -x * factor - 1j * nsv * y / pt * root,
            -y * factor + 1j * nsv * x / pt * root,
            helicity * pt / energy * root,
        ]
    )


@pytest.fixture(scope="module")
def points():
    """Momenta, spin legs, vectors orthogonal to their leg, the squared orders and
    interferences of random amplitudes, and |v.M|^2."""
    rng = np.random.default_rng(5)
    momenta = rng.normal(size=(BATCH, PARTICLES, 4))
    momenta[: BATCH // 4, LEGS, 1:3] = 0.0  # along the z axis, in both directions
    momenta[..., 0] = np.linalg.norm(momenta[..., 1:], axis=-1)
    legs = np.stack([rng.choice([-1, *LEGS], BATCH), np.full(BATCH, -1)], 1)
    vectors = rng.normal(size=(BATCH, 2, 4))
    orders = np.zeros((BATCH, ORDERS))
    flips = np.zeros((BATCH, ORDERS, len(LEGS), 2))
    expected = np.zeros((BATCH, ORDERS))
    for i in range(BATCH):
        # per order the amplitudes of the other helicities, vectors in space
        for o in range(ORDERS):
            total = rng.uniform(1.0, 2.0)
            for k, leg in enumerate(LEGS):
                p = momenta[i, leg]
                amplitude = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
                nsv = -1 if leg < 2 else 1
                m = {h: amplitude @ vxxxxx(p, h, nsv) for h in (1, -1)}
                square = sum((np.abs(v) ** 2).sum() for v in m.values())
                # the same squared matrix element for every leg
                scale = total / square
                reference = HELICITIES[0][leg]
                flip = scale * (m[-reference] * m[reference].conj()).sum()
                flips[i, o, k] = flip.real, flip.imag
                if legs[i, 0] == leg:
                    # the part of v along the momentum does not contribute, with v^0
                    # from v.p = 0
                    v = vectors[i, 0]
                    v[0] = v[1:] @ p[1:] / p[0]
                    transverse = v[1:] - v[0] * p[1:] / p[0]
                    c = {h: transverse @ vxxxxx(p, h, nsv).conj() for h in (1, -1)}
                    expected[i, o] = (
                        scale * (np.abs(sum(c[h] * m[h] for h in (1, -1))) ** 2).sum()
                    )
            orders[i, o] = total
    return momenta, legs.astype(np.int32), vectors, orders, flips, expected


def library(context, outputs, results, **metadata):
    """A library that looks its results up by the first momentum component."""

    def function(momenta, *_):
        index = np.searchsorted(results["key"], np.asarray(momenta)[:, 0, 1])
        values = tuple(np.ascontiguousarray(results[name][index]) for name in outputs)
        return values if len(values) > 1 else values[0]

    return context.add_matrix_element(
        ms.PythonFunction(
            function,
            metadata.pop("inputs", ["momenta"]),
            outputs,
            particle_count=PARTICLES,
            squared_order_count=ORDERS,
            **metadata,
        )
    )


def evaluate(context, element, *arguments):
    function = ms.FunctionRuntime(element.function(), context)
    result = function(*arguments)
    # a single output is not in a tuple
    single = len(element.outputs()) == 1
    return [np.asarray(v) for v in ([result] if single else result)]


@pytest.mark.parametrize("with_orders", [True, False])
def test_spin_correlation(points, with_orders):
    momenta, legs, vectors, orders, flips, expected = points
    sort = np.argsort(momenta[:, 0, 1])
    context = ms.Context(device=ms.cpu_device(), thread_count=2)
    results = dict(key=momenta[sort, 0, 1], squared_orders=orders[sort])
    api = library(
        context,
        ["squared_orders", "helicity_flip"],
        dict(results, helicity_flip=flips[sort]),
        helicity_flip_legs=LEGS,
        helicities=HELICITIES,
        helicity_count=len(HELICITIES),
    )
    assert api.helicity_flip_legs() == LEGS
    assert api.helicity_flip_references() == [HELICITIES[0][leg] for leg in LEGS]
    inputs = [ME.momenta_in, ME.spin_legs_in, ME.spin_vectors_in]
    outputs = [ME.spin_correlated_out]
    if with_orders:
        outputs.append(ME.squared_orders_out)
    result = evaluate(context, ME(api, inputs, outputs), momenta, legs, vectors)
    np.testing.assert_allclose(result[0], expected, rtol=1e-12, atol=1e-12)
    if with_orders:
        np.testing.assert_array_equal(result[1], orders)
    calls, count, seconds = api.call_statistics()
    assert calls >= 1 and count == BATCH and seconds > 0
    # a library with the output is asked for it
    native = library(
        context,
        ["squared_orders", "spin_correlated"],
        dict(results, spin_correlated=expected[sort]),
        inputs=["momenta", "spin_legs", "spin_vectors"],
    )
    theirs = evaluate(context, ME(native, inputs, outputs), momenta, legs, vectors)
    np.testing.assert_array_equal(theirs[0], expected)


def test_no_vector_boson(points):
    """Without a vector boson the spin correlation is zero, with no legs to ask for."""
    momenta, legs, vectors, orders, _, _ = points
    sort = np.argsort(momenta[:, 0, 1])
    context = ms.Context(device=ms.cpu_device(), thread_count=2)
    api = library(
        context,
        ["squared_orders"],
        dict(key=momenta[sort, 0, 1], squared_orders=orders[sort]),
    )
    element = ME(
        api.index(),
        PARTICLES,
        [ME.momenta_in, ME.spin_legs_in, ME.spin_vectors_in],
        [ME.squared_orders_out, ME.spin_correlated_out],
        squared_order_count=ORDERS,
        spin_from_flips=True,
    )
    result = evaluate(context, element, momenta, legs, vectors)
    np.testing.assert_array_equal(result[0], orders)
    np.testing.assert_array_equal(result[1], np.zeros((BATCH, ORDERS)))


def test_diagrams(points):
    momenta = points[0]
    sort = np.argsort(momenta[:, 0, 1])
    amp2 = np.random.default_rng(7).uniform(size=(BATCH, 4))
    context = ms.Context(device=ms.cpu_device(), thread_count=2)
    api = library(
        context,
        ["diagram_amp2"],
        dict(key=momenta[sort, 0, 1], diagram_amp2=amp2[sort]),
        diagram_count=4,
    )
    element = ME(api, [ME.momenta_in], [ME.diagram_amp2_out], diagrams=[3, 0, 2])
    assert element.diagram_count() == 3
    np.testing.assert_array_equal(
        evaluate(context, element, momenta)[0], amp2[:, [3, 0, 2]]
    )
    with pytest.raises(ValueError, match="no diagram 4"):
        ME(api, [ME.momenta_in], [ME.diagram_amp2_out], diagrams=[4])


def test_refusals(points):
    inputs = [ME.momenta_in, ME.spin_legs_in, ME.spin_vectors_in]
    options = dict(squared_order_count=1, spin_from_flips=True)
    with pytest.raises(ValueError, match="needs the momenta"):
        ME(0, PARTICLES, inputs[:1], [ME.spin_correlated_out], **options)
    with pytest.raises(ValueError, match="reference helicity"):
        ME(0, PARTICLES, inputs, [ME.spin_correlated_out], flip_legs=[1], **options)
    with pytest.raises(ValueError, match="helicities 1 and -1"):
        ME(
            0,
            PARTICLES,
            inputs,
            [ME.spin_correlated_out],
            flip_legs=[1],
            flip_references=[0],
            **options,
        )
