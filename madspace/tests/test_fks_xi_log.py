"""The logarithmic sampling of xi of an incoming emitter (FKSRadiation
XiSampling logarithmic, isr_xi_hat_log of MadGraph7): log(1 - xi) uniform in
the xi_hat u of the quadratic sampling. At the same random numbers but that of
xi, the event and its counter-events are those of the quadratic sampling at
the random number r' with r'^2 the quadratic xi_hat of the logarithmic one,
and the weights differ by the chain rule, (r_xi / r') d xi_hat / d u, which
the kinematics give as xi_jacobian. Final-state emitters keep the quadratic
sampling."""

import numpy as np
import pytest
import torch
from madspace_testing import default_context

import madspace as ms

SQRT_S = 1000.0
STINY = 1e-6
BATCH = 400


def to_torch(x):
    return torch.as_tensor(np.asarray(x)).to(torch.get_default_device())


def to_numpy(x):
    return torch.as_tensor(x).cpu().numpy()


def madfks_xi_hat(u, xi_min, x_j):
    """isr_xi_hat_log of genps_fks_radiation.f: xi_hat and d xi_hat / d u
    for 1 - xi between 1 - xi_min and 1 - xi_max = x_j, with x_j itself
    for 1 - xi_max (1 - xi_max loses digits for small x_j)."""
    z_hi, z_lo = 1 - xi_min, x_j
    el = np.log(z_hi / z_lo)
    norm = 2 * np.exp(-el / 2) * np.sinh(el / 2)
    xi_hat = 2 * np.exp(-el * u / 2) * np.sinh(el * u / 2) / norm
    return np.clip(xi_hat, 0, 1), el * np.exp(-el * u) / norm


def born(masses=(0.0, 0.0), **options):
    return ms.PhaseSpaceMapping(
        [0.0, 0.0, *masses],
        SQRT_S,
        leptonic=False,
        mode=ms.PhaseSpaceMapping.TChannelMode.rambo,
        **options,
    )


# (i_fks, j_fks) of u u~ > e+ e- g: the gluon off both incoming quarks, and of
# u u~ > d d~ g: off an incoming and an outgoing quark
CONFIGURATIONS = {
    "initial": ([0.0, 0.0], [(4, 0), (4, 1)]),
    "mixed": ([0.0, 0.0], [(4, 0), (4, 2)]),
}


def kinematics(mapping, r, index):
    runtime = ms.FunctionRuntime(
        ms.FKSKinematics(mapping).function(), default_context()
    )
    names = list(mapping.counter_event_types().keys())
    out = runtime.call(
        [
            to_torch(r),
            torch.as_tensor(index, dtype=torch.int32).to(torch.get_default_device()),
        ]
    )
    return dict(zip(names, (to_numpy(o) for o in out)))


@pytest.mark.parametrize("s_hat_min", [0.0, 300.0**2])
@pytest.mark.parametrize("name", list(CONFIGURATIONS))
def test_against_quadratic(name, s_hat_min):
    """The events and weights of the logarithmic sampling against those of the
    quadratic one at r'."""
    masses, pairs = CONFIGURATIONS[name]
    mappings = {
        kind: ms.FKSConfigurationMapping(
            born(masses), pairs, s_hat_min=s_hat_min, xi_sampling=kind
        )
        for kind in ("quadratic", "logarithmic")
    }
    log = mappings["logarithmic"]
    dim = log.random_dim()
    rng = np.random.default_rng(31)
    r = 0.01 + 0.98 * rng.random((BATCH, dim))
    index = rng.integers(0, len(pairs), BATCH).astype(np.int32)
    ours = kinematics(log, r, index)
    assert "xi_jacobian" not in mappings["quadratic"].counter_event_types().keys()
    # the quadratic xi_hat of the logarithmic one
    u = STINY + (1 - STINY) * r[:, dim - 3] ** 2
    incoming = np.array([pairs[k][1] < 2 for k in index])
    x_j = np.where(
        np.array([pairs[k][1] == 0 for k in index]), ours["born_x1"], ours["born_x2"]
    )
    s_born = ours["born_x1"] * ours["born_x2"] * SQRT_S**2
    xi_min = np.where(s_hat_min > s_born, 1 - s_born / max(s_hat_min, 1e-300), 0.0)
    active = incoming & (1 - x_j > xi_min)
    xi_hat, jacobian = madfks_xi_hat(u, xi_min, x_j)
    xi_hat = np.where(active, xi_hat, u)
    jacobian = np.where(active, jacobian, 1.0)
    np.testing.assert_allclose(ours["xi_hat"], xi_hat, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(ours["xi_jacobian"], jacobian, rtol=1e-12)
    # the quadratic sampling at r'
    r_prime = r.copy()
    r_prime[:, dim - 3] = np.sqrt((xi_hat - STINY) / (1 - STINY))
    theirs = kinematics(mappings["quadratic"], r_prime, index)
    chain = r[:, dim - 3] / r_prime[:, dim - 3] * jacobian
    for key in ours:
        if key == "xi_jacobian":
            continue
        if key == "weight" or key.endswith("_det"):
            np.testing.assert_allclose(
                ours[key], theirs[key] * chain, rtol=1e-11, atol=0, err_msg=key
            )
        elif key == "born_weight":
            np.testing.assert_allclose(ours[key], theirs[key], rtol=1e-14, err_msg=key)
        else:
            scale = SQRT_S if "momenta" in key or "p_i_hat" in key else 1.0
            np.testing.assert_allclose(
                ours[key], theirs[key], rtol=0, atol=1e-11 * scale, err_msg=key
            )
    # final-state emitters and empty ranges of xi keep the quadratic sampling
    assert active.any()
    assert (~active).any() == (name == "mixed" or s_hat_min > 0)


@pytest.mark.parametrize("name", list(CONFIGURATIONS))
def test_round_trip(name):
    masses, pairs = CONFIGURATIONS[name]
    mapping = ms.FKSConfigurationMapping(born(masses), pairs, xi_sampling="logarithmic")
    rng = np.random.default_rng(32)
    r = 0.02 + 0.96 * rng.random((BATCH, mapping.random_dim()))
    index = to_torch(rng.integers(0, len(pairs), BATCH).astype(np.int32))
    momenta, x1, x2, det = mapping.map_forward([to_torch(r)], [index])
    r_inv, det_inv = mapping.map_inverse([momenta, x1, x2], [index])
    np.testing.assert_allclose(to_numpy(r_inv), r, rtol=0, atol=1e-9)
    np.testing.assert_allclose(to_numpy(det) * to_numpy(det_inv), 1.0, rtol=1e-9)


@pytest.mark.parametrize("j_fks", [0, 1, 2])
def test_single_configuration(j_fks):
    """FKSMapping with the logarithmic sampling is the FKSConfigurationMapping
    of its configuration, and its inverse recovers the random numbers. A
    final-state emitter keeps the quadratic sampling, xi_jacobian 1."""
    single = ms.FKSMapping(born(), 4, j_fks, xi_sampling="logarithmic")
    several = ms.FKSConfigurationMapping(
        born(), [(4, j_fks)], xi_sampling="logarithmic"
    )
    rng = np.random.default_rng(33)
    r = 0.02 + 0.96 * rng.random((BATCH, single.random_dim()))
    index = np.zeros(BATCH, dtype=np.int32)
    ours = kinematics(several, r, index)
    runtime = ms.FunctionRuntime(ms.FKSKinematics(single).function(), default_context())
    names = list(single.counter_event_types().keys())
    theirs = dict(zip(names, (to_numpy(o) for o in runtime.call([to_torch(r)]))))
    assert "xi_jacobian" in names
    assert theirs["xi_jacobian"].shape == (BATCH,)
    if j_fks == 2:
        np.testing.assert_array_equal(theirs["xi_jacobian"], 1.0)
    for key in names:
        np.testing.assert_allclose(
            ours[key], theirs[key], rtol=1e-13, atol=1e-13 * SQRT_S, err_msg=key
        )
    momenta, x1, x2, det = single.map_forward([to_torch(r)])
    r_inv, det_inv = single.map_inverse([momenta, x1, x2])
    np.testing.assert_allclose(to_numpy(r_inv), r, rtol=0, atol=1e-9)
    np.testing.assert_allclose(to_numpy(det) * to_numpy(det_inv), 1.0, rtol=1e-9)


def test_volume():
    """At a fixed Born the integral of the weight over the random number of xi
    is that of the quadratic sampling (Gauss-Legendre in r_xi)."""
    nodes, weights = np.polynomial.legendre.leggauss(200)
    r_xi = 0.5 * (nodes + 1)
    results = {}
    for kind in ("quadratic", "logarithmic"):
        mapping = ms.FKSMapping(born(), 4, 0, xi_sampling=kind)
        dim = mapping.random_dim()
        r = np.tile(np.linspace(0.3, 0.7, dim), (len(r_xi), 1))
        r[:, dim - 3] = r_xi
        momenta, x1, x2, det = mapping.map_forward([to_torch(r)])
        # a smooth function of the energy of i
        e_i = to_numpy(momenta)[:, 4, 0]
        results[kind] = 0.5 * np.sum(weights * to_numpy(det) * (1 + e_i / SQRT_S))
    np.testing.assert_allclose(results["logarithmic"], results["quadratic"], rtol=1e-8)


def test_rejections():
    with pytest.raises(ValueError, match="asymmetric"):
        ms.FKSRadiation(4, 4, 0, initial_map="symmetric", xi_sampling="logarithmic")
    with pytest.raises(ValueError, match="asymmetric map and hadron beams"):
        ms.FKSConfigurationMapping(
            born(), [(4, 0)], initial_map="symmetric", xi_sampling="logarithmic"
        )
    # a final-state emitter does not take it
    ms.FKSRadiation(4, 4, 2, initial_map="symmetric", xi_sampling="logarithmic")
    ms.FKSConfigurationMapping(
        born(), [(4, 2)], initial_map="symmetric", xi_sampling="logarithmic"
    )
