"""Masses per event in PhaseSpaceMapping (event_masses, the masses condition).

The masses of the external particles can be a condition of the mapping
instead of fixed by its topology, for events whose masses follow from their
flavors (shower masses of MC@NLO events, b quarks among light jets) or that
scan a mass. The outgoing masses of the topology are then lower bounds.

  * With the masses of the topology the mapping is the one without the
    condition, forward and inverse, cuts and permutations included.
  * Without cuts an event is the event of the mapping built with its masses,
    for any mix of masses in a batch, the 2 -> 1 case and decays included.
    The masses come in the order of the momenta, also where a permutation
    moves particles of different masses.
  * The momenta are on the shell of the event masses and the inverse gives
    back the random numbers, for continuous masses with cuts.
  * The floor on s_hat from the pair masses of three particles, which falls
    as their masses rise, is built per event.
"""

import json
import math
import os

import numpy as np
import pytest
from madspace_testing import to_numpy

import madspace as ms

# numpy inputs, which madspace runs on the CPU
pytestmark = pytest.mark.cpu_only

PSM = ms.PhaseSpaceMapping
O = ms.Observable
TEST_DATA = os.path.join(os.path.dirname(os.path.realpath(__file__)), "test_data")
E_CM = 13000.0
M_TOP, M_W, W_W, M_B = 173.0, 80.4, 2.1, 4.7
N = 1000
TTGG_PIDS = [21, 21, 6, -6, 21, 21]


def ttgg(index, outgoing_masses=None):
    """The topology of a diagram of g g > t t~ g g and its permutations."""
    with open(os.path.join(TEST_DATA, "ttgg.json")) as f:
        d = json.load(f)[index]
    out = d["outgoing_masses"] if outgoing_masses is None else outgoing_masses
    topology = ms.Topology(
        ms.Diagram(
            d["incoming_masses"],
            out,
            [ms.Propagator(*p) for p in d["propagators"]],
            d["vertices"],
        )
    )
    return topology, d["permutations"]


def jet_cuts(pids, pt=20.0, eta=4.0, dr=0.4, top_pair=None):
    items = [
        ms.CutItem(O(pids, O.obs_pt, [O.jet_pids]), min=pt),
        ms.CutItem(O(pids, O.obs_eta_abs, [O.jet_pids]), max=eta),
        ms.CutItem(O(pids, O.obs_delta_r, [O.jet_pids, O.jet_pids]), min=dr),
    ]
    if top_pair is not None:
        items.append(ms.CutItem(O(pids, O.obs_pair_mass, [[6, -6]]), min=top_pair))
    return ms.Cuts(items)


def pair_cuts(minimum):
    """g g > g g g with every pair mass of the final state above minimum."""
    pids = [21] * 5
    return ms.Cuts([ms.CutItem(O(pids, O.obs_pair_mass, [[21], [21]]), min=minimum)])


def top_decay(outgoing_masses):
    """t > b W+ (> mu+ nu_mu) with the masses of b, mu+ and nu_mu."""
    return ms.Topology(
        ms.Diagram(
            [M_TOP],
            list(outgoing_masses),
            [ms.Propagator(mass=M_W, width=W_W, pdg_id=24)],
            [["i0", "o0", "p0"], ["p0", "o1", "o2"]],
        )
    )


TT = [0.0, 0.0, M_TOP, M_TOP, 0.0, 0.0]

# name -> (make(masses, cuts, **kwargs), masses of the topology, cuts,
# permutations, mirror). make builds the mapping for the external masses
# given, incoming first, with or without the cuts.
CASES = {
    "propagator": (
        lambda m, cuts, **kw: PSM(ttgg(7, m[2:])[0], E_CM, cuts=cuts, **kw),
        TT,
        jet_cuts(TTGG_PIDS),
        1,
        False,
    ),
    # a pair cut on the tops and the pt and delta R cuts of the gluons: the
    # floor of the root from the pair masses is above the others
    "propagator_pair_floor_permutations_mirror": (
        lambda m, cuts, **kw: PSM(
            ttgg(0, m[2:])[0],
            E_CM,
            cuts=cuts,
            permutations=ttgg(0)[1],
            beam_rapidity=0.3,
            mirror_beams=True,
            **kw,
        ),
        TT,
        jet_cuts(TTGG_PIDS, top_pair=400.0),
        2,
        True,
    ),
    "rambo": (
        lambda m, cuts, **kw: PSM(
            ttgg(21, m[2:])[0], E_CM, t_channel_mode=PSM.rambo, cuts=cuts, **kw
        ),
        TT,
        jet_cuts(TTGG_PIDS),
        1,
        False,
    ),
    "chili": (
        lambda m, cuts, **kw: PSM(
            ttgg(21, m[2:])[0], E_CM, t_channel_mode=PSM.chili, cuts=cuts, **kw
        ),
        TT,
        jet_cuts(TTGG_PIDS),
        1,
        False,
    ),
    "color_ordered": (
        lambda m, cuts, **kw: PSM(
            m,
            1000.0,
            leptonic=True,
            mode=PSM.color_ordered,
            cuts=cuts,
            color_ordered=ms.ColorOrderedMapping.Options([0, 2, 3, 4, 5, 1]),
            **kw,
        ),
        [0.0, 0.0, M_B, M_B, 0.0, 0.0],
        jet_cuts([11, -11, 5, -5, 2, -2], pt=10.0, eta=5.0),
        1,
        False,
    ),
    "three_jet_pair_floor": (
        lambda m, cuts, **kw: PSM(m, E_CM, mode=PSM.propagator, cuts=cuts, **kw),
        [0.0] * 5,
        pair_cuts(150.0),
        1,
        False,
    ),
    "decay": (
        lambda m, cuts, **kw: PSM(top_decay(m[1:]), M_TOP, **kw),
        [M_TOP, M_B, 0.0, 0.0],
        None,
        1,
        False,
    ),
    "leptonic": (
        lambda m, cuts, **kw: PSM(m, 1000.0, leptonic=True, cuts=cuts, **kw),
        [0.0, 0.0, M_TOP, M_TOP],
        None,
        1,
        False,
    ),
    "two_to_one": (
        lambda m, cuts, **kw: PSM(m, E_CM, beam_rapidity=-0.4, **kw),
        [0.0, 0.0, 125.0],
        None,
        1,
        False,
    ),
}


def inputs_for(mapping, rng, n=N):
    inputs = [rng.random((n, mapping.random_dim()))]
    if mapping.discrete_dim():
        inputs.append(rng.integers(0, 2, (n, mapping.discrete_dim())).astype(np.int32))
    return inputs


def forward(mapping, inputs, conditions):
    return [to_numpy(x) for x in mapping.map_forward(inputs, conditions)]


def inverse(mapping, outputs, conditions):
    return [to_numpy(x) for x in mapping.map_inverse(outputs[:3], conditions)]


def mass(p):
    m2 = p[..., 0] ** 2 - np.sum(p[..., 1:] ** 2, axis=-1)
    return np.sqrt(np.abs(m2))


def assert_same(a, b, rtol=1e-8, det_rtol=1e-6):
    """Outputs of forward maps (momenta, x1, x2, det) equal to rounding:
    momenta relative to the largest energy of the event, the rest relative
    to itself. Events outside the physical region have momenta that are not finite in both.
    A weight can take more of the rounding: near the end of a range, as a
    2 -> 2 scattering close to its threshold, a width is a difference of two
    close numbers (where masses are 0 the fixed mapping takes s_hat itself
    for (sqrt(s_hat) - m)^2)."""
    for k, (x, y) in enumerate(zip(a, b)):
        if x.ndim == 3:
            bad = ~np.isfinite(y)
            assert np.array_equal(~np.isfinite(x), bad)
            x, y = np.where(bad, 0.0, x), np.where(bad, 0.0, y)
            scale = np.max(np.abs(y[..., 0]), axis=1)[:, None, None]
            worst = np.max(np.abs(x - y) / np.maximum(scale, 1e-300))
            assert worst <= rtol, f"momenta differ by {worst:.3g} of the energy"
        else:
            last = k == len(a) - 1
            np.testing.assert_allclose(x, y, rtol=det_rtol if last else rtol)


def assert_same_inverse(inv, inv_fixed, random, det, atol=1e-8):
    """Outputs of inverse maps (random numbers, det) equal to rounding, for
    the events with a weight that the fixed mapping takes back to their
    random numbers (an inverse loses precision at the edges of a range)."""
    good = (det > 0.0) & np.all(np.abs(inv_fixed[0] - random) < 1e-7, axis=1)
    assert np.count_nonzero(good) > np.count_nonzero(det > 0.0) * 0.9
    np.testing.assert_allclose(inv[0][good], inv_fixed[0][good], rtol=0.0, atol=atol)
    np.testing.assert_allclose(inv[1][good], inv_fixed[1][good], rtol=1e-6)


def assert_on_shell(p, masses, rtol=1e-9):
    """p^2 = m^2 to rounding, relative to the energy squared."""
    p2 = p[..., 0] ** 2 - np.sum(p[..., 1:] ** 2, axis=-1)
    worst = np.max(np.abs(p2 - masses**2) / p[..., 0] ** 2)
    assert worst <= rtol, f"p^2 - m^2 is {worst:.3g} of E^2"


def test_masses_condition():
    fixed = PSM(TT, E_CM)
    assert not fixed.event_masses()
    assert list(fixed.forward_function().inputs.keys()) == ["random"]
    mapping = PSM(TT, E_CM, mirror_beams=True, event_masses=True)
    assert mapping.event_masses()
    # mirror_index, then the masses of all particles of the event
    inputs = mapping.forward_function().inputs
    assert list(inputs.keys()) == ["random", "mirror_index", "masses"]
    assert list(inputs.values()[2].type.shape) == [6]


@pytest.mark.parametrize("name", CASES)
def test_masses_of_the_topology(name):
    """With the masses of the topology per event, the mapping is the one
    without the condition."""
    make, masses, cuts, permutations, mirror = CASES[name]
    rng = np.random.default_rng(11)
    fixed = make(masses, cuts)
    mapping = make(masses, cuts, event_masses=True)
    inputs = inputs_for(fixed, rng)
    conditions = []
    event_masses = np.tile(masses, (N, 1))
    if permutations > 1:
        index = rng.integers(0, permutations, N).astype(np.int32)
        conditions.append(index)
        # the masses follow the particles into the slots of the event
        event_masses = np.asarray(masses)[np.asarray(ttgg(0)[1])[index]]
    if mirror:
        conditions.append(rng.integers(0, 2, N).astype(np.int32))
    out_fixed = forward(fixed, inputs, conditions)
    out = forward(mapping, inputs, conditions + [event_masses])
    assert_same(out, out_fixed)
    assert np.count_nonzero(out[-1]) > N // 10
    if name == "two_to_one":
        return
    inv_fixed = inverse(fixed, out_fixed, conditions)
    inv = inverse(mapping, out, conditions + [event_masses])
    assert_same_inverse(inv, inv_fixed, inputs[0], out_fixed[-1])


# per case two sets of masses (incoming first) for the events of one batch;
# the topology has the smaller of the two for every particle
MASS_SETS = {
    "propagator": (TT, [0.0, 0.0, 175.0, 174.0, 0.75, 1.5]),
    "rambo": (TT, [0.0, 0.0, 175.0, 171.0, 4.7, 0.0]),
    "chili": (TT, [0.0, 0.0, 169.0, 177.0, 1.5, 4.7]),
    "color_ordered": ([0.0, 0.0, M_B, M_B, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.5, 0.0]),
    "decay": ([M_TOP, M_B, 0.0, 0.0], [M_TOP, 4.2, 0.1057, 0.0]),
    "leptonic": ([0.0, 0.0, M_TOP, M_TOP], [0.0, 0.0, 160.0, 190.0]),
    "two_to_one": ([0.0, 0.0, 125.0], [0.0, 0.0, 91.1876]),
}


@pytest.mark.parametrize("name", MASS_SETS)
def test_event_is_that_of_its_masses(name):
    """Every event of a batch with two sets of masses is the event of the
    mapping built with its masses. Without cuts, whose floors are built
    with the masses of the topology."""
    make = CASES[name][0]
    set_a, set_b = (np.asarray(m) for m in MASS_SETS[name])
    lower = list(np.minimum(set_a, set_b))
    rng = np.random.default_rng(23)
    mapping = make(lower, None, event_masses=True)
    inputs = inputs_for(mapping, rng)
    which = rng.integers(0, 2, N)
    event_masses = np.where(which[:, None] == 0, set_a, set_b)
    out = forward(mapping, inputs, [event_masses])
    inv = None if name == "two_to_one" else inverse(mapping, out, [event_masses])
    for k, masses in enumerate((set_a, set_b)):
        fixed = make(list(masses), None)
        rows = which == k
        out_fixed = forward(fixed, inputs, [])
        assert_same([x[rows] for x in out], [x[rows] for x in out_fixed])
        if inv is not None:
            inv_fixed = inverse(fixed, out_fixed, [])
            assert_same_inverse(
                [x[rows] for x in inv],
                [x[rows] for x in inv_fixed],
                inputs[0][rows],
                out_fixed[-1][rows],
            )


def test_permutations_of_particles_with_other_masses():
    """The masses come in the order of the event: with a permutation that
    swaps a top and a b quark, each takes its mass into its new slot, and
    the event is that of the masses of the topology."""
    masses = [0.0, 0.0, M_TOP, M_B, 0.0, 0.0]
    permutations = [[0, 1, 2, 3, 4, 5], [0, 1, 3, 2, 5, 4]]
    kwargs = dict(permutations=permutations, beam_rapidity=0.5)
    fixed = PSM(ttgg(17, masses[2:])[0], E_CM, **kwargs)
    mapping = PSM(ttgg(17, [0.0] * 4)[0], E_CM, event_masses=True, **kwargs)
    rng = np.random.default_rng(5)
    inputs = inputs_for(fixed, rng)
    index = rng.integers(0, 2, N).astype(np.int32)
    event_masses = np.asarray(masses)[np.asarray(permutations)[index]]
    out = forward(mapping, inputs, [index, event_masses])
    out_fixed = forward(fixed, inputs, [index])
    # the fixed mapping reads the masses of the swapped slots off the momenta
    assert_same(out, out_fixed)
    assert_on_shell(out[0], event_masses)
    inv = inverse(mapping, out, [index, event_masses])
    inv_fixed = inverse(fixed, out_fixed, [index])
    assert_same_inverse(inv, inv_fixed, inputs[0], out_fixed[-1])


@pytest.mark.parametrize(
    "diagram, mode",
    [(7, PSM.propagator), (21, PSM.propagator), (21, PSM.rambo), (21, PSM.chili)],
)
def test_mass_scan(diagram, mode):
    """A top mass per event between 160 and 190 GeV, with cuts: the momenta
    are on the shell of the event masses and conserve momentum, and the
    inverse gives back the random numbers and the inverse weight."""
    lower = [0.0, 0.0, 160.0, 160.0, 0.0, 0.0]
    mapping = PSM(
        ttgg(diagram, lower[2:])[0],
        E_CM,
        t_channel_mode=mode,
        cuts=jet_cuts(TTGG_PIDS, top_pair=400.0),
        beam_rapidity=0.2,
        event_masses=True,
    )
    rng = np.random.default_rng(31)
    inputs = inputs_for(mapping, rng)
    event_masses = np.tile(lower, (N, 1))
    event_masses[:, 2:4] = rng.uniform(160.0, 190.0, (N, 2))
    p, x1, x2, det = forward(mapping, inputs, [event_masses])
    ok = det > 0.0
    assert np.count_nonzero(ok) > N // 20
    assert np.all(det >= 0.0)
    assert_on_shell(p[ok], event_masses[ok])
    np.testing.assert_allclose(
        np.sum(p[ok, 2:], axis=1), np.sum(p[ok, :2], axis=1), rtol=1e-10, atol=1e-7
    )
    s_hat = mass(p[ok, 0] + p[ok, 1]) ** 2
    np.testing.assert_allclose(s_hat, x1[ok] * x2[ok] * E_CM**2, rtol=1e-10)
    r, det_inv = inverse(mapping, [p, x1, x2], [event_masses])
    np.testing.assert_allclose(r[ok], inputs[0][ok], atol=1e-8)
    np.testing.assert_allclose(det_inv[ok] * det[ok], 1.0, rtol=1e-8)


def test_two_to_one_line_shape():
    """2 -> 1 with the mass per event: tau = m^2 / s per event."""
    mapping = PSM([0.0, 0.0, 0.0], E_CM, event_masses=True)
    rng = np.random.default_rng(3)
    r = rng.random((N, 1))
    m = rng.uniform(50.0, 150.0, N)
    event_masses = np.stack([np.zeros(N), np.zeros(N), m], axis=1)
    p, x1, x2, det = forward(mapping, [r], [event_masses])
    tau = m**2 / E_CM**2
    np.testing.assert_allclose(x1 * x2, tau, rtol=1e-12)
    assert_on_shell(p[:, 2], m)
    np.testing.assert_allclose(det, 2 * math.pi * np.abs(np.log(tau)) / E_CM**2)
    r_inv, det_inv = inverse(mapping, [p, x1, x2], [event_masses])
    np.testing.assert_allclose(r_inv, r, atol=1e-12)
    np.testing.assert_allclose(det_inv * det, 1.0, rtol=1e-12)


def test_pair_floor_per_event():
    """Three gluons of 60 GeV per event, on a massless topology, with every
    pair mass above 150 GeV. The pair masses bound sqrt(s_hat) by
    sqrt(3 150^2 - sum m^2), sqrt(3) 150 GeV for massless gluons and less for
    massive ones. The mapping builds the floor with the masses of the event:
    its events are those of the fixed masses, and some lie below the
    massless floor."""
    massive = [0.0, 0.0, 60.0, 60.0, 60.0]
    make, massless, cuts, _, _ = CASES["three_jet_pair_floor"]
    fixed = make(massive, cuts)
    mapping = make(massless, cuts, event_masses=True)
    rng = np.random.default_rng(7)
    n = 20_000
    inputs = inputs_for(mapping, rng, n)
    out = forward(mapping, inputs, [np.tile(massive, (n, 1))])
    out_fixed = forward(fixed, inputs, [])
    assert_same(out, out_fixed)
    p, det = out[0], out[-1]
    sqrt_s_hat = mass(p[:, 0] + p[:, 1])
    assert np.all(sqrt_s_hat[det > 0.0] > math.sqrt(3 * 150.0**2 - 3 * 60.0**2))
    assert np.any((det > 0.0) & (sqrt_s_hat < math.sqrt(3) * 150.0))
