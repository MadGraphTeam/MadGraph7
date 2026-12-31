"""The shower scales of the S events of MC@NLO (MCatNLOShowerScale) against
MadFKS. At the points of the MC@NLO reference of test_data/mcatnlo
(mcatnlo_reference/make_mcatnlo_reference.py) the ends of the damping are
shower_scale_min and shower_scale_max of every history (MCSCALES), and the
reference scale is that of get_global_ref_scale of the Fortran provider
(MC_SCALE), the smallest scale of the clustering of cluster_and_reweight of
cluster.f. At random Born kinematics of the provider outputs the reference
scale is that of the provider for processes with more clusterings: 2 -> 3 at
hadron and lepton colliders with the Z near and away from its mass shell
(IsBreitWigner), initial-state gluons and quarks, the t-channels and massive
quarks of g g > t t~, dressed leptons and a 2 -> 1 Born.
"""

import os

import numpy as np
import pytest
from fks_testing import FKS_OUTPUTS, fks_output
from mcatnlo_testing import FILES, OUTPUTS, channel_histories, process_name

import madspace as ms

RTOL = 1e-12
needs_outputs = pytest.mark.skipif(
    not FKS_OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no outputs"
)
# the subprocesses of the provider outputs with random Born kinematics: the
# output, the P* directory and the largest rapidity of the partonic frame
RANDOM_CASES = [
    ("pp_epemj", "P0_uux_emepg", 1.5),
    ("pp_epemj", "P0_gu_uemep", 1.5),
    ("pp_epemj", "P0_dxg_dxemep", 1.5),
    ("epem_jjj", "P0_epem_uuxg", 0.0),
    ("epem_ttx", "P0_epem_ttx", 1.0),
    ("pp_ttx", "P0_gg_ttx", 1.5),
    ("pp_wp", "P0_udx_wp", 1.5),
]


@pytest.fixture(scope="module")
def context():
    return ms.Context(device=ms.cpu_device())


def shower_scales(context, generator, momenta, channels, random):
    runtime = ms.FunctionRuntime(generator.function(), context)
    out = runtime(
        np.asarray(momenta, dtype=float),
        np.asarray(channels, dtype=np.int32),
        np.asarray(random, dtype=float),
    )
    return [np.asarray(x) for x in out]


def two_body(mass, m1, m2, rng):
    p = np.sqrt(max((mass**2 - (m1 + m2) ** 2) * (mass**2 - (m1 - m2) ** 2), 0.0))
    p /= 2 * mass
    cos = rng.uniform(-1, 1)
    sin = np.sqrt(1 - cos**2)
    phi = rng.uniform(0, 2 * np.pi)
    n = p * np.array([sin * np.cos(phi), sin * np.sin(phi), cos])
    return np.array([np.hypot(p, m1), *n]), np.array([np.hypot(p, m2), *-n])


def boost(p, q):
    """p from the rest frame of q into the frame of q."""
    qq = q[1:] @ q[1:]
    if qq == 0:
        return p.copy()
    m = np.sqrt(q[0] ** 2 - qq)
    pq = p[1:] @ q[1:]
    factor = ((q[0] - m) * pq / qq + p[0]) / m
    return np.array([(p[0] * q[0] + pq) / m, *(p[1:] + q[1:] * factor)])


def born_points(masses, count, rng, energy, pair=None, resonance=None):
    """count Born kinematics (count, 2 + len(masses), 4) in the partonic
    frame at partonic energies up to energy, the final state from two-body
    decays in turn. pair: two final positions whose invariant mass is
    resonance[0] + resonance[1] t, t uniform in [-20, 20], for every other
    point, which puts a resonance of width resonance[1] on both sides of
    bwcutoff = 15."""
    n = len(masses)
    order = list(range(n))
    if pair is not None:
        order = [k for k in order if k not in pair] + list(pair)
    out = np.zeros((count, n + 2, 4))
    for c in range(count):
        if n == 1:
            mass = masses[0]
            final = [np.array([mass, 0.0, 0.0, 0.0])]
        else:
            mass = rng.uniform(sum(masses) + 1.0, energy)
            forced = None
            if pair is not None and c % 2 == 0:
                forced = resonance[0] + resonance[1] * rng.uniform(-20, 20)
                mass = max(mass, forced + sum(masses[k] for k in order[:-2]) + 5.0)
            final = [None] * n
            q = np.array([mass, 0.0, 0.0, 0.0])
            for step, k in enumerate(order[:-2]):
                rest = sum(masses[j] for j in order[step + 1 :])
                m_q = np.sqrt(q[0] ** 2 - q[1:] @ q[1:])
                if step == n - 3 and forced is not None:
                    m_rest = forced
                else:
                    m_rest = rng.uniform(rest, m_q - masses[k])
                a, b = two_body(m_q, masses[k], m_rest, rng)
                final[k], q = boost(a, q), boost(b, q)
            m_q = np.sqrt(max(q[0] ** 2 - q[1:] @ q[1:], 0.0))
            a, b = two_body(m_q, masses[order[-2]], masses[order[-1]], rng)
            final[order[-2]], final[order[-1]] = boost(a, q), boost(b, q)
        out[c, 0] = [mass / 2, 0, 0, mass / 2]
        out[c, 1] = [mass / 2, 0, 0, -mass / 2]
        out[c, 2:] = final
    return out


def boost_z(p, y):
    out = np.array(p)
    out[..., 0] = np.cosh(y) * p[..., 0] + np.sinh(y) * p[..., 3]
    out[..., 3] = np.sinh(y) * p[..., 0] + np.cosh(y) * p[..., 3]
    return out


def damping_inverse(r):
    return np.sqrt(r) / (np.sqrt(r) + np.sqrt(1 - r))


@needs_outputs
@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_against_madfks(path, context):
    """The reference scale of get_global_ref_scale and the ends of the
    damping of every history of the reference, the hard scale between them
    with damping_inv."""
    from madgraph.mg7.nlo.provider import FortranProvider

    from madspace.nlo.mcatnlo import mcatnlo_shower_scale

    output = fks_output(OUTPUTS[process_name(path)])
    rng = np.random.default_rng(7)
    checked = 0
    for data, channel, histories in channel_histories(path):
        if not histories:
            continue
        run_card = data["run_card"]
        iconfig = [
            point["iconfig"]
            for point in channel["points"]
            for fold in point["folds"]
            for _ in fold["histories"]
        ]
        p_born = np.array([h["p_born"] for h in histories])
        directory = os.path.join(output, "SubProcesses", channel["subprocess"])
        with FortranProvider(directory) as provider:
            channels = provider.channels()
            theirs = provider.mc_scale(p_born, iconfig)
        generator = mcatnlo_shower_scale(
            channel["fks_configurations"]["born_pdgs"],
            channels,
            data["param_card"]["mass"],
            int(run_card["lpp1"]) == 0 and int(run_card["lpp2"]) == 0,
            float(run_card["ebeam1"]) + float(run_card["ebeam2"]),
            shower_scale_factor=float(run_card["shower_scale_factor"]),
            bw_cutoff=float(run_card["bwcutoff"]),
        )
        r = rng.uniform(size=len(histories))
        reference, low, high, hard = shower_scales(
            context, generator, p_born, np.array(iconfig) - 1, r
        )
        np.testing.assert_allclose(reference, theirs, rtol=RTOL, atol=0)
        for h, lo, hi in zip(histories, low, high):
            connected = [k for k, s in enumerate(h["shower_scale_min"]) if s >= 0]
            assert connected
            for k in connected:
                np.testing.assert_allclose(lo, h["shower_scale_min"][k], rtol=RTOL)
                np.testing.assert_allclose(hi, h["shower_scale_max"][k], rtol=RTOL)
            checked += 1
        np.testing.assert_allclose(
            hard, low + damping_inverse(r) * (high - low), rtol=RTOL
        )
        assert (low >= 3).all() and (high >= low + 3).all()
    assert checked > 0


@needs_outputs
@pytest.mark.parametrize(
    "case", RANDOM_CASES, ids=["-".join(case[:2]) for case in RANDOM_CASES]
)
def test_random_kinematics(case, context):
    """The reference scale at random Born kinematics and random channels
    against get_global_ref_scale of the provider, madspace in frames boosted
    along the beams (it clusters in the partonic frame, as MadFKS)."""
    from madgraph.mg7.nlo.core import read_param_card, read_run_card
    from madgraph.mg7.nlo.provider import FortranProvider

    from madspace.nlo.mcatnlo import mcatnlo_shower_scale

    name, subprocess, rapidity = case
    output = fks_output(name)
    run_card = read_run_card(output)
    card = read_param_card(os.path.join(output, "Cards", "param_card.dat"))
    masses = {int(k): abs(v) for k, v in card["mass"].items()}
    rng = np.random.default_rng(3)
    with FortranProvider(os.path.join(output, "SubProcesses", subprocess)) as provider:
        channels = provider.channels()
        pdgs = provider.fks_configurations["born_pdgs"]
        final = [masses.get(abs(pdg), 0.0) for pdg in pdgs[2:]]
        leptons = [k for k, pdg in enumerate(pdgs[2:]) if abs(pdg) in (11, 13)]
        pair = leptons if len(leptons) == 2 and len(final) > 2 else None
        resonance = (masses[23], card["decay"]["23"])
        p = born_points(final, 200, rng, 1500.0, pair, resonance)
        iconfig = rng.integers(1, len(channels) + 1, len(p))
        theirs = provider.mc_scale(p, iconfig)
    lepton = int(run_card["lpp1"]) == 0 and int(run_card["lpp2"]) == 0
    boosted = boost_z(p, rng.uniform(-rapidity, rapidity, len(p))[:, None])
    random = rng.uniform(size=len(p))

    def scales(copies, index):
        generator = mcatnlo_shower_scale(
            pdgs,
            list(channels) * copies,
            masses,
            lepton,
            float(run_card["ebeam1"]) + float(run_card["ebeam2"]),
            shower_scale_factor=float(run_card["shower_scale_factor"]),
            max_jet_flavor=int(run_card["maxjetflavor"]),
            bw_cutoff=float(run_card["bwcutoff"]),
        )
        return shower_scales(context, generator, boosted, index, random)

    reference, *_ = scales(1, iconfig - 1)
    assert (theirs > 0).all()
    np.testing.assert_allclose(reference, theirs, rtol=RTOL, atol=0)
    # more configurations than the 31 of a word of conf_sets, each many times
    copies = 70
    copy = rng.integers(0, copies, len(p))
    for ours, one in zip(
        scales(copies, iconfig - 1 + len(channels) * copy), scales(1, iconfig - 1)
    ):
        np.testing.assert_array_equal(ours, one)


def test_rejections():
    pdgs = [2, -2, 11, -11, 21]
    forests = [[[3, 4, 23, 0], [5, -1, 2, 0]]]
    props = [[[91.188, 2.44], [0.0, 0.0]]]
    colors = {2: 3, 11: 1, 21: 8, 23: 1}
    ms.MCatNLOShowerScale(pdgs, forests, props, {23: 91.188}, colors, False, 13000.0)
    with pytest.raises(ValueError, match="no color"):
        ms.MCatNLOShowerScale(pdgs, forests, props, {}, {2: 3, 11: 1}, False, 1.0)
    with pytest.raises(ValueError, match="n - 3"):
        ms.MCatNLOShowerScale(
            pdgs, [forests[0][:1]], [props[0][:1]], {}, colors, False, 1.0
        )
    with pytest.raises(ValueError, match="earlier"):
        ms.MCatNLOShowerScale(
            pdgs, [[[3, -2, 23, 0], [5, -1, 2, 0]]], props, {}, colors, False, 1.0
        )
    with pytest.raises(ValueError, match="at most 15872 configurations"):
        ms.MCatNLOShowerScale(
            pdgs, forests * 15873, props * 15873, {}, colors, False, 1.0
        )
    with pytest.raises(ValueError, match="3 to 12"):
        ms.MCatNLOShowerScale([2, -2], [[]], [[]], {}, colors, False, 1.0)
