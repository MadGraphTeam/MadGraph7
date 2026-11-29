"""The Born of the MC counterterms of MC@NLO (MCatNLOSpinVector, MCatNLOBorn)
against born_weights and born_spin_weights of get_mbar of MadFKS, history by
history at the points of the MC@NLO reference of test_data/mcatnlo
(mcatnlo_reference/make_mcatnlo_reference.py).

get_mbar takes the Born at the counterterm of the QCD correction times the
share of the sampled color flow and iden_comp, and its azimuthal part as
Re(P A) with the azimuthal part A of sborn and the phase P of the spinors of
p_i and p_j of the event (mc_born_azimuth_phase) and of the azimuth of the
mother. The Born and the spin-correlated Born of the Fortran provider (as
UMAMI library, at g = 1) at the Born momenta of the reference, with the spin
vector of MCatNLOSpinVector, give the same through MCatNLOBorn. The phase of
the spin vector is also checked against a numpy port of
mc_born_azimuth_phase without outputs.
"""

import os

import numpy as np
import pytest
from fks_testing import FKS_OUTPUTS, fks_output
from mcatnlo_testing import (
    FILES,
    OUTPUTS,
    channel_histories,
    configurations,
    process_name,
)

import madspace as ms

ME = ms.MatrixElement
RTOL = 1e-13


@pytest.fixture(scope="module")
def context():
    return ms.Context(device=ms.cpu_device())


def spinor_root(p):
    p0, p1, p2, p3 = p
    if p3 < 0 and (p1 != 0 or p2 != 0):
        return np.sqrt((p1**2 + p2**2) / (abs(p0) - p3))
    if p1 == 0 and p2 == 0 and p3 < 0:
        return 0.0
    return np.sqrt(max(p0 + p3, 0.0))


def azimuth_phase(pi, pj):
    """<ij>/[ij] of mc_born_azimuth_phase: the sums over the components of
    IXXXXX(p_i, +1) OXXXXX(p_j, -1) and IXXXXX(p_i, -1) OXXXXX(p_j, +1) of
    the massless spinors of ALOHA."""
    si, sj = spinor_root(pi), spinor_root(pj)
    w1 = [0, 0, si, complex(pi[1], pi[2]) / si]
    w3 = [complex(-pi[1], pi[2]) / si, si, 0, 0]
    w2 = [0, 0, complex(-pj[1], -pj[2]) / sj, sj]
    w4 = [sj, complex(pj[1], -pj[2]) / sj, 0, 0]
    angle = sum(a * b for a, b in zip(w1, w2))
    recta = sum(a * b for a, b in zip(w3, w4))
    return angle / recta


def azimuthal_phase(mother, v):
    """-exp(2 i (psi + phi)) of v about the mother, psi in its helicity basis
    and phi its azimuth (azimuthal_phase of madgraph.mg7.nlo.provider)."""
    n = np.asarray(mother[1:]) / np.linalg.norm(mother[1:])
    cth = n[2]
    sth = np.sqrt(max(1 - cth**2, 0))
    cph, sph = (1.0, 0.0) if sth == 0 else (n[0] / sth, n[1] / sth)
    e1 = np.array([cth * cph, cth * sph, -sth])
    e2 = np.array([-sph, cph, 0.0])
    v = np.asarray(v[1:]) - v[0] / mother[0] * np.asarray(mother[1:])
    z = complex(v @ e1, v @ e2)
    return -((z / abs(z)) ** 2) * complex(cph, sph) ** 2


def spin_vectors(context, configs, index, histories, xi=None, y=None, k_perp=None):
    count = len(histories)
    p = np.array([h["p_cm"] for h in histories])
    xi_true = np.array([h["xi"] for h in histories])
    i_fks = np.array([configs[c].i_fks for c in index])
    p_i_hat = p[np.arange(count), i_fks] / xi_true[:, None]
    runtime = ms.FunctionRuntime(ms.MCatNLOSpinVector(configs).function(), context)
    return np.asarray(
        runtime(
            p,
            np.array([h["p_born"] for h in histories]),
            p_i_hat,
            xi_true if xi is None else np.asarray(xi),
            np.array([h["y"] for h in histories]) if y is None else np.asarray(y),
            np.zeros((count, 4)) if k_perp is None else np.asarray(k_perp),
            np.array(index, dtype=np.int32),
        )
    )


def gluon_mother(history):
    return history["types"]["mother"] == 8


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_spin_vector_phase(path, context):
    """The phase of the spin vector about the mother is <ij>/[ij] of the
    event times exp(-2 i phi) of the mother for an outgoing one, v unit and
    transverse to the mother, zero for a quark mother."""
    checked = 0
    for data, channel, histories in channel_histories(path):
        if not histories:
            continue
        configs, index = configurations(data, channel, histories)
        vectors = spin_vectors(context, configs, index, histories)
        for h, v, c in zip(histories, vectors, index):
            if not gluon_mother(h):
                assert (v == 0).all()
                continue
            assert 1 - h["y"] >= 1e-12 and h["xi"] >= 1e-8
            i, j = configs[c].i_fks, configs[c].j_fks
            pi, pj = np.array(h["p_cm"][i]), np.array(h["p_cm"][j])
            if j == 1:
                pi[[1, 3]] *= -1
                pj[[1, 3]] *= -1
            mother = np.array(h["p_born"][j if j < i else j - 1])
            phase = azimuth_phase(pi, pj)
            np.testing.assert_allclose(v[0] ** 2 - v[1:] @ v[1:], -1, atol=1e-14)
            np.testing.assert_allclose(v[1:] @ mother[1:], 0, atol=1e-12 * mother[0])
            assert abs(azimuthal_phase(mother, v) - phase) < 1e-13
            checked += 1
    if "jjj" in path or "ttx" in path:
        assert checked > 0


def test_spin_vector_limits(context):
    """Below xi = 1e-8 the phase takes p_i_hat (the same direction), for 1 -
    y < 1e-12 the vector is the k_perp of the collinear counter-event."""
    path = [f for f in FILES if "pp_ttx" in f][0]
    data, channel, histories = next(iter(channel_histories(path)))
    histories = [h for h in histories if gluon_mother(h)][:20]
    configs, index = configurations(data, channel, histories)
    plain = spin_vectors(context, configs, index, histories)
    soft = spin_vectors(context, configs, index, histories, xi=np.full(20, 1e-9))
    np.testing.assert_allclose(soft, plain, rtol=0, atol=1e-14)
    k_perp = np.tile([0.1, 0.2, 0.3, 0.4], (20, 1))
    collinear = spin_vectors(
        context, configs, index, histories, y=np.full(20, 1 - 1e-13), k_perp=k_perp
    )
    np.testing.assert_array_equal(collinear, k_perp)


@pytest.mark.skipif(not FKS_OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no outputs")
@pytest.mark.parametrize(
    "path", [f for f in FILES if f.endswith("_pythia8.json")], ids=os.path.basename
)
def test_against_madfks(path, context):
    from madgraph.mg7.nlo.libraries import ALPHA_S, ProviderLibraries
    from madgraph.mg7.nlo.provider import FortranProvider

    from madspace.nlo.fks import fks_coupling_orders

    output = fks_output(OUTPUTS[process_name(path)])
    seen = set()
    for data, channel, histories in channel_histories(path):
        if not histories:
            continue
        configs, index = configurations(data, channel, histories)
        vectors = spin_vectors(context, configs, index, histories)
        count = len(histories)
        born_momenta = np.array([h["p_born"] for h in histories])
        directory = os.path.join(output, "SubProcesses", channel["subprocess"])
        with FortranProvider(directory) as provider:
            libraries = ProviderLibraries(provider)
            apis = libraries.add_to(context)
            legs = np.full((count, 2), -1, dtype=np.int32)
            for k, (h, c) in enumerate(zip(histories, index)):
                i, j = configs[c].i_fks, configs[c].j_fks
                if gluon_mother(h):
                    legs[k, 0] = j if j < i else j - 1
            spin_vector = np.zeros((count, 2, 4))
            spin_vector[:, 0] = vectors
            alpha_s = np.full(count, ALPHA_S)
            g_ew = np.full(count, libraries.e)
            element = ME(
                apis["born"],
                [
                    ME.momenta_in,
                    ME.alpha_s_in,
                    ME.g_ew_in,
                    ME.spin_legs_in,
                    ME.spin_vectors_in,
                ],
                [ME.squared_orders_out, ME.spin_correlated_out],
            )
            born, spin = ms.FunctionRuntime(element.function(), context)(
                born_momenta, alpha_s, g_ew, legs, spin_vector
            )
            flows = ME(
                apis["color_flows"],
                [ME.momenta_in, ME.alpha_s_in, ME.g_ew_in],
                [ME.color_flow_weights_out],
            )
            weights = ms.FunctionRuntime(flows.function(), context)(
                born_momenta, alpha_s, g_ew
            )
        weights = np.asarray(weights) * np.array(
            [flow["leading"] for flow in channel["born_flows"]]
        )
        flow = np.array([h["born_flow"] - 1 for h in histories])
        factor = weights[np.arange(count), flow] / weights.sum(axis=1)
        orders = fks_coupling_orders(channel["fks_configurations"])
        mc_born = ms.FunctionRuntime(
            ms.MCatNLOBorn(configs, orders).function(), context
        )
        ours, ours_spin = (
            np.asarray(x)
            for x in mc_born(
                np.asarray(born),
                np.asarray(spin),
                factor,
                np.array(index, dtype=np.int32),
            )
        )
        # per NLO order its position among the split orders of MadFKS and the
        # power of g of its Born
        positions = {tuple(o["orders"]): o["iamp"] - 1 for o in channel["orders"]}
        qcd = orders.split_orders.index("QCD")
        for k, h in enumerate(histories):
            theirs = np.array(h["born_weights"])
            theirs_spin = np.array(h["born_spin_weights"])
            scale = np.abs(theirs).max()
            mapped = np.zeros_like(theirs)
            mapped_spin = np.zeros_like(theirs)
            for o, powers in enumerate(orders.nlo):
                g = h["g"] ** (powers[qcd] - 2)
                mapped[positions[tuple(powers)]] = ours[k, o] * g
                mapped_spin[positions[tuple(powers)]] = ours_spin[k, o] * g
            np.testing.assert_allclose(mapped, theirs, rtol=0, atol=RTOL * scale)
            np.testing.assert_allclose(
                mapped_spin, theirs_spin, rtol=0, atol=RTOL * scale
            )
            assert h["iden_comp"] == configs[index[k]].identical_particle_ratio(0)
            if theirs_spin.any():
                j = h["j_fks"] - 1
                seen.add("final" if j >= 2 else f"initial {j}")
    if "jjj" in path:
        assert "final" in seen
    if "ttx" in path:
        assert {"initial 0", "initial 1"} <= seen


def test_rejections():
    pdgs, colors = [1, -1, 11, -11, 22], [3, -3, 1, 1, 1]
    config = ms.FKSConfiguration(
        i_fks=4,
        j_fks=0,
        pdgs=pdgs,
        colors=colors,
        charges=[-1 / 3, 1 / 3, -1, 1, 0],
        masses=[0.0] * 5,
        fks_j_from_i=[[], [], [], [], [0]],
        splitting_types=["QED"],
    )
    decay = ms.FKSConfiguration(
        i_fks=3,
        j_fks=1,
        pdgs=[6, 5, 24, 21],
        colors=[3, 3, 1, 8],
        charges=[2 / 3, -1 / 3, 1, 0],
        masses=[173.0, 0.0, 80.0, 0.0],
        fks_j_from_i=[[], [], [], [1]],
        incoming=1,
    )
    ms.MCatNLOSpinVector([config])
    with pytest.raises(ValueError, match="decay"):
        ms.MCatNLOSpinVector([decay])
