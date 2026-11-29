"""The S and H parts of the histories of MC@NLO (MCatNLOSubtraction with the
counterterms of the G replacement of FKSSubtraction) against the weight
lines of MadFKS at the points of the MC@NLO reference of test_data/mcatnlo
(mcatnlo_reference/make_mcatnlo_reference.py).

For each history the madspace kinematics come from the inverse of the FKS
mapping at the real momenta of the history in the lab frame, the momentum
fractions of the Born from the Born momenta and the boost y_bst of its
weight lines (x_j of an incoming j over 1 - xi at the event, the asymmetric
map of MadFKS). The real emission, the Born blocks and the color links come
from the Fortran provider at those kinematics (fks_blocks, at g = 1), the MC
counterterm from MCatNLOCounterterm at the history (as in
test_mcatnlo_counterterm.py). The weight lines of MadFKS hold the
prefactors of compute_prefactors_n1body (the Jacobians, the range of xi and
the symmetry factor), which the reference has for each history (MCPREF) up
to the multichannel factor of the Born (from the amp2 of the provider). With
them the lines of the types 1, 11 (real), 12, 13 (MC), 8, 4 (soft), 9, 5
(collinear) and 10, 6 (soft-collinear) follow from the madspace parts per
unit weight or det, the wgt3 of the collinear remnants at the mu_F of the
line.
"""

import math
import os

import numpy as np
import pytest
from fks_testing import FKS_OUTPUTS, fks_output
from mcatnlo_testing import FILES, OUTPUTS, channel_histories, mc_counterterms
from mcatnlo_testing import process_name

import madspace as ms

# the weight lines of a history of MadFKS and the part of madspace they
# come from, with the prefactor of the line
LINES = {
    1: ("real_h", "f_r"),
    11: ("real_s", "f_r"),
    12: ("mc_counterterm", "f_MC_S"),
    13: ("mc_counterterm", "f_MC_H"),
    8: ("soft_h", "f_s_MC_H"),
    4: ("soft_s", "f_s_MC_S"),
    9: ("collinear_h", "f_c_MC_H"),
    5: ("collinear_s", "f_c_MC_S"),
    10: ("soft_collinear_h", "f_sc_MC_H"),
    6: ("soft_collinear_s", "f_sc_MC_S"),
}


# the momentum fractions of the Born and the MC lines against those of the
# weight lines of MadFKS
X_RTOL = 1e-11


@pytest.fixture(scope="module")
def context():
    return ms.Context(device=ms.cpu_device())


def run(context, generator, *args):
    runtime = ms.FunctionRuntime(generator.function(), context)
    outputs = runtime(*(np.asarray(a) for a in args))
    names = generator.return_types().keys()
    return dict(zip(names, (np.asarray(o) for o in outputs)))


def boost_z(p, y):
    p = np.array(p, dtype=float)
    out = p.copy()
    out[..., 0] = np.cosh(y) * p[..., 0] + np.sinh(y) * p[..., 3]
    out[..., 3] = np.sinh(y) * p[..., 0] + np.cosh(y) * p[..., 3]
    return out


def bogus_probne(q):
    """bogus_probne_fun of montecarlocounter.f in its mode 2."""
    x = (10 - np.asarray(q, dtype=float)) / 9.5
    c = np.clip(x, 0, 1)
    f = c**4 / (c**4 + (1 - c) ** 4)
    return 1 - np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, f))


def h_damp(x, one=0.01, a=1.0):
    y = np.clip((x - one) / (1 - 2 * one), 0, 1)
    u, v = (1 - y) ** (2 * a), y ** (2 * a)
    return np.where(x <= one, 1.0, np.where(x >= 1 - one, 0.0, u / (u + v)))


def rows(channel):
    return [
        (point, history)
        for point in channel["points"]
        if not point["rejected"]
        for fold in point["folds"]
        for history in fold["histories"]
    ]


def madspace_parts(context, data, channel, rows):
    """The kinematics of madspace at the histories of rows, the outputs of
    FKSSubtraction with mcatnlo and those of MCatNLOSubtraction, the amp2 of
    the Born diagrams and the symmetry factors of the configurations."""
    from madgraph.mg7.nlo.provider import FortranProvider, fks_blocks

    from madspace.nlo.fks import (
        fks_configuration_mapping,
        fks_configurations,
        fks_splitting_kernels,
        fks_subtraction,
    )
    from madspace.nlo.mcatnlo import mcatnlo_subtraction

    run_card = data["run_card"]
    fks = channel["fks_configurations"]
    masses = [
        data["param_card"]["mass"].get(str(abs(p)), 0.0) for p in fks["born_pdgs"]
    ]
    lepton = int(run_card["lpp1"]) == 0
    e1, e2 = float(run_card["ebeam1"]), float(run_card["ebeam2"])
    born = ms.PhaseSpaceMapping(
        masses,
        2 * math.sqrt(e1 * e2),
        leptonic=lepton,
        mode=ms.PhaseSpaceMapping.TChannelMode.rambo,
    )
    mapping = fks_configuration_mapping(born, fks, 0.0)
    histories = [h for _, h in rows]
    index = np.array([h["nFKSprocess"] - 1 for h in histories], dtype=np.int32)
    momenta, x1, x2 = [], [], []
    for point, h in rows:
        # the lab frame of the Born from the boost of its weight lines
        y_bst = point["contributions"][0]["y_bst"]
        p_born = np.array(h["p_born"])
        xb1 = 1.0 if lepton else p_born[0, 0] * math.exp(-y_bst) / e1
        xb2 = 1.0 if lepton else p_born[1, 0] * math.exp(y_bst) / e2
        xe1 = xb1 / (1 - h["xi"]) if h["j_fks"] == 1 else xb1
        xe2 = xb2 / (1 - h["xi"]) if h["j_fks"] == 2 else xb2
        momenta.append(boost_z(h["p_cm"], 0.0 if lepton else 0.5 * math.log(xe1 / xe2)))
        x1.append(xe1)
        x2.append(xe2)
    r = mapping.map_inverse([np.array(momenta), np.array(x1), np.array(x2)], [index])
    kinematics = run(context, ms.FKSKinematics(mapping), np.asarray(r[0]), index)
    np.testing.assert_allclose(
        kinematics["momenta"], momenta, rtol=0, atol=1e-11 * max(e1, e2)
    )
    kernels = run(
        context,
        fks_splitting_kernels(born, fks),
        kinematics["collinear_momenta"],
        kinematics["p_i_hat"],
        kinematics["born_momenta"],
        index,
    )
    output = fks_output(OUTPUTS[process_name(data["path"])])
    directory = os.path.join(output, "SubProcesses", channel["subprocess"])
    with FortranProvider(directory) as provider:
        blocks = fks_blocks(provider, kinematics, index, kernels["k_perp"])
    count = len(index)
    # the scales of the counterterms (those of the Born), for the collinear
    # remnants
    scale = []
    for point, h in rows:
        lines = [
            c
            for c in point["contributions"]
            if c["nFKS"] == h["nFKSprocess"] and c["type"] in (4, 5, 6, 8, 9, 10)
        ]
        scale.append(math.sqrt(lines[0]["scales2"][2]) if lines else 100.0)
    values = dict(kinematics)
    values.update(blocks)
    values.update(
        alpha_s=np.full(count, 1 / (4 * math.pi)),
        alpha=np.full(count, 1 / 132.5),
        ren_scale=np.array(scale),
        fact_scale1=np.array(scale),
        fact_scale2=np.array(scale),
        fks_index=index,
    )
    subtraction = fks_subtraction(born, fks, mcatnlo=True)
    fo = run(context, subtraction, *(values[n] for n in subtraction.arg_types().keys()))
    # the MC counterterm per split-order position of MadFKS at the NLO
    # orders, at g = 1
    mc, _, _ = mc_counterterms(context, data, channel, histories)
    positions = {tuple(o["orders"]): o["iamp"] for o in channel["orders"]}
    amppos = [positions[tuple(o)] for o in fks["orders"]["nlo"]]
    qcd = fks["orders"]["split_orders"].index("QCD")
    powers = np.array([o[qcd] for o in fks["orders"]["nlo"]])
    g = np.array([h["g"] for h in histories])
    mc_term = mc["mc_counterterm"][:, :, np.array(amppos) - 1]
    mc_term = mc_term / g[:, None, None] ** (powers[None, None, :] - 2)
    values.update(fo)
    values.update(
        mc_counterterm=mc_term, z=mc["z"], g_factors=mc["g_factors"], q_mc=mc["q_mc"]
    )
    split = mcatnlo_subtraction(born, fks)
    parts = run(context, split, *(values[n] for n in split.arg_types().keys()))
    symmetry = [c.symmetry_factor() for c in fks_configurations(born, fks)]
    return dict(
        kinematics=kinematics,
        fo=fo,
        parts=parts,
        amp2=blocks["amp2"],
        amppos=amppos,
        sigma=np.array([symmetry[k] for k in index]),
    )


def predicted_lines(point, h, k, parts, kinematics, amppos, sigma, enhance):
    """The weight lines of MadFKS of a history per (type, split-order
    position) from the madspace parts: per unit weight of the event, whose
    Jacobian is f_r xi^2 (1 - y) / sigma of MadFKS (that of the real
    xi^2 (1 - y) |M|^2 with the prefactor f_r = xinorm jac / (xi (1 - y))),
    and per unit det of the counter-events with f xi (1 - y) / sigma of the
    soft one and f xi_c (1 - y) / sigma of the collinear ones."""
    prefactors = h["prefactors"]
    xi, y = h["xi"], h["y"]
    xi_c = kinematics["collinear_xi"][k]
    jacobians = {
        1: xi**2 * (1 - y) * enhance,
        11: xi**2 * (1 - y) * enhance,
        # f_MC holds the multichannel factor already
        12: xi**2 * (1 - y),
        13: -(xi**2) * (1 - y),
        8: xi * (1 - y) * enhance,
        4: xi * (1 - y) * enhance,
        9: xi_c * (1 - y) * enhance,
        5: xi_c * (1 - y) * enhance,
        10: xi_c * (1 - y) * enhance,
        6: xi_c * (1 - y) * enhance,
    }
    lines = {}
    for kind, (part, factor) in LINES.items():
        values = parts[part][k]
        if part == "mc_counterterm":
            values = values.sum(axis=0)
        for o, position in enumerate(amppos):
            lines[(kind, position)] = (
                values[o] * jacobians[kind] * prefactors[factor] / sigma
            )
    return lines


def madfks_lines(point, h):
    """The weight lines of MadFKS of a history per (type, split-order
    position), summed over the connections of the MC lines, the collinear
    remnants at the mu_F of the line."""
    lines = {}
    for c in point["contributions"]:
        if c["nFKS"] != h["nFKSprocess"] or c["type"] not in LINES:
            continue
        w = c["wgt"][0]
        if c["type"] in (5, 6):
            w += c["wgt"][2] * math.log(c["scales2"][2] / c["scales2"][0])
        key = (c["type"], c["amppos"])
        lines[key] = lines.get(key, 0.0) + w
    return lines


@pytest.mark.skipif(not FKS_OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no outputs")
@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_against_madfks(path, context):
    """Every weight line of the histories against MadFKS: to 1e-9, more where
    the kinematics of the history are ill-conditioned (the real at small xi
    with eps sqrt(s) / E_i, an incoming emitter at xi near one with
    eps / (1 - xi)^2)."""
    seen = {kind: 0 for kind in LINES}
    probne = []
    for data, channel, histories in channel_histories(path):
        data["path"] = path
        selected = rows(channel)
        if not selected:
            continue
        out = madspace_parts(context, data, channel, selected)
        parts, kinematics = out["parts"], out["kinematics"]
        for k, (point, h) in enumerate(selected):
            amp2 = out["amp2"][k]
            enhance = amp2[point["iconfig"] - 1] / amp2.sum()
            # the multichannel factor that f_MC holds and f_r does not, with
            # the share of the sampled flow
            np.testing.assert_allclose(
                enhance,
                point["flow_factor"]
                * h["prefactors"]["f_MC_S"]
                / h["prefactors"]["f_r"],
                rtol=1e-10,
            )
            np.testing.assert_allclose(parts["probne"][k], h["probne"], rtol=1e-12)
            probne.append(h["probne"])
            ours = predicted_lines(
                point, h, k, parts, kinematics, out["amppos"], out["sigma"][k], enhance
            )
            theirs = madfks_lines(point, h)
            xi = h["xi"]
            rtol = 1e-9 * max(1.0, (1e-3 / (1 - xi)) ** 2, 1e-5 / xi)
            scale = max([abs(v) for v in theirs.values()], default=0.0)
            for key in set(ours) | set(theirs):
                a, b = ours.get(key, 0.0), theirs.get(key, 0.0)
                assert abs(a - b) <= rtol * abs(b) + 1e-14 * scale, (
                    key,
                    h["nFKSprocess"],
                    point["point"],
                    a,
                    b,
                )
                if b != 0:
                    seen[key[0]] += 1
            # the luminosity of the MC lines at x_j / z of the Born, to the
            # precision of the momentum fractions of the Born that the
            # kinematics take from y_bst (2e-12 at p p > e+ e-)
            born_x = np.array([kinematics["born_x1"][k], kinematics["born_x2"][k]])
            for c in point["contributions"]:
                if c["nFKS"] != h["nFKSprocess"]:
                    continue
                bjx = np.array(c["bjx"])
                if c["type"] in (4, 6, 8, 10):
                    np.testing.assert_allclose(born_x, bjx, rtol=X_RTOL)
                elif c["type"] in (12, 13):
                    x = np.stack([parts["mc_x1"][k], parts["mc_x2"][k]], axis=1)
                    assert (np.abs(x - bjx) <= X_RTOL * bjx).all(axis=1).any()
    # the lines of every type somewhere in the references of a shower
    assert all(seen[kind] > 0 for kind in (1, 11, 12, 13, 8, 4, 5, 6)), seen
    if "epem_jj_" in path or "pp_epem" in path:
        assert seen[9] > 0 and seen[10] > 0
    probne = np.array(probne)
    assert ((probne > 0) & (probne < 1)).any() and (probne == 0).any()


def unit_configurations():
    """e+ e- > u u~ g g with i and j gluons (H function) and e+ u > e+ u g with
    an incoming emitter."""
    gluons = ms.FKSConfiguration(
        i_fks=5,
        j_fks=4,
        pdgs=[-11, 11, 2, -2, 21, 21],
        colors=[1, 1, 3, -3, 8, 8],
        charges=[1, -1, 2 / 3, -2 / 3, 0, 0],
        masses=[0.0] * 6,
        fks_j_from_i=[[], [], [], [], [], [2, 3, 4]],
    )
    incoming = ms.FKSConfiguration(
        i_fks=4,
        j_fks=1,
        pdgs=[-11, 2, -11, 2, 21],
        colors=[1, 3, 1, 3, 8],
        charges=[1, 2 / 3, 1, 2 / 3, 0],
        masses=[0.0] * 5,
        fks_j_from_i=[[], [], [], [], [1, 3]],
    )
    return gluons, incoming


def unit_orders():
    """e+ e- > u u~ g, alpha_s alpha^2, and its QCD correction."""
    return ms.FKSCouplingOrders(["QCD", "QED"], [[2, 4]], [[4, 4]], [4, 4])


def test_split(context):
    """S plus H is the subtraction of fixed order, P of bogus_probne_fun, the
    G replacement with (1 - G_s) P and (1 - G_c) (1 - G_s) P, the MC lines
    with sigma, H, P and the luminosity factor of get_mc_lum, zero where the
    event is not generated or a connection is missing."""
    gluons, _ = unit_configurations()
    split = ms.MCatNLOSubtraction([gluons], unit_orders())
    rng = np.random.default_rng(5)
    count = 200
    momenta = np.zeros((count, 6, 4))
    momenta[:, 0] = [250, 0, 0, 250]
    momenta[:, 1] = [250, 0, 0, -250]
    energies = rng.uniform(1, 200, (count, 4))
    directions = rng.normal(size=(count, 4, 3))
    directions /= np.linalg.norm(directions, axis=2, keepdims=True)
    momenta[:, 2:, 0] = energies
    momenta[:, 2:, 1:] = energies[..., None] * directions
    weight = np.where(np.arange(count) % 10 == 0, 0.0, 1.0)
    xi = rng.uniform(0, 1, count)
    x1, x2 = rng.uniform(0.1, 1, count), rng.uniform(0.1, 1, count)
    pieces = {
        n: rng.normal(size=(count, 1))
        for n in (
            "real",
            "soft",
            "collinear",
            "soft_collinear",
            "soft_mc",
            "collinear_mc",
            "soft_collinear_mc",
        )
    }
    mc = rng.normal(size=(count, 2, 1))
    z = rng.uniform(0.2, 1, (count, 2))
    z[::7, 1] = 0.0
    g_factors = rng.uniform(0, 1, (count, 3))
    q = rng.uniform(0, 12, count)
    q[:5] = [0.1, 0.5, 5.0, 10.0, 11.0]
    index = np.zeros(count, dtype=np.int32)
    out = run(
        context,
        split,
        momenta,
        weight,
        xi,
        x1,
        x2,
        *pieces.values(),
        mc,
        z,
        g_factors,
        q,
        index,
    )
    p = bogus_probne(q)
    np.testing.assert_allclose(out["probne"], p, rtol=1e-14, atol=1e-15)
    assert (out["probne"][:2] == 0).all() and (out["probne"][3:5] == 1).all()
    for name in ("real", "soft", "collinear", "soft_collinear"):
        np.testing.assert_allclose(
            out[name + "_h"] + out[name + "_s"], pieces[name], rtol=1e-14, atol=1e-15
        )
    r_s = (1 - g_factors[:, 0]) * p
    r_c = (1 - g_factors[:, 1]) * r_s
    np.testing.assert_allclose(out["real_h"], p[:, None] * pieces["real"], rtol=1e-14)
    np.testing.assert_allclose(
        out["soft_h"], -r_s[:, None] * pieces["soft_mc"], rtol=1e-14, atol=1e-300
    )
    np.testing.assert_allclose(
        out["collinear_h"],
        -r_c[:, None] * pieces["collinear_mc"],
        rtol=1e-14,
        atol=1e-300,
    )
    np.testing.assert_allclose(
        out["soft_collinear_h"],
        r_c[:, None] * pieces["soft_collinear_mc"],
        rtol=1e-14,
        atol=1e-300,
    )
    # the H function of the two gluons in the partonic frame
    total = momenta[:, 0] + momenta[:, 1]
    dot = lambda a, b: a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
    e_i, e_j = dot(momenta[:, 5], total), dot(momenta[:, 4], total)
    h = h_damp(e_i / (e_i + e_j))
    connected = (weight[:, None] > 0) & (z > 0)
    sigma = gluons.symmetry_factor()
    expected = np.where(connected, (sigma * h * p)[:, None] * mc[..., 0], 0.0)
    np.testing.assert_allclose(out["mc_counterterm"][..., 0], expected, rtol=1e-13)
    # an outgoing emitter takes the Born fractions
    np.testing.assert_array_equal(out["mc_x1"], np.repeat(x1[:, None], 2, axis=1))
    np.testing.assert_array_equal(out["mc_x2"], np.repeat(x2[:, None], 2, axis=1))


def test_incoming_luminosity(context):
    """For an incoming emitter on beam 2 the MC line takes x_2 / z with the
    factor (1 - xi) / z, zero above x = 1, and the H function one."""
    _, incoming = unit_configurations()
    orders = ms.FKSCouplingOrders(["QCD", "QED"], [[0, 4]], [[2, 4]], [2, 4])
    split = ms.MCatNLOSubtraction([incoming], orders)
    count = 4
    momenta = np.tile(
        [
            [100, 0, 0, 100],
            [100, 0, 0, -100],
            [80, 0, 30, 0],
            [100, 0, -30, 0],
            [20, 0, 0, 0],
        ],
        (count, 1, 1),
    ).astype(float)
    xi = np.full(count, 0.3)
    x1 = np.full(count, 0.2)
    x2 = np.array([0.1, 0.5, 0.8, 0.95])
    zeros = np.zeros((count, 1))
    mc = np.ones((count, 2, 1))
    z = np.array([[0.9, 0.5]] * count)
    # P = 1 above q = 10 GeV
    out = run(
        context,
        split,
        momenta,
        np.ones(count),
        xi,
        x1,
        x2,
        *([zeros] * 7),
        mc,
        z,
        np.zeros((count, 3)),
        np.full(count, 20.0),
        np.zeros(count, dtype=np.int32),
    )
    x = x2[:, None] / z
    np.testing.assert_allclose(out["mc_x2"], np.minimum(x, 1), rtol=1e-15)
    np.testing.assert_array_equal(out["mc_x1"], np.repeat(x1[:, None], 2, axis=1))
    factor = np.where(x > 1, 0.0, (1 - xi[:, None]) / z)
    factor *= incoming.symmetry_factor()
    np.testing.assert_allclose(out["mc_counterterm"][..., 0], factor, rtol=1e-15)
    assert (out["mc_counterterm"][..., 0] == 0).any()


def test_fks_subtraction_mcatnlo():
    """FKSSubtraction gains the counterterms of the G replacement only with
    mcatnlo."""
    gluons, _ = unit_configurations()
    plain = ms.FKSSubtraction([gluons], unit_orders())
    with_mc = ms.FKSSubtraction([gluons], unit_orders(), mcatnlo=True)
    assert not plain.mcatnlo() and with_mc.mcatnlo()
    assert list(plain.return_types().keys()) == [
        "real",
        "soft",
        "collinear",
        "soft_collinear",
    ]
    assert list(with_mc.return_types().keys())[4:] == [
        "soft_mc",
        "collinear_mc",
        "soft_collinear_mc",
    ]


def test_rejections():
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
    orders = ms.FKSCouplingOrders(["QCD", "QED"], [[0, 2]], [[2, 2]], [2, 2])
    with pytest.raises(ValueError, match="decay"):
        ms.MCatNLOSubtraction([decay], orders)
    qed = ms.FKSConfiguration(
        i_fks=4,
        j_fks=0,
        pdgs=[1, -1, 11, -11, 22],
        colors=[3, -3, 1, 1, 1],
        charges=[-1 / 3, 1 / 3, -1, 1, 0],
        masses=[0.0] * 5,
        fks_j_from_i=[[], [], [], [], [0]],
        splitting_types=["QED"],
    )
    orders = ms.FKSCouplingOrders(["QCD", "QED"], [[0, 4]], [[0, 6]], [0, 6])
    with pytest.raises(ValueError, match="QED"):
        ms.MCatNLOSubtraction([qed], orders)
    gluons, _ = unit_configurations()
    with pytest.raises(ValueError, match="h_damp"):
        ms.MCatNLOSubtraction([gluons], unit_orders(), h_damp_one=0.6)
