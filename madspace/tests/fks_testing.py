"""Helpers shared by the FKS tests."""

import glob
import json
import math
import os

import numpy as np
import pytest
import torch
from madspace_testing import default_context

import madspace as ms

EPS = np.finfo(np.float64).eps
# the reference data of the FKS phase space and fks_singular.f of MadGraph7,
# with its defaults (fks_reference/make_fks_reference.py)
FKS_DATA = sorted(
    glob.glob(
        os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "test_data", "fks", "*.json"
        )
    )
)
FKS_DATA_IDS = [os.path.basename(p)[:-5] for p in FKS_DATA]
# the kinematics of the symmetric map of an incoming emitter (FKSISRMapping 1,
# fks_reference/make_fks_symmetric_reference.py)
FKS_SYMMETRIC_DATA = sorted(
    glob.glob(
        os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "test_data",
            "fks_symmetric",
            "*.json",
        )
    )
)

# the resonance-local recoil of a final-state emitter, per Born configuration
# (fks_reference/make_fks_resonance_reference.py)
FKS_RESONANCE_DATA = sorted(
    glob.glob(
        os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "test_data",
            "fks_resonance",
            "*.json",
        )
    )
)
# the directory of the aMC@NLO outputs of the references, which
# make_fks_integrand_reference.py and make_fks_cross_section_reference.py
# keep with --keep
FKS_OUTPUTS = os.environ.get("MADSPACE_FKS_OUTPUTS")


def fks_output(name):
    """The output name in MADSPACE_FKS_OUTPUTS. A test that needs an output
    the directory lacks is skipped."""
    path = os.path.join(FKS_OUTPUTS or "", name)
    if not os.path.isdir(os.path.join(path, "SubProcesses")):
        pytest.skip(f"MADSPACE_FKS_OUTPUTS has no output {name}")
    return path


def data_id(path):
    """The name of reference data in test ids, with the directory of the
    symmetric map or of the resonance-local recoil."""
    name = os.path.basename(path)[:-5]
    if "fks_symmetric" in path:
        return f"symmetric-{name}"
    if "fks_resonance" in path:
        return f"resonance-{name}"
    return name


def resonance_members(conf):
    """The members of the resonance of a configuration of reference data, 0-based
    positions in the real process, empty without the resonance-local recoil
    (and for the other reference data)."""
    resonance = conf.get("resonance")
    if resonance is None or not resonance["resonance_recoil"]:
        return []
    return [k for k, member in enumerate(resonance["resonance_members"]) if member]


def resonance_stretch(points):
    """Per point of reference data, the largest factor (E_K + |K|) / M_K by
    which the boost out of the rest frame of the resonance stretches a
    momentum, 1 without a resonance: the rounding of an emission in that frame
    grows by it, up to 77 for a Higgs boson far off its mass shell."""
    stretch = np.ones(len(points))
    for k, point in enumerate(points):
        mass2 = point.get("resonance_mass2", 0.0)
        if mass2 > 0:
            res = np.array(point["resonance_momentum"])
            stretch[k] = (res[0] + np.linalg.norm(res[1:])) / math.sqrt(mass2)
    return stretch


def forest_topology(data):
    """The Topology of the Born configuration of resonance reference data, from
    its iforest: a vertex per propagator with its two daughters, and the vertex
    of the three lines left (the incoming partons with s_hat, or the end of the
    t-channel)."""
    conf = data["configs"][0]
    masses = list(np.delete(np.array(conf["masses"]), conf["i_fks"] - 1))
    nin = data["nincoming"]

    def line(label):
        if label < 0:
            return f"p{-label - 1}"
        if label <= nin:
            return f"i{label - 1}"
        return f"o{label - nin - 1}"

    vertices, used = [], set()
    for index, d1, d2, _, _ in data["born_forest"]:
        vertices.append([line(index), line(d1), line(d2)])
        used.update([d1, d2])
    labels = list(range(1, len(masses) + 1))
    labels += [-k for k in range(1, len(data["born_forest"]) + 1)]
    vertices.append([line(label) for label in labels if label not in used])
    propagators = [ms.Propagator(mass=m, width=w) for m, w in data["born_props"]]
    return ms.Topology(ms.Diagram(masses[:nin], masses[nin:], propagators, vertices))


def fortran_sampling_units(data, j_fks, second=False):
    """The factors 1 - stiny and 1 - ctiny of the sampling that the Jacobians of
    reference data leave out: none for MadGraph7 with the exact Jacobians
    (jac_sampling_factors), all for genps_fks.f before them (only 1 - ctiny
    for the second solution of a massive emitter, whose xi is linear)."""
    stiny, ctiny = 1e-6, 5e-7
    if data.get("jac_sampling_factors"):
        return 1.0
    return (1 - np.where(second, 0.0, stiny)) * (1 - ctiny)


def reference(path):
    with open(path) as f:
        return json.load(f)


def reference_born_mapping(data):
    """RAMBO mapping of the Born of reference data, with the masses of the
    Fortran."""
    conf = data["configs"][0]
    masses = np.delete(np.array(conf["masses"]), conf["i_fks"] - 1)
    return ms.PhaseSpaceMapping(
        list(masses),
        2 * np.sqrt(data["ebeam"][0] * data["ebeam"][1]),
        leptonic=data["lpp"] == [0, 0],
        mode=ms.PhaseSpaceMapping.TChannelMode.rambo,
    )


def evaluate(function, *args, flavor_index=None, fks_index=None, layout_index=None):
    """The outputs of a FunctionGenerator on numpy arguments, with the integer
    flavor_index, fks_index and layout_index as the last arguments where they
    are given, as numpy arrays with the batch dimension."""
    device = torch.get_default_device()
    tensors = [torch.as_tensor(np.asarray(a)).to(device) for a in args]
    for index in (flavor_index, fks_index, layout_index):
        if index is not None:
            tensors.append(
                torch.as_tensor(np.asarray(index), dtype=torch.int32).to(device)
            )
    runtime = ms.FunctionRuntime(function.function(), default_context())
    batch = len(args[0])
    outputs = []
    for out in runtime.call(tensors):
        out = torch.as_tensor(out).cpu().numpy()
        outputs.append(np.full(batch, out) if out.ndim == 0 else out)
    return outputs


def massive_fortran_precision(real, p_jbar, i_fks, j_fks, m_j):
    """Precision of genps_fks.f for an emission off a massive final-state
    emitter, from the real momenta (batch, n + 1, 4) in the Born c.m. frame and
    the Born emitter.

    genps_fks.f takes the discriminant D = A xi^2 + B xi + C of the momentum of
    the emitter as a sum, which cancels where the two solutions meet (D -> 0),
    and |k_j| = (-c xi y +- (2 - xi) sqrt(D)) / ((2 - xi (1 - y)) (2 - xi (1 + y)))
    as a difference, which cancels where |k_j| vanishes. Its Jacobian goes like
    |k_j|^2 / sqrt(D). Returns the precision of |k_j| in units of sqrt(s) and the
    relative precision of the Jacobian, both without a safety factor. In units
    of sqrt(s) the madspace kernels are as precise or better.
    """
    p_in = real[:, 0] + real[:, 1]
    rs = np.sqrt(p_in[:, 0] ** 2 - (p_in[:, 1:] ** 2).sum(1))
    p_i, p_j = real[:, i_fks], real[:, j_fks]
    kbar = np.linalg.norm(p_jbar[:, 1:], axis=1)
    erec = rs - p_jbar[:, 0]
    mh2 = (erec - kbar) * (erec + kbar) / rs**2
    mj2 = (m_j / rs) ** 2
    lam = (1 - mh2 - mj2) ** 2 - 4 * mh2 * mj2
    xi = 2 * p_i[:, 0] / rs
    kj = np.linalg.norm(p_j[:, 1:], axis=1) / rs
    ej = p_j[:, 0] / rs
    li = np.linalg.norm(p_i[:, 1:], axis=1)
    y = (p_i[:, 1:] * p_j[:, 1:]).sum(1) / (li * kj * rs)
    sqrt_d = np.abs((2 - xi) * kj + xi * y * ej)
    terms = xi**2 * (1 - mj2 * (1 - y * y)) + 2 * xi * (1 - mh2 - mj2) + lam
    e_d = EPS * terms / sqrt_d**2
    c = 1 - xi + mj2 - mh2
    den = (2 - xi * (1 - y)) * (2 - xi * (1 + y))
    e_k = (
        EPS * (np.abs(c * xi * y) + (2 - xi) * sqrt_d) + 0.5 * e_d * (2 - xi) * sqrt_d
    ) / (kj * den)
    return e_k * kj, 2 * e_k + 0.5 * e_d


def massive_xi_max(real, i_fks, j_fks, m_j):
    """Largest xi at the y of the real momenta (batch, n + 1, 4) in the Born c.m.
    frame, for a massive final-state emitter: xi_m = ((1 - m_j)^2 - m_rec^2) /
    (1 - m_j) for y >= 0, else the point where the two solutions for the
    momentum of the emitter meet (masses in units of sqrt(s))."""
    p_in = real[:, 0] + real[:, 1]
    rs = np.sqrt(p_in[:, 0] ** 2 - (p_in[:, 1:] ** 2).sum(1))
    p_i, p_j = real[:, i_fks], real[:, j_fks]
    k = p_i + p_j
    erec = rs - k[:, 0]
    klen = np.linalg.norm(k[:, 1:], axis=1)
    mh2 = (erec - klen) * (erec + klen) / rs**2
    mj = m_j / rs
    lam = (1 - mh2 - mj**2) ** 2 - 4 * mh2 * mj**2
    y = (p_i[:, 1:] * p_j[:, 1:]).sum(1) / (
        np.linalg.norm(p_i[:, 1:], axis=1) * np.linalg.norm(p_j[:, 1:], axis=1)
    )
    sq = mj * np.sqrt(4 * mh2 + (1 - y) * (1 + y) * lam)
    xi_1 = lam / (1 - mh2 - mj**2 + sq)
    xi_m = ((1 - mj) ** 2 - mh2) / (1 - mj)
    return np.where(y >= 0, xi_m, xi_1)


def reference_configurations(data):
    """The FKSConfigurations of reference data, as madspace.nlo.fks
    builds them."""
    from madspace.nlo.fks import fks_configurations

    return fks_configurations(reference_born_mapping(data), data["fks_configurations"])


def configuration(
    i_fks,
    j_fks,
    pdgs,
    colors,
    charges=None,
    masses=None,
    fks_j_from_i=None,
    splitting_types=("QCD",),
):
    """An FKSConfiguration for the unit tests: massless and neutral unless
    given, with (i, j) as the only FKS pair unless the pairs are given."""
    n = len(pdgs)
    if fks_j_from_i is None:
        fks_j_from_i = [[] for _ in range(n)]
        fks_j_from_i[i_fks] = [j_fks]
    return ms.FKSConfiguration(
        i_fks=i_fks,
        j_fks=j_fks,
        pdgs=list(pdgs),
        colors=list(colors),
        charges=list(charges) if charges is not None else [0.0] * n,
        masses=list(masses) if masses is not None else [0.0] * n,
        fks_j_from_i=fks_j_from_i,
        splitting_types=list(splitting_types),
    )


def with_pair(config, i_fks, j_fks):
    """The configuration of the same real process with another FKS pair."""
    return ms.FKSConfiguration(
        i_fks=i_fks,
        j_fks=j_fks,
        pdgs=config.pdgs,
        colors=config.colors,
        charges=config.charges,
        masses=config.masses,
        fks_j_from_i=config.fks_j_from_i,
        splitting_types=config.splitting_types,
        tags=config.tags,
        extra_counterterm=config.extra_counterterm,
    )


# the index of the splitting types in born_orders of the reference data
SPLITTING_TYPES = {"QCD": 0, "QED": 1}


def order_positions(data):
    """The positions of the Born orders and of the NLO orders of the coupling
    orders of reference data (the orders entry of fks_configurations.json) in
    the amp_split arrays of the dump."""
    amp_split = data["split_orders"]["amp_split"]
    orders = data["fks_configurations"]["orders"]
    return (
        [amp_split.index(o) for o in orders["born"]],
        [amp_split.index(o) for o in orders["nlo"]],
    )


def at_nlo_orders(values, data):
    """Values of the dump over the positions of amp_split (the last axis) at
    the NLO orders."""
    return np.asarray(values)[..., order_positions(data)[1]]


def identical_factor(pdgs, nincoming=2):
    """The identical-particle factor of the final state of a process, the
    product of k! over its flavors of k particles."""
    final = list(pdgs[nincoming:])
    return float(np.prod([math.factorial(final.count(p)) for p in set(final)]))


def extra_born_madfks_factor(data, extra):
    """The factor by which the Born of an extra counterterm of MadFKS
    (born_cnt_<n>.f, divided by the identical-particle factor of the Born)
    differs from that of the process (divided by its own)."""
    exported = data["fks_configurations"]
    pdgs = exported["extra_counterterms"][extra]["born_pdgs"]
    return identical_factor(pdgs) / identical_factor(exported["born_pdgs"])


def extra_born_offsets(data):
    """The position of the first order of the Born of each extra counterterm
    among the Born inputs of FKSLimits (the Born orders first), and their
    number."""
    orders = data["fks_configurations"]["orders"]
    offsets, position = [], len(orders["born"])
    for extra in orders.get("extra_born", []):
        offsets.append(position)
        position += len(extra)
    return offsets, position


def has_collinear_born(data):
    """Whether reference data have the Born of the collinear counter-event
    apart (lepton PDFs, where an incoming emitter radiates without the
    projection of the event)."""
    return any(
        "collinear_born_blocks" in point
        for conf in data["configs"]
        for point in conf["points"] + conf.get("limit_points", [])
    )


def born_inputs(data, rows, k_perp, key="born_blocks"):
    """born and spin_correlated per Born input (the Born orders, then the
    orders of the Born of each extra counterterm, see
    FKSCouplingOrders.born_input_count), with the tensors of the
    spin-correlated Borns contracted with k_perp (zero where there are none),
    and color_correlated per Born order, from the Born blocks of pyAmpliCol
    at the points of the rows (configuration, point) of reference data, those
    of key where a point has them (collinear_born_blocks for the Born of the
    collinear counter-event). The Born of an extra counterterm is that of the
    configuration of the point, zero elsewhere."""
    configurations = data["fks_configurations"]["configurations"]
    count = len(data["fks_configurations"]["orders"]["born"])
    offsets, total = extra_born_offsets(data)
    n = len(data["fks_configurations"]["born_pdgs"])
    born = np.zeros((len(rows), total))
    spin = np.zeros((len(rows), total))
    color = np.zeros((len(rows), count, n, n))
    for k, (conf, point) in enumerate(rows):
        blocks = point.get(key, point["born_blocks"])

        def contracted(block):
            tensor = np.array(block.get("spin_correlated", np.zeros((4, 4))))
            return k_perp[k] @ tensor @ k_perp[k]

        for o, block in enumerate(blocks.get("orders", [blocks])):
            born[k, o] = block["born"]
            color[k, o] = block["color_correlated"]
            spin[k, o] = contracted(block)
        extra = configurations[conf["nfks"] - 1].get("extra_cnt_index", -1)
        for o, block in enumerate(blocks.get("extra", [])):
            born[k, offsets[extra] + o] = block["born"]
            spin[k, offsets[extra] + o] = contracted(block)
    return born, color, spin


def alpha(data):
    """The QED coupling of the Fortran, gal(1)^2 / (4 pi)."""
    return data["gal"] ** 2 / (4 * np.pi)


def replace_user_scale(monkeypatch, scale):
    """scale(momenta, valid=None) as the reference scale of the user, instead of
    user_dynamical_scale of the outputs: in the provider, which the Python
    reference of the drivers asks, and in the libraries of the integrands."""
    from madgraph.mg7.nlo.libraries import ProviderLibraries
    from madgraph.mg7.nlo.provider import FortranProvider

    def library(particle_count):
        def scales(momenta, count, pdg_ids):
            value = np.ascontiguousarray(scale(np.asarray(momenta)))
            return value, value, value

        return ms.PythonFunction(
            scales,
            ["momenta", "particle_count", "pdg_ids"],
            ["ren_scale", "fact_scale1", "fact_scale2"],
            particle_count=particle_count,
        )

    add_to = ProviderLibraries.add_to

    def add_with_scale(self, context):
        apis = add_to(self, context)
        n = self.provider.particle_count
        apis["scale"] = context.add_matrix_element(library(n))
        apis["born_scale"] = context.add_matrix_element(library(n - 1))
        return apis

    monkeypatch.setattr(ProviderLibraries, "add_to", add_with_scale)
    monkeypatch.setattr(
        FortranProvider,
        "reference_scales",
        lambda self, momenta, valid=None: scale(momenta, valid),
    )


def virtual_coefficients(function, count, ratios=0.0):
    """The coefficients of the approximation of the virtual at count points of
    the channel integrand function: the ratios per NLO order for the Born, zero
    for the other features."""
    shape = function.arg_types()["virtual_coefficients"].shape
    coefficients = np.zeros((count, *shape))
    coefficients[:, :, 0] = ratios
    return coefficients


def assert_virtual_trick(state, trick, context, generator):
    """The virtual trick of an NLOIterationState and its globals in the context
    are those of the reference (VirtualTrick of nlo_reference), the coefficients
    by the approximation at the points of the reference, since some of them
    nearly compensate each other."""
    np.testing.assert_allclose(state.virtual_ratios(), trick.ratios, rtol=1e-12)
    ours = np.array(state.virtual_coefficients()).reshape(trick.coefficients.shape)
    features = np.concatenate([f for _, f in trick.points])
    theirs = features @ trick.coefficients.T
    np.testing.assert_allclose(
        features @ ours.T, theirs, rtol=0, atol=1e-7 * np.abs(theirs).max()
    )
    assert state.virtual_fraction() == pytest.approx(trick.fraction, rel=1e-6)
    fraction = np.from_dlpack(context.get_global(generator.fraction_name()))
    assert fraction.reshape(-1)[0] == state.virtual_fraction()
    written = np.from_dlpack(context.get_global(generator.coefficients_name()))
    np.testing.assert_array_equal(written.reshape(ours.shape), ours)


def assert_weighted_virtual(out, expected):
    """The virtual, the features of its approximation and the Born that the
    virtual trick takes are those of the channel integrand times the LO weight
    over the sum of the Born orders, zero without a Born, so that the Born
    orders sum up to the LO weight, the first of the features."""
    born = expected["born"].sum(1)
    weight = np.divide(
        expected["lo_weight"], born, out=np.zeros_like(born), where=born != 0
    )
    assert (weight != 0).any()
    for key in ("virtual", "virtual_features", "born"):
        np.testing.assert_allclose(
            out[key], expected[key] * weight[:, None], rtol=1e-13, atol=0
        )
    np.testing.assert_allclose(out["born"].sum(1), expected["lo_weight"], rtol=1e-12)
    np.testing.assert_allclose(
        out["virtual_features"][:, 0], expected["lo_weight"], rtol=1e-12
    )
