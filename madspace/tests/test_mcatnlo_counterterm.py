"""The MC counterterms of MC@NLO (MCatNLOCounterterm) against those of
compute_MCsubtraction_kl of MadFKS, history by history at the points of the
MC@NLO reference of test_data/mcatnlo (mcatnlo_reference/make_mcatnlo_reference.py).

Each history of the reference has the real momenta in the partonic
center-of-mass frame and the Born momenta that MadFKS took, xi and y of its
FKS map, the Born color flow, the Born amplitudes of get_mbar per split-order
position and the shower scales. From these MCatNLOCounterterm gives the color
partners, qMC, the G functions, the shower variables, the dead zones, the
kernels and the MC counterterms of each connection, which MadFKS gives with
the coupling g^2 of the splitting. The configurations are those of
fks_configurations.json with the i_fks, j_fks, PDG code of j_fks and colors of
the history (MCCOUP), with the masses of the run.
"""

import glob
import json
import os

import numpy as np
import pytest

import madspace as ms

FILES = sorted(
    glob.glob(os.path.join(os.path.dirname(__file__), "test_data", "mcatnlo", "*.json"))
)
RTOL = 1e-12


@pytest.fixture(scope="module")
def context():
    return ms.Context(device=ms.cpu_device())


def masses(param_card, pdgs):
    return [param_card["mass"].get(str(abs(pdg)), 0.0) for pdg in pdgs]


def configuration(fks, history, param_card):
    """The FKSConfiguration of fks_configurations.json (its content fks) of a
    history."""
    i, j, types = history["i_fks"], history["j_fks"], history["types"]
    for c in fks["configurations"]:
        colors = c["real_colors"]
        if (c["i_fks"], c["j_fks"]) != (i, j) or c["real_pdgs"][j - 1] != types[
            "j_pdg"
        ]:
            continue
        if (colors[i - 1], colors[j - 1]) != (types["i"], types["j"]):
            continue
        return ms.FKSConfiguration(
            i_fks=i - 1,
            j_fks=j - 1,
            pdgs=list(c["real_pdgs"]),
            colors=list(colors),
            charges=list(c["real_charges"]),
            masses=masses(param_card, c["real_pdgs"]),
            fks_j_from_i=[[k - 1 for k in js] for js in c["fks_j_from_i"]],
            splitting_types=list(c["splitting_type"]),
            incoming=fks["nincoming"],
        )
    raise AssertionError(f"no configuration of the history {i}, {j}, {types}")


def channel_histories(path):
    """Per channel its data and its histories."""
    with open(path) as f:
        data = json.load(f)
    for channel in data["channels"]:
        histories = [
            history
            for point in channel["points"]
            for fold in point["folds"]
            for history in fold["histories"]
        ]
        yield data, channel, histories


def evaluate(context, data, channel, histories, y=None):
    """The outputs of MCatNLOCounterterm at the histories (with other values
    y of the FKS variable y) and the FKS configurations it took."""
    fks = channel["fks_configurations"]
    param_card = data["param_card"]
    configurations, index = [], []
    for history in histories:
        c = configuration(fks, history, param_card)
        key = (c.i_fks, c.j_fks, c.pdgs[c.j_fks], tuple(c.colors))
        keys = [
            (d.i_fks, d.j_fks, d.pdgs[d.j_fks], tuple(d.colors)) for d in configurations
        ]
        if key not in keys:
            configurations.append(c)
            keys.append(key)
        index.append(keys.index(key))
    flows = [flow["icolup"] for flow in channel["born_flows"]]
    params = histories[0]["gfun_params"]
    counterterm = ms.MCatNLOCounterterm(
        configurations,
        flows,
        masses(param_card, fks["born_pdgs"]),
        len(histories[0]["born_weights"]),
        data["shower"].upper(),
        soft_alpha=params["alsf"],
        soft_beta=params["besf"],
        azimuthal_alpha=params["alazi"],
        azimuthal_beta=params["beazi"],
        delta_initial=params["deltaI"],
        delta_final=params["deltaO"],
    )
    # the damping range of the shower scale, the same for all dipoles of the
    # mother
    scales = []
    for history in histories:
        partner = history["partners"][0] - 1
        scales.append(
            (history["shower_scale_min"][partner], history["shower_scale_max"][partner])
        )
    scales = np.array(scales)
    runtime = ms.FunctionRuntime(counterterm.function(), context)
    outputs = runtime(
        np.array([h["p_cm"] for h in histories]),
        np.array([h["p_born"] for h in histories]),
        np.array([h["xi"] for h in histories]),
        np.array([h["y"] for h in histories]) if y is None else np.asarray(y),
        np.array(index, dtype=np.int32),
        np.array([h["born_flow"] - 1 for h in histories], dtype=np.int32),
        np.array([h["born_weights"] for h in histories]),
        np.array([h["born_spin_weights"] for h in histories]),
        scales[:, 0],
        scales[:, 1],
    )
    names = counterterm.return_types().keys()
    return dict(zip(names, (np.asarray(o) for o in outputs))), configurations, index


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_against_madfks(path, context):
    for data, channel, histories in channel_histories(path):
        if not histories:
            continue
        out, configurations, index = evaluate(context, data, channel, histories)
        g2 = np.array([h["g"] ** 2 for h in histories])
        # the mother of MadFKS is at min(i_fks, j_fks) of the Born, the
        # position of j there
        for history in histories:
            assert history["father"] == min(history["i_fks"], history["j_fks"])
            assert history["kernel_index"] == 1
            assert history["vars"]["jmass"] == pytest.approx(
                configurations[index[histories.index(history)]].masses[
                    history["j_fks"] - 1
                ],
                rel=1e-15,
            )
        partners = np.array(
            [(h["partners"] + [0, 0])[:2] for h in histories], dtype=np.int64
        )
        np.testing.assert_array_equal(out["partners"] + 1, partners)
        np.testing.assert_allclose(
            out["q_mc"], [h["qMC"] for h in histories], rtol=RTOL, atol=0
        )
        np.testing.assert_allclose(
            out["g_factors"],
            [
                [h["vars"][k] for k in ("gfactsf", "gfactcl", "gfactazi")]
                for h in histories
            ],
            rtol=RTOL,
            atol=1e-14,
        )
        np.testing.assert_array_equal(
            out["in_zone"], [[float(z) for z in h["in_zones"]] for h in histories]
        )
        np.testing.assert_allclose(
            out["z"], [h["z"] for h in histories], rtol=RTOL, atol=1e-15
        )
        np.testing.assert_allclose(
            out["damping"], [h["damping"] for h in histories], rtol=RTOL, atol=1e-15
        )
        # the connections that MadFKS evaluated (not the copy of a gluon
        # connected twice to one partner)
        for h, kernels, shower in zip(
            histories, out["kernels"], out["shower_variables"]
        ):
            for c, connection in enumerate(h["connections"]):
                assert connection["partner"] == h["partners"][c]
                np.testing.assert_allclose(
                    shower, [connection["xi"], connection["xjac"]], rtol=RTOL, atol=0
                )
                np.testing.assert_allclose(
                    kernels[c] * h["g"] ** 2,
                    [connection["xkern"][0], connection["xkernazi"][0]],
                    rtol=RTOL,
                    atol=1e-300,
                )
        mc = out["mc_counterterm"] * g2[:, None, None]
        theirs = np.array([h["xmcxsec"] for h in histories])
        scale = np.abs(theirs).max(axis=(1, 2), keepdims=True)
        np.testing.assert_allclose(mc, theirs, rtol=RTOL, atol=0)
        assert (scale > 0).sum() > 0


def splitting(history):
    """The splitting of compute_splitting_kernels: 1 g > g g, 2 g > q q~, 3
    q > g q, 4 q > q g, by the colors of i and of j (incoming) or the mother
    (outgoing)."""
    types = history["types"]
    emitter = types["j"] if history["ileg"] <= 2 else types["mother"]
    if emitter == 8:
        return 1 if types["i"] == 8 else 2
    return 3 if types["i"] != 8 else 4


def test_coverage():
    """The references cover the kernels inside and outside of the dead zones:
    for PYTHIA8 the four splittings off an incoming emitter on both sides,
    g > g g, g > q q~ and q > q g off a massless outgoing one and q > q g off
    a massive one (an outgoing q > g q is not a QCD splitting of MadFKS), for
    HERWIG7 g > q q~ and q > q g off an incoming emitter (the others need a
    gluon in the Born, whose processes have massive or many emitters) and the
    three off a massless outgoing one. The collinear kernels are covered by
    test_collinear_limit, the soft limit is zero."""
    seen = set()
    for path in FILES:
        for data, _, histories in channel_histories(path):
            for h in histories:
                zone = any(h["in_zones"])
                seen.add((data["shower"].upper(), h["ileg"], splitting(h), zone))
    expected = [("PYTHIA8", ileg, k) for ileg in (1, 2) for k in (1, 2, 3, 4)]
    expected += [("PYTHIA8", 4, k) for k in (1, 2, 4)] + [("PYTHIA8", 3, 4)]
    expected += [("HERWIG7", ileg, k) for ileg in (1, 2) for k in (2, 4)]
    expected += [("HERWIG7", 4, k) for k in (1, 2, 4)]
    for key in expected:
        assert key + (True,) in seen
    assert any(not key[-1] for key in seen)


def test_rejections():
    def config(i, j, pdgs, colors, mass_j=0.0, incoming=2):
        masses = [0.0] * len(pdgs)
        masses[j] = mass_j
        pairs = [[] for _ in pdgs]
        pairs[i] = [j]
        return ms.FKSConfiguration(
            i_fks=i,
            j_fks=j,
            pdgs=pdgs,
            colors=colors,
            charges=[0.0] * len(pdgs),
            masses=masses,
            fks_j_from_i=pairs,
            incoming=incoming,
        )

    flows = [[[501, 0], [0, 501], [0, 0], [0, 0]]]
    born = [0.0] * 4
    gg = config(4, 0, [21, 21, 11, -11, 21], [8, 8, 1, 1, 8])
    ms.MCatNLOCounterterm(
        [gg], [[[501, 502], [502, 501], [0, 0], [0, 0]]], born, 1, "HERWIG7"
    )
    with pytest.raises(ValueError, match="PYTHIA8 or HERWIG7"):
        ms.MCatNLOCounterterm([gg], flows, born, 1, "PYTHIA6Q")
    with pytest.raises(ValueError, match="NLO order"):
        ms.MCatNLOCounterterm([gg], flows, born, 0, "PYTHIA8")
    with pytest.raises(ValueError, match="one mass per Born leg"):
        ms.MCatNLOCounterterm([gg], flows, born[:3], 1, "PYTHIA8")
    with pytest.raises(ValueError, match="number of legs"):
        ms.MCatNLOCounterterm([gg], [[[501, 0], [0, 501]]], born, 1, "PYTHIA8")
    top = config(4, 2, [21, 21, 6, -6, 21], [8, 8, 3, -3, 8], mass_j=173.0)
    flows_tt = [[[501, 502], [502, 503], [501, 0], [0, 503]]]
    ms.MCatNLOCounterterm([top], flows_tt, [0.0, 0.0, 173.0, 173.0], 1, "PYTHIA8")
    with pytest.raises(ValueError, match="HERWIG7"):
        ms.MCatNLOCounterterm([top], flows_tt, [0.0, 0.0, 173.0, 173.0], 1, "HERWIG7")
    photon = config(4, 0, [1, -1, 11, -11, 22], [3, -3, 1, 1, 1])
    with pytest.raises(ValueError, match="colored"):
        ms.MCatNLOCounterterm([photon], flows, born, 1, "PYTHIA8")
    decay = config(3, 1, [6, 5, 24, 21], [3, 3, 1, 8], incoming=1)
    with pytest.raises(ValueError, match="decay"):
        ms.MCatNLOCounterterm(
            [decay], [[[501, 0], [501, 0], [0, 0]]], [173.0, 0.0, 80.0], 1, "PYTHIA8"
        )


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_collinear_limit(path, context):
    """The analytic collinear kernels (1 - y < 1e-6) continue those of the
    shower variables: the kernels at both sides of the threshold, at the
    momenta of the reference (the kernels of the emitters without mass take
    the invariants from s, the recoil mass, xi and y), agree to O(1 - y)."""
    checked = 0
    for data, channel, histories in channel_histories(path):
        histories = [h for h in histories if h["ileg"] != 3]
        if not histories:
            continue
        sides = []
        for epsilon in (1e-4, -1e-4):
            y = [1.0 - 1e-6 * (1.0 + epsilon)] * len(histories)
            out, _, _ = evaluate(context, data, channel, histories, y=y)
            sides.append(out)
        general, collinear = sides
        both = (general["in_zone"] > 0) & (collinear["in_zone"] > 0)
        np.testing.assert_allclose(
            collinear["kernels"][both], general["kernels"][both], rtol=1e-4, atol=0
        )
        checked += both.sum()
    assert checked > 0
