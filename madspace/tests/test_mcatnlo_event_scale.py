"""The shower scales of the H events of MC@NLO (MCatNLOHEventScale) against
MadFKS.

The reference of test_data/mcatnlo (mcatnlo_reference/make_mcatnlo_reference.py)
has per point the Born flow that MadFKS drew and for every FKS configuration
with H weight lines the scale of its H event (EMSCAH), its colors (ECOLH)
and, where it has S weight lines, the hard scale of its S event (EMSCAS).
The H event takes the larger of the scale of the pair of i and j with the
colors of the H event and, where the Born passes the cuts, the starting
scale of the dipole of the mother and its partner in the Born flow, which
MadFKS draws among two for a gluon. The reference scale of the real process
is that of MCatNLOShowerScale along the configurations of the real process
of the provider (real_channels of FortranProvider), clustered in the frame
of the momenta, as MadFKS clusters the real process of an incoming emitter
in the frame of the Born.
"""

import os
from functools import cache

import numpy as np
import pytest
from fks_testing import FKS_OUTPUTS, fks_output, virtual_coefficients
from mcatnlo_testing import FILES, OUTPUTS, channel_data, masses, process_name

import madspace as ms

RTOL = 1e-12
# the events of the integrand from the inverse of its mapping at those of
# MadFKS keep about ten digits
INTEGRAND_RTOL = 1e-8
needs_outputs = pytest.mark.skipif(
    not FKS_OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no outputs"
)


@pytest.fixture(scope="module")
def context():
    return ms.Context(device=ms.cpu_device())


@cache
def reference(path):
    import json

    with open(path) as f:
        return json.load(f)


def run_options(data):
    run_card = data["run_card"]
    return dict(
        lepton=int(run_card["lpp1"]) == 0 and int(run_card["lpp2"]) == 0,
        energy=float(run_card["ebeam1"]) + float(run_card["ebeam2"]),
        factor=float(run_card["shower_scale_factor"]),
        bw_cutoff=float(run_card["bwcutoff"]),
        max_jet_flavor=int(run_card.get("maxjetflavor", 4)),
    )


def born_mapping(born_masses, options):
    return ms.PhaseSpaceMapping(
        list(born_masses),
        options["energy"],
        leptonic=options["lepton"],
        mode=ms.PhaseSpaceMapping.TChannelMode.rambo,
    )


def real_reference(context, provider, data, configuration, momenta, iconfig, options):
    """The reference scale of MCatNLOShowerScale at the momenta of the real
    process of an FKS configuration (from 0), along its real configuration of
    each Born channel iconfig (from 1), without the boost to the partonic
    frame."""
    from madspace.nlo.mcatnlo import mcatnlo_shower_scale

    channels, real_from_born = provider.real_channels(configuration)
    generator = mcatnlo_shower_scale(
        data["configurations"][configuration]["real_pdgs"],
        channels,
        options["masses"],
        options["lepton"],
        options["energy"],
        shower_scale_factor=options["factor"],
        max_jet_flavor=options["max_jet_flavor"],
        bw_cutoff=options["bw_cutoff"],
        partonic_frame=False,
    )
    runtime = ms.FunctionRuntime(generator.function(), context)
    channel = np.array([real_from_born[c - 1] - 1 for c in iconfig], dtype=np.int32)
    out = runtime(np.asarray(momenta, dtype=float), channel, np.full(len(momenta), 0.5))
    return np.asarray(out[0])


def h_event_scale(context, generator, rows, r, gate=None):
    runtime = ms.FunctionRuntime(generator.function(), context)
    born_gate = np.array([row["flow"] > 0 for row in rows], dtype=float)
    out = runtime(
        np.array([row["momenta"] for row in rows]),
        np.array([row["born_momenta"] for row in rows]),
        np.array([row["index"] for row in rows], dtype=np.int32),
        np.array([abs(row["flow"]) - 1 for row in rows], dtype=np.int32),
        born_gate if gate is None else np.full(len(rows), gate),
        np.array([row["scale_hard"] for row in rows]),
        np.array([row["reference"] for row in rows]),
        np.asarray(r, dtype=float),
    )
    return [np.asarray(x) for x in out]


def channel_rows(channel):
    """The H events of a channel: per point and FKS configuration with H
    weight lines the momenta of its real process (p_ev of the H lines), the
    Born of the point, the flow (negative where the Born fails the cuts), the
    hard scale of the S event (0 where the reference lacks it) and the scale
    and colors of the H event."""
    rows = []
    for point in channel["points"]:
        for event in point.get("events", []):
            if not event.get("colour_H"):
                continue
            lines = [
                line
                for line in point["contributions"]
                if line["H_event"]
                and line["nFKS"] == event["nFKS"]
                and line["fold"] == event["fold"]
            ]
            rows.append(
                dict(
                    point=point["point"],
                    iconfig=point["iconfig"],
                    index=event["nFKS"] - 1,
                    flow=point["flow"],
                    momenta=lines[0]["momenta_m"][1],
                    born_momenta=point["born_flow_weights"][0]["p_born"],
                    scale_hard=event.get("emsca_S_hard", 0.0),
                    scale=event["emsca_H"][0][0],
                    colors=event["colour_H"],
                )
            )
    return rows


@needs_outputs
@pytest.mark.parametrize("path", FILES, ids=lambda path: path.split("/")[-1][:-5])
def test_against_madfks(path, context):
    """The scale of every H event of the reference, with the side of its
    colors and either partner of a gluon mother. Without the hard scale of
    the S event the scale lies between that of the pair of i and j and the
    one with no hard bound."""
    from madgraph.mg7.nlo.provider import FortranProvider

    from madspace.nlo.mcatnlo import mcatnlo_event_colors, mcatnlo_h_event_scale

    data = reference(path)
    options = run_options(data)
    options["masses"] = data["param_card"]["mass"]
    output = fks_output(OUTPUTS[process_name(path)])
    checked = above = bracketed = 0
    for channel in data["channels"]:
        rows = channel_rows(channel)
        if not rows:
            continue
        fks = channel_data(channel)
        born_masses = masses(data["param_card"], fks["born_pdgs"])
        generator = mcatnlo_h_event_scale(
            born_mapping(born_masses, options),
            fks,
            data["shower"].upper(),
            options["factor"],
            options["energy"],
        )
        assert generator.configuration_count() == len(fks["configurations"])
        _, h_colors = mcatnlo_event_colors(fks)
        directory = os.path.join(output, "SubProcesses", channel["subprocess"])
        with FortranProvider(directory) as provider:
            for c in sorted({row["index"] for row in rows}):
                group = [row for row in rows if row["index"] == c]
                scales = real_reference(
                    context,
                    provider,
                    fks,
                    c,
                    [row["momenta"] for row in group],
                    [row["iconfig"] for row in group],
                    options,
                )
                for row, scale in zip(group, scales):
                    row["reference"] = scale
        # both partners of each side the colors allow
        candidates, owners = [], []
        for k, row in enumerate(rows):
            table = h_colors[row["index"]][abs(row["flow"]) - 1]
            sides = [side for side in (0, 1) if table[side] == row["colors"]]
            assert sides, row
            for side in sides:
                candidates += [0.5 * side + 0.1, 0.5 * side + 0.35]
                owners += [k, k]
        expanded = [rows[k] for k in owners]
        scale, side, partner = h_event_scale(context, generator, expanded, candidates)
        np.testing.assert_array_equal(side, np.floor(2 * np.array(candidates)))
        n1, *_ = h_event_scale(context, generator, expanded, candidates, gate=0.0)
        assert (n1 >= 3).all() and (n1 <= options["energy"]).all()
        assert (scale >= n1).all()
        unbounded = [dict(row, scale_hard=1e300) for row in expanded]
        highest, *_ = h_event_scale(context, generator, unbounded, candidates)
        for k, row in enumerate(rows):
            mine = [m for m, owner in enumerate(owners) if owner == k]
            want = row["scale"]
            if row["flow"] > 0:
                assert (partner[mine] >= 0).all()
            else:
                np.testing.assert_array_equal(partner[mine], -1)
            if row["flow"] > 0 and row["scale_hard"] == 0:
                # no hard scale of the S event in the reference
                assert any(
                    n1[m] * (1 - RTOL) <= want <= highest[m] * (1 + RTOL) for m in mine
                )
                bracketed += 1
                continue
            assert np.isclose(scale[mine], want, rtol=RTOL, atol=0).any(), (
                path,
                row["point"],
                row["index"],
                want,
                scale[mine],
            )
            above += want > n1[mine].max() * (1 + RTOL)
            checked += 1
    assert checked > 0
    # the dipole of the Born above the pair of i and j
    assert above > 0
    assert bracketed < checked


def damping_random(scale, low, high):
    """The random number of the hard scale of MCatNLOShowerScale that gives
    scale between low and high (damping_inv inverted)."""
    u = np.clip((scale - low) / (high - low), 0.0, 1.0)
    return u**2 / (u**2 + (1 - u) ** 2)


def drawn_flow_random(point, leading):
    """The random number of MCatNLOColorFlow in the middle of the interval of
    the flow that MadFKS drew, also where the Born fails the cuts."""
    weights = np.array(point["born_flow_weights"][0]["weights"]) * np.array(leading)
    upper = np.cumsum(weights)
    flow = abs(point["flow"]) - 1
    return (upper[flow] - 0.5 * weights[flow]) / upper[-1]


@needs_outputs
@pytest.mark.parametrize("path", FILES, ids=lambda path: path.split("/")[-1][:-5])
def test_integrand(path, context):
    """The shower scales of the H events of MCatNLOChannelIntegrand at the
    events of the configurations of the reference, at the random numbers of
    test_mcatnlo_integrand, the flow MadFKS drew, the hard scale of the S
    event of MadFKS for the configuration, the side of its colors and either
    partner: the reference scale of the real process at the event in the
    frame of the Born along the real configuration of the channel."""
    from test_mcatnlo_integrand import configuration_events, subprocess_integrand

    from madspace.nlo.mcatnlo import mcatnlo_event_colors

    data = reference(path)
    output = fks_output(OUTPUTS[process_name(path)])
    checked = 0
    for channel in data["channels"]:
        points = [
            point
            for point in channel["points"]
            if not point["rejected"]
            and any(event.get("colour_H") for event in point.get("events", []))
        ]
        if not points:
            continue
        _, h_colors = mcatnlo_event_colors(channel_data(channel))
        leading = [flow["leading"] for flow in channel["born_flows"]]
        integrand = subprocess_integrand(data, channel, output, context)
        try:
            runtimes = {}
            for point in points:
                ichan = point["iconfig"] - 1
                found = configuration_events(integrand.mappings[ichan], point)
                events = {
                    event["nFKS"] - 1: event
                    for event in point["events"]
                    if event.get("colour_H") and event["nFKS"] - 1 in found
                }
                if not events:
                    continue
                if ichan not in runtimes:
                    generator = integrand.channel_integrand(ichan, context)
                    runtimes[ichan] = (
                        ms.FunctionRuntime(generator.function(), context),
                        list(generator.return_types().keys()),
                        virtual_coefficients(generator, 1),
                    )
                runtime, names, coefficients = runtimes[ichan]
                ks = sorted(events)
                count = len(ks)
                random = np.array([found[k][3] for k in ks])
                flow = np.full(count, drawn_flow_random(point, leading))

                def call(scale_random, event_random):
                    out = runtime(
                        random,
                        flow,
                        np.asarray(scale_random, dtype=float),
                        np.asarray(event_random, dtype=float),
                        np.full(count, 0.5),
                        np.zeros(count),
                        np.repeat(coefficients, count, axis=0),
                        np.ones(count),
                    )
                    return dict(zip(names, (np.asarray(o) for o in out)))

                first = call(np.full(count, 0.5), np.full(count, 0.1))
                assert (first["color_flow"] == abs(point["flow"]) - 1).all()
                hard = np.array([events[k].get("emsca_S_hard", np.nan) for k in ks])
                scale_random = np.where(
                    np.isnan(hard),
                    0.5,
                    damping_random(hard, first["scale_min"], first["scale_max"]),
                )
                sides = []
                for k in ks:
                    table = h_colors[k][abs(point["flow"]) - 1]
                    sides.append(table.index(events[k]["colour_H"]))
                sides = np.array(sides)
                outs = [
                    call(scale_random, 0.5 * sides + offset) for offset in (0.1, 0.35)
                ]
                for i, k in enumerate(ks):
                    if point["flow"] > 0 and np.isnan(hard[i]):
                        continue
                    if point["flow"] > 0:
                        np.testing.assert_allclose(
                            outs[0]["scale_hard"][i], hard[i], rtol=INTEGRAND_RTOL
                        )
                    want = events[k]["emsca_H"][0][0]
                    ours = [out["h_scales"][i, k] for out in outs]
                    assert np.isclose(ours, want, rtol=INTEGRAND_RTOL, atol=0).any(), (
                        point["point"],
                        k,
                        want,
                        ours,
                    )
                    assert outs[0]["h_sides"][i, k] == sides[i]
                    checked += 1
        finally:
            integrand.close()
    assert checked > 0


@needs_outputs
@pytest.mark.parametrize("name", list(OUTPUTS))
def test_real_reference(name, context):
    """The reference scale of the real process of every FKS configuration
    at random kinematics in frames boosted along the beams against
    get_global_ref_scale of the provider at the momenta as they are (MC_SCALE
    with the configuration), along random Born channels."""
    from madgraph.mg7.nlo.core import read_param_card, read_run_card
    from madgraph.mg7.nlo.provider import FortranProvider
    from test_mcatnlo_scale import boost_z, born_points

    output = fks_output(name)
    run_card = read_run_card(output)
    card = read_param_card(os.path.join(output, "Cards", "param_card.dat"))
    card_masses = {int(k): abs(v) for k, v in card["mass"].items()}
    lepton = int(run_card["lpp1"]) == 0 and int(run_card["lpp2"]) == 0
    options = dict(
        lepton=lepton,
        energy=float(run_card["ebeam1"]) + float(run_card["ebeam2"]),
        factor=float(run_card["shower_scale_factor"]),
        bw_cutoff=float(run_card["bwcutoff"]),
        max_jet_flavor=int(run_card["maxjetflavor"]),
        masses=card_masses,
    )
    rng = np.random.default_rng(11)
    subprocesses = sorted(
        entry
        for entry in os.listdir(os.path.join(output, "SubProcesses"))
        if entry.startswith("P")
    )
    checked = 0
    for subprocess in subprocesses[:2]:
        directory = os.path.join(output, "SubProcesses", subprocess)
        with FortranProvider(directory) as provider:
            data = provider.fks_configurations
            born_count = len(provider.channels())
            for c, configuration in enumerate(data["configurations"]):
                final = [
                    card_masses.get(abs(pdg), 0.0)
                    for pdg in configuration["real_pdgs"][2:]
                ]
                p = born_points(final, 40, rng, 1500.0)
                p = boost_z(p, 0.0 if lepton else rng.uniform(-1, 1, len(p))[:, None])
                iconfig = rng.integers(1, born_count + 1, len(p))
                theirs = provider.mc_scale(p, iconfig, configuration=c)
                ours = real_reference(context, provider, data, c, p, iconfig, options)
                assert (theirs > 0).all()
                np.testing.assert_allclose(ours, theirs, rtol=RTOL, atol=0)
                checked += 1
    assert checked > 0


def test_rejections():
    from madspace.nlo.mcatnlo import mcatnlo_h_event_scale

    data = dict(
        nincoming=2,
        born_pdgs=[2, -2, 11, -11],
        born_color_flows=dict(
            flows=[[[501, 0], [0, 501], [0, 0], [0, 0]]], leading=[True]
        ),
        configurations=[
            dict(
                i_fks=5,
                j_fks=1,
                ij_pdg=2,
                real_pdgs=[2, -2, 11, -11, 21],
                real_colors=[3, -3, 1, 1, 8],
                real_charges=[2 / 3, -2 / 3, -1, 1, 0],
                fks_j_from_i=[[], [], [], [], [1, 2]],
                splitting_type=["QCD"],
            )
        ],
    )
    born = born_mapping([0.0] * 4, dict(energy=1000.0, lepton=False))
    generator = mcatnlo_h_event_scale(born, data, "PYTHIA8", 1.0, 1000.0)
    assert generator.configuration_count() == 1
    with pytest.raises(ValueError, match="PYTHIA8 or HERWIG7"):
        mcatnlo_h_event_scale(born, data, "PYTHIA6", 1.0, 1000.0)
