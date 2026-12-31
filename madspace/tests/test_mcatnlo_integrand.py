"""The MC@NLO channel integrand (MCatNLOChannelIntegrand, through
MCatNLOSubprocessIntegrand of madgraph.mg7.nlo.mcatnlo) against the points of
MadFKS of the MC@NLO reference of test_data/mcatnlo
(mcatnlo_reference/make_mcatnlo_reference.py): the weight lines of each FKS
configuration and, where madspace reaches every event of a point at one set
of random numbers, the S and H events and the integrand of MINT.

The random numbers of a configuration come from the inverse of its FKS
mapping at its event (the real momenta of its weight lines of types 1 and 11
in the lab frame). They are those of MINT for the radiation, also for an
incoming emitter, which the integrand samples here as MadFKS, log(1 - xi)
uniform (xi_sampling "logarithmic", isr_xi_hat_log of
genps_fks_radiation.f), so that the events of all configurations of a point
follow from one set. The color flow is the one MadFKS drew.

MadFKS weighs its lines with its PDFs and alpha_s, which madspace
interpolates from other grids. Each line is taken at its coefficient
C = wgt1 + wgt2 log(mu_R^2 / Q^2) + wgt3 log(mu_F^2 / Q^2) with the
luminosity and alpha_s of madspace at its momentum fractions and scales, and
the ratio of the two luminosities checks the flavors of the lines. The
mappings differ, so that the lines agree up to one Jacobian per set of
random numbers. madspace divides the spread of the n-body part over the
radiation by the cutoffs of the sampling for every emitter, MadFKS for a
final-state one only, so that the n-body part of an incoming emitter differs
by (1 - 1e-6) (1 - 5e-7). MadFKS sums the virtual over a random subset of the
helicities (NHelForMCoverHels of FKS_params.dat), which changes it where the
virtual over the Born depends on the helicities, so that the S events take
the virtual of madspace.
"""

import json
import math
import os

import numpy as np
import pytest
from fks_testing import FKS_OUTPUTS, fks_output, virtual_coefficients
from mcatnlo_testing import FILES, OUTPUTS, process_name

import madspace as ms

# pb per GeV^-2, conv of include_PDF_and_alphas of fks_singular.f
CONV = 389379660.0
# the n-body lines of nbody_lines
NBODY = (2, 3, 14)
LINES = list(ms.MCatNLOChannelIntegrand.line_types())
# the lines against those of MadFKS, relative to the largest one
RTOL = 1e-8
# the virtual against the one of MadFKS over a subset of the helicities
VIRTUAL_RTOL = 0.1
# the luminosity of madspace against that of MadFKS below x = 0.9: the
# median per configuration and flavor and the largest deviation, from the
# interpolation of the grids
DENSITY_MEDIAN = 1e-2
DENSITY_RTOL = 0.1
# the n-body part of madspace over that of MadFKS at an incoming emitter, see
# the module
INCOMING_SPREAD = 1 / ((1 - 1e-6) * (1 - 5e-7))
# the processes whose virtual over the Born does not depend on the
# helicities (a quark pair and a color singlet), where it agrees to RTOL
HELICITY_FREE = ("epem_jj", "pp_epem")


@pytest.fixture(scope="module")
def context():
    return ms.Context(device=ms.cpu_device())


def boost_z(p, y):
    p = np.array(p, dtype=float)
    out = p.copy()
    out[..., 0] = np.cosh(y) * p[..., 0] + np.sinh(y) * p[..., 3]
    out[..., 3] = np.sinh(y) * p[..., 0] + np.cosh(y) * p[..., 3]
    return out


def single(out):
    return np.asarray(out[0] if isinstance(out, (list, tuple)) else out)


def run(generator, context, *args):
    return single(ms.FunctionRuntime(generator.function(), context)(*args))


def subprocess_integrand(data, channel, output, context):
    """The MCatNLOSubprocessIntegrand of the subprocess of a channel, with the
    FKS configurations and the color flows of the reference."""
    from madgraph.mg7.nlo.core import (
        Couplings,
        integer,
        light_flavors,
        read_param_card,
        read_run_card,
    )
    from madgraph.mg7.nlo.mcatnlo import MCatNLOSubprocessIntegrand

    run_card = read_run_card(output, data["run_card"])
    n_f, n_l = light_flavors(output)
    if integer(run_card["maxjetflavor"]) < int(n_f):
        run_card["maxjetflavor"] = int(n_f)
    param_card = read_param_card(os.path.join(output, "Cards", "param_card.dat"))
    couplings = Couplings(
        os.path.join(output, "SubProcesses", "madspace_nlo"),
        run_card,
        param_card,
        context,
    )
    return MCatNLOSubprocessIntegrand(
        os.path.join(output, "SubProcesses", channel["subprocess"]),
        run_card,
        param_card,
        couplings,
        context,
        n_f,
        n_l,
        color_flows=(
            [flow["icolup"] for flow in channel["born_flows"]],
            [flow["leading"] for flow in channel["born_flows"]],
        ),
        configurations=channel["fks_configurations"],
        xi_sampling="logarithmic",
    )


def configuration_events(mapping, point):
    """Per configuration its event in the lab frame (momenta, x1, x2) and the
    random numbers of the inverse of its FKS mapping there."""
    events = {}
    for c in point["contributions"]:
        if c["type"] not in (1, 11):
            continue
        k = c["nFKS"] - 1
        momenta = boost_z(c["momenta_m"][1], -c["y_bst"])
        x1, x2 = np.array([c["bjx"][0]]), np.array([c["bjx"][1]])
        r = mapping.map_inverse(
            [momenta[None], x1, x2], [np.array([k], dtype=np.int32)]
        )
        r = np.array(np.asarray(r[0])[0])
        if k in events:
            np.testing.assert_allclose(r, events[k][3], rtol=0, atol=1e-9)
        events[k] = (momenta, x1[0], x2[0], r)
    return events


def flow_random(point, leading):
    """The random number of MCatNLOColorFlow in the middle of the interval of
    the flow that MadFKS drew, any where it drew none."""
    if point["flow"] <= 0:
        return 0.5
    weights = np.array(point["born_flow_weights"][0]["weights"]) * np.array(leading)
    upper = np.cumsum(weights)
    flow = point["flow"] - 1
    return (upper[flow] - 0.5 * weights[flow]) / upper[-1]


def madfks_lines(integrand, context, point, densities):
    """The weight lines of MadFKS at a point in the layout of
    MCatNLOChannelIntegrand (lines (k, 10, r) and nbody (3, f)), as MadFKS
    has them and with the luminosity and alpha_s of madspace. Adds to
    densities per configuration and real flavor the ratios of the luminosity
    of madspace over that of MadFKS of the lines below x = 0.9."""
    from madspace.nlo.fks import fks_born_flavor_indices

    fks = integrand.configurations
    underlying = fks_born_flavor_indices(fks)
    contributions = point["contributions"]
    scales = np.array([c["scales2"] for c in contributions])
    coefficients = [
        w1 + w2 * math.log(mur2 / q2) + w3 * math.log(muf2 / q2)
        for (w1, w2, w3), (q2, mur2, muf2) in zip(
            (c["wgt"] for c in contributions), scales
        )
    ]
    values = dict(
        x1=np.array([c["bjx"][0] for c in contributions]),
        x2=np.array([c["bjx"][1] for c in contributions]),
        fact_scale1=np.sqrt(scales[:, 2]),
        fact_scale2=np.sqrt(scales[:, 2]),
    )
    names = integrand.luminosity.arg_types().keys()
    luminosity = run(integrand.luminosity, context, *(values[n] for n in names))
    alpha_s = run(integrand.running_coupling, context, np.sqrt(scales[:, 1]))
    shape = (len(fks["configurations"]), len(LINES), max(map(len, underlying)))
    result = [
        dict(lines=np.zeros(shape), nbody=np.zeros((3, len(fks["born_flavors"]))))
        for _ in range(2)
    ]
    for row, (c, coefficient) in enumerate(zip(contributions, coefficients)):
        k = c["nFKS"] - 1
        g = math.sqrt(4 * math.pi * alpha_s[row])
        for j, w in enumerate(c["parton_iproc"]):
            group = integrand.real_flavors[k][j]
            ours = coefficient * g ** c["QCDpower"] * luminosity[row, group] * CONV
            if w != 0 and max(c["bjx"]) < 0.9:
                theirs = w / (coefficient * c["g_strong"] ** c["QCDpower"] * CONV)
                densities.setdefault((k, j), []).append(luminosity[row, group] / theirs)
            for lines, value in zip(result, (w, ours)):
                if c["type"] in LINES:
                    lines["lines"][k, LINES.index(c["type"]), j] += value
                else:
                    lines["nbody"][NBODY.index(c["type"]), underlying[k][j]] += value
    return result


def events(integrand, lines, nbody):
    """The S event of each flavor of the Born and the H event of each
    configuration and real flavor of the lines."""
    from madspace.nlo.fks import fks_born_flavor_indices

    underlying = fks_born_flavor_indices(integrand.configurations)
    h_types = [LINES.index(t) for t in (1, 13, 8, 9, 10)]
    s_types = [LINES.index(t) for t in (11, 12, 4, 5, 6)]
    s = nbody.sum(axis=0)
    for k, flavors in enumerate(underlying):
        for j, b in enumerate(flavors):
            s[b] += lines[k, s_types, j].sum()
    return s, lines[:, h_types].sum(axis=1)


def compare(name, ours, theirs, scale, rtol=RTOL):
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    bad = np.abs(ours - theirs) > rtol * scale
    assert not bad.any(), (name, np.argwhere(bad).tolist(), ours[bad], theirs[bad])


def check_mint(integrand, point, lines):
    """The integrand of MINT (f(1) and f(2) of fill_mint_function_NLOPS) from
    the lines of MadFKS by the S and H events of MCatNLOChannelIntegrand."""
    s, h = events(integrand, lines["lines"], lines["nbody"])
    scale = max(np.abs(lines["lines"]).max(), np.abs(lines["nbody"]).max())
    abs_weight, weight = point["mint"][:2]
    assert abs(s.sum() + h.sum() - weight) <= 1e-10 * scale
    assert abs(np.abs(s).sum() + np.abs(h).sum() - abs_weight) <= 1e-10 * scale


@pytest.mark.skipif(not FKS_OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no outputs")
@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_against_madfks(path, context):
    """The lines of each configuration at its event, the virtual, and the
    events and the integrand of MINT where all configurations take the
    random numbers of MINT for the radiation."""
    name = process_name(path)
    output = fks_output(OUTPUTS[name])
    with open(path) as f:
        data = json.load(f)
    virtual_rtol = RTOL if name in HELICITY_FREE else VIRTUAL_RTOL
    energy = 2 * math.sqrt(
        float(data["run_card"]["ebeam1"]) * float(data["run_card"]["ebeam2"])
    )
    integrands, densities_of = {}, {}
    seen = dict(points=0, full=0, mc=0, real=0)
    try:
        for channel in data["channels"]:
            key = channel["subprocess"]
            if key not in integrands:
                integrands[key] = subprocess_integrand(data, channel, output, context)
            integrand = integrands[key]
            j_fks = integrand.configurations["configurations"][
                integrand.nbody_configuration
            ]["j_fks"]
            spread = INCOMING_SPREAD if j_fks <= integrand.incoming else 1.0
            leading = [flow["leading"] for flow in channel["born_flows"]]
            runtimes = {}
            densities = densities_of.setdefault(key, {})
            for point in channel["points"]:
                if point["rejected"] or not point["contributions"]:
                    continue
                seen["points"] += 1
                madfks, theirs = madfks_lines(integrand, context, point, densities)
                check_mint(integrand, point, madfks)
                ichan = point["iconfig"] - 1
                found = configuration_events(integrand.mappings[ichan], point)
                assert found, point["point"]
                configurations = sorted(found)
                if ichan not in runtimes:
                    generator = integrand.channel_integrand(ichan, context)
                    runtimes[ichan] = (
                        ms.FunctionRuntime(generator.function(), context),
                        list(generator.return_types().keys()),
                        virtual_coefficients(generator, 1),
                    )
                runtime, names, coefficients = runtimes[ichan]
                count = len(configurations)
                out = runtime(
                    np.array([found[k][3] for k in configurations]),
                    np.full(count, flow_random(point, leading)),
                    np.full(count, 0.5),
                    np.full(count, 0.25),
                    np.full(count, 0.5),
                    np.ones(count),
                    np.repeat(coefficients, count, axis=0),
                    np.ones(count),
                )
                out = dict(zip(names, (np.asarray(o) for o in out)))
                if point["flow"] > 0:
                    assert (out["color_flow"] == point["flow"] - 1).all()
                for i, k in enumerate(configurations):
                    momenta, x1, x2, _ = found[k]
                    np.testing.assert_allclose(
                        out["momenta"][i, k], momenta, rtol=0, atol=1e-10 * energy
                    )
                    np.testing.assert_allclose(
                        [out["x1"][i, k], out["x2"][i, k]], [x1, x2], rtol=0, atol=1e-10
                    )
                    lines, reference = out["lines"][i, k], theirs["lines"][k]
                    j = np.unravel_index(np.abs(reference).argmax(), reference.shape)
                    rho = lines[j] / reference[j]
                    compare(
                        ("lines", k), lines, rho * reference, abs(rho * reference[j])
                    )
                    seen["mc"] += bool(reference[LINES.index(12)].any())
                    seen["real"] += bool(reference[LINES.index(1)].any())
                    # the n-body part, spread over the radiation
                    nbody, reference = out["nbody_lines"][i], theirs["nbody"]
                    if not reference[:2].any():
                        assert not nbody.any()
                        continue
                    rho = nbody[:2].sum() / reference[:2].sum()
                    scale = np.abs(rho * reference[:2]).max()
                    compare("nbody", nbody[:2], rho * reference[:2], scale)
                    scale = np.abs(rho * reference[2]).max()
                    compare(
                        "virtual", nbody[2], rho * reference[2], scale, virtual_rtol
                    )
                # one set of random numbers of all configurations with the
                # radiation of MINT: the events and the integrand of MINT
                present = {k for k, lines in enumerate(theirs["lines"]) if lines.any()}
                radiation = np.array(point["xx"][-3:])
                if not present <= set(found) or any(
                    np.abs(found[k][3] - found[configurations[0]][3]).max() > 1e-9
                    or np.abs(found[k][3][-3:] - radiation).max() > 1e-9
                    for k in configurations
                ):
                    continue
                seen["full"] += 1
                lines = out["lines"][0]
                j = np.unravel_index(np.abs(theirs["lines"]).argmax(), lines.shape)
                rho = lines[j] / theirs["lines"][j]
                nbody = rho * spread * theirs["nbody"]
                nbody[2] = out["nbody_lines"][0, 2]
                s, h = events(integrand, rho * theirs["lines"], nbody)
                scale = max(abs(rho * theirs["lines"][j]), np.abs(nbody).max())
                compare("lines", lines, rho * theirs["lines"], scale)
                compare("nbody", out["nbody_lines"][0], nbody, scale)
                compare("s", out["s_weights"][0], s, scale)
                compare("h", out["h_weights"][0], h, scale)
                compare("weight", out["weight"][0], s.sum() + h.sum(), scale)
                abs_weight = np.abs(s).sum() + np.abs(h).sum()
                compare("abs_weight", out["abs_weight"][0], abs_weight, scale)
    finally:
        for integrand in integrands.values():
            integrand.close()
    assert seen["mc"] and seen["real"]
    for densities in densities_of.values():
        for ratios in densities.values():
            deviation = np.abs(np.array(ratios) - 1)
            assert np.median(deviation) <= DENSITY_MEDIAN
            assert deviation.max() <= DENSITY_RTOL
    assert seen["full"] == seen["points"]


@pytest.mark.skipif(not FKS_OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no outputs")
def test_rejections(context):
    from madgraph.mg7.nlo.core import read_param_card, read_run_card
    from madgraph.mg7.nlo.mcatnlo import MCatNLOSubprocessIntegrand

    from madspace.nlo.fks import fks_subtraction

    path = next(f for f in FILES if os.path.basename(f) == "epem_jj_pythia8.json")
    output = fks_output(OUTPUTS[process_name(path)])
    with open(path) as f:
        data = json.load(f)
    channel = data["channels"][0]
    integrand = subprocess_integrand(data, channel, output, context)
    try:
        arguments = integrand.channel_arguments(0, context)
        ms.MCatNLOChannelIntegrand(**arguments)
        k = integrand.configuration_count
        fks = integrand.configurations
        for change, message in (
            (
                dict(subtraction=fks_subtraction(integrand.born_mapping, fks)),
                "needs the MC@NLO counterterms",
            ),
            (dict(nbody_configuration=k), "no configuration"),
            (dict(channel=integrand.channel_count + 3), "no Born diagram"),
            (
                dict(real_indices=[len(arguments["reals"])] * k),
                "no real matrix element",
            ),
            (dict(real_born_flavors=[[9]] * k), "no flavor 9 of the Born"),
            (dict(color_representations=[1]), "a color representation per Born leg"),
        ):
            with pytest.raises(ValueError, match=message):
                ms.MCatNLOChannelIntegrand(**{**arguments, **change})
    finally:
        integrand.close()
    run_card = read_run_card(output, data["run_card"])
    param_card = read_param_card(os.path.join(output, "Cards", "param_card.dat"))
    directory = os.path.join(output, "SubProcesses", channel["subprocess"])
    for change, message in (
        (dict(parton_shower="HERWIG6"), "the shower HERWIG6"),
        (dict(dynamical_scale_choice=0), "the scale of the user"),
        (dict(lpp1=2), "beams"),
    ):
        with pytest.raises(NotImplementedError, match=message):
            MCatNLOSubprocessIntegrand(
                directory, {**run_card, **change}, param_card, None, context, 4, 3
            )


def test_one_born_per_point(context):
    """The Born is evaluated once per point, so that a floor of the Born
    mapping that depends on the emitter is refused."""
    path = next(f for f in FILES if process_name(f) == "pp_epem")
    output = fks_output(OUTPUTS[process_name(path)])
    with open(path) as f:
        data = json.load(f)
    channel = data["channels"][0]
    integrand = subprocess_integrand(data, channel, output, context)
    try:
        arguments = integrand.channel_arguments(0, context)
        mapping = integrand.mappings[0]
        emitters = [j for _, j in mapping.configurations()]
        assert min(emitters) < 2
        born = ms.PhaseSpaceMapping(
            integrand.born_masses, integrand.energy, sqrt_s_hat_min_condition=True
        )
        for pairs, refused in (
            (mapping.configurations(), False),
            (mapping.configurations()[:-1] + [(4, 3)], True),
        ):
            kinematics = ms.FKSKinematics(
                ms.FKSConfigurationMapping(born, pairs, sqrt_s_hat_floor=100.0)
            )
            change = {**arguments, "kinematics": kinematics}
            if refused:
                with pytest.raises(ValueError, match="need the same Born"):
                    ms.MCatNLOChannelIntegrand(**change)
            else:
                ms.MCatNLOChannelIntegrand(**change)
    finally:
        integrand.close()
