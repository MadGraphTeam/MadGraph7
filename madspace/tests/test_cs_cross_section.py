"""The cross sections of the Catani-Seymour NLO driver (madgraph/mg7/nlo/cs.py)
on the aMC@NLO outputs of the references of test_fks_cross_section.py
(MADSPACE_FKS_OUTPUTS), with their run and param cards.

For e+ e- > j j at a fixed scale the n-body stream is sigma_LO (1 + C_F
alpha_s / pi) on the same points: the virtual and the insertion operator I
add up to C_F alpha_s / pi times the Born, whatever the scale, which fixes
the finite part of I against the normalization of the virtual of MadLoop.
Without cuts the NLO is sigma_LO (1 + alpha_s / pi), so that the real
stream gives (1 - C_F) alpha_s / pi sigma_LO.

The real stream subtracts the dipoles with the Born blocks of the Fortran
provider: at the points of the references of test_cs_dipoles.py
(test_data/cs) they have to give the dipoles of pyAmpliCol, and their sum
the real matrix element in the soft and collinear limits, with gluons in
the initial state (p p > t t~) and in the final state (e+ e- > j j j, with
the splittings of a final-state gluon into g g and q q~). The NLO cross
sections are those of MG5aMC within PULL combined errors and do not depend
on alpha, also for p p > e+ e- j, whose jet radiates against the incoming
partons and the incoming partons against it, for the decays t > b w+ with a
massive and a massless b, whose b radiates against the top, and for dressed
electrons and positrons (e+ e- > j j at the Z pole and e+ e- > t t~ at 500
GeV with ISR, and the latter with the beamstrahlung of the ILC). They agree
with those of MG5aMC also for a W at rest in the partonic frame (p p > w+),
isolated photons (p p > a a, with longer runs), elastic photon beams (a a >
t t~) and QED corrections in the complex-mass scheme (p p > e+ e- [QED]).
MADSPACE_FKS_POINTS sets the number of points per channel of an iteration,
POINTS by default, with which the tests take a few minutes on one core,
most of it for the real streams of p p > t t~ (66 channels) and e+ e- > j
j j (112). p p > e+ e- j (672 channels in its real stream, about five
minutes a run there) runs only with MADSPACE_FKS_SLOW=1, its n-body stream
always, with the cuts in its mappings and without.
"""

import copy
import functools
import glob
import json
import math
import os
import tempfile

import numpy as np
import pytest
from fks_testing import fks_output
from madgraph.mg7.nlo.core import Runtime, light_flavors, madspace
from madgraph.mg7.nlo.cs import STREAMS, CSRun, spin_configuration
from madgraph.mg7.nlo.provider import boost_z, partonic_frame
from nlo_reference import CSReferenceRun, dipole_variables

OUTPUTS = os.environ.get("MADSPACE_FKS_OUTPUTS")
needs_outputs = pytest.mark.skipif(
    not OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no aMC@NLO outputs"
)
POINTS = int(os.environ.get("MADSPACE_FKS_POINTS", "1000"))
SLOW = os.environ.get("MADSPACE_FKS_SLOW") == "1"
# the references whose real stream runs only with MADSPACE_FKS_SLOW=1
SLOW_REFERENCES = {"pp_epemj"}
# the references whose runs take a multiple of POINTS and more grid and
# integration iterations than 2 and 3: (factor, grid iterations, iterations).
# The LO of p p > a a has rare large weights, with which a subprocess came out
# 4.7 standard deviations low otherwise.
LONGER_RUNS = {"pp_aa": (4, 4, 6)}
PULL = 4.0
TESTS = os.path.dirname(__file__)
DATA = os.path.join(TESTS, "test_data", "fks_cross_section")
CF = 4.0 / 3.0


@functools.cache
def reference(name):
    with open(os.path.join(DATA, f"{name}.json")) as f:
        return json.load(f)


@functools.cache
def dipole_reference(name):
    with open(os.path.join(TESTS, "test_data", "cs", f"{name}.json")) as f:
        return json.load(f)


def make_run(
    name, alpha=1.0, streams=STREAMS, points=POINTS, run_class=CSRun, **options
):
    if name in SLOW_REFERENCES and "real" in streams and not SLOW:
        pytest.skip(f"{name} runs only with MADSPACE_FKS_SLOW=1")
    data = reference(name)
    tag = "_".join([name, str(alpha), *streams, options.get("channels", "pairs")])
    factor, grid_iterations, max_iterations = LONGER_RUNS.get(name, (1, 2, 3))
    return run_class(
        fks_output(data["output"]),
        alpha=alpha,
        streams=streams,
        run_card=data["run_card"],
        param_card=data["param_card"],
        run_path=os.path.join(tempfile.gettempdir(), "madspace_cs_runs", tag),
        seed=4711,
        accuracy=0.0,
        grid_points=factor * points,
        grid_iterations=grid_iterations,
        points=factor * points,
        max_iterations=max_iterations,
        **options,
    )


@functools.cache
def cs_run(name, alpha=1.0, streams=STREAMS):
    """The finished run of the CS driver on the output of a reference."""
    run = make_run(name, alpha, streams)
    run.run()
    return run


def alpha_s_of(run, scale):
    return float(
        Runtime(run.couplings.running, run.context)(np.array([scale]))["alpha_s"][0]
    )


def pull(ours, theirs):
    return (ours["sigma"] - theirs["sigma"]) / math.hypot(
        ours["error"], theirs["error"]
    )


@needs_outputs
def test_epem_jj_nbody():
    """At a fixed scale without cuts the n-body stream minus (1 + C_F
    alpha_s / pi) LO is zero on the same points, per subprocess, with the
    alpha_s of the run."""
    data = reference("epem_jj_fixed")
    run = cs_run("epem_jj_fixed", streams=("nbody",))
    k = 1 + CF * alpha_s_of(run, float(data["run_card"]["mur_ref_fixed"])) / math.pi
    result = run.result()
    for subprocess, entry in result["subprocesses"].items():
        difference, error = run.combination([1.0, -k, 0.0], subprocess)
        assert abs(difference) < 1e-12 * entry["lo"]["sigma"], subprocess
        np.testing.assert_allclose(
            entry["nlo"]["sigma"] / entry["lo"]["sigma"], k, rtol=1e-12
        )


@needs_outputs
@pytest.mark.parametrize("alpha", [1.0, 0.1])
def test_epem_jj_real(alpha):
    """At a fixed scale without cuts the NLO of e+ e- > j j is sigma_LO (1 +
    alpha_s / pi) and, at alpha = 1, its real stream (1 - C_F) alpha_s / pi
    sigma_LO, within PULL errors."""
    data = reference("epem_jj_fixed")
    run = cs_run("epem_jj_fixed", alpha)
    a = alpha_s_of(run, float(data["run_card"]["mur_ref_fixed"])) / math.pi
    result = run.result()
    lo = result["lo"]["sigma"]
    reals = [
        run.combination([1.0, 0.0, 0.0], name)
        for name in result["subprocesses"]
        if " real " in name
    ]
    assert reals
    if alpha == 1.0:
        sigma = sum(value for value, _ in reals)
        error = math.sqrt(sum(e**2 for _, e in reals))
        assert abs(sigma - (1 - CF) * a * lo) < PULL * error, (sigma, error)
    difference, error = run.combination([1.0, -(1 + a), 0.0])
    assert abs(difference) < PULL * error, (difference, error)
    assert error < 1e-3 * lo


@needs_outputs
@pytest.mark.parametrize(
    "name",
    [
        "epem_jj",
        "epem_jj_antikt",
        "pp_epem",
        "pp_ttx",
        "epem_jjj",
        "pp_epemj",
        "t_bw",
        "t_bw_mb0",
        "t_bwg",
        "t_bwg_mb0",
        "epem_jj_isr",
        "epem_ttx_isr",
        "epem_ttx_ilc",
        "pp_wp",
        "pp_aa",
        "aa_ttx",
        "pp_epem_qed",
    ],
)
def test_against_mg5amc(name):
    """The LO and NLO cross sections of the CS driver and those of MG5aMC,
    the LO also per subprocess."""
    data = reference(name)
    ours = cs_run(name).result()
    for subprocess, theirs in data["lo"]["subprocesses"].items():
        value = ours["subprocesses"][subprocess]["lo"]
        assert abs(pull(value, theirs)) < PULL, (subprocess, value, theirs)
    for order in ("lo", "nlo"):
        assert abs(pull(ours[order], data[order])) < PULL, (order, ours, data[order])


@needs_outputs
def test_s_hat_shift(monkeypatch):
    """The Born mappings of both streams sample s_hat flat below the bound of
    the Born cuts (mll_sf) and falling above, so that a steeper s_hat power
    (1.5) does not put the points below the cuts, where VEGAS did not recover
    them (p p > e+ e- 17 standard deviations low at these points without the
    shift)."""
    ms = madspace()
    mapping = ms.PhaseSpaceMapping
    shifts = []

    def steeper(*args, **kwargs):
        shifts.append(kwargs.get("s_hat_shift"))
        return mapping(*args, s_hat_power=1.5, **kwargs)

    monkeypatch.setattr(ms, "PhaseSpaceMapping", steeper)
    data = reference("pp_epem")
    run = make_run("pp_epem", points=2 * POINTS)
    # without the pole check, whose Born mapping has no shift
    run.fks_params["IRPoleCheckThreshold"] = -1.0
    run.run()
    mll_sf = float(data["run_card"]["mll_sf"])
    assert shifts and all(s == pytest.approx(mll_sf**2, rel=1e-12) for s in shifts)
    ours = run.result()
    for order in ("lo", "nlo"):
        assert abs(pull(ours[order], data[order])) < PULL, (order, ours, data[order])


@needs_outputs
def test_nbody_cuts(monkeypatch):
    """The mappings of the n-body stream take the cuts of the Born: its cross
    section for p p > e+ e- j, with a single jet, is the same as without them in
    the mappings, with less than 0.8 of the error (about 0.4), and the LO is that
    of MG5aMC."""
    ms = madspace()
    mapping = ms.PhaseSpaceMapping
    data = reference("pp_epemj")
    results = []
    for with_cuts in (True, False):
        taken = []

        def spy(*args, **kwargs):
            taken.append(kwargs.get("cuts"))
            if not with_cuts:
                kwargs.pop("cuts", None)
                kwargs.pop("invariant_power", None)
            return mapping(*args, **kwargs)

        monkeypatch.setattr(ms, "PhaseSpaceMapping", spy)
        run = make_run("pp_epemj", alpha=0.1, streams=("nbody",))
        # without the pole check, whose Born mapping has no cuts
        run.fks_params["IRPoleCheckThreshold"] = -1.0
        run.run()
        ptj = float(data["run_card"]["ptj"])
        assert taken and all(sorted(c.pt_min()) == [0, 0, ptj] for c in taken)
        results.append(run.result())
        run.close()
    cut, free = results
    for order in ("lo", "nlo"):
        assert abs(pull(cut[order], free[order])) < PULL, (order, cut, free)
        assert cut[order]["error"] < 0.8 * free[order]["error"], (order, cut, free)
    assert abs(pull(cut["lo"], data["lo"])) < PULL, (cut["lo"], data["lo"])


@needs_outputs
@pytest.mark.parametrize("channels", ["combined", "reals"])
def test_channel_sets(channels):
    """With the channels of all dipoles and diagrams (combined) and of the
    diagrams alone (reals), besides those of the default (pairs) in the other
    tests: the real stream of e+ e- > j j at a fixed scale without cuts is
    (1 - C_F) alpha_s / pi sigma_LO, and the NLO of p p > t t~ that of
    MG5aMC, within PULL errors."""
    data = reference("epem_jj_fixed")
    run = make_run("epem_jj_fixed", streams=("real",), channels=channels)
    run.run()
    diagrams = [
        m is None for integrand in run.integrands for m, _ in integrand.channels
    ]
    assert any(diagrams)
    assert all(diagrams) == (channels == "reals")
    a = alpha_s_of(run, float(data["run_card"]["mur_ref_fixed"])) / math.pi
    lo = data["lo"]["sigma"]
    sigma, error = run.combination([1.0, 0.0, 0.0])
    assert abs(sigma - (1 - CF) * a * lo) < PULL * error, (sigma, error)
    run.close()
    data = reference("pp_ttx")
    run = make_run("pp_ttx", channels=channels)
    run.run()
    ours = run.result()
    run.close()
    assert abs(pull(ours["nlo"], data["nlo"])) < PULL, (ours["nlo"], data["nlo"])


@needs_outputs
@pytest.mark.parametrize("name", ["pp_ttx", "epem_jjj", "pp_wp", "t_bw"])
def test_real_topologies(name):
    """The mappings of the diagrams of the real processes of the output
    (real_topology of nlo/core.py, from real_channels_structure.json, with
    the four-gluon vertices of g g > t t~ g) map random numbers to events and
    back. The round trip is as good as the conditioning of the mappings, a
    few 1e-6 of the random numbers at worst (2 > 4 at 13 TeV)."""
    from madgraph.mg7.nlo.core import real_topology

    ms = madspace()
    context = ms.Context(ms.cpu_device())
    directories = glob.glob(
        os.path.join(fks_output(reference(name)["output"]), "SubProcesses", "P*")
    )
    count = 0
    for directory in sorted(directories):
        with open(os.path.join(directory, "real_channels_structure.json")) as f:
            structure = json.load(f)
        for real in structure["reals"]:
            incoming = sum(1 for leg in real["legs"] if not leg[2])
            masses = [float(m) for m in real["masses"]]
            energy = masses[0] if incoming == 1 else 13000.0
            leptonic = incoming == 1 or name.startswith("epem")
            for diagram in real["diagrams"]:
                mapping = ms.PhaseSpaceMapping(
                    real_topology(diagram, masses, incoming),
                    energy,
                    leptonic=leptonic,
                )
                forward = ms.FunctionRuntime(mapping.forward_function(), context)
                inverse = ms.FunctionRuntime(mapping.inverse_function(), context)
                x = np.random.default_rng(count).random((50, mapping.random_dim()))
                out = [np.array(np.from_dlpack(t)) for t in forward.call([x])]
                momenta, det = out[0], out[-1]
                fractions = [np.broadcast_to(f, 50).copy() for f in out[1:3]]
                back = inverse.call([momenta, *fractions])
                r, density = [np.array(np.from_dlpack(t)) for t in back]
                good = det > 0
                assert good.mean() > 0.9
                np.testing.assert_allclose(r[good], x[good], atol=1e-5)
                np.testing.assert_allclose(density[good] * det[good], 1.0, rtol=1e-4)
                count += 1
    assert count > 0


@needs_outputs
@pytest.mark.parametrize(
    "name",
    [
        "epem_jj",
        "pp_epem",
        "epem_jjj",
        "pp_epemj",
        "t_bw",
        "t_bw_mb0",
        "t_bwg",
        "t_bwg_mb0",
        "epem_ttx_isr",
    ],
)
def test_alpha_independence(name):
    """The NLO cross section does not depend on alpha (1 and 0.1 for all
    families), within PULL combined errors."""
    ours = cs_run(name).result()["nlo"]
    other = cs_run(name, 0.1).result()["nlo"]
    assert abs(pull(ours, other)) < PULL, (ours, other)


@needs_outputs
def test_info_json():
    """The info.json of a run with both streams: its channels add up to the
    NLO cross section, and so do its histograms, whose real stream fills the
    real emission and the Borns of the dipoles of each point."""
    run = cs_run("epem_jj")
    with open(os.path.join(run.run_path, "info.json")) as f:
        info = json.load(f)
    result = run.result()
    assert info["status"] == "done"
    np.testing.assert_allclose(info["process"]["mean"], result["nlo"]["sigma"])
    channels = info["channels"]
    np.testing.assert_allclose(
        sum(c["mean"] for c in channels), result["nlo"]["sigma"], rtol=1e-12
    )
    assert any(" real " in c["name"] for c in channels)
    assert info["histograms"]
    for histogram in info["histograms"]:
        assert len(histogram["bin_values"]) == histogram["bin_count"] + 2
        np.testing.assert_allclose(
            sum(histogram["bin_values"]), result["nlo"]["sigma"], rtol=1e-10
        )
    assert set(info["cs"]["matrix_elements"]) == set(run.subprocesses)


@pytest.fixture(scope="module")
def real_stream():
    """The runs of the Python reference (CSReferenceRun) with the real stream
    alone, set up and not run, by reference, technical cut and channels,
    closed at the end of the module."""
    runs = {}

    def get(name, technical_cut, channels="pairs"):
        key = name, technical_cut, channels
        if key not in runs:
            run = make_run(
                name,
                streams=("real",),
                run_class=CSReferenceRun,
                technical_cut=technical_cut,
                channels=channels,
            )
            run.setup()
            runs[key] = run
        return runs[key]

    yield get
    for run in runs.values():
        run.close()


def real_integrand(run, pdgs):
    """The real integrand of a run with the flavor line pdgs, None without
    one (a line of the reference in another order of the particles)."""
    return next((i for i in run.integrands if list(pdgs) in i.flavors), None)


# the references of the runs and of pyAmpliCol at the points of
# test_cs_dipoles.py: initial-state gluons (p p > t t~) and a final-state
# gluon in the Born, with its splittings into g g and q q~ (e+ e- > j j j),
# with the precision of the dipoles (2e-6 at lambda = 1e-4 where the Born of
# a dipole has a soft gluon of the limit of another pair, since the Born of
# the Fortran loses digits there as the real does)
DIPOLE_CASES = [("pp_ttx", "pp_ttx", 1e-9), ("epem_jjj", "epem_uuxg", 1e-5)]


def reference_weights(integrand, points):
    """The real weight and the weights of the dipoles of the integrand at
    the real emissions of reference points, in channel 0 with a Jacobian of
    one."""
    momenta = np.array([p["momenta"] for p in points])
    x1 = np.array([p["x1"] for p in points])
    x2 = np.array([p["x2"] for p in points])
    return integrand.weights(0, momenta, x1, x2, np.ones(len(points)))


@needs_outputs
@pytest.mark.parametrize("name,reference,rtol", DIPOLE_CASES)
def test_dipole_blocks(real_stream, name, reference, rtol):
    """The dipoles of the real stream with the blocks of the Fortran provider
    are those of pyAmpliCol at the points of the reference of
    test_cs_dipoles.py, with the spin correlation in the factorized form
    <T_j . T_k> k_t B k_t / B: its Born B(k_t) of the azimuthal part of an
    FKS configuration is the spin tensor of the Born contracted with
    k_t."""
    data = dipole_reference(reference)
    run = real_stream(name, 1e-6)
    g2 = 4 * math.pi * data["setup"]["alpha_s"]
    reals = {}
    for point in data["points"]:
        reals.setdefault(point["real"], []).append(point)
    checked = 0
    for real, points in reals.items():
        integrand = real_integrand(run, data["reals"][real]["pdgs"])
        if integrand is None:
            continue
        dipoles = [d for d in data["cs"] if d["real"] == real]
        assert [(d["i"], d["j"], d["k"]) for d in dipoles] == [
            (d.entry["i"], d.entry["j"], d.entry["k"]) for d in integrand.dipoles
        ]
        momenta = np.array([p["momenta"] for p in points])
        x1 = np.array([p["x1"] for p in points])
        x2 = np.array([p["x2"] for p in points])
        out = integrand.subtraction(momenta, x1, x2)
        for m, dipole in enumerate(integrand.dipoles):
            me = out["born_momenta"][:, m][:, dipole.order]
            cm, boost = partonic_frame(me, 2)
            k_t = boost_z(out["spin_vector"][:, m], boost)
            born = dipole.born.provider.born(
                cm, np.full(len(points), dipole.configuration)
            )
            ours = integrand.dipole_value(
                dipole,
                cm,
                k_t,
                out["color_weight"][:, m],
                out["spin_weight"][:, m],
                born,
            )[:, 0]
            entries = [p["dipoles"][m] for p in points]
            theirs = out["color_weight"][:, m] * np.array(
                [e["color_correlated"] for e in entries]
            )
            if dipole.gluon:
                lab = out["spin_vector"][:, m]
                tensor = np.array([e["born_spin_correlated"] for e in entries])
                ratio = np.array([e["color_correlated"] / e["born"] for e in entries])
                contracted = np.einsum("bm,bmn,bn->b", lab, tensor, lab)
                theirs = theirs + out["spin_weight"][:, m] * ratio * contracted
                checked += 1
            power = dipole.born.qcd_powers[0] // 2
            np.testing.assert_allclose(ours, theirs / g2**power, rtol=rtol, atol=0)
    assert checked


@needs_outputs
def test_identical_gluon_spin(real_stream):
    """A gluon dipole with the FKS configuration of the identical gluon on
    the same side and the momenta of the two exchanged (as for a gluon
    without a configuration of its own, see identical_spin_configuration) is
    the dipole with its own configuration: the two incoming gluons of g g >
    t t~."""
    data = dipole_reference("pp_ttx")
    run = real_stream("pp_ttx", 1e-6)
    checked = 0
    for real in {point["real"] for point in data["points"]}:
        points = [p for p in data["points"] if p["real"] == real]
        integrand = real_integrand(run, data["reals"][real]["pdgs"])
        if integrand is None:
            continue
        momenta = np.array([p["momenta"] for p in points])
        x1 = np.array([p["x1"] for p in points])
        x2 = np.array([p["x2"] for p in points])
        out = integrand.subtraction(momenta, x1, x2)
        for m, dipole in enumerate(integrand.dipoles):
            emitter = dipole.legs[0]
            if not dipole.gluon or emitter >= 2:
                continue
            other = 1 - emitter
            if dipole.born.born_pdgs[other] != 21:
                continue
            me = out["born_momenta"][:, m][:, dipole.order]
            cm, boost = partonic_frame(me, 2)
            k_t = boost_z(out["spin_vector"][:, m], boost)
            provider = dipole.born.provider
            born = provider.born(cm, np.full(len(points), dipole.configuration))
            weights = out["color_weight"][:, m], out["spin_weight"][:, m]
            own = integrand.dipole_value(dipole, cm, k_t, *weights, born)
            exchanged = copy.copy(dipole)
            exchanged.swap = other
            exchanged.configuration = spin_configuration(provider, other)
            assert exchanged.configuration != dipole.configuration
            theirs = integrand.dipole_value(exchanged, cm, k_t, *weights, born)
            scale = np.abs(own).max()
            np.testing.assert_allclose(theirs, own, rtol=1e-10, atol=1e-12 * scale)
            checked += 1
    assert checked


@needs_outputs
@pytest.mark.parametrize("name,reference,rtol", DIPOLE_CASES)
def test_real_limits(real_stream, name, reference, rtol):
    """The real stream along the rays of the reference of
    test_cs_dipoles.py into the soft and collinear limits of each pair of
    dipoles, without the technical cut: |R - sum D| / R falls by a factor
    3 from lambda = 1e-2 to 1e-3 (0.1 to 1e-2 for the soft limits, where
    the real matrix element of the Fortran loses digits as 1 / xi^2), to
    below 1e-2, with the scales, densities and alpha_s of each dipole those
    of its Born. Their differences to those of the real emission add terms
    linear in lambda, which can cancel those of the dipoles at lambda =
    0.1."""
    data = dipole_reference(reference)
    run = real_stream(name, 0.0)
    reals = {}
    for point in data["points"]:
        ray = point["ray"]
        if ray["limit"] == "none" or ray["lam"] < (
            1e-2 if ray["limit"] == "soft" else 1e-3
        ):
            continue
        reals.setdefault(point["real"], []).append(point)
    rays = {}
    for real, points in reals.items():
        integrand = real_integrand(run, data["reals"][real]["pdgs"])
        if integrand is None:
            continue
        out = reference_weights(integrand, points)
        ratios = np.abs(out["real_weight"] + out["dipole_weights"].sum(1))
        ratios /= np.abs(out["real_weight"])
        for point, ratio in zip(points, ratios):
            ray = point["ray"]
            key = (real, ray["dipole"], ray["limit"], ray["random"][-1])
            rays.setdefault(key, []).append((ray["lam"], ratio))
    assert len(rays) > 10
    for key, values in rays.items():
        ratios = [r for _, r in sorted(values, reverse=True)]
        assert ratios[-1] < max(ratios[-2] / 3, 1e-6), (key, ratios)
        assert ratios[-1] < 1e-2, (key, ratios)


@needs_outputs
@pytest.mark.parametrize("name", ["t_bw", "t_bw_mb0"])
def test_decay_limits(real_stream, name):
    """The real stream of t > b w+ g, its dipole of the b with the top as the
    spectator, along rays into the limits (the random numbers of y, and of
    z_i for the soft limit of a massless b, times lambda): |R - D| / R falls
    by a factor 3 from lambda = 0.1 to 0.03 and 0.01, to below 1e-2. y alone
    is the soft limit of a massive b, whose range of z_i shrinks with y, and
    the collinear limit of a massless one. (z_i at the lower end of its range
    for a massive b is a gluon against the b, where the eikonal of the pair
    vanishes.)"""
    run = real_stream(name, 0.0)
    (integrand,) = [i for i in run.integrands if hasattr(i, "dipoles")]
    assert [d.entry["family"] for d in integrand.dipoles] == ["fd"]
    base = np.random.default_rng(5).uniform(
        0.2, 0.8, (16, integrand.channel_dimension(0))
    )
    rays = [False] if name == "t_bw" else [False, True]
    for both in rays:
        ratios = []
        for lam in (0.1, 0.03, 0.01):
            x = base.copy()
            x[:, -3] *= lam
            if both:
                x[:, -2] *= lam
            out = integrand.evaluate(0, x, None, None, None, None)
            assert (out["real_weight"] != 0).all()
            ratio = np.abs(out["real_weight"] + out["dipole_weights"].sum(1))
            ratios.append(ratio / np.abs(out["real_weight"]))
        assert (ratios[1] < ratios[0] / 3).all(), (both, ratios)
        assert (ratios[2] < ratios[1] / 3).all(), (both, ratios)
        assert (ratios[2] < 1e-2).all(), (both, ratios)


@needs_outputs
@pytest.mark.parametrize("name", ["t_bwg", "t_bwg_mb0"])
def test_gluon_decay_limits(real_stream, name):
    """The real streams of t > b w+ g g and t > b w+ q q~ in the channels of
    the dipoles of the gluon of the Born with the top as the spectator (fd,
    g -> g g and g -> q q~), along rays into the limits: the collinear one
    (the random number of y times lambda) for both, and the soft one of the
    emitted gluon (those of y and z_i) for g -> g g. |R - D| / R, with the
    sum of all dipoles, falls about linearly in lambda, by more than 30 in
    the median from lambda = 0.1 to 1e-3, to below 1e-2 (single points pass
    through zero on the way). Of the events of a massless b only those whose
    jets pass the cuts count."""
    run = real_stream(name, 0.0)
    rng = np.random.default_rng(5)
    kernels = set()
    for integrand in run.integrands:
        if not hasattr(integrand, "dipoles"):
            continue
        for channel, (m, _) in enumerate(integrand.channels):
            entry = None if m is None else integrand.dipoles[m].entry
            if entry is None or entry["family"] != "fd" or entry["kernel"] == "qg":
                continue
            kernels.add(entry["kernel"])
            base = rng.uniform(0.2, 0.8, (16, integrand.channel_dimension(channel)))
            for both in [False, True] if entry["kernel"] == "gg" else [False]:
                ratios, passes = [], np.ones(len(base), dtype=bool)
                for lam in (0.1, 1e-3):
                    x = base.copy()
                    x[:, -3] *= lam
                    if both:
                        x[:, -2] *= lam
                    out = integrand.evaluate(channel, x, None, None, None, None)
                    real = out["real_weight"]
                    passes &= real != 0
                    ratio = np.abs(real + out["dipole_weights"].sum(1))
                    ratios.append(ratio / np.where(real != 0, np.abs(real), 1.0))
                # the events whose jets pass the cuts (a massless b is a jet)
                assert passes.sum() >= 8
                ratios = [r[passes] for r in ratios]
                assert np.median(ratios[1]) < np.median(ratios[0]) / 30, ratios
                assert (ratios[1] < 1e-2).all(), (both, ratios)
    assert kernels == {"gg", "gq"}


@needs_outputs
def test_technical_cut(real_stream):
    """The technical cut is the region of each channel, both variables of
    its dipole at or above it (the cutoff of its CSMapping), those of all
    dipoles for a channel of a diagram. An event outside it has neither the
    real emission nor the dipoles in that channel, the soft gluons of 1e-6
    GeV of the reference, where the real of the Fortran is off, are outside
    every channel and the events away from the limits inside all. The events
    of the mapping of a channel of a dipole are in its region, also at random
    numbers of the emission piled towards zero, and the densities of the
    channels drop only the few of them that lie on the cutoff, where the
    inverse of the mapping finds the variables below it by rounding."""
    data = dipole_reference("pp_ttx")
    run = real_stream("pp_ttx", 1e-6)
    points = [p for p in data["points"] if p["real"] == 0]
    integrand = real_integrand(run, data["reals"][0]["pdgs"])
    momenta = np.array([p["momenta"] for p in points])
    x1 = np.array([p["x1"] for p in points])
    x2 = np.array([p["x2"] for p in points])
    soft = np.array(
        [p["ray"]["limit"] == "soft" and p["ray"]["lam"] == 1e-4 for p in points]
    )
    none = np.array([p["ray"]["limit"] == "none" for p in points])
    variables = {
        m: np.minimum(*dipole_variables(momenta, dipole.entry))
        for m, dipole in enumerate(integrand.dipoles)
    }
    rng = np.random.default_rng(11)
    kinds = set()
    for index, (m, _) in enumerate(integrand.channels):
        kinds.add(m is None)
        dipoles = list(variables) if m is None else [m]
        smallest = np.min([variables[d] for d in dipoles], axis=0)
        covered = integrand.covered(index, momenta)
        np.testing.assert_array_equal(covered, smallest >= 1e-6)
        assert not covered[soft].any() and covered[none].all()
        out = integrand.weights(index, momenta, x1, x2, np.ones(len(points)))
        assert (out["real_weight"][~covered] == 0).all()
        assert (out["dipole_weights"][~covered] == 0).all()
        assert (out["real_weight"][none] != 0).all()
        if m is None:
            continue
        x = rng.random((2000, integrand.channel_dimension(index)))
        x[:, -3:-1] **= 4
        mapped = [
            np.array(np.from_dlpack(t)) for t in integrand.forward[index].call([x])
        ]
        momenta_mapped, x1_mapped, x2_mapped, det = mapped
        inside = det > 0
        assert inside.mean() > 0.9
        entry = integrand.dipoles[m].entry
        smallest = np.minimum(*dipole_variables(momenta_mapped, entry))
        # products in the lab frame, with the digits of p_i.p_a for i close to
        # the beam (test_cs_mapping checks the cutoff to 1e-9 with products
        # from the mass shells)
        assert (smallest[inside] >= 1e-6 * (1 - 1e-6)).all()
        out = integrand.evaluate(index, x, None, None, None, None)
        assert (out["real_weight"][inside] != 0).mean() > 0.99, index
    assert kinds == {False, True}


@needs_outputs
@pytest.mark.parametrize("name", ["pp_ttx", "pp_epem_qed"])
def test_convolution_luminosities(real_stream, name):
    """The luminosity of the Born is the sum over its flavors of the
    densities of PartonDensity at x_i, and those of the K and P operators of
    each beam (NLOLuminosity with every group at once) the sums of the
    density of the same parton and of the partons that split into it (QCD:
    the gluon for a quark, the quarks for a gluon, QED: the photon for a
    quark, the quarks with Q_q^2 for a photon) at x_i / z over z, zero for
    x_i / z above one, times the density of the Born parton of the other
    beam."""
    from madspace.nlo.cs import charge

    run = real_stream(name, 1e-6)
    n_f, _ = light_flavors(run.output)
    quarks = [q for k in range(1, int(n_f) + 1) for q in (k, -k)]
    pids = [p for p in run.couplings.pdf.pids if p in (21, 22, *quarks)]
    density = Runtime(madspace().PartonDensity(run.couplings.pdf, pids), run.context)
    count = 500
    zero = np.zeros(count)

    def densities(x, q):
        values = density(x, q)["pdf"] / x[:, None]
        return {p: values[:, k] for k, p in enumerate(pids)}

    def close(ours, theirs):
        scale = np.abs(theirs).max()
        np.testing.assert_allclose(ours, theirs, rtol=1e-13, atol=1e-14 * scale)

    rng = np.random.default_rng(3)
    for born in run.subprocesses.values():
        assert born.groups
        x = 10 ** rng.uniform(-4, -1e-3, (2, count))
        mu = 10 ** rng.uniform(0.5, 3.5, (2, count))
        # z between x_i and one, some just below x_i
        z = x.T + (1 - x.T) * rng.uniform(0, 1, (count, 2))
        z = np.where(rng.random((count, 2)) < 0.05, x.T * (1 - 1e-3), z)
        ours, convolved = born.luminosities(*x, *mu, z)
        at = [densities(x[leg], mu[leg]) for leg in range(2)]
        close(
            ours,
            sum(at[0].get(a, zero) * at[1].get(b, zero) for a, b, *_ in born.flavors),
        )
        assert set(convolved) == set(born.groups)
        for leg in range(2):
            inside = x[leg] / z[:, leg] <= 1
            assert inside.any() and not inside.all()
            shifted = densities(np.where(inside, x[leg] / z[:, leg], 0.5), mu[leg])
            shifted = {
                p: np.where(inside, value / z[:, leg], 0.0)
                for p, value in shifted.items()
            }
            for group in born.groups:
                mother = 21 if group == "QCD" else 22
                same = splitting = zero
                for flavor in born.flavors:
                    parton, partner = flavor[leg], flavor[1 - leg]
                    other = at[1 - leg].get(partner, zero)
                    same = same + shifted.get(parton, zero) * other
                    if parton != mother:
                        split = shifted.get(mother, zero)
                    else:
                        split = sum(
                            (1.0 if group == "QCD" else charge(q) ** 2) * shifted[q]
                            for q in quarks
                        )
                    splitting = splitting + split * other
                close(convolved[group][:, leg, 0], same)
                close(convolved[group][:, leg, 1], splitting)
