"""The events of MC@NLO on the masses of the shower (MCatNLOMassShell, the
kernel mcatnlo_mass_shell, mcatnlo_shower_masses and read_mc_masses of
madspace.nlo.mcatnlo, mass_shell of madgraph/mg7/nlo/mcatnlo.py) against
put_on_MC_mshell of MadFKS (test_data/mcatnlo_mass_shell, from
make_mcatnlo_mass_reference.py):

- the masses of the generation and of the event file of the dumped events of
  MadFKS from their flavors;
- the kernel on the events MadFKS regenerated with the masses of the
  generation against the momenta and masses MadFKS writes, put_on_MC_mshell_
  Hevout, put_on_MC_mshell_Hevin and getxmss_madfks, with the fallback to
  the event of MadGraph;
- its momentum conservation for events with a large boost;
- the mass shell of a channel with the masses of MadGraph gives the events of
  MadGraph back, so that its mappings are those of the kinematics at the same
  random numbers;
- the LHE file of a run with events: every particle on its mass, the masses
  of the shower in the mass column, momentum conservation.
"""

import glob
import math
import os

import numpy as np
import pytest
from fks_testing import FKS_OUTPUTS, fks_output, virtual_coefficients

import madspace as ms

OUTPUT_DIR = os.path.dirname(os.path.realpath(__file__))
DATA = sorted(
    glob.glob(os.path.join(OUTPUT_DIR, "test_data", "mcatnlo_mass_shell", "*.json"))
)
IDS = [os.path.basename(path)[:-5] for path in DATA]
needs_outputs = pytest.mark.skipif(
    not FKS_OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no aMC@NLO outputs"
)
# the momenta after the kernel against those of MadFKS, relative to the
# energy of the collision (boosts and square roots of both)
MOMENTUM_RTOL = 1e-9


def reference(path):
    import json

    with open(path) as f:
        return json.load(f)


def float_type(*shape):
    return ms.Type(ms.DataType.float64, ms.batch_size, list(shape))


def int_type(*shape):
    return ms.Type(ms.DataType.int32, ms.batch_size, list(shape))


def table(values, dtype):
    """A constant of nested lists, first index fastest as the tables of the
    generators."""
    array = np.asarray(values, dtype=dtype)
    return ms.Value(array.flatten(order="F").tolist(), list(array.shape))


@pytest.fixture(scope="module")
def context():
    return ms.Context(device=ms.cpu_device())


def boost(p, y):
    """boostwdir2 of MadFKS along z with y = ybst_til_tolab, from the c.m.
    frame to the lab."""
    p = np.array(p, dtype=float)
    out = p.copy()
    out[..., 0] = p[..., 0] * np.cosh(y) - p[..., 3] * np.sinh(y)
    out[..., 3] = p[..., 3] * np.cosh(y) - p[..., 0] * np.sinh(y)
    return out


def masses_of(data, pdgs):
    param = {int(k): float(v) for k, v in data["param_masses"].items()}
    return [param.get(abs(int(p)), 0.0) for p in pdgs]


def born_of(event, values):
    """An S event in real indexing in the order of the Born: without the
    slot of i, a zero slot last."""
    i = event["i_fks"] - 1
    values = list(values)
    zero = [0.0] * len(values[0]) if isinstance(values[0], list) else 0
    return values[:i] + values[i + 1 :] + [zero]


def s_mother(event):
    """The PDG code of the mother at the place of j in the Born of an S event,
    as add_write_info.f derives the n-body from the (n+1)-body."""
    pdgs, i, j = event["pdgs"], event["i_fks"] - 1, event["j_fks"] - 1
    if pdgs[i] == -pdgs[j] and j >= 2 or pdgs[i] == pdgs[j] and j < 2:
        return 21
    if abs(pdgs[i]) == 21:
        return pdgs[j]
    return -pdgs[i]


@pytest.mark.parametrize("path", DATA, ids=IDS)
def test_shower_masses(path):
    """The masses of the generation (emass) and those the event file takes
    (xmcmass of put_on_MC_mshell) of every dumped event from its flavors and
    the masses of the shower, for the S events at the places of the Born."""
    from madspace.nlo.mcatnlo import mcatnlo_shower_masses

    data = reference(path)
    mc = {int(k): v for k, v in data["mc_masses"].items()}
    for event in data["events"]:
        pdgs = event["pdgs"]
        if event["H"]:
            generation, written = mcatnlo_shower_masses(
                pdgs,
                masses_of(data, pdgs),
                mc,
                2,
                event["i_fks"] - 1,
                event["j_fks"] - 1,
            )
            emass, xmcmass = event["emass"], event["xmcmass_in"]
        else:
            born = born_of(event, pdgs)[:-1]
            born[event["j_fks"] - 1] = s_mother(event)
            generation, written = mcatnlo_shower_masses(
                born, masses_of(data, born), mc, 2
            )
            emass = born_of(event, event["emass"])[:-1]
            xmcmass = born_of(event, event["xmcmass_in"])[:-1]
        np.testing.assert_allclose(generation, emass, rtol=1e-14, atol=0)
        np.testing.assert_allclose(written, xmcmass, rtol=1e-14, atol=0)


@needs_outputs
@pytest.mark.parametrize("path", DATA, ids=IDS)
def test_read_mc_masses(path):
    """The masses of the shower of MCmasses_<shower>.inc of the output."""
    from madspace.nlo.mcatnlo import read_mc_masses

    data = reference(path)
    out = fks_output(data["output"])
    masses = read_mc_masses(
        os.path.join(out, "SubProcesses", f"MCmasses_{data['shower'].upper()}.inc")
    )
    assert masses == {int(k): v for k, v in data["mc_masses"].items()}


def kernel_inputs(data, events):
    """The inputs of the kernel for the events that MadFKS regenerated, one
    mass set per event, in the lab frame of the boost of MadFKS, and the
    momenta and masses MadFKS writes."""
    mc = {int(k): v for k, v in data["mc_masses"].items()}
    m = max(len(event["pdgs"]) for event in events)
    rows = dict(
        momenta=[],
        mg_momenta=[],
        ecm=[],
        kinds=[],
        fks_i=[],
        fks_j=[],
        emsum=[],
        mc_masses=[],
        mg_masses=[],
        expected=[],
        expected_masses=[],
        mfail=[],
    )
    for event in events:
        h = event["H"]
        y = event["ybst_til_tolab"]
        pdgs = event["pdgs"]
        i, j = event["i_fks"] - 1, event["j_fks"] - 1
        if h:
            p_in, p_out = event["p_in"], event["p_out"]
            mg = boost(event["pp"], y)
            masses_mg = masses_of(data, pdgs)
            xmcmass_in, xmcmass = event["xmcmass_in"], event["xmcmass"]
            kind = 1 if j >= 2 else 2
        else:
            p_in, p_out = born_of(event, event["p_in"]), born_of(event, event["p_out"])
            mg = np.concatenate([boost(event["p_born"], y), np.zeros((1, 4))])
            born = born_of(event, pdgs)[:-1]
            born[j] = s_mother(event)
            masses_mg = masses_of(data, born) + [0.0]
            xmcmass_in = born_of(event, event["xmcmass_in"])
            xmcmass = born_of(event, event["xmcmass"])
            kind = 0
        rows["momenta"].append(boost(p_in, y))
        rows["mg_momenta"].append(mg)
        rows["ecm"].append(event["ecm"])
        rows["kinds"].append(kind)
        rows["fks_i"].append(i)
        rows["fks_j"].append(j)
        rows["emsum"].append(event["emsum"])
        rows["mc_masses"].append(list(xmcmass_in))
        rows["mg_masses"].append(list(masses_mg))
        rows["mfail"].append(event["mfail"])
        if event["mfail"] == 0:
            rows["expected"].append(boost(p_out, y))
            rows["expected_masses"].append(list(xmcmass))
        else:
            rows["expected"].append(mg)
            rows["expected_masses"].append(list(masses_mg))
    assert all(len(row) == m for row in rows["mc_masses"])
    return {key: np.asarray(value) for key, value in rows.items()}, mc


def run_kernel(context, rows, beams):
    count, m = rows["mc_masses"].shape
    in_types = [
        float_type(m, 4),
        float_type(),
        float_type(m, 4),
        float_type(),
        int_type(),
    ]
    out_types = [float_type(m, 4), float_type(m), int_type()]
    fb = ms.FunctionBuilder(
        ms.NamedTypes([(f"in{k}", t) for k, t in enumerate(in_types)]),
        ms.NamedTypes([(f"out{k}", t) for k, t in enumerate(out_types)]),
    )
    momenta, masses, status = fb.mcatnlo_mass_shell(
        fb.input(0),
        fb.input(1),
        fb.input(2),
        fb.input(3),
        fb.input(4),
        table(rows["kinds"], np.int32),
        table(rows["fks_i"], np.int32),
        table(rows["fks_j"], np.int32),
        table(rows["emsum"], np.float64),
        table(rows["mc_masses"], np.float64),
        table(rows["mg_masses"], np.float64),
        table(beams, np.float64),
    )
    for k, value in enumerate((momenta, masses, status)):
        fb.output(k, value)
    runtime = ms.FunctionRuntime(fb.function(), context)
    out = runtime(
        rows["momenta"],
        np.ones(count),
        rows["mg_momenta"],
        rows["ecm"],
        np.arange(count, dtype=np.int32),
    )
    return [np.asarray(x) for x in out]


@pytest.mark.parametrize("path", DATA, ids=IDS)
def test_kernel(path, context):
    """The kernel on the events that MadFKS regenerated with the masses of
    the generation (put_on_MC_mshell_Hevout, put_on_MC_mshell_Hevin and
    put_on_MC_mshell_in) against the momenta and masses MadFKS writes, in the
    lab frame, and the event of MadGraph where MadFKS fails."""
    data = reference(path)
    events = [event for event in data["events"] if event["p_in"]]
    assert events
    rows, _ = kernel_inputs(data, events)
    momenta, masses, status = run_kernel(context, rows, data["ebeam"])
    energy = sum(data["ebeam"])
    np.testing.assert_array_equal(status == 1, rows["mfail"] == 1)
    np.testing.assert_allclose(
        momenta, rows["expected"], rtol=0, atol=MOMENTUM_RTOL * energy
    )
    # an incoming mass that getxmss_madfks lowers comes from a difference of
    # cosh of the rapidity, rounded at 1e-8
    np.testing.assert_allclose(masses, rows["expected_masses"], rtol=1e-7, atol=0)
    # on the shells of the masses the event file takes, to the rounding of
    # the squares
    square = momenta[..., 0] ** 2 - (momenta[..., 1:] ** 2).sum(-1)
    present = momenta[..., 0] > 0
    np.testing.assert_allclose(
        square[present], masses[present] ** 2, rtol=0, atol=1e-12 * energy**2
    )
    kinds = set(rows["kinds"].tolist())
    assert 0 in kinds and (1 in kinds or 2 in kinds)


def test_kernel_fallback(context):
    """A failed generation or an energy below the masses gives the event of
    MadGraph with its masses."""
    path = os.path.join(
        OUTPUT_DIR, "test_data", "mcatnlo_mass_shell", "pp_epem_pythia8.json"
    )
    data = reference(path)
    events = [event for event in data["events"] if event["p_in"]][:4]
    rows, _ = kernel_inputs(data, events)
    rows["ecm"] = np.array([0.0, rows["ecm"][1], 0.0, rows["ecm"][3]])
    count = len(events)
    momenta, masses, status = run_kernel(context, rows, data["ebeam"])
    np.testing.assert_array_equal(status[[0, 2]], [1, 1])
    np.testing.assert_array_equal(momenta[[0, 2]], rows["mg_momenta"][[0, 2]])
    np.testing.assert_array_equal(masses[[0, 2]], rows["mg_masses"][[0, 2]])
    assert count == 4


SETUPS = ["epem_jj_pythia8", "epem_jjj_pythia8", "pp_epem_pythia8", "pp_ttx_pythia8"]


def light_cone_boost(p, y):
    """boost() without the loss of precision of cosh and sinh."""
    out = np.array(p, dtype=float)
    plus = (out[..., 0] + out[..., 3]) * np.exp(-y)
    minus = (out[..., 0] - out[..., 3]) * np.exp(y)
    out[..., 0], out[..., 3] = (plus + minus) / 2, (plus - minus) / 2
    return out


@pytest.mark.parametrize("ratio", [1.0, 1e4, 1e6])
@pytest.mark.parametrize("kind", [0, 1, 2])
def test_momentum_conservation(kind, ratio, context):
    """The events on the masses of the shower conserve momentum to the rounding
    of their energy, for x1 / x2 up to 1e6: an S event of two massless
    particles, and the same with a third one that is i_fks of an emitter in the
    final or the initial state."""
    rng = np.random.default_rng(11)
    count, beam = 200, 6500.0
    shat = 0.3 * 4 * beam**2 / ratio
    half = math.sqrt(shat) / 2
    y = -0.5 * math.log(ratio)
    rotations = np.linalg.qr(rng.normal(size=(count, 3, 3)))[0]
    if kind == 0:
        vectors = np.array([[1.0, 0, 0], [-1, 0, 0], [0, 0, 0]])
    else:
        # fractions 0.9, 0.8 and 0.3 of half the energy
        cosine = (0.3**2 - 0.9**2 - 0.8**2) / (2 * 0.9 * 0.8)
        sine = math.sqrt(1 - cosine**2)
        vectors = np.array([[0.9, 0, 0], [0.8 * cosine, 0.8 * sine, 0], [0, 0, 0]])
        vectors[2] = -vectors.sum(0)
    vectors = half * vectors @ rotations
    momenta = np.zeros((count, 5, 4))
    momenta[:, 0], momenta[:, 1] = [half, 0, 0, half], [half, 0, 0, -half]
    momenta[:, 2:, 1:] = vectors
    momenta[:, 2:, 0] = np.linalg.norm(vectors, axis=-1)
    momenta = light_cone_boost(momenta, y)
    quark = 0.33
    masses = [quark, quark, 0.0, quark if kind == 1 else 0.0, quark if kind else 0.0]
    rows = dict(
        momenta=momenta,
        mg_momenta=momenta,
        ecm=np.full(count, 2 * half),
        kinds=np.full(count, kind),
        fks_i=np.full(count, 4),
        fks_j=np.full(count, [0, 3, 0][kind]),
        emsum=np.zeros(count),
        mc_masses=np.tile(masses, (count, 1)),
        mg_masses=np.zeros((count, 5)),
    )
    out, _, status = run_kernel(context, rows, [beam, beam])
    # some fail for the pair masses at a small energy
    written = status == 0
    assert written.mean() > 0.4
    missing = out[:, :2].sum(1) - out[:, 2:].sum(1)
    energy = out[:, :2, 0].sum(1)
    assert np.abs(missing[written]).max() < 1e-14 * energy.max()


def mcatnlo_setup(name):
    from madgraph.mg7.nlo.mcatnlo import MCatNLORun

    data = reference(
        os.path.join(OUTPUT_DIR, "test_data", "mcatnlo_cross_section", f"{name}.json")
    )
    run = MCatNLORun(
        fks_output(data["output"]),
        run_card=data["run_card"],
        param_card=data["param_card"],
        run_path=os.path.join("/tmp", "madspace_mcatnlo_mass_shell", name),
        seed=4711,
    )
    run.setup()
    return run


@needs_outputs
@pytest.mark.parametrize("name", SETUPS)
def test_mg_masses_give_the_events(name, context):
    """The mass shell of every channel with the masses of MadGraph puts the
    events of MadGraph back where they are: its mappings are those of the
    kinematics at the same random numbers."""
    run = mcatnlo_setup(name)
    try:
        for integrand in run.integrands:
            for channel in range(integrand.channel_count):
                channel_integrand = integrand.channel_integrand(channel, run.context)
                prefix = f"mass.{integrand.name}.{channel}"
                plain = ms.MCatNLOIntegrand(
                    channel_integrand, None, prefix, events=True
                )
                plain.initialize_globals(run.context)
                shell = ms.MCatNLOIntegrand(
                    channel_integrand,
                    None,
                    prefix,
                    events=True,
                    mass_shell=integrand.mass_shell(channel, mc_masses={}),
                )
                points = 400
                values = ms.FunctionRuntime(shell.function(), run.context)(
                    np.array([points], dtype=np.int64)
                )
                out = dict(
                    zip(shell.return_types().keys(), [np.asarray(v) for v in values])
                )
                # the same points through the channel integrand
                expected = ms.FunctionRuntime(
                    channel_integrand.function(), run.context
                )(
                    out["random"],
                    out["flow_random"],
                    out["scale_random"],
                    out["event_random"],
                    out["pick_random"],
                    np.ones(points),
                    virtual_coefficients(channel_integrand, points),
                    np.ones(points),
                )
                expected = dict(
                    zip(
                        channel_integrand.return_types().keys(),
                        [np.asarray(v) for v in expected],
                    )
                )
                picked = out["weight"] != 0
                assert picked.sum() > points // 4
                energy = 2 * max(run.integrands[0].beam_energies)
                np.testing.assert_allclose(
                    out["momenta"][picked],
                    expected["event_momenta"][picked],
                    rtol=0,
                    atol=1e-9 * energy,
                )
                assert np.all(out["mass_status"][picked] == 0)
                assert plain.return_types().keys() != shell.return_types().keys()
    finally:
        run.close()
