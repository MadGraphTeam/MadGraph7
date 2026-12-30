"""The events of MC@NLO (MCatNLOIntegrand with events, MCatNLORun of
madgraph/mg7/nlo/mcatnlo.py with events).

The event of a point is one of its S and H events, picked with the
probability of its absolute value as pick_unweight_contr of MadFKS, with
the sign of the picked one (the event outputs of MCatNLOChannelIntegrand).
The runs integrate an output of the MC@NLO cross-section references
(test_data/mcatnlo_cross_section, MADSPACE_FKS_OUTPUTS) with few points and
write unweighted events to the LHE file of the run: S events with the
particles of the Born and H events with those of a real process, each with
the ABS cross section and the sign of its weight, so that they average to
the cross section of the run, momentum, charge and color conservation, the
colors and shower scales of the events, and for MC@NLO-Delta (mcatnlo_delta
of the run card) the starting scales of the dipoles of the events, which
Pythia8 reads. Against the events of MG5aMC (test_data/mcatnlo_events, from
make_mcatnlo_event_reference.py, also of MC@NLO-Delta) the runs give the
same cross sections and the same histograms of mcatnlo_events_testing.py, of
the events and after a shower of Pythia8, within the statistical errors of
both (the chi^2 of each histogram). Some of the runs take the flows of a
MadNIS training (test_mcatnlo_madnis.py) for the integration and the
events.
"""

import functools
import glob
import json
import math
import os
import re
import tempfile

import numpy as np
import pytest
from fks_testing import FKS_OUTPUTS, fks_output, virtual_coefficients
from mcatnlo_testing import FILES, OUTPUTS, process_name

import madspace as ms

OUTPUT_DIR = os.path.dirname(os.path.realpath(__file__))
needs_outputs = pytest.mark.skipif(
    not FKS_OUTPUTS, reason="MADSPACE_FKS_OUTPUTS names no aMC@NLO outputs"
)
EVENTS = int(os.environ.get("MADSPACE_MCATNLO_EVENTS", "4000"))
# electric charges by the PDG code, three times their value
CHARGES = {1: -1, 2: 2, 3: -1, 4: 2, 5: -1, 6: 2, 11: -3, 13: -3, 15: -3, 24: 3}


@pytest.fixture(scope="module")
def context():
    return ms.Context(device=ms.cpu_device())


@functools.cache
def reference(path):
    with open(path) as f:
        return json.load(f)


def picks(integrand, context, point, count=4000):
    """The outputs of the channel integrand of the subprocess at one point,
    the random numbers of the configurations of a point of the reference,
    for count values of pick_random across [0, 1)."""
    from test_mcatnlo_integrand import configuration_events

    ichan = point["iconfig"] - 1
    found = configuration_events(integrand.mappings[ichan], point)
    r = found[sorted(found)[0]][3]
    generator = integrand.channel_integrand(ichan, context)
    runtime = ms.FunctionRuntime(generator.function(), context)
    pick = (np.arange(count) + 0.5) / count
    out = runtime(
        np.tile(r, (count, 1)),
        np.full(count, 0.5),
        np.full(count, 0.5),
        np.full(count, 0.25),
        pick,
        np.ones(count),
        virtual_coefficients(generator, count),
        np.ones(count),
    )
    return pick, dict(zip(generator.return_types().keys(), map(np.asarray, out)))


@needs_outputs
@pytest.mark.parametrize("path", FILES, ids=lambda path: path.split("/")[-1][:-5])
def test_pick(path, context):
    """The events of a point: each S or H event picked as often as its
    absolute value over the sum of them, with its sign, its momenta, scales,
    colors and flavor."""
    from test_mcatnlo_integrand import subprocess_integrand

    data = reference(path)
    output = fks_output(OUTPUTS[process_name(path)])
    checked = dict(s=0, h=0)
    for channel in data["channels"]:
        points = [
            p
            for p in channel["points"]
            if not p["rejected"]
            and any(c["type"] in (1, 11) for c in p["contributions"])
        ]
        if not points:
            continue
        integrand = subprocess_integrand(data, channel, output, context)
        try:
            pick, out = picks(integrand, context, points[0])
        finally:
            integrand.close()
        # one point: the same weights in every row
        s, h = out["s_weights"][0], out["h_weights"][0]
        weights = np.concatenate([s, h.reshape(-1)])
        total = np.abs(weights).sum()
        np.testing.assert_allclose(total, out["abs_weight"][0], rtol=1e-13)
        if total == 0:
            continue
        k, r = h.shape
        index = np.where(
            out["event_type"] == 0,
            out["event_flavor"],
            len(s) + (out["event_type"] - 1) * r + out["event_flavor"],
        )
        counts = np.bincount(index, minlength=len(weights))
        # each event takes the picks in its interval of the cumulative sum
        expected = np.abs(weights) / total * len(pick)
        assert (np.abs(counts - expected) <= 1.0 + 1e-9).all(), (counts, expected)
        np.testing.assert_array_equal(out["event_sign"], np.sign(weights[index]))
        n = out["born_momenta"].shape[1]
        flow = out["color_flow"][0]
        for row in range(len(pick)):
            kind = out["event_type"][row]
            momenta = out["event_momenta"][row]
            if kind == 0:
                np.testing.assert_array_equal(momenta[:n], out["born_momenta"][row])
                np.testing.assert_array_equal(momenta[n:], 0.0)
                assert out["event_x1"][row] == out["born_x1"][row]
                assert out["event_shower_scale"][row] == out["scale_hard"][row]
                assert out["event_color"][row] == flow
                checked["s"] += 1
            else:
                c = kind - 1
                np.testing.assert_array_equal(momenta, out["momenta"][row, c])
                assert out["event_x2"][row] == out["x2"][row, c]
                assert out["event_shower_scale"][row] == out["h_scales"][row, c]
                assert out["event_color"][row] == 2 * flow + out["h_sides"][row, c]
                checked["h"] += 1
    assert checked["s"] > 0 and checked["h"] > 0


def read_lhe(path):
    """The header, the <init> block and the events of an LHE file: per event
    its header line (NUP, IDPRUP, XWGTUP, SCALUP, AQEDUP, AQCDUP), its
    particles (id, status, mothers, colors, px, py, pz, E, m), the line
    after them and the attributes of its <scales>."""
    header, init, events = [], None, []
    with open(path) as f:
        lines = iter(f)
        for line in lines:
            line = line.strip()
            if init is None and not line.startswith("<init>"):
                header.append(line)
            if line.startswith("<init>"):
                beams = next(lines).split()
                processes = [next(lines).split() for _ in range(int(beams[-1]))]
                init = (beams, processes)
            elif line.startswith("<event"):
                head = next(lines).split()
                count = int(head[0])
                particles = [next(lines).split() for _ in range(count)]
                comment = next(lines).strip()
                scales = {}
                for rest in lines:
                    rest = rest.strip()
                    if rest.startswith("<scales"):
                        scales = dict(re.findall(r"(\w+)=['\"]([^'\"]*)['\"]", rest))
                    if rest.startswith("</event>"):
                        break
                events.append(
                    dict(
                        head=[float(v) for v in head],
                        particles=[
                            [int(v) for v in p[:6]] + [float(v) for v in p[6:11]]
                            for p in particles
                        ],
                        comment=comment,
                        scales=scales,
                    )
                )
    return header, init, events


@functools.cache
def event_run(name, delta=False, madnis_batches=0):
    """A run with EVENTS events on the output and the cards of a cross-section
    reference, of MC@NLO-Delta with delta, with the flows of a MadNIS
    training of madnis_batches batches."""
    from madgraph.mg7.nlo.mcatnlo import MCatNLORun

    data = reference(
        os.path.join(OUTPUT_DIR, "test_data", "mcatnlo_cross_section", f"{name}.json")
    )
    run_card = dict(data["run_card"])
    if delta:
        run_card["mcatnlo_delta"] = "True"
    run = MCatNLORun(
        fks_output(data["output"]),
        run_card=run_card,
        param_card=data["param_card"],
        fks_params=data["fks_params"],
        run_path=os.path.join(
            tempfile.gettempdir(),
            "madspace_mcatnlo_events",
            name + ("_delta" if delta else "") + ("_madnis" if madnis_batches else ""),
        ),
        seed=4711,
        accuracy=0.0,
        grid_points=1000,
        grid_iterations=3,
        points=2000,
        max_iterations=3,
        madnis_batches=madnis_batches,
        events=EVENTS,
    )
    return run, run.run(), data


@needs_outputs
@pytest.mark.parametrize(
    "name, madnis_batches",
    [("epem_jj_pythia8", 0), ("pp_epem_herwig7", 0), ("pp_epem_herwig7", 100)],
)
def test_events(name, madnis_batches):
    """The LHE file of a run with events, also with the flows of a MadNIS
    training: its count, AQEDUP, the weights of plus or minus the ABS cross
    section of the events (more for the overweights of the unweighting) whose
    mean is their cross section, which is that of the integration, the S and
    H events with the particles of the Born and of a real process, momentum,
    charge and color conservation, the shower scales and the masses of the
    shower."""
    run, result, data = event_run(name, madnis_batches=madnis_batches)
    assert (run.flows is not None) == bool(madnis_batches)
    events = result["events"]
    header, init, records = read_lhe(events["path"])
    # the matching contract of the shower interface of MG5aMC
    contract = header[header.index("<MCatNLOMatching>") + 1 :]
    contract = dict(
        line.split(" = ")
        for line in contract[: contract.index("</MCatNLOMatching>")]
        if " = " in line
    )
    assert contract["parton_shower"] == data["shower"].upper()
    assert contract["mcatnlo_delta"] == "F"
    beams, processes = init
    assert int(beams[8]) == -4
    xsec, xerr, xmax = (float(v) for v in processes[0][:3])
    assert xmax == pytest.approx(events["abs"]["sigma"], rel=1e-9)
    assert xsec == pytest.approx(events["sigma"], rel=1e-9)
    assert len(records) == EVENTS
    # AQEDUP the alpha of the model, 1 / aEWM1 of the param card (the
    # 0.75467711E-02 of the events of MG5aMC)
    aqedup = np.array([r["head"][4] for r in records])
    np.testing.assert_allclose(aqedup, run.integrands[0].alpha, rtol=1e-7)
    np.testing.assert_allclose(
        aqedup, 1 / float(data["param_card"]["sminputs"]["1"]), rtol=1e-7
    )
    weights = np.array([r["head"][2] for r in records])
    # the events carry the ABS cross section on average, most of them
    # exactly, the overweights of the unweighting more
    np.testing.assert_allclose(np.abs(weights).mean(), xmax, rtol=1e-9)
    common = np.median(np.abs(weights))
    assert (np.abs(weights) >= common * (1 - 1e-9)).all()
    assert np.mean(np.isclose(np.abs(weights), common, rtol=1e-9)) > 0.95
    # the mean of the events against the cross section of the integration
    mean = weights.mean()
    spread = weights.std() / math.sqrt(len(weights))
    combined = math.hypot(spread, result["error"])
    assert abs(mean - result["sigma"]) < 4 * combined, (mean, result["sigma"])
    assert (weights < 0).any() == (result["abs"]["sigma"] > result["sigma"] * 1.001)
    energy = float(beams[2]) + float(beams[3])
    born = len(run.integrands[0].born_pdgs)
    counts = {born: 0, born + 1: 0}
    # the masses of the shower: those of MCmasses_<shower>.inc for the
    # partons and leptons massless in MadGraph, the others those of MadGraph
    mc_masses = run.integrands[0].mc_masses
    param_masses = {int(k): float(v) for k, v in data["param_card"]["mass"].items()}

    def shower_mass(pdg):
        code = abs(pdg)
        mass = param_masses.get(code, 0.0)
        if mass == 0.0 and (code == 21 or 1 <= code <= 5 or 11 <= code <= 16):
            return mc_masses.get(code, 0.0)
        return mass

    on_shower = 0
    for record in records:
        particles = record["particles"]
        counts[len(particles)] += 1
        # #aMCatNLO: 1 for an S event, 2 for an H event
        kind = record["comment"].split()
        assert kind[0] == "#aMCatNLO"
        assert int(kind[1]) == len(particles) - born + 1
        momenta = np.array([p[6:10] for p in particles])
        status = np.array([p[1] for p in particles])
        total = momenta[status == 1].sum(axis=0) - momenta[status == -1].sum(axis=0)
        np.testing.assert_allclose(total, 0.0, atol=1e-8 * energy)
        # the first incoming particle along +z
        assert momenta[0, 2] > 0
        charge = sum(
            CHARGES.get(abs(p[0]), 0) * (1 if p[0] > 0 else -1) * p[1]
            for p in particles
        )
        assert charge == 0, particles
        # every color line closes: an outgoing color takes an outgoing
        # anticolor or an incoming color
        lines = {}
        for p in particles:
            color, anticolor = p[4], p[5]
            incoming = p[1] == -1
            if color:
                lines.setdefault(color, []).append("a" if incoming else "c")
            if anticolor:
                lines.setdefault(anticolor, []).append("c" if incoming else "a")
        assert all(sorted(v) == ["a", "c"] for v in lines.values()), particles
        scale = record["head"][3]
        assert 3.0 <= scale <= energy
        # on the masses of the shower (put_on_MC_mshell), to the precision of
        # the file, the outgoing ones those of the shower where the event is
        # on them (the incoming ones getxmss_madfks can lower)
        written = np.array([p[10] for p in particles])
        square = momenta[:, 3] ** 2 - (momenta[:, :3] ** 2).sum(-1)
        assert np.all(
            np.abs(square - written**2) <= 1e-8 * momenta[:, 3] ** 2 + 1e-12
        ), (square, written)
        expected = [shower_mass(p[0]) for p in particles]
        if np.allclose(written[status == 1], np.array(expected)[status == 1]):
            on_shower += 1
        assert np.all(written[status == -1] <= np.array(expected)[status == -1])
    assert counts[born] > 0 and counts[born + 1] > 0
    assert on_shower >= 0.95 * len(records), on_shower


@needs_outputs
def test_max_overweight(tmp_path):
    """The part max_overweight of the cross section in points above the maximum
    weights: with 0 all events have the same weight, with more some have a
    larger one, up to about that part of their sum, and fewer points are needed
    for them. The events are on the grids of the integration, which the event
    step leaves as they are."""
    from madgraph.mg7.nlo.mcatnlo import MCatNLORun

    data = reference(
        os.path.join(
            OUTPUT_DIR, "test_data", "mcatnlo_cross_section", "epem_jj_pythia8.json"
        )
    )

    class Run(MCatNLORun):
        def grids(self):
            return [
                self.context.get_global(f"nlo{k}.vegas_grid").torch().numpy().copy()
                for k in range(len(self.channels))
            ]

        def calls(self):
            return sum(
                i.matrix_element_calls()["born"]["evaluations"] for i in self.integrands
            )

        def generate_events(self):
            grids, calls = self.grids(), self.calls()
            events = super().generate_events()
            for before, after in zip(grids, self.grids()):
                np.testing.assert_array_equal(before, after)
            self.event_calls = self.calls() - calls
            return events

    weights, calls = {}, {}
    for part in (0.0, 0.1):
        run = Run(
            fks_output(data["output"]),
            run_card=data["run_card"],
            param_card=data["param_card"],
            fks_params=data["fks_params"],
            run_path=str(tmp_path / f"{part}"),
            seed=4711,
            accuracy=0.0,
            grid_points=1000,
            grid_iterations=3,
            points=2000,
            max_iterations=3,
            events=EVENTS,
            max_overweight=part,
        )
        events = run.run()["events"]
        records = read_lhe(events["path"])[2]
        weights[part] = np.abs([r["head"][2] for r in records])
        calls[part] = run.event_calls
        assert len(records) == EVENTS
        np.testing.assert_allclose(
            weights[part].mean(), events["abs"]["sigma"], rtol=1e-9
        )
    np.testing.assert_allclose(weights[0.0], weights[0.0][0], rtol=1e-9)
    above = weights[0.1] > weights[0.1].min() * (1 + 1e-9)
    assert 0 < weights[0.1][above].sum() / weights[0.1].sum() < 0.15
    assert calls[0.1] < 0.7 * calls[0.0]


@needs_outputs
def test_pythia8():
    """Pythia8 showers the events with the settings of the shower interface
    of MG5aMC for MC@NLO (pythia8_settings of madgraph.various.mcatnlo_shower,
    without hadronization and the underlying event): every event, with its
    weight, and the colored partons of the Born from the contract."""
    pythia8 = pytest.importorskip("pythia8mc")
    run, result, data = event_run("epem_jj_pythia8")
    header, init, records = read_lhe(result["events"]["path"])
    contract = header[header.index("<MCatNLOMatching>") + 1 :]
    born = next(
        int(line.split(" = ")[1])
        for line in contract
        if line.startswith("born_coloured_partons")
    )
    pythia = pythia8.Pythia("", False)
    for setting in (
        "Beams:frameType = 4",
        f"Beams:LHEF = {result['events']['path']}",
        "PDF:lepton = off",
        "PartonLevel:MPI = off",
        "HadronLevel:all = off",
        "PartonShowers:model = 1",
        "TimeShower:pTmaxMatch = 1",
        "SpaceShower:pTmaxMatch = 1",
        "TimeShower:pTmaxFudge = 1.0",
        "SpaceShower:pTmaxFudge = 1.0",
        "TimeShower:globalRecoil = on",
        "TimeShower:nMaxGlobalRecoil = 1",
        "TimeShower:globalRecoilMode = 2",
        "TimeShower:nMaxGlobalBranch = 1",
        f"TimeShower:nPartonsInBorn = {born}",
        "TimeShower:limitPTmaxGlobal = on",
        "TimeShower:weightGluonToQuark = 1",
        "TimeShower:recoilDeadCone = on",
        "TimeShower:MEextended = off",
        "SpaceShower:MEcorrections = off",
        "Beams:setProductionScalesFromLHEF = off",
        "Next:numberCount = 0",
    ):
        assert pythia.readString(setting), setting
    assert pythia.init()
    count = min(len(records), 300)
    for record in records[:count]:
        assert pythia.next()
        info = pythia.infoPython()
        assert info.eventWeightLHEF == pytest.approx(record["head"][2], rel=1e-9)
        assert math.copysign(1.0, info.weight()) == math.copysign(
            1.0, record["head"][2]
        )


def color_pairs(particles):
    """The ordered pairs (i, j) from 1 of incoming or outgoing particles that
    share a color line, as MadFKS writes their scales."""
    pairs = set()
    for i, a in enumerate(particles):
        for j, b in enumerate(particles):
            if i == j or abs(a[1]) != 1 or abs(b[1]) != 1:
                continue
            if (a[4] and a[4] in (b[4], b[5])) or (a[5] and a[5] in (b[4], b[5])):
                pairs.add((i + 1, j + 1))
    return pairs


@needs_outputs
@pytest.mark.parametrize(
    "name, madnis_batches",
    [("epem_jj_pythia8", 0), ("pp_epem_pythia8", 0), ("pp_epem_pythia8", 100)],
)
def test_delta_events(name, madnis_batches):
    """The events of MC@NLO-Delta, also with the flows of a MadNIS training:
    the contract of MC@NLO-Delta, SCALUP the hard scale of the S events and
    -1 for the H events, and a starting scale for each ordered pair of
    particles that share a color line (scalup_i_j of <scales>), for an S
    event at most the hard scale and that for an incoming particle."""
    run, result, data = event_run(name, delta=True, madnis_batches=madnis_batches)
    assert result["mcatnlo_delta"]
    header, init, records = read_lhe(result["events"]["path"])
    contract = header[header.index("<MCatNLOMatching>") + 1 :]
    contract = dict(
        line.split(" = ")
        for line in contract[: contract.index("</MCatNLOMatching>")]
        if " = " in line
    )
    assert contract["mcatnlo_delta"] == "T"
    born = len(run.integrands[0].born_pdgs)
    kinds = {1: 0, 2: 0}
    for record in records:
        particles = record["particles"]
        kind = int(record["comment"].split()[1])
        kinds[kind] += 1
        dipoles = {
            tuple(int(k) for k in key.split("_")[1:]): float(value)
            for key, value in record["scales"].items()
            if key.startswith("scalup_")
        }
        assert set(dipoles) == color_pairs(particles), (dipoles, particles)
        values = np.array(list(dipoles.values()))
        assert np.all(np.isfinite(values) & (values > 0))
        scale = record["head"][3]
        if kind == 1:
            assert len(particles) == born
            assert 3.0 <= scale
            assert np.all(values <= scale * (1 + 1e-9))
            for (i, j), value in dipoles.items():
                if i <= 2:
                    assert value == pytest.approx(scale, rel=1e-8)
        else:
            assert len(particles) == born + 1
            assert scale == -1.0
    assert kinds[1] > 0 and kinds[2] > 0


@needs_outputs
@pytest.mark.parametrize("name", ["epem_jj_pythia8", "pp_epem_pythia8"])
def test_delta_pythia8(name):
    """Pythia8 showers the events of MC@NLO-Delta with the scales of their
    dipoles (the settings of mcatnlo_events_testing)."""
    pytest.importorskip("pythia8mc")
    import mcatnlo_events_testing as met

    run, result, data = event_run(name, delta=True)
    showered = met.shower_values(
        data["output"], result["events"]["path"], count=300, delta=True
    )
    assert len(showered) == 300


EVENT_DATA = sorted(
    glob.glob(os.path.join(OUTPUT_DIR, "test_data", "mcatnlo_events", "*.json"))
)
# the combined pull of the cross sections, and the chi^2 of a histogram over
# its bins with entries at most 1 + CHI2_SIGMAS sqrt(2 / bins) per bin
PULL = 4.0
CHI2_SIGMAS = 4.0


# the references of the events with the flows of a MadNIS training as well
MADNIS_EVENT_DATA = [
    path for path in EVENT_DATA if os.path.basename(path).startswith("pp_epem_pythia8")
]
EVENT_CASES = [(path, 0) for path in EVENT_DATA] + [
    (path, 100) for path in MADNIS_EVENT_DATA
]


@needs_outputs
@pytest.mark.parametrize(
    "path, madnis_batches",
    EVENT_CASES,
    ids=[os.path.basename(p)[:-5] + ("_madnis" if m else "") for p, m in EVENT_CASES],
)
def test_against_mg5amc(path, madnis_batches):
    """The events of madspace against those of MG5aMC, as many on the same
    output and cards with the virtual at every point and xi of an incoming
    emitter sampled as MadFKS, also with the flows of a MadNIS training: the
    cross section and the ABS cross section of the events, and the
    histograms of the events and, with pythia8mc, after a shower of
    Pythia8."""
    import mcatnlo_events_testing as met
    from madgraph.mg7.nlo.mcatnlo import MCatNLORun

    data = reference(path)
    name = os.path.basename(path)[:-5] + ("_madnis" if madnis_batches else "")
    count = data["events"]
    run = MCatNLORun(
        fks_output(data["output"]),
        run_card=data["run_card"],
        param_card=data["param_card"],
        fks_params=data["fks_params"],
        run_path=os.path.join(tempfile.gettempdir(), "madspace_mcatnlo_events", name),
        seed=4711,
        accuracy=0.0,
        grid_points=2000,
        grid_iterations=4,
        points=4000,
        max_iterations=4,
        xi_sampling="logarithmic",
        madnis_batches=madnis_batches,
        events=count,
    )
    result = run.run()
    events = result["events"]
    error = math.hypot(events["error"], data["error"])
    assert abs(events["sigma"] - data["sigma"]) < PULL * error
    # the ABS cross section of MadFKS has the error of its cross section
    assert abs(events["abs"]["sigma"] - data["abs"]) < PULL * math.hypot(
        events["abs"]["error"], data["error"]
    )
    try:
        import pythia8mc  # noqa: F401

        shower = "shower" in data["histograms"]
    except ImportError:
        shower = False
    ours = met.event_histograms(
        data["output"],
        events["path"],
        shower=shower,
        shower_count=data["histograms"].get("shower_count"),
        delta=data.get("mcatnlo_delta", False),
    )
    levels = ["event"] + (["shower"] if shower else [])
    for level in levels:
        for observable, theirs in data["histograms"][level].items():
            pulls = met.pulls(ours[level][observable], theirs)
            bins = int(np.count_nonzero(pulls))
            chi2 = float(np.sum(pulls**2))
            assert bins > 0, (level, observable)
            assert chi2 <= bins * (1 + CHI2_SIGMAS * math.sqrt(2 / bins)), (
                level,
                observable,
                chi2,
                bins,
                pulls.round(2).tolist(),
            )
