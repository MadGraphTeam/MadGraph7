"""Observables of MC@NLO events, for the comparison of the events of madspace
(MCatNLORun with events) with those of MG5aMC (make_mcatnlo_event_reference.py
of mcatnlo_reference, test_data/mcatnlo_events) in test_mcatnlo_events.py.

The events of an LHE file give weighted histograms (the sum of the weights
per bin over the number of events, its error from the sum of the squares) at
the level of the events and after a shower of Pythia8 (pythia8mc, without
hadronization, the underlying event and the QED shower), with the settings of
the shower interface of MG5aMC for MC@NLO (pythia8_settings of
madgraph.various.mcatnlo_shower). The fractions of the S and H events and of
the negative weights are histograms over the kinds of events. Events of
MC@NLO-Delta have the smallest starting scale of their dipoles (the
scalup_i_j attributes of <scales>) of the S and the H events in place of
SCALUP of the H events, which is -1, and their shower reads the scales of
the dipoles.
"""

import gzip
import math
import re

import numpy as np

# the bins of the observables per process: (name, edges)
LOG_SCALES = list(np.geomspace(3.0, 1000.0, 21))
OBSERVABLES = {
    "epem_jj": dict(
        event=[
            ("kind", [0.5, 1.5, 2.5, 3.5, 4.5]),
            ("scale_s", LOG_SCALES),
            ("scale_h", LOG_SCALES),
            ("x_g", list(np.linspace(0.0, 1.0, 21))),
            ("cos_q", list(np.linspace(-1.0, 1.0, 11))),
        ],
        shower=[
            ("c_parameter", list(np.linspace(0.0, 1.0, 21))),
            ("log_y23", list(np.linspace(-6.0, 0.0, 25))),
        ],
    ),
    "pp_epem": dict(
        event=[
            ("kind", [0.5, 1.5, 2.5, 3.5, 4.5]),
            ("scale_s", LOG_SCALES),
            ("scale_h", LOG_SCALES),
            ("pt_ll", [0, 5, 10, 15, 20, 30, 40, 60, 80, 120, 200]),
            ("y_ll", list(np.linspace(-4.0, 4.0, 17))),
            ("m_ll", [30, 50, 70, 80, 85, 88, 90, 92, 94, 100, 120, 200]),
        ],
        shower=[
            ("pt_ll", [0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 80, 120, 200]),
            ("y_ll", list(np.linspace(-4.0, 4.0, 17))),
        ],
    ),
}
# the observables of the dipoles of the events of MC@NLO-Delta, which replace
# scale_h
DIPOLE_SCALES = list(np.geomspace(1.0, 1000.0, 25))
DELTA_OBSERVABLES = [("dipole_s", DIPOLE_SCALES), ("dipole_h", DIPOLE_SCALES)]
# the colored final-state partons of the Born, for TimeShower:nPartonsInBorn
BORN_COLORED = {"epem_jj": 2, "pp_epem": 0}


def open_text(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def observables(process, delta=False):
    """The observables of a process (name, edges) of the events and after the
    shower, those of MC@NLO-Delta with delta."""
    specs = OBSERVABLES[process]
    event = specs["event"]
    if delta:
        event = [spec for spec in event if spec[0] != "scale_h"] + DELTA_OBSERVABLES
    return dict(event=event, shower=specs["shower"])


def read_events(path):
    """The events of an LHE file: per event its weight, SCALUP, kind (1 for S,
    2 for H from the #aMCatNLO line), particles (pdg, status, px, py, pz, E,
    m) and the starting scales of its dipoles (the scalup_i_j attributes of
    <scales>, none without)."""
    events = []
    with open_text(path) as f:
        lines = iter(f)
        for line in lines:
            if not line.lstrip().startswith("<event"):
                continue
            head = next(lines).split()
            particles = []
            for _ in range(int(head[0])):
                fields = next(lines).split()
                particles.append(
                    [int(fields[0]), int(fields[1])] + [float(v) for v in fields[6:11]]
                )
            kind = 0
            dipoles = []
            for rest in lines:
                rest = rest.strip()
                if rest.startswith("#aMCatNLO"):
                    kind = int(rest.split()[1])
                if rest.startswith("<scales"):
                    dipoles += [
                        float(v)
                        for v in re.findall(r"scalup_\d+_\d+=['\"]([^'\"]+)['\"]", rest)
                    ]
                if rest.startswith("</event>"):
                    break
            events.append(
                dict(
                    weight=float(head[2]),
                    scale=float(head[3]),
                    kind=kind,
                    particles=np.array(particles),
                    dipoles=dipoles,
                )
            )
    return events


def init_block(path):
    """The cross section, its error and XMAXUP of the first process of the
    <init> block of an LHE file."""
    with open_text(path) as f:
        lines = iter(f)
        for line in lines:
            if line.strip().startswith("<init>"):
                next(lines)
                fields = next(lines).split()
                return tuple(float(v.replace("D", "E")) for v in fields[:3])
    raise ValueError(f"{path} has no <init> block")


def rapidity(p):
    return 0.5 * math.log((p[3] + p[2]) / (p[3] - p[2]))


def lepton_pair(final):
    leptons = [p for p in final if abs(int(p[0])) in (11, 13)]
    return np.sum([p[2:6] for p in leptons], axis=0)


def event_values(process, event):
    """The values of the event-level observables of an event, by name (none
    for an observable the event does not have)."""
    particles = event["particles"]
    final = [p for p in particles if p[1] == 1]
    kind = event["kind"] + (2 if event["weight"] < 0 else 0)
    values = dict(kind=kind)
    values["scale_s" if event["kind"] == 1 else "scale_h"] = event["scale"]
    if event["dipoles"]:
        name = "dipole_s" if event["kind"] == 1 else "dipole_h"
        values[name] = min(event["dipoles"])
    if process == "epem_jj":
        energy = particles[0][5] + particles[1][5]
        gluons = [p for p in final if int(p[0]) == 21]
        if gluons:
            values["x_g"] = 2 * gluons[0][5] / energy
        quark = next(p for p in final if 0 < int(p[0]) <= 6)
        values["cos_q"] = quark[4] / math.sqrt(
            quark[2] ** 2 + quark[3] ** 2 + quark[4] ** 2
        )
    elif process == "pp_epem":
        pair = lepton_pair(final)
        values["pt_ll"] = math.hypot(pair[0], pair[1])
        values["y_ll"] = rapidity(pair)
        values["m_ll"] = math.sqrt(
            max(pair[3] ** 2 - pair[0] ** 2 - pair[1] ** 2 - pair[2] ** 2, 0.0)
        )
    return values


def c_parameter(momenta):
    """The C-parameter of three-momenta (n, 3)."""
    norms = np.linalg.norm(momenta, axis=1)
    tensor = np.einsum("ia,ib,i->ab", momenta, momenta, 1 / norms) / norms.sum()
    l1, l2, l3 = np.linalg.eigvalsh(tensor)
    return 3 * (l1 * l2 + l2 * l3 + l3 * l1)


def durham_y23(momenta, energy):
    """y23 of the Durham algorithm on four-momenta (n, 4) (E, px, py, pz) of
    an e+ e- event at the energy: the resolution at which three jets become
    two."""
    jets = np.array(momenta, dtype=float)
    s = energy**2
    while len(jets) > 2:
        directions = jets[:, 1:] / np.linalg.norm(jets[:, 1:], axis=1)[:, None]
        cos = np.clip(directions @ directions.T, -1.0, 1.0)
        e = jets[:, 0]
        y = 2 * np.minimum.outer(e, e) ** 2 * (1 - cos) / s
        np.fill_diagonal(y, np.inf)
        i, j = np.unravel_index(np.argmin(y), y.shape)
        if len(jets) == 3:
            return float(y[i, j])
        jets[i] = jets[i] + jets[j]
        jets = np.delete(jets, j, axis=0)
    return 0.0


def pythia_settings(process, path, delta=False):
    """The settings of Pythia8 for MC@NLO events of an LHE file: those of the
    matching in pythia8_settings of the shower interface of MG5aMC, without
    hadronization, the underlying event and the QED shower, with delta those
    of MC@NLO-Delta, which take the scales of the dipoles of the events."""
    settings = [
        "Beams:frameType = 4",
        f"Beams:LHEF = {path}",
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
        f"TimeShower:nPartonsInBorn = {BORN_COLORED[process]}",
        "TimeShower:limitPTmaxGlobal = on",
        "TimeShower:dampenBeamRecoil = off",
        "TimeShower:weightGluonToQuark = 1",
        "TimeShower:recoilDeadCone = on",
        "SpaceShower:rapidityOrder = off",
        "SpaceShower:dipoleRecoil = off",
        f"Beams:setProductionScalesFromLHEF = {'on' if delta else 'off'}",
        "SpaceShower:MEcorrections = off",
        "TimeShower:MEextended = off",
        "TimeShower:QEDshowerByQ = off",
        "TimeShower:QEDshowerByL = off",
        "TimeShower:QEDshowerByGamma = off",
        "TimeShower:QEDshowerByOther = off",
        "SpaceShower:QEDshowerByQ = off",
        "SpaceShower:QEDshowerByL = off",
        "Next:numberCount = 0",
        "Print:quiet = on",
        "Random:setSeed = on",
        "Random:seed = 4711",
    ]
    if delta:
        settings.append("Beams:setDipoleShowerStartingScalesFromLHEF = on")
    if process == "epem_jj":
        settings.append("PDF:lepton = off")
    else:
        settings.append("PDF:pSet = 13")
    return settings


def shower_values(process, path, count=None, delta=False):
    """The weights and the values of the shower-level observables of the
    events of an LHE file after a shower of Pythia8, for the first count
    events (all by default), with the settings of MC@NLO-Delta with delta."""
    import pythia8mc

    pythia = pythia8mc.Pythia("", False)
    for setting in pythia_settings(process, path, delta):
        if not pythia.readString(setting):
            raise ValueError(f"Pythia8 does not take {setting}")
    if not pythia.init():
        raise RuntimeError("Pythia8 does not start")
    result = []
    while count is None or len(result) < count:
        if not pythia.next():
            if pythia.infoPython().atEndOfFile():
                break
            raise RuntimeError("Pythia8 failed on an event")
        weight = pythia.infoPython().eventWeightLHEF
        record = pythia.event
        final = []
        for k in range(record.size()):
            p = record[k]
            if p.isFinal():
                final.append((p.id(), p.e(), p.px(), p.py(), p.pz()))
        values = {}
        if process == "epem_jj":
            partons = np.array([f[1:] for f in final if abs(f[0]) <= 6 or f[0] == 21])
            values["c_parameter"] = c_parameter(partons[:, 1:])
            energy = sum(f[1] for f in final)
            y23 = durham_y23(partons, energy)
            if y23 > 0:
                values["log_y23"] = math.log10(y23)
        elif process == "pp_epem":
            leptons = np.array([f[1:] for f in final if abs(f[0]) in (11, 13)])
            pair = leptons.sum(axis=0)
            values["pt_ll"] = math.hypot(pair[1], pair[2])
            values["y_ll"] = 0.5 * math.log((pair[0] + pair[3]) / (pair[0] - pair[3]))
        result.append((weight, values))
    return result


def histograms(specs, entries, count):
    """Weighted histograms of the observables of specs (name, edges) from
    entries (weight, values) of count events: per bin the sum of the weights
    over count and the error from the sum of their squares, values outside
    the edges left out."""
    out = {}
    for name, edges in specs:
        edges = np.asarray(edges, dtype=float)
        sums = np.zeros(len(edges) - 1)
        squares = np.zeros(len(edges) - 1)
        for weight, values in entries:
            if name not in values:
                continue
            k = np.searchsorted(edges, values[name], side="right") - 1
            if 0 <= k < len(sums):
                sums[k] += weight
                squares[k] += weight**2
        out[name] = dict(
            edges=edges.tolist(),
            values=(sums / count).tolist(),
            errors=(np.sqrt(squares) / count).tolist(),
        )
    return out


def event_histograms(process, path, shower=True, shower_count=None, delta=False):
    """The event-level histograms of the events of an LHE file and, with
    shower, the shower-level ones of the first shower_count of them, of
    MC@NLO-Delta with delta."""
    events = read_events(path)
    entries = [(e["weight"], event_values(process, e)) for e in events]
    specs = observables(process, delta)
    result = dict(
        count=len(events),
        event=histograms(specs["event"], entries, len(events)),
    )
    if shower:
        showered = shower_values(process, path, shower_count, delta)
        result["shower_count"] = len(showered)
        result["shower"] = histograms(specs["shower"], showered, len(showered))
    return result


def pulls(ours, theirs):
    """Per bin the difference of two histograms over their combined error,
    zero where both are empty."""
    a, b = np.array(ours["values"]), np.array(theirs["values"])
    error = np.hypot(np.array(ours["errors"]), np.array(theirs["errors"]))
    return np.where(error > 0, (a - b) / np.where(error > 0, error, 1.0), 0.0)
